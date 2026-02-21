import os
import sys
# Silencing TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline
)
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("--- Environment Info ---")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"Is GPU available? {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("⚠️ WARNING: GPU NOT detected. Training will be extremely slow.")

# 1. Configuration
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--model_id", type=str, default=os.getenv("SM_HP_MODEL_ID", "meta-llama/Meta-Llama-3-8B-Instruct"))
parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN"))
args, _ = parser.parse_known_args()

model_id = args.model_id
hf_token = args.hf_token or os.getenv("HF_TOKEN")

# SageMaker: SM_CHANNEL_TRAIN or root dir
dataset_path = os.getenv("SM_CHANNEL_TRAIN") or "train.jsonl"
output_dir = os.getenv("SM_MODEL_DIR") or "./training_checkpoints"

# If it's a directory, find the jsonl file
if os.path.isdir(dataset_path):
    for file in os.listdir(dataset_path):
        if file.endswith(".jsonl"):
            dataset_path = os.path.join(dataset_path, file)
            break

if not os.path.exists(dataset_path):
    if os.path.exists("final_dataset/train.jsonl"):
        dataset_path = "final_dataset/train.jsonl"
    else:
        print(f"❌ ERROR: Dataset not found at {dataset_path}")

print(f"Using dataset: {dataset_path}")

# 2. Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    token=hf_token
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# 3. Quantization Config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, 
    bnb_4bit_use_double_quant=True,
)

# 4. Load Base Model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config if torch.cuda.is_available() else None,
    device_map="auto" if torch.cuda.is_available() else None,
    trust_remote_code=True,
    token=hf_token
)
if torch.cuda.is_available():
    model = prepare_model_for_kbit_training(model)

# 5. LoRA Config
peft_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.1,
    r=16, 
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
)

# 6. Dataset Formatting
def format_prompts(example):
    text = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{example['instruction']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{example['response']}<|eot_id|>"
    return {"text": text}

dataset = load_dataset("json", data_files=dataset_path, split="train")
dataset = dataset.map(format_prompts)

# 7. Training Arguments
os.environ["TENSORBOARD_LOGGING_DIR"] = "final_adapter/logs"

has_gpu = torch.cuda.is_available()
use_bf16 = has_gpu and torch.cuda.is_bf16_supported()
use_fp16 = has_gpu and not use_bf16

training_args = SFTConfig(
    output_dir=output_dir, 
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit" if has_gpu else "adamw_torch",
    save_steps=25,
    logging_steps=1, 
    learning_rate=2e-4,
    weight_decay=0.001,
    bf16=use_bf16, 
    fp16=use_fp16,
    max_grad_norm=0.3,
    warmup_steps=10, 
    group_by_length=True,
    lr_scheduler_type="constant",
    report_to="tensorboard", 
    dataset_text_field="text", 
    max_seq_length=512,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}, 
)

# 8. Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer, 
    args=training_args,
)

# 9. Start Training
print("🚀 Starting Fine-Tuning...")
trainer.train()

# 10. Save Adapter
local_output_dir = "final_adapter"
trainer.model.save_pretrained(local_output_dir)
tokenizer.save_pretrained(local_output_dir)
print(f"✅ Training Complete. Adapter saved to {local_output_dir}")
