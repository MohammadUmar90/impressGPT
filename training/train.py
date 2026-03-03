import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DATASET_PATH = "final_dataset/dataset.jsonl"
OUTPUT_DIR = "impressGPTmodel_adapter"
MAX_SEQ_LENGTH = 1024

SYSTEM_PROMPT = (
    "You are ImpressGPT, a cool and friendly dating and relationship expert "
    "from India. You always give practical, modern advice in casual "
    "conversational Hinglish. You talk like a good friend, using words "
    "like 'Yaar', 'Sun', and 'Bhai'."
)


def format_prompts(example, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


if __name__ == "__main__":
    # ---------------------------------------------------------
    # 2. Environment checks
    # ---------------------------------------------------------
    print("--- Environment Info ---")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected. Training requires a GPU.")
        sys.exit(1)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at '{DATASET_PATH}'.")
        sys.exit(1)

    # ---------------------------------------------------------
    # 3. QLoRA: 4-bit quantization config (exact spec)
    # ---------------------------------------------------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, # Optimized for RTX 3060
        bnb_4bit_use_double_quant=True,
    )

    # ---------------------------------------------------------
    # 4. Load base model + tokenizer
    # ---------------------------------------------------------
    print(f"Loading model: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16, # Optimized for RTX 3060
    )

    model = prepare_model_for_kbit_training(model)

    # ---------------------------------------------------------
    # 5. LoRA adapter config (exact spec)
    # ---------------------------------------------------------
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], # Target ALL linear layers for better quality
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---------------------------------------------------------
    # 6. Dataset formatting
    # ---------------------------------------------------------
    print(f"Loading dataset: {DATASET_PATH}")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    dataset = dataset.map(lambda ex: format_prompts(ex, tokenizer))
    print(f"Dataset size: {len(dataset)} examples")

    # ---------------------------------------------------------
    # 7. Training arguments (optimized for 4 GB VRAM)
    # ---------------------------------------------------------
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4, # Increase batch size for 12GB VRAM
        gradient_accumulation_steps=4, # 4 * 4 = 16 effective batch size
        optim="adamw_8bit",
        save_steps=50,
        logging_steps=1,
        learning_rate=5e-5,
        weight_decay=0.01,
        fp16=False, # Use BF16 on RTX 3060
        bf16=True, # Use BF16 on RTX 3060
        max_grad_norm=0.5,
        warmup_ratio=0.1,
        group_by_length=True,
        lr_scheduler_type="cosine",
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        dataset_num_proc=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no",
    )

    # ---------------------------------------------------------
    # 8. Trainer
    # ---------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        processing_class=tokenizer,
    )

    # ---------------------------------------------------------
    # 9. Train
    # ---------------------------------------------------------
    print("Starting QLoRA Fine-Tuning...")
    trainer.train()

    # ---------------------------------------------------------
    # 10. Save adapter
    # ---------------------------------------------------------
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Training complete. Adapter saved to '{OUTPUT_DIR}/'")
