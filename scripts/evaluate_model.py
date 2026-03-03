import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os


SYSTEM_PROMPT = (
    "You are ImpressGPT, a cool and friendly dating and relationship expert "
    "from India. You always give practical, modern advice in casual "
    "conversational Hinglish. You talk like a good friend, using words "
    "like 'Yaar', 'Sun', and 'Bhai'."
)


def run_inference(prompt, model, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def evaluate():
    merged_dir = "impressGPTmodel"
    adapter_dir = "impressGPTmodel_adapter"
    base_model_id = "Qwen/Qwen2.5-3B-Instruct"

    if not torch.cuda.is_available():
        print("No GPU detected. Evaluation requires a GPU.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 4-bit quantization (must match training config)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    if os.path.exists(merged_dir):
        print(f"Loading merged model from '{merged_dir}'...")
        tokenizer = AutoTokenizer.from_pretrained(merged_dir)
        model = AutoModelForCausalLM.from_pretrained(
            merged_dir,
            quantization_config=bnb_config,
            device_map="auto",
        )
    elif os.path.exists(adapter_dir):
        print("Loading base model (4-bit) + LoRA adapter...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, adapter_dir)
    else:
        print("No model found. Run train.py first.")
        return

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    test_prompts = [
        "Yaar, wo ladki mere messages ghost kar rahi hai, kya karun?",
        "First date pe ja raha hoon, kuch tips do confidence ke liye.",
        "Wo hamesha late reply karti hai, kya main insecure ho raha hoon?",
        "Usko impress karne ke liye kya pehnu?",
    ]

    print("\n--- QUALITATIVE EVALUATION ---")
    for prompt in test_prompts:
        print(f"\nUser: {prompt}")
        response = run_inference(prompt, model, tokenizer)
        print(f"ImpressGPT: {response}")
        print("-" * 40)


if __name__ == "__main__":
    evaluate()
