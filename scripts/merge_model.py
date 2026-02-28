import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os


def merge_lora_to_base():
    base_model_id = "Qwen/Qwen2.5-3B-Instruct"
    adapter_path = "impressGPTmodel_adapter"
    output_dir = "impressGPTmodel"

    if not os.path.exists(adapter_path):
        print(f"ERROR: Adapter not found at '{adapter_path}'. Run train.py first.")
        return

    print(f"Loading base model: {base_model_id} on CPU...")
    print("WARNING: This needs ~15 GB RAM. Close other apps if low on memory.")

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading LoRA adapter from '{adapter_path}'...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging adapter into base model...")
    merged_model = peft_model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    print(f"Done! Merged model saved to '{output_dir}/'")


if __name__ == "__main__":
    merge_lora_to_base()
