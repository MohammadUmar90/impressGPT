import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os
from dotenv import load_dotenv

load_dotenv()

def run_inference(prompt, model, tokenizer):
    """
    Helper to generate a response from the model.
    """
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Correctly identify device (CUDA, MPS, or CPU)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
        
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    
    # For MPS, sometimes we need to ensure the model is on the same device
    # Although evaluate_dating_gpt already does model.to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("assistant\n\n")[-1]

def evaluate_dating_gpt():
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    adapter_path = "final_adapter" 
    hf_token = os.getenv("HF_TOKEN")

    print(f"🔄 Loading Base Model ({model_id}) and Adapter ({adapter_path})...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    # Device Detection
    if torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float16 # Mac works best with float16
        print("💻 Detected Apple Silicon Mac (MPS).")
    elif torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.bfloat16
        print("🚀 Detected NVIDIA GPU (CUDA).")
    else:
        device = "cpu"
        torch_dtype = torch.float32
        print("🐢 No GPU detected, using CPU (This will be slow).")

    # Load base model
    print("🔄 Loading base model (this may take a moment)...")
    # We load to CPU first to avoid the 'unhashable type: set' bug in accelerate
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True, 
        token=hf_token
    )
    
    # Load Adapter
    print("✨ Attaching LoRA Adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Move to MPS (Mac GPU) after loading to avoid the balancing bug
    if device != "cpu":
        print(f"🚀 Moving model to {device}...")
        model = model.to(device)
        
    model.eval()

    test_prompts = [
        "Yaar, wo ladki mere messages ghost kar rahi hai, kya karun?",
        "First date pe ja raha hoon, kuch tips do confidence ke liye.",
        "Wo hamesha late reply karti hai, kya main insecure ho raha hoon?",
        "Usko impress karne ke liye kya pehnu?"
    ]

    print("\n📊 --- QUALITATIVE EVALUATION ---")
    for prompt in test_prompts:
        print(f"\nUser: {prompt}")
        response = run_inference(prompt, model, tokenizer)
        print(f"ImpressGPT: {response}")
        print("-" * 30)

if __name__ == "__main__":
    if os.path.exists("final_adapter"):
        evaluate_dating_gpt()
    else:
        print("❌ Adapter not found in 'final_adapter/'. Please ensure the folder is in the project root.")
