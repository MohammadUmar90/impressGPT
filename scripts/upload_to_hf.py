import os
from huggingface_hub import HfApi
from dotenv import load_dotenv

load_dotenv()

def upload_model():
    hf_token = os.getenv("HF_TOKEN")
    api = HfApi(token=hf_token)
    
    username = api.whoami()['name']
    repo_name = f"{username}/ImpressGPT-Llama-3-8B-merged"
    
    print(f"🚀 Creating repository: {repo_name}")
    api.create_repo(repo_id=repo_name, private=True, exist_ok=True)
    
    print("⏳ Uploading the 16GB merged_model.gguf (This will take a long time!)...")
    api.upload_file(
        path_or_fileobj="merged_model.gguf",
        path_in_repo="merged_model.gguf",
        repo_id=repo_name,
        repo_type="model"
    )
    
    print(f"✅ Successfully uploaded to https://huggingface.co/{repo_name}")

if __name__ == "__main__":
    upload_model()
