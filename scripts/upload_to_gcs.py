import os
from google.cloud import storage
from dotenv import load_dotenv

load_dotenv()

def upload_dataset():
    bucket_name = os.getenv("GCP_BUCKET_NAME")
    source_file = "final_dataset/train.jsonl"
    destination_blob_name = "data/train.jsonl"

    if not bucket_name:
        print("❌ GCP_BUCKET_NAME not set in .env")
        return

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)

    print(f"🚀 Uploading {source_file} to gs://{bucket_name}/{destination_blob_name}...")
    blob.upload_from_filename(source_file)
    print("✅ Upload complete.")

if __name__ == "__main__":
    upload_dataset()
