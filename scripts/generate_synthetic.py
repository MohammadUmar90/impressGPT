from google import genai
from google.genai import types
import os
import json
import glob
import time
import random
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Gen AI client
PROJECT_ID = os.getenv("GCP_PROJECT_ID")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")
if LOCATION == "us":
    LOCATION = "us-central1"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

def generate_synthetic_qa(advice_text, max_retries=5):
    """
    Converts a monologue of dating advice into a JSON object with:
    { "instruction": "User question", "response": "Assistant answer" }
    """
    prompt = f"""
    You are an AI data engineer creating high-quality fine-tuning data for a "Dating Advice AI".
    
    Task:
    1. Read the following Hinglish dating advice.
    2. Create a realistic user problem/question (Instruction) that a young person might ask.
    3. Write an empathetic, confident, and helpful response (Response) based strictly on the advice provided.
    4. Both the question and answer MUST be in natural HINGLISH (Hindi written in Roman script).
    5. The tone should be like a wise friend or coach.
    
    Advice:
    {advice_text}
    
    Format: Return ONLY a valid JSON object with "instruction" and "response" keys.
    Example:
    {{
      "instruction": "Bhai, wo reply late karti hai, kya karun?",
      "response": "Dekh, focus apne pe rakh. Late reply ka matlab ye nahi..."
    }}
    """
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            return json.loads(response.text.strip())
        except Exception as e:
            if "429" in str(e):
                wait_time = (2 ** attempt) + random.random()
                print(f"⚠️ Rate limit (429) hit. Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)
            else:
                print(f"❌ Error calling Gemini: {e}")
                return None
    return None

def process_cleaned_text(input_dir="cleaned_text", output_file="synthetic_pairs/dataset.jsonl"):
    """
    Processes all cleaned text files and appends them to a single JSONL file.
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    text_files = glob.glob(os.path.join(input_dir, "*.txt"))
    
    print(f"🚀 Generating synthetic pairs from {len(text_files)} files...")

    # Load existing to avoid duplicates if needed (optional, for now we just write)
    with open(output_file, "a", encoding="utf-8") as out_f:
        for file_path in text_files:
            filename = os.path.basename(file_path)
            
            with open(file_path, "r", encoding="utf-8") as f:
                advice_content = f.read()
                
            if not advice_content.strip():
                continue
                
            print(f"🧠 Generating QA for: {filename}")
            qa_pair = generate_synthetic_qa(advice_content)
            
            if qa_pair:
                out_f.write(json.dumps(qa_pair, ensure_ascii=False) + "\n")
                print(f"✅ Added QA pair to dataset.")
            
            time.sleep(1) # Safety delay

if __name__ == "__main__":
    process_cleaned_text()
