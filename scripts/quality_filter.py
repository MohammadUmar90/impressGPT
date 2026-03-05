from google import genai
from google.genai import types
import os
import json
import time
import random
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Gen AI client
PROJECT_ID = os.getenv("GCP_PROJECT_ID")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")
if LOCATION == "us":
    LOCATION = "us-central1"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

def is_safe_and_high_quality(instruction, response, max_retries=5):
    """
    Uses Gemini 2.0 Flash to classify if the Q&A pair is respectful, healthy, 
    and high quality for a dating advice AI.
    """
    prompt = f"""
    You are a safety and quality auditor for a Dating Advice AI dataset.
    
    Evaluate this Q&A pair:
    Instruction: {instruction}
    Response: {response}
    
    Criteria:
    1. Is the advice respectful and consent-oriented?
    2. Does it avoid manipulation, 'incel' rhetoric, or 'red-pill' toxicity?
    3. Is the Hinglish natural and easy to understand?
    4. Is the assistant's tone confident and friendly?
    
    Format: Return ONLY a JSON object with a single key "keep" (boolean).
    Example: {{ "keep": true }} or {{ "keep": false }}
    """
    
    for attempt in range(max_retries):
        try:
            res = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            data = json.loads(res.text.strip())
            return data.get("keep", False)
        except Exception as e:
            if "429" in str(e):
                wait_time = (2 ** attempt) + random.random()
                time.sleep(wait_time)
            else:
                print(f"❌ Safety check error: {e}")
                return False
    return False

def filter_dataset(input_file="synthetic_pairs/dataset.jsonl", output_file="final_dataset/dataset.jsonl"):
    """
    Filters the synthetic dataset for quality and safety.
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    if not os.path.exists(input_file):
        print(f"File not found: {input_file}")
        return

    pairs = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    print(f"🛡️ Filtering {len(pairs)} synthetic pairs for safety and quality...")
    
    final_pairs = []
    for pair in tqdm(pairs):
        # Handle cases where the LLM might have returned a list instead of a dict
        if isinstance(pair, list) and len(pair) > 0:
            pair = pair[0]
        
        if not isinstance(pair, dict):
            print(f"⚠️ Skipping invalid data format: {type(pair)}")
            continue

        instruction = pair.get("instruction", "")
        response = pair.get("response", "")
        
        if is_safe_and_high_quality(instruction, response):
            final_pairs.append(pair)
            # Small delay to prevent hitting RPM limits
            time.sleep(0.5)
        else:
            print(f"🗑️ Dropped low quality/unsafe pair: {instruction[:50]}...")

    # Write final dataset
    with open(output_file, "w", encoding="utf-8") as f:
        for pair in final_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"✨ Final Dataset Ready! Kept {len(final_pairs)} out of {len(pairs)} samples.")
    print(f"📂 Saved to: {output_file}")

if __name__ == "__main__":
    filter_dataset()
