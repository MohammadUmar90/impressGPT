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

# Initialize Gen AI client globally for reuse
PROJECT_ID = os.getenv("GCP_PROJECT_ID")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")
if LOCATION == "us":
    LOCATION = "us-central1"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

def clean_and_transliterate(raw_text, max_retries=5):
    """
    Uses Gemini 2.0 Flash to:
    1. Clean filler words
    2. Convert Devanagari to Hinglish (Roman script)
    Includes Exponential Backoff to handle 429 RESOURCE_EXHAUSTED.
    """
    prompt = """
    You are an expert content editor for a Dating Advice AI. 
    Task: 
    1. Take the following raw transcript (which contains a mix of Hindi in Devanagari and English).
    2. Remove all filler words (e.g., 'umm', 'aah', 'matlab', 'you know').
    3. CONVERT all Devanagari Hindi text into natural HINGLISH (Hindi written in Roman/English script).
    4. Fix sentence boundaries and make it readable advice.
    5. Keep the tone casual, confident, and helpful. 
    6. DO NOT add new ideas. DO NOT change the advice.
    
    Format: Return ONLY the cleaned Hinglish text in paragraphs.
    
    Raw Transcript:
    """
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt + raw_text
            )
            return response.text.strip()
        except Exception as e:
            # Check for Rate Limit Error (429)
            if "429" in str(e):
                # Exponential backoff: 2, 4, 8, 16, 32... seconds
                wait_time = (2 ** attempt) + random.random()
                print(f"⚠️ Rate limit (429) hit. Retrying in {wait_time:.2f}s (Attempt {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"❌ Error calling Gemini: {e}")
                return None
    
    print("❌ Max retries reached. Skipping this file.")
    return None

def process_transcripts(input_dir="raw_text_only", output_dir="cleaned_text"):
    """
    Reads all simplified text transcripts, cleans them, and saves as Hinglish text.
    Skips already processed files to save tokens/time.
    """
    os.makedirs(output_dir, exist_ok=True)
    transcript_files = glob.glob(os.path.join(input_dir, "*.txt"))
    
    print(f"🚀 Starting cleaning process for {len(transcript_files)} files...")

    for file_path in transcript_files:
        filename = os.path.basename(file_path)
        output_path = os.path.join(output_dir, filename)

        # SKIP IF ALREADY DONE
        if os.path.exists(output_path):
            # print(f"⏩ Skipping {filename} (already exists)")
            continue
            
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            
        if not raw_text.strip():
            continue
            
        print(f"🧹 Cleaning: {filename}")
        cleaned_hinglish = clean_and_transliterate(raw_text)
        
        if cleaned_hinglish:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(cleaned_hinglish)
            print(f"✅ Saved: {filename}")
            
            # Small safety delay to stay well within limits
            time.sleep(0.5)

if __name__ == "__main__":
    process_transcripts()
