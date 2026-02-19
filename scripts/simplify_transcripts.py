import os
import json
import glob

def simplify_transcripts(input_dir="transcripts", output_dir="raw_text_only"):
    """
    Extracts only the 'full_text' from GCP JSON transcripts and saves them as plain text.
    This removes the bulky 'segments' and 'metadata' fields.
    """
    if not os.path.exists(input_dir):
        print(f"Directory not found: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)
    transcript_files = glob.glob(os.path.join(input_dir, "*.json"))
    
    print(f"Found {len(transcript_files)} transcripts to simplify...")

    for file_path in transcript_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                full_text = data.get("full_text", "")
            
            if not full_text:
                print(f"Skipping {file_path}: No full_text found.")
                continue
                
            # Save as a clean .txt file
            filename = os.path.basename(file_path).replace(".json", ".txt")
            output_path = os.path.join(output_dir, filename)
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_text)
            
            print(f"✅ Simplified: {filename}")
            
        except Exception as e:
            print(f"❌ Error processing {file_path}: {e}")

if __name__ == "__main__":
    simplify_transcripts()
