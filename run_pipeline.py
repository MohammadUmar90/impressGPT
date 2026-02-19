import os
import glob
from datetime import datetime
from dotenv import load_dotenv
from scripts.download_videos import download_influencer_reels
from scripts.extract_audio import extract_audio
from scripts.transcribe import transcribe_audio

# Load environment variables from .env
load_dotenv()

def run_ingestion_pipeline(profile_handle, start_date):
    """
    Orchestrates the flow from Instagram download to Transcription.
    """
    # Ensure directories exist
    for d in ["raw_videos", "raw_audio", "transcripts"]:
        os.makedirs(d, exist_ok=True)

    print(f"--- Starting Pipeline for {profile_handle} since {start_date} ---")
    
    # 1. Download videos (they go into raw_videos/)
    download_influencer_reels(profile_handle, start_date)
    
    # 2. Process each video one by one
    video_files = glob.glob("raw_videos/*.mp4")
    
    if not video_files:
        print("No new videos found.")
        return

    for video_path in video_files:
        print(f"\nProcessing: {video_path}")
        
        # a. Extract audio and delete video
        audio_filename = os.path.basename(video_path).replace(".mp4", ".wav")
        audio_path = os.path.join("raw_audio", audio_filename)
        
        success = extract_audio(video_path, audio_path, delete_original=True)
        
        if success:
            # b. Transcribe audio
            transcribe_audio(audio_path)
            
            # c. Cleanup audio to save local space
            if os.path.exists(audio_path):
                os.remove(audio_path)
                print(f"Deleted temporary audio: {audio_path}")
        else:
            print(f"Skipping transcription for {video_path} due to extraction failure.")

    print("\n--- Pipeline Completion ---")

if __name__ == "__main__":
    # Configure target influencer and date
    HANDLE = "riyahsamnani"
    SINCE = datetime(2025, 5, 31)
    
    run_ingestion_pipeline(HANDLE, SINCE)
