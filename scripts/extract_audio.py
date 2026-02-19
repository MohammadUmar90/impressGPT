import ffmpeg
import os
import glob

def extract_audio(video_path, output_path, delete_original=True):
    """
    Extracts audio from video and converts to mono, 16kHz WAV.
    Optionally deletes the original video file after extraction.
    """
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        return False

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        (
            ffmpeg
            .input(video_path)
            .output(output_path, acodec='pcm_s16le', ac=1, ar='16k')
            .overwrite_output()
            .run(quiet=True)
        )
        print(f"Extracted: {output_path}")
        
        if delete_original and os.path.exists(video_path):
            os.remove(video_path)
            # Also remove any leftover instaloader metadata files if they exist
            # Instaloader often creates .json.xz or .txt files
            base_path = os.path.splitext(video_path)[0]
            for ext in [".json.xz", ".txt", ".jpg"]:
                meta_file = base_path + ext
                if os.path.exists(meta_file):
                    os.remove(meta_file)
            
            print(f"Cleaned up video and metadata for: {video_path}")
        return True
            
    except ffmpeg.Error as e:
        print(f"Error extracting audio: {e}")
        return False

def process_all_videos():
    video_files = glob.glob("raw_videos/*.mp4")
    for video in video_files:
        filename = os.path.basename(video).replace(".mp4", ".wav")
        output = os.path.join("raw_audio", filename)
        extract_audio(video, output)

if __name__ == "__main__":
    process_all_videos()
