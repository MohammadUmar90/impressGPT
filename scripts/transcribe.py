from google.cloud import speech_v2
from google.api_core.client_options import ClientOptions
from google.cloud import storage
import os
import json
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def upload_to_gcs(local_path, bucket_name, gcs_blob_name):
    """
    Uploads a file to GCS because BatchRecognize (for files > 60s) requires GCS input.
    """
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(gcs_blob_name)
    blob.upload_from_filename(local_path)
    return f"gs://{bucket_name}/{gcs_blob_name}"

def transcribe_audio(audio_path, output_dir="transcripts"):
    """
    Transcribes audio using GCP Speech-to-Text v2 (Chirp 3 model).
    Uses BatchRecognize to support audio files longer than 60 seconds.
    Note: BatchRecognize REQUIRES audio to be in a GCS bucket. 
    It cannot process local files longer than 60s directly.
    """
    if not os.path.exists(audio_path):
        print(f"Audio file not found: {audio_path}")
        return None

    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us")
    bucket_name = os.getenv("GCP_BUCKET_NAME") 
    
    if not project_id or not bucket_name:
        print("Error: GCP_PROJECT_ID or GCP_BUCKET_NAME not set in .env")
        return None

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(audio_path).replace(".wav", ".json")
    output_path = os.path.join(output_dir, filename)

    print(f"Transcribing {audio_path} via GCS (Batch Mode for long audio)...")

    gcs_uri = None
    try:
        # 1. Upload to GCS
        blob_name = f"temp_audio/{os.path.basename(audio_path)}"
        gcs_uri = upload_to_gcs(audio_path, bucket_name, blob_name)
        
        # 2. Initialize STT Client
        client = speech_v2.SpeechClient(
            client_options=ClientOptions(api_endpoint=f"{location}-speech.googleapis.com")
        )

        recognizer_path = f"projects/{project_id}/locations/{location}/recognizers/_"

        config = speech_v2.types.RecognitionConfig(
            auto_decoding_config=speech_v2.types.AutoDetectDecodingConfig(),
            language_codes=["hi-IN", "en-IN"],
            model="chirp_3", 
            features=speech_v2.types.RecognitionFeatures(
                enable_word_time_offsets=True,
                enable_automatic_punctuation=True,
            ),
        )

        # 3. Request Batch Transcription
        files = [speech_v2.types.BatchRecognizeFileMetadata(uri=gcs_uri)]
        
        # Using dictionary for recognition_output_config to avoid exact type name mismatches
        request = speech_v2.types.BatchRecognizeRequest(
            recognizer=recognizer_path,
            config=config,
            files=files,
            recognition_output_config={
                "inline_response_config": {} # This tells GCP to return results in the response
            }
        )

        operation = client.batch_recognize(request=request)
        print(f"Waiting for transcription of {os.path.basename(audio_path)} to complete...")
        response = operation.result()

        # 4. Parse results from inline response
        result = response.results[gcs_uri]
        
        full_transcript = []
        if result.transcript and result.transcript.results:
            for res in result.transcript.results:
                if res.alternatives:
                    alt = res.alternatives[0]
                    full_transcript.append({
                        "text": alt.transcript,
                        "confidence": alt.confidence,
                        "words": [
                            {
                                "word": w.word,
                                "start": w.start_offset.total_seconds() if hasattr(w.start_offset, 'total_seconds') else (w.start_offset.seconds + w.start_offset.nanos / 1e9),
                                "end": w.end_offset.total_seconds() if hasattr(w.end_offset, 'total_seconds') else (w.end_offset.seconds + w.end_offset.nanos / 1e9)
                            } for w in alt.words
                        ]
                    })

        final_data = {
            "source_file": audio_path,
            "full_text": " ".join([r["text"] for r in full_transcript]),
            "segments": full_transcript,
            "metadata": {
                "model": "chirp_3",
                "timestamp": str(os.path.getmtime(audio_path)),
                "gcs_uri": gcs_uri
            }
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_data, f, indent=2, ensure_ascii=False)

        print(f"Successfully transcribed: {output_path}")
        return output_path

    except Exception as e:
        print(f"GCP Transcription Error: {e}")
        return None
    finally:
        # ALWAYS cleanup GCS if upload happened
        if gcs_uri:
            try:
                blob_name = f"temp_audio/{os.path.basename(audio_path)}"
                storage.Client().bucket(bucket_name).blob(blob_name).delete()
                print(f"Cleaned up GCS: {gcs_uri}")
            except Exception as e:
                print(f"Warning: Failed to cleanup GCS file {gcs_uri}: {e}")

if __name__ == "__main__":
    # Example: transcribe_audio("raw_audio/example.wav")
    pass
