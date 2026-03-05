# ImpressGPT: Dating Advice AI Fine-Tuning Pipeline

This project aims to build a specialized Dating Advice AI using QLoRA fine-tuning on **Qwen 2.5 3B Instruct**, trained on conversational Hinglish data extracted and synthesized from Instagram influencer content.

## 🔁 High-Level Flow

1.  **Instagram Videos** → Download reels/videos (temporarily).
2.  **Audio Extraction** → Extract high-quality mono audio and delete video to save space.
3.  **Speech → Text** → Transcribe using GCP Speech-to-Text v2 (Chirp 3) into JSON format.
4.  **Simplification** → Extract raw text from JSON transcripts.
5.  **Text Cleaning & Normalization** → Clean transcripts and convert to Roman-script Hinglish with Gemini 2.0 Flash.
6.  **Synthetic User–Assistant Generation** → Convert advice into Instruction/Response pairs using Gemini.
7.  **Quality Filtering** → Filter for safety, length, and quality.
8.  **QLoRA Fine-Tuning** → Fine-tune **Qwen 2.5 3B** locally on GPU.
9.  **Evaluation** → Qualitative testing of the fine-tuned model.

## 📂 Project Structure

- `raw_videos/`: Stored `.mp4` / `.reel` files from Instaloader (temporary).
- `raw_audio/`: Extracted `.wav` files (16kHz, mono) (temporary).
- `transcripts/`: Raw JSON outputs from GCP STT containing timestamps and confidence scores.
- `raw_text_only/`: Simplified plain text files extracted from transcripts.
- `cleaned_text/`: Refined advice paragraphs in Hinglish.
- `synthetic_pairs/`: Generated JSONL datasets with instruction/response pairs.
- `final_dataset/`: Quality-filtered and balanced training data.
- `training/`: Fine-tuning scripts (`train.py`).
- `impressGPTmodel_adapter/`: Saved QLoRA adapters after training.
- `scripts/`: Utility scripts for each phase of the pipeline.

## 🛠️ Setup

1.  **Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **GCP Setup** (for Transcription & Cleaning):
    - Enable Vertex AI API (for Gemini).
    - Enable Speech-to-Text API (for Chirp 3).
    - Setup Google Cloud Storage buckets (for processing long audio files).
    - Set environment variables in `.env`:
      ```
      GCP_PROJECT_ID=your-project-id
      GCP_LOCATION=us-central1
      GCP_BUCKET_NAME=your-bucket-name
      ```

3.  **Tools**:
    - `instaloader` for video ingestion.
    - `ffmpeg` for audio processing.
    - `transformers`, `peft`, `bitsandbytes`, `trl` for ML.

## 🚀 Usage

### Step 1: Ingestion & Transcription
Run the main pipeline to download influencer content, extract audio, and get raw JSON transcripts.
```bash
python run_pipeline.py
```
*Note: This script automatically handles video-to-audio extraction and cleans up temporary video/audio files.*

### Step 2: Simplification
Extract plain text from the detailed JSON transcripts.
```bash
python scripts/simplify_transcripts.py
```
*Output: Text files in `raw_text_only/` folder.*

### Step 3: Cleaning & Hinglish Conversion
Run the cleaning script to process raw transcripts into clean, Roman-script Hinglish using Gemini 2.0 Flash.
```bash
python scripts/clean_and_chunk.py
```
*Output: Cleaned text files in `cleaned_text/` folder.*

### Step 4: Synthetic Q&A Generation
Convert the advice paragraphs into Instruction/Response pairs for model training.
```bash
python scripts/generate_synthetic.py
```
*Output: `synthetic_pairs/dataset.jsonl`*

### Step 5: Quality Filtering & Safety
Filter the generated pairs for safety, healthy advice, and high-quality Hinglish.
```bash
python scripts/quality_filter.py
```
*Output: `final_dataset/dataset.jsonl`*

### Step 6: Local Training (QLoRA)
Fine-tune **Qwen/Qwen2.5-3B-Instruct** using QLoRA on a local GPU (optimized for 4GB+ VRAM).
```bash
python training/train.py
```
*Output: Adapters saved in `impressGPTmodel_adapter/` directory.*

### Step 7: Evaluation
Test the fine-tuned model against typical dating scenarios.
```bash
python scripts/evaluate_model.py
```

## 🧠 System Guardrails
The final model is guided by a system prompt to ensure safe and healthy advice:
> "You are ImpressGPT, a cool and friendly dating and relationship expert from India. You always give practical, modern advice in casual conversational Hinglish. You talk like a good friend, using words like 'Yaar', 'Sun', and 'Bhai'."
