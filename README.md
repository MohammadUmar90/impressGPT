# ImpressGPT: Dating Advice AI Fine-Tuning Pipeline

This project aims to build a specialized Dating Advice AI using QLoRA fine-tuning on LLaMA-3, trained on conversational Hinglish data extracted and synthesized from Instagram influencer content.

## 🔁 High-Level Flow

1.  **Instagram Videos** → Download reels/videos (temporarily).
2.  **Audio Extraction** → Extract high-quality mono audio and delete video to save space.
3.  **Speech → Text** → Transcribe using GCP Speech-to-Text v2 (Chirp 3).
4.  **Text Cleaning & Normalization** → Clean transcripts with Gemini 1.5 Pro.
5.  **Synthetic User–Assistant Generation** → Convert advice into Q&A pairs using Gemini.
6.  **Quality Filtering** → Filter for safety and quality.
7.  **QLoRA Fine-Tuning** → Fine-tune LLaMA-3-8B/13B on Vertex AI or local GPUs.
8.  **Evaluation** → Qualitative and regression testing.
9.  **Vertex AI Deployment** → Deploy as a scalable endpoint.

## 📂 Project Structure

- `raw_videos/`: Stored `.mp4` / `.reel` files from Instaloader.
- `raw_audio/`: Extracted `.wav` files (16kHz, mono).
- `transcripts/`: Raw JSON/Text outputs from GCP STT.
- `cleaned_text/`: Refined advice paragraphs.
- `synthetic_pairs/`: Generated JSONL datasets.
- `final_dataset/`: Quality-filtered and balanced training data.
- `training/`: Fine-tuning scripts and LoRA adapters.
- `evaluation/`: Test prompts and model comparison results.
- `scripts/`: Utility scripts for each phase of the pipeline.

## 🛠️ Setup

1.  **Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **GCP Setup**:
    - Enable Vertex AI API.
    - Enable Speech-to-Text API.
    - Setup Google Cloud Storage buckets.

3.  **Tools**:
    - `instaloader` for video ingestion.
    - `ffmpeg` for audio processing.
    - `transformers`, `peft`, `bitsandbytes` for ML.

## 🚀 Usage

### Step 1: Ingestion & Transcription
Run the main pipeline to download influencer content and get raw transcripts.
```bash
python run_pipeline.py
```
*Note: This script automatically handles video-to-audio extraction and cleans up temporary video/audio files locally and in GCS.*

### Step 2: Cleaning & Hinglish Conversion
Run the cleaning script to process raw transcripts into clean, Roman-script Hinglish using Gemini 2.0 Flash.
```bash
python scripts/clean_and_chunk.py
```

### Step 3: Synthetic Q&A Generation
Convert the advice paragraphs into Instruction/Response pairs for model training.
```bash
python scripts/generate_synthetic.py
```
*Output: `synthetic_pairs/dataset.jsonl`*

### Step 4: Quality Filtering & Safety
Filter the generated pairs for safety, healthy advice, and high-quality Hinglish.
```bash
python scripts/quality_filter.py
```
*Output: `final_dataset/train.jsonl`*

### Step 5: Vertex AI Training (GCP)
Fine-tune LLaMA-3-8B-Instruct using QLoRA on a Google Cloud GPU.

1. **Upload Dataset to GCS**:
   ```bash
   python scripts/upload_to_gcs.py
   ```
2. **Launch Training Job**:
   ```bash
   python scripts/launch_vertex_training.py
   ```
   *This uses an L4 GPU (g2-standard-4) on Vertex AI. The adapters will be saved to your GCS bucket.*

### Step 6: Evaluation
Test the fine-tuned model against typical dating scenarios.
```bash
python scripts/evaluate_model.py
```

### Step 7: Deployment
Deploy your fine-tuned model as a scalable endpoint on Vertex AI.
```bash
python scripts/deploy_to_vertex.py
```

## 🧠 System Guardrails
The final model is guided by a system prompt to ensure safe and healthy advice:
> "You are a respectful dating coach. You encourage confidence and consent. You speak Hinglish casually. You never manipulate or pressure."
*Output: Cleaned text files in `cleaned_text/` folder.*
