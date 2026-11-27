# MMEDS — Multi-Modal Emotion Detection System

A Streamlit web application demonstrating three independent emotion-classification pipelines:

- **Text:** `j-hartmann/emotion-english-distilroberta-base`
- **Image:** `trpakov/vit-face-expression`
- **Audio:** `superb/wav2vec2-base-superb-er`

Built with Python, PyTorch, Hugging Face Transformers, and Streamlit.

## Features

- Enter text and view the top three predicted emotion labels.
- Upload a facial image and view the top three expression labels.
- Upload speech audio and view the top three predicted emotion labels.
- Confidence scores for each returned prediction.
- Models are loaded on demand and cached while the app is running.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Model downloads and hardware

The first use of each modality downloads its model weights from Hugging Face. This requires an internet connection and disk space. CPU inference is supported but may be slow. A compatible CUDA-enabled PyTorch installation can use an NVIDIA GPU.

If a model fails to load, check the terminal output, internet connection, available RAM/VRAM, and the model repository's current availability.

## Current implementation scope

The three model pipelines run **independently**. This version does not implement feature-level or decision-level multimodal fusion. It therefore does not claim a combined multimodal prediction or a measured overall accuracy.

The supplied academic report contains differing descriptions of the architecture and code: its methodology names DistilRoBERTa, ViT, and Wav2Vec2, while its code appendix demonstrates a DistilBERT text-training workflow. This repository follows the three model IDs stated in the methodology. The report's stated 87.6% average accuracy is not reproduced or claimed by this application.

## Responsible use and limitations

Emotion classifiers infer labels from patterns in their training data; they do not reveal a person's actual internal emotional state. Results can be affected by language, culture, recording quality, lighting, pose, and dataset bias. Do not use this demo for medical diagnosis, mental-health assessment, hiring, surveillance, policing, or other high-stakes decisions.

For public deployment, review the hosting provider's data handling and privacy settings. Uploaded media is sent to the server running this app for inference.

## Suggested next steps

1. Validate all three pipelines with documented test examples.
2. Add a reproducible evaluation script and report accuracy, precision, recall, and F1 on held-out datasets.
3. Implement and evaluate a clearly defined fusion strategy.
4. Add automated tests and deployment instructions.

## Academic project

Based on the *Multi-Modal Emotion Detection System* Deep Learning Laboratory case study report, Vardhaman College of Engineering, March 2026.
