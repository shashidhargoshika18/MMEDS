from functools import lru_cache
from io import BytesIO
import numpy as np
import soundfile as sf
from PIL import Image
import librosa
import torch
from transformers import pipeline

TEXT_MODEL = "j-hartmann/emotion-english-distilroberta-base"
IMAGE_MODEL = "trpakov/vit-face-expression"
AUDIO_MODEL = "superb/wav2vec2-base-superb-er"

class ModelLoadError(RuntimeError):
    """Raised when a Hugging Face model cannot be loaded."""

def _device():
    return 0 if torch.cuda.is_available() else -1

@lru_cache(maxsize=3)
def _get_pipeline(task: str, model_id: str):
    try:
        return pipeline(task, model=model_id, device=_device())
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load {model_id}. Check your internet connection, "
            f"available memory, and installed package versions. Details: {exc}"
        ) from exc

def _clean_results(raw, limit=3):
    # Transformers pipelines may return either a list of dicts or a nested list.
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    if isinstance(raw, dict):
        raw = [raw]
    cleaned = []
    for item in (raw or []):
        label = str(item.get("label", "unknown"))
        score = float(item.get("score", 0.0))
        cleaned.append({"label": label, "score": max(0.0, min(1.0, score))})
    cleaned.sort(key=lambda x: x["score"], reverse=True)
    return cleaned[:limit]

def predict_text(text: str):
    model = _get_pipeline("text-classification", TEXT_MODEL)
    return _clean_results(model(text, top_k=3))

def predict_image(image_bytes: bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    model = _get_pipeline("image-classification", IMAGE_MODEL)
    return _clean_results(model(image, top_k=3))

def predict_audio(audio_bytes: bytes):
    # Decode uploaded audio and resample to the 16 kHz input expected by Wav2Vec2.
    audio, sample_rate = sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    if len(audio) == 0:
        raise ValueError("The uploaded audio file is empty or could not be decoded.")
    model = _get_pipeline("audio-classification", AUDIO_MODEL)
    raw = model({"raw": np.asarray(audio, dtype=np.float32), "sampling_rate": 16000}, top_k=3)
    return _clean_results(raw)
