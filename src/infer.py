"""
Loads the pretrained model + processor from Hugging Face and runs inference.

Supports both model families named in the assignment:
  - "whisper": openai/whisper-small                  (seq2seq encoder-decoder)
  - "ctc":     facebook/wav2vec2-base-960h,
               facebook/hubert-base-ls960             (CTC encoder-only)

Which family to use is controlled by MODEL_FAMILY in src/config.py.
"""
import logging
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from . import config

logger = logging.getLogger(__name__)


def _pick_device() -> str:
    """Return 'cuda' if available and requested, else 'cpu'."""
    if config.DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model_and_processor():
    """
    Download (or load from local cache) the pretrained model and its
    processor/tokenizer from the Hugging Face Hub, based on src/config.py.

    Returns:
        (model, processor, device)
    """
    device = _pick_device()

    if config.MODEL_FAMILY == "whisper":
        from transformers import WhisperProcessor, WhisperForConditionalGeneration

        logger.info("Loading Whisper model/processor: %s", config.MODEL_ID)
        processor = WhisperProcessor.from_pretrained(config.MODEL_ID)
        model = WhisperForConditionalGeneration.from_pretrained(config.MODEL_ID)
    else:  # "ctc" -> wav2vec2 / hubert
        from transformers import Wav2Vec2Processor, AutoModelForCTC

        logger.info("Loading CTC model/processor: %s", config.MODEL_ID)
        processor = Wav2Vec2Processor.from_pretrained(config.MODEL_ID)
        model = AutoModelForCTC.from_pretrained(config.MODEL_ID)

    model.to(device)
    model.eval()
    return model, processor, device


def transcribe_sample(
    model, processor, device: str, audio: np.ndarray, sampling_rate: int
) -> Tuple[str, float]:
    """
    Run inference on a single audio sample.

    Args:
        model: loaded HF model (Whisper or CTC).
        processor: matching HF processor/tokenizer.
        device: "cuda" or "cpu".
        audio: 1D float array of raw audio samples.
        sampling_rate: sample rate of `audio` in Hz.

    Returns:
        (prediction_text, latency_seconds)
    """
    inputs = processor(audio, sampling_rate=sampling_rate, return_tensors="pt")

    start = time.perf_counter()
    with torch.no_grad():
        if config.MODEL_FAMILY == "whisper":
            input_features = inputs["input_features"].to(device)
            predicted_ids = model.generate(input_features)
            text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        else:
            input_values = inputs["input_values"].to(device)
            logits = model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            text = processor.batch_decode(predicted_ids)[0]
    latency = time.perf_counter() - start

    return text.strip().upper(), latency


def run_inference(
    samples: List[Dict], model, processor, device: str
) -> List[Dict]:
    """
    Run inference over a list of samples produced by src.data.load_samples.

    Args:
        samples: list of dicts with audio_id, audio, sampling_rate, ground_truth.
        model, processor, device: as returned by load_model_and_processor().

    Returns:
        List of dicts: audio_id, ground_truth, prediction, latency_seconds.
    """
    results = []
    for i, sample in enumerate(samples, start=1):
        prediction, latency = transcribe_sample(
            model, processor, device, sample["audio"], sample["sampling_rate"]
        )
        logger.info(
            "[%d/%d] %s -> latency=%.3fs",
            i, len(samples), sample["audio_id"], latency,
        )
        results.append(
            {
                "audio_id": sample["audio_id"],
                "ground_truth": sample["ground_truth"],
                "prediction": prediction,
                "latency_seconds": latency,
            }
        )
    return results
