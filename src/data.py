"""
Loads a public speech dataset from the Hugging Face Hub.

Uses streaming mode so we don't have to download the entire LibriSpeech
archive (tens of GB) just to pull a handful of evaluation samples.
"""
import logging
from itertools import islice
from typing import Dict, List

from datasets import load_dataset

from . import config

logger = logging.getLogger(__name__)


def load_samples(num_samples: int = config.NUM_SAMPLES) -> List[Dict]:
    """
    Stream `num_samples` examples from the configured Hugging Face dataset.

    Args:
        num_samples: how many samples to pull from the stream.

    Returns:
        List of dicts: audio_id (str), audio (np.ndarray), sampling_rate (int),
        ground_truth (str, uppercased/stripped to match model output convention).

    Raises:
        RuntimeError: if no samples could be loaded (bad config, no network, etc).
    """
    logger.info(
        "Streaming %s (%s/%s) from Hugging Face Hub",
        config.DATASET_ID, config.DATASET_CONFIG, config.DATASET_SPLIT,
    )
    ds = load_dataset(
        config.DATASET_ID,
        config.DATASET_CONFIG,
        split=config.DATASET_SPLIT,
        streaming=config.STREAMING,
    )

    samples = []
    for i, row in enumerate(islice(ds, num_samples)):
        audio = row["audio"]
        samples.append(
            {
                "audio_id": row.get("id", f"{i:04d}"),
                "audio": audio["array"],
                "sampling_rate": audio["sampling_rate"],
                "ground_truth": row["text"].strip().upper(),
            }
        )

    if not samples:
        raise RuntimeError(
            "No samples were loaded. Check your internet connection and "
            "that the dataset/config/split names in src/config.py are correct."
        )

    logger.info("Loaded %d samples", len(samples))
    return samples
