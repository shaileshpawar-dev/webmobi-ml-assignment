"""
Single entry point for the whole pipeline.

Usage:
    python run.py

This will:
  1. Download the pretrained ASR model + processor from Hugging Face
  2. Load a public speech dataset (LibriSpeech, streamed)
  3. Run inference on N audio samples
  4. Save predictions to results/predictions.csv
  5. Compute WER / CER / latency stats -> results/metrics.json, results/report.md
"""
import csv
import logging
import os
import random
from typing import Dict, List

import numpy as np
import torch

from src import config
from src.data import load_samples
from src.evaluate import compute_metrics, save_metrics, write_report
from src.infer import load_model_and_processor, run_inference

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed all relevant RNGs so re-runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_predictions_csv(results: List[Dict], path: str) -> None:
    """
    Write per-sample predictions to CSV with columns:
    audio_id, ground_truth, prediction, latency_seconds
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["audio_id", "ground_truth", "prediction", "latency_seconds"]
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    logger.info("Predictions saved to %s", path)


def main() -> None:
    set_seed(config.RANDOM_SEED)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    logger.info("[1/4] Loading model: %s", config.MODEL_ID)
    model, processor, device = load_model_and_processor()
    logger.info("Using device: %s", device)

    logger.info(
        "[2/4] Loading %d samples from %s (%s/%s)",
        config.NUM_SAMPLES, config.DATASET_ID, config.DATASET_CONFIG, config.DATASET_SPLIT,
    )
    samples = load_samples(config.NUM_SAMPLES)

    logger.info("[3/4] Running inference on %d samples", len(samples))
    results = run_inference(samples, model, processor, device)
    save_predictions_csv(results, config.PREDICTIONS_CSV)

    logger.info("[4/4] Computing evaluation metrics")
    metrics = compute_metrics(results)
    save_metrics(metrics, config.METRICS_JSON)
    write_report(metrics, results, config.REPORT_MD)

    logger.info("=== Summary ===")
    for k, v in metrics.items():
        logger.info("%s: %s", k, v)
    logger.info("Full report written to %s", config.REPORT_MD)


if __name__ == "__main__":
    main()
