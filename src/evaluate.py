"""
Computes evaluation metrics for ASR predictions:
  - Word Error Rate (WER)
  - Character Error Rate (CER)
  - Average inference latency
  - Number of processed samples
  - Summary statistics
  - Per-sample error analysis (worst offenders + likely error type)

Writes results/metrics.json and results/report.md.
"""
import json
import logging
import statistics as stats
from typing import Dict, List

import jiwer

from . import config

logger = logging.getLogger(__name__)


def compute_metrics(results: List[Dict]) -> Dict:
    """
    Compute aggregate WER/CER/latency statistics over a batch of predictions.

    Args:
        results: list of dicts, each with keys
            "ground_truth" (str), "prediction" (str), "latency_seconds" (float)

    Returns:
        Dict of summary metrics (see keys below).
    """
    references = [r["ground_truth"] for r in results]
    hypotheses = [r["prediction"] for r in results]
    latencies = [r["latency_seconds"] for r in results]

    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)

    metrics = {
        "model_id": config.MODEL_ID,
        "dataset_id": config.DATASET_ID,
        "dataset_config": config.DATASET_CONFIG,
        "dataset_split": config.DATASET_SPLIT,
        "num_samples": len(results),
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "avg_latency_seconds": round(stats.mean(latencies), 4),
        "min_latency_seconds": round(min(latencies), 4),
        "max_latency_seconds": round(max(latencies), 4),
        "stdev_latency_seconds": round(stats.pstdev(latencies), 4) if len(latencies) > 1 else 0.0,
        "total_inference_time_seconds": round(sum(latencies), 4),
    }
    return metrics


def _classify_error(ground_truth: str, prediction: str) -> str:
    """
    Rough, human-readable guess at *why* a sample's transcription is wrong.
    This is a heuristic for qualitative review, not a formal taxonomy.
    """
    if ground_truth == prediction:
        return "correct"
    if not prediction.strip():
        return "empty prediction (likely silence/noise handling issue)"

    gt_words = ground_truth.split()
    pred_words = prediction.split()

    if any(ch.isdigit() for ch in ground_truth) and not any(ch.isdigit() for ch in prediction):
        return "number formatting mismatch (e.g. '5' vs 'FIVE')"
    if abs(len(gt_words) - len(pred_words)) >= max(2, len(gt_words) // 3):
        return "length mismatch (likely dropped/inserted words, possibly repetition or truncation)"
    if len(gt_words) == len(pred_words):
        return "likely homophone / word-level substitution (e.g. 'CAT' vs 'CUT')"
    return "mixed substitution/insertion/deletion errors"


def per_sample_error_analysis(results: List[Dict], top_n: int = 10) -> List[Dict]:
    """
    Ranks samples by per-sample WER (worst first) and attaches a rough
    error-type label to help a human reviewer spot patterns quickly
    (e.g. "most errors are homophones" vs "model struggles with numbers").

    Args:
        results: list of dicts with ground_truth/prediction/audio_id.
        top_n: how many of the worst samples to return.

    Returns:
        List of dicts sorted by descending per-sample WER, each with
        audio_id, ground_truth, prediction, sample_wer, error_type.
    """
    analyzed = []
    for r in results:
        gt, pred = r["ground_truth"], r["prediction"]
        sample_wer = jiwer.wer(gt, pred) if gt else 0.0
        analyzed.append(
            {
                "audio_id": r["audio_id"],
                "ground_truth": gt,
                "prediction": pred,
                "sample_wer": round(sample_wer, 4),
                "error_type": _classify_error(gt, pred),
            }
        )
    analyzed.sort(key=lambda x: x["sample_wer"], reverse=True)
    return analyzed[:top_n]


def save_metrics(metrics: Dict, path: str = config.METRICS_JSON) -> None:
    """Write the metrics dict to disk as JSON."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", path)


def write_report(metrics: Dict, results: List[Dict], path: str = config.REPORT_MD) -> None:
    """Render a human-readable Markdown report with metrics, examples, and error analysis."""
    # Show a handful of example predictions for a quick qualitative check
    example_rows = results[:10]
    example_lines = "\n".join(
        f"| {r['audio_id']} | {r['ground_truth']} | {r['prediction']} |"
        for r in example_rows
    )

    worst = per_sample_error_analysis(results, top_n=10)
    worst_lines = "\n".join(
        f"| {w['audio_id']} | {w['ground_truth']} | {w['prediction']} | "
        f"{w['sample_wer']} | {w['error_type']} |"
        for w in worst
        if w["error_type"] != "correct"
    ) or "| — | — | — | — | No errors in this run |"

    error_type_counts: Dict[str, int] = {}
    for r in results:
        et = _classify_error(r["ground_truth"], r["prediction"])
        error_type_counts[et] = error_type_counts.get(et, 0) + 1
    error_summary_lines = "\n".join(
        f"- **{et}:** {count} sample(s)" for et, count in sorted(error_type_counts.items(), key=lambda x: -x[1])
    )

    report = f"""# Evaluation Report

## Setup
- **Model:** `{metrics['model_id']}`
- **Dataset:** `{metrics['dataset_id']}` ({metrics['dataset_config']}, {metrics['dataset_split']} split)
- **Samples processed:** {metrics['num_samples']}

## Results

| Metric | Value |
|---|---|
| Word Error Rate (WER) | {metrics['wer']} |
| Character Error Rate (CER) | {metrics['cer']} |
| Average latency (s/sample) | {metrics['avg_latency_seconds']} |
| Min latency (s) | {metrics['min_latency_seconds']} |
| Max latency (s) | {metrics['max_latency_seconds']} |
| Latency std dev (s) | {metrics['stdev_latency_seconds']} |
| Total inference time (s) | {metrics['total_inference_time_seconds']} |

## Example predictions

| audio_id | ground_truth | prediction |
|---|---|---|
{example_lines}

## Error analysis

Breakdown of error types across all {metrics['num_samples']} samples:

{error_summary_lines}

### Worst-performing samples (by per-sample WER)

| audio_id | ground_truth | prediction | sample WER | likely error type |
|---|---|---|---|---|
{worst_lines}

*Error types are heuristic labels for quick qualitative triage (see `_classify_error` in `src/evaluate.py`), not a formally validated taxonomy.*

## Notes
- WER/CER are computed with `jiwer` over the full sample set (not just the examples shown above).
- Full per-sample predictions are available in `results/predictions.csv`.
- Latency is measured per-sample on a single forward/generate call and will vary with hardware (CPU vs GPU) and audio length.
"""
    with open(path, "w") as f:
        f.write(report)
    logger.info("Saved report to %s", path)
