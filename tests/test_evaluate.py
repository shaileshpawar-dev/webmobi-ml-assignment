"""
Unit tests for src/evaluate.py.

These tests use hand-crafted ground_truth/prediction pairs with known
WER/CER values, so they run instantly with no model download or GPU needed
(fast enough to run on every commit in CI).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluate import compute_metrics, per_sample_error_analysis, save_metrics, write_report


def _make_results():
    return [
        {"audio_id": "0001", "ground_truth": "HELLO WORLD", "prediction": "HELLO WORLD", "latency_seconds": 0.10},
        {"audio_id": "0002", "ground_truth": "THE CAT SAT", "prediction": "THE CUT SAT", "latency_seconds": 0.20},
        {"audio_id": "0003", "ground_truth": "GOOD MORNING", "prediction": "GOOD MORNING", "latency_seconds": 0.15},
        {"audio_id": "0004", "ground_truth": "OPEN THE DOOR", "prediction": "", "latency_seconds": 0.05},
    ]


def test_compute_metrics_perfect_predictions():
    results = [
        {"audio_id": "0001", "ground_truth": "HELLO WORLD", "prediction": "HELLO WORLD", "latency_seconds": 0.1},
        {"audio_id": "0002", "ground_truth": "GOOD MORNING", "prediction": "GOOD MORNING", "latency_seconds": 0.1},
    ]
    metrics = compute_metrics(results)
    assert metrics["wer"] == 0.0
    assert metrics["cer"] == 0.0
    assert metrics["num_samples"] == 2


def test_compute_metrics_with_errors():
    results = _make_results()
    metrics = compute_metrics(results)
    # WER must be strictly between 0 and 1 given the mixed correct/incorrect samples
    assert 0.0 < metrics["wer"] < 1.0
    assert metrics["num_samples"] == 4
    assert metrics["avg_latency_seconds"] > 0


def test_compute_metrics_latency_stats():
    results = _make_results()
    metrics = compute_metrics(results)
    latencies = [r["latency_seconds"] for r in results]
    assert metrics["min_latency_seconds"] == round(min(latencies), 4)
    assert metrics["max_latency_seconds"] == round(max(latencies), 4)


def test_per_sample_error_analysis_flags_empty_prediction():
    results = _make_results()
    analysis = per_sample_error_analysis(results, top_n=10)
    empty_pred_entry = next(a for a in analysis if a["audio_id"] == "0004")
    assert empty_pred_entry["sample_wer"] > 0
    assert "empty prediction" in empty_pred_entry["error_type"]


def test_per_sample_error_analysis_sorted_worst_first():
    results = _make_results()
    analysis = per_sample_error_analysis(results, top_n=10)
    wers = [a["sample_wer"] for a in analysis]
    assert wers == sorted(wers, reverse=True)


def test_save_metrics_writes_valid_json(tmp_path=None):
    results = _make_results()
    metrics = compute_metrics(results)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "metrics.json")
        save_metrics(metrics, path)
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["num_samples"] == metrics["num_samples"]


def test_write_report_creates_markdown_file():
    results = _make_results()
    metrics = compute_metrics(results)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "report.md")
        write_report(metrics, results, path)
        assert os.path.exists(path)
        content = open(path).read()
        assert "Word Error Rate" in content
        assert "Error analysis" in content
