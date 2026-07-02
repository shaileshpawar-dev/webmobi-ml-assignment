"""
Central configuration for the ASR inference + evaluation pipeline.
Change values here to swap models / datasets without touching other files.
"""

# --- Model ---
MODEL_ID = "openai/whisper-small"          # ASR model on Hugging Face Hub
MODEL_FAMILY = "whisper"                    # "whisper" or "ctc" (wav2vec2 / hubert)

# --- Dataset ---
DATASET_ID = "openslr/librispeech_asr"
DATASET_CONFIG = "clean"
DATASET_SPLIT = "test"
NUM_SAMPLES = 30                            # 20-50 samples as required by the assignment
STREAMING = True                            # avoid downloading the full LibriSpeech archive
SAMPLE_RATE = 16000

# --- Inference ---
DEVICE = "cuda"                             # falls back to "cpu" automatically if unavailable
BATCH_SIZE = 1                              # kept simple/sequential so per-sample latency is meaningful

# --- Output paths ---
RESULTS_DIR = "results"
PREDICTIONS_CSV = "results/predictions.csv"
METRICS_JSON = "results/metrics.json"
REPORT_MD = "results/report.md"

# --- Reproducibility ---
RANDOM_SEED = 42
