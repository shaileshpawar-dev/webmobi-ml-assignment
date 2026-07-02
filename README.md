# ASR Inference & Evaluation Pipeline

A reproducible pipeline that downloads a pretrained speech model from Hugging Face, runs inference on a public speech dataset, and evaluates the results with standard ASR metrics.

- **Model:** `openai/whisper-small` (see `RESEARCH_SUMMARY.md` for background on the Whisper paper)
- **Dataset:** `librispeech_asr` (`clean` config, `test` split), streamed from the Hugging Face Hub
- **Samples:** 30 audio clips (configurable in `src/config.py`)

## Project structure

```
.
├── README.md
├── RESEARCH_SUMMARY.md        # Part 1: paper summary
├── requirements.txt
├── run.py                     # Part 4: single reproducible entry point
├── Dockerfile
├── .dockerignore
├── .github/
│   └── workflows/
│       └── ci.yml             # runs unit tests + syntax check on push/PR
├── src/
│   ├── config.py              # all model/dataset/path settings live here
│   ├── data.py                # Part 2: loads LibriSpeech from Hugging Face
│   ├── infer.py                # Part 2: loads model/processor, runs inference
│   └── evaluate.py              # Part 3: WER/CER/latency/error-analysis + report generation
├── tests/
│   └── test_evaluate.py       # unit tests for the evaluation logic
└── results/
    ├── predictions.csv        # generated after running
    ├── metrics.json           # generated after running
    └── report.md              # generated after running
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requires an internet connection on first run (to download the model weights and stream dataset samples from Hugging Face).

## Run

```bash
python run.py
```

This single command:
1. Downloads `openai/whisper-small` and its processor from Hugging Face
2. Streams 30 samples from `librispeech_asr` (`clean`/`test`)
3. Runs inference on each sample and times it
4. Writes `results/predictions.csv` (columns: `audio_id, ground_truth, prediction, latency_seconds`)
5. Computes WER, CER, and latency statistics, writing `results/metrics.json` and `results/report.md`

## Swapping the model or dataset

Everything configurable lives in `src/config.py`:

```python
MODEL_ID = "openai/whisper-small"
MODEL_FAMILY = "whisper"          # or "ctc" for wav2vec2 / hubert
```

To use a CTC-style model instead, e.g. `facebook/wav2vec2-base-960h` or `facebook/hubert-base-ls960`:

```python
MODEL_ID = "facebook/wav2vec2-base-960h"
MODEL_FAMILY = "ctc"
```

`src/infer.py` already branches on `MODEL_FAMILY` to load the right processor/model classes and decoding logic for either family, so no other code changes are needed.

## Notes on reproducibility

- `RANDOM_SEED` is fixed in `src/config.py` and applied in `run.py`.
- The dataset is streamed (not fully downloaded) and the first N samples are taken deterministically, so re-running produces the same sample set.
- `DEVICE` in `src/config.py` defaults to `"cuda"` but automatically falls back to CPU if no GPU is available — no code changes needed either way.

## Design decisions

- **Whisper over wav2vec2/HuBERT:** Whisper was chosen as the primary model because it's a single seq2seq model (no separate language-model/CTC decoding step needed) and its zero-shot robustness makes it a fair one-shot benchmark without any fine-tuning. `infer.py` still supports the CTC family (see "Swapping the model" above) so switching is a one-line config change, not a rewrite.
- **Streaming instead of full download:** `librispeech_asr` is tens of GB in full. Since the assignment only needs 20–50 samples, `datasets`' streaming mode pulls just enough to satisfy that without downloading the whole corpus — much faster for a take-home assignment turnaround.
- **30 samples:** the midpoint of the assignment's 20–50 range, balancing a meaningful WER/CER estimate against inference time on CPU-only hardware.
- **Sequential (batch size 1) inference:** batching would make per-sample latency numbers less meaningful (padding overhead, uneven batch composition), and at 30 samples the runtime cost of sequential processing is negligible.
- **Heuristic error classification:** rather than only reporting an aggregate WER, `src/evaluate.py` tags each wrong prediction with a rough cause (homophone-style substitution, length mismatch, number formatting, empty prediction) so a reviewer can see *why* the model fails, not just *that* it fails. This is intentionally a lightweight heuristic, not a linguistic error taxonomy — flagged as such in the report.

## Testing & CI

Unit tests cover the evaluation logic (`src/evaluate.py`) with hand-crafted inputs of known WER/CER, so they run in milliseconds with no model download or GPU required:

```bash
pip install pytest
pytest tests/ -v
```

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs these tests plus a syntax check on every push/PR, across Python 3.10 and 3.12. It deliberately does *not* install `torch`/`transformers`/`datasets` in CI — those are only needed to actually run the pipeline end-to-end, not to validate the metrics math.

## Docker

For a fully reproducible environment (no local Python setup needed):

```bash
docker build -t asr-pipeline .
docker run --rm -v $(pwd)/results:/app/results asr-pipeline
```

The `-v` flag mounts the container's `results/` directory back to your host so `predictions.csv`, `metrics.json`, and `report.md` persist after the container exits.
