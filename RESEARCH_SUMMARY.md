# Research Summary: Whisper — Robust Speech Recognition via Large-Scale Weak Supervision

**Paper:** Radford et al., 2022 (OpenAI) — *Robust Speech Recognition via Large-Scale Weak Supervision*
**Model used in this project:** `openai/whisper-small`

## 1. What problem does it solve?

Most speech recognition (ASR) systems before Whisper were trained on carefully curated, human-labeled datasets (e.g., LibriSpeech, ~1,000 hours). These models achieve strong benchmark scores but generalize poorly to real-world audio: different accents, background noise, technical vocabulary, or non-English speech. A model tuned to one dataset's recording conditions often falls apart on anything slightly different ("dataset-specific overfitting").

Whisper addresses this by asking a different question: instead of training on a small amount of clean, gold-standard data, what happens if a model is trained on a *massive* amount of weakly-labeled, noisy, real-world audio scraped from the internet? The goal is a single model that is robust across domains, accents, background noise, and languages without needing per-dataset fine-tuning.

## 2. How does the architecture work?

Whisper uses a standard **encoder-decoder Transformer**, largely unmodified from the architecture used in neural machine translation:

- **Audio preprocessing:** raw audio is resampled to 16kHz and converted into an 80-channel log-Mel spectrogram over 30-second chunks.
- **Encoder:** the spectrogram is passed through a small stem of convolutional layers, then a stack of Transformer encoder blocks that produce contextual audio representations.
- **Decoder:** a Transformer decoder autoregressively predicts text tokens, conditioned on the encoder output and on special task tokens.
- **Multitask token format:** rather than training separate models for transcription, translation, and language identification, Whisper encodes the task as a sequence of special tokens fed to the decoder (e.g., `<|transcribe|>`, `<|translate|>`, language tags, timestamp tokens). This lets one decoder handle multiple tasks jointly.

This is architecturally simple — the innovation is almost entirely in the *training data and objective*, not in novel model components.

## 3. Why is it better than previous approaches?

- **Scale and diversity of supervision:** trained on 680,000 hours of audio paired with transcripts collected from the internet, spanning many languages, accents, and recording qualities — roughly 1,000x more data than LibriSpeech.
- **Weak supervision instead of hand-labeling:** transcripts are naturally occurring (e.g., captions) rather than curated by human annotators specifically for ASR, which is far cheaper to scale but noisier — the model learns to be robust to that noise.
- **Zero-shot robustness:** because it never fine-tunes to any single benchmark's exact distribution, it generalizes better out-of-the-box to unfamiliar audio conditions than models fine-tuned on a specific corpus, which tend to overfit to that corpus's quirks.
- **Unified multitask model:** transcription, translation, voice activity detection, and language identification are handled by one model, removing the need for a pipeline of separate specialized components.

## 4. What datasets were used?

- **Training:** an internet-scale, weakly-labeled dataset of 680,000 hours of multilingual audio-transcript pairs assembled by OpenAI (not a single named public dataset — aggregated and filtered from many web sources), including automatic filtering steps to remove low-quality machine-generated transcripts.
- **Evaluation (zero-shot):** a wide battery of existing public benchmarks, including LibriSpeech (clean/other), Common Voice, TED-LIUM, VoxPopuli, and multilingual/translation benchmarks like CoVoST 2 — used purely for testing, not training, to measure generalization.

## 5. What are its limitations?

- **Hallucination:** because the model is trained to predict plausible text rather than being strictly constrained to the audio signal, it can occasionally generate fluent but incorrect text, especially on silence, noise, or unfamiliar languages.
- **Repetition loops:** like other autoregressive decoders, it can get stuck repeating phrases on long or difficult audio.
- **Compute cost:** the larger checkpoints are expensive to run for real-time or on-device use; smaller checkpoints (like `whisper-small`, used here) trade accuracy for speed.
- **Uneven language coverage:** performance is strongly skewed toward high-resource languages (especially English) because the training data reflects the imbalance of language content available on the internet.
- **No fine-grained speaker information:** Whisper transcribes speech but does not natively perform speaker diarization (who said what), which limits its use in multi-speaker settings without extra tooling.
