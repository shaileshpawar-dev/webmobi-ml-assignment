# Minimal image for reproducing the ASR pipeline anywhere.
# Build:  docker build -t asr-pipeline .
# Run:    docker run --rm -v $(pwd)/results:/app/results asr-pipeline
FROM python:3.10-slim

WORKDIR /app

# System deps needed by soundfile/librosa for audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Mount ./results as a volume to persist predictions.csv/metrics.json/report.md
# on the host after the container exits.
CMD ["python", "run.py"]
