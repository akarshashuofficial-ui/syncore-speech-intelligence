# Syncore Speech Intelligence Platform

Real-time speech-to-text, emotion analytics, and streaming session intelligence API powered by Faster Whisper and Wav2Vec2.

## Features

- Upload audio files for English transcription and emotion classification
- Stream PCM audio over WebSockets for low-latency results
- Record stream sessions and export their transcript data as JSON or CSV
- Use CPU inference automatically when CUDA is unavailable

## Run locally

1. Create and activate a Python 3.11 virtual environment.
2. Install the dependencies used by `Dockerfile`.
3. Copy `.env.example` to `.env` and set a strong `SYNCORE_API_KEYS` value.
4. Start the API:

   ```powershell
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

The API is available at `http://localhost:8000`; the interactive dashboard is served at `/`.

## Configuration

`SYNCORE_API_KEYS` is a comma-separated list of API keys accepted by the REST and WebSocket endpoints. Do not commit a real `.env` file or production credentials.

## Docker

```bash
docker compose up --build
```
