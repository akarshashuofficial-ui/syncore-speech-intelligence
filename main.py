import io
import time
from contextlib import asynccontextmanager
import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException, Query, Depends, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from core_engine.engine import SyncoreEngine, fast_resample
from api.connection_manager import ConnectionManager
from api.session_store import SessionStore
from api.auth import verify_api_key_rest, verify_websocket_api_key

manager = ConnectionManager()
session_store = SessionStore()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting Syncore Production API Server (Phase 4 Ready)...")
    engine = SyncoreEngine()
    engine.initialize(default_model_size="base.en")
    yield
    print("🛑 Shutting down Syncore API Server...")

app = FastAPI(
    title="Syncore Enterprise Speech Intelligence API",
    description="Production-grade AI Speech-to-Text, Emotion Analytics, and Low-Latency Dashboard Platform.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def root():
    try:
        with open("dashboard.html", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        with open("client_demo.html", "r", encoding="utf-8") as f:
            return f.read()

@app.get("/health")
async def health_check():
    engine = SyncoreEngine()
    return {
        "status": "online",
        "version": "2.0.0",
        "engine_initialized": engine._initialized,
        "torch_device": "cuda" if engine.torch_device == 0 else "cpu",
        "cached_whisper_models": list(engine.whisper_models.keys()),
        "active_websocket_connections": len(manager.active_connections),
        "total_recorded_sessions": len(session_store.sessions),
        "timestamp": time.time()
    }

@app.post("/api/v1/transcribe")
async def transcribe_file(
    file: UploadFile = File(...),
    model_size: str = Query("base.en", description="Model speed tier ('tiny.en', 'base.en', 'small')"),
    api_key: str = Depends(verify_api_key_rest)
):
    contents = await file.read()
    try:
        audio_data, sample_rate = sf.read(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported audio file format: {e}")

    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    audio_data = audio_data.astype(np.float32)
    audio_16k = fast_resample(audio_data, sample_rate, 16000)

    engine = SyncoreEngine()
    result = engine.process_audio(audio_16k, model_size=model_size)

    if not result:
        return {
            "status": "success",
            "filename": file.filename,
            "text": "",
            "emotion": "UNKNOWN",
            "confidence": 0.0,
            "duration_sec": round(len(audio_16k) / 16000.0, 2),
            "inference_time_ms": 0.0
        }

    return {
        "status": "success",
        "filename": file.filename,
        **result
    }

@app.get("/api/v1/sessions")
async def list_sessions(api_key: str = Depends(verify_api_key_rest)):
    return {
        "status": "success",
        "sessions": session_store.list_sessions()
    }

@app.get("/api/v1/sessions/{session_id}")
async def get_session_details(session_id: str, api_key: str = Depends(verify_api_key_rest)):
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "status": "success",
        "data": session.to_dict()
    }

@app.get("/api/v1/sessions/{session_id}/export")
async def export_session(
    session_id: str, 
    format: str = Query("json", description="Export format: 'json' or 'csv'"),
    api_key: str = Depends(verify_api_key_rest)
):
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if format.lower() == "csv":
        csv_data = session.to_csv()
        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=syncore_session_{session_id}.csv"}
        )
    else:
        return {
            "status": "success",
            "export_format": "json",
            "data": session.to_dict()
        }

@app.websocket("/ws/stream")
async def websocket_endpoint(
    websocket: WebSocket, 
    sample_rate: int = Query(16000, description="Audio sample rate (Hz)"),
    sample_format: str = Query("int16", description="PCM sample format ('int16' or 'float32')"),
    model_size: str = Query("base.en", description="Model speed tier ('tiny.en', 'base.en', 'small')"),
    api_key: str = Query(None, description="Syncore API Key")
):
    # Verify WebSocket API Key authentication
    is_valid = await verify_websocket_api_key(websocket, api_key=api_key)
    if not is_valid:
        return

    entry = await manager.connect(websocket, sample_rate=sample_rate, sample_format=sample_format, model_size=model_size)
    session = entry["stream_session"]
    record = entry["record"]

    print(f"🔌 Authenticated stream (session_id={record.session_id}, model={model_size}, rate={sample_rate}Hz)")
    
    await manager.send_json(websocket, {
        "type": "connection_established",
        "session_id": record.session_id,
        "sample_rate": sample_rate,
        "sample_format": sample_format,
        "model_size": model_size,
        "message": f"Authenticated & Connected to Syncore Engine ({model_size})."
    })

    try:
        while True:
            message = await websocket.receive()
            
            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]
                try:
                    result = session.feed_bytes(raw_bytes, sample_format=sample_format)
                    if result:
                        record.add_segment(result)
                        await manager.send_json(websocket, {
                            "type": "result",
                            "session_id": record.session_id,
                            "session_metrics": record.get_metrics(),
                            **result
                        })
                except Exception as proc_err:
                    print(f"⚠️ Audio processing error ({record.session_id}): {proc_err}")
                    await manager.send_json(websocket, {
                        "type": "error",
                        "message": f"Processing error: {str(proc_err)}"
                    })
            
            elif "text" in message and message["text"]:
                text_msg = message["text"]
                if text_msg == "ping":
                    await manager.send_json(websocket, {"type": "pong", "timestamp": time.time()})
                elif text_msg == "reset":
                    session.speech_buffer = []
                    session.is_speaking = False
                    session.silence_duration = 0.0
                    await manager.send_json(websocket, {"type": "info", "message": "Stream buffer reset."})

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print(f"🔌 Client {record.session_id} disconnected.")
    except Exception as e:
        manager.disconnect(websocket)
        print(f"⚠️ WebSocket session error ({record.session_id}): {e}")
