from typing import Dict
from fastapi import WebSocket
from core_engine.engine import StreamSession
from api.session_store import SessionStore, SessionRecord

class ConnectionManager:
    """
    Manages active WebSocket client connections and maps each connection 
    to its unique real-time StreamSession instance and SessionRecord.
    """
    def __init__(self):
        self.active_connections: Dict[WebSocket, dict] = {}
        self.session_store = SessionStore()

    async def connect(self, websocket: WebSocket, sample_rate: int = 16000, sample_format: str = "int16", model_size: str = "base.en") -> dict:
        await websocket.accept()
        session = StreamSession(sample_rate=sample_rate, model_size=model_size)
        session.sample_format = sample_format
        record = self.session_store.create_session()
        
        entry = {
            "stream_session": session,
            "record": record
        }
        self.active_connections[websocket] = entry
        return entry

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            record: SessionRecord = self.active_connections[websocket]["record"]
            record.close()
            del self.active_connections[websocket]

    def get_entry(self, websocket: WebSocket) -> dict:
        return self.active_connections.get(websocket)

    async def send_json(self, websocket: WebSocket, data: dict):
        await websocket.send_json(data)
