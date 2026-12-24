import uuid
import time
import csv
import io
from typing import Dict, List, Optional

class SessionRecord:
    """
    Holds transcript segments and analytics metrics for a single streaming session.
    """
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.segments: List[dict] = []
        self.is_active = True

    def add_segment(self, segment: dict):
        self.segments.append(segment)

    def close(self):
        self.end_time = time.time()
        self.is_active = False

    def get_metrics(self) -> dict:

        if not self.segments:
            return {
                "session_id": self.session_id,
                "total_speech_duration_sec": 0.0,
                "total_words": 0,
                "dominant_emotion": "NONE",
                "average_confidence": 0.0,
                "emotion_counts": {},
                "emotion_percentages": {},
                "is_active": self.is_active,
                "start_time": self.start_time,
                "end_time": self.end_time
            }

        total_duration = round(sum(s.get("duration_sec", 0.0) for s in self.segments), 2)
        all_words = sum(len(s.get("text", "").split()) for s in self.segments)
        
        counts = {}
        confidences = []
        for s in self.segments:
            emo = s.get("emotion", "NEUTRAL")
            counts[emo] = counts.get(emo, 0) + 1
            confidences.append(s.get("confidence", 0.0))

        dominant = max(counts, key=counts.get) if counts else "NEUTRAL"
        total_segments = len(self.segments)
        percentages = {k: round((v / total_segments) * 100, 1) for k, v in counts.items()}
        avg_conf = round(sum(confidences) / total_segments, 2) if confidences else 0.0

        return {
            "session_id": self.session_id,
            "total_speech_duration_sec": total_duration,
            "total_words": all_words,
            "segment_count": total_segments,
            "dominant_emotion": dominant,
            "average_confidence": avg_conf,
            "emotion_counts": counts,
            "emotion_percentages": percentages,
            "is_active": self.is_active,
            "start_time": self.start_time,
            "end_time": self.end_time
        }

    def to_dict(self) -> dict:
        return {
            "metrics": self.get_metrics(),
            "segments": self.segments
        }

    def to_csv(self) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Timestamp", "Speaker Text", "Detected Emotion", "Confidence Score", "Duration (sec)"])
        for s in self.segments:
            date_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(s.get("timestamp", time.time())))
            writer.writerow([
                date_str,
                s.get("text", ""),
                s.get("emotion", ""),
                s.get("confidence", 0.0),
                s.get("duration_sec", 0.0)
            ])
        return output.getvalue()


class SessionStore:
    """
    In-memory store for session records.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(SessionStore, cls).__new__(cls)
            cls._instance.sessions: Dict[str, SessionRecord] = {}
        return cls._instance

    def create_session(self, session_id: Optional[str] = None) -> SessionRecord:
        record = SessionRecord(session_id)
        self.sessions[record.session_id] = record
        return record

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        return self.sessions.get(session_id)

    def list_sessions(self) -> List[dict]:
        return [record.get_metrics() for record in self.sessions.values()]
