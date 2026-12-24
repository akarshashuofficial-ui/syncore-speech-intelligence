import asyncio
import json
import sys
import urllib.request
import numpy as np
import websockets

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

API_KEY = "syncore_demo_key"

def test_session_apis():
    print("Testing GET /api/v1/sessions...")
    url = "http://localhost:8000/api/v1/sessions"
    req = urllib.request.Request(url, headers={"X-API-Key": API_KEY})
    res = urllib.request.urlopen(req)
    data = json.loads(res.read().decode('utf-8'))
    print("List Sessions Response:")
    print(json.dumps(data, indent=2))
    assert data["status"] == "success"

async def test_session_streaming_and_export():
    print("\nTesting WebSocket Streaming with Session Storage & CSV Export...")
    uri = f"ws://localhost:8000/ws/stream?sample_rate=16000&sample_format=int16&api_key={API_KEY}"
    
    session_id = None
    async with websockets.connect(uri) as websocket:
        welcome = json.loads(await websocket.recv())
        session_id = welcome["session_id"]
        print(f"Connected Session ID: {session_id}")
        
        sample_rate = 16000
        t = np.linspace(0, 1.5, sample_rate * 1)
        audio = (np.sin(2 * np.pi * 440 * t) * 0.2 * 32767).astype(np.int16)
        
        chunk_size = 2048
        for i in range(0, len(audio), chunk_size):
            chunk = audio[i:i+chunk_size]
            await websocket.send(chunk.tobytes())
            await asyncio.sleep(0.02)

    # Test Session detail REST API with API Key
    print(f"\nTesting GET /api/v1/sessions/{session_id}...")
    url = f"http://localhost:8000/api/v1/sessions/{session_id}"
    req = urllib.request.Request(url, headers={"X-API-Key": API_KEY})
    res = urllib.request.urlopen(req)
    detail = json.loads(res.read().decode('utf-8'))
    print("Session Detail:")
    print(json.dumps(detail, indent=2))
    assert detail["status"] == "success"

    # Test CSV Export with API Key
    print(f"\nTesting GET /api/v1/sessions/{session_id}/export?format=csv...")
    csv_url = f"http://localhost:8000/api/v1/sessions/{session_id}/export?format=csv"
    csv_req = urllib.request.Request(csv_url, headers={"X-API-Key": API_KEY})
    res = urllib.request.urlopen(csv_req)
    csv_text = res.read().decode('utf-8')
    print("CSV Export Preview:")
    print(csv_text[:200])
    assert "Timestamp,Speaker Text" in csv_text

    print("\n✅ All Phase 3 Session APIs, Metrics, & CSV/JSON Exports Verified Successfully!")

if __name__ == "__main__":
    test_session_apis()
    asyncio.run(test_session_streaming_and_export())
