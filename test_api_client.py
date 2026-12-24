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

def test_health():
    print("Testing GET /health...")
    url = "http://localhost:8000/health"
    req = urllib.request.urlopen(url)
    data = json.loads(req.read().decode('utf-8'))
    print("Health Check Response:")
    print(json.dumps(data, indent=2))
    assert data["status"] == "online"

async def test_websocket_streaming():
    print("\nTesting WebSocket /ws/stream...")
    uri = f"ws://localhost:8000/ws/stream?sample_rate=16000&sample_format=int16&api_key={API_KEY}"
    
    async with websockets.connect(uri) as websocket:
        welcome = await websocket.recv()
        print("Received Welcome:", welcome)
        
        sample_rate = 16000
        t = np.linspace(0, 2.0, sample_rate * 2)
        audio = (np.sin(2 * np.pi * 440 * t) * 0.2 * 32767).astype(np.int16)
        
        chunk_size = 2048
        for i in range(0, len(audio), chunk_size):
            chunk = audio[i:i+chunk_size]
            await websocket.send(chunk.tobytes())
            await asyncio.sleep(0.05)
            
        await websocket.send("ping")
        resp = await websocket.recv()
        print("Received Pong:", resp)
        print("✅ WebSocket Streaming client test completed successfully!")

if __name__ == "__main__":
    test_health()
    asyncio.run(test_websocket_streaming())
