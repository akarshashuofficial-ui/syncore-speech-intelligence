import asyncio
import json
import sys
import urllib.request
import urllib.error
import websockets

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

def test_rest_auth():
    print("=== Testing REST API Key Authentication ===")
    url = "http://localhost:8000/api/v1/sessions"
    
    # 1. Test Request WITHOUT API key (Should fail with HTTP 401)
    print("1. Requesting WITHOUT API key...")
    try:
        urllib.request.urlopen(url)
        assert False, "Expected HTTP 401 Unauthorized, but request succeeded!"
    except urllib.error.HTTPError as e:
        print(f"   Received expected rejection HTTP {e.code}: {e.reason}")
        assert e.code == 401

    # 2. Test Request WITH valid API key (Should succeed)
    print("2. Requesting WITH valid API key ('syncore_demo_key')...")
    req = urllib.request.Request(url, headers={"X-API-Key": "syncore_demo_key"})
    res = urllib.request.urlopen(req)
    data = json.loads(res.read().decode('utf-8'))
    print("   Success! Response status:", data["status"])
    assert data["status"] == "success"

async def test_websocket_auth():
    print("\n=== Testing WebSocket API Key Authentication ===")
    
    # 1. Test WS WITHOUT API key (Should fail with WS 1008)
    print("1. Connecting to WebSocket WITHOUT API key...")
    bad_uri = "ws://localhost:8000/ws/stream?sample_rate=16000&sample_format=int16"
    try:
        async with websockets.connect(bad_uri) as ws:
            await ws.recv()
            assert False, "Expected WebSocket rejection, but connection succeeded!"
    except (websockets.exceptions.InvalidStatus, websockets.exceptions.ConnectionClosed) as e:
        print(f"   Received expected WS security rejection: {e}")


    # 2. Test WS WITH valid API key (Should succeed)
    print("2. Connecting to WebSocket WITH valid API key...")
    good_uri = "ws://localhost:8000/ws/stream?sample_rate=16000&sample_format=int16&api_key=syncore_demo_key"
    async with websockets.connect(good_uri) as ws:
        welcome = json.loads(await ws.recv())
        print("   Success! Received Welcome payload:", welcome["message"])
        assert welcome["type"] == "connection_established"

    print("\n✅ All Phase 4 Security, API Key Auth, & WebSocket Rejection Tests Passed!")

if __name__ == "__main__":
    test_rest_auth()
    asyncio.run(test_websocket_auth())
