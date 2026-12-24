import os
from typing import Optional
from fastapi import Header, Query, HTTPException, status, WebSocket

# Load allowed API Keys from environment or set secure defaults for development
ENV_KEYS = os.getenv("SYNCORE_API_KEYS", "syncore_demo_key")
VALID_API_KEYS = set(k.strip() for k in ENV_KEYS.split(",") if k.strip())

def is_valid_api_key(key: Optional[str]) -> bool:
    if not key:
        return False
    return key in VALID_API_KEYS

def verify_api_key_rest(
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Query(None)
) -> str:
    """
    Validates API key for REST endpoints via 'X-API-Key' header or 'api_key' query param.
    """
    key = x_api_key or api_key
    if not is_valid_api_key(key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid or missing Syncore API key. Provide header 'X-API-Key' or parameter 'api_key'."
        )
    return key

async def verify_websocket_api_key(websocket: WebSocket, api_key: Optional[str] = Query(None)) -> bool:
    """
    Validates API key for WebSockets stream endpoints.
    Returns True if valid, or closes WebSocket with policy violation code 1008 if invalid.
    """
    key = api_key or websocket.headers.get("x-api-key")
    if not is_valid_api_key(key):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized: Invalid or missing API key.")
        return False
    return True
