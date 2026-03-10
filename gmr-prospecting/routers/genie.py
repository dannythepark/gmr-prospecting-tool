"""
Genie chat endpoints — POST /api/genie/start, POST /api/genie/message, GET /api/genie/config
"""

import logging
import os

from fastapi import APIRouter, HTTPException

from sql import execute_sql, get_ws_client
from models import GenieStartRequest, GenieMessageRequest

router = APIRouter(prefix="/api/genie", tags=["genie"])
logger = logging.getLogger("gmr-prospecting")

GENIE_SPACE_ID = os.environ.get("GENIE_SPACE_ID", "")


def _extract_genie_response(w, msg) -> dict:
    """Extract text and query results from a Genie message."""
    result = {"text": "", "sql": None, "data": None, "columns": None}

    if msg.attachments:
        for att in msg.attachments:
            if att.text:
                result["text"] += att.text.content + "\n"
            if att.query:
                result["sql"] = att.query.query
                try:
                    rows = execute_sql(att.query.query)
                    if rows:
                        result["columns"] = list(rows[0].keys())
                        result["data"] = rows
                except Exception:
                    pass

    if not result["text"] and not result["data"]:
        result["text"] = "I processed your request but don't have additional details to show."

    return result


@router.post("/start")
async def genie_start_conversation(req: GenieStartRequest):
    """Start a new Genie conversation."""
    w = get_ws_client()
    try:
        resp = w.genie.start_conversation_and_wait(
            space_id=GENIE_SPACE_ID,
            content=req.message,
        )
        result = _extract_genie_response(w, resp)
        return {
            "conversation_id": resp.conversation_id,
            "message_id": resp.id,
            "response": result,
        }
    except Exception as e:
        logger.error(f"Genie start error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/message")
async def genie_send_message(req: GenieMessageRequest):
    """Send a follow-up message in an existing Genie conversation."""
    w = get_ws_client()
    try:
        resp = w.genie.create_message_and_wait(
            space_id=GENIE_SPACE_ID,
            conversation_id=req.conversation_id,
            content=req.message,
        )
        result = _extract_genie_response(w, resp)
        return {
            "conversation_id": req.conversation_id,
            "message_id": resp.id,
            "response": result,
        }
    except Exception as e:
        logger.error(f"Genie message error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/config")
async def genie_config():
    """Return current Genie space configuration."""
    return {"space_id": GENIE_SPACE_ID}


@router.post("/config")
async def update_genie_config(body: dict):
    """Update Genie space ID at runtime."""
    global GENIE_SPACE_ID
    new_id = body.get("space_id", "").strip()
    if not new_id:
        raise HTTPException(status_code=400, detail="space_id is required")
    GENIE_SPACE_ID = new_id
    logger.info(f"Genie space ID updated to: {GENIE_SPACE_ID}")
    return {"space_id": GENIE_SPACE_ID}
