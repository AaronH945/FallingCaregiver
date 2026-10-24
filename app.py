
from __future__ import annotations
import uuid
import base64
import shutil
import asyncio
from typing import Dict, Optional, Any
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pose_engine import PoseEngine, COCO17_CONNECTIONS
from uagf_adapter import UAGFAdapter
from event_store import EventStore
from notifier import DemoNotifier
from session_manager import SessionManager
from config import settings
from agent.llm_client import LLMClient
from agent.policy_engine import PolicyEngine
from agent.fall_response_agent import FallResponseAgent

active_websockets: Dict[str, WebSocket] = {}
video_tasks: Dict[str, asyncio.Task] = {}

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="UP-Fall UAGF Web AI Agent"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)

@app.middleware("http")
async def add_private_network_access_header(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

pose_engine = PoseEngine()
uagf = UAGFAdapter()
store = EventStore()
notifier = DemoNotifier()
sessions = SessionManager(
    uagf,
    store,
    notifier
)

llm_client = LLMClient(
    enabled=settings.llm_enabled,
    provider_name=settings.llm_provider,
    model_name=settings.llm_model,
    base_url=settings.llm_base_url,
    api_key=settings.llm_api_key,
    timeout_sec=settings.llm_timeout_sec,
    temperature=settings.llm_temperature,
)
policy_engine = PolicyEngine(notifier)
fall_response_agent = FallResponseAgent(
    llm_client=llm_client,
    policy_engine=policy_engine,
    store=store,
    pose_engine=pose_engine,
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


class ChatRequest(BaseModel):
    session_id: str
    text: str

@app.get("/")
def index():
    return FileResponse(
        STATIC_DIR / "index.html"
    )

@app.get("/api/session")
def create_session():
    sid = uuid.uuid4().hex[:12]
    sessions.get(sid)
    return {
        "session_id": sid
    }

@app.get("/api/events")
def get_all_events(limit: int = 50):
    return store.list(limit=limit)

@app.get("/api/events/{session_id}")
def get_events(
    session_id: str
):
    return {
        "events": store.list(
            session_id=session_id,
            limit=100
        )
    }

class RespondRequest(BaseModel):
    session_id: str
    status: str

@app.get("/api/agent-status")
def get_agent_status(session_id: Optional[str] = None):
    status = fall_response_agent.last_status.model_dump()
    if session_id:
        s = sessions.get(session_id)
        status["state"] = s.current_state
        status["risk"] = s.risk
        if s.previous_intent:
            status["last_intent"] = s.previous_intent
        if s.previous_intent_source:
            status["last_intent_source"] = s.previous_intent_source
    return status

@app.post("/api/chat")
def chat(
    req: ChatRequest
):
    context = sessions.get_event_context(req.session_id)
    resp = fall_response_agent.handle_user_message(
        session_id=req.session_id,
        user_message=req.text,
        event_context=context
    )
    s = sessions.get(req.session_id)
    s.risk = resp.risk
    s.latest_summary = resp.message
    s.voice_answered = True
    s.previous_intent = resp.intent
    s.previous_intent_source = resp.intent_source
    s.current_state = resp.state
    if resp.state == "POST_FALL_MONITOR" and resp.intent == "SAFE":
        s.active_fall = False
    elif resp.state == "EMERGENCY":
        s.active_fall = True

    return resp.model_dump()

@app.post("/api/respond")
def respond_endpoint(
    req: RespondRequest
):
    text = "我沒事" if req.status in {"ok", "safe"} else "我需要幫忙"
    return chat(ChatRequest(session_id=req.session_id, text=text))

class NoResponseRequest(BaseModel):
    image: Optional[str] = None

@app.post("/api/no-response/{session_id}")
def no_response(
    session_id: str,
    req: Optional[NoResponseRequest] = None
):
    s = sessions.get(session_id)
    if s.voice_answered:
        return {
            "message": "已收到語音回覆，不需要升級通知。",
            "notifications": [],
            "recovered": True,
            "risk": s.risk,
            "state": s.current_state,
            "intent": "SAFE",
            "intent_source": "RULE",
        }

    image_b64 = req.image if req else None
    context = sessions.get_event_context(session_id)
    resp = fall_response_agent.handle_no_response(
        session_id=session_id,
        event_context=context,
        image_b64=image_b64,
    )
    s.risk = resp.risk
    s.latest_summary = resp.message
    s.current_state = resp.state
    s.previous_intent = resp.intent
    s.previous_intent_source = resp.intent_source
    if resp.state == "MONITORING":
        s.active_fall = False

    out = resp.model_dump()
    out["recovered"] = (resp.state != "EMERGENCY")
    return out

class TimeoutEscalateRequest(BaseModel):
    session_id: str
    image: Optional[str] = None

@app.post("/api/timeout-escalate")
def timeout_escalate(req: TimeoutEscalateRequest):
    return no_response(req.session_id, NoResponseRequest(image=req.image))


@app.get("/api/notifications")
def get_all_notifications(limit: int = 50):
    return notifier.history[-limit:]

@app.get("/api/notifications/{session_id}")
def notifications(
    session_id: str
):
    rows = [
        x
        for x in notifier.history
        if x["session_id"] == session_id
    ]

    return {
        "notifications": rows[-20:]
    }

@app.websocket("/ws/infer/{session_id}")
async def infer_ws(
    websocket: WebSocket,
    session_id: str
):
    await websocket.accept()
    active_websockets[session_id] = websocket

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                data = msg["bytes"]
            elif "text" in msg and msg["text"]:
                import json
                try:
                    payload = json.loads(msg["text"])
                    b64_str = payload.get("image", "")
                    if b64_str.startswith("data:image"):
                        b64_str = b64_str.split(",")[1]
                    data = base64.b64decode(b64_str)
                except Exception:
                    continue
            else:
                break

            jpg = np.frombuffer(
                data,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                jpg,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                await websocket.send_json({
                    "error": "Cannot decode frame"
                })
                continue

            h, w = frame.shape[:2]
            if w > 480:
                scale = 480.0 / w
                frame = cv2.resize(frame, (480, int(h * scale)), interpolation=cv2.INTER_LINEAR)

            pose = await asyncio.to_thread(
                pose_engine.infer,
                frame
            )

            analysis = sessions.add_pose(
                session_id,
                pose.keypoints
            )

            await websocket.send_json({
                "pose_detected": pose.detected,
                "keypoints": pose.display_points,
                "connections": COCO17_CONNECTIONS,
                "frame_width": int(frame.shape[1]),
                "frame_height": int(frame.shape[0]),
                **analysis,
            })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Error in infer_ws: {e}")
    finally:
        if active_websockets.get(session_id) == websocket:
            active_websockets.pop(session_id, None)


async def stream_video_to_ws(session_id: str, video_path: str):
    ws = active_websockets.get(session_id)
    if not ws:
        print(f"No active websocket found for session {session_id}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        try:
            await ws.send_json({"error": "Cannot open video file with OpenCV"})
        except Exception:
            pass
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 60:
        fps = 25.0
    frame_delay = 1.0 / fps

    try:
        while cap.isOpened():
            if active_websockets.get(session_id) != ws:
                break

            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > 480:
                scale = 480.0 / w
                frame = cv2.resize(frame, (480, int(h * scale)))

            t_start = asyncio.get_event_loop().time()
            pose = await asyncio.to_thread(pose_engine.infer, frame)
            analysis = sessions.add_pose(session_id, pose.keypoints)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            frame_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

            try:
                await ws.send_json({
                    "pose_detected": pose.detected,
                    "keypoints": pose.display_points,
                    "connections": COCO17_CONNECTIONS,
                    "frame_width": int(frame.shape[1]),
                    "frame_height": int(frame.shape[0]),
                    "frame_image": frame_b64,
                    **analysis,
                })
            except Exception:
                break

            cost = asyncio.get_event_loop().time() - t_start
            sleep_time = max(0.001, frame_delay - cost)
            await asyncio.sleep(sleep_time)

        if active_websockets.get(session_id) == ws:
            try:
                await ws.send_json({
                    "video_finished": True,
                    "summary": "影片已播畢。"
                })
            except Exception:
                pass
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error streaming video {video_path}: {e}")
    finally:
        cap.release()


@app.post("/api/video/{session_id}")
async def upload_and_play_video(
    session_id: str,
    file: UploadFile = File(...)
):
    temp_dir = BASE_DIR / "scratch" / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{session_id}_{file.filename}"

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if session_id in video_tasks and not video_tasks[session_id].done():
        video_tasks[session_id].cancel()

    task = asyncio.create_task(stream_video_to_ws(session_id, str(temp_path)))
    video_tasks[session_id] = task

    return {"status": "started", "filename": file.filename}


@app.post("/api/stop-video/{session_id}")
def stop_video(session_id: str):
    if session_id in video_tasks and not video_tasks[session_id].done():
        video_tasks[session_id].cancel()
    return {"status": "stopped"}


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("Starting UP-Fall & Le2i UAGF Web Agent Server...")
    print("Access locally: http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

