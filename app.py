
from __future__ import annotations
import uuid
import base64
import shutil
import asyncio
from typing import Dict, Optional, Any
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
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

class SelectModelRequest(BaseModel):
    model_id: str
    session_id: Optional[str] = None

@app.get("/api/models")
def get_models():
    return {
        "active": uagf.get_active_model(),
        "models": uagf.list_models(),
    }

@app.post("/api/model")
def select_model(req: SelectModelRequest):
    try:
        active = uagf.select_model(req.model_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.session_id:
        sessions.reset(req.session_id)
        pose_engine.reset()
    return {
        "status": "switched",
        "active": active,
        "models": uagf.list_models(),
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

def _process_client_frame(data: bytes, session_id: str):
    jpg = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > 480:
        scale = 480.0 / w
        frame = cv2.resize(frame, (480, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    pose = pose_engine.infer(frame)
    analysis = sessions.add_pose(session_id, pose.keypoints)
    return int(frame.shape[1]), int(frame.shape[0]), pose, analysis


def _process_video_frame(frame: np.ndarray, session_id: str):
    h, w = frame.shape[:2]
    if w > 480:
        scale = 480.0 / w
        frame = cv2.resize(frame, (480, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    pose = pose_engine.infer(frame)
    analysis = sessions.add_pose(session_id, pose.keypoints)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
    frame_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
    return int(frame.shape[1]), int(frame.shape[0]), pose, analysis, frame_b64


@app.websocket("/ws/infer/{session_id}")
async def infer_ws(
    websocket: WebSocket,
    session_id: str
):
    import json

    await websocket.accept()
    active_websockets[session_id] = websocket

    latest: Dict[str, Any] = {"data": None, "closed": False}
    frame_ready = asyncio.Event()

    async def _recv_latest_frames():
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"]:
                    latest["data"] = msg["bytes"]
                    frame_ready.set()
                elif "text" in msg and msg["text"]:
                    try:
                        payload = json.loads(msg["text"])
                        b64_str = payload.get("image", "")
                        if b64_str.startswith("data:image"):
                            b64_str = b64_str.split(",")[1]
                        if b64_str:
                            latest["data"] = base64.b64decode(b64_str)
                            frame_ready.set()
                    except Exception:
                        continue
                else:
                    break
        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"Error in infer_ws receiver: {e}")
        finally:
            latest["closed"] = True
            frame_ready.set()

    recv_task = asyncio.create_task(_recv_latest_frames())

    try:
        while True:
            await frame_ready.wait()
            if latest["closed"] and latest["data"] is None:
                break

            data = latest["data"]
            latest["data"] = None
            frame_ready.clear()
            if data is None:
                continue

            res = await asyncio.to_thread(_process_client_frame, data, session_id)
            if res is None:
                await websocket.send_json({"error": "Cannot decode frame"})
                continue

            fw, fh, pose, analysis = res
            await websocket.send_json({
                "pose_detected": pose.detected,
                "keypoints": pose.display_points,
                "connections": COCO17_CONNECTIONS,
                "frame_width": fw,
                "frame_height": fh,
                **analysis,
            })
            if latest["closed"]:
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Error in infer_ws: {e}")
    finally:
        recv_task.cancel()
        try:
            await recv_task
        except (asyncio.CancelledError, Exception):
            pass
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

    loop = asyncio.get_running_loop()
    start_wall_time = loop.time()
    frame_idx = 0

    try:
        while cap.isOpened():
            if active_websockets.get(session_id) != ws:
                break

            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # 全面卸載至工作執行緒，維持事件迴圈零阻塞；所有影格皆同步輸出 RGB 與骨架，確保兩者 100% 同步不卡頓
            res = await asyncio.to_thread(_process_video_frame, frame, session_id)
            fw, fh, pose, analysis, frame_b64 = res

            # 排除第 1 幀模型/CUDA 暖機或偶發延遲造成的永久時鐘落後
            now_after = loop.time()
            if frame_idx == 1 or (now_after - start_wall_time) - (frame_idx * frame_delay) > 0.35:
                start_wall_time = now_after - (frame_idx * frame_delay)

            try:
                await ws.send_json({
                    "pose_detected": pose.detected,
                    "keypoints": pose.display_points,
                    "connections": COCO17_CONNECTIONS,
                    "frame_width": fw,
                    "frame_height": fh,
                    "frame_image": frame_b64,
                    **analysis,
                })
            except Exception:
                break

            # 維持不超速的原速播放上限（若推論超前才 sleep，落後時絕不使用 cap.grab 丟棄影格）
            drift = (loop.time() - start_wall_time) - (frame_idx * frame_delay)
            if drift < 0:
                await asyncio.sleep(min(-drift, frame_delay))
            else:
                await asyncio.sleep(0)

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


async def _cancel_video_task(session_id: str):
    old_task = video_tasks.pop(session_id, None)
    if old_task and not old_task.done():
        old_task.cancel()
        try:
            await old_task
        except (asyncio.CancelledError, Exception):
            pass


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

    await _cancel_video_task(session_id)
    sessions.reset(session_id)
    pose_engine.reset()

    task = asyncio.create_task(stream_video_to_ws(session_id, str(temp_path)))
    video_tasks[session_id] = task

    return {"status": "started", "filename": file.filename}


@app.post("/api/stop-video/{session_id}")
async def stop_video(session_id: str):
    await _cancel_video_task(session_id)
    sessions.reset(session_id)
    pose_engine.reset()
    return {"status": "stopped"}


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("Starting UP-Fall & Le2i UAGF Web Agent Server...")
    print("Access locally: http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

