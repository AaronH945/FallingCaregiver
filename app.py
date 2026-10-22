
from __future__ import annotations
import uuid
import base64
import shutil
import asyncio
from typing import Dict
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
from agent_service import AgentService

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
)

pose_engine = PoseEngine()
uagf = UAGFAdapter()
store = EventStore()
notifier = DemoNotifier()
sessions = SessionManager(
    uagf,
    store,
    notifier
)
agent = AgentService(
    sessions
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

@app.post("/api/chat")
def chat(
    req: ChatRequest
):
    return agent.chat(
        req.session_id,
        req.text
    )

@app.post("/api/respond")
def respond_endpoint(
    req: RespondRequest
):
    text = "我沒事" if req.status in {"ok", "safe"} else "我需要幫忙"
    return agent.chat(
        req.session_id,
        text
    )

@app.post("/api/no-response/{session_id}")
def no_response(
    session_id: str
):
    return sessions.no_response(
        session_id
    )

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
                continue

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

            pose = pose_engine.infer(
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
        await ws.send_json({"error": "Cannot open video file with OpenCV"})
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 60:
        fps = 25.0
    frame_delay = 1.0 / fps

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)))

            pose = pose_engine.infer(frame)
            analysis = sessions.add_pose(session_id, pose.keypoints)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

            await ws.send_json({
                "pose_detected": pose.detected,
                "keypoints": pose.display_points,
                "connections": COCO17_CONNECTIONS,
                "frame_width": int(frame.shape[1]),
                "frame_height": int(frame.shape[0]),
                "frame_image": frame_b64,
                **analysis,
            })

            await asyncio.sleep(frame_delay)

        await ws.send_json({
            "video_finished": True,
            "summary": "影片已播畢。"
        })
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
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

