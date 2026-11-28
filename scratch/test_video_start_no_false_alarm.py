import asyncio
import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from fastapi import UploadFile

import app as web_app
from pose_engine import PoseEngine
from uagf_adapter import UAGFAdapter
from session_manager import SessionManager
from event_store import EventStore
from notifier import DemoNotifier


def test_session_reset_on_video_upload():
    print("\n=== Test 1: Same-session reset when uploading a new video after an active fall ===")
    sid = "test_upload_reset_sess"
    s = web_app.sessions.get(sid)
    # Simulate dirty state from a previous fallen video
    fallen_pose = np.zeros((17, 3), dtype=np.float32)
    fallen_pose[:, 2] = 0.9
    fallen_pose[0, :2] = [0.20, 0.82]
    fallen_pose[5, :2] = [0.30, 0.83]
    fallen_pose[6, :2] = [0.30, 0.87]
    fallen_pose[11, :2] = [0.55, 0.84]
    fallen_pose[12, :2] = [0.55, 0.88]
    for _ in range(300):
        s.frames.append(fallen_pose)
    s.active_fall = True
    s.risk = "HIGH"
    s.latest_prediction = {"label": "FALL", "fall_probability": 0.88, "adl_probability": 0.12}
    s.inference_counter = 299
    if hasattr(web_app.pose_engine.engine, "last_box"):
        web_app.pose_engine.engine.last_box = np.array([[10, 10, 100, 100]], dtype=np.float32)
        web_app.pose_engine.engine.frames_since_det = 5

    vpath = Path(r"scratch\uploads\bcdc2f724e5e_video (64).avi")
    if vpath.exists():
        async def _run():
            with open(vpath, "rb") as f:
                uf = UploadFile(filename="test_reset_video64.avi", file=io.BytesIO(f.read()))
                resp = await web_app.upload_and_play_video(sid, uf)
            assert resp["status"] == "started", resp
            s_after = web_app.sessions.get(sid)
            assert len(s_after.frames) == 0, f"Expected empty frames after upload, got {len(s_after.frames)}"
            assert s_after.active_fall is False, "Expected active_fall=False after upload"
            assert s_after.risk == "LOW", f"Expected risk=LOW after upload, got {s_after.risk}"
            assert s_after.latest_prediction == {}, f"Expected cleared latest_prediction, got {s_after.latest_prediction}"
            if hasattr(web_app.pose_engine.engine, "last_box"):
                assert web_app.pose_engine.engine.last_box is None, "Expected PoseEngine last_box reset"
            await web_app.stop_video(sid)

        asyncio.run(_run())
        temp_uploaded = Path(f"scratch/uploads/{sid}_test_reset_video64.avi")
        if temp_uploaded.exists():
            temp_uploaded.unlink()
        print("-> Test 1 PASSED: Upload and stop-video cleanly reset session and pose tracker state.", flush=True)


def run_video_range(pe, uagf, vpath, start_frame=1, end_frame=None):
    cap = cv2.VideoCapture(str(vpath))
    assert cap.isOpened(), f"Cannot open {vpath}"
    pe.reset()
    sm = SessionManager(uagf, EventStore(), DemoNotifier())
    sid = f"verify_{Path(vpath).stem}"
    falls = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        if end_frame and idx > end_frame:
            break
        h, w = frame.shape[:2]
        if w > 480:
            frame = cv2.resize(frame, (480, int(h * 480.0 / w)))
        pose = pe.infer(frame)
        res = sm.add_pose(sid, pose.keypoints)
        if res["event"] and res["event"].get("category") == "FALL":
            falls.append((idx, res["prediction"]["fall_probability"], res["prediction"].get("raw_label")))
    cap.release()
    return falls


def test_real_videos():
    pe = web_app.pose_engine
    uagf = web_app.uagf

    print("\n=== Test 2: Early-start false alarm prevention on real uploaded videos ===", flush=True)
    # 1. video (50): first 350 frames are walking in / normal ADL; real fall at 1850-1954
    v50 = Path(r"scratch\uploads\3217ab66d406_video (50).avi")
    if v50.exists():
        falls_early = run_video_range(pe, uagf, v50, end_frame=350)
        print(f"video (50) frames 1..350 falls: {falls_early}", flush=True)
        assert len(falls_early) == 0, f"False fall on video (50) start: {falls_early}"

    # 2. video (9): first 100 frames had false alarm at f=48 previously
    v9 = Path(r"scratch\uploads\6f9d2f81f91f_video (9).avi")
    if v9.exists():
        falls_v9 = run_video_range(pe, uagf, v9, end_frame=100)
        print(f"video (9) frames 1..100 falls: {falls_v9}", flush=True)
        assert len(falls_v9) == 0, f"False fall on video (9) start: {falls_v9}"

    # 3. video (53): first 100 frames
    v53 = Path(r"scratch\uploads\a31b36321071_video (53).avi")
    if v53.exists():
        falls_v53 = run_video_range(pe, uagf, v53, end_frame=100)
        print(f"video (53) frames 1..100 falls: {falls_v53}", flush=True)
        assert len(falls_v53) == 0, f"False fall on video (53) start: {falls_v53}"

    # 4. video (10): must NOT false-alarm in first 200 frames, MUST still detect real fall at ~280
    v10 = Path(r"scratch\uploads\bcdc2f724e5e_video (10).avi")
    if v10.exists():
        falls_v10 = run_video_range(pe, uagf, v10)
        print(f"video (10) full clip falls: {falls_v10}", flush=True)
        assert all(f >= 250 for f, _, _ in falls_v10) and len(falls_v10) >= 1, f"Unexpected video (10) falls: {falls_v10}"

    # 5. video (64): must NOT false-alarm in first 150 frames, MUST still detect real fall at ~200
    v64 = Path(r"scratch\uploads\bcdc2f724e5e_video (64).avi")
    if v64.exists():
        falls_v64 = run_video_range(pe, uagf, v64)
        print(f"video (64) full clip falls: {falls_v64}", flush=True)
        assert all(f >= 150 for f, _, _ in falls_v64) and len(falls_v64) >= 1, f"Unexpected video (64) falls: {falls_v64}"

    # 6. Subject1Activity1Trial1Camera2_fall.mp4: must NOT false-alarm in first 75 frames, MUST detect real fall
    s1_fall = Path(r"scratch\uploads\fd432a009fe3_Subject1Activity1Trial1Camera2_fall.mp4")
    if s1_fall.exists():
        falls_s1 = run_video_range(pe, uagf, s1_fall)
        print(f"Subject1 fall full clip falls: {falls_s1}", flush=True)
        assert all(f >= 75 for f, _, _ in falls_s1) and len(falls_s1) >= 1, f"Unexpected Subject1 falls: {falls_s1}"

    # 7. Subject1Activity6Trial1Camera2_adl.mp4: must NOT false-alarm in first 150 frames
    s1_adl = Path(r"scratch\uploads\fd432a009fe3_Subject1Activity6Trial1Camera2_adl.mp4")
    if s1_adl.exists():
        falls_adl = run_video_range(pe, uagf, s1_adl, end_frame=150)
        print(f"Subject1 ADL frames 1..150 falls: {falls_adl}", flush=True)
        assert len(falls_adl) == 0, f"False fall on Subject1 ADL: {falls_adl}"

    print("\nALL VIDEO START & REAL FALL VERIFICATION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    test_session_reset_on_video_upload()
    test_real_videos()
