import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as web_app


class DummyWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, data):
        self.messages.append(data)


async def run_ws_video(vpath: str, sid: str):
    ws = DummyWebSocket()
    web_app.active_websockets[sid] = ws
    web_app.sessions.reset(sid)
    web_app.pose_engine.reset()
    await web_app.stream_video_to_ws(sid, vpath)
    web_app.active_websockets.pop(sid, None)
    return ws.messages


async def main():
    print("=== Testing real stream_video_to_ws on video (64).avi ===")
    msgs64 = await run_ws_video(r"scratch\uploads\499709640477_video (64).avi", "ws_test_64")
    falls64 = [(i, m.get("prediction", {}).get("fall_probability"), m.get("voice_prompt"))
               for i, m in enumerate(msgs64) if m.get("event") or m.get("voice_prompt")]
    max_p64 = max((m.get("prediction", {}).get("fall_probability", 0.0) for m in msgs64), default=0.0)
    finished64 = any(m.get("video_finished") for m in msgs64)
    missing_rgb64 = sum(1 for m in msgs64 if not m.get("video_finished") and not m.get("frame_image"))
    print(f"video (64): msgs={len(msgs64)}, missing_rgb={missing_rgb64}, max_p={max_p64:.4f}, falls={falls64}, finished={finished64}", flush=True)
    assert finished64, "video (64) should finish"
    assert missing_rgb64 == 0, f"Every frame must carry frame_image! missing={missing_rgb64}"
    assert len(falls64) >= 1, f"Real fall in video (64) MUST trigger alarm! max_p={max_p64:.4f}"

    print("=== Testing real stream_video_to_ws on video (10).avi ===")
    msgs10 = await run_ws_video(r"scratch\uploads\bcdc2f724e5e_video (10).avi", "ws_test_10")
    falls10 = [(i, m.get("prediction", {}).get("fall_probability"), m.get("voice_prompt"))
               for i, m in enumerate(msgs10) if m.get("event") or m.get("voice_prompt")]
    max_p10 = max((m.get("prediction", {}).get("fall_probability", 0.0) for m in msgs10), default=0.0)
    missing_rgb10 = sum(1 for m in msgs10 if not m.get("video_finished") and not m.get("frame_image"))
    print(f"video (10): msgs={len(msgs10)}, missing_rgb={missing_rgb10}, max_p={max_p10:.4f}, falls={falls10}", flush=True)
    assert missing_rgb10 == 0, f"Every frame must carry frame_image! missing={missing_rgb10}"
    assert len(falls10) >= 1, f"Real fall in video (10) MUST trigger alarm! max_p={max_p10:.4f}"

    print("\n✅ REAL STREAM_VIDEO_TO_WS TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
