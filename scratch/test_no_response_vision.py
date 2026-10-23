import sys, os
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import cv2
import base64
from app import create_session, no_response, sessions, NoResponseRequest
from agent.vision_analyzer import analyze_pose_geometry

def make_test_image_b64(pose_type="lying"):
    # Create black canvas 480x640 with white background
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    if pose_type == "lying":
        # Draw a horizontal human silhouette on the floor
        cv2.circle(img, (160, 420), 25, (30, 30, 30), -1) # Head
        cv2.line(img, (185, 420), (380, 420), (30, 30, 30), 20) # Torso
        cv2.line(img, (380, 420), (540, 430), (30, 30, 30), 14) # Legs
    else:
        # Draw vertical human silhouette standing
        cv2.circle(img, (320, 100), 25, (30, 30, 30), -1)
        cv2.line(img, (320, 125), (320, 290), (30, 30, 30), 20)
        cv2.line(img, (320, 290), (320, 440), (30, 30, 30), 14)
    _, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

def test_no_response_vision():
    print("--- Testing /api/no-response with Screenshot ---")
    sess = create_session()
    sid = sess["session_id"]
    s = sessions.get(sid)
    s.active_fall = True
    s.voice_answered = False

    img_b64 = make_test_image_b64("lying")
    req = NoResponseRequest(image=img_b64)
    res = no_response(sid, req)

    print("Result with lying screenshot:")
    print("message:", res["message"])
    print("risk:", res["risk"])
    print("state:", res["state"])
    print("intent_source:", res.get("intent_source"))
    print("visual_analysis:", res.get("visual_analysis"))
    
    assert res["state"] == "EMERGENCY" or res["risk"] in {"HIGH", "EMERGENCY"}
    assert "AI 視覺" in res["message"] or "視覺" in res["message"]
    print("\n[SUCCESS] /api/no-response screenshot visual analysis successfully tested!")

if __name__ == "__main__":
    test_no_response_vision()
