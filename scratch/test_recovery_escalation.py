import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from session_manager import SessionManager
from event_store import EventStore
from notifier import DemoNotifier

class MockDetector:
    def predict(self, raw_window):
        return {
            "label": "FALL",
            "fall_probability": 0.88,
            "adl_probability": 0.12,
            "raw_label": "FALL",
            "decision_threshold": 0.55,
        }

def make_standing_pose():
    # COCO-17: 0: nose, 5,6: shoulders, 11,12: hips, 13,14: knees, 15,16: ankles
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = 0.9  # high confidence
    
    # Standing upright in normalized [0, 1] coords:
    # Nose near top
    pose[0, :2] = [0.5, 0.20]
    # Shoulders
    pose[5, :2] = [0.45, 0.32]
    pose[6, :2] = [0.55, 0.32]
    # Hips
    pose[11, :2] = [0.46, 0.58]
    pose[12, :2] = [0.54, 0.58]
    # Knees
    pose[13, :2] = [0.46, 0.75]
    pose[14, :2] = [0.54, 0.75]
    # Ankles
    pose[15, :2] = [0.46, 0.90]
    pose[16, :2] = [0.54, 0.90]
    return pose

def make_fallen_pose():
    # Fallen / lying horizontal on floor
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = 0.9
    
    # Lying down horizontally near bottom of frame:
    # Nose
    pose[0, :2] = [0.20, 0.82]
    # Shoulders
    pose[5, :2] = [0.30, 0.83]
    pose[6, :2] = [0.30, 0.87]
    # Hips
    pose[11, :2] = [0.55, 0.84]
    pose[12, :2] = [0.55, 0.88]
    # Knees & ankles stretched out horizontally
    pose[13, :2] = [0.70, 0.85]
    pose[14, :2] = [0.70, 0.89]
    pose[15, :2] = [0.85, 0.86]
    pose[16, :2] = [0.85, 0.90]
    return pose

def main():
    store = EventStore()
    notifier = DemoNotifier()
    detector = MockDetector()
    sm = SessionManager(detector, store, notifier)

    print("=== Test 1: Fall detected -> 30s timeout -> Subject STILL on ground ===")
    session_id = "test_fall_unrecovered"
    s = sm.get(session_id)
    s.active_fall = True
    s.latest_prediction = {
        "label": "FALL",
        "fall_probability": 0.88,
        "decision_threshold": 0.55,
    }
    # Buffer has fallen poses
    fallen = make_fallen_pose()
    for _ in range(15):
        s.frames.append(fallen)

    res1 = sm.no_response(session_id)
    print("Recovered:", res1.get("recovered"))
    print("Notifications count:", len(res1.get("notifications", [])))
    print("Message:", res1.get("message"))
    assert res1.get("recovered") is False, "Should NOT be marked recovered!"
    assert len(res1.get("notifications", [])) > 0, "Should trigger emergency escalation!"
    print("-> Test 1 PASSED: Correctly escalated to emergency when unrecovered.\n")

    print("=== Test 2: Fall detected -> 30s timeout -> Subject STOOD UP (Recovered) ===")
    session_id2 = "test_fall_recovered"
    s2 = sm.get(session_id2)
    s2.active_fall = False  # cleared after standing up
    s2.latest_prediction = {
        "label": "ADL",
        "fall_probability": 0.05,
        "decision_threshold": 0.55,
    }
    standing = make_standing_pose()
    for _ in range(15):
        s2.frames.append(standing)

    res2 = sm.no_response(session_id2)
    print("Recovered:", res2.get("recovered"))
    print("Notifications count:", len(res2.get("notifications", [])))
    print("Message:", res2.get("message"))
    assert res2.get("recovered") is True, "Should be marked recovered!"
    assert len(res2.get("notifications", [])) == 0, "Should NOT trigger emergency escalation!"
    print("-> Test 2 PASSED: Correctly avoided emergency escalation when subject recovered.\n")

    print("=== Test 3: Fall detected -> User replied '我沒事' (SAFE) ===")
    session_id3 = "test_voice_safe"
    s3 = sm.get(session_id3)
    s3.active_fall = True
    for _ in range(15):
        s3.frames.append(fallen)
    voice_res = sm.handle_voice_intent(session_id3, "SAFE")
    print("Voice response message:", voice_res.get("message"))
    # Now check 30s no_response
    res3 = sm.no_response(session_id3)
    print("No response call after SAFE:", res3.get("message"), "Notifications:", len(res3.get("notifications", [])))
    assert len(res3.get("notifications", [])) == 0, "Should NOT trigger escalation if voice answered SAFE!"
    print("-> Test 3 PASSED: Correctly handled voice SAFE response.\n")

    print("=== ALL TESTS PASSED! ===")

if __name__ == "__main__":
    main()
