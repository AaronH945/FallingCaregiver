import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from session_manager import SessionManager, SessionState
from event_store import EventStore
from notifier import DemoNotifier

class MockDetector:
    def predict(self, raw_window):
        last_frame = raw_window[-1]
        cx = float(last_frame[:, 0].mean())
        torso_dy = float((last_frame[11, 1] + last_frame[12, 1]) / 2.0 - (last_frame[5, 1] + last_frame[6, 1]) / 2.0)
        # Edge entry: model confuses truncation and boundary entry as FALL
        if cx < 0.20:
            return {"label": "FALL", "fall_probability": 0.82, "adl_probability": 0.18, "raw_label": "FALL", "decision_threshold": 0.70}
        # In center walking upright: ADL
        if torso_dy > 0.10:
            return {"label": "ADL", "fall_probability": 0.15, "adl_probability": 0.85, "raw_label": "ADL", "decision_threshold": 0.70}
        # Fallen: FALL
        return {"label": "FALL", "fall_probability": 0.88, "adl_probability": 0.12, "raw_label": "FALL", "decision_threshold": 0.70}

def make_edge_entry_pose(x_center=0.03):
    # Upright person walking into the frame from left edge (x=0.03)
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = 0.85
    # Nose
    pose[0, :2] = [x_center, 0.22]
    # Shoulders
    pose[5, :2] = [max(0.01, x_center - 0.02), 0.35]
    pose[6, :2] = [x_center + 0.02, 0.35]
    # Hips
    pose[11, :2] = [max(0.01, x_center - 0.02), 0.58]
    pose[12, :2] = [x_center + 0.02, 0.58]
    # Knees
    pose[13, :2] = [max(0.01, x_center - 0.02), 0.75]
    pose[14, :2] = [x_center + 0.02, 0.75]
    # Ankles
    pose[15, :2] = [max(0.01, x_center - 0.02), 0.90]
    pose[16, :2] = [x_center + 0.02, 0.90]
    return pose

def make_fallen_pose():
    # Lying horizontally on floor in center
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = 0.90
    pose[0, :2] = [0.25, 0.85]
    pose[5, :2] = [0.35, 0.84]
    pose[6, :2] = [0.35, 0.88]
    pose[11, :2] = [0.60, 0.85]
    pose[12, :2] = [0.60, 0.89]
    return pose

def main():
    store = EventStore()
    notifier = DemoNotifier()
    detector = MockDetector()
    sm = SessionManager(detector, store, notifier)

    session_id = "test_edge_session"

    print("--- Phase 1: Empty room for 10 frames ---")
    empty_pose = np.zeros((17, 3), dtype=np.float32)
    for i in range(10):
        out = sm.add_pose(session_id, empty_pose)
    print("Empty room status:", out["prediction"]["label"])

    print("--- Phase 2: Person enters from left edge (x=0.02 -> 0.08) ---")
    edge_outputs = []
    for step, x in enumerate([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16]):
        pose = make_edge_entry_pose(x)
        res = sm.add_pose(session_id, pose)
        edge_outputs.append(res)
        print(f"Frame {step+1} (x={x:.2f}): label={res['prediction']['label']} ({res['prediction']['raw_label']}), active_fall={res['active_fall']}")

    # Verify that NO fall was triggered during edge entry!
    has_any_fall = any(o["active_fall"] or o["prediction"]["label"] == "FALL" for o in edge_outputs)
    print("\nWas any false alarm triggered during edge entry?", has_any_fall)
    assert not has_any_fall, "FAILED: Edge entry triggered a false alarm!"
    print("-> Edge entry test PASSED! No false alarm triggered.\n")

    print("--- Phase 3: Person reaches center (x=0.45) and then falls down ---")
    # Walk into center
    for _ in range(10):
        sm.add_pose(session_id, make_edge_entry_pose(0.45))
    # Person collapses to the ground and stays down
    fallen_pose = make_fallen_pose()
    fall_outputs = []
    for _ in range(10):
        fall_outputs.append(sm.add_pose(session_id, fallen_pose))
    has_fall = any(f["active_fall"] for f in fall_outputs)
    has_voice_prompt = any(f.get("voice_prompt") is not None for f in fall_outputs)
    print(f"Fall outputs: has_fall={has_fall}, has_voice_prompt={has_voice_prompt}")
    assert has_fall is True, "Genuine fall should be detected!"
    assert has_voice_prompt is True, "Voice prompt should be generated!"
    print("-> Genuine fall detection PASSED! Correctly detected fall after entry.")

if __name__ == "__main__":
    main()
