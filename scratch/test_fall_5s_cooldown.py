import sys
import time
from pathlib import Path
import numpy as np

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from session_manager import SessionManager
from event_store import EventStore
from notifier import DemoNotifier

class MockDetector:
    def __init__(self, label="FALL", p_fall=0.88):
        self.label = label
        self.p_fall = p_fall

    def predict(self, raw_window):
        return {
            "label": self.label,
            "fall_probability": self.p_fall,
            "adl_probability": 1.0 - self.p_fall,
            "raw_label": self.label,
            "decision_threshold": 0.55,
        }

def make_fallen_pose():
    # Lying down horizontally near bottom of frame
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = 0.9
    pose[0, :2] = [0.20, 0.82]   # Nose
    pose[5, :2] = [0.30, 0.83]   # Shoulder L
    pose[6, :2] = [0.30, 0.87]   # Shoulder R
    pose[11, :2] = [0.55, 0.84]  # Hip L
    pose[12, :2] = [0.55, 0.88]  # Hip R
    pose[13, :2] = [0.70, 0.85]  # Knee L
    pose[14, :2] = [0.70, 0.89]  # Knee R
    pose[15, :2] = [0.85, 0.85]  # Ankle L
    pose[16, :2] = [0.85, 0.89]  # Ankle R
    return pose

def main():
    print("=== Testing 5-Second Fall Alert Cooldown ===")
    detector = MockDetector(label="FALL", p_fall=0.88)
    store = EventStore()
    notifier = DemoNotifier()
    sm = SessionManager(detector, store, notifier)

    session_id = f"test_cooldown_{int(time.time())}"
    pose = make_fallen_pose()

    # Step 1: Prime buffer with min_frames - 1 (9 frames)
    for _ in range(9):
        sm.add_pose(session_id, pose)

    # Frame 10: Initial Fall Detection at t=0
    res1 = sm.add_pose(session_id, pose)
    print("Frame 10 (Initial Fall Detection):")
    print(f"  active_fall: {res1['active_fall']}")
    print(f"  voice_prompt: {res1['voice_prompt']}")
    print(f"  event: {res1['event']}")

    assert res1["active_fall"] is True, "Must activate fall on initial detection"
    assert res1["voice_prompt"] == "偵測到您可能跌倒，您還好嗎？", "Must emit initial voice prompt"
    assert res1["event"] is not None and res1["event"].get("new") is True, "Must create new event"

    # Step 2: Continuous fall frames at t=0.5s, 1.0s, 2.0s while active_fall is True
    for step in range(1, 4):
        res = sm.add_pose(session_id, pose)
        print(f"Frame {15 + step} (Continuous Fall in progress):")
        print(f"  active_fall: {res['active_fall']}, voice_prompt: {res['voice_prompt']}, event: {res['event']}")
        assert res["voice_prompt"] is None, f"Must NOT re-emit voice prompt during active fall (step {step})"
        assert res["event"] is None, f"Must NOT re-emit new event during active fall (step {step})"

    # Step 3: User answers "我沒事" at t=1.0s, clearing active_fall to False
    safe_out = sm.handle_voice_intent(session_id, "SAFE", "在地上撿筆沒事")
    print("User answered SAFE:")
    print(f"  summary: {safe_out['message']}")
    sess_state = sm.get(session_id)
    assert sess_state.active_fall is False, "Active fall must be cleared on SAFE"

    # Step 4: Video continues sending FALL frames at t=1.5s, t=2.5s (within 5 seconds of initial alert)
    for step in range(5):
        res = sm.add_pose(session_id, pose)
        print(f"Frame {20 + step} (Fall frame within 5s cooldown window):")
        print(f"  active_fall: {res['active_fall']}, voice_prompt: {res['voice_prompt']}, event: {res['event']}")
        assert res["voice_prompt"] is None, f"5s cooldown must suppress voice_prompt! Got: {res['voice_prompt']}"
        assert res["event"] is None, f"5s cooldown must suppress new event! Got: {res['event']}"

    # Step 5: Simulate time passing past 5.0 seconds
    print("Simulating passage of 5.1 seconds since initial fall...")
    sess_state.last_fall_alert_time -= 5.2

    # Step 6: Now a new fall occurs after the 5s cooldown
    res_after = sm.add_pose(session_id, pose)
    print("Frame after 5.1s cooldown:")
    print(f"  active_fall: {res_after['active_fall']}")
    print(f"  voice_prompt: {res_after['voice_prompt']}")
    print(f"  event: {res_after['event']}")

    assert res_after["active_fall"] is True, "New fall after 5s cooldown should activate fall"
    assert res_after["voice_prompt"] == "偵測到您可能跌倒，您還好嗎？", "New fall after 5s cooldown should emit voice prompt"
    assert res_after["event"] is not None and res_after["event"].get("new") is True, "New fall should create event"

    print("\n✅ ALL 5-SECOND COOLDOWN TESTS PASSED!")

if __name__ == "__main__":
    main()
