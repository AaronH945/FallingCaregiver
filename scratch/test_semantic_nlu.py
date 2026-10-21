import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from session_manager import SessionManager
from event_store import EventStore
from notifier import DemoNotifier
from agent_service import AgentService

class DummyDetector:
    def predict(self, raw_window):
        return {"label": "ADL", "fall_probability": 0.1, "decision_threshold": 0.7}

def main():
    store = EventStore()
    notifier = DemoNotifier()
    detector = DummyDetector()
    sm = SessionManager(detector, store, notifier)
    agent = AgentService(sm)

    test_cases = [
        # (Input text, Expected Intent)
        # --- SAFE: Daily activities / picking items / stretching / resting ---
        ("我在地上撿筆啦，不用大驚小怪", "SAFE"),
        ("剛才眼鏡掉地上，我蹲著撿而已", "SAFE"),
        ("只是鞋帶掉了蹲下來綁，別緊張", "SAFE"),
        ("我在客廳做瑜珈拉筋", "SAFE"),
        ("我坐在地上看電視休息一下", "SAFE"),
        ("在擦地板啦，沒有摔倒", "SAFE"),
        
        # --- SAFE: Explicit rejection of emergency escalation ---
        ("不要叫救護車，我沒事", "SAFE"),
        ("不用通報，我自己可以站起來", "SAFE"),
        ("別叫人！我很好", "SAFE"),
        ("不需要叫醫生，我好得很", "SAFE"),

        # --- SAFE: Self recovery / reassurance ---
        ("我自己站得起來，不用幫忙", "SAFE"),
        ("我已經站起來了，沒事", "SAFE"),
        ("只是滑了一下但有站穩，虛驚一場", "SAFE"),
        ("一點都不痛，我很好", "SAFE"),
        ("OK啦，我沒問題", "SAFE"),

        # --- HELP: Immobility / Unable to stand ---
        ("我的腳卡住了動不了", "HELP"),
        ("跌倒起不來，全身無力", "HELP"),
        ("我爬不起來了，快來人", "HELP"),
        ("站不起來，請幫幫我", "HELP"),

        # --- HELP: Physical injury / pain ---
        ("好痛好痛，骨頭好像斷了", "HELP"),
        ("撞到頭流血了，需要幫忙", "HELP"),
        ("閃到腰了，完全爬不起來", "HELP"),

        # --- HELP: Acute illness / dizziness ---
        ("頭好暈，眼前一片黑", "HELP"),
        ("胸口好痛喘不過氣", "HELP"),

        # --- HELP: Direct call ---
        ("快幫我叫救護車！", "HELP"),
        ("快打119，我撐不住了", "HELP"),
        ("快通知我兒子來", "HELP"),

        # --- INQUIRY ---
        ("現在跌倒風險是多少？", "INQUIRY"),
        ("剛剛有通報紀錄嗎？", "INQUIRY"),
    ]

    print("=== Testing Semantic NLU Classifier across diverse phrases ===")
    failed = 0
    for text, expected in test_cases:
        intent, reason = agent.classify_intent_and_reason(text)
        status = "✅ PASS" if intent == expected else "❌ FAIL"
        if intent != expected:
            failed += 1
        print(f"[{status}] Text: \"{text}\" -> Intent: {intent} (Reason: {reason})")

    print(f"\nTotal: {len(test_cases)}, Failed: {failed}")
    assert failed == 0, f"{failed} test cases failed!"
    print("=== ALL 24 SEMANTIC NLU TESTS PASSED! ===")

if __name__ == "__main__":
    main()
