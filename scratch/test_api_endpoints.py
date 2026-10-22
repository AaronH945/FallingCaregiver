import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import app, create_session, get_agent_status, chat, no_response, get_events, ChatRequest

def test_endpoints():
    print("Testing /api/session...")
    sess = create_session()
    sid = sess["session_id"]
    print(f"Session created: {sid}")

    print("Testing /api/agent-status...")
    status = get_agent_status(sid)
    print("Agent status:", status)
    assert "llm_status" in status
    assert "provider" in status
    assert "model" in status

    print("Testing /api/chat with RULE-based intent '我沒事'...")
    res = chat(ChatRequest(session_id=sid, text="我沒事"))
    print("Chat response (我沒事):", res)
    assert res["intent"] == "SAFE"
    assert res["intent_source"] == "RULE"

    print("Testing /api/chat with ambiguous input '我有點痛，但是可以自己起來'...")
    res = chat(ChatRequest(session_id=sid, text="我有點痛，但是可以自己起來"))
    print("Chat response (ambiguous):", res)
    assert res["intent"] in {"SAFE", "UNCERTAIN", "HELP", "UNKNOWN"}
    # Check that API key is NEVER exposed in response
    assert "api_key" not in res and "LLM_API_KEY" not in str(res)

    print("Testing /api/no-response/{session_id}...")
    res = no_response(sid)
    print("No-response:", res)

    print("Testing /api/events...")
    events = get_events(sid)["events"]
    print(f"Recorded events for session: {len(events)}")
    if events:
        latest = events[0]
        print("Latest audit log fields:", {
            k: latest[k] for k in ["event_id", "category", "probability", "intent", "intent_source", "llm_model"] if k in latest
        })

    print("[ALL FASTAPI API ENDPOINTS VERIFIED SUCCESSFULLY!]")

if __name__ == "__main__":
    test_endpoints()

