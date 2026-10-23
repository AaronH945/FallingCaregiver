from __future__ import annotations
import os
import sys
import unittest
import numpy as np

# Ensure UTF-8 output on Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings
from event_store import EventStore
from notifier import DemoNotifier
from session_manager import SessionManager, SessionState
from agent.schemas import LLMResponse, FallEventContext
from agent.llm_client import LLMClient, MockLocalProvider, BaseLLMProvider, LLMClientError
from agent.policy_engine import PolicyEngine
from agent.fall_response_agent import FallResponseAgent

class FailingLLMProvider(BaseLLMProvider):
    """Simulates an offline / unreachable LLM provider."""
    def is_available(self) -> bool:
        return True

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMClientError("Network unreachable / Timeout / Auth Error (simulated)")

class MockUAGFAdapter:
    """Mock detector returning predetermined ADL or FALL probabilities."""
    def __init__(self, mode: str = "ADL", fall_p: float = 0.05):
        self.mode = mode
        self.fall_p = fall_p

    def predict(self, window: np.ndarray) -> dict:
        return {
            "label": self.mode,
            "fall_probability": self.fall_p,
            "adl_probability": 1.0 - self.fall_p,
            "decision_threshold": 0.70,
            "raw_label": f"MOCK_{self.mode}",
            "source": "MOCK",
        }

class TestAcceptanceScenarios(unittest.TestCase):
    def setUp(self):
        self.store = EventStore()
        self.notifier = DemoNotifier()
        self.detector = MockUAGFAdapter(mode="ADL", fall_p=0.05)
        self.sessions = SessionManager(self.detector, self.store, self.notifier)
        
        # Test LLM client with local mock provider
        self.mock_llm_provider = MockLocalProvider(model_name="mock-gpt-4o-mini")
        self.llm_client = LLMClient(provider=self.mock_llm_provider, enabled=True, model_name="mock-gpt-4o-mini")
        self.policy_engine = PolicyEngine(self.notifier)
        self.agent = FallResponseAgent(self.llm_client, self.policy_engine, self.store)

    def test_scenario_a_normal_adl(self):
        """TEST A: Normal ADL -> No voice warning, no notification, monitoring continues."""
        print("\n--- Running TEST A: Normal ADL ---")
        session_id = "test_adl_001"
        self.detector.mode = "ADL"
        self.detector.fall_p = 0.05

        # Feed 20 frames of valid upright pose in the center
        upright_pose = np.zeros((17, 3), dtype=np.float32)
        upright_pose[:, 0] = 0.5
        upright_pose[:, 2] = 0.9
        # Shoulders at y=0.3, hips at y=0.6, head at y=0.1
        upright_pose[5:7, 1] = 0.3
        upright_pose[11:13, 1] = 0.6
        upright_pose[0, 1] = 0.1

        res = None
        for _ in range(20):
            res = self.sessions.add_pose(session_id, upright_pose)

        self.assertIsNotNone(res)
        self.assertEqual(res["prediction"]["label"], "ADL")
        self.assertFalse(res["active_fall"])
        self.assertEqual(res["risk"], "LOW")
        self.assertIsNone(res["voice_prompt"])
        self.assertEqual(len(res["notifications"]), 0)
        print("[PASS] TEST A PASSED: Normal ADL monitored without alerts or notifications.")

    def test_scenario_b_fall_and_safe(self):
        """TEST B: FALL + SAFE ('我沒事') -> intent=SAFE, no notification, continue monitoring."""
        print("\n--- Running TEST B: FALL + SAFE ('我沒事') ---")
        session_id = "test_fall_safe_002"
        self.detector.mode = "FALL"
        self.detector.fall_p = 0.92

        prone_pose = np.zeros((17, 3), dtype=np.float32)
        prone_pose[:, 0] = 0.5  # centered in frame
        prone_pose[:, 2] = 0.9
        prone_pose[:, 1] = 0.8  # Body flat near floor

        res = None
        had_voice_prompt = False
        for _ in range(15):
            res = self.sessions.add_pose(session_id, prone_pose)
            if res.get("voice_prompt"):
                had_voice_prompt = True

        self.assertTrue(res["active_fall"])
        self.assertTrue(had_voice_prompt, "Voice prompt should have fired when fall was first detected")

        # User replies: "我沒事"
        context = self.sessions.get_event_context(session_id)
        chat_res = self.agent.handle_user_message(session_id, "我沒事", context)

        self.assertEqual(chat_res.intent, "SAFE")
        self.assertEqual(chat_res.intent_source, "RULE")  # Fast-path rule
        self.assertEqual(chat_res.risk, "LOW")
        self.assertEqual(len(chat_res.notifications), 0)
        self.assertFalse(self.policy_engine.evaluate(context, "SAFE").active_fall)
        print("[PASS] TEST B PASSED: FALL + SAFE handled deterministically via RULE, alarms cleared.")

    def test_scenario_c_fall_and_help(self):
        """TEST C: FALL + HELP ('我起不來，請幫我') -> intent=HELP, risk increases, notification triggered."""
        print("\n--- Running TEST C: FALL + HELP ('我起不來，請幫我') ---")
        session_id = "test_fall_help_003"
        self.detector.mode = "FALL"
        self.detector.fall_p = 0.95

        prone_pose = np.zeros((17, 3), dtype=np.float32)
        prone_pose[:, 0] = 0.5
        prone_pose[:, 2] = 0.9
        prone_pose[:, 1] = 0.85

        for _ in range(15):
            self.sessions.add_pose(session_id, prone_pose)

        context = self.sessions.get_event_context(session_id)
        chat_res = self.agent.handle_user_message(session_id, "我起不來，請幫我", context)

        self.assertEqual(chat_res.intent, "HELP")
        self.assertEqual(chat_res.intent_source, "RULE")  # Fast-path rule for immobility/help
        self.assertIn(chat_res.risk, {"HIGH", "EMERGENCY"})
        self.assertGreater(len(chat_res.notifications), 0)
        # Check simulated types
        types = [n["type"] for n in chat_res.notifications]
        self.assertIn("SIMULATED_SMS", types)
        self.assertIn("SIMULATED_PHONE_CALL", types)
        print(f"[PASS] TEST C PASSED: HELP recognized, risk={chat_res.risk}, {len(chat_res.notifications)} notifications triggered.")

    def test_scenario_d_ambiguous_language_llm(self):
        """TEST D: Ambiguous language ('我有點痛，但我應該可以起來') -> LLM invoked, returns SAFE/UNCERTAIN, no direct emergency from LLM."""
        print("\n--- Running TEST D: Ambiguous language via LLM ---")
        session_id = "test_ambig_004"
        self.detector.mode = "FALL"
        self.detector.fall_p = 0.88

        prone_pose = np.zeros((17, 3), dtype=np.float32)
        prone_pose[:, 0] = 0.5
        prone_pose[:, 2] = 0.9
        prone_pose[:, 1] = 0.8
        for _ in range(15):
            self.sessions.add_pose(session_id, prone_pose)

        context = self.sessions.get_event_context(session_id)
        user_msg = "我有點痛，但我應該可以自己起來"

        # Rule parser should NOT claim this ambiguous mixed message
        rule_intent, _ = self.agent.classify_rule_intent(user_msg)
        self.assertIsNone(rule_intent, "Ambiguous language must NOT be matched by simple rule parser!")

        chat_res = self.agent.handle_user_message(session_id, user_msg, context)
        self.assertEqual(chat_res.intent_source, "LLM", "Intent source must be LLM for ambiguous input!")
        self.assertIn(chat_res.intent, {"SAFE", "UNCERTAIN"})
        self.assertIsNotNone(chat_res.message)
        print(f"[PASS] TEST D PASSED: LLM used for ambiguous message -> intent={chat_res.intent}, source={chat_res.intent_source}, reply='{chat_res.message}'")

    def test_scenario_e_no_response_timeout(self):
        """TEST E: NO RESPONSE timeout -> intent_source=TIMEOUT, intent=NO_RESPONSE, policy engine decides escalation."""
        print("\n--- Running TEST E: NO RESPONSE Timeout ---")
        session_id = "test_timeout_005"
        self.detector.mode = "FALL"
        self.detector.fall_p = 0.94

        prone_pose = np.zeros((17, 3), dtype=np.float32)
        prone_pose[:, 0] = 0.5
        prone_pose[:, 2] = 0.9
        prone_pose[:, 1] = 0.85
        for _ in range(15):
            self.sessions.add_pose(session_id, prone_pose)

        context = self.sessions.get_event_context(session_id)
        self.assertFalse(context["monitoring"]["recovery_detected"])

        timeout_res = self.agent.handle_no_response(session_id, context)
        self.assertEqual(timeout_res.intent, "NO_RESPONSE")
        self.assertEqual(timeout_res.intent_source, "TIMEOUT")
        self.assertEqual(timeout_res.risk, "HIGH")
        self.assertEqual(timeout_res.state, "EMERGENCY")
        self.assertGreater(len(timeout_res.notifications), 0)
        print(f"[PASS] TEST E PASSED: Deterministic NO_RESPONSE timeout evaluated -> state={timeout_res.state}, risk={timeout_res.risk}, {len(timeout_res.notifications)} notifications.")

    def test_scenario_f_llm_offline_fallback(self):
        """TEST F: LLM OFFLINE -> Disconnected API -> Fallback to deterministic rules, monitoring loop does not crash."""
        print("\n--- Running TEST F: LLM Offline Fallback ---")
        failing_provider = FailingLLMProvider()
        offline_llm_client = LLMClient(provider=failing_provider, enabled=True, model_name="gpt-4o-offline")
        resilient_agent = FallResponseAgent(offline_llm_client, self.policy_engine, self.store)

        session_id = "test_offline_006"
        context = self.sessions.get_event_context(session_id)

        # Ambiguous message that would normally call LLM
        user_msg = "我有點痛，但我應該可以自己起來"
        
        # Must not raise exception!
        chat_res = resilient_agent.handle_user_message(session_id, user_msg, context)

        self.assertEqual(chat_res.intent_source, "FALLBACK")
        self.assertIn(chat_res.intent, {"SAFE", "HELP", "UNKNOWN", "UNCERTAIN"})
        self.assertIsNotNone(chat_res.message)
        self.assertEqual(offline_llm_client.status, "Error")
        print(f"[PASS] TEST F PASSED: LLM failure gracefully handled -> status={offline_llm_client.status}, intent_source={chat_res.intent_source}, reply='{chat_res.message}'")

    def test_scenario_g_timeout_rgb_screenshot_analysis(self):
        """TEST G: 20s TIMEOUT WITH RGB SCREENSHOT -> Vision AI evaluates if person is lying on ground."""
        print("\n--- Running TEST G: 20s Timeout with RGB Screenshot Analysis ---")
        session_id = "test_vision_007"
        s = self.sessions.get(session_id)
        s.active_fall = True
        s.voice_answered = False

        # Simulate a mock image payload
        dummy_b64 = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
        context = self.sessions.get_event_context(session_id)

        # Agent with mock vision provider
        mock_provider = MockLocalProvider()
        vision_llm = LLMClient(provider=mock_provider, enabled=True)
        agent = FallResponseAgent(vision_llm, self.policy_engine, self.store)

        timeout_res = agent.handle_no_response(session_id, context, image_b64=dummy_b64)
        self.assertEqual(timeout_res.intent, "NO_RESPONSE")
        self.assertEqual(timeout_res.intent_source, "VISION_AI")
        self.assertIsNotNone(timeout_res.visual_analysis)
        self.assertTrue(timeout_res.visual_analysis.is_lying_on_ground)
        self.assertEqual(timeout_res.state, "EMERGENCY")
        self.assertIn("AI 視覺畫面研判", timeout_res.message)
        print(f"[PASS] TEST G PASSED: Vision analysis detected lying on ground -> state={timeout_res.state}, message='{timeout_res.message[:60]}...'")

if __name__ == "__main__":
    unittest.main()
