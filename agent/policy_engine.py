from __future__ import annotations
from typing import Dict, Any, List, Optional
from notifier import DemoNotifier
from agent.schemas import PolicyDecision, RiskLevel, StateName

class PolicyEngine:
    """
    Deterministic safety and emergency policy engine.
    The LLM intent is an INPUT to this engine, not the final emergency decision.
    Ensures safety critical invariants:
    - Fall probability, ground duration, motion, recovery posture, and intent determine final state.
    - LLM never directly executes emergency actions.
    """
    def __init__(self, notifier: DemoNotifier):
        self.notifier = notifier

    def evaluate(
        self,
        event_context: Dict[str, Any],
        intent: str,
        reason: str = "",
        session_id: str = "default",
    ) -> PolicyDecision:
        detection = event_context.get("detection", {})
        fall_p = float(detection.get("fall_probability", 0.0))
        threshold = float(detection.get("decision_threshold", 0.70))

        monitoring = event_context.get("monitoring", {})
        ground_sec = float(monitoring.get("ground_duration_sec", 0.0))
        recovery_detected = bool(monitoring.get("recovery_detected", False))

        current_risk: RiskLevel = event_context.get("risk", {}).get("level", "LOW")
        current_state: StateName = event_context.get("state", "MONITORING")

        intent = intent.upper().strip()

        # 1. SAFE INTENT
        if intent == "SAFE":
            target_risk: RiskLevel = "LOW"
            target_state: StateName = "POST_FALL_MONITOR"
            active_fall = False
            msg_reason = reason or "您表示目前平安無礙"
            message = f"收到，{msg_reason}。已解除跌倒警報，維持持續守護監控。"
            return PolicyDecision(
                decision="RESOLVE_SAFE",
                target_risk=target_risk,
                target_state=target_state,
                active_fall=active_fall,
                recovery_detected=True,
                notifications=[],
                message=message,
            )

        # 2. HELP INTENT
        if intent == "HELP":
            # Escalate risk to HIGH or EMERGENCY based on ground time & fall probability
            if ground_sec >= 20.0 or fall_p >= 0.95:
                target_risk = "EMERGENCY"
            else:
                target_risk = "HIGH"

            target_state = "EMERGENCY"
            active_fall = True
            cause = reason or "使用者表示身體不適或需要協助"
            actions = self.notifier.simulate(session_id, target_risk, cause)
            message = f"收到求助通知（{cause}），已即刻啟動緊急通報聯絡人與 119 流程！"

            return PolicyDecision(
                decision="ESCALATE_EMERGENCY",
                target_risk=target_risk,
                target_state=target_state,
                active_fall=active_fall,
                recovery_detected=False,
                notifications=actions,
                message=message,
            )

        # 3. UNCERTAIN INTENT
        if intent == "UNCERTAIN":
            target_state = "POST_FALL_MONITOR"
            active_fall = True
            # Escalate risk if prolonged ground time
            if ground_sec >= 20.0:
                target_risk = "HIGH"
                actions = self.notifier.simulate(
                    session_id,
                    "HIGH",
                    "使用者身體微恙/不確定能否起身，且倒地時間逾20秒"
                )
                message = "收到您的反映。由於倒地時間較長，系統已主動通知緊急聯絡人予以關注，請保持冷靜切勿勉強移動。"
                decision = "ESCALATE_UNCERTAIN_PROLONGED"
            else:
                target_risk = "MEDIUM" if current_risk in {"LOW", "MEDIUM"} else current_risk
                actions = []
                message = "了解您的狀況，請不要著急或勉強起身。我會持續在旁守護監控，若感到不適或無法起身，請隨時告訴我。"
                decision = "MAINTAIN_OBSERVATION"

            return PolicyDecision(
                decision=decision,
                target_risk=target_risk,
                target_state=target_state,
                active_fall=active_fall,
                recovery_detected=False,
                notifications=actions,
                message=message,
            )

        # 4. DETERMINISTIC NO RESPONSE TIMEOUT
        if intent == "NO_RESPONSE":
            if recovery_detected:
                target_risk = "LOW"
                target_state = "MONITORING"
                active_fall = False
                message = "20秒內未收到語音回覆，但經姿態辨識受測者已自行起身恢復活動（ADL），維持持續監控，暫不啟動緊急通報。"
                return PolicyDecision(
                    decision="RESOLVE_AUTO_RECOVERED",
                    target_risk=target_risk,
                    target_state=target_state,
                    active_fall=active_fall,
                    recovery_detected=True,
                    notifications=[],
                    message=message,
                )
            else:
                target_risk = "HIGH"
                target_state = "EMERGENCY"
                active_fall = True
                image = event_context.get("image")
                visual_judgment = event_context.get("visual_judgment")
                visual_analysis = event_context.get("visual_analysis") or {}
                fall_p = visual_analysis.get("fall_probability", 0.95)
                actions = self.notifier.simulate(
                    session_id,
                    "HIGH",
                    "跌倒後20秒無回應且未起身恢復活動（疑似倒地受困）",
                    image=image,
                    visual_judgment=visual_judgment,
                    fall_probability=fall_p,
                )
                message = "20秒內未收到語音回覆，且經姿態辨識受測者跌倒後尚未恢復活動（疑似倒地受困無法起身），已升級啟動緊急通報流程！"
                return PolicyDecision(
                    decision="ESCALATE_TIMEOUT_UNRESPONSIVE",
                    target_risk=target_risk,
                    target_state=target_state,
                    active_fall=active_fall,
                    recovery_detected=False,
                    notifications=actions,
                    message=message,
                )


        # 5. INFO INTENT
        if intent == "INFO":
            message = (
                f"目前跌倒機率約 {fall_p:.0%}，"
                f"風險等級為 {current_risk}。"
                f"{'目前有進行中的跌倒事件。' if event_context.get('active_fall', False) else '目前沒有進行中的跌倒事件。'}"
            )
            return PolicyDecision(
                decision="STATUS_REPORT",
                target_risk=current_risk,
                target_state=current_state,
                active_fall=bool(event_context.get("active_fall", False)),
                recovery_detected=recovery_detected,
                notifications=[],
                message=message,
            )

        # 6. UNKNOWN / AMBIGUOUS INTENT
        message = (
            "我有聽到您的發言，但無法確認您目前的身體狀況。"
            "請問您有受傷或起不來嗎？可直接告訴我「我在休息沒事」或「需要叫人幫忙」。"
        )
        return PolicyDecision(
            decision="RETRY_VOICE_CHECK",
            target_risk=current_risk,
            target_state="VOICE_CHECK",
            active_fall=bool(event_context.get("active_fall", False)),
            recovery_detected=recovery_detected,
            notifications=[],
            message=message,
        )
