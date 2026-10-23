from __future__ import annotations
import re
import logging
from typing import Dict, Any, Optional, Tuple

from event_store import EventStore
from notifier import DemoNotifier
from agent.schemas import (
    AgentChatResponse,
    AgentStatus,
    FallEventContext,
    IntentSource,
    LLMResponse,
    VisionAnalysisResult
)
from agent.llm_client import LLMClient, LLMClientError
from agent.policy_engine import PolicyEngine
from agent.vision_analyzer import analyze_image_with_pose_engine

logger = logging.getLogger(__name__)

class FallResponseAgent:
    """
    Fall Response Agent coordinating:
    1. Deterministic Rule-Based Intent Parser (Fast path for obvious commands)
    2. External LLM Client (Natural language understanding for ambiguous input)
    3. Multimodal Vision Analyzer (Screenshot analysis when timeout occurs)
    4. LLM Failure Fallback (Never crashes monitoring loop)
    5. Deterministic Policy Engine (Safety-critical emergency actions)
    6. Event Store (Audit trail of every interaction)
    """

    def __init__(
        self,
        llm_client: LLMClient,
        policy_engine: PolicyEngine,
        store: EventStore,
        pose_engine: Optional[Any] = None,
    ):
        self.llm_client = llm_client
        self.policy_engine = policy_engine
        self.store = store
        self.pose_engine = pose_engine
        self.last_status = AgentStatus(
            llm_enabled=llm_client.enabled,
            llm_status=llm_client.status, # type: ignore
            provider=llm_client.provider_name,
            model=llm_client.model_name,
            base_url=llm_client.base_url,
            state="IDLE",
            risk="LOW",
        )

    def classify_rule_intent(self, text: str) -> Tuple[Optional[str], str]:
        """
        High-confidence deterministic parser for obvious phrases.
        Returns (intent, reason) if confident, or (None, "") if ambiguous.
        Ambiguous inputs are routed to the external LLM.
        """
        raw = text.strip()
        t = re.sub(r"[\s\.,!?;:，。！？；：、～~]+", "", raw.lower())
        if not t:
            return "UNKNOWN", ""

        # Check for ambiguous mixed signals (e.g. pain + self-recovery)
        # Examples: "我有點痛，但是我應該可以自己起來", "有一點受傷不過我可以站"
        # When mixed signals exist, DO NOT use rule; route to LLM!
        has_pain = any(w in t for w in ["痛", "撞到", "摔", "受傷", "倒地", "暈"])
        has_maybe_self = any(w in t for w in ["應該可以", "可能可以", "自己起來", "自己站", "爬起來看看", "慢慢起", "不確定", "先緩緩"])
        if has_pain and has_maybe_self:
            return None, ""  # Delegate to LLM

        # 1. Obvious Emergency / Help negation (SAFE)
        negate_help_patterns = [
            r"(不要|不用|別|不需要|不必|無需)(叫|打|叫人|叫救護車|報警|通報|叫醫生|送醫|送醫院|通知)",
            r"(不用|不要|別|不需要|不必)(幫忙|協助|扶我|拉我|管我)",
        ]
        for pat in negate_help_patterns:
            if re.search(pat, t):
                return "SAFE", "使用者表示不需要緊急通報與協助"

        # 2. Obvious Immobility / Distress (HELP)
        immobility_terms = [
            "站不起來", "起不來", "爬不起來", "動不了", "動彈不得",
            "爬不動", "走不動", "沒力氣", "卡住了", "倒在地上起不來", "使不上力"
        ]
        if any(term in t for term in immobility_terms):
            return "HELP", "倒地受困且無法自行起身"

        # 3. Direct Help / Emergency Call (HELP)
        help_request_terms = [
            "救命", "救我", "救救我", "幫我", "幫幫我", "需要幫忙",
            "請幫我", "快來人", "有人在嗎", "快點來", "叫救護車",
            "快叫救護車", "打119", "打電話叫救護車", "叫醫生",
            "通知家人", "快叫人", "找人來", "來救我"
        ]
        if any(term in t for term in help_request_terms):
            return "HELP", "發出主動求助通知"

        # 4. Acute medical illness (HELP)
        acute_illness_terms = [
            "頭好暈", "眼前一片黑", "失去意識", "喘不過氣", "呼吸困難",
            "胸口痛", "心臟痛", "心絞痛", "快昏倒", "快暈倒"
        ]
        if any(term in t for term in acute_illness_terms):
            return "HELP", "急性生理不適"

        # 5. Clear Daily Activities / False Alarm (SAFE)
        adl_actions = [
            "在撿東西", "撿眼鏡", "撿手機", "撿筆", "撿鑰匙",
            "做瑜珈", "拉筋", "伸展", "做運動", "伏地挺身",
            "綁鞋帶", "擦地板", "拖地", "蹲著", "跪著",
            "坐著休息", "坐地上", "躺著休息", "看電視", "休息一下"
        ]
        if any(term in t for term in adl_actions):
            return "SAFE", "日常活動或非跌倒姿勢"

        # 6. Clear General Safety (SAFE)
        safe_general = [
            "我沒事", "沒事", "沒事啦", "沒事沒事", "我很好", "很好",
            "好得很", "平安", "安好", "沒問題", "沒大礙", "無大礙",
            "還好", "不用擔心", "別擔心", "ok", "okay", "fine"
        ]
        if any(term in t for term in safe_general):
            return "SAFE", "目前平安無礙"

        # 7. Clear Status Inquiry (INFO)
        inquiry_terms = ["現在狀況", "跌倒機率", "風險等級", "有跌倒嗎", "系統狀態", "歷史紀錄"]
        if any(term in t for term in inquiry_terms):
            return "INFO", "查詢系統狀態"

        # Ambiguous -> route to LLM
        return None, ""

    def fallback_parse(self, text: str) -> Tuple[str, str]:
        """
        Best-effort fallback classification when LLM is unavailable.
        """
        t = text.lower()
        if any(w in t for w in ["沒事", "不用", "很好", "撿", "正常", "ok"]):
            return "SAFE", "規則備援：平安無礙"
        if any(w in t for w in ["救命", "幫我", "起不來", "站不起來", "痛", "受傷"]):
            return "HELP", "規則備援：求助或受困"
        if any(w in t for w in ["狀況", "機率", "風險"]):
            return "INFO", "規則備援：查詢狀態"
        return "UNKNOWN", "語意不明確，備援為 UNKNOWN"

    def handle_user_message(
        self,
        session_id: str,
        user_message: str,
        event_context: Dict[str, Any]
    ) -> AgentChatResponse:
        """
        Full agent pipeline:
        Rule parser -> External LLM -> LLM Fallback -> Policy Engine -> Audit Store
        """
        raw_text = user_message.strip()
        intent: Optional[str] = None
        intent_source: IntentSource = "RULE"
        reason: str = ""
        llm_reply: Optional[str] = None
        summary: Optional[str] = None
        llm_model: Optional[str] = None
        confidence: float = 1.0

        # Step 1: Rule-based parser first
        rule_intent, rule_reason = self.classify_rule_intent(raw_text)
        if rule_intent is not None:
            intent = rule_intent
            reason = rule_reason
            intent_source = "RULE"
            llm_model = "RULE_BASED_PARSER"
            logger.info(f"[Agent] Fast rule hit for session {session_id}: intent={intent} ({reason})")
        else:
            # Step 2: Call External LLM for ambiguous language
            if self.llm_client.enabled:
                try:
                    logger.info(f"[Agent] Calling LLM client ({self.llm_client.model_name}) for: '{raw_text}'")
                    llm_res: LLMResponse = self.llm_client.analyze_event(event_context, raw_text)
                    intent = llm_res.intent
                    intent_source = "LLM"
                    llm_reply = llm_res.reply
                    summary = llm_res.summary
                    confidence = llm_res.confidence
                    llm_model = self.llm_client.model_name
                    reason = summary
                    logger.info(f"[Agent] LLM classified intent: {intent} (confidence: {confidence:.2f})")
                except LLMClientError as e:
                    logger.warning(f"[Agent] LLM call failed, falling back to rule-based fallback: {e}")
                    intent, reason = self.fallback_parse(raw_text)
                    intent_source = "FALLBACK"
                    llm_model = f"FALLBACK_ERROR: {str(e)[:50]}"
                except Exception as e:
                    logger.error(f"[Agent] Unexpected LLM error: {e}", exc_info=True)
                    intent, reason = self.fallback_parse(raw_text)
                    intent_source = "FALLBACK"
                    llm_model = f"FALLBACK_UNEXPECTED"
            else:
                # LLM disabled
                intent, reason = self.fallback_parse(raw_text)
                intent_source = "RULE"
                llm_model = "LLM_DISABLED"

        # Step 3: Run Policy Engine (LLM does not make emergency decisions)
        decision = self.policy_engine.evaluate(
            event_context=event_context,
            intent=intent,
            reason=reason,
            session_id=session_id
        )

        # Step 4: Determine final user-facing reply
        if llm_reply and intent in {"UNCERTAIN", "INFO", "UNKNOWN"}:
            final_message = llm_reply
        elif intent == "SAFE":
            final_message = decision.message
        elif intent == "HELP":
            # For HELP, prioritize clear safety instruction & notification notice
            final_message = decision.message
        else:
            final_message = llm_reply or decision.message

        # Determine if Web should re-open microphone / listening
        listen = (
            intent in {"UNCERTAIN", "UNKNOWN"} or
            (intent == "INFO" and "請告訴我" in final_message)
        )

        # Step 5: Store event audit log in database
        detection = event_context.get("detection", {})
        fall_p = float(detection.get("fall_probability", 0.0))
        adl_p = float(detection.get("adl_probability", 1.0))
        event_id = event_context.get("event_id", f"EVT_{session_id[:6]}")
        notif_state = "TRIGGERED" if decision.notifications else "NONE"

        try:
            self.store.add_extended(
                session_id=session_id,
                event_id=event_id,
                category="FALL" if decision.active_fall else "ADL",
                probability=fall_p,
                raw_label=f"{intent_source}:{intent}",
                risk=decision.target_risk,
                note=summary or reason or decision.decision,
                adl_probability=adl_p,
                fall_probability=fall_p,
                event_state=decision.target_state,
                risk_level=decision.target_risk,
                user_message=raw_text,
                intent=intent,
                intent_source=intent_source,
                llm_model=llm_model or "",
                agent_reply=final_message,
                notification_state=notif_state,
            )
        except Exception as e:
            logger.error(f"[Agent] Failed to write extended audit event: {e}")

        # Update cached status
        self.last_status = AgentStatus(
            llm_enabled=self.llm_client.enabled,
            llm_status=self.llm_client.status, # type: ignore
            provider=self.llm_client.provider_name,
            model=self.llm_client.model_name,
            base_url=self.llm_client.base_url,
            last_intent=intent,
            last_intent_source=intent_source,
            state=decision.target_state,
            risk=decision.target_risk,
            error_message=self.llm_client.last_error,
        )

        return AgentChatResponse(
            intent=intent,
            intent_source=intent_source,
            reason=reason,
            message=final_message,
            summary=summary,
            risk=decision.target_risk,
            state=decision.target_state,
            notifications=decision.notifications,
            listen=listen,
            llm_model=llm_model,
            confidence=confidence,
        )

    def handle_no_response(
        self,
        session_id: str,
        event_context: Dict[str, Any],
        image_b64: Optional[str] = None
    ) -> AgentChatResponse:
        """
        NO_RESPONSE timeout handler with RGB screenshot visual analysis.
        When an image screenshot is provided, it is evaluated by:
        1. Multimodal Vision LLM (if configured & available), or
        2. Local Computer Vision & Pose Engine (offline / real-time fallback)
        to judge whether a person is lying on the ground.
        """
        intent = "NO_RESPONSE"
        intent_source: IntentSource = "TIMEOUT"
        reason = "逾時無回覆且姿態尚未起身恢復"
        visual_res: Optional[VisionAnalysisResult] = None

        # Step 1: Perform RGB Screenshot Visual Analysis if image is provided
        if image_b64:
            # 1. Try external Multimodal Vision LLM
            if self.llm_client.enabled:
                try:
                    visual_res = self.llm_client.analyze_vision(event_context, image_b64)
                    if visual_res:
                        logger.info(f"[Agent] Vision LLM analyzed screenshot: is_lying={visual_res.is_lying_on_ground}")
                except Exception as e:
                    logger.warning(f"[Agent] Vision LLM error: {e}")

            # 2. Local Computer Vision & Pose Engine Fallback
            if visual_res is None and self.pose_engine is not None:
                try:
                    visual_res = analyze_image_with_pose_engine(image_b64, self.pose_engine)
                    logger.info(f"[Agent] Local Pose Engine analyzed screenshot: is_lying={visual_res.is_lying_on_ground}, posture={visual_res.posture}")
                except Exception as e:
                    logger.error(f"[Agent] Local pose analysis error: {e}")

        # Step 2: Integrate Visual Analysis into Event Context
        if image_b64:
            event_context["image"] = image_b64

        if visual_res is not None:
            intent_source = "VISION_AI"
            event_context["visual_analysis"] = visual_res.model_dump()
            event_context["visual_judgment"] = visual_res.visual_description

            if visual_res.is_lying_on_ground:
                # Confirmed person is lying on ground -> NOT recovered!
                event_context.setdefault("monitoring", {})["recovery_detected"] = False
                reason = visual_res.visual_description
            elif visual_res.person_detected and not visual_res.is_lying_on_ground:
                # Confirmed person is upright/standing -> Recovered!
                event_context.setdefault("monitoring", {})["recovery_detected"] = True
                reason = visual_res.visual_description
            else:
                reason = visual_res.visual_description

        # Step 3: Evaluate Safety Policy Decision
        decision = self.policy_engine.evaluate(
            event_context=event_context,
            intent=intent,
            reason=reason,
            session_id=session_id
        )

        # Refine decision message with visual context if screenshot was analyzed
        summary = "20秒逾時無回應"
        if visual_res is not None:
            fall_pct = (visual_res.fall_probability if visual_res.fall_probability is not None else visual_res.confidence) * 100.0
            if visual_res.is_lying_on_ground:
                decision.message = (
                    f"【AI 視覺畫面研判】20秒未收到語音回覆，已自動截取當前現場 RGB 畫面進行 AI 分析："
                    f"確認畫面中有人躺在地上尚未起身活動（跌倒判定機率：{fall_pct:.1f}%，疑似倒地受困）。已立即啟動緊急通報與救援流程！"
                )
                summary = f"20秒逾時無回應：經 RGB 截圖研判確認有人躺在地上 (跌倒機率: {fall_pct:.1f}%)，已升級緊急通報"
            elif visual_res.person_detected and not visual_res.is_lying_on_ground:
                decision.message = (
                    f"【AI 視覺畫面研判】20秒未收到語音回覆，經截取當前現場 RGB 畫面進行 AI 分析："
                    f"畫面中人員已自行起身恢復活動（跌倒機率僅 {fall_pct:.1f}%，常態 ADL 機率 {100.0 - fall_pct:.1f}%），確認目前無倒地受困危險，維持持續安全守護。"
                )
                summary = f"20秒逾時無回應：經 RGB 截圖研判人員已自行起身恢復活動 (跌倒機率: {fall_pct:.1f}%)，維持常態監控"
            else:
                decision.message = (
                    f"【AI 視覺畫面研判】20秒未收到語音回覆，經截取當前現場 RGB 畫面進行 AI 分析："
                    f"畫面中未見人員倒臥地上（跌倒機率: {fall_pct:.1f}%）。為確保安全，已記錄事件並持續監控。"
                )
                summary = f"20秒逾時無回應：已完成 RGB 畫面截圖視覺研判 (跌倒機率: {fall_pct:.1f}%)"

        detection = event_context.get("detection", {})
        if visual_res is not None:
            fall_p = float(visual_res.fall_probability if visual_res.fall_probability is not None else visual_res.confidence)
            adl_p = max(0.0, 1.0 - fall_p)
            detection["fall_probability"] = fall_p
            detection["adl_probability"] = adl_p
        else:
            fall_p = float(detection.get("fall_probability", 0.0))
            adl_p = float(detection.get("adl_probability", 1.0))

        event_id = event_context.get("event_id", f"EVT_{session_id[:6]}")
        notif_state = "TRIGGERED" if decision.notifications else "NONE"
        model_tag = visual_res.source if visual_res else "DETERMINISTIC_TIMER"

        try:
            self.store.add_extended(
                session_id=session_id,
                event_id=event_id,
                category="FALL" if decision.active_fall else "ADL",
                probability=fall_p,
                raw_label="TIMEOUT:RGB_VISION_ANALYZED" if visual_res else "TIMEOUT:NO_RESPONSE",
                risk=decision.target_risk,
                note=decision.decision,
                adl_probability=adl_p,
                fall_probability=fall_p,
                event_state=decision.target_state,
                risk_level=decision.target_risk,
                user_message="[TIMEOUT_NO_RESPONSE_RGB_CAPTURED]" if visual_res else "[TIMEOUT_NO_RESPONSE]",
                intent=intent,
                intent_source=intent_source,
                llm_model=model_tag,
                agent_reply=decision.message,
                notification_state=notif_state,
            )
        except Exception as e:
            logger.error(f"[Agent] Failed to write timeout audit event: {e}")

        self.last_status = AgentStatus(
            llm_enabled=self.llm_client.enabled,
            llm_status=self.llm_client.status, # type: ignore
            provider=self.llm_client.provider_name,
            model=self.llm_client.model_name,
            base_url=self.llm_client.base_url,
            last_intent=intent,
            last_intent_source=intent_source,
            state=decision.target_state,
            risk=decision.target_risk,
            error_message=self.llm_client.last_error,
        )

        return AgentChatResponse(
            intent=intent,
            intent_source=intent_source,
            reason=reason,
            message=decision.message,
            summary=summary,
            risk=decision.target_risk,
            state=decision.target_state,
            notifications=decision.notifications,
            listen=False,
            llm_model=model_tag,
            confidence=visual_res.confidence if visual_res else 1.0,
            visual_analysis=visual_res,
        )
