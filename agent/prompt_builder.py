from __future__ import annotations
import json
from typing import Dict, Any, Tuple
from agent.schemas import FallEventContext

SYSTEM_PROMPT = """You are the language understanding component of a fall-response AI agent.

You do not determine whether a fall occurred.
The UAGF model already provides the fall-detection result.

Your task is only to:
1. understand the user's response,
2. classify the intent,
3. generate a short appropriate reply,
4. summarize the event context.

Allowed intent values:
SAFE, HELP, UNCERTAIN, INFO, UNKNOWN.

Examples:

'我沒事'
→ SAFE

'不用幫忙'
→ SAFE

'幫我'
→ HELP

'我起不來'
→ HELP

'我很痛，不確定能不能起來'
→ UNCERTAIN

'現在發生什麼事？'
→ INFO

If uncertain, choose UNKNOWN or UNCERTAIN.

Never claim that you independently detected a fall.
Never change the fall probability.
Never decide whether emergency services should be contacted.
Never instruct the system to directly call emergency services.

Return valid JSON only."""

def build_llm_prompt(event_context: Dict[str, Any] | FallEventContext, user_message: str) -> Tuple[str, str]:
    """
    Builds the compact structured context and user prompt for the external LLM.
    Ensures that no raw video, raw frames, or full skeleton arrays are sent.
    """
    if isinstance(event_context, FallEventContext):
        ctx = event_context.model_dump()
    elif isinstance(event_context, dict):
        ctx = event_context
    else:
        ctx = {}

    event_id = ctx.get("event_id", "FALL_UNKNOWN")
    state = ctx.get("state", "VOICE_CHECK")
    
    detection = ctx.get("detection", {})
    fall_p = float(detection.get("fall_probability", 0.0))
    adl_p = float(detection.get("adl_probability", 1.0))
    threshold = float(detection.get("decision_threshold", 0.70))
    
    monitoring = ctx.get("monitoring", {})
    ground_sec = float(monitoring.get("ground_duration_sec", 0.0))
    movement = str(monitoring.get("movement_level", "LOW"))
    recovery = bool(monitoring.get("recovery_detected", False))
    
    risk = ctx.get("risk", {})
    risk_level = str(risk.get("level", "LOW"))

    user_prompt = f"""Current event:
- event_id: {event_id}
- state: {state}
- P(FALL): {fall_p:.2f}
- P(ADL): {adl_p:.2f}
- threshold: {threshold:.2f}
- risk: {risk_level}
- ground duration: {ground_sec:.1f} sec
- movement: {movement}
- recovery: {str(recovery).lower()}

User message:
"{user_message.strip()}"

Respond ONLY with a JSON object strictly following this format:
{{
  "intent": "SAFE" | "HELP" | "UNCERTAIN" | "INFO" | "UNKNOWN",
  "reply": "string (Short empathetic user-facing reply in Traditional Chinese)",
  "summary": "string (Short concise explanation of event status in Traditional Chinese)",
  "confidence": 0.0 to 1.0
}}"""

    return SYSTEM_PROMPT, user_prompt
