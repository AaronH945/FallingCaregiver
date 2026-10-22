from __future__ import annotations
from typing import Literal, Optional, List, Dict, Any
from pydantic import BaseModel, Field

IntentType = Literal["SAFE", "HELP", "UNCERTAIN", "INFO", "UNKNOWN", "NO_RESPONSE"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "EMERGENCY"]
StateName = Literal["IDLE", "MONITORING", "FALL_DETECTED", "VOICE_CHECK", "POST_FALL_MONITOR", "EMERGENCY"]
IntentSource = Literal["RULE", "LLM", "TIMEOUT", "FALLBACK"]

class EventDetectionContext(BaseModel):
    model: str = "UAGF"
    dataset: str = "Le2i"
    adl_probability: float = 1.0
    fall_probability: float = 0.0
    decision_threshold: float = 0.70

class EventMonitoringContext(BaseModel):
    ground_duration_sec: float = 0.0
    movement_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    recovery_detected: bool = False

class EventRiskContext(BaseModel):
    level: RiskLevel = "LOW"

class EventVoiceContext(BaseModel):
    previous_intent: Optional[str] = None

class FallEventContext(BaseModel):
    event_id: str
    session_id: Optional[str] = None
    state: StateName = "VOICE_CHECK"
    detection: EventDetectionContext = Field(default_factory=EventDetectionContext)
    monitoring: EventMonitoringContext = Field(default_factory=EventMonitoringContext)
    risk: EventRiskContext = Field(default_factory=EventRiskContext)
    voice: EventVoiceContext = Field(default_factory=EventVoiceContext)

class LLMResponse(BaseModel):
    intent: Literal["SAFE", "HELP", "UNCERTAIN", "INFO", "UNKNOWN"]
    reply: str
    summary: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

class PolicyDecision(BaseModel):
    decision: str
    target_risk: RiskLevel
    target_state: StateName
    active_fall: bool
    recovery_detected: bool
    notifications: List[Dict[str, Any]] = Field(default_factory=list)
    message: str = ""

class AgentChatResponse(BaseModel):
    intent: str
    intent_source: IntentSource
    reason: Optional[str] = None
    message: str
    summary: Optional[str] = None
    risk: str
    state: str
    notifications: List[Dict[str, Any]] = Field(default_factory=list)
    listen: bool = False
    llm_model: Optional[str] = None
    confidence: float = 1.0

class AgentStatus(BaseModel):
    llm_enabled: bool
    llm_status: Literal["Connected", "Disabled", "Error", "Offline"]
    provider: str
    model: str
    base_url: Optional[str] = None
    last_intent: Optional[str] = None
    last_intent_source: Optional[str] = None
    state: str = "IDLE"
    risk: str = "LOW"
    error_message: Optional[str] = None
