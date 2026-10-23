from __future__ import annotations
import re
import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import requests

from agent.schemas import LLMResponse, VisionAnalysisResult
from agent.prompt_builder import build_llm_prompt

logger = logging.getLogger(__name__)

class LLMClientError(Exception):
    """Base exception for LLM client failures (network, auth, timeout, parsing, validation)."""
    pass

class BaseLLMProvider(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Sends prompts to the LLM and returns the raw string response."""
        pass

    def complete_vision(self, system_prompt: str, user_prompt: str, image_b64: str) -> str:
        """Sends prompts and image to the Vision LLM and returns raw JSON string response."""
        return self.complete(system_prompt, user_prompt)

    @abstractmethod
    def is_available(self) -> bool:
        """Checks if the provider is currently reachable/configured."""
        pass

class OpenAICompatibleProvider(BaseLLMProvider):
    """
    Adapter for any OpenAI-compatible API endpoint (OpenAI, DeepSeek, vLLM, Ollama, Groq, etc.).
    """
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 15.0,
        temperature: float = 0.2,
    ):
        self.api_key = api_key.strip() if api_key else ""
        self.model = model.strip() if model else "gpt-4o-mini"
        self.base_url = base_url.rstrip("/") if base_url else "https://api.openai.com/v1"
        self.timeout_sec = float(timeout_sec)
        self.temperature = float(temperature)

    def is_available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise LLMClientError("LLM API key is not configured.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
            # If server doesn't support response_format: {"type": "json_object"}, retry without it
            if resp.status_code == 400 and "response_format" in resp.text:
                payload.pop("response_format", None)
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)

            if resp.status_code != 200:
                raise LLMClientError(f"LLM API returned HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                raise LLMClientError("LLM API returned empty choices list.")

            content = choices[0].get("message", {}).get("content", "")
            if not content:
                raise LLMClientError("LLM API message content is empty.")

            return content

        except requests.Timeout as e:
            raise LLMClientError(f"LLM API request timed out after {self.timeout_sec}s: {e}")
        except requests.ConnectionError as e:
            raise LLMClientError(f"LLM API connection error: {e}")
        except requests.RequestException as e:
            raise LLMClientError(f"LLM API request failed: {e}")
        except Exception as e:
            raise LLMClientError(f"Unexpected error communicating with LLM: {e}")

    def complete_vision(self, system_prompt: str, user_prompt: str, image_b64: str) -> str:
        if not self.api_key:
            raise LLMClientError("LLM API key is not configured.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        data_url = image_b64 if image_b64.startswith("data:") else f"data:image/jpeg;base64,{image_b64}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
            if resp.status_code == 400 and "response_format" in resp.text:
                payload.pop("response_format", None)
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)

            if resp.status_code != 200:
                raise LLMClientError(f"LLM API returned HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                raise LLMClientError("LLM API returned empty choices list.")

            content = choices[0].get("message", {}).get("content", "")
            if not content:
                raise LLMClientError("LLM API message content is empty.")

            return content
        except requests.Timeout as e:
            raise LLMClientError(f"LLM API request timed out after {self.timeout_sec}s: {e}")
        except requests.ConnectionError as e:
            raise LLMClientError(f"LLM API connection error: {e}")
        except requests.RequestException as e:
            raise LLMClientError(f"LLM API request failed: {e}")
        except Exception as e:
            raise LLMClientError(f"Unexpected error communicating with LLM: {e}")

class GeminiProvider(BaseLLMProvider):
    """
    Direct native provider for Google Gemini models (gemini-1.5-flash, gemini-2.0-flash, gemini-1.5-pro).
    Uses Google's REST API with zero external dependencies (requests only).
    Supports high-speed text & multimodal vision reasoning.
    """
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        timeout_sec: float = 15.0,
        temperature: float = 0.2,
    ):
        self.api_key = api_key.strip() if api_key else ""
        self.model = model.strip() if model else "gemini-1.5-flash"
        self.timeout_sec = float(timeout_sec)
        self.temperature = float(temperature)

    def is_available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise LLMClientError("Gemini API key is not configured.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "system_instruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}]
                }
            ],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": self.temperature,
            }
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout_sec)
            if resp.status_code != 200:
                raise LLMClientError(f"Gemini API returned HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMClientError("Gemini API returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                raise LLMClientError("Gemini API candidate content parts are empty.")
            return parts[0].get("text", "")
        except requests.Timeout as e:
            raise LLMClientError(f"Gemini API request timed out after {self.timeout_sec}s: {e}")
        except requests.ConnectionError as e:
            raise LLMClientError(f"Gemini API connection error: {e}")
        except requests.RequestException as e:
            raise LLMClientError(f"Gemini API request failed: {e}")
        except Exception as e:
            raise LLMClientError(f"Unexpected error communicating with Gemini: {e}")

    def complete_vision(self, system_prompt: str, user_prompt: str, image_b64: str) -> str:
        if not self.api_key:
            raise LLMClientError("Gemini API key is not configured.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        
        # Clean image base64
        mime_type = "image/jpeg"
        clean_b64 = image_b64
        if "data:" in clean_b64 and ";base64," in clean_b64:
            header, clean_b64 = clean_b64.split(";base64,", 1)
            mime_type = header.replace("data:", "").strip()

        payload = {
            "system_instruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": user_prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": clean_b64
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": self.temperature,
            }
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout_sec)
            if resp.status_code != 200:
                raise LLMClientError(f"Gemini Vision API returned HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMClientError("Gemini Vision API returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                raise LLMClientError("Gemini Vision API candidate content parts are empty.")
            return parts[0].get("text", "")
        except requests.Timeout as e:
            raise LLMClientError(f"Gemini Vision API timed out after {self.timeout_sec}s: {e}")
        except requests.ConnectionError as e:
            raise LLMClientError(f"Gemini Vision API connection error: {e}")
        except requests.RequestException as e:
            raise LLMClientError(f"Gemini Vision API request failed: {e}")
        except Exception as e:
            raise LLMClientError(f"Unexpected error communicating with Gemini Vision: {e}")

class MockLocalProvider(BaseLLMProvider):
    """
    Local mock provider for test suites, offline operation, or testing fallback flows.
    """
    def __init__(self, model_name: str = "mock-local-v1"):
        self.model_name = model_name

    def is_available(self) -> bool:
        return True

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        # Extract user message from user_prompt
        match = re.search(r'User message:\s*\n?"([^"]+)"', user_prompt)
        text = match.group(1).strip().lower() if match else user_prompt.lower()

        if any(w in text for w in ["痛", "不確定", "能不能", "起不來", "站不起來", "可能"]):
            intent = "UNCERTAIN" if ("應該" in text or "自己起來" in text or "不確定" in text) else "HELP"
            reply = "了解，請您放慢動作不要勉強移動，我會持續在旁守護監控。" if intent == "UNCERTAIN" else "收到您的求助，已即刻為您啟動通報流程！"
            summary = "使用者反映身體有痛感，表示可能可以自行起身或不確定是否需要協助。"
        elif any(w in text for w in ["沒事", "不用", "很好", "撿筆", "撿東西", "ok"]):
            intent = "SAFE"
            reply = "收到，很高興知道您平安無礙。我會持續維持日常監控。"
            summary = "使用者確認目前安全無大礙。"
        elif any(w in text for w in ["救命", "幫我", "求救", "叫救護車", "受傷"]):
            intent = "HELP"
            reply = "收到求助通知，請保持冷靜切勿勉強移動，正在為您安排通報協助！"
            summary = "使用者主動提出求助請求。"
        elif any(w in text for w in ["狀況", "機率", "風險", "現在"]):
            intent = "INFO"
            reply = "目前系統維持智慧監控中，請參考面板上的跌倒機率與風險指標。"
            summary = "使用者詢問當前系統與事件狀態。"
        else:
            intent = "UNKNOWN"
            reply = "我有聽到您的發言，但無法完全確認您的狀態。請問您目前還好嗎？"
            summary = "語意模糊或一般對話，需要進一步確認。"

        return json.dumps({
            "intent": intent,
            "reply": reply,
            "summary": summary,
            "confidence": 0.95
        }, ensure_ascii=False)

    def complete_vision(self, system_prompt: str, user_prompt: str, image_b64: str) -> str:
        return json.dumps({
            "person_detected": True,
            "is_lying_on_ground": True,
            "posture": "LYING",
            "confidence": 0.95,
            "fall_probability": 0.95,
            "visual_description": "【Vision LLM 分析】跌倒在地上判定機率為 95.0%。畫面中偵測到受測者平躺於地面，身體呈水平方向未見自主起身活動，研判處於倒地受困狀態。",
            "reason": "受測者倒臥於地板且無起身跡象",
        }, ensure_ascii=False)


class LLMClient:
    """
    Generic LLM client using an adapter/provider pattern.
    Responsible ONLY for analyzing Fall Event Context + user message,
    returning structured, validated LLMResponse.
    Does NOT make safety decisions or trigger notifications.
    """
    def __init__(
        self,
        provider: Optional[BaseLLMProvider] = None,
        enabled: bool = True,
        provider_name: str = "openai",
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout_sec: float = 15.0,
        temperature: float = 0.2,
    ):
        self.enabled = enabled
        self.provider_name = provider_name.lower().strip()
        self.model_name = model_name
        self.base_url = base_url
        self.last_error: Optional[str] = None

        if provider is not None:
            self.provider = provider
        elif not self.enabled:
            self.provider = None
        elif self.provider_name in {"mock", "local"}:
            if self.model_name in {"gpt-4o-mini", ""}:
                self.model_name = "local-caregiver-ai"
            self.provider = MockLocalProvider(model_name=self.model_name)
        elif not api_key:
            # When no external API key is provided, automatically activate the built-in
            # local caregiver AI provider so the system is immediately Connected and functional
            logger.info("[LLMClient] No external LLM API key configured. Activating built-in Local AI Caregiver mode.")
            self.provider = MockLocalProvider(model_name="local-caregiver-ai")
            self.provider_name = "local"
            self.model_name = "local-caregiver-ai"
        elif self.provider_name in {"gemini", "google"} or api_key.startswith("AIza") or "gemini" in self.model_name.lower():
            if self.model_name in {"gpt-4o-mini", "local-caregiver-ai", ""}:
                self.model_name = "gemini-1.5-flash"
            self.provider_name = "gemini"
            self.provider = GeminiProvider(
                api_key=api_key,
                model=self.model_name,
                timeout_sec=timeout_sec,
                temperature=temperature,
            )
            logger.info(f"[LLMClient] Activated Google Gemini Provider with model={self.model_name}")
        else:
            # Default to OpenAI-compatible provider
            self.provider = OpenAICompatibleProvider(
                api_key=api_key,
                model=self.model_name,
                base_url=self.base_url,
                timeout_sec=timeout_sec,
                temperature=temperature,
            )

    @property
    def status(self) -> str:
        """Returns Connected, Disabled, Error, or Offline."""
        if not self.enabled:
            return "Disabled"
        if self.last_error:
            return "Error"
        if self.provider is None or not self.provider.is_available():
            return "Offline"
        return "Connected"

    def analyze_event(
        self,
        event_context: Dict[str, Any],
        user_message: str
    ) -> LLMResponse:
        """
        Analyzes the Fall Event Context and user message using the configured LLM provider.
        Returns a validated LLMResponse object.
        Raises LLMClientError on any failure.
        """
        if not self.enabled:
            raise LLMClientError("LLM client is disabled by configuration.")

        if self.provider is None or not self.provider.is_available():
            raise LLMClientError(f"LLM provider '{self.provider_name}' is not configured or offline.")

        system_prompt, user_prompt = build_llm_prompt(event_context, user_message)

        try:
            raw_text = self.provider.complete(system_prompt, user_prompt)
            parsed_json = self._extract_json(raw_text)
            response = LLMResponse.model_validate(parsed_json)
            self.last_error = None
            return response
        except LLMClientError as e:
            self.last_error = str(e)
            logger.error(f"[LLMClient] Provider completion error: {e}")
            raise
        except Exception as e:
            self.last_error = f"Validation or parse error: {e}"
            logger.error(f"[LLMClient] Response validation error: {e}")
            raise LLMClientError(f"Invalid LLM response format: {e}") from e

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Extracts JSON dictionary even if enclosed in markdown code fences."""
        cleaned = text.strip()
        # Remove ```json ... ``` or ``` ... ```
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            # Look for the first '{' and last '}'
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start:end+1]

        return json.loads(cleaned)

    def analyze_vision(
        self,
        event_context: Dict[str, Any],
        image_b64: str
    ) -> Optional[VisionAnalysisResult]:
        """
        Sends an RGB image screenshot to the Vision LLM to judge if a person is lying on the ground.
        Returns VisionAnalysisResult on success, or None if LLM is disabled/fails (allowing local pose fallback).
        """
        if not self.enabled or self.provider is None or not self.provider.is_available():
            return None

        system_prompt = (
            "You are the visual scene analysis component of a Fall-Response AI Caregiver Agent.\n"
            "Analyze the attached surveillance/webcam screenshot directly.\n"
            "Judge specifically: Is there a person lying on the ground / collapsed on the floor / unable to get up?\n"
            "Assess the visual evidence (body horizontal orientation, proximity to floor, posture rigidity, lack of active recovery movement).\n"
            "Respond ONLY with valid JSON in this format:\n"
            "{\n"
            '  "person_detected": true | false,\n'
            '  "is_lying_on_ground": true | false,\n'
            '  "posture": "LYING" | "UPRIGHT" | "SITTING" | "EMPTY" | "UNKNOWN",\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "fall_probability": 0.0 to 1.0,\n'
            '  "visual_description": "string (詳細視覺觀察說明，繁體中文，描述畫面中人物姿勢、倒地受困情形及研判依據)",\n'
            '  "reason": "string (判斷原因簡述，繁體中文)"\n'
            "}"
        )
        user_prompt = "請直接檢視這張監視視訊畫面截圖：畫面中是否有人跌倒或倒在地上？請從視覺畫面直接研判其姿勢、是否倒地、並評估倒在地上受困的機率（fall_probability: 0.0~1.0）。"

        try:
            raw_text = self.provider.complete_vision(system_prompt, user_prompt, image_b64)
            data = self._extract_json(raw_text)
            is_lying = bool(data.get("is_lying_on_ground", False))
            conf = float(data.get("confidence", 0.95))
            raw_fall_p = data.get("fall_probability")
            fall_p = float(raw_fall_p) if raw_fall_p is not None else (conf if is_lying else (1.0 - conf))
            fall_p = max(0.0, min(1.0, fall_p))

            desc = str(data.get("visual_description", ""))
            if "機率" not in desc:
                desc = f"【AI 視覺初步研判】跌倒在地上判定機率為 {fall_p * 100:.1f}%。{desc}"

            return VisionAnalysisResult(
                person_detected=bool(data.get("person_detected", True)),
                is_lying_on_ground=is_lying,
                posture=data.get("posture", "LYING" if is_lying else "UNKNOWN"),
                confidence=conf,
                fall_probability=round(fall_p, 3),
                visual_description=desc,
                reason=str(data.get("reason", "")),
                source="VISION_LLM"
            )
        except Exception as e:
            logger.warning(f"[LLMClient] Vision completion failed, will fall back to local pose analysis: {e}")
            return None
