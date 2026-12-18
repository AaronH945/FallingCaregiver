
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from time import monotonic
from typing import Dict, Optional
import numpy as np

from config import settings
from event_store import EventStore
from notifier import DemoNotifier
from uagf_adapter import UAGFAdapter

@dataclass
class SessionState:
    frames: deque
    active_fall: bool = False
    fall_started_at: Optional[float] = None
    last_label: str = "ADL"
    last_event_time: float = 0.0
    last_fall_alert_time: float = 0.0
    risk: str = "LOW"
    voice_answered: bool = False
    latest_summary: str = "尚未偵測到事件。"
    latest_prediction: dict = field(default_factory=dict)
    inference_counter: int = 0
    presence_streak: int = 0
    absence_streak: int = 0
    entering_mode: bool = False
    event_id: Optional[str] = None
    current_state: str = "IDLE"
    previous_intent: Optional[str] = None
    previous_intent_source: Optional[str] = None

class SessionManager:
    def __init__(
        self,
        detector: UAGFAdapter,
        store: EventStore,
        notifier: DemoNotifier
    ):
        self.detector = detector
        self.store = store
        self.notifier = notifier
        self.sessions: Dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            maxlen = settings.uagf_window_size or 300
            self.sessions[session_id] = SessionState(
                frames=deque(maxlen=maxlen)
            )
        return self.sessions[session_id]

    def reset(self, session_id: str) -> SessionState:
        """Reset transient stream/detection state when starting or switching a video/camera source."""
        maxlen = settings.uagf_window_size or 300
        self.sessions[session_id] = SessionState(
            frames=deque(maxlen=maxlen)
        )
        return self.sessions[session_id]

    def get_event_context(self, session_id: str) -> dict:
        """
        Builds the structured Fall Event Context sent to FallResponseAgent and LLM.
        Note: Does NOT include raw video or raw skeleton arrays.
        """
        s = self.get(session_id)
        now = monotonic()

        ground_time = 0.0
        if s.active_fall and s.fall_started_at is not None:
            ground_time = max(0.0, now - s.fall_started_at)

        pred = s.latest_prediction or {}
        fall_p = float(pred.get("fall_probability", 0.0))
        adl_p = float(pred.get("adl_probability", 1.0 - fall_p))
        threshold = float(settings.fall_threshold or pred.get("decision_threshold", 0.70))

        # Determine semantic state
        if s.risk in {"HIGH", "EMERGENCY"} and s.active_fall and (ground_time >= 20.0 or s.risk == "EMERGENCY"):
            state = "EMERGENCY"
        elif s.active_fall:
            state = "POST_FALL_MONITOR" if s.voice_answered else "VOICE_CHECK"

        elif len(s.frames) > 0:
            state = "MONITORING"
        else:
            state = "IDLE"
        s.current_state = state

        movement_level = self._compute_movement_level(s)
        recovery_detected = bool(self._is_posture_upright(s))

        active_model = self.detector.get_active_model() if hasattr(self.detector, "get_active_model") else {}
        dataset_label = str(
            pred.get("checkpoint_label")
            or pred.get("dataset")
            or active_model.get("label")
            or active_model.get("dataset")
            or "Le2i"
        )

        return {
            "event_id": s.event_id or f"EVT_{session_id[:6]}",
            "session_id": session_id,
            "state": state,
            "detection": {
                "model": "UAGF",
                "dataset": dataset_label,
                "adl_probability": round(adl_p, 4),
                "fall_probability": round(fall_p, 4),
                "decision_threshold": round(threshold, 4),
            },
            "monitoring": {
                "ground_duration_sec": round(ground_time, 1),
                "movement_level": movement_level,
                "recovery_detected": recovery_detected,
            },
            "risk": {
                "level": s.risk,
            },
            "voice": {
                "previous_intent": s.previous_intent,
            },
        }

    @staticmethod
    def _compute_movement_level(s: SessionState) -> str:
        """Computes recent movement level (LOW, MEDIUM, HIGH) from keypoint displacements."""
        if len(s.frames) < 3:
            return "LOW"
        recent = list(s.frames)[-5:]
        displacements = []
        for i in range(1, len(recent)):
            p1, p2 = recent[i-1], recent[i]
            if not isinstance(p1, np.ndarray) or not isinstance(p2, np.ndarray):
                continue
            if p1.shape == (17, 3) and p2.shape == (17, 3):
                vis = (p1[:, 2] > 0.2) & (p2[:, 2] > 0.2)
                if vis.sum() >= 4:
                    diff = np.linalg.norm(p2[vis, :2] - p1[vis, :2], axis=1)
                    displacements.append(float(diff.mean()))

        if not displacements:
            return "LOW"
        avg_disp = sum(displacements) / len(displacements)
        if avg_disp < 0.015:
            return "LOW"
        elif avg_disp < 0.05:
            return "MEDIUM"
        return "HIGH"


    def add_pose(self, session_id: str, pose: np.ndarray) -> dict:
        s = self.get(session_id)

        # Track person presence & transition from empty scene
        has_person = False
        if isinstance(pose, np.ndarray) and pose.shape == (17, 3):
            conf = pose[:, 2]
            has_person = bool((conf > 0.20).sum() >= 4)

        if not has_person:
            s.absence_streak += 1
            s.presence_streak = 0
            if not s.active_fall:
                s.latest_summary = "畫面中未偵測到人員。"
                pred = {
                    "label": "ADL",
                    "adl_probability": 1.0,
                    "fall_probability": 0.0,
                    "raw_label": "NO_PERSON",
                    "source": "WEB",
                }
                s.latest_prediction = pred
                return {
                    "prediction": pred,
                    "active_fall": False,
                    "risk": "LOW",
                    "ground_time_sec": 0.0,
                    "voice_prompt": None,
                    "event": None,
                    "notifications": [],
                    "summary": s.latest_summary,
                }
        else:
            # When someone just enters after room was empty (absence >= 4 frames),
            # or at the very start of a stream when person is near an edge:
            is_edge_now, _ = self._check_edge_condition(pose)
            if s.absence_streak >= 4 or (len(s.frames) == 0 and is_edge_now):
                # Clear stale empty frames to eliminate artificial zero-jump velocity transients
                s.frames.clear()
                s.entering_mode = True
                s.active_fall = False
            s.absence_streak = 0

            # Wait for hips to enter the frame before seeding an empty buffer from an edge-truncated pose,
            # because UAGF's normalize_joint falls back to center=(0,0) when both hips are missing.
            has_hips = isinstance(pose, np.ndarray) and pose.shape == (17, 3) and (
                pose[11, 2] > 0.20 or pose[12, 2] > 0.20
            )
            if len(s.frames) == 0 and is_edge_now and not has_hips:
                s.entering_mode = True
                s.latest_summary = "偵測到人員自畫面邊緣進入，等待完整姿態進入監控區域。"
                pred = {
                    "label": "ADL",
                    "adl_probability": 1.0,
                    "fall_probability": 0.0,
                    "raw_label": "BUFFERING_ENTRY",
                    "source": "WEB",
                }
                s.latest_prediction = pred
                return {
                    "prediction": pred,
                    "active_fall": False,
                    "risk": "LOW",
                    "ground_time_sec": 0.0,
                    "voice_prompt": None,
                    "event": None,
                    "notifications": [],
                    "summary": s.latest_summary,
                }

            s.presence_streak += 1
            if s.presence_streak >= 25:
                s.entering_mode = False

        s.frames.append(pose)
        s.inference_counter += 1

        if settings.uagf_window_size is None or settings.uagf_stride is None:
            return {
                "prediction": {
                    "label": "ADL",
                    "adl_probability": 1.0,
                    "fall_probability": 0.0,
                    "raw_label": "CONFIG_REQUIRED",
                    "source": "WEB",
                },
                "active_fall": False,
                "risk": "LOW",
                "ground_time_sec": 0.0,
                "voice_prompt": None,
                "event": None,
                "notifications": [],
                "summary": (
                    "尚未設定 UP-Fall UAGF 的 window size / stride。"
                    "請從原始專案複製設定後再進行推論。"
                ),
            }

        # UAGF's pad_or_reduce_300 zero-pads shorter sequences to 300 frames.
        # We only require a small minimum buffer (e.g. 15 frames ≈ 1.5s) to capture movement,
        # rather than artificially delaying inference for 300 frames (36 seconds).
        stride = settings.uagf_stride or 10
        min_frames = min(stride, 15)

        if len(s.frames) < min_frames:
            pred = {
                "label": "ADL",
                "adl_probability": 1.0,
                "fall_probability": 0.0,
                "raw_label": f"BUFFERING ({len(s.frames)}/{min_frames})",
                "source": "WEB",
            }
        elif s.inference_counter % stride != 0 and s.latest_prediction:
            pred = s.latest_prediction
        else:
            raw_window = np.asarray(s.frames, dtype=np.float32)
            pred = self.detector.predict(raw_window)

        s.latest_prediction = pred

        p = float(pred.get("fall_probability", 0.0))
        label = str(pred.get("label", "ADL"))
        now = monotonic()

        # Check edge entry & upright posture false alarm conditions
        is_edge, edge_reason = self._check_edge_condition(pose)
        is_upright = self._is_posture_upright(s, window=10)
        is_upright_recent = self._is_posture_upright(s, window=5)
        is_new_entry = s.entering_mode or (s.presence_streak < 25)
        suppressed = False

        if label == "FALL":
            # Suppress false fall alarms when:
            # 1. Person is upright while entering or near edge (walking in)
            # 2. Person newly entered scene and body is clipped by edge
            # 3. During startup/entry stabilization (< 40 frames), person is clearly standing upright
            should_suppress_edge = (
                ((is_edge or is_new_entry) and is_upright) or
                (is_new_entry and is_edge and s.presence_streak < 15)
            )
            in_startup_window = (len(s.frames) < 40) or (s.presence_streak < 40)
            should_suppress_upright = (
                (not s.active_fall) and in_startup_window and is_upright and is_upright_recent
            )

            if should_suppress_edge or should_suppress_upright:
                suppressed = True
                label = "ADL"
                pred["label"] = "ADL"
                if should_suppress_edge:
                    pred["raw_label"] = f"EDGE_ENTRY_SUPPRESSED ({edge_reason or 'ENTERING'})"
                    s.latest_summary = "偵測到人員自畫面邊緣進入，過濾邊緣干擾並維持正常監控。"
                else:
                    pred["raw_label"] = "UPRIGHT_POSTURE_SUPPRESSED"
                    s.latest_summary = "受測者目前為直立姿態，過濾短時誤判並維持正常監控。"
                pred["fall_probability"] = min(p, 0.35)
                pred["adl_probability"] = max(1.0 - pred["fall_probability"], 0.65)

        event = None
        voice_prompt = None

        if label == "FALL":
            # 5-second cooldown on fall alarms:
            # 當偵測到跌倒往後的 5 秒鐘內，不要再發出警報 (voice_prompt / new FALL event)
            cooldown_active = (now - s.last_fall_alert_time) < 5.0

            if not s.active_fall:
                if not cooldown_active:
                    s.active_fall = True
                    s.fall_started_at = now
                    s.last_fall_alert_time = now
                    s.voice_answered = False
                    s.risk = self._risk(p, 0.0)
                    s.event_id = f"FALL_{int(now * 1000) % 100000:05d}"
                    s.current_state = "VOICE_CHECK"

                    event_id = self.store.add(
                        session_id=session_id,
                        category="FALL",
                        probability=p,
                        raw_label=pred.get("raw_label", ""),
                        risk=s.risk,
                        note="UP-Fall UAGF detected fall candidate",
                    )

                    event = {
                        "id": event_id,
                        "category": "FALL",
                        "new": True,
                    }

                    voice_prompt = "偵測到您可能跌倒，您還好嗎？"
                    s.latest_summary = voice_prompt
                else:
                    # 5 秒冷卻期內，維持監控但不重複發出跌倒警報
                    ground_time = now - (s.fall_started_at or now)
                    s.risk = self._risk(p, ground_time)
                    s.latest_summary = f"跌倒警報冷卻中（5秒內不重複警報），目前風險等級 {s.risk}。"
            else:
                ground_time = now - (s.fall_started_at or now)
                s.risk = self._risk(p, ground_time)
                s.latest_summary = f"跌倒事件持續監控中，風險等級 {s.risk}。"

        else:
            # Model classified as ADL: check for recovery
            threshold = settings.fall_threshold or float(pred.get("decision_threshold", 0.55))
            if s.active_fall and not suppressed and not str(pred.get("raw_label", "")).startswith(("EDGE_ENTRY_SUPPRESSED", "UPRIGHT_POSTURE_SUPPRESSED")):
                if self._is_posture_upright(s) and p < threshold:
                    s.active_fall = False
                    s.risk = "LOW"
                    self.store.add(
                        session_id=session_id,
                        category="ADL",
                        probability=p,
                        raw_label=pred.get("raw_label", ""),
                        risk="LOW",
                        note="Recovered to ADL after fall event",
                    )
                    s.latest_summary = "受測者已自行起身恢復正常活動（ADL）。"

        s.last_label = label

        ground_time = 0.0
        if s.active_fall and s.fall_started_at is not None:
            ground_time = max(0.0, now - s.fall_started_at)

        return {
            "prediction": pred,
            "active_fall": s.active_fall,
            "risk": s.risk,
            "ground_time_sec": round(ground_time, 1),
            "voice_prompt": voice_prompt,
            "event": event,
            "notifications": [],
            "summary": s.latest_summary,
        }

    def handle_voice_intent(self, session_id: str, intent: str, reason: str = ""):
        s = self.get(session_id)
        intent = intent.upper()
        s.voice_answered = True

        if intent == "SAFE":
            s.active_fall = False
            s.risk = "LOW"
            if reason:
                s.latest_summary = f"收到，{reason}。已解除警報，我會持續維持常態守護監控。"
            else:
                s.latest_summary = "收到，您表示目前平安無礙。已解除跌倒警報，我會持續監控。"
            return {
                "message": s.latest_summary,
                "notifications": [],
            }

        if intent == "HELP":
            s.risk = "HIGH"
            cause = reason or "使用者表示身體不適或需要協助"
            actions = self.notifier.simulate(
                session_id,
                "HIGH",
                cause
            )
            s.latest_summary = f"收到求助通知（{cause}），已即刻啟動緊急通報聯絡人與 119 流程！"
            return {
                "message": s.latest_summary,
                "notifications": actions,
            }

        s.latest_summary = "我有聽到您的聲音，但無法確認您目前的身體狀況。請問您有受傷或起不來嗎？可直接告訴我「我在休息沒事」或「需要叫人幫忙」。"
        return {
            "message": s.latest_summary,
            "notifications": [],
        }

    @staticmethod
    def _check_edge_condition(pose: np.ndarray) -> tuple[bool, str]:
        if not isinstance(pose, np.ndarray) or pose.shape != (17, 3):
            return False, ""
        conf = pose[:, 2]
        valid = pose[conf > 0.20]
        if len(valid) < 3:
            return False, ""

        xs = valid[:, 0]
        ys = valid[:, 1]
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())
        cx = float(xs.mean())

        # Boundary margins (normalized image space 0-1)
        touches_edge = (min_x <= 0.06 or max_x >= 0.94 or min_y <= 0.04 or max_y >= 0.96)
        edge_centroid = (cx <= 0.12 or cx >= 0.88)

        if touches_edge and (edge_centroid or len(valid) < 12):
            return True, "EDGE_TRUNCATED"
        if edge_centroid:
            return True, "NEAR_EDGE"
        return False, ""

    @staticmethod
    def _is_posture_upright(s: SessionState, window: int = 10) -> bool:
        if not s.frames:
            return False
        # Examine the most recent N frames to confirm stability
        recent = list(s.frames)[-window:]
        upright_count = 0
        valid_frames = 0
        for pose in recent:
            if not isinstance(pose, np.ndarray) or pose.shape != (17, 3):
                continue
            conf = pose[:, 2]
            if conf.mean() < 0.15:
                continue
            valid_frames += 1

            # Torso: use only confident shoulders (5, 6) and hips (11, 12)
            sh_idx = [i for i in (5, 6) if pose[i, 2] > 0.20]
            hp_idx = [i for i in (11, 12) if pose[i, 2] > 0.20]
            if not sh_idx or not hp_idx:
                continue
            shoulders_y = float(np.mean(pose[sh_idx, 1]))
            hips_y = float(np.mean(pose[hp_idx, 1]))
            torso_dy = hips_y - shoulders_y

            # Head (nose 0, or eyes 1, 2)
            hd_idx = [i for i in (0, 1, 2) if pose[i, 2] > 0.20]
            nose_y = float(np.mean(pose[hd_idx, 1])) if hd_idx else shoulders_y

            # Body bounding box
            vis = pose[conf > 0.2]
            if len(vis) >= 4:
                body_h = float(vis[:, 1].max() - vis[:, 1].min())
                body_w = float(vis[:, 0].max() - vis[:, 0].min())
            else:
                body_h = 0.0
                body_w = 0.0

            # Upright criteria:
            # 1. Hips lower than shoulders by >= 0.10 (normalized image space)
            # 2. Head is above or near shoulder level
            # 3. Body height is significant and taller than or comparable to body width
            if torso_dy >= 0.10 and nose_y <= shoulders_y + 0.05 and (body_h >= body_w * 0.85 or body_h >= 0.28):
                upright_count += 1

        if valid_frames == 0:
            return False
        return upright_count >= max(2, int(valid_frames * 0.5))

    def no_response(self, session_id: str):
        s = self.get(session_id)

        # 1. 若使用者先前已口頭回覆，無需升級通知
        if s.voice_answered:
            return {
                "message": "已收到語音回覆，不需要升級通知。",
                "notifications": [],
                "recovered": True,
            }

        # 2. 判斷受測者跌倒後是否已自行起身恢復 (ADL)
        # 跌倒後若對象已恢復：必須姿態已恢復直立 (upright) 且 active_fall 已解除
        threshold = settings.fall_threshold or float(s.latest_prediction.get("decision_threshold", 0.55))
        latest_p = float(s.latest_prediction.get("fall_probability", 0.0))

        is_upright = self._is_posture_upright(s)
        has_recovered = (not s.active_fall and is_upright) or (is_upright and latest_p < threshold)

        if has_recovered:
            s.active_fall = False
            s.risk = "LOW"
            s.latest_summary = "20秒內未收到語音回覆，但經姿態辨識對象跌倒後已自行起身恢復活動（ADL），維持持續監控，暫不啟動緊急通報。"
            self.store.add(
                session_id=session_id,
                category="ADL",
                probability=latest_p,
                raw_label="RECOVERED_AUTO",
                risk="LOW",
                note="20秒無回應但偵測對象跌倒後已自行起身恢復",
            )
            return {
                "message": s.latest_summary,
                "notifications": [],
                "recovered": True,
            }

        # 3. 20 秒後無回應且對象跌倒後「沒有恢復」（持續倒地受困）才升級為緊急通報！
        s.risk = "HIGH"
        actions = self.notifier.simulate(
            session_id,
            "HIGH",
            "跌倒後20秒無回應且未起身恢復活動（疑似倒地受困）"
        )
        s.latest_summary = "20秒內未收到語音回覆，且經姿態辨識受測者跌倒後尚未恢復活動（疑似倒地受困無法起身），已升級啟動緊急通報流程！"

        self.store.add(
            session_id=session_id,
            category="FALL",
            probability=latest_p,
            raw_label="NO_RESPONSE_UNRECOVERED",
            risk="HIGH",
            note="跌倒20秒無回應且未起身，升級為緊急通報",
        )


        return {
            "message": s.latest_summary,
            "notifications": actions,
            "recovered": False,
        }

    @staticmethod
    def _risk(p: float, ground_time: float) -> str:
        if ground_time >= 20 and p >= 0.80:
            return "EMERGENCY"
        if ground_time >= 10 or p >= 0.90:
            return "HIGH"
        if settings.fall_threshold is not None and p >= settings.fall_threshold:
            return "MEDIUM"
        return "LOW"
