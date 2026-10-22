
from __future__ import annotations
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

def _optional_int(name: str):
    value = os.getenv(name, "").strip()
    return int(value) if value else None

def _optional_float(name: str):
    value = os.getenv(name, "").strip()
    return float(value) if value else None

def _bool_env(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "").strip().lower()
    if not v:
        return default
    return v in {"true", "1", "yes", "on"}

@dataclass(frozen=True)
class Settings:
    pose_engine: str = os.getenv("POSE_ENGINE", "mmpose").strip().lower()
    pose_config: str = os.getenv(
        "POSE_CONFIG",
        "body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py"
    ).strip()
    pose_checkpoint: str = os.getenv(
        "POSE_CHECKPOINT",
        "external_uagf/pose_assets/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
    ).strip()

    pose_det_model: str = os.getenv("POSE_DET_MODEL", "rtmdet_tiny_8xb32-300e_coco").strip()
    pose_det_conf: float = float(os.getenv("POSE_DET_CONF", "0.3"))
    pose_kpt_conf: float = float(os.getenv("POSE_KPT_CONF", "0.2"))

    pose_model: str = os.getenv("POSE_MODEL", "yolo11n-pose.pt")
    pose_conf: float = float(os.getenv("POSE_CONF", "0.35"))

    uagf_adapter_module: str = os.getenv(
        "UAGF_ADAPTER_MODULE",
        "external_uagf.my_uagf_adapter"
    ).strip()

    uagf_window_size: int | None = _optional_int("UAGF_WINDOW_SIZE")
    uagf_stride: int | None = _optional_int("UAGF_STRIDE")
    fall_threshold: float | None = _optional_float("FALL_THRESHOLD")
    adl_label_index: int | None = _optional_int("ADL_LABEL_INDEX")
    fall_label_index: int | None = _optional_int("FALL_LABEL_INDEX")

    uagf_checkpoint: str = os.getenv(
        "UAGF_CHECKPOINT",
        "external_uagf/checkpoints/uagf_best.pt"
    ).strip()

    voice_timeout_sec: int = int(os.getenv("VOICE_TIMEOUT_SEC", "20"))

    # -----------------------------
    # LLM Agent Configuration
    # -----------------------------
    llm_enabled: bool = _bool_env("LLM_ENABLED", True)
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
    llm_timeout_sec: float = float(os.getenv("LLM_TIMEOUT_SEC", "15"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

settings = Settings()

