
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

@dataclass(frozen=True)
class Settings:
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

    voice_timeout_sec: int = int(os.getenv("VOICE_TIMEOUT_SEC", "30"))

settings = Settings()
