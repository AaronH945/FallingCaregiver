
from __future__ import annotations
import importlib
from typing import Callable, Optional
import numpy as np
from config import settings

class UAGFAdapter:
    """
    Web -> UP-Fall UAGF bridge.

    This file deliberately does NOT assume:
      - NTU-D / NTU60
      - T=300
      - any specific label index
      - any specific normalization
      - any specific checkpoint architecture

    All of those must come from the original UP-Fall UAGF project.

    External adapter contract:

        def predict_window(raw_window: np.ndarray) -> dict

    Required return format:

        {
            "adl_probability": 0.12,
            "fall_probability": 0.88,
            "label": "FALL",
            "raw_label": "...",          # optional
            "source": "UPFALL_UAGF"
        }

    raw_window is the Web pose buffer in:
        shape = (T_web, 17, 3)

    The external adapter is responsible for converting raw_window into the
    EXACT tensor expected by the original UP-Fall UAGF checkpoint.
    """

    def __init__(self):
        self.external_predict: Optional[Callable] = None
        self.external_module = None

        if settings.uagf_adapter_module:
            module = importlib.import_module(settings.uagf_adapter_module)
            self.external_module = module
            self.external_predict = getattr(module, "predict_window")

    def list_models(self) -> list[dict]:
        if self.external_module is not None and hasattr(self.external_module, "list_checkpoints"):
            return self.external_module.list_checkpoints()
        return []

    def get_active_model(self) -> dict:
        if self.external_module is not None and hasattr(self.external_module, "get_active_checkpoint"):
            return self.external_module.get_active_checkpoint()
        return {
            "id": "default",
            "label": "Default UAGF",
            "dataset": "le2i",
            "threshold": float(settings.fall_threshold or 0.5),
            "checkpoint": str(settings.uagf_checkpoint or ""),
            "loaded": self.external_predict is not None,
        }

    def select_model(self, model_id: str) -> dict:
        if self.external_module is not None and hasattr(self.external_module, "set_active_checkpoint"):
            return self.external_module.set_active_checkpoint(model_id)
        raise RuntimeError("Active UAGF adapter does not support runtime checkpoint switching.")

    def predict(self, raw_window: np.ndarray) -> dict:
        if self.external_predict is None:
            raise RuntimeError(
                "UP-Fall UAGF adapter not connected. "
                "Copy the original inference/model files into external_uagf/ "
                "and implement external_uagf/my_uagf_adapter.py."
            )

        raw = self.external_predict(raw_window)

        if "fall_probability" not in raw:
            raise ValueError(
                "UP-Fall adapter must return 'fall_probability'."
            )

        p_fall = float(raw["fall_probability"])
        p_adl = float(raw.get("adl_probability", max(0.0, 1.0 - p_fall)))

        threshold = settings.fall_threshold
        if threshold is None:
            threshold = float(raw.get("decision_threshold", 0.5))

        label = "FALL" if p_fall >= threshold else "ADL"

        return {
            "label": label,
            "raw_label": str(raw.get("raw_label", label)),
            "adl_probability": p_adl,
            "fall_probability": p_fall,
            "decision_threshold": threshold,
            "source": str(raw.get("source", "UPFALL_UAGF")),
            "dataset": str(raw.get("dataset", "le2i")),
            "checkpoint_id": str(raw.get("checkpoint_id", raw.get("dataset", "le2i"))),
            "checkpoint_label": str(raw.get("checkpoint_label", raw.get("dataset", "le2i"))),
            "seed": raw.get("seed"),
            "fold": raw.get("fold"),
        }
