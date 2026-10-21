
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import settings

COCO17_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

@dataclass
class PoseResult:
    keypoints: np.ndarray
    display_points: list
    detected: bool

class PoseEngine:
    """
    Default Web demo pose extractor.

    IMPORTANT:
    This class is only correct if the UP-Fall UAGF model was trained with the
    SAME joint topology/order and compatible coordinate preprocessing.

    If the original UP-Fall project uses MMPose or another skeleton format,
    replace this file or add a conversion layer so that Web input matches the
    original training pipeline exactly.
    """

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(settings.pose_model)

    def infer(self, frame_bgr: np.ndarray) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        results = self.model.predict(
            source=frame_bgr,
            verbose=False,
            conf=settings.pose_conf,
            imgsz=640,
        )
        if not results or results[0].keypoints is None:
            return self._empty()

        kp = results[0].keypoints
        if kp.xy is None or len(kp.xy) == 0:
            return self._empty()

        xy = kp.xy.detach().cpu().numpy()

        if getattr(kp, "conf", None) is not None:
            conf = kp.conf.detach().cpu().numpy()
        else:
            conf = np.ones(xy.shape[:2], dtype=np.float32)

        # Single-person MVP:
        # choose the person with the highest mean keypoint confidence.
        person_idx = int(np.argmax(conf.mean(axis=1)))
        pxy = xy[person_idx]
        pc = conf[person_idx]

        # This normalized representation is for the Web scaffold only.
        # The UAGF adapter MUST still run the original UP-Fall preprocessing.
        norm = np.zeros((17, 3), dtype=np.float32)
        norm[:, 0] = pxy[:, 0] / max(w, 1)
        norm[:, 1] = pxy[:, 1] / max(h, 1)
        norm[:, 2] = pc

        display = [
            {"x": float(x), "y": float(y), "c": float(c)}
            for (x, y), c in zip(pxy, pc)
        ]

        return PoseResult(norm, display, True)

    def _empty(self) -> PoseResult:
        return PoseResult(
            np.zeros((17, 3), dtype=np.float32),
            [{"x": 0.0, "y": 0.0, "c": 0.0} for _ in range(17)],
            False,
        )
