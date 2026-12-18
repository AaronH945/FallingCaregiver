from __future__ import annotations
import os
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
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

def _empty_result() -> PoseResult:
    return PoseResult(
        np.zeros((17, 3), dtype=np.float32),
        [{"x": 0.0, "y": 0.0, "c": 0.0} for _ in range(17)],
        False,
    )

def resolve_mmpose_config(cfg_path_str: str) -> str:
    p = Path(cfg_path_str)
    if p.is_file():
        return str(p)
    try:
        import mmpose
        mim_configs = Path(mmpose.__file__).parent / ".mim" / "configs"
        cand = mim_configs / cfg_path_str
        if cand.is_file():
            return str(cand)
        matches = list(mim_configs.rglob(p.name))
        if matches:
            return str(matches[0])
    except Exception:
        pass
    return cfg_path_str

class MMPoseEngine:
    """
    Lightweight MMPose pose extractor (defaults to RTMPose-s for ~13ms ultra-low latency real-time inference).
    Uses RTMDet-tiny for person bounding box detection and RTMPose-s for COCO-17 keypoint estimation.
    """

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        det_model: str = "rtmdet_tiny_8xb32-300e_coco",
        det_threshold: float = 0.3,
        kpt_threshold: float = 0.2
    ):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.det_threshold = det_threshold
        self.kpt_threshold = kpt_threshold

        # Ensure compatibility on Windows without C++ compiled MMCV extension ops
        try:
            import mmcv.utils.ext_loader as el
            el.load_ext = lambda n, f: type("MockExt", (), {fn: (lambda *a, **kw: None) for fn in f})()

            import torchvision.ops as tv_ops
            import mmcv.ops.nms as mmcv_nms
            import mmcv.ops

            def fixed_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
                iou_threshold = nms_cfg.get("iou_threshold", 0.5)
                keep = tv_ops.batched_nms(boxes, scores, idxs, float(iou_threshold))
                dets = torch.cat([boxes[keep], scores[keep].unsqueeze(1)], dim=1)
                return dets, keep

            mmcv_nms.batched_nms = fixed_batched_nms
            mmcv.ops.batched_nms = fixed_batched_nms
        except Exception as err:
            print(f"[MMPoseEngine] Note on mmcv compatibility patch: {err}")

        from mmengine.registry import init_default_scope
        from mmdet.apis import DetInferencer
        from mmpose.apis import init_model

        cfg_str = resolve_mmpose_config(config_path)
        cfg = Path(cfg_str)
        if not cfg.is_file():
            raise FileNotFoundError(f"MMPose config not found at: {config_path}")

        ckpt_str = checkpoint_path
        ckpt = Path(ckpt_str)
        if not ckpt.is_file() and not ckpt_str.startswith("http"):
            if "rtmpose-s" in cfg.name.lower():
                ckpt_str = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
            else:
                raise FileNotFoundError(f"MMPose checkpoint not found at: {checkpoint_path}")

        print(f"[MMPoseEngine] Initializing lightweight MMPose model ({cfg.stem}) on {self.device}...")
        self.pose_model = init_model(str(cfg), ckpt_str, device=self.device)

        print(f"[MMPoseEngine] Initializing RTMDet person detector ({det_model}) on {self.device}...")
        self.detector = DetInferencer(model=det_model, device=self.device, show_progress=False)
        self.last_box = None
        self.frames_since_det = 0
        self.det_interval = 25  # Re-detect every 25 frames to re-verify box, or immediately if lost
        self._active_scope = "mmdet"
        print(f"[MMPoseEngine] MMPose ({cfg.stem}) + RTMDet successfully initialized and ready.")

    def _ensure_scope(self, scope: str):
        if self._active_scope != scope:
            from mmengine.registry import init_default_scope
            init_default_scope(scope)
            self._active_scope = scope

    def reset(self):
        self.last_box = None
        self.frames_since_det = 0

    def infer(self, frame_bgr: np.ndarray) -> PoseResult:
        from mmpose.apis import inference_topdown

        h, w = frame_bgr.shape[:2]

        # 1. Determine bounding box (use tracking box when person is consistently visible)
        need_detection = (
            self.last_box is None
            or self.frames_since_det >= self.det_interval
        )

        with torch.inference_mode():
            if need_detection:
                self._ensure_scope("mmdet")
                pred = self.detector(frame_bgr, return_vis=False)["predictions"][0]

                boxes = np.asarray(pred["bboxes"], dtype=np.float32).reshape(-1, 4)
                scores = np.asarray(pred["scores"], dtype=np.float32)
                labels = np.asarray(pred["labels"])

                # Label 0 is 'person' in COCO
                keep = (labels == 0) & (scores >= self.det_threshold) & np.isfinite(boxes).all(axis=1)
                boxes, scores = boxes[keep], scores[keep]

                if not len(boxes):
                    self.last_box = None
                    self.frames_since_det = 0
                    return _empty_result()

                # Primary person selection by box area & score
                area = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
                rank = 0.7 * area / max(float(area.max()), 1.0) + 0.3 * scores
                i = int(rank.argmax())
                chosen_box = boxes[i:i+1]
                self.last_box = chosen_box
                self.frames_since_det = 0
            else:
                chosen_box = self.last_box
                self.frames_since_det += 1

            # 2. Top-down Keypoint Estimation with RTMPose-s
            self._ensure_scope("mmpose")
            samples = inference_topdown(self.pose_model, frame_bgr, bboxes=chosen_box, bbox_format="xyxy")
            if not samples or len(samples) == 0:
                self.last_box = None
                return _empty_result()

            instances = samples[0].pred_instances.cpu().numpy()
        if not hasattr(instances, "keypoints") or len(instances.keypoints) == 0:
            self.last_box = None
            return _empty_result()

        xy = np.asarray(instances.keypoints[0], dtype=np.float32).reshape(17, 2)
        confidence = np.asarray(instances.keypoint_scores[0], dtype=np.float32).reshape(17)

        valid = np.isfinite(xy).all(axis=1) & np.isfinite(confidence) & (confidence >= self.kpt_threshold)
        valid_count = int(valid.sum())

        if valid_count < 4:
            # Person occluded or out of frame, force detector next frame
            self.last_box = None
            return _empty_result()

        # Update smooth tracking box for subsequent frames (padding 25%)
        valid_xy = xy[valid]
        min_x, min_y = np.maximum(valid_xy.min(axis=0), 0)
        max_x, max_y = np.minimum(valid_xy.max(axis=0), [w, h])
        bw, bh = max(max_x - min_x, 10), max(max_y - min_y, 10)
        pad_x, pad_y = bw * 0.25, bh * 0.25
        self.last_box = np.array([[
            max(0.0, min_x - pad_x),
            max(0.0, min_y - pad_y),
            min(float(w), max_x + pad_x),
            min(float(h), max_y + pad_y)
        ]], dtype=np.float32)

        norm = np.zeros((17, 3), dtype=np.float32)
        norm[valid, 0] = np.clip(xy[valid, 0] / max(w, 1), 0.0, 1.0)
        norm[valid, 1] = np.clip(xy[valid, 1] / max(h, 1), 0.0, 1.0)
        norm[valid, 2] = np.clip(confidence[valid], 0.0, 1.0)

        display = [
            {"x": float(x), "y": float(y), "c": float(c)}
            for (x, y), c in zip(xy, confidence)
        ]

        return PoseResult(norm, display, True)

class YOLOPoseEngine:
    """
    Lightweight YOLO pose extractor fallback.
    """

    def __init__(self, model_path: str, conf: float = 0.35):
        from ultralytics import YOLO
        print(f"[YOLOPoseEngine] Loading YOLO pose model from {model_path}...")
        self.model = YOLO(model_path)
        self.conf = conf
        print("[YOLOPoseEngine] YOLO pose model ready.")

    def infer(self, frame_bgr: np.ndarray) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        results = self.model.predict(
            source=frame_bgr,
            verbose=False,
            conf=self.conf,
            imgsz=480,
        )
        if not results or results[0].keypoints is None:
            return _empty_result()

        kp = results[0].keypoints
        if kp.xy is None or len(kp.xy) == 0:
            return _empty_result()

        xy = kp.xy.detach().cpu().numpy()

        if getattr(kp, "conf", None) is not None:
            conf = kp.conf.detach().cpu().numpy()
        else:
            conf = np.ones(xy.shape[:2], dtype=np.float32)

        person_idx = int(np.argmax(conf.mean(axis=1)))
        pxy = xy[person_idx]
        pc = conf[person_idx]

        norm = np.zeros((17, 3), dtype=np.float32)
        norm[:, 0] = pxy[:, 0] / max(w, 1)
        norm[:, 1] = pxy[:, 1] / max(h, 1)
        norm[:, 2] = pc

        display = [
            {"x": float(x), "y": float(y), "c": float(c)}
            for (x, y), c in zip(pxy, pc)
        ]

        return PoseResult(norm, display, True)

class PoseEngine:
    """
    Unified Pose Engine.
    Defaults to MMPose HRNet-W48 (the original training pipeline extractor).
    Supports fallback to YOLO if requested or if MMPose is unavailable.
    """

    def __init__(self):
        engine_type = settings.pose_engine.lower()
        self.engine = None

        if engine_type == "mmpose":
            try:
                self.engine = MMPoseEngine(
                    config_path=settings.pose_config,
                    checkpoint_path=settings.pose_checkpoint,
                    det_model=settings.pose_det_model,
                    det_threshold=settings.pose_det_conf,
                    kpt_threshold=settings.pose_kpt_conf
                )
            except Exception as e:
                print(f"[PoseEngine] WARNING: Failed to initialize MMPose engine: {e}")
                print("[PoseEngine] Falling back to YOLO-Pose engine...")
                self.engine = YOLOPoseEngine(settings.pose_model, settings.pose_conf)
        else:
            self.engine = YOLOPoseEngine(settings.pose_model, settings.pose_conf)

    def infer(self, frame_bgr: np.ndarray) -> PoseResult:
        return self.engine.infer(frame_bgr)

    def reset(self):
        if hasattr(self.engine, "reset"):
            self.engine.reset()
