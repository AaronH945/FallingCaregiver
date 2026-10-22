import numpy as np
import torch
import torchvision.ops as tv_ops
import cv2
from pathlib import Path

# Mock mmcv._ext for Windows without C++ compiled ops
import mmcv.utils.ext_loader as el
el.load_ext = lambda n, f: type('Mock', (), {fn: (lambda *a, **kw: None) for fn in f})()

# Use torchvision batched_nms directly for robust, GPU-accelerated NMS
import mmcv.ops.nms as mmcv_nms
import mmcv.ops

def fixed_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
    iou_threshold = nms_cfg.get('iou_threshold', 0.5)
    keep = tv_ops.batched_nms(boxes, scores, idxs, float(iou_threshold))
    dets = torch.cat([boxes[keep], scores[keep].unsqueeze(1)], dim=1)
    return dets, keep

mmcv_nms.batched_nms = fixed_batched_nms
mmcv.ops.batched_nms = fixed_batched_nms

from mmengine.registry import init_default_scope
from mmdet.apis import DetInferencer
from mmpose.apis import init_model, inference_topdown

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Testing MMPose on device: {device}")

pose_config = "external_uagf/pose_assets/td-hm_hrnet-w48_8xb32-210e_coco-256x192.py"
pose_checkpoint = "external_uagf/pose_assets/td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth"

pose_model = init_model(pose_config, pose_checkpoint, device=device)
detector = DetInferencer(model="rtmdet_tiny_8xb32-300e_coco", device=device, show_progress=False)

# Dummy test frame (e.g. 640x480)
dummy_frame = np.ones((480, 640, 3), dtype=np.uint8) * 120

# 1. Detection
init_default_scope('mmdet')
pred = detector(dummy_frame, return_vis=False)['predictions'][0]
print("Detection ran successfully, bboxes found:", len(pred['bboxes']))

# 2. Synthetic bbox topdown test
boxes = np.array([[50, 50, 400, 400]], dtype=np.float32)
init_default_scope('mmpose')
samples = inference_topdown(pose_model, dummy_frame, bboxes=boxes, bbox_format='xyxy')
print("Top-down pose ran successfully! Samples:", len(samples))
instances = samples[0].pred_instances.cpu().numpy()
print("Keypoints shape:", instances.keypoints.shape, "Scores shape:", instances.keypoint_scores.shape)
print("ALL TESTS PASSED SUCCESSFULLY!")
