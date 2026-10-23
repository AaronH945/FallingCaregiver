from __future__ import annotations
import base64
import logging
from typing import Optional, Any, Tuple
import cv2
import numpy as np

from agent.schemas import VisionAnalysisResult

logger = logging.getLogger(__name__)

def decode_image_b64(image_b64: str) -> Optional[np.ndarray]:
    """
    Decodes a base64 encoded image (with or without data URL prefix) into an OpenCV BGR ndarray.
    """
    if not image_b64 or not isinstance(image_b64, str):
        return None
    try:
        if "," in image_b64:
            _, encoded = image_b64.split(",", 1)
        else:
            encoded = image_b64
        
        # Clean whitespace/newlines
        clean_encoded = "".join(encoded.split())
        img_bytes = base64.b64decode(clean_encoded)
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        return frame_bgr
    except Exception as e:
        logger.error(f"[VisionAnalyzer] Error decoding base64 image: {e}")
        return None

def analyze_pose_geometry(
    pose_norm: np.ndarray,
    frame_h: int = 480,
    frame_w: int = 640
) -> VisionAnalysisResult:
    """
    Evaluates keypoint geometry from a normalized (17, 3) array [x, y, conf]
    to judge whether a person is lying on the ground.
    """
    if not isinstance(pose_norm, np.ndarray) or pose_norm.shape != (17, 3):
        return VisionAnalysisResult(
            person_detected=False,
            is_lying_on_ground=False,
            posture="EMPTY",
            confidence=0.8,
            visual_description="畫面中未偵測到有效骨架資料。",
            reason="無骨架資料",
            source="VISION_POSE_ENGINE"
        )

    conf = pose_norm[:, 2]
    valid = pose_norm[conf >= 0.20]

    # Fewer than 4 keypoints -> person is not clearly recognizable or occluded
    if len(valid) < 4 or conf.mean() < 0.15:
        return VisionAnalysisResult(
            person_detected=False,
            is_lying_on_ground=False,
            posture="EMPTY",
            confidence=0.85,
            visual_description="經 AI 視覺截圖分析：當前鏡頭畫面中未偵測到明顯人體骨架（可能已離開鏡頭視線或被遮蔽）。",
            reason="畫面中未偵測到完整人體骨架",
            source="VISION_POSE_ENGINE"
        )

    # 1. Bounding Box & Aspect Ratio (Normalized 0.0 ~ 1.0)
    min_x, max_x = float(valid[:, 0].min()), float(valid[:, 0].max())
    min_y, max_y = float(valid[:, 1].min()), float(valid[:, 1].max())
    mean_y = float(valid[:, 1].mean())

    body_w = max(max_x - min_x, 0.01)
    body_h = max(max_y - min_y, 0.01)
    aspect_ratio = body_w / body_h

    # 2. Torso Angle and Axis
    # COCO Keypoints: 5=L Shoulder, 6=R Shoulder, 11=L Hip, 12=R Hip
    shoulders_conf = (pose_norm[5, 2] + pose_norm[6, 2]) / 2.0
    hips_conf = (pose_norm[11, 2] + pose_norm[12, 2]) / 2.0

    if shoulders_conf >= 0.20 and hips_conf >= 0.20:
        shoulders_y = (pose_norm[5, 1] + pose_norm[6, 1]) / 2.0
        shoulders_x = (pose_norm[5, 0] + pose_norm[6, 0]) / 2.0
        hips_y = (pose_norm[11, 1] + pose_norm[12, 1]) / 2.0
        hips_x = (pose_norm[11, 0] + pose_norm[12, 0]) / 2.0

        torso_dy = hips_y - shoulders_y # Positive when shoulders are higher than hips
        torso_dx = abs(hips_x - shoulders_x)
        torso_angle_deg = float(np.degrees(np.arctan2(abs(torso_dy), max(torso_dx, 1e-4))))
    else:
        # Fallback to general bounding box aspect ratio
        torso_dy = 0.0
        torso_dx = body_w
        torso_angle_deg = float(np.degrees(np.arctan2(body_h, body_w)))
        shoulders_y = min_y
        hips_y = max_y

    # 3. Head Position (0=Nose, 1=LEye, 2=REye)
    if pose_norm[0, 2] >= 0.20:
        head_y = float(pose_norm[0, 1])
    elif (pose_norm[1, 2] + pose_norm[2, 2]) / 2.0 >= 0.20:
        head_y = float((pose_norm[1, 1] + pose_norm[2, 1]) / 2.0)
    else:
        head_y = min_y

    # -------------------------------------------------------------
    # Classification Logic: Lying on ground vs Upright / Recovered
    # -------------------------------------------------------------
    # A person lying on the ground exhibits:
    # - Horizontal body axis: aspect_ratio >= 1.0 OR torso_angle_deg <= 38.0
    # - Low head-to-hip height difference: abs(head_y - hips_y) < 0.22 or head_y >= shoulders_y - 0.05
    # - Located near floor/lower half: max_y >= 0.45 or mean_y >= 0.45
    is_horizontal = (aspect_ratio >= 0.95 or torso_angle_deg <= 38.0 or torso_dx > abs(torso_dy) * 1.1)
    is_head_low = (head_y >= shoulders_y - 0.06 or abs(head_y - hips_y) < 0.25)
    is_on_floor = (max_y >= 0.45 or mean_y >= 0.42)

    is_lying = bool(is_horizontal and is_head_low and is_on_floor)

    # Check upright recovery condition:
    is_upright = bool(
        torso_dy >= 0.10 and
        torso_angle_deg >= 52.0 and
        head_y <= shoulders_y + 0.05 and
        (body_h >= body_w * 0.80 or body_h >= 0.25)
    )

    if is_lying and not is_upright:
        conf_val = min(0.98, max(0.85, 0.75 + (aspect_ratio * 0.08)))
        fall_prob = round(conf_val, 2)
        desc = (
            f"經 AI 視覺截圖分析：跌倒在地上判定機率為 {fall_prob * 100:.1f}%。"
            f"畫面中偵測到人體軀幹呈水平平躺姿態"
            f"（長寬比 {aspect_ratio:.2f}，軀幹水平夾角約 {torso_angle_deg:.0f}°，身體貼近地面），"
            f"確認有人躺在地上尚未起身活動（疑似倒地受困）。"
        )
        return VisionAnalysisResult(
            person_detected=True,
            is_lying_on_ground=True,
            posture="LYING",
            confidence=fall_prob,
            fall_probability=fall_prob,
            visual_description=desc,
            reason="人體軀幹呈水平倒地且未見起身",
            aspect_ratio=round(aspect_ratio, 2),
            torso_angle_deg=round(torso_angle_deg, 1),
            source="VISION_POSE_ENGINE"
        )
    elif is_upright:
        fall_prob = 0.05
        desc = (
            f"經 AI 視覺截圖分析：跌倒在地上機率僅 5.0%（自主活動 ADL 機率 95.0%）。"
            f"人體軀幹呈直立活動姿態"
            f"（軀幹垂直夾角約 {torso_angle_deg:.0f}°，頭部位於肩膀上方），"
            f"確認人員已自行起身恢復活動（ADL），未見倒地受困現象。"
        )
        return VisionAnalysisResult(
            person_detected=True,
            is_lying_on_ground=False,
            posture="UPRIGHT",
            confidence=0.95,
            fall_probability=fall_prob,
            visual_description=desc,
            reason="人體已呈直立姿態恢復活動",
            aspect_ratio=round(aspect_ratio, 2),
            torso_angle_deg=round(torso_angle_deg, 1),
            source="VISION_POSE_ENGINE"
        )
    else:
        # Ambiguous / Sitting / Squatting
        # If body is low to the ground and height is small -> treat as lying/fallen on floor
        if mean_y > 0.60 and body_h < 0.28:
            fall_prob = 0.88
            desc = (
                f"經 AI 視覺截圖分析：跌倒受困機率為 88.0%（人員坐臥於地板邊緣低處，長寬比 {aspect_ratio:.2f}），"
                f"未能完全恢復正常站立姿態，研判可能受困或無法起身。"
            )
            return VisionAnalysisResult(
                person_detected=True,
                is_lying_on_ground=True,
                posture="LYING",
                confidence=0.88,
                fall_probability=fall_prob,
                visual_description=desc,
                reason="人員坐臥於地面低處未能起身",
                aspect_ratio=round(aspect_ratio, 2),
                torso_angle_deg=round(torso_angle_deg, 1),
                source="VISION_POSE_ENGINE"
            )
        else:
            fall_prob = 0.15
            desc = (
                f"經 AI 視覺截圖分析：跌倒在地上機率為 15.0%（常態坐姿/彎腰機率 85.0%）。"
                f"人員呈坐姿或彎腰非完全平躺姿態（長寬比 {aspect_ratio:.2f}），"
                f"未見平躺倒地現象。"
            )
            return VisionAnalysisResult(
                person_detected=True,
                is_lying_on_ground=False,
                posture="SITTING",
                confidence=0.85,
                fall_probability=fall_prob,
                visual_description=desc,
                reason="未見平躺倒地",
                aspect_ratio=round(aspect_ratio, 2),
                torso_angle_deg=round(torso_angle_deg, 1),
                source="VISION_POSE_ENGINE"
            )

def analyze_image_with_pose_engine(
    image_b64: str,
    pose_engine: Any
) -> VisionAnalysisResult:
    """
    Decodes an RGB image screenshot, runs pose estimation, and evaluates if someone is lying on the ground.
    """
    frame_bgr = decode_image_b64(image_b64)
    if frame_bgr is None:
        return VisionAnalysisResult(
            person_detected=False,
            is_lying_on_ground=False,
            posture="UNKNOWN",
            confidence=0.5,
            visual_description="截圖畫面解碼失敗，無法執行視覺姿態分析。",
            reason="影像解碼失敗",
            source="FALLBACK"
        )

    if pose_engine is None:
        return VisionAnalysisResult(
            person_detected=False,
            is_lying_on_ground=False,
            posture="UNKNOWN",
            confidence=0.5,
            visual_description="姿態推論引擎未就緒，無法分析截圖。",
            reason="姿態引擎未就緒",
            source="FALLBACK"
        )

    try:
        pose_res = pose_engine.infer(frame_bgr)
        h, w = frame_bgr.shape[:2]
        return analyze_pose_geometry(pose_res.keypoints, frame_h=h, frame_w=w)
    except Exception as e:
        logger.error(f"[VisionAnalyzer] Error during pose inference on screenshot: {e}")
        return VisionAnalysisResult(
            person_detected=False,
            is_lying_on_ground=False,
            posture="UNKNOWN",
            confidence=0.5,
            visual_description=f"視覺分析過程發生例外：{e}",
            reason="推論異常",
            source="FALLBACK"
        )
