import sys, os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from agent.vision_analyzer import analyze_pose_geometry

# 1. Test Lying Flat Pose (COCO 17 keypoints)
# Nose at (0.2, 0.85), Shoulders at (0.35, 0.84) and (0.35, 0.86), Hips at (0.65, 0.85), Feet at (0.9, 0.85)
lying_pose = np.zeros((17, 3), dtype=np.float32)
lying_pose[:, 2] = 0.9 # conf
lying_pose[0] = [0.20, 0.85, 0.9] # nose
lying_pose[5] = [0.35, 0.84, 0.9] # L shoulder
lying_pose[6] = [0.35, 0.86, 0.9] # R shoulder
lying_pose[11] = [0.65, 0.84, 0.9] # L hip
lying_pose[12] = [0.65, 0.86, 0.9] # R hip
lying_pose[15] = [0.88, 0.85, 0.9] # L ankle
lying_pose[16] = [0.88, 0.87, 0.9] # R ankle

res_lying = analyze_pose_geometry(lying_pose)
print("--- Lying Pose Result ---")
print("is_lying_on_ground:", res_lying.is_lying_on_ground)
print("posture:", res_lying.posture)
print("aspect_ratio:", res_lying.aspect_ratio)
print("torso_angle_deg:", res_lying.torso_angle_deg)
print("visual_description:", res_lying.visual_description)
assert res_lying.is_lying_on_ground is True, "Failed to classify lying pose"
assert res_lying.posture == "LYING", "Expected posture LYING"

# 2. Test Upright Standing Pose
# Nose at (0.5, 0.2), Shoulders at (0.45, 0.3) & (0.55, 0.3), Hips at (0.47, 0.55) & (0.53, 0.55), Feet at (0.48, 0.88)
upright_pose = np.zeros((17, 3), dtype=np.float32)
upright_pose[:, 2] = 0.9
upright_pose[0] = [0.50, 0.20, 0.9] # nose
upright_pose[5] = [0.45, 0.30, 0.9] # L shoulder
upright_pose[6] = [0.55, 0.30, 0.9] # R shoulder
upright_pose[11] = [0.47, 0.55, 0.9] # L hip
upright_pose[12] = [0.53, 0.55, 0.9] # R hip
upright_pose[15] = [0.48, 0.88, 0.9] # L ankle
upright_pose[16] = [0.52, 0.88, 0.9] # R ankle

res_upright = analyze_pose_geometry(upright_pose)
print("\n--- Upright Pose Result ---")
print("is_lying_on_ground:", res_upright.is_lying_on_ground)
print("posture:", res_upright.posture)
print("aspect_ratio:", res_upright.aspect_ratio)
print("torso_angle_deg:", res_upright.torso_angle_deg)
print("visual_description:", res_upright.visual_description)
assert res_upright.is_lying_on_ground is False, "Failed to classify upright pose"
assert res_upright.posture == "UPRIGHT", "Expected posture UPRIGHT"

# 3. Test Empty Pose (No person detected)
empty_pose = np.zeros((17, 3), dtype=np.float32)
res_empty = analyze_pose_geometry(empty_pose)
print("\n--- Empty Pose Result ---")
print("person_detected:", res_empty.person_detected)
print("is_lying_on_ground:", res_empty.is_lying_on_ground)
print("posture:", res_empty.posture)
assert res_empty.person_detected is False

print("\nALL VISION ANALYZER GEOMETRY TESTS PASSED!")
