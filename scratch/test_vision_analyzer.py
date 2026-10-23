import numpy as np
import cv2
import base64

def create_synthetic_lying_image():
    # Create black canvas 480x640
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw horizontal person lying on the floor (y around 380 to 420)
    # Head at (150, 400), Torso at (300, 400), Feet at (500, 400)
    cv2.circle(img, (150, 400), 20, (200, 200, 200), -1) # Head
    cv2.line(img, (170, 400), (360, 400), (180, 180, 180), 12) # Torso
    cv2.line(img, (360, 400), (520, 410), (150, 150, 150), 8) # Legs
    return img

def create_synthetic_upright_image():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Head at (320, 100), Torso down to (320, 280), Feet at (320, 450)
    cv2.circle(img, (320, 100), 20, (200, 200, 200), -1)
    cv2.line(img, (320, 120), (320, 280), (180, 180, 180), 12)
    cv2.line(img, (320, 280), (320, 450), (150, 150, 150), 8)
    return img

def img_to_b64(img):
    _, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

print("Created synthetic test frames successfully.")
