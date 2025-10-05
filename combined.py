import cv2
import mediapipe as mp
import numpy as np
import time
import math

# --- Initialization ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not accessible!")
    exit()

# Set frame size
cap.set(3, 1280)
cap.set(4, 720)

# Mediapipe Face Detection
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(min_detection_confidence=0.5)

# Simulated servo position
servo_pos = [90, 90]  # [x_angle, y_angle]
alpha = 0.1  # smoothing factor
target_zone_size = 150  # central box size

# FPS counter
pTime = 0

# --- Calibration values for distance estimation ---
KNOWN_FACE_WIDTH = 15.0  # average human face width in cm
FOCAL_LENGTH = 700       # assumed focal length for 720p webcam

# --- Main Loop ---
while True:
    success, img = cap.read()
    if not success:
        print("⚠️ Frame not captured!")
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector.process(img_rgb)
    h, w, _ = img.shape

    status_text = "NO TARGET"
    color = (0, 0, 255)  # red
    distance_text = "Distance: -- cm"
    offset_text = "Offset: -- px | -- cm"

    if results.detections:
        # --- Detect all faces and pick the most central one ---
        centers = []
        boxes = []
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            cx = int((bbox.xmin + bbox.width / 2) * w)
            cy = int((bbox.ymin + bbox.height / 2) * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)
            centers.append((cx, cy))
            boxes.append((cx, cy, bw, bh))

        img_cx, img_cy = w // 2, h // 2
        cx, cy, bw, bh = min(boxes, key=lambda b: abs(b[0]-img_cx) + abs(b[1]-img_cy))

        # --- Distance estimation (Z distance) ---
        if bw > 0:
            distance_cm = (KNOWN_FACE_WIDTH * FOCAL_LENGTH) / bw
            distance_text = f"Distance: {int(distance_cm)} cm"

        # --- Offset calculation (X/Y distance from image center) ---
        offset_x = cx - img_cx
        offset_y = cy - img_cy
        offset_px = int(math.sqrt(offset_x**2 + offset_y**2))

        # Convert pixel offset to cm based on approximate pixel-per-cm ratio
        # ratio derived from face width at that distance
        if bw > 0:
            pixel_per_cm = bw / KNOWN_FACE_WIDTH
            offset_cm = offset_px / pixel_per_cm
            offset_text = f"Offset: {offset_px}px | {offset_cm:.1f}cm"
        else:
            offset_cm = 0

        # --- Servo-like tracking ---
        servo_x_new = np.interp(cx, [0, w], [0, 180])
        servo_y_new = np.interp(cy, [0, h], [0, 180])
        servo_pos[0] = servo_pos[0] * (1 - alpha) + servo_x_new * alpha
        servo_pos[1] = servo_pos[1] * (1 - alpha) + servo_y_new * alpha

        # --- Drawing ---
        cv2.rectangle(img, (cx - bw//2, cy - bh//2), (cx + bw//2, cy + bh//2), (0, 255, 0), 2)
        cv2.circle(img, (cx, cy), 10, (0, 255, 0), -1)
        cv2.line(img, (img_cx, img_cy), (cx, cy), (255, 255, 0), 2)

        # Status update
        status_text = "TARGET LOCKED"
        color = (0, 255, 0)

    # --- UI elements ---
    # Draw target zone (central box)
    x1, y1 = w // 2 - target_zone_size // 2, h // 2 - target_zone_size // 2
    x2, y2 = w // 2 + target_zone_size // 2, h // 2 + target_zone_size // 2
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.circle(img, (w // 2, h // 2), 5, (0, 0, 255), -1)  # center marker

    # --- Text Info ---
    cv2.putText(img, status_text, (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.putText(img, f"Servo X: {int(servo_pos[0])}°", (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(img, f"Servo Y: {int(servo_pos[1])}°", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(img, distance_text, (50, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(img, offset_text, (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)

    # FPS display
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f"FPS: {int(fps)}", (50, 270), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Display window
    cv2.imshow("Smart Face Tracking System", img)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
