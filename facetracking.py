import cv2
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible!")
    exit()

# Setup mediapipe face detector
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

servo_pos = [90, 90]  # simulated servo position (x, y)
ws, hs = 1280, 720
cap.set(3, ws)
cap.set(4, hs)
alpha = 0.15  # smoothing factor

with mp_face.FaceDetection(min_detection_confidence=0.5) as detector:
    while True:
        success, img = cap.read()
        if not success:
            break

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = detector.process(img_rgb)
        h, w, _ = img.shape

        if results.detections:
            det = results.detections[0]
            bbox = det.location_data.relative_bounding_box
            x, y, bw, bh = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
            cx, cy = x + bw // 2, y + bh // 2

            # Convert position to servo-like degrees (simulated)
            servo_x_new = np.interp(cx, [0, w], [0, 180])
            servo_y_new = np.interp(cy, [0, h], [0, 180])

            # Smooth motion
            servo_pos[0] = servo_pos[0] * (1 - alpha) + servo_x_new * alpha
            servo_pos[1] = servo_pos[1] * (1 - alpha) + servo_y_new * alpha

            # Draw bounding box and info
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.circle(img, (cx, cy), 10, (0, 0, 255), -1)
            cv2.putText(img, f"Target Locked ({cx},{cy})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(img, "TARGET LOCKED", (850, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        else:
            cv2.putText(img, "NO TARGET", (850, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show simulated servo position
        cv2.putText(img, f"Servo X: {int(servo_pos[0])}°", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(img, f"Servo Y: {int(servo_pos[1])}°", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Face Tracking (Simulated)", img)

        # Quit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
