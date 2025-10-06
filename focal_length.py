import cv2
import mediapipe as mp

# ---- CONFIG ----
KNOWN_FACE_WIDTH_CM = 15.0   # Your real face width
D_REAL_CM = 50.0             # Distance from camera to face in cm

# Initialize MediaPipe face detection
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(min_detection_confidence=0.5)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to RGB for MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(frame_rgb)

    if results.detections:
        # Use the first detected face
        face = results.detections[0]
        bbox = face.location_data.relative_bounding_box
        h, w, _ = frame.shape

        # Face width in pixels
        face_width_px = int(bbox.width * w)

        # Calculate focal length
        focal_length = (face_width_px * D_REAL_CM) / KNOWN_FACE_WIDTH_CM

        print(f"Face width (px): {face_width_px}, Estimated Focal Length: {focal_length:.2f}")

        # Draw bounding box
        x1 = int(bbox.xmin * w)
        y1 = int(bbox.ymin * h)
        x2 = x1 + face_width_px
        y2 = y1 + int(bbox.height * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    cv2.imshow("Calibration", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
