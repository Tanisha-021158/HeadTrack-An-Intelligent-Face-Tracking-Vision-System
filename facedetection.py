import cv2
import numpy as np
import time

# Load Haar cascade
classifierFace = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Start webcam
videoCam = cv2.VideoCapture(0)

if not videoCam.isOpened():
    print("❌ The camera is not accessible")
    exit()

while True:
    ret, frame = videoCam.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = classifierFace.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Display text
    text = f"Faces Detected: {len(faces)}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Face Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

videoCam.release()
cv2.destroyAllWindows()
