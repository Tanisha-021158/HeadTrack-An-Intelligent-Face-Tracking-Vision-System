# http://localhost:5000
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import math
from flask import Flask, Response, render_template, jsonify, request

app = Flask(__name__)

# --- Camera / processing globals ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Camera not accessible")

# prefer 1280x720, but fallback if camera doesn't support
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(min_detection_confidence=0.5)

# Shared state
latest_frame = None
faces_info = []
faces_lock = threading.Lock()

# Tracking / lock state
tracked_faces = {}
next_face_id = 1
locked_face_id = None

# Servo sim & smoothing
servo_pos = [90.0, 90.0]
alpha = 0.12

# Calibration defaults
KNOWN_FACE_WIDTH_CM = 15.0
FOCAL_LENGTH = 420.0

# Target zone size
TARGET_ZONE_SIZE = 200

# Matching threshold
MATCH_DISTANCE_THRESHOLD_PX = 180 #if face is being recognized as new too quickly change it to (200-220)

running = True

def process_frames():
    global latest_frame, faces_info, tracked_faces, next_face_id, locked_face_id, servo_pos
    global FOCAL_LENGTH, KNOWN_FACE_WIDTH_CM

    ptime = time.time()
    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        h, w, _ = frame.shape
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(img_rgb)

        detections = []
        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                x = int((bbox.xmin + bbox.width / 2) * w)
                y = int((bbox.ymin + bbox.height / 2) * h)
                bw = max(2, int(bbox.width * w))
                bh = max(2, int(bbox.height * h))
                detections.append({'cx': x, 'cy': y, 'bw': bw, 'bh': bh})

        # --- Tracking ---
        new_tracked = {}
        used_tracked_ids = set()
        global next_face_id
        for det in detections:
            best_id = None
            best_dist = float('inf')
            for tid, info in tracked_faces.items():
                dx = det['cx'] - info['x']
                dy = det['cy'] - info['y']
                d = math.hypot(dx, dy)
                if d < best_dist:
                    best_dist = d
                    best_id = tid
            if best_id is not None and best_dist < MATCH_DISTANCE_THRESHOLD_PX and best_id not in used_tracked_ids:
                new_tracked[best_id] = {'x': det['cx'], 'y': det['cy'], 'bw': det['bw'], 'bh': det['bh'], 'last_seen': time.time()}
                used_tracked_ids.add(best_id)
            else:
                new_id = next_face_id
                next_face_id += 1
                new_tracked[new_id] = {'x': det['cx'], 'y': det['cy'], 'bw': det['bw'], 'bh': det['bh'], 'last_seen': time.time()}
                used_tracked_ids.add(new_id)

        nowt = time.time()
        for tid, info in tracked_faces.items():
            if tid not in used_tracked_ids and (nowt - info.get('last_seen', 0)) < 0.5:
                new_tracked[tid] = info

        tracked_faces = new_tracked

        # Choose target
        target = None
        if locked_face_id is not None and locked_face_id in tracked_faces:
            target = {'id': locked_face_id, **tracked_faces[locked_face_id]}
        elif len(tracked_faces) > 0:
            img_cx, img_cy = w//2, h//2
            best = None
            best_score = float('inf')
            for tid, info in tracked_faces.items():
                score = abs(info['x'] - img_cx) + abs(info['y'] - img_cy)
                if score < best_score:
                    best = (tid, info)
                    best_score = score
            if best:
                target = {'id': best[0], **best[1]}

        # Update servo simulated
        if target:
            servo_x_new = np.interp(target['x'], [0, w], [0, 180])
            servo_y_new = np.interp(target['y'], [0, h], [0, 180])
            servo_pos[0] = servo_pos[0] * (1 - alpha) + servo_x_new * alpha
            servo_pos[1] = servo_pos[1] * (1 - alpha) + servo_y_new * alpha

        # Build faces_info
        tmp_faces = []
        for tid, info in tracked_faces.items():
            bw = info['bw']
            distance_cm = (KNOWN_FACE_WIDTH_CM * FOCAL_LENGTH) / bw if bw > 0 else None
            img_cx, img_cy = w//2, h//2
            offset_x = info['x'] - img_cx
            offset_y = info['y'] - img_cy
            offset_px = int(math.hypot(offset_x, offset_y))
            pixel_per_cm = bw / KNOWN_FACE_WIDTH_CM if KNOWN_FACE_WIDTH_CM>0 else None
            offset_cm = offset_px / pixel_per_cm if pixel_per_cm and pixel_per_cm>0 else None
            tmp_faces.append({
                'id': int(tid),
                'cx': int(info['x']),
                'cy': int(info['y']),
                'bw': int(info['bw']),
                'bh': int(info['bh']),
                'distance_cm': float(distance_cm) if distance_cm is not None else None,
                'offset_px': int(offset_px),
                'offset_cm': float(offset_cm) if offset_cm is not None else None,
                'last_seen': info.get('last_seen', nowt)
            })

        # Draw overlays
        vis = frame.copy()
        img_cx, img_cy = w//2, h//2
        cv2.line(vis, (img_cx - 20, img_cy), (img_cx + 20, img_cy), (0,255,0), 2)
        cv2.line(vis, (img_cx, img_cy - 20), (img_cx, img_cy + 20), (0,255,0), 2)

        # --- Draw faces with improved locked face ---
        for f in tmp_faces:
            tid = f['id']
            bx1 = int(f['cx'] - f['bw']//2)
            by1 = int(f['cy'] - f['bh']//2)
            bx2 = int(f['cx'] + f['bw']//2)
            by2 = int(f['cy'] + f['bh']//2)

            # Default values
            color = (0, 200, 255)
            thickness = 2
            dot_radius = 5

            if locked_face_id is not None and tid == locked_face_id:
                # Draw a red target circle with center dot and coordinates
                circle_radius = max(20, min(60, f['bw']//3))
                cv2.circle(vis, (f['cx'], f['cy']), circle_radius, (0, 0, 255), 3)  # red ring
                cv2.circle(vis, (f['cx'], f['cy']), 6, (0, 0, 255), -1)  # red center dot
                # Crosshair axes (leave a gap inside the ring)
                gap = circle_radius + 2
                # Vertical axis
                cv2.line(vis, (f['cx'], 0), (f['cx'], max(0, f['cy'] - gap)), (0, 0, 0), 1)
                cv2.line(vis, (f['cx'], min(vis.shape[0], f['cy'] + gap)), (f['cx'], vis.shape[0]-1), (0, 0, 0), 1)
                # Horizontal axis
                cv2.line(vis, (0, f['cy']), (max(0, f['cx'] - gap), f['cy']), (0, 0, 0), 1)
                cv2.line(vis, (min(vis.shape[1], f['cx'] + gap), f['cy']), (vis.shape[1]-1, f['cy']), (0, 0, 0), 1)
                # Coordinates near the target in blue
                cv2.putText(vis, f"[{f['cx']}, {f['cy']}]", (f['cx'] + circle_radius + 8, f['cy']),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                # Subtle bounding box to retain context
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 0, 139), 2)
            else:
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, thickness)
                cv2.circle(vis, (f['cx'], f['cy']), dot_radius, color, -1)

            cv2.putText(vis, f"Face {tid}", (bx1, by1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            if f['distance_cm'] is not None:
                cv2.putText(vis, f"{int(f['distance_cm'])} cm", (bx1, by2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2)
            cv2.putText(vis, f"{f['offset_px']} px", (bx1, by2+40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,255,255), 1)

        # Servo & status
        cv2.putText(vis, f"Servo X: {int(servo_pos[0])}°", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(vis, f"Servo Y: {int(servo_pos[1])}°", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        if target:
            if locked_face_id:
                # TOP-RIGHT magenta label similar to provided screenshot
                label = "TARGET LOCKED"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
                cv2.putText(vis, label, (w - tw - 12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
            else:
                cv2.putText(vis, "Targeting", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255), 2)

        # FPS
        ctime = time.time()
        fps = 1.0 / (ctime - ptime) if (ctime - ptime) > 1e-6 else 0.0
        ptime = ctime
        cv2.putText(vis, f"FPS: {int(fps)}", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,255), 2)

        # encode frame
        ret2, jpg = cv2.imencode('.jpg', vis)
        if not ret2:
            continue
        jpg_bytes = jpg.tobytes()

        with faces_lock:
            faces_info = tmp_faces
            latest_frame = jpg_bytes

        time.sleep(0.01)

# Start processing thread
proc_thread = threading.Thread(target=process_frames, daemon=True)
proc_thread.start()

# --- Flask endpoints ---
@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():
    global latest_frame
    while True:
        with faces_lock:
            frame = latest_frame
        if frame is None:
            black = np.zeros((480,640,3), dtype=np.uint8)
            _, tmp = cv2.imencode('.jpg', black)
            frame = tmp.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/faces')
def get_faces():
    with faces_lock:
        data = {
            'faces': faces_info,
            'locked_face_id': locked_face_id,
            'focal_length': FOCAL_LENGTH,
            'known_face_width_cm': KNOWN_FACE_WIDTH_CM
        }
    return jsonify(data)

@app.route('/lock', methods=['POST'])
def lock_face():
    global locked_face_id
    data = request.json or {}
    fid = data.get('id')
    if fid is None:
        return jsonify({'ok': False, 'error': 'missing id'}), 400
    fid = int(fid)
    with faces_lock:
        present_ids = {f['id'] for f in faces_info}
    if fid in present_ids:
        locked_face_id = fid
        return jsonify({'ok': True, 'locked': fid})
    else:
        return jsonify({'ok': False, 'error': 'id not present'}), 404

@app.route('/unlock', methods=['POST'])
def unlock_face():
    global locked_face_id
    locked_face_id = None
    return jsonify({'ok': True})

@app.route('/set_calibration', methods=['POST'])
def set_calibration():
    global FOCAL_LENGTH, KNOWN_FACE_WIDTH_CM
    data = request.json or {}
    fl = data.get('focal_length')
    kfw = data.get('known_face_width_cm')
    if fl is not None:
        try:
            FOCAL_LENGTH = float(fl)
        except:
            pass
    if kfw is not None:
        try:
            KNOWN_FACE_WIDTH_CM = float(kfw)
        except:
            pass
    return jsonify({'ok': True, 'focal_length': FOCAL_LENGTH, 'known_face_width_cm': KNOWN_FACE_WIDTH_CM})

@app.route('/calibrate_with_distance', methods=['POST'])
def calibrate_with_distance():
    data = request.json or {}
    known_distance_cm = float(data.get('known_distance_cm', 0))
    if known_distance_cm <= 0:
        return jsonify({'ok': False, 'error': 'invalid known_distance_cm'}), 400

    with faces_lock:
        if len(faces_info) == 0:
            return jsonify({'ok': False, 'error': 'no face to calibrate'}), 400
        img_cx = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) // 2)
        img_cy = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) // 2)
        best = min(faces_info, key=lambda f: abs(f['cx']-img_cx) + abs(f['cy']-img_cy))
        bw = best['bw']
    if bw <= 0:
        return jsonify({'ok': False, 'error': 'bad bw'}), 500
    new_f = (bw * known_distance_cm) / KNOWN_FACE_WIDTH_CM
    global FOCAL_LENGTH
    FOCAL_LENGTH = new_f
    return jsonify({'ok': True, 'focal_length': FOCAL_LENGTH})

@app.route('/set_target_zone', methods=['POST'])
def set_target_zone():
    global TARGET_ZONE_SIZE
    data = request.json or {}
    val = int(data.get('size', TARGET_ZONE_SIZE))
    TARGET_ZONE_SIZE = max(20, min(1000, val))
    return jsonify({'ok': True, 'target_zone_size': TARGET_ZONE_SIZE})

@app.route('/stop', methods=['POST'])
def stop_server():
    global running
    running = False
    return jsonify({'ok': True})

if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        running = False
        cap.release()
        face_detector.close()
