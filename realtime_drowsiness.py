# realtime_drowsiness.py
import os
import cv2
import numpy as np
import mediapipe as mp
from inference_utils import (
    extract_face_roi, compute_fused_rppg_from_buffer,
    prepare_model_input_from_fused, WINDOW_LEN, FS,
    eye_aspect_ratio_from_landmarks, mouth_aspect_ratio_from_landmarks, mp_face_mesh
)
from tensorflow.keras.models import load_model
from collections import deque

# -----------------------------
# Model and thresholds
# -----------------------------
MODEL_PATH = os.path.join("models", "drowsiness_hr_model.h5")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Place your model there.")

hr_model = load_model(MODEL_PATH)

EAR_DROWSY_THRESHOLD = 0.20
EAR_SLIGHT_THRESHOLD = 0.25
HR_LOW_THRESHOLD = 55.0
DROWSY_RATIO_HIGH = 0.4
DROWSY_RATIO_MODERATE = 0.2


# -----------------------------
# Classification rule
# -----------------------------
def classify_state(avg_hr, ear, hr_baseline=None):
    score = 0.0
    if avg_hr is None:
        avg_hr = 999.0
    if ear is None:
        ear = 1.0

    if avg_hr < HR_LOW_THRESHOLD:
        score += 0.5
    if ear < EAR_DROWSY_THRESHOLD:
        score += 0.5
    elif ear < EAR_SLIGHT_THRESHOLD:
        score += 0.2

    if hr_baseline is not None and hr_baseline - avg_hr > 8:
        score += 0.3

    label = "Alert"
    if score >= 0.6:
        label = "Drowsy"
    elif score >= 0.25:
        label = "Slightly Drowsy"
    return label, min(1.0, score)


# -----------------------------
# LIVE STREAM
# -----------------------------
def gen_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (cv2.VideoCapture(0))")

    face_buffer = deque(maxlen=WINDOW_LEN)
    hr_history = deque(maxlen=8)
    ear_history = deque(maxlen=8)
    hr_baseline = None

    # new: rolling window stats
    window_size = 150  # ~2.5 seconds at 60fps
    hr_window, ear_window = [], []
    low_ear_count = 0

    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            face_crop = extract_face_roi(frame, out_size=(64, 64))
            face_buffer.append(face_crop)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mp_face.process(frame_rgb)
            ear_val = None
            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]
                ear_l = eye_aspect_ratio_from_landmarks(lm, [33,160,158,133,153,144], w, h)
                ear_r = eye_aspect_ratio_from_landmarks(lm, [362,385,387,263,373,380], w, h)
                ear_val = float(np.nanmean([ear_l, ear_r]))

            avg_hr = None
            if len(face_buffer) == WINDOW_LEN:
                fused = compute_fused_rppg_from_buffer(list(face_buffer), fs=FS)
                model_input = prepare_model_input_from_fused(fused, target_len=WINDOW_LEN)
                if model_input is not None:
                    try:
                        hr_pred = float(hr_model.predict(model_input, verbose=0).ravel()[0])
                        hr_history.append(hr_pred)
                        avg_hr = float(np.mean(hr_history))
                        if hr_baseline is None and len(hr_history) >= 4:
                            hr_baseline = float(np.mean(list(hr_history)[:4]))
                    except Exception:
                        avg_hr = None

            # --- window logic here ---
            hr_window.append(avg_hr if avg_hr else 0)
            ear_window.append(ear_val if ear_val else 1)
            if len(hr_window) > window_size:
                hr_window.pop(0)
                ear_window.pop(0)

            if ear_val and ear_val < EAR_DROWSY_THRESHOLD:
                low_ear_count += 1

            if frame_idx % window_size == 0 and frame_idx != 0:
                avg_hr_win = np.mean(hr_window)
                low_ear_percent = low_ear_count / window_size * 100
                print(f"[LIVE] AvgHR={avg_hr_win:.2f}, LowEAR%={low_ear_percent:.1f}")

            # classify state
            label, score = classify_state(avg_hr, ear_val, hr_baseline)

            color = (0,255,0) if label=="Alert" else ((0,165,255) if label=="Slightly Drowsy" else (0,0,255))
            cv2.putText(frame, f"HR: {avg_hr:.1f} bpm" if avg_hr else "HR: --", (16,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, f"EAR: {ear_val:.2f}" if ear_val else "EAR: --", (16,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, f"State: {label}", (16,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            ret2, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    finally:
        cap.release()
        mp_face.close()


# -----------------------------
# UPLOADED VIDEO
# -----------------------------
def process_video_file(infile_path, out_dir="static/uploads", out_prefix="annotated_"):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(infile_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FS
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_name = out_prefix + os.path.basename(infile_path).rsplit(".",1)[0] + ".mp4"
    out_path = os.path.join(out_dir, out_name)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w,h))

    face_buffer = deque(maxlen=WINDOW_LEN)
    hr_history = deque(maxlen=8)
    total_frames = 0
    drowsy_frames = 0
    ear_history_all = []

    # rolling window
    window_size = int(fps * 2.5)
    hr_window, ear_window = [], []
    low_ear_count = 0

    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1

            face_crop = extract_face_roi(frame, out_size=(64,64))
            face_buffer.append(face_crop)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mp_face.process(frame_rgb)
            ear_val = None
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                ear_l = eye_aspect_ratio_from_landmarks(lm, [33,160,158,133,153,144], frame.shape[1], frame.shape[0])
                ear_r = eye_aspect_ratio_from_landmarks(lm, [362,385,387,263,373,380], frame.shape[1], frame.shape[0])
                ear_val = float(np.nanmean([ear_l, ear_r]))
                ear_history_all.append(ear_val)

            avg_hr = None
            if len(face_buffer) == WINDOW_LEN:
                fused = compute_fused_rppg_from_buffer(list(face_buffer), fs=FS)
                model_input = prepare_model_input_from_fused(fused, target_len=WINDOW_LEN)
                if model_input is not None:
                    try:
                        hr_pred = float(hr_model.predict(model_input, verbose=0).ravel()[0])
                        hr_history.append(hr_pred)
                        avg_hr = float(np.mean(hr_history))
                    except Exception:
                        avg_hr = None

            # --- window logic ---
            hr_window.append(avg_hr if avg_hr else 0)
            ear_window.append(ear_val if ear_val else 1)
            if len(hr_window) > window_size:
                hr_window.pop(0)
                ear_window.pop(0)
            if ear_val and ear_val < EAR_DROWSY_THRESHOLD:
                low_ear_count += 1
            if total_frames % window_size == 0:
                avg_hr_win = np.mean(hr_window)
                low_ear_percent = low_ear_count / window_size * 100
                print(f"[UPLOAD] Frame {total_frames} - AvgHR={avg_hr_win:.2f}, LowEAR%={low_ear_percent:.1f}")

            # classify
            label, score = classify_state(avg_hr, ear_val, hr_baseline=None)
            if label == "Drowsy":
                drowsy_frames += 1

            color = (0,255,0) if label=="Alert" else ((0,165,255) if label=="Slightly Drowsy" else (0,0,255))
            cv2.putText(frame, f"HR: {avg_hr:.1f} bpm" if avg_hr else "HR: --", (16,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, f"EAR: {ear_val:.2f}" if ear_val else "EAR: --", (16,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            cv2.putText(frame, f"State: {label}", (16,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
        mp_face.close()

    drowsiness_ratio = drowsy_frames / max(total_frames, 1)
    avg_hr_overall = float(np.mean(list(hr_history))) if len(hr_history)>0 else None
    avg_ear_overall = float(np.mean(ear_history_all)) if len(ear_history_all)>0 else None

    summary = {
        "annotated_video": out_path,
        "total_frames": total_frames,
        "drowsy_frames": drowsy_frames,
        "drowsiness_ratio": drowsiness_ratio,
        "avg_hr": avg_hr_overall,
        "avg_ear": avg_ear_overall
    }
    return summary
