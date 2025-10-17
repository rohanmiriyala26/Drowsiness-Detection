# inference_utils.py
import os
import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.decomposition import PCA
import mediapipe as mp

# constants (adjust if needed)
FS = 30.0                # assumed fps for videos / webcam
WINDOW_SEC = 8           # window length for model (seconds)
WINDOW_LEN = int(WINDOW_SEC * FS)  # e.g. 8 * 30 = 240
HOP_SEC = 2
HOP_LEN = int(HOP_SEC * FS)

# --------------------------
# Face ROI extractor (Haar fallback) - returns full-face crop
# --------------------------
_haar = None
def _haar_detector():
    global _haar
    if _haar is None:
        _haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if _haar.empty():
            raise RuntimeError("Could not load haarcascade_frontalface_default.xml from cv2")
    return _haar

def extract_face_roi(frame, out_size=(64,64)):
    """
    Input: BGR frame (cv2)
    Output: RGB resized face crop (out_size) or zero array if no face found.
    """
    h, w = frame.shape[:2]
    det = _haar_detector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return np.zeros((out_size[0], out_size[1], 3), dtype=np.uint8)
    x,y,fw,fh = faces[0]
    x1 = max(0, x); y1 = max(0, y)
    x2 = min(w, x+fw); y2 = min(h, y+fh)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((out_size[0], out_size[1], 3), dtype=np.uint8)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop_resized = cv2.resize(crop_rgb, out_size)
    return crop_resized

# --------------------------
# rPPG helpers (Green / POS / CHROM) - simple implementations
# --------------------------
def bandpass(sig, fs=FS, low=0.7, high=4.0, order=3):
    if len(sig) < 4:
        return sig
    ny = 0.5 * fs
    lown, highn = max(1e-6, low/ny), min(0.999, high/ny)
    b, a = butter(order, [lown, highn], btype='band')
    try:
        return filtfilt(b, a, sig)
    except Exception:
        return sig

def mean_rgb_timeseries(frames):
    # frames: list/ndarray of RGB crops shape (T, H, W, 3)
    if len(frames) == 0:
        return np.zeros((0,3))
    arr = np.array([f.mean(axis=(0,1)) for f in frames])  # (T,3)
    return arr

def rppg_green(frames, fs=FS):
    rgb = mean_rgb_timeseries(frames)
    if rgb.size == 0:
        return np.zeros(0)
    g = rgb[:,1].astype(float)
    g = (g - g.mean()) / (g.std() + 1e-8)
    return bandpass(g, fs=fs)

def rppg_pos(frames, fs=FS):
    rgb = mean_rgb_timeseries(frames)
    if rgb.size == 0:
        return np.zeros(0)
    X = (rgb - rgb.mean(axis=0)) / (rgb.std(axis=0) + 1e-8)
    S = X[:,0] - X[:,1]
    return bandpass(S, fs=fs)

def rppg_chrom(frames, fs=FS):
    rgb = mean_rgb_timeseries(frames)
    if rgb.size == 0:
        return np.zeros(0)
    X = (rgb - rgb.mean(axis=0)) / (rgb.std(axis=0) + 1e-8)
    S = X[:,0] - 0.5*X[:,1] - 0.5*X[:,2]
    return bandpass(S, fs=fs)

def fuse_signals(signals, fs=FS):
    sigs = [s for s in signals if s is not None and len(s)>0]
    if not sigs:
        return np.zeros(0)
    L = min(len(s) for s in sigs)
    S = np.stack([s[:L] for s in sigs], axis=1)
    # PCA fallback for robust component
    try:
        pca = PCA(n_components=1)
        comp = pca.fit_transform(S)[:,0]
        comp = (comp - comp.mean()) / (comp.std() + 1e-8)
        return bandpass(comp, fs=fs)
    except Exception:
        return bandpass(S[:,0], fs=fs)

# --------------------------
# Convert peaks -> HR series
# --------------------------
def peaks_to_hr(peaks, fs=FS):
    if len(peaks) < 2:
        return np.array([])
    rr = np.diff(peaks) / fs
    hr = 60.0 / rr
    return hr

def estimate_hr_series(signal, fs=FS, win_sec=WINDOW_SEC, hop_sec=HOP_SEC):
    N = len(signal)
    if N == 0:
        return np.array([]), np.array([])
    win = int(win_sec * fs); hop = int(hop_sec * fs)
    hrs, times = [], []
    for start in range(0, max(1, N - win + 1), hop):
        seg = signal[start:start+win]
        if len(seg) < win:
            break
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        peaks, _ = find_peaks(seg, distance=int(0.3*fs))
        hr = peaks_to_hr(peaks, fs=fs)
        if hr.size > 0:
            hrs.append(np.median(hr))
            times.append((start + win/2) / fs)
    return np.array(times), np.array(hrs)

# --------------------------
# EAR calculation via mediapipe landmarks
# --------------------------
mp_face_mesh = mp.solutions.face_mesh
# Common Mediapipe landmark indices for eyes
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [13, 14, 78, 308]  # upper,lower,left,right

def euclid(a,b):
    a = np.array(a); b = np.array(b)
    return np.linalg.norm(a-b)

def eye_aspect_ratio_from_landmarks(landmarks, eye_idxs, image_w, image_h):
    pts = [(int(landmarks[i].x * image_w), int(landmarks[i].y * image_h)) for i in eye_idxs]
    # Using indices: [p0,p1,p2,p3,p4,p5] mapping to typical EAR formula
    if len(pts) < 6:
        return 0.0
    A = euclid(pts[1], pts[5])
    B = euclid(pts[2], pts[4])
    C = euclid(pts[0], pts[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio_from_landmarks(landmarks, image_w, image_h):
    try:
        up = (int(landmarks[13].x * image_w), int(landmarks[13].y * image_h))
        low = (int(landmarks[14].x * image_w), int(landmarks[14].y * image_h))
        left = (int(landmarks[78].x * image_w), int(landmarks[78].y * image_h))
        right = (int(landmarks[308].x * image_w), int(landmarks[308].y * image_h))
        A = euclid(up, low)
        B = euclid(left, right)
        if B == 0:
            return 0.0
        return A / B
    except Exception:
        return 0.0

# --------------------------
# Build fused rPPG window from buffered face crops
# --------------------------
def compute_fused_rppg_from_buffer(face_crops, fs=FS):
    """
    face_crops: list of RGB cropped face images (len >= WINDOW_LEN ideally)
    returns: fused 1D signal
    """
    if len(face_crops) == 0:
        return np.zeros(0)
    g = rppg_green(face_crops, fs=fs)
    p = rppg_pos(face_crops, fs=fs)
    c = rppg_chrom(face_crops, fs=fs)
    fused = fuse_signals([g, p, c], fs=fs)
    return fused

# --------------------------
# Prepare model input from fused signal
# --------------------------
def prepare_model_input_from_fused(fused, target_len=WINDOW_LEN):
    """
    Ensure fused length >= target_len, then normalize and return shape (1, target_len, 1)
    """
    if len(fused) < target_len:
        return None
    seg = fused[:target_len]
    seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-8)
    return seg.reshape(1, target_len, 1).astype(np.float32)
