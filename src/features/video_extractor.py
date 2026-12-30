"""
src/features/video_extractor.py

Reusable, CPU-only facial video feature extractor with explicit landmark-backend
parity checks so `opencv_haar_fallback` is never silently passed off as
`dlib`-equivalent facial landmark features.

Supported backends (in preference order when `backend="auto"` or `None`):
  1. `dlib_68` — Exact training parity with the FaceForensics++ c40 thesis table.
     Requires `dlib==19.24.6` and `shape_predictor_68_face_landmarks.dat`
     (set via `DEEPFAKE_SHAPE_PREDICTOR` or placed in `data/`).
  2. `mediapipe_facemesh` — Approximate CPU 468-landmark backend (6-point EAR
     and forehead-chin/cheek-cheek geometry). Requires a MediaPipe release that
     exposes `mp.solutions.face_mesh` (e.g., `mediapipe<0.10.30`). Minor
     cross-backend coordinate shift vs. `dlib_68` is flagged explicitly.
  3. `opencv_haar_fallback` — Exploratory fallback ONLY when `strict=False`.
     Detects only a square face bounding box; it CANNOT measure eye landmarks
     (`ear_std=0.0`, `ear_min=0.0`) and `lm_ratio_var` reflects Haar box jitter
     rather than facial landmark geometry. Marked `inference_reliable=False`
     with an explicit `feature_skew_warning`.

Computes the 3 canonical Phase 4 features (`ear_std`, `ear_min`, `lm_ratio_var`)
plus richer Phase 3 temporal, pose, frequency, and face-boundary features:
  - Blink count & blink rate per minute
  - Geometry ratio distribution (mean, var, skew, IQR)
  - Facial asymmetry & approximate head-pose jitter
  - Face-interior vs. blending-boundary color delta & Laplacian sharpness ratio
  - High-frequency DCT energy & brightness stats
  - Throughput / latency (ms per sampled frame on CPU)
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.fftpack import dct
from scipy.spatial import distance as dist
from scipy.stats import skew

from src.utils.config import SHAPE_PREDICTOR_PATH

# MediaPipe 468-landmark eye indices (matching dlib 6-point EAR geometry)
MP_LEFT_EYE = [33, 160, 158, 133, 153, 144]
MP_RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Key MediaPipe anchor landmarks for geometry ratio variance & asymmetry
MP_NOSE_TIP = 1
MP_CHIN = 152
MP_LEFT_CHEEK = 234
MP_RIGHT_CHEEK = 454
MP_FOREHEAD = 10
MP_MOUTH_LEFT = 61
MP_MOUTH_RIGHT = 291

# dlib 68-landmark indices (exact training parity)
DLIB_LEFT_EYE = list(range(36, 42))
DLIB_RIGHT_EYE = list(range(42, 48))

LANDMARK_BACKEND_REQUIREMENTS: str = (
    "Landmark extraction requires one of:\n"
    "  1) Exact training parity (dlib 68-point): install `dlib==19.24.6`, download "
    "`shape_predictor_68_face_landmarks.dat`, and set "
    "`DEEPFAKE_SHAPE_PREDICTOR=/path/to/shape_predictor_68_face_landmarks.dat`.\n"
    "  2) Approximate CPU landmark backend (MediaPipe Face Mesh): install a "
    "MediaPipe version exposing `mp.solutions.face_mesh` (e.g., `pip install \"mediapipe<0.10.30\"`).\n"
    "Pass `strict=False` only for exploratory boundary/DCT inspection with `opencv_haar_fallback` "
    "(NOT valid for scoring with `models/best_model.joblib`)."
)

_HAAR_SKEW_WARNING: str = (
    "TRAIN/INFERENCE FEATURE SKEW: `opencv_haar_fallback` cannot extract eye landmarks "
    "(`ear_std=0.0`, `ear_min=0.0`) and computes `lm_ratio_var` from Haar bounding boxes "
    "rather than 68-point dlib facial landmarks. Predictions from `models/best_model.joblib` "
    "are NOT valid under this backend."
)

_MEDIAPIPE_SHIFT_NOTE: str = (
    "Cross-backend note: `mediapipe_facemesh` approximates the 68-point dlib eye/geometry "
    "features used during training; minor landmark-coordinate shift vs. dlib may occur."
)


class LandmarkBackendUnavailableError(RuntimeError):
    """Raised in strict mode when neither dlib nor MediaPipe landmarks are available."""


def _compute_ear(pts_6: np.ndarray) -> float:
    a = dist.euclidean(pts_6[1], pts_6[5])
    b = dist.euclidean(pts_6[2], pts_6[4])
    c = dist.euclidean(pts_6[0], pts_6[3])
    if c <= 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def _count_blinks(ear_vals: list[float], threshold: float = 0.20, min_frames: int = 1) -> int:
    blinks = 0
    closed_run = 0
    for val in ear_vals:
        if val < threshold:
            closed_run += 1
        else:
            if closed_run >= min_frames:
                blinks += 1
            closed_run = 0
    if closed_run >= min_frames:
        blinks += 1
    return blinks


def _boundary_artifacts(frame_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> tuple[float, float]:
    """
    Compare face interior against a dilated outer ring (blending-boundary proxy):
      - color_diff: L2 distance between mean BGR of interior and ring
      - sharpness_ratio: Laplacian variance of interior / outer ring
    """
    h, w = frame_bgr.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c - x1c < 16 or y2c - y1c < 16:
        return 0.0, 1.0

    bw = x2c - x1c
    bh = y2c - y1c
    pad_x = max(4, int(bw * 0.15))
    pad_y = max(4, int(bh * 0.15))
    ox1, oy1 = max(0, x1c - pad_x), max(0, y1c - pad_y)
    ox2, oy2 = min(w, x2c + pad_x), min(h, y2c + pad_y)

    interior = frame_bgr[y1c:y2c, x1c:x2c]
    outer_patch = frame_bgr[oy1:oy2, ox1:ox2]

    mask = np.ones(outer_patch.shape[:2], dtype=bool)
    iy1, iy2 = y1c - oy1, y2c - oy1
    ix1, ix2 = x1c - ox1, x2c - ox1
    mask[iy1:iy2, ix1:ix2] = False
    ring_pixels = outer_patch[mask]
    if ring_pixels.size == 0:
        return 0.0, 1.0

    mean_in = interior.mean(axis=(0, 1))
    mean_ring = ring_pixels.mean(axis=0)
    color_diff = float(np.linalg.norm(mean_in - mean_ring))

    gray_in = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY)
    gray_out = cv2.cvtColor(outer_patch, cv2.COLOR_BGR2GRAY)
    lap_in = float(cv2.Laplacian(gray_in, cv2.CV_64F).var())
    lap_out = float(cv2.Laplacian(gray_out, cv2.CV_64F).var())
    sharp_ratio = float(lap_in / (lap_out + 1e-6))

    return color_diff, sharp_ratio


def _try_build_dlib_predictor(shape_predictor_path: Path = SHAPE_PREDICTOR_PATH):
    """Return (dlib_detector, dlib_shape_predictor) if dlib and .dat weights exist."""
    if not shape_predictor_path.exists():
        return None
    try:
        import dlib

        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(shape_predictor_path))
        return detector, predictor
    except (ImportError, RuntimeError, OSError):
        return None


def _try_build_mediapipe_mesh():
    try:
        import mediapipe as mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            return mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
    except (ImportError, AttributeError, RuntimeError):
        return None
    return None


def get_landmark_backend_status(shape_predictor_path: Path = SHAPE_PREDICTOR_PATH) -> dict:
    """
    Inspect which facial landmark backends are available in the current environment
    without silently equating `opencv_haar_fallback` to `dlib_68`.
    """
    dlib_pair = _try_build_dlib_predictor(shape_predictor_path)
    dlib_ok = dlib_pair is not None

    mp_mesh = _try_build_mediapipe_mesh()
    mp_ok = mp_mesh is not None
    if mp_mesh is not None:
        mp_mesh.close()

    if dlib_ok:
        preferred = "dlib_68"
        parity = "exact_dlib_68"
        warning = None
    elif mp_ok:
        preferred = "mediapipe_facemesh"
        parity = "approx_mediapipe_468"
        warning = _MEDIAPIPE_SHIFT_NOTE
    else:
        preferred = "opencv_haar_fallback"
        parity = "none_haar_fallback"
        warning = _HAAR_SKEW_WARNING

    return {
        "preferred_backend": preferred,
        "dlib_available": dlib_ok,
        "dlib_shape_predictor_exists": shape_predictor_path.exists(),
        "mediapipe_available": mp_ok,
        "landmarks_available": dlib_ok or mp_ok,
        "training_parity": parity,
        "inference_reliable": dlib_ok or mp_ok,
        "feature_skew_warning": warning,
        "requirements": LANDMARK_BACKEND_REQUIREMENTS,
    }


def extract_video_features_cpu(
    video_path: str | Path,
    frame_step: int = 5,
    max_frames: int = 100,
    backend: str | None = None,
    strict: bool = False,
) -> dict:
    """
    Extract interpretable physiological, geometric, temporal, frequency, and
    blending-boundary features from a video file on CPU.

    Parameters
    ----------
    video_path : str | Path
        Path to input video file.
    frame_step : int, default=5
        Sample every `frame_step`-th frame.
    max_frames : int, default=100
        Maximum number of sampled frames to process.
    backend : {"auto", "dlib", "mediapipe", "opencv_haar_fallback", None}, default=None
        Explicit backend selection. `None` or `"auto"` prefers `dlib_68`
        (exact training parity), then `mediapipe_facemesh`, and only falls back
        to `opencv_haar_fallback` when `strict=False`.
    strict : bool, default=False
        If True, raise `LandmarkBackendUnavailableError` whenever a landmark
        backend (`dlib_68` or `mediapipe_facemesh`) is unavailable instead of
        silently falling back to `opencv_haar_fallback`.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    valid_backends = {None, "auto", "dlib", "mediapipe", "opencv_haar_fallback"}
    if backend not in valid_backends:
        raise ValueError(f"Unknown backend {backend!r}. Expected one of {sorted(b or 'None' for b in valid_backends)}.")

    if strict and backend == "opencv_haar_fallback":
        raise LandmarkBackendUnavailableError(
            "Strict landmark mode forbids `opencv_haar_fallback`.\n" + LANDMARK_BACKEND_REQUIREMENTS
        )

    dlib_pair = None
    face_mesh = None

    if backend in (None, "auto"):
        dlib_pair = _try_build_dlib_predictor()
        if dlib_pair is None:
            face_mesh = _try_build_mediapipe_mesh()
    elif backend == "dlib":
        dlib_pair = _try_build_dlib_predictor()
        if dlib_pair is None:
            raise LandmarkBackendUnavailableError(
                "Requested backend `dlib` is unavailable (missing `dlib` package or "
                f"shape predictor at {SHAPE_PREDICTOR_PATH}).\n" + LANDMARK_BACKEND_REQUIREMENTS
            )
    elif backend == "mediapipe":
        face_mesh = _try_build_mediapipe_mesh()
        if face_mesh is None:
            raise LandmarkBackendUnavailableError(
                "Requested backend `mediapipe` is unavailable (`mp.solutions.face_mesh` not found).\n"
                + LANDMARK_BACKEND_REQUIREMENTS
            )

    if dlib_pair is not None:
        used_backend = "dlib_68"
        landmarks_available = True
        training_parity = "exact_dlib_68"
        skew_warning = None
    elif face_mesh is not None:
        used_backend = "mediapipe_facemesh"
        landmarks_available = True
        training_parity = "approx_mediapipe_468"
        skew_warning = _MEDIAPIPE_SHIFT_NOTE
    else:
        if strict:
            raise LandmarkBackendUnavailableError(
                "No facial landmark backend (`dlib_68` or `mediapipe_facemesh`) is available "
                "and `strict=True` prevents falling back to `opencv_haar_fallback`.\n"
                + LANDMARK_BACKEND_REQUIREMENTS
            )
        used_backend = "opencv_haar_fallback"
        landmarks_available = False
        training_parity = "none_haar_fallback"
        skew_warning = _HAAR_SKEW_WARNING
        warnings.warn(_HAAR_SKEW_WARNING, UserWarning, stacklevel=2)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        if face_mesh is not None:
            face_mesh.close()
        raise RuntimeError(f"Failed to open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    haar = None
    if used_backend == "opencv_haar_fallback":
        haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    t0 = time.perf_counter()

    ear_vals: list[float] = []
    geom_ratios: list[float] = []
    asym_vals: list[float] = []
    yaw_proxies: list[float] = []
    pitch_proxies: list[float] = []
    color_diffs: list[float] = []
    sharp_ratios: list[float] = []
    brightness_vals: list[float] = []
    dct_high_vals: list[float] = []

    frame_idx = 0
    frames_sampled = 0
    frames_with_face = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % frame_step != 0:
                continue
            if frames_sampled >= max_frames:
                break
            frames_sampled += 1

            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_vals.append(float(np.mean(gray)))

            small = cv2.resize(gray, (64, 64)).astype(np.float32)
            D = dct(dct(small, axis=0), axis=1)
            dct_high_vals.append(float(np.mean(np.abs(D[32:, 32:]))))

            if dlib_pair is not None:
                detector, predictor = dlib_pair
                rects = detector(gray, 0)
                if len(rects) > 0:
                    frames_with_face += 1
                    rect = max(rects, key=lambda r: r.width() * r.height())
                    shape = predictor(gray, rect)
                    pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=float)

                    ear_l = _compute_ear(pts[DLIB_LEFT_EYE])
                    ear_r = _compute_ear(pts[DLIB_RIGHT_EYE])
                    ear_vals.append((ear_l + ear_r) / 2.0)

                    # Exact dlib geometry: brow midpoint to chin / jaw width (0 to 16)
                    brow_mid = (pts[19] + pts[24]) / 2.0
                    face_h = dist.euclidean(brow_mid, pts[8])
                    face_w = dist.euclidean(pts[0], pts[16])
                    if face_w > 1e-6:
                        geom_ratios.append(float(face_h / face_w))

                    dl = dist.euclidean(pts[30], pts[0])
                    dr = dist.euclidean(pts[30], pts[16])
                    if face_w > 1e-6:
                        asym_vals.append(float(abs(dl - dr) / face_w))
                        yaw_proxies.append(float((dl - dr) / (dl + dr + 1e-6)))

                    if abs(pts[8, 1] - brow_mid[1]) > 1e-6:
                        pitch_proxies.append(float((pts[30, 1] - brow_mid[1]) / (pts[8, 1] - brow_mid[1])))

                    x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
                    x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
                    cd, sr = _boundary_artifacts(frame, x1, y1, x2, y2)
                    color_diffs.append(cd)
                    sharp_ratios.append(sr)
            elif face_mesh is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    frames_with_face += 1
                    lms = res.multi_face_landmarks[0].landmark
                    pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=float)

                    ear_l = _compute_ear(pts[MP_LEFT_EYE])
                    ear_r = _compute_ear(pts[MP_RIGHT_EYE])
                    ear_vals.append((ear_l + ear_r) / 2.0)

                    # Geometry ratio: face height / face width
                    face_h = dist.euclidean(pts[MP_FOREHEAD], pts[MP_CHIN])
                    face_w = dist.euclidean(pts[MP_LEFT_CHEEK], pts[MP_RIGHT_CHEEK])
                    if face_w > 1e-6:
                        geom_ratios.append(float(face_h / face_w))

                    # Asymmetry: |d(nose, left_cheek) - d(nose, right_cheek)| / face_w
                    dl = dist.euclidean(pts[MP_NOSE_TIP], pts[MP_LEFT_CHEEK])
                    dr = dist.euclidean(pts[MP_NOSE_TIP], pts[MP_RIGHT_CHEEK])
                    if face_w > 1e-6:
                        asym_vals.append(float(abs(dl - dr) / face_w))
                        # Signed yaw proxy in [-1, 1]
                        yaw_proxies.append(float((dl - dr) / (dl + dr + 1e-6)))

                    # Pitch proxy: nose relative vertical position between forehead and chin
                    nose_y = pts[MP_NOSE_TIP, 1]
                    top_y = pts[MP_FOREHEAD, 1]
                    bot_y = pts[MP_CHIN, 1]
                    if abs(bot_y - top_y) > 1e-6:
                        pitch_proxies.append(float((nose_y - top_y) / (bot_y - top_y)))

                    x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
                    x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
                    cd, sr = _boundary_artifacts(frame, x1, y1, x2, y2)
                    color_diffs.append(cd)
                    sharp_ratios.append(sr)
            else:
                faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
                if len(faces) > 0:
                    frames_with_face += 1
                    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    geom_ratios.append(float(fh / (fw + 1e-6)))
                    cd, sr = _boundary_artifacts(frame, x, y, x + fw, y + fh)
                    color_diffs.append(cd)
                    sharp_ratios.append(sr)
    finally:
        cap.release()
        if face_mesh is not None:
            face_mesh.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    duration_sec = max(1e-3, (frames_sampled * frame_step) / max(1.0, fps))

    ear_arr = np.asarray(ear_vals, dtype=float) if ear_vals else np.array([0.0])
    gr_arr = np.asarray(geom_ratios, dtype=float) if geom_ratios else np.array([0.0])
    yaw_arr = np.asarray(yaw_proxies, dtype=float) if yaw_proxies else np.array([0.0])
    pitch_arr = np.asarray(pitch_proxies, dtype=float) if pitch_proxies else np.array([0.0])

    # Head-pose jitter: mean frame-to-frame magnitude of (dyaw, dpitch)
    if len(yaw_arr) > 1 and len(pitch_arr) > 1:
        dy = np.diff(yaw_arr)
        dp = np.diff(pitch_arr)
        pose_jitter = float(np.mean(np.sqrt(dy**2 + dp**2)))
    else:
        pose_jitter = 0.0

    blink_count = _count_blinks(ear_vals) if ear_vals else 0
    blink_rate_per_min = float(blink_count / (duration_sec / 60.0))

    return {
        "video_name": path.name,
        "backend": used_backend,
        "landmarks_available": landmarks_available,
        "training_parity": training_parity,
        "inference_reliable": landmarks_available,
        "feature_skew_warning": skew_warning,
        "total_frames": int(total_frames),
        "frames_sampled": int(frames_sampled),
        "frames_with_face": int(frames_with_face),
        "face_detection_rate": round(float(frames_with_face / max(1, frames_sampled)), 4),
        # Canonical 3 thesis features (valid only when landmarks_available=True)
        "ear_std": round(float(np.std(ear_arr)), 6),
        "ear_min": round(float(np.min(ear_arr)), 6),
        "lm_ratio_var": round(float(np.var(gr_arr)), 6),
        # Extended Phase 3 features
        "ear_mean": round(float(np.mean(ear_arr)), 6),
        "ear_max": round(float(np.max(ear_arr)), 6),
        "blink_count": int(blink_count),
        "blink_rate_per_min": round(blink_rate_per_min, 2),
        "lm_ratio_mean": round(float(np.mean(gr_arr)), 6),
        "lm_ratio_iqr": round(float(np.percentile(gr_arr, 75) - np.percentile(gr_arr, 25)), 6),
        "lm_ratio_skew": round(float(skew(gr_arr)) if len(gr_arr) >= 3 and np.std(gr_arr) > 1e-8 else 0.0, 4),
        "lm_face_asym": round(float(np.mean(asym_vals)) if asym_vals else 0.0, 6),
        "head_pose_yaw_std": round(float(np.std(yaw_arr)), 6),
        "head_pose_pitch_std": round(float(np.std(pitch_arr)), 6),
        "head_pose_jitter": round(pose_jitter, 6),
        "boundary_color_diff": round(float(np.mean(color_diffs)) if color_diffs else 0.0, 4),
        "boundary_sharpness_ratio": round(float(np.mean(sharp_ratios)) if sharp_ratios else 1.0, 4),
        "brightness_mean": round(float(np.mean(brightness_vals)) if brightness_vals else 0.0, 4),
        "brightness_std": round(float(np.std(brightness_vals)) if brightness_vals else 0.0, 4),
        "dct_high_mean": round(float(np.mean(dct_high_vals)) if dct_high_vals else 0.0, 4),
        "dct_high_std": round(float(np.std(dct_high_vals)) if dct_high_vals else 0.0, 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "latency_ms_per_frame": round(elapsed_ms / max(1, frames_sampled), 2),
    }
