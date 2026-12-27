"""MediaPipe Tasks 3D pose-compensated & appearance-aware lip kinematic tracker."""

from __future__ import annotations

import base64
import math
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

OUTER_LIP_INDICES: list[int] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

INNER_LIP_INDICES: list[int] = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]

KEY_BLENDSHAPES: tuple[str, ...] = (
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
)


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _dist2d(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def _dist3d(p1: tuple[float, float, float], p2: tuple[float, float, float]) -> float:
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dz = p1[2] - p2[2]
    return float(math.sqrt(dx * dx + dy * dy + dz * dz))


def _normalize_illumination_bgr(frame_bgr: np.ndarray, clahe: Any) -> np.ndarray:
    """Apply gentle LAB L-channel CLAHE so shadowed lips & teeth gain clear contrast."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    # Blend 55% CLAHE + 45% original L to avoid over-amplifying sensor noise
    l_mix = cv2.addWeighted(l_ch, 0.45, l_eq, 0.55, 0)
    return cv2.cvtColor(cv2.merge((l_mix, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _analyze_inner_mouth_pixels(
    frame_bgr: np.ndarray,
    landmarks: list[Any],
    mar: float,
) -> tuple[float, float]:
    """Measure upper-teeth exposure and dark oral cavity opening inside INNER_LIP_INDICES.

    Calibrates thresholds against local outer-vermilion / perioral brightness so
    lighting and skin-tone differences do not skew teeth or cavity detection.
    """
    if mar < 0.022:
        return 0.0, 0.0

    h, w = frame_bgr.shape[:2]
    inner_pts = np.array(
        [[int(round(landmarks[i].x * w)), int(round(landmarks[i].y * h))] for i in INNER_LIP_INDICES],
        dtype=np.int32,
    )
    outer_pts = np.array(
        [[int(round(landmarks[i].x * w)), int(round(landmarks[i].y * h))] for i in OUTER_LIP_INDICES],
        dtype=np.int32,
    )

    x1 = max(0, int(outer_pts[:, 0].min()) - 2)
    y1 = max(0, int(outer_pts[:, 1].min()) - 2)
    x2 = min(w, int(outer_pts[:, 0].max()) + 3)
    y2 = min(h, int(outer_pts[:, 1].max()) + 3)
    if x2 - x1 < 6 or y2 - y1 < 4:
        return 0.0, 0.0

    sub_bgr = frame_bgr[y1:y2, x1:x2]
    sub_h, sub_w = sub_bgr.shape[:2]
    inner_shifted = inner_pts - np.array([[x1, y1]], dtype=np.int32)
    outer_shifted = outer_pts - np.array([[x1, y1]], dtype=np.int32)

    inner_mask = np.zeros((sub_h, sub_w), dtype=np.uint8)
    outer_mask = np.zeros((sub_h, sub_w), dtype=np.uint8)
    cv2.fillPoly(inner_mask, [inner_shifted], 255)
    cv2.fillPoly(outer_mask, [outer_shifted], 255)
    lip_ring_mask = cv2.subtract(outer_mask, inner_mask)

    inner_pixels = sub_bgr[inner_mask > 0]
    if len(inner_pixels) < 10:
        return 0.0, 0.0

    hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB)
    inner_hsv = hsv[inner_mask > 0]
    ring_hsv = hsv[lip_ring_mask > 0]
    ring_lab = lab[lip_ring_mask > 0]
    ref_v = float(np.median(ring_hsv[:, 2])) if len(ring_hsv) >= 10 else 135.0
    ref_s = float(np.median(ring_hsv[:, 1])) if len(ring_hsv) >= 10 else 95.0
    ref_a = float(np.median(ring_lab[:, 1])) if len(ring_lab) >= 10 else 146.0

    # 1) Bright ivory/white teeth under direct frontal light
    teeth_v_thresh = max(126.0, min(195.0, ref_v * 0.95))
    teeth_s_thresh = min(94.0, max(58.0, ref_s * 0.78))
    hsv_teeth_mask = (inner_hsv[:, 2] >= teeth_v_thresh) & (inner_hsv[:, 1] <= teeth_s_thresh)

    # 2) Upper-incisor LAB low-redness contrast for indoor/shadowed webcams:
    #    teeth are markedly less red (lower LAB a*) than lip vermilion & tongue, even when shadowed.
    ys_in, xs_in = np.where(inner_mask > 0)
    y_min_in = int(ys_in.min()) if len(ys_in) else 0
    y_span_in = max(1, (int(ys_in.max()) - y_min_in)) if len(ys_in) else 1
    upper_zone = (ys_in - y_min_in) <= int(round(y_span_in * 0.68))
    inner_lab_a = lab[inner_mask > 0][:, 1]
    lab_teeth_mask = (
        upper_zone
        & (inner_lab_a <= min(136.0, ref_a - 7.5))
        & (inner_hsv[:, 2] >= max(86.0, ref_v * 0.64))
        & (inner_hsv[:, 1] <= min(110.0, max(66.0, ref_s * 0.86)))
    )

    teeth_ratio = float(np.mean(hsv_teeth_mask | lab_teeth_mask))

    # Deep oral cavity shadow: substantially darker than vermilion skin
    dark_v_thresh = max(38.0, min(90.0, ref_v * 0.50))
    dark_ratio = float(np.mean(inner_hsv[:, 2] <= dark_v_thresh))

    teeth_score = _clamp01(teeth_ratio / 0.22)
    cavity_score = _clamp01(dark_ratio / 0.36)
    return round(teeth_score, 4), round(cavity_score, 4)


def _crop_aligned_mouth_roi(
    frame_bgr: np.ndarray,
    landmarks: list[Any],
    out_w: int = 192,
    out_h: int = 136,
) -> np.ndarray:
    """Crop a stabilized, head-roll-aligned Mouth ROI around the outer lips."""
    h, w = frame_bgr.shape[:2]
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in OUTER_LIP_INDICES], dtype=np.float32)

    left_eye = np.array([landmarks[33].x * w, landmarks[33].y * h], dtype=np.float32)
    right_eye = np.array([landmarks[263].x * w, landmarks[263].y * h], dtype=np.float32)
    dx, dy = float(right_eye[0] - left_eye[0]), float(right_eye[1] - left_eye[1])
    angle_deg = math.degrees(math.atan2(dy, dx)) if abs(dx) + abs(dy) > 1e-3 else 0.0

    center = pts.mean(axis=0)
    lip_w = float(pts[:, 0].max() - pts[:, 0].min())
    lip_h = float(pts[:, 1].max() - pts[:, 1].min())

    crop_w = max(lip_w * 1.88, lip_h * 2.45, 52.0)
    crop_h = crop_w * (out_h / out_w)

    if abs(angle_deg) > 1.2 and abs(angle_deg) < 42.0:
        rot = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle_deg, 1.0)
        rotated = cv2.warpAffine(
            frame_bgr,
            rot,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        rotated = frame_bgr

    x1 = int(round(center[0] - crop_w / 2.0))
    y1 = int(round(center[1] - crop_h / 2.0))
    x2 = int(round(center[0] + crop_w / 2.0))
    y2 = int(round(center[1] + crop_h / 2.0))

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        rotated = cv2.copyMakeBorder(rotated, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    roi = rotated[y1:y2, x1:x2]
    if roi.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    return cv2.resize(roi, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def _encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _select_extremum_keyframes(
    frames: list[dict[str, Any]],
    roi_buffers: dict[int, np.ndarray],
    p10_mar: float,
    max_tiles: int = 36,
) -> list[tuple[float, str, np.ndarray]]:
    """Select chronological mouth ROIs preserving articulatory extrema.

    Always prioritizes local MAR peaks (vowel nuclei), local MAR minima/bilabial
    closures (/p, b, m/), pucker peaks (/o, u, w/), and labiodental/teeth peaks (/f, v, s/)
    so critical consonant closures are never skipped by uniform subsampling.
    """
    candidates = [
        f for f in frames
        if f["detected"] and f["frame_idx"] in roi_buffers
        and (f["mar"] > p10_mar + 0.012 or f["velocity"] > 0.07 or f["pucker_score"] > 0.24 or f["bilabial_score"] > 0.45)
    ]
    if len(candidates) < 10:
        candidates = [f for f in frames if f["detected"] and f["frame_idx"] in roi_buffers]
    if not candidates:
        return []

    def cue_tag(f: dict[str, Any]) -> str:
        if f.get("labiodental_score", 0.0) >= 0.42:
            return "LD"
        if f.get("bilabial_score", 0.0) >= 0.55 and f["mar"] < 0.065:
            return "BI"
        if f.get("pucker_score", 0.0) >= 0.42:
            return "RD"
        if f.get("spread_score", 0.0) >= 0.35 and f["mar"] >= 0.07:
            return "SP"
        if f["mar"] >= 0.16:
            return "OP"
        return ""

    if len(candidates) <= max_tiles:
        return [(f["t"], cue_tag(f), roi_buffers[f["frame_idx"]]) for f in candidates]

    priority_set: set[int] = set()
    n = len(candidates)
    for i in range(1, n - 1):
        m_prev, m_cur, m_next = candidates[i - 1]["mar"], candidates[i]["mar"], candidates[i + 1]["mar"]
        p_cur = candidates[i]["pucker_score"]
        bi_cur = candidates[i]["bilabial_score"]
        ld_cur = candidates[i]["labiodental_score"]
        # Vowel aperture peak
        if m_cur >= m_prev and m_cur >= m_next and m_cur > p10_mar + 0.04:
            priority_set.add(i)
        # Consonant closure valley
        elif m_cur <= m_prev and m_cur <= m_next and (bi_cur >= 0.45 or m_prev > m_cur + 0.03 or m_next > m_cur + 0.03):
            priority_set.add(i)
        # Rounding or labiodental peak
        elif (p_cur >= 0.48 and p_cur >= candidates[i - 1]["pucker_score"] and p_cur >= candidates[i + 1]["pucker_score"]) or ld_cur >= 0.42:
            priority_set.add(i)

    chosen_idxs = sorted(priority_set)
    if len(chosen_idxs) > max_tiles:
        pick = np.linspace(0, len(chosen_idxs) - 1, max_tiles).round().astype(int)
        chosen_idxs = [chosen_idxs[int(k)] for k in pick]
    elif len(chosen_idxs) < max_tiles:
        uniform = [int(k) for k in np.linspace(0, n - 1, max_tiles).round().astype(int)]
        merged = sorted(set(chosen_idxs).union(uniform))
        if len(merged) > max_tiles:
            # Keep priority extrema first, fill remaining slots evenly
            rem_needed = max_tiles - len(chosen_idxs)
            extras = [u for u in uniform if u not in priority_set]
            if extras and rem_needed > 0:
                epick = np.linspace(0, len(extras) - 1, min(rem_needed, len(extras))).round().astype(int)
                chosen_idxs = sorted(set(chosen_idxs).union(extras[int(k)] for k in epick))
        else:
            chosen_idxs = merged

    return [(candidates[i]["t"], cue_tag(candidates[i]), roi_buffers[candidates[i]["frame_idx"]]) for i in chosen_idxs]


def _build_contact_sheet(
    rois_with_meta: list[tuple[float, str, np.ndarray]],
    cols: int = 6,
) -> tuple[bytes, str]:
    """Assemble chronological mouth ROI crops into a high-clarity timestamped contact sheet JPEG."""
    if not rois_with_meta:
        return b"", ""

    tile_w, tile_h = 192, 136
    pad = 6
    rows = math.ceil(len(rois_with_meta) / cols)
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * tile_h + (rows + 1) * pad
    sheet = np.full((canvas_h, canvas_w, 3), (22, 26, 30), dtype=np.uint8)

    for idx, (ts_sec, tag, roi) in enumerate(rois_with_meta):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + pad)
        tile = cv2.resize(roi, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        label = f"{ts_sec:.2f}s" + (f" {tag}" if tag else "")
        box_w = 84 if tag else 58
        cv2.rectangle(tile, (4, 4), (4 + box_w, 22), (16, 20, 24), -1)
        cv2.putText(
            tile,
            label,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        sheet[y : y + tile_h, x : x + tile_w] = tile
        cv2.rectangle(sheet, (x, y), (x + tile_w - 1, y + tile_h - 1), (62, 72, 82), 1)

    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 89])
    if not ok:
        return b"", ""
    raw = buf.tobytes()
    return raw, base64.b64encode(raw).decode("ascii")


def _edge_preserving_smooth_1d(vals: list[float], preserve_minima_below: float | None = None) -> list[float]:
    """3-tap bilateral/Gaussian smooth that removes 1-frame landmark noise while keeping stop closures."""
    n = len(vals)
    if n < 3:
        return list(vals)
    out = list(vals)
    for i in range(1, n - 1):
        v = vals[i]
        if preserve_minima_below is not None and v <= preserve_minima_below and v <= vals[i - 1] and v <= vals[i + 1]:
            continue
        out[i] = 0.22 * vals[i - 1] + 0.56 * v + 0.22 * vals[i + 1]
    return out


def ensure_model_downloaded(model_path: Path) -> Path:
    """Download the official MediaPipe FaceLandmarker bundle on first run."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(MODEL_URL, str(tmp_path))
    tmp_path.replace(model_path)
    return model_path


_MODEL_BUFFER_CACHE: dict[str, bytes] = {}
_MODEL_CACHE_LOCK = threading.Lock()
_SHARED_LANDMARKERS: dict[str, mp_vision.FaceLandmarker] = {}
_LANDMARKER_RUN_LOCK = threading.Lock()
_GLOBAL_VIDEO_TS_MS: int = 0


def _get_pinned_model_buffer(model_path: Path) -> bytes:
    """Load and permanently pin model bytes in memory so LiteRT C++ zero-copy flatbuffer pointers remain valid."""
    key = str(model_path.resolve())
    with _MODEL_CACHE_LOCK:
        buf = _MODEL_BUFFER_CACHE.get(key)
        if buf is None:
            ensure_model_downloaded(model_path)
            buf = model_path.read_bytes()
            _MODEL_BUFFER_CACHE[key] = buf
        return buf


def create_face_landmarker(
    model_path: Path,
    running_mode: Any,
    min_confidence: float = 0.35,
) -> mp_vision.FaceLandmarker:
    """Instantiate a MediaPipe Tasks FaceLandmarker."""
    pinned_buf = _get_pinned_model_buffer(model_path)
    base_options = mp_python.BaseOptions(model_asset_buffer=pinned_buf)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=min_confidence,
        min_face_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def _get_shared_video_landmarker(model_path: Path, min_confidence: float = 0.35) -> mp_vision.FaceLandmarker:
    """Return a persistent VIDEO-mode FaceLandmarker to avoid Windows LiteRT handle churn across requests."""
    key = f"{model_path.resolve()}::{min_confidence:.2f}"
    inst = _SHARED_LANDMARKERS.get(key)
    if inst is None:
        inst = create_face_landmarker(model_path, mp_vision.RunningMode.VIDEO, min_confidence=min_confidence)
        _SHARED_LANDMARKERS[key] = inst
    return inst


def extract_lip_kinematics(video_path: Path, model_path: Path) -> dict[str, Any]:
    """Track frame-by-frame 3D pose-compensated lip landmarks, blendshapes, and Mouth ROIs."""
    global _GLOBAL_VIDEO_TS_MS

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    frames_out: list[dict[str, Any]] = []
    roi_buffers: dict[int, np.ndarray] = {}
    frame_idx = 0

    with _LANDMARKER_RUN_LOCK:
        landmarker = _get_shared_video_landmarker(model_path, min_confidence=0.35)
        # Advance global monotonic clock by 10s before each new clip so temporal tracking resets cleanly
        base_ts_ms = _GLOBAL_VIDEO_TS_MS + 10_000
        last_ts_ms = base_ts_ms - 1

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            h, w = frame_bgr.shape[:2]
            width, height = w, h
            ts_sec = frame_idx / fps
            ts_ms = max(last_ts_ms + 1, base_ts_ms + int(round(ts_sec * 1000.0)))
            last_ts_ms = ts_ms

            norm_bgr = _normalize_illumination_bgr(frame_bgr, clahe)
            rgb = np.ascontiguousarray(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, ts_ms)
            _GLOBAL_VIDEO_TS_MS = last_ts_ms

            if not result.face_landmarks:
                frames_out.append({
                    "frame_idx": frame_idx,
                    "t": round(ts_sec, 4),
                    "detected": False,
                    "mar": 0.0,
                    "outer_mar": 0.0,
                    "lip_width_norm": 0.0,
                    "lip_height_norm": 0.0,
                    "protrusion_raw": 0.0,
                    "protrusion_score": 0.0,
                    "teeth_score": 0.0,
                    "cavity_score": 0.0,
                    "head_yaw": 0.0,
                    "jaw_open": 0.0,
                    "pucker_score": 0.0,
                    "spread_score": 0.0,
                    "bilabial_score": 0.0,
                    "labiodental_score": 0.0,
                    "velocity": 0.0,
                    "blendshapes": {},
                    "outer_lips": [],
                    "inner_lips": [],
                    "mouth_bbox": None,
                })
                frame_idx += 1
                continue

            lms = result.face_landmarks[0]

            def p3(idx: int) -> tuple[float, float, float]:
                return (float(lms[idx].x * w), float(lms[idx].y * h), float(lms[idx].z * w))

            # 3D Euclidean distances provide perspective & head-turn invariance
            eye_dist_3d = max(_dist3d(p3(33), p3(263)), 1.0)
            inner_vert = (
                _dist3d(p3(13), p3(14))
                + _dist3d(p3(82), p3(87))
                + _dist3d(p3(312), p3(317))
            ) / 3.0
            inner_horiz = max(_dist3d(p3(78), p3(308)), 1.0)
            outer_horiz = max(_dist3d(p3(61), p3(291)), 1.0)
            outer_vert = _dist3d(p3(0), p3(17))

            mar = inner_vert / inner_horiz
            outer_mar = outer_vert / outer_horiz
            lip_width_norm = outer_horiz / eye_dist_3d
            lip_height_norm = outer_vert / eye_dist_3d

            # 3D forward lip protrusion relative to rigid mid-facial plane (subnasale 2 & chin 152)
            # Avoiding moving mouth corners (61, 291) prevents cheek-wrap artifacts during smiling
            lip_center_z = (lms[13].z + lms[14].z + lms[0].z + lms[17].z) * 0.25
            rigid_ref_z = (lms[2].z + lms[152].z) * 0.5
            protrusion_raw = ((rigid_ref_z - lip_center_z) * w) / eye_dist_3d

            # Head yaw asymmetry ratio (-1..+1; >0.22 indicates noticeable sideways rotation)
            d_left = abs(float(lms[1].x - lms[234].x))
            d_right = abs(float(lms[454].x - lms[1].x))
            head_yaw = (d_left - d_right) / max(d_left + d_right, 1e-4)

            teeth_score, cavity_score = _analyze_inner_mouth_pixels(norm_bgr, lms, mar)

            bs_map: dict[str, float] = {k: 0.0 for k in KEY_BLENDSHAPES}
            if result.face_blendshapes:
                for cat in result.face_blendshapes[0]:
                    if cat.category_name in bs_map:
                        bs_map[cat.category_name] = round(float(cat.score), 4)

            outer_poly = [[round(float(lms[i].x), 4), round(float(lms[i].y), 4)] for i in OUTER_LIP_INDICES]
            inner_poly = [[round(float(lms[i].x), 4), round(float(lms[i].y), 4)] for i in INNER_LIP_INDICES]

            xs = [p[0] for p in outer_poly]
            ys = [p[1] for p in outer_poly]
            pad_x = (max(xs) - min(xs)) * 0.45
            pad_y = (max(ys) - min(ys)) * 0.65
            mouth_bbox = [
                round(max(0.0, min(xs) - pad_x), 4),
                round(max(0.0, min(ys) - pad_y), 4),
                round(min(1.0, max(xs) + pad_x), 4),
                round(min(1.0, max(ys) + pad_y), 4),
            ]

            roi = _crop_aligned_mouth_roi(frame_bgr, lms, out_w=192, out_h=136)
            roi_buffers[frame_idx] = roi

            frames_out.append({
                "frame_idx": frame_idx,
                "t": round(ts_sec, 4),
                "detected": True,
                "mar": round(mar, 4),
                "outer_mar": round(outer_mar, 4),
                "lip_width_norm": round(lip_width_norm, 4),
                "lip_height_norm": round(lip_height_norm, 4),
                "protrusion_raw": round(protrusion_raw, 4),
                "protrusion_score": 0.0,
                "teeth_score": teeth_score,
                "cavity_score": cavity_score,
                "head_yaw": round(head_yaw, 4),
                "jaw_open": 0.0,
                "pucker_score": 0.0,
                "spread_score": 0.0,
                "bilabial_score": 0.0,
                "labiodental_score": 0.0,
                "velocity": 0.0,
                "blendshapes": bs_map,
                "outer_lips": outer_poly,
                "inner_lips": inner_poly,
                "mouth_bbox": mouth_bbox,
            })
            frame_idx += 1

    cap.release()

    total_frames = len(frames_out)
    detected_frames = [f for f in frames_out if f["detected"]]
    detected_count = len(detected_frames)

    if detected_count > 0:
        # Edge-preserving smooth on raw MAR to suppress 1-px jitter while keeping stop closures
        det_mars_smoothed = _edge_preserving_smooth_1d(
            [f["mar"] for f in detected_frames],
            preserve_minima_below=0.058,
        )
        for f, sm_mar in zip(detected_frames, det_mars_smoothed):
            f["mar"] = round(sm_mar, 4)

        # Per-speaker rest-state zero-point calibration:
        # Use low-aperture closed/near-closed frames (MAR <= p25) near the clip's typical head yaw
        # so active vowel rounding never skews neutral lip width, and off-angle pucker bias is subtracted.
        mars = np.array([f["mar"] for f in detected_frames], dtype=np.float32)
        all_yaws = np.array([abs(f["head_yaw"]) for f in detected_frames], dtype=np.float32)
        p10_mar = float(np.percentile(mars, 10))
        p25_mar = float(np.percentile(mars, 25))
        p95_mar = float(np.percentile(mars, 95))
        mar_span = max(p95_mar - p10_mar, 0.08)
        median_yaw = float(np.median(all_yaws))

        rest_thresh = max(p25_mar, p10_mar + 0.022)
        rest_candidates = [
            f for f in detected_frames
            if f["mar"] <= rest_thresh and abs(abs(f["head_yaw"]) - median_yaw) <= 0.18
        ]
        if len(rest_candidates) < 4:
            rest_candidates = [f for f in detected_frames if f["mar"] <= rest_thresh]
        if len(rest_candidates) < 3:
            frontal = [f for f in detected_frames if abs(f["head_yaw"]) < 0.22]
            rest_candidates = frontal if len(frontal) >= 4 else detected_frames

        rest_widths = np.array([f["lip_width_norm"] for f in rest_candidates], dtype=np.float32)
        rest_prots = np.array([f["protrusion_raw"] for f in rest_candidates], dtype=np.float32)
        rest_pucks = np.array(
            [
                max(
                    f["blendshapes"].get("mouthPucker", 0.0),
                    f["blendshapes"].get("mouthFunnel", 0.0) * 0.92,
                )
                for f in rest_candidates
            ],
            dtype=np.float32,
        )

        median_w = float(np.median(rest_widths))
        p30_prot = float(np.percentile(rest_prots, 40))
        rest_puck_bias = float(np.percentile(rest_pucks, 65))

        for f in frames_out:
            if not f["detected"]:
                continue
            bs = f["blendshapes"]
            mar = f["mar"]
            w_norm = f["lip_width_norm"]
            yaw_abs = abs(f["head_yaw"])
            # Down-weight 2D/3D foreshortening cues during large sideways head turns
            pose_rel = 1.0 - _clamp01((yaw_abs - 0.16) / 0.34) * 0.80

            w_delta = (w_norm - median_w) / max(median_w, 0.25)
            # Wide jaw drop (/a/) naturally pulls corners slightly inward (~3-6%); subtract before scoring rounding
            jaw_pull = min(0.058, max(0.0, mar - 0.13) * 0.16)
            net_contract = max(0.0, (-w_delta) - jaw_pull)

            prot_delta = f["protrusion_raw"] - p30_prot
            protrusion_score = _clamp01((prot_delta / 0.032) * pose_rel)

            raw_pucker_bs = max(bs.get("mouthPucker", 0.0), bs.get("mouthFunnel", 0.0) * 0.92)
            # Subtract speaker/angle resting pucker bias; under off-axis yaw (>0.18), require geometric contraction
            pucker_bs = max(0.0, raw_pucker_bs - rest_puck_bias * 0.72)
            if yaw_abs > 0.18:
                geom_gate = _clamp01((net_contract + 0.018) / 0.085)
                bs_trust = max(0.26, 1.0 - ((yaw_abs - 0.15) / 0.34) * 0.72) * (0.38 + 0.62 * geom_gate)
                pucker_bs *= bs_trust
            if mar > 0.24 and net_contract < 0.072:
                # Wide open mouth without strong corner contraction is OPEN_VOWEL (/a, eo/), not ROUND_VOWEL
                pucker_bs *= 0.32

            spread_bs = (
                (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0)) * 0.5
                + (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.35
            )
            width_contract = _clamp01(net_contract / 0.148) * pose_rel
            width_expand = _clamp01(w_delta / 0.145) * pose_rel

            # Fuse blendshape rounding + net width contraction + 3D forward protrusion
            pucker_score = _clamp01(
                pucker_bs * 0.56 + width_contract * 0.54 + protrusion_score * 0.26
            )
            # Sealed mouth with no oral cavity cannot be an active rounded vowel
            if mar < 0.040 and f["cavity_score"] < 0.025:
                pucker_score *= 0.22

            # Natural-speech unrounded front-vowel slit cue (/i, e/):
            # Real speakers rarely grin widely; an open horizontal slit whose width stays >= rest width
            # with low rounding and visible teeth/cavity indicates SPREAD_VOWEL.
            slit_spread = 0.0
            if (
                0.052 <= mar <= 0.235
                and mar > p10_mar + 0.032
                and net_contract < 0.028
                and pucker_score < 0.25
                and (f["teeth_score"] >= 0.040 or f["cavity_score"] >= 0.055)
            ):
                uncontracted_fit = _clamp01((w_delta + 0.030) / 0.068)
                aspect_fit = _clamp01((0.23 - mar) / 0.14)
                slit_spread = uncontracted_fit * (0.30 + 0.24 * aspect_fit + 0.30 * f["teeth_score"])

            spread_score = _clamp01(
                max(
                    spread_bs * 0.58 + width_expand * 0.62 + f["teeth_score"] * 0.18,
                    slit_spread + f["teeth_score"] * 0.14,
                )
            )

            press = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) * 0.5
            close_bs = bs.get("mouthClose", 0.0)
            roll_u = bs.get("mouthRollUpper", 0.0)
            roll_l = bs.get("mouthRollLower", 0.0)
            shrug_l = bs.get("mouthShrugLower", 0.0)

            no_cavity_bonus = 1.0 if (f["cavity_score"] < 0.05 and f["teeth_score"] < 0.08) else 0.55
            unspread_factor = 0.45 if (spread_score >= 0.08 or w_delta > 0.030) else 1.0
            bilabial_closure = 1.0 if mar < 0.052 else _clamp01((0.088 - mar) / 0.036)
            bilabial_score = _clamp01(
                bilabial_closure
                * no_cavity_bonus
                * unspread_factor
                * (0.36 + 1.25 * press + 0.55 * close_bs + 0.40 * roll_u)
            )

            in_ld_band = 1.0 if (0.022 <= mar <= 0.18) else 0.25
            # Upper teeth touching rolled lower lip enhances labiodental confidence (/f, v/)
            ld_base = max(roll_l * 1.12, shrug_l * 0.92) + f["teeth_score"] * (0.28 if roll_l > 0.15 else 0.0)
            labiodental_raw = ld_base * in_ld_band
            if pucker_score > 0.38:
                labiodental_raw *= 0.25
            labiodental_score = _clamp01(labiodental_raw)

            mar_rel = _clamp01((mar - p10_mar) / mar_span)
            jaw_open = _clamp01(
                bs.get("jawOpen", 0.0) * 0.58 + min(mar / 0.44, 1.0) * 0.48 + f["cavity_score"] * 0.20
            )
            if mar < 0.045 and jaw_open > 0.12:
                jaw_open = min(jaw_open, 0.22)

            f["protrusion_score"] = round(protrusion_score, 4)
            f["pucker_score"] = round(pucker_score, 4)
            f["spread_score"] = round(spread_score, 4)
            f["bilabial_score"] = round(bilabial_score, 4)
            f["labiodental_score"] = round(labiodental_score, 4)
            f["jaw_open"] = round(jaw_open, 4)
            f["mar_rel"] = round(mar_rel, 4)

        # Light temporal smoothing on pucker & spread curves
        sm_puck = _edge_preserving_smooth_1d([f["pucker_score"] for f in detected_frames])
        sm_spr = _edge_preserving_smooth_1d([f["spread_score"] for f in detected_frames])
        for f, pk, sp in zip(detected_frames, sm_puck, sm_spr):
            f["pucker_score"] = round(pk, 4)
            f["spread_score"] = round(sp, 4)

        # Compute smoothed lip articulatory velocity across detected neighbors
        prev_f: dict[str, Any] | None = None
        for f in frames_out:
            if not f["detected"]:
                prev_f = None
                continue
            if prev_f is None:
                f["velocity"] = 0.0
            else:
                dt = max(f["t"] - prev_f["t"], 1.0 / fps)
                d_mar = abs(f["mar"] - prev_f["mar"]) / dt
                d_w = abs(f["lip_width_norm"] - prev_f["lip_width_norm"]) / dt
                d_p = abs(f["pucker_score"] - prev_f["pucker_score"]) / dt
                vel = _clamp01((d_mar * 1.45 + d_w * 0.85 + d_p * 0.6) / 4.0)
                f["velocity"] = round(vel, 4)
            prev_f = f

        extremum_rois = _select_extremum_keyframes(frames_out, roi_buffers, p10_mar, max_tiles=36)
        contact_sheet_bytes, contact_sheet_b64 = _build_contact_sheet(extremum_rois, cols=6)

        mar_values = [f["mar"] for f in detected_frames]
        pucker_values = [f["pucker_score"] for f in detected_frames]
        spread_values = [f["spread_score"] for f in detected_frames]
        ld_values = [f["labiodental_score"] for f in detected_frames]
        prot_values = [f["protrusion_score"] for f in detected_frames]
        teeth_values = [f["teeth_score"] for f in detected_frames]
        cavity_values = [f["cavity_score"] for f in detected_frames]
        yaw_values = [abs(f["head_yaw"]) for f in detected_frames]

        summary = {
            "total_frames": total_frames,
            "detected_frames": detected_count,
            "detected_ratio": round(detected_count / max(total_frames, 1), 4),
            "fps": round(fps, 3),
            "duration_sec": round(total_frames / fps, 3),
            "width": width,
            "height": height,
            "mar_min": round(float(min(mar_values)), 4),
            "mar_max": round(float(max(mar_values)), 4),
            "mar_mean": round(float(np.mean(mar_values)), 4),
            "mar_std": round(float(np.std(mar_values)), 4),
            "mar_range": round(float(max(mar_values) - min(mar_values)), 4),
            "pucker_max": round(float(max(pucker_values)), 4),
            "spread_max": round(float(max(spread_values)), 4),
            "labiodental_max": round(float(max(ld_values)), 4),
            "protrusion_max": round(float(max(prot_values)), 4),
            "teeth_max": round(float(max(teeth_values)), 4),
            "teeth_mean": round(float(np.mean(teeth_values)), 4),
            "cavity_max": round(float(max(cavity_values)), 4),
            "head_yaw_max": round(float(max(yaw_values)), 4),
            "median_lip_width_norm": round(median_w, 4),
        }
    else:
        contact_sheet_bytes, contact_sheet_b64 = b"", ""
        summary = {
            "total_frames": total_frames,
            "detected_frames": 0,
            "detected_ratio": 0.0,
            "fps": round(fps, 3),
            "duration_sec": round(total_frames / max(fps, 1.0), 3),
            "width": width,
            "height": height,
            "mar_min": 0.0,
            "mar_max": 0.0,
            "mar_mean": 0.0,
            "mar_std": 0.0,
            "mar_range": 0.0,
            "pucker_max": 0.0,
            "spread_max": 0.0,
            "labiodental_max": 0.0,
            "protrusion_max": 0.0,
            "teeth_max": 0.0,
            "teeth_mean": 0.0,
            "cavity_max": 0.0,
            "head_yaw_max": 0.0,
            "median_lip_width_norm": 0.0,
        }

    keyframe_crops: dict[int, str] = {}
    if detected_count > 0:
        sample_idxs = np.linspace(0, detected_count - 1, min(48, detected_count)).round().astype(int)
        for s_i in sample_idxs:
            fi = detected_frames[int(s_i)]["frame_idx"]
            if fi in roi_buffers:
                keyframe_crops[fi] = _encode_jpeg_b64(roi_buffers[fi], quality=84)

    return {
        "summary": summary,
        "frames": frames_out,
        "contact_sheet_bytes": contact_sheet_bytes,
        "contact_sheet_b64": contact_sheet_b64,
        "roi_buffers": roi_buffers,
        "keyframe_crops": keyframe_crops,
    }


def encode_roi_thumbnail(roi_buffers: dict[int, np.ndarray], frame_idx: int) -> str:
    """Encode a single frame's mouth ROI crop as base64 JPEG."""
    if frame_idx not in roi_buffers:
        if not roi_buffers:
            return ""
        nearest = min(roi_buffers.keys(), key=lambda k: abs(k - frame_idx))
        return _encode_jpeg_b64(roi_buffers[nearest], quality=84)
    return _encode_jpeg_b64(roi_buffers[frame_idx], quality=84)


def build_mouth_roi_video(
    frames: list[dict[str, Any]],
    roi_buffers: dict[int, np.ndarray],
    output_path: Path,
    fps: float = 24.0,
) -> Path | None:
    """Encode a VAD-trimmed, stabilized 288x204 24-FPS Mouth-ROI silent MP4 for high-detail VLM lip-reading.

    Focuses 100% of visual tokens on lip vermilion, teeth, oral cavity, and brief consonant closures
    while preserving original timeline timestamps in a small top-left HUD pill.
    """
    if not frames or not roi_buffers:
        return None

    active_idxs = [i for i, f in enumerate(frames) if f.get("detected") and f.get("viseme", "SIL") != "SIL"]
    if active_idxs:
        pad = max(6, int(round(0.32 * fps)))
        start_i = max(0, active_idxs[0] - pad)
        end_i = min(len(frames) - 1, active_idxs[-1] + pad)
        selected = frames[start_i : end_i + 1]
    else:
        selected = [f for f in frames if f.get("detected")]

    if len(selected) < 4:
        return None

    out_w, out_h = 288, 204
    target_fps = max(12, min(24, int(round(fps))))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(target_fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except OSError:
        return None

    last_roi = next(iter(roi_buffers.values()))
    try:
        assert proc.stdin is not None
        for f in selected:
            fi = int(f.get("frame_idx", -1))
            roi = roi_buffers.get(fi, last_roi)
            last_roi = roi
            canvas = cv2.resize(roi, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            ts_label = f"{float(f.get('t', 0.0)):.2f}s"
            cv2.rectangle(canvas, (4, 4), (62, 22), (16, 20, 24), -1)
            cv2.putText(
                canvas,
                ts_label,
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 244, 248),
                1,
                cv2.LINE_AA,
            )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        return None

    if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 512:
        return output_path
    return None
