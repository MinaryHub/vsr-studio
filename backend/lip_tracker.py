"""MediaPipe Tasks 3D facial/lip landmark & blendshape kinematic tracker."""

from __future__ import annotations

import base64
import math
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


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def _crop_aligned_mouth_roi(
    frame_bgr: np.ndarray,
    landmarks: list[Any],
    out_w: int = 160,
    out_h: int = 112,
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

    # Expand generously around the lips with fixed output aspect ratio
    crop_w = max(lip_w * 1.9, lip_h * 2.5, 48.0)
    crop_h = crop_w * (out_h / out_w)

    if abs(angle_deg) > 1.5 and abs(angle_deg) < 40.0:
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


def _build_contact_sheet(
    rois_with_ts: list[tuple[float, np.ndarray]],
    max_tiles: int = 36,
    cols: int = 6,
) -> tuple[bytes, str]:
    """Assemble chronological mouth ROI crops into a timestamped contact sheet JPEG."""
    if not rois_with_ts:
        return b"", ""

    if len(rois_with_ts) > max_tiles:
        idxs = np.linspace(0, len(rois_with_ts) - 1, max_tiles).round().astype(int)
        chosen = [rois_with_ts[int(i)] for i in idxs]
    else:
        chosen = rois_with_ts

    tile_w, tile_h = 160, 112
    pad = 6
    rows = math.ceil(len(chosen) / cols)
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * tile_h + (rows + 1) * pad
    sheet = np.full((canvas_h, canvas_w, 3), (22, 26, 30), dtype=np.uint8)

    for idx, (ts_sec, roi) in enumerate(chosen):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + pad)
        tile = cv2.resize(roi, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        # Dark subtle stamp band in top-left corner for exact visual time reading
        label = f"{ts_sec:.2f}s"
        cv2.rectangle(tile, (4, 4), (62, 22), (16, 20, 24), -1)
        cv2.putText(
            tile,
            label,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        sheet[y : y + tile_h, x : x + tile_w] = tile
        cv2.rectangle(sheet, (x, y), (x + tile_w - 1, y + tile_h - 1), (62, 72, 82), 1)

    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return b"", ""
    raw = buf.tobytes()
    return raw, base64.b64encode(raw).decode("ascii")


def ensure_model_downloaded(model_path: Path) -> Path:
    """Download the official MediaPipe FaceLandmarker bundle on first run."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(MODEL_URL, str(tmp_path))
    tmp_path.replace(model_path)
    return model_path


def create_face_landmarker(
    model_path: Path,
    running_mode: Any,
    min_confidence: float = 0.35,
) -> mp_vision.FaceLandmarker:
    """Instantiate a fresh MediaPipe Tasks FaceLandmarker."""
    ensure_model_downloaded(model_path)
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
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


def extract_lip_kinematics(video_path: Path, model_path: Path) -> dict[str, Any]:
    """Track frame-by-frame 3D lip landmarks, blendshapes, and Mouth ROIs.

    Returns normalized polygon contours, scale-invariant articulatory features,
    speaker-relative composite scores, a timestamped contact sheet JPEG, and
    keyframe crop thumbnails.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames_out: list[dict[str, Any]] = []
    roi_buffers: dict[int, np.ndarray] = {}
    last_ts_ms = -1
    frame_idx = 0

    with create_face_landmarker(model_path, mp_vision.RunningMode.VIDEO, min_confidence=0.35) as landmarker:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            h, w = frame_bgr.shape[:2]
            width, height = w, h
            ts_sec = frame_idx / fps
            ts_ms = max(last_ts_ms + 1, int(round(ts_sec * 1000.0)))
            last_ts_ms = ts_ms

            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, ts_ms)

            if not result.face_landmarks:
                frames_out.append({
                    "frame_idx": frame_idx,
                    "t": round(ts_sec, 4),
                    "detected": False,
                    "mar": 0.0,
                    "outer_mar": 0.0,
                    "lip_width_norm": 0.0,
                    "lip_height_norm": 0.0,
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

            def px(idx: int) -> tuple[float, float]:
                return (float(lms[idx].x * w), float(lms[idx].y * h))

            eye_dist = max(_dist(px(33), px(263)), 1.0)
            inner_vert = (
                _dist(px(13), px(14))
                + _dist(px(82), px(87))
                + _dist(px(312), px(317))
            ) / 3.0
            inner_horiz = max(_dist(px(78), px(308)), 1.0)
            outer_horiz = max(_dist(px(61), px(291)), 1.0)
            outer_vert = _dist(px(0), px(17))

            mar = inner_vert / inner_horiz
            outer_mar = outer_vert / outer_horiz
            lip_width_norm = outer_horiz / eye_dist
            lip_height_norm = outer_vert / eye_dist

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

            roi = _crop_aligned_mouth_roi(frame_bgr, lms, out_w=160, out_h=112)
            roi_buffers[frame_idx] = roi

            frames_out.append({
                "frame_idx": frame_idx,
                "t": round(ts_sec, 4),
                "detected": True,
                "mar": round(mar, 4),
                "outer_mar": round(outer_mar, 4),
                "lip_width_norm": round(lip_width_norm, 4),
                "lip_height_norm": round(lip_height_norm, 4),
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
        widths = np.array([f["lip_width_norm"] for f in detected_frames], dtype=np.float32)
        mars = np.array([f["mar"] for f in detected_frames], dtype=np.float32)
        median_w = float(np.median(widths))
        p10_mar = float(np.percentile(mars, 10))
        p95_mar = float(np.percentile(mars, 95))
        mar_span = max(p95_mar - p10_mar, 0.08)

        for idx, f in enumerate(frames_out):
            if not f["detected"]:
                continue
            bs = f["blendshapes"]
            mar = f["mar"]
            w_norm = f["lip_width_norm"]

            w_delta = (w_norm - median_w) / max(median_w, 0.25)
            pucker_bs = max(bs.get("mouthPucker", 0.0), bs.get("mouthFunnel", 0.0) * 0.92)
            spread_bs = (
                (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0)) * 0.5
                + (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.35
            )
            width_contract = _clamp01(-w_delta / 0.18)
            width_expand = _clamp01(w_delta / 0.16)

            pucker_score = _clamp01(pucker_bs * 0.72 + width_contract * 0.58)
            spread_score = _clamp01(spread_bs * 0.65 + width_expand * 0.68)

            press = (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0)) * 0.5
            close_bs = bs.get("mouthClose", 0.0)
            roll_u = bs.get("mouthRollUpper", 0.0)
            roll_l = bs.get("mouthRollLower", 0.0)
            shrug_l = bs.get("mouthShrugLower", 0.0)

            bilabial_closure = 1.0 if mar < 0.055 else _clamp01((0.095 - mar) / 0.04)
            bilabial_score = _clamp01(
                bilabial_closure * (0.45 + 0.65 * press + 0.45 * close_bs + 0.35 * roll_u)
            )

            in_ld_band = 1.0 if (0.025 <= mar <= 0.175) else 0.25
            labiodental_raw = max(roll_l * 1.15, shrug_l * 0.95) * in_ld_band
            if pucker_score > 0.38:
                labiodental_raw *= 0.25
            labiodental_score = _clamp01(labiodental_raw)

            mar_rel = _clamp01((mar - p10_mar) / mar_span)
            jaw_open = _clamp01(bs.get("jawOpen", 0.0) * 0.65 + min(mar / 0.45, 1.0) * 0.55)
            # Blend slight dynamic cue
            if mar < 0.045 and jaw_open > 0.12:
                jaw_open = min(jaw_open, 0.22)

            f["pucker_score"] = round(pucker_score, 4)
            f["spread_score"] = round(spread_score, 4)
            f["bilabial_score"] = round(bilabial_score, 4)
            f["labiodental_score"] = round(labiodental_score, 4)
            f["jaw_open"] = round(jaw_open, 4)
            f["mar_rel"] = round(mar_rel, 4)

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
                vel = _clamp01((d_mar * 1.4 + d_w * 0.9 + d_p * 0.6) / 4.0)
                f["velocity"] = round(vel, 4)
            prev_f = f

        # Identify active speech window to build an informative contact sheet
        active_rois: list[tuple[float, np.ndarray]] = []
        for f in frames_out:
            fi = f["frame_idx"]
            if fi in roi_buffers and (f["mar"] > p10_mar + 0.015 or f["velocity"] > 0.08 or f["pucker_score"] > 0.25):
                active_rois.append((f["t"], roi_buffers[fi]))
        if len(active_rois) < 12:
            active_rois = [(f["t"], roi_buffers[f["frame_idx"]]) for f in detected_frames if f["frame_idx"] in roi_buffers]

        contact_sheet_bytes, contact_sheet_b64 = _build_contact_sheet(active_rois, max_tiles=36, cols=6)

        mar_values = [f["mar"] for f in detected_frames]
        pucker_values = [f["pucker_score"] for f in detected_frames]
        spread_values = [f["spread_score"] for f in detected_frames]
        ld_values = [f["labiodental_score"] for f in detected_frames]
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
            "median_lip_width_norm": 0.0,
        }

    # Build fast lookup encoder for thumbnails requested by viseme analyzer
    keyframe_crops: dict[int, str] = {}
    if detected_count > 0:
        sample_idxs = np.linspace(0, detected_count - 1, min(48, detected_count)).round().astype(int)
        for s_i in sample_idxs:
            fi = detected_frames[int(s_i)]["frame_idx"]
            if fi in roi_buffers:
                keyframe_crops[fi] = _encode_jpeg_b64(roi_buffers[fi], quality=82)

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
        return _encode_jpeg_b64(roi_buffers[nearest], quality=82)
    return _encode_jpeg_b64(roi_buffers[frame_idx], quality=82)
