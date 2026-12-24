"""Build three silent MP4 sample videos for testing and interactive demos.

1. sample_ko_greeting.mp4: Synthesized smooth frontal speaker articulating
   "안녕하세요 반갑습니다" (Korean viseme curve with open/spread/round/bilabial).
2. sample_en_greeting.mp4: Synthesized smooth frontal speaker articulating
   "Hello, nice to meet you" (English viseme curve with round/spread/bilabial/labiodental-like cues).
3. sample_natural_face.mp4: Public human face video trimmed & audio-stripped via ffmpeg.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.lip_tracker import (
    INNER_LIP_INDICES,
    OUTER_LIP_INDICES,
    create_face_landmarker,
    extract_lip_kinematics,
)
from backend.video_io import normalize_to_silent_mp4
from backend.viseme_analyzer import analyze_visemes_and_estimate

MODEL_PATH = ROOT / "models" / "face_landmarker.task"
SAMPLES_DIR = ROOT / "samples"
PORTRAIT_PATH = SAMPLES_DIR / "speaker_base.png"


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def _interpolate_keyframes(
    keyframes: list[tuple[float, dict[str, float]]],
    duration_sec: float,
    fps: int = 24,
) -> list[dict[str, float]]:
    """Cosine-smooth interpolation across articulatory keyframes."""
    total_frames = int(round(duration_sec * fps))
    keys = ("open", "width", "pucker", "press", "teeth", "smile")
    out: list[dict[str, float]] = []

    for fi in range(total_frames):
        t = fi / fps
        if t <= keyframes[0][0]:
            state = dict(keyframes[0][1])
        elif t >= keyframes[-1][0]:
            state = dict(keyframes[-1][1])
        else:
            state = {k: 0.0 for k in keys}
            for i in range(len(keyframes) - 1):
                t0, s0 = keyframes[i]
                t1, s1 = keyframes[i + 1]
                if t0 <= t <= t1:
                    u = (t - t0) / max(t1 - t0, 1e-6)
                    # Cosine ease-in-out for organic muscle motion
                    alpha = 0.5 - 0.5 * math.cos(math.pi * u)
                    for k in keys:
                        state[k] = s0.get(k, 0.0) * (1.0 - alpha) + s1.get(k, 0.0) * alpha
                    break
        state["t"] = t
        out.append(state)
    return out


def _detect_base_landmarks(img_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = img_bgr.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with create_face_landmarker(MODEL_PATH, mp_vision.RunningMode.IMAGE, min_confidence=0.4) as landmarker:
        res = landmarker.detect(mp_img)
    if not res.face_landmarks:
        raise RuntimeError("기본 스튜디오 인물 사진에서 얼굴을 감지할 수 없습니다.")
    lms = res.face_landmarks[0]
    pts = np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float32)

    outer_pts = pts[OUTER_LIP_INDICES]
    inner_pts = pts[INNER_LIP_INDICES]
    mouth_cx = float(outer_pts[:, 0].mean())
    mouth_cy = float((pts[13, 1] + pts[14, 1]) * 0.5)
    mouth_w = float(pts[291, 0] - pts[61, 0])
    mouth_h = float(pts[17, 1] - pts[0, 1])
    chin_y = float(pts[152, 1])
    nose_y = float(pts[1, 1])

    # Eye centers for subtle blink animation
    l_eye = pts[[33, 159, 145, 133]]
    r_eye = pts[[362, 386, 374, 263]]

    meta = {
        "mouth_cx": mouth_cx,
        "mouth_cy": mouth_cy,
        "mouth_w": mouth_w,
        "mouth_h": mouth_h,
        "chin_y": chin_y,
        "nose_y": nose_y,
        "outer_pts": outer_pts,
        "inner_pts": inner_pts,
        "l_eye_center": l_eye.mean(axis=0),
        "r_eye_center": r_eye.mean(axis=0),
        "l_eye_w": float(pts[133, 0] - pts[33, 0]),
        "r_eye_w": float(pts[263, 0] - pts[362, 0]),
    }
    return pts, meta


def _render_frame(
    base_bgr: np.ndarray,
    meta: dict[str, Any],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    state: dict[str, float],
    blink: float,
) -> np.ndarray:
    """Warp the neutral mouth/jaw region smoothly and composite oral cavity + teeth."""
    h, w = base_bgr.shape[:2]
    cx = meta["mouth_cx"]
    cy = meta["mouth_cy"]
    mw = meta["mouth_w"]
    mh = meta["mouth_h"]
    chin_y = meta["chin_y"]

    open_amt = float(state.get("open", 0.0))      # 0..1
    width_amt = float(state.get("width", 0.0))    # -0.45..+0.40
    pucker_amt = float(state.get("pucker", 0.0))  # 0..1
    press_amt = float(state.get("press", 0.0))    # 0..1
    teeth_amt = float(state.get("teeth", 0.0))    # 0..1
    smile_amt = float(state.get("smile", 0.0))    # 0..1
    t = float(state.get("t", 0.0))

    # Gentle organic head bob / breathing
    bob_x = 1.6 * math.sin(t * 1.15)
    bob_y = 1.2 * math.sin(t * 2.0 + 0.4)

    # Start with inverse sampling coords
    map_x = grid_x - bob_x
    map_y = grid_y - bob_y

    dx = map_x - cx
    dy = map_y - cy

    # Horizontal radius & vertical bounds around mouth/jaw
    rx = mw * 0.86
    norm_x = dx / max(rx, 1.0)
    hx_mask = np.exp(-1.55 * (norm_x ** 2))

    # 1. Mouth width stretch / pucker contraction (horizontal inverse warp)
    effective_scale = 1.0 + width_amt * 0.34 - pucker_amt * 0.28 + smile_amt * 0.14
    effective_scale = max(0.68, min(1.32, effective_scale))
    y_spread_mask = np.exp(-((dy / max(mh * 1.45, 1.0)) ** 2))
    w_influence = np.exp(-0.95 * (norm_x ** 2)) * y_spread_mask
    inv_factor = (1.0 / effective_scale) - 1.0
    map_x = map_x + dx * inv_factor * w_influence

    # Slight corner lift on spread/smile
    if smile_amt > 0.01:
        corner_lift = smile_amt * mw * 0.08 * np.exp(-((np.abs(norm_x) - 0.72) / 0.38) ** 2) * y_spread_mask
        map_y = map_y + corner_lift

    # 2. Jaw & lower-lip opening (pull lower region down in output => sample from higher map_y)
    # Create clean vertical separation between upper lip (dy < 0) and lower lip (dy >= 0)
    max_open_px = mh * (0.64 * open_amt + 0.14 * pucker_amt) - mh * 0.09 * press_amt
    lower_lip_disp = np.zeros_like(map_y)
    upper_lip_disp = np.zeros_like(map_y)

    if max_open_px > 0.2:
        # Lower jaw follows downward with smooth dropoff past chin
        jaw_span = max(chin_y - cy, mh * 2.2)
        lower_env = np.where(
            dy >= 0.0,
            np.exp(-((dy / (jaw_span * 1.08)) ** 2.0)),
            0.0,
        )
        # Upper lip rises slightly (~25% of lower movement)
        upper_env = np.where(
            dy < 0.0,
            np.exp(-((dy / (mh * 1.05)) ** 2.0)),
            0.0,
        )
        # Smoothly taper opening toward corners (rounded dome profile)
        corner_profile = np.clip(1.0 - (norm_x / 0.74) ** 2, 0.0, 1.0) ** 0.8
        lower_lip_disp = max_open_px * 0.86 * lower_env * (0.45 * hx_mask + 0.55 * corner_profile)
        upper_lip_disp = -max_open_px * 0.28 * upper_env * corner_profile

        # Notice: inverse warp! To move pixels DOWN by +disp, sample from map_y - disp.
        map_y = map_y - (lower_lip_disp + upper_lip_disp)
    elif press_amt > 0.05:
        # Compress lips gently together for /m, b, p/
        comp = press_amt * mh * 0.11 * hx_mask * np.exp(-((dy / (mh * 0.78)) ** 2))
        map_y = map_y + np.sign(dy) * comp

    # Slight vertical lip rounding on strong pucker (/o, u/)
    if pucker_amt > 0.05:
        puck_push = pucker_amt * mh * 0.12 * np.exp(-((norm_x / 0.55) ** 2)) * np.exp(-((dy / (mh * 0.95)) ** 2))
        map_y = map_y - np.sign(dy) * puck_push

    # Subtle eye blink inverse warp
    if blink > 0.02:
        for ec, ew in ((meta["l_eye_center"], meta["l_eye_w"]), (meta["r_eye_center"], meta["r_eye_w"])):
            ex = (map_x - ec[0]) / max(ew * 0.65, 1.0)
            ey = (map_y - ec[1]) / max(ew * 0.28, 1.0)
            emask = np.exp(-(ex ** 2) - (ey ** 2))
            map_y = map_y - (ey * ew * 0.22 * blink * emask)

    warped = cv2.remap(
        base_bgr,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 3. Composite realistic inner oral cavity + upper incisors when lips open
    if max_open_px > 1.8:
        eff_rx = int(max(6, round(mw * 0.36 * effective_scale)))
        if pucker_amt > 0.3:
            eff_rx = int(max(5, round(eff_rx * (1.0 - 0.26 * pucker_amt))))
        top_offset = max_open_px * 0.25
        bot_offset = max_open_px * 0.74
        cav_cx = int(round(cx + bob_x))
        cav_cy = int(round(cy + bob_y + (bot_offset - top_offset) * 0.44))
        eff_ry = int(max(2, round((top_offset + bot_offset) * 0.48)))

        cavity_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(cavity_mask, (cav_cx, cav_cy), (eff_rx, eff_ry), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        cavity_mask = cv2.GaussianBlur(cavity_mask, (0, 0), sigmaX=1.6, sigmaY=1.4)

        cavity_layer = warped.copy().astype(np.float32)
        # Deep warm shadowed oral interior (not flat black)
        interior_bgr = np.array([22.0, 16.0, 34.0], dtype=np.float32)
        cavity_layer[:] = interior_bgr

        # Subtle warm tongue glow in lower third of cavity
        tongue_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            tongue_mask,
            (cav_cx, int(cav_cy + eff_ry * 0.55)),
            (max(3, int(eff_rx * 0.72)), max(2, int(eff_ry * 0.48))),
            0, 0, 360, 1.0, -1, cv2.LINE_AA,
        )
        tongue_mask = cv2.GaussianBlur(tongue_mask, (0, 0), sigmaX=2.2, sigmaY=1.8)
        tongue_bgr = np.array([58.0, 52.0, 108.0], dtype=np.float32)
        cavity_layer = cavity_layer * (1.0 - 0.65 * tongue_mask[..., None]) + tongue_bgr * (0.65 * tongue_mask[..., None])

        # Soft upper teeth band when open or teeth_amt active (e.g. /i, s, f, v/)
        if open_amt > 0.22 or teeth_amt > 0.25:
            t_strength = min(1.0, max(teeth_amt * 0.9, (open_amt - 0.18) * 1.15))
            teeth_mask = np.zeros((h, w), dtype=np.float32)
            teeth_h = max(2, int(round(eff_ry * (0.42 if teeth_amt > 0.4 else 0.30))))
            teeth_w = max(4, int(round(eff_rx * 0.80)))
            cv2.ellipse(
                teeth_mask,
                (cav_cx, int(cav_cy - eff_ry * 0.64)),
                (teeth_w, teeth_h),
                0, 0, 180, 1.0, -1, cv2.LINE_AA,
            )
            teeth_mask = cv2.GaussianBlur(teeth_mask, (0, 0), sigmaX=1.2, sigmaY=0.9)
            # Natural ivory color matching warm studio lighting
            teeth_bgr = np.array([186.0, 198.0, 212.0], dtype=np.float32)
            cavity_layer = (
                cavity_layer * (1.0 - teeth_mask[..., None] * t_strength)
                + teeth_bgr * (teeth_mask[..., None] * t_strength)
            )

        alpha = np.clip(cavity_mask * min(1.0, max_open_px / 6.0), 0.0, 0.94)[..., None]
        warped = np.clip(warped.astype(np.float32) * (1.0 - alpha) + cavity_layer * alpha, 0, 255).astype(np.uint8)

    # Slight soft teeth hint on closed-edge /f, v/ labiodental
    if teeth_amt > 0.65 and max_open_px <= 1.8:
        tmask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            tmask,
            (int(round(cx + bob_x)), int(round(cy + bob_y - 1))),
            (int(round(mw * 0.22)), 2),
            0, 0, 360, 0.72, -1, cv2.LINE_AA,
        )
        tmask = cv2.GaussianBlur(tmask, (0, 0), sigmaX=1.0, sigmaY=0.8)[..., None]
        ivory = np.array([190.0, 200.0, 214.0], dtype=np.float32)
        warped = np.clip(warped.astype(np.float32) * (1.0 - tmask) + ivory * tmask, 0, 255).astype(np.uint8)

    return warped


def _write_silent_mp4(frames: list[np.ndarray], output_path: Path, fps: int = 24) -> None:
    tmp_path = output_path.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()

    normalize_to_silent_mp4(tmp_path, output_path, max_duration_sec=20.0, target_fps=fps)
    tmp_path.unlink(missing_ok=True)


def _generate_clip(
    base_bgr: np.ndarray,
    meta: dict[str, Any],
    keyframes: list[tuple[float, dict[str, float]]],
    duration_sec: float,
    output_path: Path,
    blink_at: float,
    fps: int = 24,
) -> None:
    h, w = base_bgr.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    states = _interpolate_keyframes(keyframes, duration_sec, fps=fps)
    rendered = []
    for st in states:
        t = st["t"]
        blink = 0.0
        if abs(t - blink_at) < 0.14:
            blink = math.sin(math.pi * (t - (blink_at - 0.14)) / 0.28)
        rendered.append(_render_frame(base_bgr, meta, grid_x, grid_y, st, max(0.0, blink)))
    _write_silent_mp4(rendered, output_path, fps=fps)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Optionally copy a base portrait passed via CLI argument
    if len(sys.argv) > 1 and not PORTRAIT_PATH.exists():
        src_portrait = Path(sys.argv[1]).expanduser().resolve()
        if not src_portrait.exists():
            raise FileNotFoundError(f"지정한 인물 이미지를 찾을 수 없습니다: {src_portrait}")
        img = cv2.imread(str(src_portrait))
        if img is None:
            raise RuntimeError(f"인물 이미지를 읽지 못했습니다: {src_portrait}")
        img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(PORTRAIT_PATH), img)

    base_bgr = cv2.imread(str(PORTRAIT_PATH))
    if base_bgr is None:
        raise RuntimeError(
            f"기본 인물 사진이 없습니다: {PORTRAIT_PATH} (인자: python scripts/build_samples.py <portrait.jpg>)"
        )

    _, meta = _detect_base_landmarks(base_bgr)
    print(f"Detected studio portrait mouth center=({meta['mouth_cx']:.1f}, {meta['mouth_cy']:.1f}), w={meta['mouth_w']:.1f}, h={meta['mouth_h']:.1f}")

    # 2. Sample 1: Korean "안녕하세요 반갑습니다" (~4.2s)
    ko_keyframes = [
        (0.00, {"open": 0.00, "width": 0.00, "pucker": 0.00, "press": 0.05, "teeth": 0.00, "smile": 0.05}),
        (0.35, {"open": 0.02, "width": 0.00, "pucker": 0.00, "press": 0.05, "teeth": 0.00, "smile": 0.05}),
        # 안 (a - open)
        (0.58, {"open": 0.85, "width": 0.05, "pucker": 0.00, "press": 0.00, "teeth": 0.35, "smile": 0.05}),
        # 녕 (nyeo - dental/open)
        (0.84, {"open": 0.35, "width": 0.16, "pucker": 0.00, "press": 0.00, "teeth": 0.55, "smile": 0.15}),
        (1.06, {"open": 0.72, "width": 0.00, "pucker": 0.12, "press": 0.00, "teeth": 0.25, "smile": 0.05}),
        # 하 (ha - open)
        (1.34, {"open": 0.90, "width": 0.02, "pucker": 0.00, "press": 0.00, "teeth": 0.35, "smile": 0.05}),
        # 세 (se - spread vowel)
        (1.64, {"open": 0.42, "width": 0.36, "pucker": 0.00, "press": 0.00, "teeth": 0.70, "smile": 0.38}),
        # 요 (yo - round vowel)
        (1.96, {"open": 0.44, "width": -0.34, "pucker": 0.92, "press": 0.00, "teeth": 0.05, "smile": 0.00}),
        (2.24, {"open": 0.08, "width": -0.10, "pucker": 0.20, "press": 0.00, "teeth": 0.00, "smile": 0.05}),
        # 반 (b bilabial press -> a open)
        (2.44, {"open": 0.00, "width": -0.05, "pucker": 0.00, "press": 0.95, "teeth": 0.00, "smile": 0.00}),
        (2.68, {"open": 0.86, "width": 0.04, "pucker": 0.00, "press": 0.00, "teeth": 0.35, "smile": 0.05}),
        # 갑 (g/a -> b bilabial press)
        (2.92, {"open": 0.65, "width": 0.06, "pucker": 0.00, "press": 0.00, "teeth": 0.25, "smile": 0.08}),
        (3.14, {"open": 0.00, "width": -0.04, "pucker": 0.00, "press": 0.96, "teeth": 0.00, "smile": 0.00}),
        # 습 (seu - close unrounded -> b press)
        (3.34, {"open": 0.24, "width": 0.28, "pucker": 0.00, "press": 0.00, "teeth": 0.55, "smile": 0.22}),
        (3.54, {"open": 0.00, "width": -0.04, "pucker": 0.00, "press": 0.94, "teeth": 0.00, "smile": 0.00}),
        # 니 (ni - spread)
        (3.76, {"open": 0.34, "width": 0.38, "pucker": 0.00, "press": 0.00, "teeth": 0.72, "smile": 0.42}),
        # 다 (da - open)
        (4.02, {"open": 0.78, "width": 0.08, "pucker": 0.00, "press": 0.00, "teeth": 0.32, "smile": 0.14}),
        (4.36, {"open": 0.04, "width": 0.06, "pucker": 0.00, "press": 0.12, "teeth": 0.00, "smile": 0.15}),
    ]
    ko_out = SAMPLES_DIR / "sample_ko_greeting.mp4"
    _generate_clip(base_bgr, meta, ko_keyframes, 4.4, ko_out, blink_at=2.15, fps=24)

    # 3. Sample 2: English "Hello, nice to meet you" (~4.2s)
    en_keyframes = [
        (0.00, {"open": 0.00, "width": 0.00, "pucker": 0.00, "press": 0.05, "teeth": 0.00, "smile": 0.05}),
        (0.32, {"open": 0.04, "width": 0.00, "pucker": 0.00, "press": 0.00, "teeth": 0.05, "smile": 0.05}),
        # He- (open) -> -llo (round)
        (0.58, {"open": 0.74, "width": 0.12, "pucker": 0.00, "press": 0.00, "teeth": 0.45, "smile": 0.15}),
        (0.92, {"open": 0.48, "width": -0.36, "pucker": 0.96, "press": 0.00, "teeth": 0.05, "smile": 0.00}),
        (1.22, {"open": 0.10, "width": -0.08, "pucker": 0.18, "press": 0.00, "teeth": 0.05, "smile": 0.05}),
        # nice (open -> spread teeth)
        (1.48, {"open": 0.80, "width": 0.18, "pucker": 0.00, "press": 0.00, "teeth": 0.55, "smile": 0.25}),
        (1.78, {"open": 0.26, "width": 0.36, "pucker": 0.00, "press": 0.00, "teeth": 0.88, "smile": 0.42}),
        # to (round)
        (2.08, {"open": 0.38, "width": -0.38, "pucker": 0.98, "press": 0.00, "teeth": 0.02, "smile": 0.00}),
        # meet (bilabial press -> spread -> teeth)
        (2.38, {"open": 0.00, "width": -0.06, "pucker": 0.00, "press": 0.98, "teeth": 0.00, "smile": 0.00}),
        (2.68, {"open": 0.32, "width": 0.40, "pucker": 0.00, "press": 0.00, "teeth": 0.82, "smile": 0.48}),
        (2.96, {"open": 0.16, "width": 0.18, "pucker": 0.00, "press": 0.00, "teeth": 0.78, "smile": 0.22}),
        # you (tight round)
        (3.32, {"open": 0.42, "width": -0.40, "pucker": 1.00, "press": 0.00, "teeth": 0.00, "smile": 0.00}),
        (3.68, {"open": 0.34, "width": -0.32, "pucker": 0.82, "press": 0.00, "teeth": 0.00, "smile": 0.00}),
        (4.15, {"open": 0.04, "width": 0.08, "pucker": 0.00, "press": 0.10, "teeth": 0.00, "smile": 0.18}),
    ]
    en_out = SAMPLES_DIR / "sample_en_greeting.mp4"
    _generate_clip(base_bgr, meta, en_keyframes, 4.2, en_out, blink_at=1.95, fps=24)

    # 4. Sample 3: Real public human face clip (trimmed & audio-stripped)
    raw_nat = SAMPLES_DIR / "raw_natural_face.mp4"
    nat_out = SAMPLES_DIR / "sample_natural_face.mp4"
    if raw_nat.exists():
        # Trim 6 seconds starting at 0:02 where the subject faces closer to the camera
        tmp_trim = SAMPLES_DIR / "tmp_nat.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", str(raw_nat), "-t", "6", "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp_trim)],
            check=True,
        )
        normalize_to_silent_mp4(tmp_trim, nat_out, max_duration_sec=6.0, target_fps=24)
        tmp_trim.unlink(missing_ok=True)
        raw_nat.unlink(missing_ok=True)

    # 5. Quick verification via extract_lip_kinematics
    for clip in (ko_out, en_out, nat_out):
        if not clip.exists():
            continue
        kin = extract_lip_kinematics(clip, MODEL_PATH)
        est = analyze_visemes_and_estimate(kin["frames"], kin["summary"], kin["roi_buffers"])
        s = kin["summary"]
        print(
            f"[{clip.name}] detected={s['detected_frames']}/{s['total_frames']} ({s['detected_ratio']*100:.1f}%), "
            f"mar_range={s['mar_range']:.3f}, pucker_max={s['pucker_max']:.2f}, spread_max={s['spread_max']:.2f}, "
            f"segs={len(est['viseme_segments'])}, lang={est['language_estimation']['primary_language']} "
            f"({est['language_estimation']['confidence']*100:.0f}%), text='{est['speech_estimation']['primary_text']}'"
        )


if __name__ == "__main__":
    main()
