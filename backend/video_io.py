"""Audio-stripping and CFR video normalization utilities via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2


def ffmpeg_available() -> bool:
    """Return True if both ffmpeg and ffprobe are available on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def count_audio_streams(video_path: Path) -> int:
    """Return the number of audio streams inside video_path using ffprobe."""
    cmd = [
        "ffprobe",
        "-loglevel",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return 0
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return len(lines)


def probe_video_stream(video_path: Path) -> dict[str, Any]:
    """Read basic visual stream properties via OpenCV and ffprobe."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"비디오 파일을 열 수 없습니다: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    if fps <= 0.1 or fps > 240.0:
        fps = 24.0
    duration_sec = round(reported_frames / fps, 3) if reported_frames > 0 else 0.0
    return {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "frame_count": reported_frames,
        "duration_sec": duration_sec,
    }


def normalize_to_silent_mp4(
    input_path: Path,
    output_path: Path,
    max_duration_sec: float = 20.0,
    target_fps: int = 24,
) -> dict[str, Any]:
    """Strip all audio streams (-an) and transcode to CFR H.264 MP4.

    Ensures lip-reading strictly uses visual frames only and normalizes variable
    frame-rate browser MediaRecorder WebM streams for accurate OpenCV indexing.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"입력 영상이 존재하지 않습니다: {input_path}")
    if not ffmpeg_available():
        raise RuntimeError("시스템에 ffmpeg 또는 ffprobe가 설치되어 있지 않습니다.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    had_audio = count_audio_streams(input_path) > 0

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-t",
        f"{max_duration_sec:.2f}",
        "-an",
        "-vf",
        "scale='min(960,iw)':-2",
        "-r",
        str(target_fps),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        err = (res.stderr or "").strip()[:500]
        raise RuntimeError(f"ffmpeg 영상 정규화 및 오디오 제거 실패: {err}")

    audio_streams_after = count_audio_streams(output_path)
    if audio_streams_after != 0:
        raise RuntimeError("오디오 스트림 제거 검증에 실패했습니다.")

    meta = probe_video_stream(output_path)
    if meta["frame_count"] <= 0 or meta["width"] <= 0 or meta["height"] <= 0:
        raise RuntimeError("변환된 무음 영상에 유효한 비디오 프레임이 없습니다.")

    return {
        "path": str(output_path),
        "fps": meta["fps"],
        "frame_count": meta["frame_count"],
        "width": meta["width"],
        "height": meta["height"],
        "duration_sec": meta["duration_sec"],
        "file_size_bytes": int(output_path.stat().st_size),
        "had_original_audio": had_audio,
        "audio_stream_count": audio_streams_after,
        "audio_stripped": True,
    }
