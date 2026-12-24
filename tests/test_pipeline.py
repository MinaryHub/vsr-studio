"""Automated end-to-end tests for VSR Studio backend pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.lip_tracker import extract_lip_kinematics
from backend.main import MODEL_PATH, SAMPLES_DIR, app
from backend.video_io import count_audio_streams, normalize_to_silent_mp4


def test_audio_stripping_removes_audio_stream(tmp_path: Path) -> None:
    """Verify normalize_to_silent_mp4 physically strips audio tracks (-an)."""
    sample = SAMPLES_DIR / "sample_ko_greeting.mp4"
    assert sample.exists()

    with_audio = tmp_path / "with_audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(sample),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(with_audio),
        ],
        check=True,
    )
    assert count_audio_streams(with_audio) == 1

    silent_out = tmp_path / "silent.mp4"
    meta = normalize_to_silent_mp4(with_audio, silent_out, max_duration_sec=20.0, target_fps=24)
    assert meta["audio_stripped"] is True
    assert meta["had_original_audio"] is True
    assert meta["audio_stream_count"] == 0
    assert count_audio_streams(silent_out) == 0
    assert meta["frame_count"] > 50


def test_mediapipe_kinematics_on_samples() -> None:
    """Verify MediaPipe FaceLandmarker tracks lips and yields dynamic MAR on samples."""
    for filename, min_mar_range in (
        ("sample_ko_greeting.mp4", 0.10),
        ("sample_en_greeting.mp4", 0.10),
        ("sample_natural_face.mp4", 0.04),
    ):
        clip = SAMPLES_DIR / filename
        assert clip.exists(), f"Missing sample: {clip}"
        kin = extract_lip_kinematics(clip, MODEL_PATH)
        s = kin["summary"]
        assert s["detected_frames"] > 15
        assert s["detected_ratio"] >= 0.90
        assert s["mar_range"] > min_mar_range
        assert len(kin["contact_sheet_bytes"]) > 1000
        sample_frame = next(f for f in kin["frames"] if f["detected"])
        assert len(sample_frame["outer_lips"]) == 20
        assert len(sample_frame["inner_lips"]) == 20


def test_api_status_and_analyze_endpoints() -> None:
    """Verify /api/status and /api/analyze with sample_id and multipart upload."""
    client = TestClient(app)

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["ok"] is True
    assert status_data["mediapipe_ready"] is True
    assert status_data["ffmpeg_ready"] is True
    assert len(status_data["samples"]) == 3

    # 1. Sample analysis (Korean)
    ko_resp = client.post(
        "/api/analyze",
        data={"sample_id": "ko_greeting", "language_hint": "auto", "engine_mode": "local"},
    )
    assert ko_resp.status_code == 200
    ko = ko_resp.json()
    assert ko["video_meta"]["audio_stream_count"] == 0
    assert ko["language_estimation"]["primary_code"] == "ko"
    assert ko["speech_estimation"]["primary_text"]
    assert len(ko["viseme_segments"]) > 5
    assert len(ko["frames"]) > 50

    # Verify silent video & contact sheet media endpoints serve cleanly
    vid_resp = client.get(ko["silent_video_url"])
    assert vid_resp.status_code == 200
    assert vid_resp.headers["content-type"].startswith("video/mp4")
    cs_resp = client.get(ko["contact_sheet_url"])
    assert cs_resp.status_code == 200
    assert cs_resp.headers["content-type"].startswith("image/jpeg")

    # 2. Sample analysis (English)
    en_resp = client.post(
        "/api/analyze",
        data={"sample_id": "en_greeting", "language_hint": "auto", "engine_mode": "local"},
    )
    assert en_resp.status_code == 200
    en = en_resp.json()
    assert en["language_estimation"]["primary_code"] in ("en", "ko")
    assert en["speech_estimation"]["primary_text"]
    print(
        f"\n[EN check] lang={en['language_estimation']['primary_code']} "
        f"({en['language_estimation']['confidence']}), text='{en['speech_estimation']['primary_text']}'"
    )

    # 3. Natural face (low speech guard)
    nat_resp = client.post(
        "/api/analyze",
        data={"sample_id": "natural_face", "language_hint": "auto", "engine_mode": "local"},
    )
    assert nat_resp.status_code == 200
    nat = nat_resp.json()
    assert "무발화" in nat["speech_estimation"]["primary_text"]

    # 4. Multipart video upload
    sample_bytes = (SAMPLES_DIR / "sample_ko_greeting.mp4").read_bytes()
    up_resp = client.post(
        "/api/analyze",
        files={"video": ("upload_test.mp4", sample_bytes, "video/mp4")},
        data={"language_hint": "ko", "engine_mode": "local"},
    )
    assert up_resp.status_code == 200
    up = up_resp.json()
    assert up["language_estimation"]["primary_code"] == "ko"
    assert up["video_meta"]["audio_stripped"] is True
