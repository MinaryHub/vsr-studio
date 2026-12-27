"""Automated end-to-end tests for VSR Studio backend pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.g2v_lexicon import (
    COMPILED_LEXICON,
    compile_english_g2v,
    compile_japanese_g2v,
    compile_korean_g2v,
    parse_custom_candidates,
    score_domain_hint_bonus,
)
from backend.lip_tracker import build_mouth_roi_video, extract_lip_kinematics
from backend.main import MODEL_PATH, SAMPLES_DIR, app
from backend.video_io import count_audio_streams, normalize_to_silent_mp4


def test_korean_phonological_g2v_and_multilingual_compilers() -> None:
    """Verify Hangul phonological assimilation (liaison, nasalization, palatalization) & G2V compilers."""
    assert len(COMPILED_LEXICON) >= 110

    # "반갑습니다" -> 반(ㅂ) + 갑(ㅂ) + 습(ㅂ->ㅁ before ㄴ) => 3 bilabial anchors & '으' CLOSE_UNROUNDED
    ko_greet = compile_korean_g2v("반갑습니다")
    assert ko_greet["syllables"] == 5
    assert ko_greet["bilabial_count"] >= 3
    assert "CLOSE_UNROUNDED" in ko_greet["seq"]
    assert "SPREAD_VOWEL" in ko_greet["seq"]

    # Palatalization: "같이" -> 가 + 치 (no unintended bilabial, 2 syllables)
    ko_pal = compile_korean_g2v("같이")
    assert ko_pal["syllables"] == 2
    assert ko_pal["bilabial_count"] == 0
    assert "SPREAD_VOWEL" in ko_pal["seq"]

    # English & Japanese compilers
    en_fv = compile_english_g2v("Five four three two one")
    assert en_fv["labiodental_count"] >= 2
    assert en_fv["round_count"] >= 2

    ja_greet = compile_japanese_g2v("ありがとうございます")
    assert ja_greet["syllables"] >= 8
    assert ja_greet["bilabial_count"] >= 1

    # Custom candidate parser (explicit multi-item list, single target utterance, and pure domain topic)
    assert len(COMPILED_LEXICON) >= 165
    cands = parse_custom_candidates("후보: 아이스 아메리카노 주세요, 따뜻한 라떼 주세요")
    assert len(cands) == 2
    assert all(c["is_custom"] is True and c["lang"] == "ko" for c in cands)

    single_cand = parse_custom_candidates("오늘 저녁 메뉴 추천해 주세요", default_lang="ko")
    assert len(single_cand) == 1 and single_cand[0]["is_custom"] is True

    topic_only = parse_custom_candidates("카페 주문", default_lang="ko")
    assert topic_only == []
    assert score_domain_hint_bonus("아이스 아메리카노 주세요", "카페 주문") > 0.0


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
    """Verify MediaPipe FaceLandmarker tracks 3D lips, protrusion, teeth/cavity cues, and MAR."""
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
        assert "protrusion_max" in s
        assert "teeth_max" in s
        assert "cavity_max" in s
        assert "head_yaw_max" in s
        assert len(kin["contact_sheet_bytes"]) > 1000
        sample_frame = next(f for f in kin["frames"] if f["detected"])
        assert len(sample_frame["outer_lips"]) == 20
        assert len(sample_frame["inner_lips"]) == 20


def test_mouth_roi_video_builder(tmp_path: Path) -> None:
    """Verify build_mouth_roi_video generates a 288x204 silent 24-FPS Mouth-ROI MP4 for VLM inference."""
    clip = SAMPLES_DIR / "sample_ko_greeting.mp4"
    kin = extract_lip_kinematics(clip, MODEL_PATH)
    out_mp4 = tmp_path / "mouth_roi.mp4"
    built = build_mouth_roi_video(kin["frames"], kin["roi_buffers"], out_mp4, fps=24.0)
    assert built is not None and built.exists()
    assert built.stat().st_size > 2000
    assert count_audio_streams(built) == 0


def test_api_status_and_analyze_endpoints() -> None:
    """Verify /api/status, calibrated top-1 Korean & English accuracy, low-speech guard, and custom candidates."""
    client = TestClient(app)

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["ok"] is True
    assert status_data["mediapipe_ready"] is True
    assert status_data["ffmpeg_ready"] is True
    assert len(status_data["samples"]) == 3

    # 1. Sample analysis (Korean — exact language & top-1 greeting without language hint)
    ko_resp = client.post(
        "/api/analyze",
        data={"sample_id": "ko_greeting", "language_hint": "auto", "engine_mode": "local"},
    )
    assert ko_resp.status_code == 200
    ko = ko_resp.json()
    assert ko["video_meta"]["audio_stream_count"] == 0
    assert ko["language_estimation"]["primary_code"] == "ko"
    assert ko["speech_estimation"]["primary_text"] == "안녕하세요 반갑습니다"
    assert ko["speech_estimation"]["syllable_draft"]
    assert ko["kinematics_summary"]["cavity_max"] > 0.5
    assert len(ko["viseme_segments"]) > 5
    assert len(ko["frames"]) > 50

    # Verify silent video & contact sheet media endpoints serve cleanly
    vid_resp = client.get(ko["silent_video_url"])
    assert vid_resp.status_code == 200
    assert vid_resp.headers["content-type"].startswith("video/mp4")
    cs_resp = client.get(ko["contact_sheet_url"])
    assert cs_resp.status_code == 200
    assert cs_resp.headers["content-type"].startswith("image/jpeg")

    # 2. Sample analysis (English — exact language & top-1 greeting without language hint)
    en_resp = client.post(
        "/api/analyze",
        data={"sample_id": "en_greeting", "language_hint": "auto", "engine_mode": "local"},
    )
    assert en_resp.status_code == 200
    en = en_resp.json()
    assert en["language_estimation"]["primary_code"] == "en"
    assert en["speech_estimation"]["primary_text"] == "Hello, nice to meet you"
    assert en["speech_estimation"]["syllable_draft"]

    # 3. Natural face (head-turn yaw compensation & low-speech guard)
    nat_resp = client.post(
        "/api/analyze",
        data={"sample_id": "natural_face", "language_hint": "auto", "engine_mode": "local"},
    )
    assert nat_resp.status_code == 200
    nat = nat_resp.json()
    assert "무발화" in nat["speech_estimation"]["primary_text"]

    # 4. Out-of-lexicon custom candidate G2V matching via context_hint + multipart upload
    sample_bytes = (SAMPLES_DIR / "sample_ko_greeting.mp4").read_bytes()
    custom_target = "안녕하십니까 반갑습니다"
    up_resp = client.post(
        "/api/analyze",
        files={"video": ("upload_test.mp4", sample_bytes, "video/mp4")},
        data={
            "language_hint": "ko",
            "context_hint": f"후보: 오늘 날씨가 매우 춥네요, {custom_target}, 계산 도와드릴까요",
            "engine_mode": "local",
        },
    )
    assert up_resp.status_code == 200
    up = up_resp.json()
    assert up["language_estimation"]["primary_code"] == "ko"
    assert up["video_meta"]["audio_stripped"] is True
    top_pool = [up["speech_estimation"]["primary_text"]] + [
        a["text"] for a in up["speech_estimation"]["alternatives"]
    ]
    assert custom_target in top_pool
