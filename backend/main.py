"""FastAPI backend for VSR Studio — Silent Video Lip-Reading & Language Estimation."""

from __future__ import annotations

import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.gemini_lipreader import (
    SUPPORTED_MODELS,
    analyze_with_gemini,
    check_env_key_valid,
    merge_gemini_result,
    resolve_api_key,
    verify_gemini_key,
)
from backend.lip_tracker import build_mouth_roi_video, extract_lip_kinematics
from backend.video_io import ffmpeg_available, normalize_to_silent_mp4
from backend.viseme_analyzer import analyze_visemes_and_estimate

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
JOBS_DIR = BASE_DIR / "runtime_jobs"
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"

JOBS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_CATALOG: list[dict[str, Any]] = [
    {
        "id": "ko_greeting",
        "filename": "sample_ko_greeting.mp4",
        "title": "한국어 인사 샘플",
        "subtitle": "합성 정면 발화 · 약 4.4초 · 무음",
        "description": "입술 개폐·양순 폐쇄·원순·평순 전환이 뚜렷한 무음 한국어 발화 시퀀스입니다.",
        "duration_sec": 4.4,
        "badge": "한국어 시연",
    },
    {
        "id": "en_greeting",
        "filename": "sample_en_greeting.mp4",
        "title": "영어 인사 샘플",
        "subtitle": "합성 정면 발화 · 약 4.2초 · 무음",
        "description": "강한 원순 오므림과 치아 노출, 양순 폐쇄 전환을 포함한 무음 영어 발화 시퀀스입니다.",
        "duration_sec": 4.2,
        "badge": "영어 시연",
    },
    {
        "id": "natural_face",
        "filename": "sample_natural_face.mp4",
        "title": "자연 인물 테스트 영상",
        "subtitle": "실제 촬영 인물 · 약 6.0초 · 무음",
        "description": "공개 인물 영상에서 오디오를 제거한 랜드마크 추적 및 무발화/미세 움직임 테스트 클립입니다.",
        "duration_sec": 6.0,
        "badge": "실제 영상",
    },
]

_SAFE_JOB_RE = re.compile(r"^[a-f0-9]{12}$")
_SAFE_MEDIA_FILES = {"silent.mp4", "mouth_roi.mp4", "contact_sheet.jpg"}

app = FastAPI(
    title="VSR Studio — 무음 입모양 언어 및 발화 추정기",
    description="MediaPipe 3D 입술 랜드마크 및 Gemini 4 멀티모달 VLM 기반 무음 영상 입모양 분석 API",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")


def _cleanup_old_jobs(max_age_sec: float = 3600.0, max_jobs: int = 24) -> None:
    """Keep runtime_jobs directory tidy by removing expired or excess job folders."""
    try:
        entries = sorted(
            [p for p in JOBS_DIR.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        now = time.time()
        for idx, p in enumerate(entries):
            if idx >= max_jobs or (now - p.stat().st_mtime) > max_age_sec:
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _ensure_sample_poster(sample_mp4: Path, poster_jpg: Path) -> None:
    if poster_jpg.exists() or not sample_mp4.exists():
        return
    cap = cv2.VideoCapture(str(sample_mp4))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 15:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(14, total // 4))
        ok, frame = cap.read()
        if ok and frame is not None:
            thumb = cv2.resize(frame, (360, 202), interpolation=cv2.INTER_AREA)
            enc_ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if enc_ok:
                poster_jpg.write_bytes(buf.tobytes())
    finally:
        cap.release()


class VerifyKeyRequest(BaseModel):
    api_key: str


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="프론트엔드 파일을 찾을 수 없습니다.")
    return FileResponse(str(index_path))


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    samples_info = []
    for item in SAMPLES_CATALOG:
        sample_path = SAMPLES_DIR / item["filename"]
        if not sample_path.exists():
            continue
        poster_path = SAMPLES_DIR / f"{item['id']}_poster.jpg"
        _ensure_sample_poster(sample_path, poster_path)
        samples_info.append({
            **item,
            "available": True,
            "poster_url": f"/api/samples/{item['id']}/poster" if poster_path.exists() else None,
            "file_size_kb": round(sample_path.stat().st_size / 1024, 1),
        })

    return {
        "ok": True,
        "mediapipe_ready": MODEL_PATH.exists(),
        "ffmpeg_ready": ffmpeg_available(),
        "gemini_env_key_valid": check_env_key_valid(),
        "supported_models": SUPPORTED_MODELS,
        "samples": samples_info,
    }


@app.get("/api/samples/{sample_id}/poster")
def get_sample_poster(sample_id: str) -> FileResponse:
    item = next((s for s in SAMPLES_CATALOG if s["id"] == sample_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="샘플을 찾을 수 없습니다.")
    poster_path = SAMPLES_DIR / f"{item['id']}_poster.jpg"
    sample_path = SAMPLES_DIR / item["filename"]
    _ensure_sample_poster(sample_path, poster_path)
    if not poster_path.exists():
        raise HTTPException(status_code=404, detail="썸네일이 없습니다.")
    return FileResponse(str(poster_path), media_type="image/jpeg")


@app.post("/api/verify-key")
def post_verify_key(payload: VerifyKeyRequest) -> dict[str, Any]:
    return verify_gemini_key(payload.api_key, force_refresh=True)


@app.get("/api/media/{job_id}/{filename}")
def get_job_media(job_id: str, filename: str) -> FileResponse:
    if not _SAFE_JOB_RE.match(job_id) or filename not in _SAFE_MEDIA_FILES:
        raise HTTPException(status_code=400, detail="잘못된 미디어 요청입니다.")
    target = JOBS_DIR / job_id / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="미디어 파일을 찾을 수 없습니다.")
    media_type = "video/mp4" if filename.endswith(".mp4") else "image/jpeg"
    return FileResponse(str(target), media_type=media_type)


@app.post("/api/analyze")
async def post_analyze(
    video: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    language_hint: str = Form(default="auto"),
    context_hint: str = Form(default=""),
    model: str = Form(default="gemini-4-neon"),
    engine_mode: str = Form(default="auto"),
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
) -> JSONResponse:
    if video is None and not sample_id:
        raise HTTPException(status_code=400, detail="분석할 영상 파일을 업로드하거나 샘플 영상을 선택해 주세요.")

    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="MediaPipe 얼굴 랜드마크 모델이 준비되지 않았습니다.")

    _cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    source_label = ""
    try:
        if sample_id:
            sample = next((s for s in SAMPLES_CATALOG if s["id"] == sample_id), None)
            if not sample:
                raise HTTPException(status_code=404, detail="존재하지 않는 샘플 영상입니다.")
            src_path = SAMPLES_DIR / sample["filename"]
            if not src_path.exists():
                raise HTTPException(status_code=404, detail="샘플 영상 파일이 아직 생성되지 않았습니다.")
            raw_path = job_dir / "raw.mp4"
            shutil.copy2(src_path, raw_path)
            source_label = sample["title"]
        else:
            assert video is not None
            orig_name = (video.filename or "upload.mp4").strip()
            ext = Path(orig_name).suffix.lower()
            if ext not in {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv", ".ogv"}:
                ext = ".mp4"
            raw_path = job_dir / f"raw{ext}"
            data = await video.read()
            if not data:
                raise HTTPException(status_code=400, detail="업로드된 파일이 비어 있습니다.")
            if len(data) > 60 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="파일 크기는 최대 60MB까지 지원합니다.")
            raw_path.write_bytes(data)
            source_label = orig_name

        silent_path = job_dir / "silent.mp4"
        video_meta = normalize_to_silent_mp4(raw_path, silent_path, max_duration_sec=20.0, target_fps=24)
        # Remove raw upload immediately to save disk space and ensure zero audio persists
        raw_path.unlink(missing_ok=True)

        kinematics = extract_lip_kinematics(silent_path, MODEL_PATH)
        summary = kinematics["summary"]
        if summary["detected_frames"] == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "영상에서 얼굴이나 입술을 감지하지 못했습니다. 정면 얼굴과 입모양이 잘 보이는 밝은 영상을 사용해 주세요."
                },
            )

        contact_sheet_path = job_dir / "contact_sheet.jpg"
        if kinematics["contact_sheet_bytes"]:
            contact_sheet_path.write_bytes(kinematics["contact_sheet_bytes"])

        local_est = analyze_visemes_and_estimate(
            frames=kinematics["frames"],
            summary=summary,
            roi_buffers=kinematics["roi_buffers"],
            language_hint=language_hint,
            context_hint=context_hint,
        )

        # Optionally invoke Gemini 4 VLM multimodal lip-reading
        analysis_engine = "local_kinematic"
        model_used = "MediaPipe 3D + Viterbi + Soft-DTW"
        gemini_warning = ""
        language_estimation = local_est["language_estimation"]
        speech_estimation = local_est["speech_estimation"]
        aligned_segments = local_est["aligned_segments"]

        api_key = resolve_api_key(x_gemini_api_key)
        want_gemini = engine_mode in ("auto", "gemini") and bool(api_key)
        if want_gemini and api_key:
            # Avoid calling server default key repeatedly if already verified invalid
            is_env_key = api_key == resolve_api_key(None) and not (x_gemini_api_key and x_gemini_api_key.strip())
            if is_env_key and not check_env_key_valid():
                if engine_mode == "gemini":
                    gemini_warning = "서버 기본 Gemini API 키가 유효하지 않아 로컬 조음 동역학 엔진으로 대체 분석했습니다."
            else:
                try:
                    mouth_roi_path = build_mouth_roi_video(
                        frames=kinematics["frames"],
                        roi_buffers=kinematics["roi_buffers"],
                        output_path=job_dir / "mouth_roi.mp4",
                        fps=float(video_meta.get("fps") or 24.0),
                    )
                    gem_resp = analyze_with_gemini(
                        api_key=api_key,
                        preferred_model=model,
                        silent_mp4_path=silent_path,
                        mouth_roi_mp4_path=mouth_roi_path,
                        contact_sheet_b64=kinematics["contact_sheet_b64"],
                        kinematics_summary={**summary, "duration_sec": video_meta["duration_sec"]},
                        prosody=local_est["prosody"],
                        viseme_ratios=local_est["viseme_ratios"],
                        viseme_segments=local_est["viseme_segments"],
                        language_hint=language_hint,
                        context_hint=context_hint,
                        local_est=local_est,
                    )
                    merged = merge_gemini_result(local_est, gem_resp)
                    language_estimation = merged["language_estimation"]
                    speech_estimation = merged["speech_estimation"]
                    aligned_segments = merged["aligned_segments"]
                    analysis_engine = "gemini_hybrid"
                    model_used = merged["model_used"]
                except Exception as exc:
                    gemini_warning = f"Gemini VLM 호출에 실패하여 로컬 엔진 결과로 표시합니다: {str(exc)[:180]}"

        payload: dict[str, Any] = {
            "job_id": job_id,
            "source_label": source_label,
            "silent_video_url": f"/api/media/{job_id}/silent.mp4",
            "contact_sheet_url": f"/api/media/{job_id}/contact_sheet.jpg" if contact_sheet_path.exists() else None,
            "analysis_engine": analysis_engine,
            "model_used": model_used,
            "gemini_warning": gemini_warning,
            "video_meta": {
                "fps": video_meta["fps"],
                "frame_count": video_meta["frame_count"],
                "width": video_meta["width"],
                "height": video_meta["height"],
                "duration_sec": video_meta["duration_sec"],
                "file_size_bytes": video_meta["file_size_bytes"],
                "had_original_audio": video_meta["had_original_audio"],
                "audio_stream_count": video_meta["audio_stream_count"],
                "audio_stripped": video_meta["audio_stripped"],
            },
            "kinematics_summary": {
                **summary,
                **local_est["prosody"],
                "viseme_ratios": local_est["viseme_ratios"],
            },
            "frames": kinematics["frames"],
            "viseme_segments": local_est["viseme_segments"],
            "language_estimation": language_estimation,
            "speech_estimation": speech_estimation,
            "aligned_segments": aligned_segments,
        }
        return JSONResponse(content=payload)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"분석 처리 중 오류가 발생했습니다: {str(exc)}") from exc
