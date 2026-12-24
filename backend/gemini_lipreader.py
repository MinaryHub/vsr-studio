"""Gemini 4 Multimodal Visual Speech Recognition (Interactions API)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from google import genai

SUPPORTED_MODELS: list[str] = ["gemini-4-neon", "gemini-helium", "gemini-4-carbon"]

_ENV_KEY_CACHE: dict[str, Any] = {"checked": False, "key": "", "valid": False, "message": ""}

LIP_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detected_speech": {"type": "boolean"},
        "language_code": {"type": "string"},
        "language_name_ko": {"type": "string"},
        "language_confidence": {"type": "number"},
        "language_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "name_ko": {"type": "string"},
                    "probability": {"type": "number"},
                },
                "required": ["code", "name_ko", "probability"],
            },
        },
        "language_reasoning": {
            "type": "array",
            "items": {"type": "string"},
        },
        "primary_text": {"type": "string"},
        "translation_ko": {"type": "string"},
        "phonetic_reading": {"type": "string"},
        "speech_confidence": {"type": "number"},
        "alternatives": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "language_code": {"type": "string"},
                    "translation_ko": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["text", "language_code", "translation_ko", "confidence"],
            },
        },
        "aligned_segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "estimated_token": {"type": "string"},
                    "articulatory_note": {"type": "string"},
                },
                "required": ["start_sec", "end_sec", "estimated_token", "articulatory_note"],
            },
        },
        "notes": {"type": "string"},
    },
    "required": [
        "detected_speech",
        "language_code",
        "language_name_ko",
        "language_confidence",
        "language_candidates",
        "language_reasoning",
        "primary_text",
        "translation_ko",
        "phonetic_reading",
        "speech_confidence",
        "alternatives",
        "aligned_segments",
        "notes",
    ],
}

BCP47_BY_CODE = {
    "ko": "ko-KR",
    "en": "en-US",
    "ja": "ja-JP",
    "zh": "zh-CN",
    "es": "es-ES",
    "fr": "fr-FR",
    "de": "de-DE",
}


def resolve_api_key(header_key: str | None = None) -> str | None:
    """Resolve Gemini API key from request header first, then environment variables."""
    if header_key and header_key.strip():
        return header_key.strip()
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    return None


def verify_gemini_key(api_key: str, force_refresh: bool = False) -> dict[str, Any]:
    """Validate a Gemini API key with a lightweight Interactions API ping."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return {"valid": False, "model_tested": "gemini-helium", "message": "API 키가 비어 있습니다."}

    if (
        not force_refresh
        and _ENV_KEY_CACHE["checked"]
        and _ENV_KEY_CACHE["key"] == clean_key
    ):
        return {
            "valid": _ENV_KEY_CACHE["valid"],
            "model_tested": "gemini-helium",
            "message": _ENV_KEY_CACHE["message"],
        }

    try:
        client = genai.Client(api_key=clean_key, http_options={"timeout": 12_000})
        interaction = client.interactions.create(
            model="gemini-helium",
            input="ok",
            store=False,
        )
        ok = bool(interaction and getattr(interaction, "output_text", None) is not None)
        msg = "Gemini API 키 인증에 성공했습니다. (gemini-helium 응답 확인)" if ok else "응답이 비어 있습니다."
        res = {"valid": ok, "model_tested": "gemini-helium", "message": msg}
    except Exception as exc:
        err_text = str(exc)
        if "API_KEY_INVALID" in err_text or "400" in err_text or "401" in err_text or "403" in err_text:
            msg = "유효하지 않거나 만료된 Gemini API 키입니다. 로컬 조음 동역학 엔진으로 동작합니다."
        else:
            msg = f"Gemini 연결 확인 실패: {err_text[:180]}"
        res = {"valid": False, "model_tested": "gemini-helium", "message": msg}

    # Cache only when key matches current env key so user UI checks always re-verify freshly
    if clean_key == resolve_api_key(None):
        _ENV_KEY_CACHE.update({"checked": True, "key": clean_key, "valid": res["valid"], "message": res["message"]})
    return res


def check_env_key_valid() -> bool:
    """Return cached validity of the server environment's Gemini API key."""
    env_key = resolve_api_key(None)
    if not env_key:
        return False
    return bool(verify_gemini_key(env_key).get("valid", False))


def _build_prompt(
    kinematics_summary: dict[str, Any],
    prosody: dict[str, Any],
    viseme_ratios: dict[str, float],
    viseme_segments: list[dict[str, Any]],
    language_hint: str,
    context_hint: str,
) -> str:
    timeline_lines = []
    for seg in viseme_segments[:40]:
        if seg["viseme"] == "SIL":
            continue
        timeline_lines.append(
            f"- {seg['start_sec']:.2f}s~{seg['end_sec']:.2f}s: {seg['viseme']} ({seg['label_ko']}, {seg['phonemes_ko']} / {seg['phonemes_en']}), "
            f"MAR={seg['avg_mar']:.3f}, pucker={seg['avg_pucker']:.2f}"
        )
    timeline_str = "\n".join(timeline_lines) if timeline_lines else "(활성 발화 세그먼트 없음)"
    hint_lang_desc = language_hint if language_hint != "auto" else "자동 감지(지정 안 됨)"
    ctx_desc = context_hint.strip() if context_hint.strip() else "없음"

    return f"""당신은 세계 최고 수준의 시각 음성인식(Visual Speech Recognition, 독화술·입모양 판독) 및 조음 음성학 전문가입니다.
제공된 영상은 오디오 트랙이 물리적으로 완전히 제거된 무음 영상이며, 함께 첨부된 이미지는 각 시점의 입술 영역(Mouth ROI)을 시간순으로 정렬한 콘택트 시트입니다.

[분석 목표]
오직 화자의 입술 개폐, 입꼬리 펼침/오므림, 치아 노출, 양순 폐쇄(ㅁ/ㅂ/ㅍ), 순치 마찰(f/v), 턱 움직임, 표정/문맥 단서만을 바탕으로:
1. 화자가 사용하는 언어를 추정하고 확률 분포와 조음 음성학적 근거를 제시하세요.
2. 화자가 말하는 문장(발화 내용)을 가장 자연스럽게 추정하세요.
3. 동형입모양(homophene) 가능성을 고려해 대안 후보 2~4개를 함께 제시하세요.
4. 타임스탬프 구간별 단어/조음 단서를 정렬하세요.
5. 모든 설명, 근거, 번역, 주의사항은 반드시 한국어로 작성하세요.

[MediaPipe 3D 입술 동역학 계측 데이터]
- 영상 길이: {kinematics_summary.get('duration_sec', 0):.2f}초 ({kinematics_summary.get('fps', 24):.1f} FPS)
- 입 벌림(MAR) 범위: min={kinematics_summary.get('mar_min', 0):.3f}, max={kinematics_summary.get('mar_max', 0):.3f}, mean={kinematics_summary.get('mar_mean', 0):.3f}
- 원순(Pucker) 최대: {kinematics_summary.get('pucker_max', 0):.2f}, 평순(Spread) 최대: {kinematics_summary.get('spread_max', 0):.2f}, 순치(f/v) 최대: {kinematics_summary.get('labiodental_max', 0):.2f}
- 추정 음절 수: {prosody.get('syllable_count', 0)}개, 음절 속도: {prosody.get('syllable_rate_hz', 0):.2f} Hz, 음절 간격 변동계수(CV): {prosody.get('isochrony_cv', 0):.3f}
- 비젬 프레임 비율: {json.dumps(viseme_ratios, ensure_ascii=False)}

[비젬 타임라인]
{timeline_str}

[사용자 추가 정보]
- 언어 힌트: {hint_lang_desc}
- 상황/주제 힌트: {ctx_desc}

[응답 규칙]
- 반드시 지정된 JSON 스키마만 출력하세요.
- language_code는 ISO 639-1 소문자(예: ko, en, ja, zh, es)로 작성하세요.
- 무음 입모양 추정 특성상 과신하지 말고, 입모양이 불분명하거나 동형입모양이 많으면 현실적인 confidence(0.25~0.88)를 부여하고 notes에 한계와 근거를 솔직히 명시하세요."""


def _invoke_model(
    client: genai.Client,
    model_name: str,
    silent_mp4_path: Path,
    contact_sheet_b64: str,
    prompt_text: str,
    use_processing_opts: bool = True,
) -> dict[str, Any]:
    size_bytes = silent_mp4_path.stat().st_size
    if size_bytes <= 14 * 1024 * 1024:
        b64_video = base64.b64encode(silent_mp4_path.read_bytes()).decode("ascii")
        video_block: dict[str, Any] = {
            "type": "video",
            "data": b64_video,
            "mime_type": "video/mp4",
            "resolution": "high",
        }
    else:
        uploaded = client.files.upload(file=str(silent_mp4_path))
        video_block = {
            "type": "video",
            "uri": uploaded.uri,
            "mime_type": uploaded.mime_type or "video/mp4",
            "resolution": "high",
        }

    if use_processing_opts:
        video_block["processing"] = {
            "type": "static",
            "fps": 10,
            "content_layers": ["frames"],
        }

    inputs: list[dict[str, Any]] = [video_block]
    if contact_sheet_b64:
        inputs.append({
            "type": "image",
            "data": contact_sheet_b64,
            "mime_type": "image/jpeg",
        })
    inputs.append({"type": "text", "text": prompt_text})

    interaction = client.interactions.create(
        model=model_name,
        input=inputs,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": LIP_READ_SCHEMA,
        },
        store=False,
    )
    raw = (interaction.output_text or "").strip()
    if not raw:
        raise RuntimeError(f"{model_name} 응답이 비어 있습니다.")
    return json.loads(raw)


def analyze_with_gemini(
    api_key: str,
    preferred_model: str,
    silent_mp4_path: Path,
    contact_sheet_b64: str,
    kinematics_summary: dict[str, Any],
    prosody: dict[str, Any],
    viseme_ratios: dict[str, float],
    viseme_segments: list[dict[str, Any]],
    language_hint: str = "auto",
    context_hint: str = "",
) -> dict[str, Any]:
    """Run silent visual speech recognition using Gemini 4 Interactions API.

    Tries preferred_model first (default gemini-4-neon), retries without custom
    `processing` dict if rejected, and falls back to `gemini-helium` if needed.
    """
    model_order = [preferred_model] if preferred_model in SUPPORTED_MODELS else ["gemini-4-neon"]
    if "gemini-helium" not in model_order:
        model_order.append("gemini-helium")

    prompt = _build_prompt(
        kinematics_summary=kinematics_summary,
        prosody=prosody,
        viseme_ratios=viseme_ratios,
        viseme_segments=viseme_segments,
        language_hint=language_hint,
        context_hint=context_hint,
    )
    client = genai.Client(api_key=api_key, http_options={"timeout": 90_000})

    last_error: Exception | None = None
    for model_name in model_order:
        for use_proc in (True, False):
            try:
                parsed = _invoke_model(
                    client=client,
                    model_name=model_name,
                    silent_mp4_path=silent_mp4_path,
                    contact_sheet_b64=contact_sheet_b64,
                    prompt_text=prompt,
                    use_processing_opts=use_proc,
                )
                return {"model_used": model_name, "result": parsed}
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                # Retry without processing dict only on likely schema/parameter error
                if use_proc and ("processing" in err_str.lower() or "invalid" in err_str.lower() or "400" in err_str):
                    continue
                break

    raise RuntimeError(f"Gemini 분석 호출 실패: {last_error}")


def merge_gemini_result(local_est: dict[str, Any], gemini_payload: dict[str, Any]) -> dict[str, Any]:
    """Merge Gemini VLM output cleanly into our standardized frontend schema."""
    data = gemini_payload["result"]
    code = (data.get("language_code") or local_est["language_estimation"]["primary_code"]).lower()[:2]
    bcp47 = BCP47_BY_CODE.get(code, local_est["language_estimation"]["bcp47"])

    candidates = []
    for c in data.get("language_candidates") or []:
        c_code = (c.get("code") or "ko").lower()[:2]
        candidates.append({
            "code": c_code,
            "name_ko": c.get("name_ko") or c_code,
            "name_en": c_code.upper(),
            "bcp47": BCP47_BY_CODE.get(c_code, "ko-KR"),
            "probability": round(float(c.get("probability") or 0.0), 4),
        })
    if not candidates:
        candidates = local_est["language_estimation"]["candidates"]

    language_estimation = {
        "primary_code": code,
        "primary_language": data.get("language_name_ko") or local_est["language_estimation"]["primary_language"],
        "primary_language_en": code.upper(),
        "bcp47": bcp47,
        "confidence": round(max(0.0, min(1.0, float(data.get("language_confidence") or 0.6))), 2),
        "candidates": candidates,
        "reasoning": data.get("language_reasoning") or local_est["language_estimation"]["reasoning"],
    }

    alts = []
    for a in data.get("alternatives") or []:
        a_code = (a.get("language_code") or code).lower()[:2]
        alts.append({
            "text": a.get("text") or "",
            "language_code": a_code,
            "language_name_ko": a_code.upper(),
            "translation_ko": a.get("translation_ko") or a.get("text") or "",
            "roman": "",
            "confidence": round(max(0.0, min(1.0, float(a.get("confidence") or 0.35))), 2),
        })

    speech_estimation = {
        "primary_text": data.get("primary_text") or local_est["speech_estimation"]["primary_text"],
        "translation_ko": data.get("translation_ko") or data.get("primary_text") or "",
        "phonetic_reading": data.get("phonetic_reading") or local_est["speech_estimation"]["phonetic_reading"],
        "confidence": round(max(0.0, min(1.0, float(data.get("speech_confidence") or 0.55))), 2),
        "alternatives": alts,
        "notes": data.get("notes") or "",
    }

    # Enrich Gemini aligned segments with matching MediaPipe mouth thumbnails
    base_segs = local_est["viseme_segments"]
    merged_aligned = []
    for idx, seg in enumerate(data.get("aligned_segments") or []):
        start_s = float(seg.get("start_sec") or 0.0)
        end_s = float(seg.get("end_sec") or start_s + 0.3)
        mid_s = (start_s + end_s) * 0.5
        best_mp = min(
            base_segs,
            key=lambda s: abs(((s["start_sec"] + s["end_sec"]) * 0.5) - mid_s),
        ) if base_segs else None
        merged_aligned.append({
            "index": idx,
            "start_sec": round(start_s, 3),
            "end_sec": round(end_s, 3),
            "duration_sec": round(max(0.05, end_s - start_s), 3),
            "viseme": best_mp["viseme"] if best_mp else "DENTAL_ALVEOLAR",
            "label_ko": seg.get("articulatory_note") or (best_mp["label_ko"] if best_mp else "발화 구간"),
            "phonemes_ko": best_mp["phonemes_ko"] if best_mp else "",
            "estimated_token": seg.get("estimated_token") or "",
            "confidence": speech_estimation["confidence"],
            "thumbnail_b64": best_mp["thumbnail_b64"] if best_mp else "",
        })

    if not merged_aligned:
        merged_aligned = local_est["aligned_segments"]

    return {
        "language_estimation": language_estimation,
        "speech_estimation": speech_estimation,
        "aligned_segments": merged_aligned,
        "model_used": gemini_payload["model_used"],
    }
