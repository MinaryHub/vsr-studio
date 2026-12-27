"""Gemini 4 Multimodal Visual Speech Recognition with Chain-of-Phonetics & G2V Reranking."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from google import genai

from backend.g2v_lexicon import (
    anchor_prosody_consistency,
    compile_phrase_g2v,
    soft_posterior_dtw_similarity,
)

SUPPORTED_MODELS: list[str] = ["gemini-4-neon", "gemini-helium", "gemini-4-carbon"]

_ENV_KEY_CACHE: dict[str, Any] = {"checked": False, "key": "", "valid": False, "message": ""}

LIP_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "detected_speech": {"type": "boolean"},
        "observed_syllable_count": {"type": "integer"},
        "visual_phoneme_trace": {"type": "string"},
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
        "observed_syllable_count",
        "visual_phoneme_trace",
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
    local_est: dict[str, Any] | None = None,
) -> str:
    timeline_lines = []
    for seg in viseme_segments[:44]:
        if seg["viseme"] == "SIL":
            continue
        timeline_lines.append(
            f"- {seg['start_sec']:.2f}s~{seg['end_sec']:.2f}s: {seg['viseme']} ({seg['label_ko']}, {seg['phonemes_ko']} / {seg['phonemes_en']}), "
            f"MAR={seg['avg_mar']:.3f}, pucker={seg['avg_pucker']:.2f}, spread={seg.get('avg_spread', 0):.2f}"
        )
    timeline_str = "\n".join(timeline_lines) if timeline_lines else "(활성 발화 세그먼트 없음)"
    hint_lang_desc = language_hint if language_hint != "auto" else "자동 감지(지정 안 됨)"
    ctx_desc = context_hint.strip() if context_hint.strip() else "없음"

    local_hyp_str = "(제공 안 함 — 고정 사전에 없는 자유 발화 가능성을 열어두고 시각 조음 단서로 직접 추론할 것)"
    syllable_draft = ""
    if local_est:
        se = local_est.get("speech_estimation", {})
        syllable_draft = se.get("syllable_draft", "")
        top_dtw = float(se.get("top_dtw_similarity") or 0.0)
        has_custom = bool(se.get("has_custom_candidates"))
        # Anti-anchoring guard: only expose local dictionary hypotheses when kinematic DTW fit is strong
        # or the user explicitly supplied candidate phrases; otherwise avoid biasing VLM toward canned phrases.
        if has_custom or top_dtw >= 0.72:
            hyps = [f"1) {se.get('primary_text', '')} (DTW {top_dtw:.2f})"]
            for idx, alt in enumerate((se.get("alternatives") or [])[:3], start=2):
                hyps.append(f"{idx}) {alt.get('text', '')} (신뢰도 {alt.get('confidence', 0):.2f})")
            local_hyp_str = " / ".join(hyps)

    return f"""당신은 세계 최고 수준의 시각 음성인식(Visual Speech Recognition, 독화술·입모양 판독) 및 조음 음성학 전문가입니다.
제공된 영상은 오디오 트랙이 물리적으로 완전히 제거되고 발화 구간만 정밀 정렬·확대된 24 FPS 입술(Mouth ROI) 무음 영상이며, 함께 첨부된 콘택트 시트는 개구 극대점(모음 핵)·양순 폐쇄 극소점(ㅁ/ㅂ/ㅍ)·원순(오/우)·순치(f/v) 극점을 시간순으로 정렬한 고해상도 입술 이미지입니다.

[2단계 조음 판독 절차 (Chain-of-Phonetics)]
1단계: 먼저 `observed_syllable_count`와 `visual_phoneme_trace`에 영상 속 실제 입술 움직임(양순 폐쇄 횟수·시점, 원순 돌출 시점, 치아 노출 평순 시점, 개구 모음 횟수)을 시간순으로 정확히 기록하세요.
2단계: 1단계의 양순 폐쇄(ㅁ/ㅂ/ㅍ) 위치 및 음절 수와 모순되지 않는 가장 자연스러운 발화 문장을 `primary_text`로 추론하고, 동형입모양(homophene) 대안 후보 최대 5개를 `alternatives`에 다양하게 제시하세요.
- 참고 가설이 제공된 경우 실제 입모양 프레임과 일치할 때만 채택하고, 자유 발화이거나 불일치하면 절대 참고 가설에 얽매이지 말고 실제 입모양·구강 단서와 문맥에 맞는 문장을 직접 복원하세요.
- 모든 설명, 근거, 번역, 주의사항은 반드시 한국어로 작성하세요.

[3D 포즈 보정 입술 동역학 & 구강 픽셀 계측치]
- 영상 길이: {kinematics_summary.get('duration_sec', 0):.2f}초 ({kinematics_summary.get('fps', 24):.1f} FPS)
- 입 벌림(MAR): min={kinematics_summary.get('mar_min', 0):.3f}, max={kinematics_summary.get('mar_max', 0):.3f}, range={kinematics_summary.get('mar_range', 0):.3f}
- 원순(Pucker) 최대: {kinematics_summary.get('pucker_max', 0):.2f}, 3D 입술 돌출(Protrusion) 최대: {kinematics_summary.get('protrusion_max', 0):.2f}
- 평순(Spread) 최대: {kinematics_summary.get('spread_max', 0):.2f}, 순치(f/v) 최대: {kinematics_summary.get('labiodental_max', 0):.2f}
- 상악 치아 노출(Teeth) 최대: {kinematics_summary.get('teeth_max', 0):.2f}, 구강 암부 개방(Cavity) 최대: {kinematics_summary.get('cavity_max', 0):.2f}, 머리 회전(Yaw) 최대: {kinematics_summary.get('head_yaw_max', 0):.2f}
- 검출 음절 핵: {prosody.get('syllable_count', 0)}개, 속도: {prosody.get('syllable_rate_hz', 0):.2f} Hz, 간격 변동계수(CV): {prosody.get('isochrony_cv', 0):.3f}
- 음절별 시각 조음 초안: {syllable_draft or '(없음)'}
- 비젬 비율: {json.dumps(viseme_ratios, ensure_ascii=False)}
- 로컬 Soft-DTW 참고 가설: {local_hyp_str}

[Viterbi 비젬 타임라인]
{timeline_str}

[사용자 추가 정보]
- 언어 힌트: {hint_lang_desc}
- 상황/후보 문장 힌트: {ctx_desc}

[응답 규칙]
- 반드시 지정된 JSON 스키마만 출력하세요.
- language_code는 ISO 639-1 소문자(예: ko, en, ja, zh, es)로 작성하세요."""


def _invoke_model(
    client: genai.Client,
    model_name: str,
    video_path: Path,
    contact_sheet_b64: str,
    prompt_text: str,
    use_processing_opts: bool = True,
    use_high_thinking: bool = True,
) -> dict[str, Any]:
    size_bytes = video_path.stat().st_size
    if size_bytes <= 14 * 1024 * 1024:
        b64_video = base64.b64encode(video_path.read_bytes()).decode("ascii")
        video_block: dict[str, Any] = {
            "type": "video",
            "data": b64_video,
            "mime_type": "video/mp4",
            "resolution": "high",
        }
    else:
        uploaded = client.files.upload(file=str(video_path))
        video_block = {
            "type": "video",
            "uri": uploaded.uri,
            "mime_type": uploaded.mime_type or "video/mp4",
            "resolution": "high",
        }

    if use_processing_opts:
        video_block["processing"] = {
            "type": "static",
            "fps": 24,
            "content_layers": ["frames"],
        }

    inputs: list[dict[str, Any]] = [video_block]
    if contact_sheet_b64:
        inputs.append({
            "type": "image",
            "data": contact_sheet_b64,
            "mime_type": "image/jpeg",
            "resolution": "high",
        })
    inputs.append({"type": "text", "text": prompt_text})

    create_kwargs: dict[str, Any] = {
        "model": model_name,
        "input": inputs,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": LIP_READ_SCHEMA,
        },
        "store": False,
    }
    if use_high_thinking:
        create_kwargs["generation_config"] = {"thinking_level": "high"}

    interaction = client.interactions.create(**create_kwargs)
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
    local_est: dict[str, Any] | None = None,
    mouth_roi_mp4_path: Path | None = None,
) -> dict[str, Any]:
    """Run silent visual speech recognition using Gemini 4 Interactions API.

    Prioritizes the VAD-trimmed 288x204 24-FPS stabilized Mouth-ROI video so 100% of
    visual tokens focus on lip articulation without background/pillarbox waste.
    """
    model_order = [preferred_model] if preferred_model in SUPPORTED_MODELS else ["gemini-4-neon"]
    if "gemini-helium" not in model_order:
        model_order.append("gemini-helium")

    target_video = (
        mouth_roi_mp4_path
        if (mouth_roi_mp4_path is not None and mouth_roi_mp4_path.exists() and mouth_roi_mp4_path.stat().st_size > 512)
        else silent_mp4_path
    )

    prompt = _build_prompt(
        kinematics_summary=kinematics_summary,
        prosody=prosody,
        viseme_ratios=viseme_ratios,
        viseme_segments=viseme_segments,
        language_hint=language_hint,
        context_hint=context_hint,
        local_est=local_est,
    )
    client = genai.Client(api_key=api_key, http_options={"timeout": 90_000})

    last_error: Exception | None = None
    for model_name in model_order:
        for use_proc, use_think in ((True, True), (False, True), (False, False)):
            try:
                parsed = _invoke_model(
                    client=client,
                    model_name=model_name,
                    video_path=target_video,
                    contact_sheet_b64=contact_sheet_b64,
                    prompt_text=prompt,
                    use_processing_opts=use_proc,
                    use_high_thinking=use_think,
                )
                return {"model_used": model_name, "result": parsed}
            except Exception as exc:
                last_error = exc
                err_str = str(exc).lower()
                if (use_proc or use_think) and (
                    "processing" in err_str
                    or "thinking" in err_str
                    or "generation_config" in err_str
                    or "invalid" in err_str
                    or "400" in err_str
                ):
                    continue
                break

    raise RuntimeError(f"Gemini 분석 호출 실패: {last_error}")


def _score_text_against_posteriors(
    text: str,
    lang_code: str,
    local_est: dict[str, Any],
) -> float | None:
    post = local_est.get("active_posteriors")
    anchors = local_est.get("obs_anchors")
    if post is None or getattr(post, "shape", (0,))[0] == 0 or not text.strip():
        return None
    g2v = compile_phrase_g2v(text, lang=lang_code)
    if not g2v["idxs"]:
        return None
    soft_s = soft_posterior_dtw_similarity(post, g2v["idxs"])
    if anchors:
        anc_s = anchor_prosody_consistency(
            obs_syllables=anchors.get("syllables", 1),
            obs_bi_count=anchors.get("bilabial_count", 0),
            obs_ld_present=anchors.get("labiodental_present", False),
            obs_rd_count=anchors.get("round_count", 0),
            entry=g2v,
        )
        return 0.72 * soft_s + 0.28 * anc_s
    return soft_s


def merge_gemini_result(local_est: dict[str, Any], gemini_payload: dict[str, Any]) -> dict[str, Any]:
    """Merge Gemini VLM output with G2V Soft-DTW kinematic verification & reranking."""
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
        "confidence": round(max(0.0, min(1.0, float(data.get("language_confidence") or 0.65))), 2),
        "candidates": candidates,
        "reasoning": data.get("language_reasoning") or local_est["language_estimation"]["reasoning"],
    }

    # Build unified candidate list from Gemini primary + alternatives and verify with G2V Soft-DTW
    raw_pool: list[dict[str, Any]] = []
    p_text = (data.get("primary_text") or "").strip()
    if p_text:
        raw_pool.append({
            "text": p_text,
            "language_code": code,
            "translation_ko": data.get("translation_ko") or p_text,
            "vlm_conf": max(0.0, min(1.0, float(data.get("speech_confidence") or 0.6))),
            "is_primary": True,
        })

    for a in data.get("alternatives") or []:
        a_text = (a.get("text") or "").strip()
        if not a_text or any(x["text"] == a_text for x in raw_pool):
            continue
        a_code = (a.get("language_code") or code).lower()[:2]
        raw_pool.append({
            "text": a_text,
            "language_code": a_code,
            "translation_ko": a.get("translation_ko") or a_text,
            "vlm_conf": max(0.0, min(1.0, float(a.get("confidence") or 0.4))),
            "is_primary": False,
        })

    for item in raw_pool:
        kin_fit = _score_text_against_posteriors(item["text"], item["language_code"], local_est)
        if kin_fit is not None:
            # Blend 68% Gemini VLM confidence + 32% measured 3D lip-kinematic alignment
            item["final_conf"] = 0.68 * item["vlm_conf"] + 0.32 * kin_fit + (0.04 if item["is_primary"] else 0.0)
        else:
            item["final_conf"] = item["vlm_conf"]

    raw_pool.sort(key=lambda x: x["final_conf"], reverse=True)
    if raw_pool:
        top = raw_pool[0]
        primary_out = top["text"]
        trans_out = top["translation_ko"]
        conf_out = round(max(0.20, min(0.96, top["final_conf"])), 2)
        alts = [
            {
                "text": r["text"],
                "language_code": r["language_code"],
                "language_name_ko": r["language_code"].upper(),
                "translation_ko": r["translation_ko"],
                "roman": "",
                "confidence": round(max(0.15, min(0.92, r["final_conf"])), 2),
            }
            for r in raw_pool[1:5]
        ]
    else:
        primary_out = local_est["speech_estimation"]["primary_text"]
        trans_out = local_est["speech_estimation"]["translation_ko"]
        conf_out = local_est["speech_estimation"]["confidence"]
        alts = local_est["speech_estimation"]["alternatives"]

    trace_note = (data.get("visual_phoneme_trace") or "").strip()
    speech_estimation = {
        "primary_text": primary_out,
        "translation_ko": trans_out,
        "phonetic_reading": data.get("phonetic_reading") or local_est["speech_estimation"]["phonetic_reading"],
        "syllable_draft": trace_note or local_est["speech_estimation"].get("syllable_draft", ""),
        "confidence": conf_out,
        "alternatives": alts,
        "notes": data.get("notes") or "",
    }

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
