"""9-State Viterbi HMM viseme decoder, bigram phonotactics, and Soft-DTW estimator."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from backend.g2v_lexicon import (
    ACTIVE_VISEMES,
    COMPILED_LEXICON,
    anchor_prosody_consistency,
    discrete_nw_similarity,
    parse_custom_candidates,
    reconstruct_syllable_draft,
    score_domain_hint_bonus,
    soft_posterior_dtw_similarity,
)
from backend.lip_tracker import encode_roi_thumbnail

ALL_STATES: tuple[str, ...] = ("SIL",) + ACTIVE_VISEMES
STATE_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(ALL_STATES)}

VISEME_META: dict[str, dict[str, str]] = {
    "SIL": {
        "label_ko": "휴지/무발화",
        "short_ko": "휴지",
        "phonemes_ko": "-",
        "phonemes_en": "sil",
        "syllable_ko": "",
        "syllable_ipa": "",
        "color": "#64748B",
    },
    "BILABIAL": {
        "label_ko": "양순 폐쇄음",
        "short_ko": "양순음",
        "phonemes_ko": "ㅁ / ㅂ / ㅍ",
        "phonemes_en": "p / b / m",
        "syllable_ko": "ㅁ/ㅂ",
        "syllable_ipa": "m/b/p",
        "color": "#B45309",
    },
    "LABIODENTAL": {
        "label_ko": "순치 마찰음",
        "short_ko": "순치음",
        "phonemes_ko": "(외래) f / v",
        "phonemes_en": "f / v",
        "syllable_ko": "ㅍ/ㅂ(f/v)",
        "syllable_ipa": "f/v",
        "color": "#BE123C",
    },
    "ROUND_VOWEL": {
        "label_ko": "원순 모음",
        "short_ko": "원순 모음",
        "phonemes_ko": "오 / 우 / 워",
        "phonemes_en": "o / u / w",
        "syllable_ko": "오/우",
        "syllable_ipa": "o/u",
        "color": "#0F6A73",
    },
    "OPEN_VOWEL": {
        "label_ko": "개구 저·중모음",
        "short_ko": "개구 모음",
        "phonemes_ko": "아 / 어 / 애",
        "phonemes_en": "ɑ / ʌ / æ",
        "syllable_ko": "아/어",
        "syllable_ipa": "a/ʌ",
        "color": "#D97706",
    },
    "SPREAD_VOWEL": {
        "label_ko": "평순 전설모음",
        "short_ko": "평순 모음",
        "phonemes_ko": "이 / 에",
        "phonemes_en": "i / e",
        "syllable_ko": "이/에",
        "syllable_ipa": "i/e",
        "color": "#0284C7",
    },
    "CLOSE_UNROUNDED": {
        "label_ko": "평순 고모음",
        "short_ko": "평순 고모음",
        "phonemes_ko": "으",
        "phonemes_en": "ɯ / ɨ",
        "syllable_ko": "으",
        "syllable_ipa": "ɯ",
        "color": "#4F46E5",
    },
    "PALATAL_ROUND": {
        "label_ko": "경구개 원순음",
        "short_ko": "경구개음",
        "phonemes_ko": "쉬 / 추 / 쥬",
        "phonemes_en": "ʃ / tʃ / dʒ / r",
        "syllable_ko": "쉬/추",
        "syllable_ipa": "ʃ/tʃ",
        "color": "#7C3AED",
    },
    "DENTAL_ALVEOLAR": {
        "label_ko": "치조·설단음",
        "short_ko": "치조음",
        "phonemes_ko": "ㄴ / ㄷ / ㅅ / ㅈ / ㄹ",
        "phonemes_en": "t / d / s / z / n / l",
        "syllable_ko": "ㄴ/ㅅ/ㄷ",
        "syllable_ipa": "n/s/t",
        "color": "#059669",
    },
}

LANG_META: dict[str, dict[str, str]] = {
    "ko": {"name_ko": "한국어", "name_en": "Korean", "bcp47": "ko-KR", "flag": "KR"},
    "en": {"name_ko": "영어", "name_en": "English", "bcp47": "en-US", "flag": "US"},
    "ja": {"name_ko": "일본어", "name_en": "Japanese", "bcp47": "ja-JP", "flag": "JP"},
    "zh": {"name_ko": "중국어", "name_en": "Chinese", "bcp47": "zh-CN", "flag": "CN"},
    "es": {"name_ko": "스페인어", "name_en": "Spanish", "bcp47": "es-ES", "flag": "ES"},
}


def _build_transition_log_matrix() -> np.ndarray:
    """Build 9x9 HMM log-transition bonus matrix regularizing single-frame flicker."""
    n = len(ALL_STATES)
    trans = np.full((n, n), -0.55, dtype=np.float32)
    for i, st in enumerate(ALL_STATES):
        if st == "SIL":
            trans[i, i] = 0.42
        elif st in ("BILABIAL", "LABIODENTAL"):
            # Stops/fricatives are naturally brief (2-5 frames) and transition cleanly into vowels
            trans[i, i] = 0.22
        elif st == "DENTAL_ALVEOLAR":
            trans[i, i] = 0.25
        else:
            # Vowel nuclei sustain smoothly across frames
            trans[i, i] = 0.46

    # Encourage natural CV and VC transitions without over-penalizing stops
    vowels = ("ROUND_VOWEL", "OPEN_VOWEL", "SPREAD_VOWEL", "CLOSE_UNROUNDED", "PALATAL_ROUND")
    consonants = ("BILABIAL", "LABIODENTAL", "DENTAL_ALVEOLAR")
    for c in consonants:
        ci = STATE_TO_IDX[c]
        for v in vowels:
            vi = STATE_TO_IDX[v]
            trans[ci, vi] = -0.18
            trans[vi, ci] = -0.22
    return trans


TRANS_LOG_MAT = _build_transition_log_matrix()


def _decode_viterbi_and_posteriors(frames: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Compute 9-class frame log-emissions, 8D active posteriors, and globally optimal Viterbi path."""
    n = len(frames)
    num_states = len(ALL_STATES)
    if n == 0:
        return [], np.zeros((0, len(ACTIVE_VISEMES)), dtype=np.float32)

    detected = [f for f in frames if f["detected"]]
    if not detected:
        return ["SIL"] * n, np.zeros((n, len(ACTIVE_VISEMES)), dtype=np.float32)

    mars = np.array([f["mar"] for f in detected], dtype=np.float32)
    spreads = np.array([f.get("spread_score", 0.0) for f in detected], dtype=np.float32)
    p15 = float(np.percentile(mars, 15))
    p85 = float(np.percentile(mars, 85))
    mar_max = float(np.max(mars))
    mar_span = max(mar_max - p15, 0.05)
    spread_ref = max(0.40, float(np.percentile(spreads, 90)))

    open_thresh = max(0.135, p15 + 0.48 * mar_span)
    spread_min_mar = max(0.048, p15 + 0.12 * mar_span)
    sil_mar = min(0.054, p15 + 0.09 * mar_span)

    # Visual Voice Activity Detection (VAD): find definite vocalic opening anchors so pre/post-speech
    # idle periods (e.g. waiting with closed lips before/after speaking) are cleanly trimmed to SIL.
    fps_vad = 24.0
    if n >= 2 and frames[1]["t"] > frames[0]["t"]:
        fps_vad = 1.0 / (frames[1]["t"] - frames[0]["t"])
    vad_pad_frames = max(5, int(round(0.32 * fps_vad)))
    vocalic_thresh = max(0.072, p15 + 0.22 * mar_span)
    vocalic_idxs = [
        idx
        for idx, f in enumerate(frames)
        if f["detected"]
        and (
            float(f["mar"]) >= vocalic_thresh
            or float(f.get("cavity_score", 0.0)) >= 0.10
            or (float(f.get("teeth_score", 0.0)) >= 0.14 and float(f["mar"]) >= sil_mar + 0.015)
        )
    ]
    vad_first = max(0, vocalic_idxs[0] - vad_pad_frames) if vocalic_idxs else n
    vad_last = min(n - 1, vocalic_idxs[-1] + vad_pad_frames) if vocalic_idxs else -1

    emissions = np.full((n, num_states), -4.0, dtype=np.float32)
    active_posteriors = np.zeros((n, len(ACTIVE_VISEMES)), dtype=np.float32)

    for i, f in enumerate(frames):
        if not f["detected"]:
            emissions[i, 0] = 3.0
            continue

        mar = float(f["mar"])
        pucker = float(f.get("pucker_score", 0.0))
        spread = float(f.get("spread_score", 0.0))
        spread_rel = min(1.0, spread / spread_ref)
        prot = float(f.get("protrusion_score", 0.0))
        bilabial = float(f.get("bilabial_score", 0.0))
        labiodental = float(f.get("labiodental_score", 0.0))
        teeth = float(f.get("teeth_score", 0.0))
        cavity = float(f.get("cavity_score", 0.0))
        jaw = float(f.get("jaw_open", 0.0))
        vel = float(f.get("velocity", 0.0))

        outside_vad = (i < vad_first) or (i > vad_last)
        if outside_vad and mar <= sil_mar + 0.020 and cavity < 0.05:
            emissions[i, 0] = 3.6
            continue

        prev_mar = float(frames[i - 1]["mar"]) if i > 0 and frames[i - 1]["detected"] else mar
        next_mar = float(frames[i + 1]["mar"]) if i + 1 < n and frames[i + 1]["detected"] else mar
        left_max = max(
            (float(frames[k]["mar"]) for k in range(max(0, i - 8), i) if frames[k]["detected"]),
            default=mar,
        )
        right_max = max(
            (float(frames[k]["mar"]) for k in range(i + 1, min(n, i + 9)) if frames[k]["detected"]),
            default=mar,
        )
        left_open = left_max > sil_mar + 0.038
        right_open = right_max > sil_mar + 0.038
        flanked_both = left_open and right_open
        flanked_any = left_open or right_open
        local_valley = (mar <= prev_mar + 0.004) and (mar <= next_mar + 0.004) and flanked_both

        # 0: SIL (pre/post-utterance rest and long inter-phrase pauses — sealed mouth cannot be a vowel)
        s_sil = 0.0
        if mar <= sil_mar + 0.008 and cavity < 0.035 and not flanked_both and bilabial < 0.58:
            s_sil = 2.95 + max(0.0, sil_mar - mar) * 10.0
        elif mar <= sil_mar and vel < 0.08 and not flanked_any and bilabial < 0.58:
            s_sil = 2.5
        else:
            s_sil = -1.3 - mar * 6.0 - vel * 2.4

        # 1: BILABIAL (/p, b, m/ — intervocalic lip seal or strongly compressed onset/coda)
        s_bi = -1.6
        if mar < 0.048 and ((flanked_both and bilabial >= 0.38 and spread < 0.09) or (flanked_any and bilabial >= 0.58)):
            s_bi = 1.35 + bilabial * 2.65 + (0.55 if local_valley else 0.0) - cavity * 2.2 - teeth * 1.6 - spread * 2.0
        elif mar < 0.072 and local_valley and bilabial >= 0.40 and cavity < 0.08 and spread < 0.09:
            s_bi = 1.15 + bilabial * 2.0

        # 2: LABIODENTAL (/f, v/ — lower lip tucked under upper incisors)
        s_ld = -1.8
        if 0.022 <= mar <= 0.185 and pucker < 0.38:
            s_ld = -0.5 + labiodental * 3.8 + teeth * 0.85

        # 3: ROUND_VOWEL (/o, u, w/ — lip rounding + horizontal contraction + oral aperture)
        round_drive = pucker * 0.82 + prot * 0.26
        s_rd = (
            -0.85
            + round_drive * 4.15
            + min(mar / max(open_thresh, 0.14), 1.1) * 0.82
            + cavity * 0.45
            + (0.55 if pucker >= 0.45 else 0.0)
            - spread * 1.45
        )
        if mar < 0.042 and cavity < 0.025:
            s_rd -= 2.3

        # 4: OPEN_VOWEL (/a, eo, ae/ — wide unrounded, unspread vertical opening + dark oral cavity)
        open_ratio = mar / max(open_thresh, 0.13)
        s_op = (
            -0.95
            + min(open_ratio, 1.45) * 2.15
            + jaw * 0.95
            + cavity * 0.85
            - pucker * 2.65
            - spread * 1.85
        )
        if mar < 0.042 and cavity < 0.025:
            s_op -= 2.0

        # 5: SPREAD_VOWEL (/i, e/ — retracted/uncontracted lip corners + upper teeth exposure + moderate slit)
        in_sp_mar = 1.0 if (spread_min_mar * 0.80 <= mar <= max(0.25, p85 * 0.92)) else 0.40
        s_sp = -0.68 + (spread * 2.45 + spread_rel * 1.35 + teeth * 0.95) * in_sp_mar - pucker * 1.85
        if mar < 0.040:
            s_sp -= 1.8

        # 6: CLOSE_UNROUNDED (/eu/ — narrow unrounded horizontal slit, including medial Korean '스/즈/츠')
        s_cu = -1.35
        if 0.036 <= mar <= 0.096 and pucker < 0.22 and spread < 0.28:
            unrounded_flat = 1.0 - abs(spread - 0.14) * 1.8
            s_cu = 0.72 + max(0.0, unrounded_flat) * 1.15 + teeth * 0.25 - cavity * 0.50
        elif 0.006 <= mar < 0.036 and flanked_both and pucker < 0.18 and 0.07 <= spread <= 0.28:
            s_cu = 1.65 + spread * 2.0

        # 7: PALATAL_ROUND (/sh, ch, j/ — narrow teeth-approximated trumpet aperture, distinct from open /o, u/)
        s_pr = -1.55
        if 0.035 <= mar <= 0.145 and 0.26 <= pucker <= 0.58 and teeth >= 0.22:
            s_pr = 0.15 + pucker * 1.85 + prot * 0.80 + teeth * 0.95 + spread * 0.35

        # 8: DENTAL_ALVEOLAR (/n, d, t, s, z, l/ — narrow neutral transition or sibilant teeth slit)
        s_da = -0.80
        if mar > sil_mar + 0.008 or vel >= 0.09 or teeth >= 0.25 or (flanked_both and cavity >= 0.10):
            narrow_pref = 1.0 - min(abs(mar - 0.095) / 0.135, 1.0)
            s_da = 0.48 + narrow_pref * 1.05 + teeth * 0.85 + vel * 0.50 - pucker * 1.15 - spread * 0.65

        scores = np.array([s_sil, s_bi, s_ld, s_rd, s_op, s_sp, s_cu, s_pr, s_da], dtype=np.float32)
        emissions[i] = scores

        # Compute temperature-scaled softmax posterior over the 8 ACTIVE viseme classes
        act_logits = scores[1:] * 1.65
        act_logits -= float(np.max(act_logits))
        exp_v = np.exp(act_logits)
        active_posteriors[i] = exp_v / max(float(np.sum(exp_v)), 1e-6)

    # Viterbi dynamic programming
    dp = np.zeros((n, num_states), dtype=np.float32)
    backptr = np.zeros((n, num_states), dtype=np.int32)
    dp[0] = emissions[0]

    for t in range(1, n):
        # scores_mat[prev, next] = dp[t-1, prev] + TRANS_LOG_MAT[prev, next]
        cand = dp[t - 1][:, None] + TRANS_LOG_MAT
        best_prev = np.argmax(cand, axis=0)
        backptr[t] = best_prev
        dp[t] = cand[best_prev, np.arange(num_states)] + emissions[t]

    path_idxs = [0] * n
    path_idxs[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        path_idxs[t - 1] = int(backptr[t, path_idxs[t]])

    decoded = [ALL_STATES[idx] for idx in path_idxs]

    # Resolve mid-utterance low-aperture intervals (< 0.75s between active speech) into
    # BILABIAL stops (/p, b, m/), CLOSE_UNROUNDED slits (/ɯ/, e.g. Korean '습/스'), or DENTAL_ALVEOLAR
    fps_est = 24.0
    if n >= 2 and frames[1]["t"] > frames[0]["t"]:
        fps_est = 1.0 / (frames[1]["t"] - frames[0]["t"])
    max_medial_closure_frames = max(6, int(round(0.75 * fps_est)))

    i = 0
    while i < n:
        if decoded[i] == "SIL":
            j = i
            while j < n and decoded[j] == "SIL":
                j += 1
            if i > 0 and j < n and (j - i) <= max_medial_closure_frames:
                for k in range(i, j):
                    fk = frames[k]
                    m_k = float(fk.get("mar", 0.0))
                    sp_k = float(fk.get("spread_score", 0.0))
                    pk_k = float(fk.get("pucker_score", 0.0))
                    bi_k = float(fk.get("bilabial_score", 0.0))
                    cav_k = float(fk.get("cavity_score", 0.0))
                    if sp_k >= 0.075 and pk_k < 0.22 and m_k < 0.08:
                        decoded[k] = "CLOSE_UNROUNDED"
                    elif m_k < 0.028 and cav_k < 0.06 and sp_k < 0.075 and bi_k >= 0.34:
                        decoded[k] = "BILABIAL"
                    else:
                        decoded[k] = "DENTAL_ALVEOLAR"
            i = j
        else:
            i += 1

    return decoded, active_posteriors


def _detect_syllable_peaks(frames: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Find vocalic aperture peaks in smoothed MAR + jaw + cavity envelope."""
    n = len(frames)
    if n < 3:
        return {
            "syllable_count": 0,
            "syllable_rate_hz": 0.0,
            "isochrony_cv": 0.0,
            "active_speech_sec": 0.0,
            "peak_times": [],
            "peak_indices": [],
        }

    dt = max(frames[1]["t"] - frames[0]["t"], 1e-3)
    env = np.array(
        [
            (f["mar"] + 0.32 * f.get("jaw_open", 0.0) + 0.12 * f.get("cavity_score", 0.0))
            if f["detected"]
            else 0.0
            for f in frames
        ],
        dtype=np.float32,
    )
    kernel = np.array([0.22, 0.56, 0.22], dtype=np.float32)
    smooth_env = np.convolve(env, kernel, mode="same")

    active_mask = np.array([lbl != "SIL" for lbl in labels], dtype=bool)
    active_speech_sec = float(np.sum(active_mask) * dt)
    if active_speech_sec <= 0.05:
        return {
            "syllable_count": 0,
            "syllable_rate_hz": 0.0,
            "isochrony_cv": 0.0,
            "active_speech_sec": 0.0,
            "peak_times": [],
            "peak_indices": [],
        }

    active_vals = smooth_env[active_mask]
    baseline = float(np.percentile(active_vals, 22))
    peak_floor = max(0.065, baseline + max(0.032, (float(np.max(active_vals)) - baseline) * 0.20))
    min_gap_frames = max(2, int(round(0.135 / dt)))

    peak_idxs: list[int] = []
    for i in range(1, n - 1):
        if not active_mask[i]:
            continue
        if smooth_env[i] >= smooth_env[i - 1] and smooth_env[i] >= smooth_env[i + 1] and smooth_env[i] >= peak_floor:
            if not peak_idxs or (i - peak_idxs[-1]) >= min_gap_frames:
                peak_idxs.append(i)
            elif smooth_env[i] > smooth_env[peak_idxs[-1]]:
                peak_idxs[-1] = i

    peak_times = [round(frames[i]["t"], 3) for i in peak_idxs]
    syllable_count = len(peak_idxs)
    rate_hz = syllable_count / max(active_speech_sec, 0.3)

    if len(peak_times) >= 3:
        intervals = np.diff(peak_times)
        cv = float(np.std(intervals) / max(np.mean(intervals), 1e-3))
    else:
        cv = 0.28

    return {
        "syllable_count": syllable_count,
        "syllable_rate_hz": round(rate_hz, 2),
        "isochrony_cv": round(cv, 3),
        "active_speech_sec": round(active_speech_sec, 3),
        "peak_times": peak_times,
        "peak_indices": peak_idxs,
    }


def _reconstruct_phonetic_string(segments: list[dict[str, Any]]) -> str:
    """Build a direct visual-phonetic reading from active viseme segments."""
    tokens_ko: list[str] = []
    for seg in segments:
        v = seg["viseme"]
        if v == "SIL":
            continue
        tokens_ko.append(VISEME_META[v]["syllable_ko"])
    return " · ".join(tokens_ko) if tokens_ko else "(명확한 발화 움직임 없음)"


def _align_phrase_to_segments(text: str, active_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align estimated utterance words across active viseme segments weighted by duration."""
    if not active_segments:
        return []
    words = [w for w in text.replace(",", " ").replace("?", " ").replace(".", " ").split() if w.strip()]
    if not words:
        words = [text]

    total_dur = sum(max(s["duration_sec"], 0.04) for s in active_segments) or 1.0
    word_count = len(words)
    cum_dur = 0.0
    aligned: list[dict[str, Any]] = []

    for idx, seg in enumerate(active_segments):
        mid_ratio = (cum_dur + max(seg["duration_sec"], 0.04) * 0.5) / total_dur
        cum_dur += max(seg["duration_sec"], 0.04)
        word_idx = min(word_count - 1, int(mid_ratio * word_count))
        aligned.append({
            "index": idx,
            "start_sec": seg["start_sec"],
            "end_sec": seg["end_sec"],
            "duration_sec": seg["duration_sec"],
            "viseme": seg["viseme"],
            "label_ko": seg["label_ko"],
            "phonemes_ko": seg["phonemes_ko"],
            "estimated_token": words[word_idx],
            "confidence": seg["confidence"],
            "thumbnail_b64": seg["thumbnail_b64"],
        })
    return aligned


def _softmax_dict(scores: dict[str, float]) -> dict[str, float]:
    max_s = max(scores.values())
    exps = {k: math.exp(v - max_s) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 4) for k, v in exps.items()}


def analyze_visemes_and_estimate(
    frames: list[dict[str, Any]],
    summary: dict[str, Any],
    roi_buffers: dict[int, np.ndarray],
    language_hint: str = "auto",
    context_hint: str = "",
) -> dict[str, Any]:
    """Run 9-state Viterbi viseme decoding, bigram phonotactics, and Soft-DTW estimation."""
    labels, active_posteriors = _decode_viterbi_and_posteriors(frames)
    for f, lbl in zip(frames, labels):
        f["viseme"] = lbl

    segments: list[dict[str, Any]] = []
    n = len(frames)
    dt = (frames[1]["t"] - frames[0]["t"]) if n >= 2 else (1.0 / max(summary.get("fps", 24.0), 1.0))

    i = 0
    seg_idx = 0
    while i < n:
        lbl = labels[i]
        j = i
        while j < n and labels[j] == lbl:
            j += 1
        chunk = frames[i:j]
        start_sec = round(chunk[0]["t"], 3)
        end_sec = round(chunk[-1]["t"] + dt, 3)
        duration_sec = round(max(end_sec - start_sec, dt), 3)
        mid_frame = chunk[len(chunk) // 2]["frame_idx"]
        avg_mar = float(np.mean([c["mar"] for c in chunk]))
        avg_pucker = float(np.mean([c["pucker_score"] for c in chunk]))
        avg_spread = float(np.mean([c["spread_score"] for c in chunk]))

        conf = 0.58
        if lbl != "SIL":
            act_idx = STATE_TO_IDX[lbl] - 1
            mean_post = float(np.mean(active_posteriors[i:j, act_idx])) if act_idx >= 0 else 0.45
            conf = min(
                0.95,
                0.48 + mean_post * 0.34 + min(duration_sec, 0.35) * 0.25 + min(summary.get("detected_ratio", 0.5), 1.0) * 0.12,
            )

        meta = VISEME_META[lbl]
        segments.append({
            "index": seg_idx,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": duration_sec,
            "viseme": lbl,
            "label_ko": meta["label_ko"],
            "short_ko": meta["short_ko"],
            "phonemes_ko": meta["phonemes_ko"],
            "phonemes_en": meta["phonemes_en"],
            "color": meta["color"],
            "avg_mar": round(avg_mar, 4),
            "avg_pucker": round(avg_pucker, 4),
            "avg_spread": round(avg_spread, 4),
            "confidence": round(conf, 2),
            "thumbnail_b64": encode_roi_thumbnail(roi_buffers, mid_frame),
        })
        seg_idx += 1
        i = j

    prosody = _detect_syllable_peaks(frames, labels)
    peak_indices = prosody.pop("peak_indices", [])
    syllable_draft = reconstruct_syllable_draft(frames, peak_indices)

    active_segments = [s for s in segments if s["viseme"] != "SIL"]
    dtw_seq: list[str] = []
    for s in active_segments:
        v = s["viseme"]
        if v in ("DENTAL_ALVEOLAR", "CLOSE_UNROUNDED") and s["duration_sec"] < 0.065:
            continue
        if dtw_seq and dtw_seq[-1] == v:
            continue
        dtw_seq.append(v)
    obs_seq = dtw_seq if dtw_seq else [s["viseme"] for s in active_segments]

    active_frame_indices = [idx for idx, lbl in enumerate(labels) if lbl != "SIL"]
    obs_active_post = (
        active_posteriors[active_frame_indices]
        if active_frame_indices
        else np.zeros((0, len(ACTIVE_VISEMES)), dtype=np.float32)
    )

    total_active_frames = max(len(active_frame_indices), 1)
    viseme_counts = Counter(labels[idx] for idx in active_frame_indices)
    viseme_ratios = {k: round(viseme_counts.get(k, 0) / total_active_frames, 4) for k in VISEME_META if k != "SIL"}

    # Extract anchor counts & phonotactic bigrams from deduplicated observed sequence
    obs_bi_count = sum(1 for v in obs_seq if v == "BILABIAL")
    obs_rd_count = sum(1 for v in obs_seq if v in ("ROUND_VOWEL", "PALATAL_ROUND"))
    ld_ratio = viseme_ratios.get("LABIODENTAL", 0.0)
    rd_ratio = viseme_ratios.get("ROUND_VOWEL", 0.0)
    cu_ratio = viseme_ratios.get("CLOSE_UNROUNDED", 0.0)
    op_ratio = viseme_ratios.get("OPEN_VOWEL", 0.0)
    sp_ratio = viseme_ratios.get("SPREAD_VOWEL", 0.0)
    bi_ratio = viseme_ratios.get("BILABIAL", 0.0)
    pr_ratio = viseme_ratios.get("PALATAL_ROUND", 0.0)

    spread_max = float(summary.get("spread_max", 0.0))
    pucker_max = float(summary.get("pucker_max", 0.0))
    teeth_max = float(summary.get("teeth_max", 0.0))
    cavity_max = float(summary.get("cavity_max", 0.0))
    obs_ld_present = ld_ratio >= 0.045 or float(summary.get("labiodental_max", 0.0)) >= 0.50
    cv = prosody["isochrony_cv"]

    bigrams = Counter(zip(obs_seq, obs_seq[1:])) if len(obs_seq) >= 2 else Counter()
    ko_ending_bigrams = (
        bigrams[("BILABIAL", "CLOSE_UNROUNDED")]
        + bigrams[("CLOSE_UNROUNDED", "BILABIAL")]
        + bigrams[("BILABIAL", "SPREAD_VOWEL")]
    )

    logits: dict[str, float] = {
        "ko": 0.88,
        "en": 0.85,
        "ja": 0.50,
        "zh": 0.45,
        "es": 0.40,
    }
    tagged_reasons: list[tuple[str, str]] = []

    if obs_ld_present:
        logits["en"] += 1.50
        logits["es"] += 0.65
        logits["zh"] += 0.55
        logits["ko"] -= 0.75
        logits["ja"] -= 0.85
        tagged_reasons.append(("en", f"순치 마찰음(f/v) 조음 패턴(비율 {ld_ratio*100:.1f}%)이 뚜렷해 영어·스페인어·중국어 가능성이 높습니다."))
    else:
        logits["ko"] += 0.35
        logits["ja"] += 0.25
        tagged_reasons.append(("ko", "뚜렷한 순치 마찰음(f/v)이 관찰되지 않아 한국어·일본어 등 비순치 언어권과 부합합니다."))

    if cu_ratio >= 0.095 or ko_ending_bigrams >= 2:
        logits["ko"] += 0.85
        logits["ja"] += 0.28
        tagged_reasons.append((
            "ko",
            f"평순 고모음('으' 계열 {cu_ratio*100:.1f}%) 및 양순-평순 연쇄(-습니/-합니 계열) 조음 전이가 포착되었습니다.",
        ))

    if cv <= 0.34 and prosody["syllable_count"] >= 3:
        logits["ko"] += 0.65
        logits["ja"] += 0.52
        logits["es"] += 0.30
        tagged_reasons.append(("ko", f"음절 간격 변동계수(CV={cv:.2f})가 균일해 음절박자 언어(한국어·일본어 등) 운율에 가깝습니다."))
    elif cv >= 0.36 and prosody["syllable_count"] >= 3:
        logits["en"] += 0.92
        tagged_reasons.append(("en", f"음절 간격 변동계수(CV={cv:.2f})가 높아 강세박자 언어(영어 등)의 운율 특성을 보입니다."))

    if (sp_ratio >= 0.22 and spread_max >= 0.72 and pucker_max >= 0.82) or (teeth_max >= 0.45 and spread_max >= 0.70):
        logits["en"] += 1.05
        tagged_reasons.append((
            "en",
            f"강한 평순 펼침(Spread 최대 {spread_max:.2f})·상악 치아 노출({teeth_max*100:.0f}%)과 원순 오므림({pucker_max:.2f}) 대비가 뚜렷합니다.",
        ))
    elif rd_ratio >= 0.14 and sp_ratio >= 0.12:
        logits["ko"] += 0.30
        logits["zh"] += 0.25
        tagged_reasons.append(("any", f"원순 모음({rd_ratio*100:.1f}%)과 평순 모음({sp_ratio*100:.1f}%)의 교차 전환이 활발합니다."))

    if bi_ratio >= 0.13:
        logits["ko"] += 0.48
        logits["en"] += 0.12
        tagged_reasons.append(("any", f"양순 폐쇄음(ㅁ/ㅂ/ㅍ · p/b/m) 접촉 구간({bi_ratio*100:.1f}%, {obs_bi_count}회)이 명확히 관측됩니다."))

    if pr_ratio >= 0.04:
        logits["en"] += 0.28
        logits["zh"] += 0.32

    if op_ratio >= 0.30:
        logits["es"] += 0.20
        if spread_max < 0.72:
            logits["ko"] += 0.25

    # Score candidate utterances (built-in G2V lexicon + optional user custom candidates)
    custom_entries = parse_custom_candidates(context_hint, default_lang=language_hint)
    candidate_pool = custom_entries + COMPILED_LEXICON

    lex_matches: list[dict[str, Any]] = []
    if obs_seq and obs_active_post.shape[0] > 0:
        for entry in candidate_pool:
            soft_sim = soft_posterior_dtw_similarity(obs_active_post, entry["idxs"])
            nw_sim = discrete_nw_similarity(obs_seq, entry["seq"])
            anc_sim = anchor_prosody_consistency(
                obs_syllables=prosody["syllable_count"],
                obs_bi_count=obs_bi_count,
                obs_ld_present=obs_ld_present,
                obs_rd_count=obs_rd_count,
                entry=entry,
            )
            combined_dtw = 0.52 * soft_sim + 0.26 * nw_sim + 0.22 * anc_sim
            c_weight = float(entry.get("custom_weight", 1.0)) if entry.get("is_custom") else 0.0
            domain_bonus = 0.0 if entry.get("is_custom") else score_domain_hint_bonus(entry["text"], context_hint)
            if c_weight > 0.0:
                combined_dtw = min(0.99, combined_dtw + 0.08 * c_weight)
            elif domain_bonus > 0.0:
                combined_dtw = min(0.99, combined_dtw + domain_bonus)

            lex_matches.append({
                "lang": entry["lang"],
                "text": entry["text"],
                "translation_ko": entry["translation_ko"],
                "roman": entry["roman"],
                "is_custom": entry.get("is_custom", False),
                "custom_weight": c_weight,
                "seq_len": len(entry["seq"]),
                "dtw_similarity": round(combined_dtw, 4),
                "soft_dtw": round(soft_sim, 4),
                "anchor_sim": round(anc_sim, 4),
            })

        best_by_lang: dict[str, float] = {}
        for m in lex_matches:
            if m["is_custom"]:
                continue
            lg = m["lang"]
            best_by_lang[lg] = max(best_by_lang.get(lg, 0.0), m["dtw_similarity"])
        for lg, best_sim in best_by_lang.items():
            if lg in logits:
                logits[lg] += best_sim * 1.55

    if language_hint in LANG_META:
        logits[language_hint] += 2.6
        tagged_reasons.insert(0, ("hint", f"사용자가 지정한 언어 힌트({LANG_META[language_hint]['name_ko']})를 우선 가중 반영했습니다."))

    probs = _softmax_dict(logits)
    ranked_langs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    primary_lang_code, primary_lang_prob = ranked_langs[0]
    tagged_reasons.sort(
        key=lambda tr: 0 if tr[0] == "hint" else (1 if tr[0] == primary_lang_code else (2 if tr[0] == "any" else 3))
    )
    reasons = [txt for _, txt in tagged_reasons]

    if obs_seq and lex_matches:
        def candidate_score(item: dict[str, Any]) -> float:
            lang_w = probs.get(item["lang"], 0.1)
            custom_bonus = 0.12 * float(item.get("custom_weight", 1.0)) if item["is_custom"] else 0.0
            return item["dtw_similarity"] * 0.76 + lang_w * 0.36 + custom_bonus

        ranked_phrases = sorted(lex_matches, key=candidate_score, reverse=True)
        seen_texts: set[str] = set()
        unique_candidates: list[dict[str, Any]] = []
        for item in ranked_phrases:
            if item["text"] in seen_texts:
                continue
            seen_texts.add(item["text"])
            raw_sc = candidate_score(item)
            unique_candidates.append({
                "text": item["text"],
                "language_code": item["lang"],
                "language_name_ko": LANG_META.get(item["lang"], LANG_META["ko"])["name_ko"],
                "translation_ko": item["translation_ko"],
                "roman": item["roman"],
                "is_custom": item["is_custom"],
                "confidence": round(min(0.93, max(0.24, raw_sc)), 2),
                "dtw_similarity": item["dtw_similarity"],
            })
            if len(unique_candidates) >= 5:
                break

        best = unique_candidates[0]
        phonetic_reading = _reconstruct_phonetic_string(active_segments)
        mar_range = float(summary.get("mar_range", 0.0))
        mar_max = float(summary.get("mar_max", 0.0))

        # True silent / head-turning non-speech guard backed by oral cavity & vowel activity
        is_low_speech = (
            mar_range < 0.045
            or ((op_ratio + sp_ratio) < 0.05 and mar_max < 0.19 and cavity_max < 0.08)
            or (prosody["syllable_count"] <= 1 and mar_max < 0.16 and cavity_max < 0.08)
        )

        if is_low_speech:
            primary_text = "입 움직임이 매우 작거나 무발화 상태로 추정됩니다"
            translation_ko = primary_text
            speech_conf = 0.28
            notes = (
                "구강 개방 음영 및 개구·평순 모음 움직임이 거의 감지되지 않았습니다(MAR 최대 "
                f"{mar_max:.3f}, 구강 개방도 {cavity_max:.2f}). 정면에서 입모양을 또렷하게 발음한 영상이나 Gemini API 키를 연결해 재분석해 보세요."
            )
            aligned = _align_phrase_to_segments("무발화", active_segments[:4])
            alternatives = []
            syllable_draft = ""
        else:
            primary_text = best["text"]
            translation_ko = best["translation_ko"]
            speech_conf = best["confidence"]
            mode_note = (
                "사용자 후보 문장 G2V 매칭 및 " if custom_entries else ""
            )
            notes = (
                f"{mode_note}3D 포즈 보정 입술 동역학, 치아·구강 픽셀 단서, 9-상태 Viterbi 및 연속 Soft-DTW로 추정한 결과입니다. "
                "사전 외 자유 문장 판독은 우측 상단 'AI 엔진 설정'에서 Gemini 4 VLM 키를 연결하거나 힌트 칸에 후보 문장(쉼표 구분)을 입력하면 정확도가 더욱 높아집니다."
            )
            aligned = _align_phrase_to_segments(primary_text, active_segments)
            alternatives = unique_candidates[1:5]
    else:
        primary_text = "감지된 발화 구간이 없습니다"
        translation_ko = primary_text
        phonetic_reading = "(비젬 시퀀스 없음)"
        speech_conf = 0.15
        alternatives = []
        notes = "유효한 입술 움직임 구간이 감지되지 않았습니다."
        aligned = []

    language_estimation = {
        "primary_code": primary_lang_code,
        "primary_language": LANG_META[primary_lang_code]["name_ko"],
        "primary_language_en": LANG_META[primary_lang_code]["name_en"],
        "bcp47": LANG_META[primary_lang_code]["bcp47"],
        "confidence": round(primary_lang_prob, 2),
        "candidates": [
            {
                "code": code,
                "name_ko": LANG_META[code]["name_ko"],
                "name_en": LANG_META[code]["name_en"],
                "bcp47": LANG_META[code]["bcp47"],
                "probability": round(prob, 4),
            }
            for code, prob in ranked_langs[:4]
        ],
        "reasoning": reasons[:4],
    }

    speech_estimation = {
        "primary_text": primary_text,
        "translation_ko": translation_ko,
        "phonetic_reading": phonetic_reading,
        "syllable_draft": syllable_draft,
        "confidence": round(speech_conf, 2),
        "top_dtw_similarity": round(float(unique_candidates[0]["dtw_similarity"]), 4) if (obs_seq and lex_matches and unique_candidates) else 0.0,
        "has_custom_candidates": bool(custom_entries),
        "alternatives": alternatives,
        "notes": notes,
    }

    return {
        "viseme_segments": segments,
        "prosody": prosody,
        "viseme_ratios": viseme_ratios,
        "language_estimation": language_estimation,
        "speech_estimation": speech_estimation,
        "aligned_segments": aligned,
        "active_posteriors": obs_active_post,
        "obs_anchors": {
            "syllables": prosody["syllable_count"],
            "bilabial_count": obs_bi_count,
            "labiodental_present": obs_ld_present,
            "round_count": obs_rd_count,
        },
    }
