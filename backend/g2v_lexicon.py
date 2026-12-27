"""Multilingual Grapheme-to-Viseme (G2V) compiler, expanded lexicon, and Soft-DTW scorer.

Provides:
1. Deterministic Korean Hangul Jamo G2V compiler with phonological assimilation
   (liaison 연음, nasalization 비음화, palatalization 구개음화, liquidization 유음화).
2. Rule-based G2V compilers for English, Japanese (Kana/Romaji), Spanish, and Chinese Pinyin.
3. Continuous Soft-DTW alignment between frame-level 8D viseme posterior trajectories
   and compiled reference viseme sequences, fused with Viterbi Needleman-Wunsch and
   articulatory anchor verification (syllable count, bilabial stops, rounding, labiodentals).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

ACTIVE_VISEMES: tuple[str, ...] = (
    "BILABIAL",
    "LABIODENTAL",
    "ROUND_VOWEL",
    "OPEN_VOWEL",
    "SPREAD_VOWEL",
    "CLOSE_UNROUNDED",
    "PALATAL_ROUND",
    "DENTAL_ALVEOLAR",
)
VISEME_TO_IDX: dict[str, int] = {v: i for i, v in enumerate(ACTIVE_VISEMES)}

S_BI = "BILABIAL"
S_LD = "LABIODENTAL"
S_RD = "ROUND_VOWEL"
S_OP = "OPEN_VOWEL"
S_SP = "SPREAD_VOWEL"
S_CU = "CLOSE_UNROUNDED"
S_PR = "PALATAL_ROUND"
S_DA = "DENTAL_ALVEOLAR"

# Soft visual similarity matrix between the 8 active viseme classes (1.0 = identical, 0.0 = incompatible)
_PAIR_SIM: dict[tuple[str, str], float] = {
    (S_RD, S_PR): 0.68,
    (S_SP, S_DA): 0.60,
    (S_CU, S_DA): 0.64,
    (S_CU, S_SP): 0.58,
    (S_OP, S_SP): 0.46,
    (S_OP, S_DA): 0.42,
    (S_BI, S_LD): 0.52,
    (S_LD, S_DA): 0.46,
    (S_RD, S_OP): 0.36,
    (S_PR, S_DA): 0.48,
    (S_PR, S_SP): 0.44,
}

SIM_MATRIX = np.eye(len(ACTIVE_VISEMES), dtype=np.float32)
for (va, vb), sim_val in _PAIR_SIM.items():
    ia, ib = VISEME_TO_IDX[va], VISEME_TO_IDX[vb]
    SIM_MATRIX[ia, ib] = sim_val
    SIM_MATRIX[ib, ia] = sim_val

# Hangul Unicode Jamo tables
_CHOSEONG = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_JUNGSEONG = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_JONGSEONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

# Representative coda collapse before assimilation
_CODA_REP: dict[str, str] = {
    "": "", "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㄳ": "ㄱ", "ㅋ": "ㄱ", "ㄺ": "ㄱ",
    "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
    "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
    "ㅁ": "ㅁ", "ㄻ": "ㅁ",
    "ㅂ": "ㅂ", "ㅄ": "ㅂ", "ㅍ": "ㅂ", "ㄿ": "ㅂ",
    "ㅇ": "ㅇ",
}

# Liaison mapping when coda moves to next syllable's empty onset 'ㅇ'
_LIAISON_ONSET: dict[str, tuple[str, str]] = {
    "ㄱ": ("", "ㄱ"), "ㄲ": ("", "ㄲ"), "ㄳ": ("ㄱ", "ㅆ"),
    "ㄴ": ("", "ㄴ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("", "ㄴ"),
    "ㄷ": ("", "ㄷ"), "ㄹ": ("", "ㄹ"), "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅆ"),
    "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("", "ㄹ"),
    "ㅁ": ("", "ㅁ"), "ㅂ": ("", "ㅂ"), "ㅄ": ("ㅂ", "ㅆ"),
    "ㅅ": ("", "ㅅ"), "ㅆ": ("", "ㅆ"), "ㅈ": ("", "ㅈ"),
    "ㅊ": ("", "ㅊ"), "ㅋ": ("", "ㅋ"), "ㅌ": ("", "ㅌ"), "ㅍ": ("", "ㅍ"),
}

_JUNG_VISEMES: dict[str, list[str]] = {
    "ㅏ": [S_OP],
    "ㅐ": [S_OP],
    "ㅑ": [S_SP, S_OP],
    "ㅒ": [S_SP, S_OP],
    "ㅓ": [S_OP],
    "ㅔ": [S_SP],
    "ㅕ": [S_SP, S_OP],
    "ㅖ": [S_SP],
    "ㅗ": [S_RD],
    "ㅘ": [S_RD, S_OP],
    "ㅙ": [S_RD, S_SP],
    "ㅚ": [S_RD, S_SP],
    "ㅛ": [S_RD],
    "ㅜ": [S_RD],
    "ㅝ": [S_RD, S_OP],
    "ㅞ": [S_RD, S_SP],
    "ㅟ": [S_RD, S_SP],
    "ㅠ": [S_RD],
    "ㅡ": [S_CU],
    "ㅢ": [S_CU, S_SP],
    "ㅣ": [S_SP],
}


def _decompose_hangul_char(ch: str) -> tuple[str, str, str] | None:
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        offset = code - 0xAC00
        cho = _CHOSEONG[offset // 588]
        jung = _JUNGSEONG[(offset % 588) // 28]
        jong = _JONGSEONG[offset % 28]
        return cho, jung, jong
    return None


def compile_korean_g2v(text: str) -> dict[str, Any]:
    """Compile Korean Hangul text into a phonologically assimilated viseme sequence."""
    # Extract word groups of Hangul syllables
    syllables: list[list[Any]] = []
    for ch in text:
        dec = _decompose_hangul_char(ch)
        if dec is not None:
            syllables.append([dec[0], dec[1], dec[2], False])  # [cho, jung, jong, word_break_after]
        elif ch.isspace() and syllables:
            syllables[-1][3] = True

    # Apply phonological rules within word boundaries (and across light clitics)
    for i in range(len(syllables) - 1):
        cho1, jung1, jong1, is_break = syllables[i]
        cho2, jung2, jong2, _ = syllables[i + 1]
        if not jong1:
            continue

        # 1. Palatalization: ㄷ/ㅌ + 이 -> ㅈ/ㅊ + 이 (within word)
        if not is_break and cho2 == "ㅇ" and jung2 == "ㅣ" and jong1 in ("ㄷ", "ㅌ"):
            syllables[i][2] = ""
            syllables[i + 1][0] = "ㅈ" if jong1 == "ㄷ" else "ㅊ"
            continue

        # 2. Liaison: 받침 + ㅇ (except ㅇ/ㅎ) within phrase
        if not is_break and cho2 == "ㅇ" and jong1 in _LIAISON_ONSET:
            rem_jong, next_cho = _LIAISON_ONSET[jong1]
            syllables[i][2] = rem_jong
            syllables[i + 1][0] = next_cho
            continue
        if not is_break and cho2 == "ㅇ" and jong1 == "ㅎ":
            syllables[i][2] = ""
            continue

        # Collapse complex coda to representative stop
        rep = _CODA_REP.get(jong1, "")

        # 3. Nasalization: ㅂ->ㅁ, ㄷ->ㄴ, ㄱ->ㅇ before ㄴ/ㅁ
        if cho2 in ("ㄴ", "ㅁ"):
            if rep == "ㅂ":
                rep = "ㅁ"
            elif rep == "ㄷ":
                rep = "ㄴ"
            elif rep == "ㄱ":
                rep = "ㅇ"

        # 4. Liquidization: ㄴ+ㄹ or ㄹ+ㄴ -> ㄹ+ㄹ
        if rep == "ㄴ" and cho2 == "ㄹ":
            rep = "ㄹ"
        elif rep == "ㄹ" and cho2 == "ㄴ":
            syllables[i + 1][0] = "ㄹ"

        syllables[i][2] = rep

    if syllables and syllables[-1][2]:
        syllables[-1][2] = _CODA_REP.get(syllables[-1][2], "")

    seq: list[str] = []
    bilabial_anchors = 0
    for cho, jung, jong, _ in syllables:
        # Onset viseme
        if cho in ("ㅁ", "ㅂ", "ㅃ", "ㅍ"):
            seq.append(S_BI)
            bilabial_anchors += 1
        elif cho in ("ㅈ", "ㅉ", "ㅊ") and jung in ("ㅛ", "ㅠ", "ㅗ", "ㅜ", "ㅝ", "ㅟ"):
            seq.append(S_PR)
        elif cho in ("ㅅ", "ㅆ") and jung in ("ㅛ", "ㅠ", "ㅟ"):
            seq.append(S_PR)
        elif cho in ("ㄴ", "ㄷ", "ㄸ", "ㅌ", "ㄹ", "ㅅ", "ㅆ", "ㅈ", "ㅉ", "ㅊ"):
            seq.append(S_DA)
        # Velars/glottals (ㄱ,ㄲ,ㅋ,ㅇ,ㅎ) are visually transparent -> coarticulate into nucleus

        # Vowel nucleus
        for v_tok in _JUNG_VISEMES.get(jung, [S_OP]):
            seq.append(v_tok)

        # Coda viseme
        if jong == "ㅁ" or jong == "ㅂ":
            seq.append(S_BI)
            bilabial_anchors += 1
        elif jong in ("ㄴ", "ㄷ", "ㄹ"):
            seq.append(S_DA)

    dedup = _collapse_consecutive(seq)
    return _summarize_compiled(dedup, syllable_count=max(1, len(syllables)), extra_bi=bilabial_anchors)


_EN_WORD_OVERRIDES: dict[str, tuple[list[str], int]] = {
    "hello": ([S_OP, S_DA, S_RD], 2),
    "hi": ([S_OP, S_SP], 1),
    "hey": ([S_OP, S_SP], 1),
    "nice": ([S_DA, S_OP, S_SP, S_DA], 1),
    "to": ([S_DA, S_RD], 1),
    "too": ([S_DA, S_RD], 1),
    "two": ([S_DA, S_RD], 1),
    "meet": ([S_BI, S_SP, S_DA], 1),
    "you": ([S_SP, S_RD], 1),
    "your": ([S_SP, S_RD], 1),
    "thank": ([S_DA, S_OP], 1),
    "thanks": ([S_DA, S_OP, S_DA], 1),
    "very": ([S_LD, S_SP, S_PR, S_SP], 2),
    "much": ([S_BI, S_OP, S_PR], 1),
    "how": ([S_OP, S_RD], 1),
    "are": ([S_OP], 1),
    "doing": ([S_DA, S_RD, S_SP], 2),
    "good": ([S_RD, S_DA], 1),
    "morning": ([S_BI, S_RD, S_DA, S_SP], 2),
    "afternoon": ([S_OP, S_LD, S_DA, S_OP, S_DA, S_RD, S_DA], 3),
    "evening": ([S_SP, S_LD, S_DA, S_SP], 2),
    "night": ([S_DA, S_OP, S_SP, S_DA], 1),
    "please": ([S_BI, S_DA, S_SP, S_DA], 1),
    "help": ([S_OP, S_DA, S_BI], 1),
    "me": ([S_BI, S_SP], 1),
    "my": ([S_BI, S_OP, S_SP], 1),
    "excuse": ([S_SP, S_DA, S_RD, S_DA], 2),
    "sorry": ([S_DA, S_OP, S_PR, S_SP], 2),
    "see": ([S_DA, S_SP], 1),
    "later": ([S_DA, S_SP, S_DA, S_OP], 2),
    "love": ([S_DA, S_OP, S_LD], 1),
    "what": ([S_RD, S_OP, S_DA], 1),
    "where": ([S_RD, S_SP], 1),
    "when": ([S_RD, S_SP, S_DA], 1),
    "why": ([S_RD, S_OP, S_SP], 1),
    "who": ([S_RD], 1),
    "is": ([S_SP, S_DA], 1),
    "name": ([S_DA, S_SP, S_BI], 1),
    "going": ([S_RD, S_SP], 2),
    "have": ([S_OP, S_LD], 1),
    "a": ([S_OP], 1),
    "day": ([S_DA, S_SP], 1),
    "i": ([S_OP, S_SP], 1),
    "am": ([S_OP, S_BI], 1),
    "happy": ([S_OP, S_BI, S_SP], 2),
    "can": ([S_OP, S_DA], 1),
    "hear": ([S_SP, S_OP], 1),
    "wait": ([S_RD, S_SP, S_DA], 1),
    "minute": ([S_BI, S_SP, S_DA, S_SP, S_DA], 2),
    "yes": ([S_SP, S_DA], 1),
    "no": ([S_DA, S_RD], 1),
    "understand": ([S_OP, S_DA, S_OP, S_DA, S_OP, S_DA], 3),
    "welcome": ([S_RD, S_SP, S_DA, S_OP, S_BI], 2),
    "everyone": ([S_SP, S_LD, S_SP, S_RD, S_OP, S_DA], 3),
    "five": ([S_LD, S_OP, S_SP, S_LD], 1),
    "four": ([S_LD, S_RD], 1),
    "three": ([S_DA, S_PR, S_SP], 1),
    "one": ([S_RD, S_OP, S_DA], 1),
    "water": ([S_RD, S_OP, S_DA, S_OP], 2),
    "coffee": ([S_OP, S_LD, S_SP], 2),
    "time": ([S_DA, S_OP, S_SP, S_BI], 1),
    "today": ([S_DA, S_RD, S_DA, S_SP], 2),
    "tomorrow": ([S_DA, S_RD, S_BI, S_OP, S_RD], 3),
    "fine": ([S_LD, S_OP, S_SP, S_DA], 1),
    "okay": ([S_RD, S_SP], 2),
    "ready": ([S_PR, S_SP, S_DA, S_SP], 2),
    "stop": ([S_DA, S_OP, S_BI], 1),
    "open": ([S_RD, S_BI, S_SP, S_DA], 2),
    "close": ([S_DA, S_RD, S_DA], 1),
    "friend": ([S_LD, S_PR, S_SP, S_DA], 1),
    "problem": ([S_BI, S_PR, S_OP, S_BI, S_DA, S_OP, S_BI], 2),
    "question": ([S_RD, S_SP, S_DA, S_PR, S_OP, S_DA], 2),
    "together": ([S_DA, S_RD, S_SP, S_DA, S_OP], 3),
    "really": ([S_PR, S_SP, S_DA, S_SP], 2),
    "awesome": ([S_RD, S_DA, S_OP, S_BI], 2),
    "hungry": ([S_OP, S_PR, S_SP], 2),
    "tired": ([S_DA, S_OP, S_SP, S_OP, S_DA], 2),
    "doctor": ([S_DA, S_OP, S_DA, S_OP], 2),
    "call": ([S_RD, S_DA], 1),
    "police": ([S_BI, S_OP, S_DA, S_SP, S_DA], 2),
    "check": ([S_PR, S_SP], 1),
    "bill": ([S_BI, S_SP, S_DA], 1),
    "much": ([S_BI, S_OP, S_PR], 1),
    "cost": ([S_OP, S_DA], 1),
    "bathroom": ([S_BI, S_OP, S_DA, S_PR, S_RD, S_BI], 2),
    "station": ([S_DA, S_SP, S_PR, S_OP, S_DA], 2),
    "airport": ([S_SP, S_BI, S_RD, S_DA], 2),
    "goodbye": ([S_RD, S_DA, S_BI, S_OP, S_SP], 2),
    "bye": ([S_BI, S_OP, S_SP], 1),
}


def _compile_english_word_rules(word: str) -> tuple[list[str], int]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return [], 0
    if w in _EN_WORD_OVERRIDES:
        toks, syl = _EN_WORD_OVERRIDES[w]
        return list(toks), syl

    # Strip silent final 'e' if word has earlier vowels
    core = w[:-1] if (len(w) > 3 and w.endswith("e") and any(c in "aeiouy" for c in w[:-1])) else w
    seq: list[str] = []
    i = 0
    vowels = 0
    n = len(core)
    while i < n:
        two = core[i : i + 2]
        ch = core[i]
        if two == "ph":
            seq.append(S_LD); i += 2
        elif two in ("sh", "ch"):
            seq.append(S_PR); i += 2
        elif two == "th":
            seq.append(S_DA); i += 2
        elif two == "wh":
            seq.append(S_RD); i += 2
        elif two == "qu":
            seq.append(S_RD); i += 2
        elif two in ("oo", "ou", "ow", "oa", "ew"):
            seq.append(S_RD); vowels += 1; i += 2
        elif two in ("ee", "ea", "ie", "ey", "ay", "ai", "ei"):
            seq.append(S_SP); vowels += 1; i += 2
        elif two in ("ar", "or", "er", "ir", "ur"):
            seq.append(S_RD if two == "or" else S_OP); vowels += 1; i += 2
        elif ch in ("p", "b", "m"):
            seq.append(S_BI); i += 1
        elif ch in ("f", "v"):
            seq.append(S_LD); i += 1
        elif ch == "w":
            seq.append(S_RD); i += 1
        elif ch in ("j", "r"):
            seq.append(S_PR); i += 1
        elif ch in ("t", "d", "s", "z", "n", "l"):
            seq.append(S_DA); i += 1
        elif ch in ("a",):
            seq.append(S_OP); vowels += 1; i += 1
        elif ch in ("e", "i", "y"):
            seq.append(S_SP); vowels += 1; i += 1
        elif ch in ("o", "u"):
            seq.append(S_RD if ch == "o" else S_OP); vowels += 1; i += 1
        else:
            # k, g, c, h, x
            if ch == "c" and i + 1 < n and core[i + 1] in ("e", "i", "y"):
                seq.append(S_DA)
            elif ch == "x":
                seq.append(S_DA)
            i += 1

    return seq, max(1, vowels)


def compile_english_g2v(text: str) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z']+", text)
    seq: list[str] = []
    syl_total = 0
    for w in words:
        w_seq, w_syl = _compile_english_word_rules(w)
        seq.extend(w_seq)
        syl_total += w_syl
    dedup = _collapse_consecutive(seq)
    return _summarize_compiled(dedup, syllable_count=max(1, syl_total))


# Japanese Hiragana/Katakana Mora G2V
_JA_MORA_MAP: dict[str, list[str]] = {
    "あ": [S_OP], "い": [S_SP], "う": [S_CU], "え": [S_SP], "お": [S_RD],
    "か": [S_OP], "き": [S_SP], "く": [S_CU], "け": [S_SP], "こ": [S_RD],
    "が": [S_OP], "ぎ": [S_SP], "ぐ": [S_CU], "げ": [S_SP], "ご": [S_RD],
    "さ": [S_DA, S_OP], "し": [S_PR, S_SP], "す": [S_DA, S_CU], "せ": [S_DA, S_SP], "そ": [S_DA, S_RD],
    "ざ": [S_DA, S_OP], "じ": [S_PR, S_SP], "ず": [S_DA, S_CU], "ぜ": [S_DA, S_SP], "ぞ": [S_DA, S_RD],
    "た": [S_DA, S_OP], "ち": [S_PR, S_SP], "つ": [S_DA, S_CU], "て": [S_DA, S_SP], "と": [S_DA, S_RD],
    "だ": [S_DA, S_OP], "ぢ": [S_PR, S_SP], "づ": [S_DA, S_CU], "で": [S_DA, S_SP], "ど": [S_DA, S_RD],
    "な": [S_DA, S_OP], "に": [S_DA, S_SP], "ぬ": [S_DA, S_RD], "ね": [S_DA, S_SP], "の": [S_DA, S_RD],
    "は": [S_OP], "ひ": [S_SP], "ふ": [S_BI, S_CU], "へ": [S_SP], "ほ": [S_RD],
    "ば": [S_BI, S_OP], "び": [S_BI, S_SP], "ぶ": [S_BI, S_CU], "べ": [S_BI, S_SP], "ぼ": [S_BI, S_RD],
    "ぱ": [S_BI, S_OP], "ぴ": [S_BI, S_SP], "ぷ": [S_BI, S_CU], "ぺ": [S_BI, S_SP], "ぽ": [S_BI, S_RD],
    "ま": [S_BI, S_OP], "み": [S_BI, S_SP], "む": [S_BI, S_CU], "め": [S_BI, S_SP], "も": [S_BI, S_RD],
    "や": [S_SP, S_OP], "ゆ": [S_SP, S_RD], "よ": [S_SP, S_RD],
    "ら": [S_DA, S_OP], "り": [S_DA, S_SP], "る": [S_DA, S_RD], "れ": [S_DA, S_SP], "ろ": [S_DA, S_RD],
    "わ": [S_RD, S_OP], "を": [S_RD], "ん": [S_DA],
    "ゃ": [S_OP], "ゅ": [S_RD], "ょ": [S_RD],
}


def compile_japanese_g2v(kana_or_roman: str) -> dict[str, Any]:
    seq: list[str] = []
    mora = 0
    for ch in kana_or_roman:
        code = ord(ch)
        # Normalize Katakana -> Hiragana
        if 0x30A1 <= code <= 0x30F6:
            ch = chr(code - 0x60)
        if ch in _JA_MORA_MAP:
            seq.extend(_JA_MORA_MAP[ch])
            if ch not in ("ゃ", "ゅ", "ょ", "っ"):
                mora += 1
    if not seq:
        return compile_romance_g2v(kana_or_roman)
    return _summarize_compiled(_collapse_consecutive(seq), syllable_count=max(1, mora))


def compile_romance_g2v(text: str) -> dict[str, Any]:
    """Compile Spanish / Pinyin / Romanized text into visemes."""
    clean = text.lower()
    # Strip tone marks -> base vowels
    tone_map = str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜñ", "aaaaeeeeiiiioooouuuuüüüün")
    clean = clean.translate(tone_map)
    seq: list[str] = []
    vowels = 0
    i = 0
    n = len(clean)
    while i < n:
        two = clean[i : i + 2]
        ch = clean[i]
        if two in ("ch", "zh", "sh", "ll"):
            seq.append(S_PR); i += 2
        elif two == "qu":
            i += 2
        elif ch in ("p", "b", "m"):
            seq.append(S_BI); i += 1
        elif ch == "f":
            seq.append(S_LD); i += 1
        elif ch == "v":
            # Spanish v is bilabial/approximant, Pinyin doesn't use v; treat gently as bilabial
            seq.append(S_BI); i += 1
        elif ch in ("w", "o", "u"):
            seq.append(S_RD); vowels += (1 if ch in "ou" else 0); i += 1
        elif ch == "ü":
            seq.append(S_RD); vowels += 1; i += 1
        elif ch in ("j", "q", "x", "r"):
            seq.append(S_PR if ch in ("r",) else S_SP); i += 1
        elif ch in ("t", "d", "s", "z", "c", "n", "l"):
            seq.append(S_DA); i += 1
        elif ch == "a":
            seq.append(S_OP); vowels += 1; i += 1
        elif ch in ("e", "i", "y"):
            seq.append(S_SP); vowels += 1; i += 1
        else:
            i += 1
    return _summarize_compiled(_collapse_consecutive(seq), syllable_count=max(1, vowels))


def compile_phrase_g2v(text: str, lang: str = "auto", roman: str = "") -> dict[str, Any]:
    """Auto-detect script or use lang code to compile any text into G2V metadata."""
    has_hangul = any(0xAC00 <= ord(c) <= 0xD7A3 for c in text)
    has_kana = any(0x3040 <= ord(c) <= 0x30FF for c in text)
    if lang == "ko" or has_hangul:
        return compile_korean_g2v(text)
    if lang == "ja" or has_kana:
        return compile_japanese_g2v(text if has_kana else (roman or text))
    if lang == "zh":
        return compile_romance_g2v(roman or text)
    if lang == "es":
        return compile_romance_g2v(text)
    return compile_english_g2v(text)


def _collapse_consecutive(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return out


def _summarize_compiled(seq: list[str], syllable_count: int, extra_bi: int | None = None) -> dict[str, Any]:
    bi_count = extra_bi if extra_bi is not None else sum(1 for s in seq if s == S_BI)
    ld_count = sum(1 for s in seq if s == S_LD)
    rd_count = sum(1 for s in seq if s in (S_RD, S_PR))
    sp_count = sum(1 for s in seq if s == S_SP)
    op_count = sum(1 for s in seq if s == S_OP)
    idxs = [VISEME_TO_IDX[s] for s in seq if s in VISEME_TO_IDX]
    return {
        "seq": seq,
        "idxs": idxs,
        "syllables": syllable_count,
        "bilabial_count": bi_count,
        "labiodental_count": ld_count,
        "round_count": rd_count,
        "spread_count": sp_count,
        "open_count": op_count,
    }


# Raw multilingual lexicon entries (compiled deterministically at import time!)
_RAW_LEXICON: list[dict[str, str]] = [
    # Korean — Greetings & Polite Expressions
    {"lang": "ko", "text": "안녕하세요", "translation_ko": "안녕하세요", "roman": "an-nyeong-ha-se-yo"},
    {"lang": "ko", "text": "안녕하세요 반갑습니다", "translation_ko": "안녕하세요 반갑습니다", "roman": "an-nyeong-ha-se-yo ban-gap-seum-ni-da"},
    {"lang": "ko", "text": "만나서 반갑습니다", "translation_ko": "만나서 반갑습니다", "roman": "man-na-seo ban-gap-seum-ni-da"},
    {"lang": "ko", "text": "반갑습니다", "translation_ko": "반갑습니다", "roman": "ban-gap-seum-ni-da"},
    {"lang": "ko", "text": "감사합니다", "translation_ko": "감사합니다", "roman": "gam-sa-ham-ni-da"},
    {"lang": "ko", "text": "정말 감사합니다", "translation_ko": "정말 감사합니다", "roman": "jeong-mal gam-sa-ham-ni-da"},
    {"lang": "ko", "text": "고맙습니다", "translation_ko": "고맙습니다", "roman": "go-map-seum-ni-da"},
    {"lang": "ko", "text": "죄송합니다", "translation_ko": "죄송합니다", "roman": "joe-song-ham-ni-da"},
    {"lang": "ko", "text": "미안합니다", "translation_ko": "미안합니다", "roman": "mi-an-ham-ni-da"},
    {"lang": "ko", "text": "실례합니다", "translation_ko": "실례합니다", "roman": "sil-lye-ham-ni-da"},
    {"lang": "ko", "text": "괜찮습니다", "translation_ko": "괜찮습니다", "roman": "gwaen-chan-seum-ni-da"},
    {"lang": "ko", "text": "괜찮아요", "translation_ko": "괜찮아요", "roman": "gwaen-cha-na-yo"},
    {"lang": "ko", "text": "네 알겠습니다", "translation_ko": "네 알겠습니다", "roman": "ne al-get-seum-ni-da"},
    {"lang": "ko", "text": "아니요 괜찮습니다", "translation_ko": "아니요 괜찮습니다", "roman": "a-ni-yo gwaen-chan-seum-ni-da"},
    {"lang": "ko", "text": "좋은 하루 보내세요", "translation_ko": "좋은 하루 보내세요", "roman": "jo-eun ha-ru bo-nae-se-yo"},
    {"lang": "ko", "text": "안녕히 계세요", "translation_ko": "안녕히 계세요", "roman": "an-nyeong-hi gye-se-yo"},
    {"lang": "ko", "text": "안녕히 가세요", "translation_ko": "안녕히 가세요", "roman": "an-nyeong-hi ga-se-yo"},
    {"lang": "ko", "text": "수고하셨습니다", "translation_ko": "수고하셨습니다", "roman": "su-go-ha-syeot-seum-ni-da"},
    {"lang": "ko", "text": "잘 부탁드립니다", "translation_ko": "잘 부탁드립니다", "roman": "jal bu-tak-deu-rim-ni-da"},
    {"lang": "ko", "text": "축하합니다", "translation_ko": "축하합니다", "roman": "chuk-ha-ham-ni-da"},
    # Korean — Help, Requests & Communication
    {"lang": "ko", "text": "도와주세요", "translation_ko": "도와주세요", "roman": "do-wa-ju-se-yo"},
    {"lang": "ko", "text": "잠시만 기다려 주세요", "translation_ko": "잠시만 기다려 주세요", "roman": "jam-si-man gi-da-ryeo ju-se-yo"},
    {"lang": "ko", "text": "천천히 말씀해 주세요", "translation_ko": "천천히 말씀해 주세요", "roman": "cheon-cheon-hi mal-sseum-hae ju-se-yo"},
    {"lang": "ko", "text": "다시 한 번 말해 주세요", "translation_ko": "다시 한 번 말해 주세요", "roman": "da-si han beon mal-hae ju-se-yo"},
    {"lang": "ko", "text": "다시 말해 주세요", "translation_ko": "다시 말해 주세요", "roman": "da-si mal-hae ju-se-yo"},
    {"lang": "ko", "text": "조심하세요", "translation_ko": "조심하세요", "roman": "jo-sim-ha-se-yo"},
    {"lang": "ko", "text": "잠깐만요", "translation_ko": "잠깐만요", "roman": "jam-kkan-man-yo"},
    {"lang": "ko", "text": "제 말 들리세요", "translation_ko": "제 말 들리세요", "roman": "je mal deul-li-se-yo"},
    {"lang": "ko", "text": "문 좀 열어 주세요", "translation_ko": "문 좀 열어 주세요", "roman": "mun jom yeo-reo ju-se-yo"},
    {"lang": "ko", "text": "사진 좀 찍어 주세요", "translation_ko": "사진 좀 찍어 주세요", "roman": "sa-jin jom jji-geo ju-se-yo"},
    # Korean — Questions & Daily Conversation
    {"lang": "ko", "text": "잘 지내셨어요", "translation_ko": "잘 지내셨어요", "roman": "jal ji-nae-syeot-seo-yo"},
    {"lang": "ko", "text": "어디로 가야 하나요", "translation_ko": "어디로 가야 하나요", "roman": "eo-di-ro ga-ya ha-na-yo"},
    {"lang": "ko", "text": "화장실이 어디예요", "translation_ko": "화장실이 어디예요", "roman": "hwa-jang-si-ri eo-di-ye-yo"},
    {"lang": "ko", "text": "이거 얼마예요", "translation_ko": "이거 얼마예요", "roman": "i-geo eol-ma-ye-yo"},
    {"lang": "ko", "text": "지금 몇 시예요", "translation_ko": "지금 몇 시예요", "roman": "ji-geum myeot si-ye-yo"},
    {"lang": "ko", "text": "이름이 뭐예요", "translation_ko": "이름이 뭐예요", "roman": "i-reu-mi mwo-ye-yo"},
    {"lang": "ko", "text": "무슨 일 있어요", "translation_ko": "무슨 일 있어요", "roman": "mu-seun il i-sseo-yo"},
    {"lang": "ko", "text": "어디 아파요", "translation_ko": "어디 아파요", "roman": "eo-di a-pa-yo"},
    {"lang": "ko", "text": "밥 먹었어요", "translation_ko": "밥 먹었어요", "roman": "bap meo-geo-sseo-yo"},
    {"lang": "ko", "text": "식사하셨어요", "translation_ko": "식사하셨어요", "roman": "sik-sa-ha-syeot-seo-yo"},
    {"lang": "ko", "text": "오늘 날씨가 좋네요", "translation_ko": "오늘 날씨가 좋네요", "roman": "o-neul nal-ssi-ga jon-ne-yo"},
    {"lang": "ko", "text": "여기 있어요", "translation_ko": "여기 있어요", "roman": "yeo-gi i-sseo-yo"},
    {"lang": "ko", "text": "사랑합니다", "translation_ko": "사랑합니다", "roman": "sa-rang-ham-ni-da"},
    {"lang": "ko", "text": "사랑해요", "translation_ko": "사랑해요", "roman": "sa-rang-hae-yo"},
    {"lang": "ko", "text": "보고 싶었어요", "translation_ko": "보고 싶었어요", "roman": "bo-go si-peo-sseo-yo"},
    {"lang": "ko", "text": "물 좀 주세요", "translation_ko": "물 좀 주세요", "roman": "mul jom ju-se-yo"},
    {"lang": "ko", "text": "아이스 아메리카노 주세요", "translation_ko": "아이스 아메리카노 주세요", "roman": "a-i-seu a-me-ri-ka-no ju-se-yo"},
    {"lang": "ko", "text": "계산해 주세요", "translation_ko": "계산해 주세요", "roman": "gye-san-hae ju-se-yo"},
    {"lang": "ko", "text": "배고파요", "translation_ko": "배고파요", "roman": "bae-go-pa-yo"},
    {"lang": "ko", "text": "피곤해요", "translation_ko": "피곤해요", "roman": "pi-gon-hae-yo"},
    {"lang": "ko", "text": "집에 가고 싶어요", "translation_ko": "집에 가고 싶어요", "roman": "ji-be ga-go si-peo-yo"},
    {"lang": "ko", "text": "내일 만나요", "translation_ko": "내일 만나요", "roman": "nae-il man-na-yo"},
    {"lang": "ko", "text": "준비됐어요", "translation_ko": "준비됐어요", "roman": "jun-bi-dwae-sseo-yo"},
    {"lang": "ko", "text": "시작하겠습니다", "translation_ko": "시작하겠습니다", "roman": "si-jak-ha-get-seum-ni-da"},
    {"lang": "ko", "text": "확인해 보겠습니다", "translation_ko": "확인해 보겠습니다", "roman": "hwa-gin-hae bo-get-seum-ni-da"},
    {"lang": "ko", "text": "하나 둘 셋 넷 다섯", "translation_ko": "1, 2, 3, 4, 5", "roman": "ha-na dul set net da-seot"},
    # Korean — Short Responses, Vowels & Articulation Checks
    {"lang": "ko", "text": "아 에 이 오 우", "translation_ko": "모음 발음 (아·에·이·오·우)", "roman": "a e i o u"},
    {"lang": "ko", "text": "아 이 우 에 오", "translation_ko": "모음 발음 (아·이·우·에·오)", "roman": "a i u e o"},
    {"lang": "ko", "text": "가 나 다 라 마 바 사", "translation_ko": "자음 발음 (가~사)", "roman": "ga na da ra ma ba sa"},
    {"lang": "ko", "text": "하나 둘 셋", "translation_ko": "1, 2, 3", "roman": "ha-na dul set"},
    {"lang": "ko", "text": "테스트 중입니다", "translation_ko": "테스트 중입니다", "roman": "te-seu-teu jung-im-ni-da"},
    {"lang": "ko", "text": "마이크 테스트 하나 둘 셋", "translation_ko": "마이크 테스트 1, 2, 3", "roman": "ma-i-keu te-seu-teu ha-na dul set"},
    {"lang": "ko", "text": "잘 보이시나요", "translation_ko": "잘 보이시나요", "roman": "jal bo-i-si-na-yo"},
    {"lang": "ko", "text": "네 맞습니다", "translation_ko": "네 맞습니다", "roman": "ne mat-seum-ni-da"},
    {"lang": "ko", "text": "네 좋아요", "translation_ko": "네 좋아요", "roman": "ne jo-a-yo"},
    {"lang": "ko", "text": "아니요 모르겠어요", "translation_ko": "아니요 모르겠어요", "roman": "a-ni-yo mo-reu-ge-sseo-yo"},
    {"lang": "ko", "text": "잠시만요", "translation_ko": "잠시만요", "roman": "jam-si-man-yo"},
    {"lang": "ko", "text": "알겠습니다", "translation_ko": "알겠습니다", "roman": "al-get-seum-ni-da"},
    {"lang": "ko", "text": "그렇군요", "translation_ko": "그렇군요", "roman": "geu-reo-kun-yo"},
    {"lang": "ko", "text": "정말 좋아요", "translation_ko": "정말 좋아요", "roman": "jeong-mal jo-a-yo"},
    # Korean — Cafe, Restaurant & Shopping
    {"lang": "ko", "text": "따뜻한 아메리카노 주세요", "translation_ko": "따뜻한 아메리카노 주세요", "roman": "tta-tteut-han a-me-ri-ka-no ju-se-yo"},
    {"lang": "ko", "text": "따뜻한 라떼 한 잔 주세요", "translation_ko": "따뜻한 라떼 한 잔 주세요", "roman": "tta-tteut-han la-tte han jan ju-se-yo"},
    {"lang": "ko", "text": "아이스 라떼 주세요", "translation_ko": "아이스 라떼 주세요", "roman": "a-i-seu la-tte ju-se-yo"},
    {"lang": "ko", "text": "포장해 주세요", "translation_ko": "포장해 주세요", "roman": "po-jang-hae ju-se-yo"},
    {"lang": "ko", "text": "매장에서 먹고 갈게요", "translation_ko": "매장에서 먹고 갈게요", "roman": "mae-jang-e-seo meok-go gal-ge-yo"},
    {"lang": "ko", "text": "영수증 주세요", "translation_ko": "영수증 주세요", "roman": "yeong-su-jeung ju-se-yo"},
    {"lang": "ko", "text": "카드로 계산할게요", "translation_ko": "카드로 계산할게요", "roman": "ka-deu-ro gye-san-hal-ge-yo"},
    {"lang": "ko", "text": "주문하시겠어요", "translation_ko": "주문하시겠어요", "roman": "ju-mun-ha-si-ge-sseo-yo"},
    {"lang": "ko", "text": "메뉴판 좀 보여 주세요", "translation_ko": "메뉴판 좀 보여 주세요", "roman": "me-nyu-pan jom bo-yeo ju-se-yo"},
    {"lang": "ko", "text": "맛있게 드세요", "translation_ko": "맛있게 드세요", "roman": "ma-sit-ge deu-se-yo"},
    {"lang": "ko", "text": "잘 먹겠습니다", "translation_ko": "잘 먹겠습니다", "roman": "jal meok-get-seum-ni-da"},
    {"lang": "ko", "text": "잘 먹었습니다", "translation_ko": "잘 먹었습니다", "roman": "jal meo-geot-seum-ni-da"},
    {"lang": "ko", "text": "오늘 점심 뭐 먹을까요", "translation_ko": "오늘 점심 뭐 먹을까요", "roman": "o-neul jeom-sim mwo meo-geul-kka-yo"},
    {"lang": "ko", "text": "커피 한 잔 할까요", "translation_ko": "커피 한 잔 할까요", "roman": "keo-pi han jan hal-kka-yo"},
    # Korean — Office, Meeting & Schedule
    {"lang": "ko", "text": "회의 시작하겠습니다", "translation_ko": "회의 시작하겠습니다", "roman": "hoe-ui si-jak-ha-get-seum-ni-da"},
    {"lang": "ko", "text": "화면 잘 보이시나요", "translation_ko": "화면 잘 보이시나요", "roman": "hwa-myeon jal bo-i-si-na-yo"},
    {"lang": "ko", "text": "소리가 안 들려요", "translation_ko": "소리가 안 들려요", "roman": "so-ri-ga an deul-lyeo-yo"},
    {"lang": "ko", "text": "마이크가 꺼져 있어요", "translation_ko": "마이크가 꺼져 있어요", "roman": "ma-i-keu-ga kkeo-jyeo i-sseo-yo"},
    {"lang": "ko", "text": "질문 있으신가요", "translation_ko": "질문 있으신가요", "roman": "jil-mun i-sseu-sin-ga-yo"},
    {"lang": "ko", "text": "자료 공유해 드리겠습니다", "translation_ko": "자료 공유해 드리겠습니다", "roman": "ja-ryo gong-yu-hae deu-ri-get-seum-ni-da"},
    {"lang": "ko", "text": "잠시 후에 다시 연락드리겠습니다", "translation_ko": "잠시 후에 다시 연락드리겠습니다", "roman": "jam-si hu-e da-si yeol-lak-deu-ri-get-seum-ni-da"},
    {"lang": "ko", "text": "오늘도 고생 많으셨습니다", "translation_ko": "오늘도 고생 많으셨습니다", "roman": "o-neul-do go-saeng ma-neu-syeot-seum-ni-da"},
    {"lang": "ko", "text": "먼저 들어가 보겠습니다", "translation_ko": "먼저 들어가 보겠습니다", "roman": "meon-jeo deu-reo-ga bo-get-seum-ni-da"},
    {"lang": "ko", "text": "시간 괜찮으세요", "translation_ko": "시간 괜찮으세요", "roman": "si-gan gwaen-cha-neu-se-yo"},
    # Korean — Medical, Transit & Daily Life
    {"lang": "ko", "text": "머리가 아파요", "translation_ko": "머리가 아파요", "roman": "meo-ri-ga a-pa-yo"},
    {"lang": "ko", "text": "목이 많이 아파요", "translation_ko": "목이 많이 아파요", "roman": "mo-gi ma-ni a-pa-yo"},
    {"lang": "ko", "text": "약국이 어디에 있나요", "translation_ko": "약국이 어디에 있나요", "roman": "yak-gu-gi eo-di-e in-na-yo"},
    {"lang": "ko", "text": "지하철역이 어디예요", "translation_ko": "지하철역이 어디예요", "roman": "ji-ha-cheol-yeo-gi eo-di-ye-yo"},
    {"lang": "ko", "text": "여기서 내려 주세요", "translation_ko": "여기서 내려 주세요", "roman": "yeo-gi-seo nae-ryeo ju-se-yo"},
    {"lang": "ko", "text": "얼마나 걸리나요", "translation_ko": "얼마나 걸리나요", "roman": "eol-ma-na geol-li-na-yo"},
    {"lang": "ko", "text": "천천히 가 주세요", "translation_ko": "천천히 가 주세요", "roman": "cheon-cheon-hi ga ju-se-yo"},
    {"lang": "ko", "text": "연락 주세요", "translation_ko": "연락 주세요", "roman": "yeol-lak ju-se-yo"},
    {"lang": "ko", "text": "조심히 들어가세요", "translation_ko": "조심히 들어가세요", "roman": "jo-sim-hi deu-reo-ga-se-yo"},
    {"lang": "ko", "text": "오랜만이에요", "translation_ko": "오랜만이에요", "roman": "o-raen-ma-ni-e-yo"},
    {"lang": "ko", "text": "생일 축하합니다", "translation_ko": "생일 축하합니다", "roman": "saeng-il chuk-ha-ham-ni-da"},
    {"lang": "ko", "text": "화이팅", "translation_ko": "화이팅", "roman": "hwa-i-ting"},
    # English — Everyday & Conversational
    {"lang": "en", "text": "Hello", "translation_ko": "안녕하세요", "roman": "hə-loʊ"},
    {"lang": "en", "text": "Hello, nice to meet you", "translation_ko": "안녕하세요, 만나서 반갑습니다", "roman": "hə-loʊ naɪs tu miːt juː"},
    {"lang": "en", "text": "Nice to meet you", "translation_ko": "만나서 반갑습니다", "roman": "naɪs tu miːt juː"},
    {"lang": "en", "text": "Thank you very much", "translation_ko": "대단히 감사합니다", "roman": "θæŋk juː vɛ-ri mʌtʃ"},
    {"lang": "en", "text": "Thank you", "translation_ko": "감사합니다", "roman": "θæŋk juː"},
    {"lang": "en", "text": "How are you doing", "translation_ko": "잘 지내시나요", "roman": "haʊ ɑːr juː duː-ɪŋ"},
    {"lang": "en", "text": "How are you today", "translation_ko": "오늘 어떠신가요", "roman": "haʊ ɑːr juː tə-deɪ"},
    {"lang": "en", "text": "I am doing fine", "translation_ko": "잘 지내고 있습니다", "roman": "aɪ æm duː-ɪŋ faɪn"},
    {"lang": "en", "text": "Please help me", "translation_ko": "제발 도와주세요", "roman": "pliːz hɛlp miː"},
    {"lang": "en", "text": "Can you help me", "translation_ko": "도와주실 수 있나요", "roman": "kæn juː hɛlp miː"},
    {"lang": "en", "text": "Excuse me", "translation_ko": "실례합니다", "roman": "ɪk-skjuːz miː"},
    {"lang": "en", "text": "Good morning", "translation_ko": "좋은 아침입니다", "roman": "ɡʊd mɔːr-nɪŋ"},
    {"lang": "en", "text": "Good afternoon", "translation_ko": "안녕하세요 (오후 인사)", "roman": "ɡʊd æf-tər-nuːn"},
    {"lang": "en", "text": "Good evening", "translation_ko": "좋은 저녁입니다", "roman": "ɡʊd iːv-nɪŋ"},
    {"lang": "en", "text": "Good night", "translation_ko": "안녕히 주무세요", "roman": "ɡʊd naɪt"},
    {"lang": "en", "text": "See you later", "translation_ko": "나중에 봐요", "roman": "siː juː leɪ-tər"},
    {"lang": "en", "text": "See you tomorrow", "translation_ko": "내일 봐요", "roman": "siː juː tə-mɑː-roʊ"},
    {"lang": "en", "text": "Goodbye", "translation_ko": "안녕히 가세요", "roman": "ɡʊd-baɪ"},
    {"lang": "en", "text": "I love you", "translation_ko": "사랑해요", "roman": "aɪ lʌv juː"},
    {"lang": "en", "text": "What is your name", "translation_ko": "이름이 무엇인가요", "roman": "wʌt ɪz jʊər neɪm"},
    {"lang": "en", "text": "What time is it", "translation_ko": "지금 몇 시인가요", "roman": "wʌt taɪm ɪz ɪt"},
    {"lang": "en", "text": "Where are you going", "translation_ko": "어디 가시나요", "roman": "wɛər ɑːr juː ɡoʊ-ɪŋ"},
    {"lang": "en", "text": "Where is the bathroom", "translation_ko": "화장실이 어디인가요", "roman": "wɛər ɪz ðə bæθ-ruːm"},
    {"lang": "en", "text": "How much is this", "translation_ko": "이거 얼마인가요", "roman": "haʊ mʌtʃ ɪz ðɪs"},
    {"lang": "en", "text": "Have a nice day", "translation_ko": "좋은 하루 보내세요", "roman": "hæv ə naɪs deɪ"},
    {"lang": "en", "text": "I am very happy", "translation_ko": "저는 정말 기뻐요", "roman": "aɪ æm vɛ-ri hæ-pi"},
    {"lang": "en", "text": "Can you hear me", "translation_ko": "제 말 들리시나요", "roman": "kæn juː hɪər miː"},
    {"lang": "en", "text": "Wait a minute please", "translation_ko": "잠시만 기다려 주세요", "roman": "weɪt ə mɪ-nɪt pliːz"},
    {"lang": "en", "text": "Yes I understand", "translation_ko": "네 이해했습니다", "roman": "jɛs aɪ ʌn-dər-stænd"},
    {"lang": "en", "text": "I do not know", "translation_ko": "잘 모르겠습니다", "roman": "aɪ duː nɑːt noʊ"},
    {"lang": "en", "text": "Welcome everyone", "translation_ko": "모두 환영합니다", "roman": "wɛl-kʌm ɛv-ri-wʌn"},
    {"lang": "en", "text": "I am sorry", "translation_ko": "죄송합니다", "roman": "aɪ æm sɑː-ri"},
    {"lang": "en", "text": "No problem", "translation_ko": "문제없습니다", "roman": "noʊ prɑː-bləm"},
    {"lang": "en", "text": "Are you ready", "translation_ko": "준비되셨나요", "roman": "ɑːr juː rɛ-di"},
    {"lang": "en", "text": "Five four three two one", "translation_ko": "5, 4, 3, 2, 1", "roman": "faɪv fɔːr θriː tuː wʌn"},
    {"lang": "en", "text": "One two three four five", "translation_ko": "1, 2, 3, 4, 5", "roman": "wʌn tuː θriː fɔːr faɪv"},
    # Japanese
    {"lang": "ja", "text": "こんにちは", "translation_ko": "안녕하세요", "roman": "ko-n-ni-chi-wa"},
    {"lang": "ja", "text": "おはようございます", "translation_ko": "좋은 아침입니다", "roman": "o-ha-yo-u go-za-i-ma-su"},
    {"lang": "ja", "text": "ありがとうございます", "translation_ko": "감사합니다", "roman": "a-ri-ga-to-u go-za-i-ma-su"},
    {"lang": "ja", "text": "すみません", "translation_ko": "죄송합니다 / 실례합니다", "roman": "su-mi-ma-se-n"},
    {"lang": "ja", "text": "はじめまして", "translation_ko": "처음 뵙겠습니다", "roman": "ha-ji-me-ma-shi-te"},
    {"lang": "ja", "text": "よろしくお願いします", "translation_ko": "잘 부탁드립니다", "roman": "yo-ro-shi-ku o-ne-ga-i-shi-ma-su"},
    {"lang": "ja", "text": "さようなら", "translation_ko": "안녕히 가세요", "roman": "sa-yo-u-na-ra"},
    {"lang": "ja", "text": "おやすみなさい", "translation_ko": "안녕히 주무세요", "roman": "o-ya-su-mi-na-sa-i"},
    {"lang": "ja", "text": "お願いします", "translation_ko": "부탁드립니다", "roman": "o-ne-ga-i-shi-ma-su"},
    {"lang": "ja", "text": "大丈夫です", "translation_ko": "괜찮습니다", "roman": "da-i-jo-u-bu de-su", "kana": "だいじょうぶです"},
    {"lang": "ja", "text": "わかりました", "translation_ko": "알겠습니다", "roman": "wa-ka-ri-ma-shi-ta"},
    {"lang": "ja", "text": "助けてください", "translation_ko": "도와주세요", "roman": "ta-su-ke-te ku-da-sa-i", "kana": "たすけてください"},
    # Chinese
    {"lang": "zh", "text": "你好", "translation_ko": "안녕하세요", "roman": "nǐ hǎo"},
    {"lang": "zh", "text": "您好", "translation_ko": "안녕하세요 (존칭)", "roman": "nín hǎo"},
    {"lang": "zh", "text": "很高兴认识你", "translation_ko": "만나서 반갑습니다", "roman": "hěn gāo xìng rèn shi nǐ"},
    {"lang": "zh", "text": "非常感谢", "translation_ko": "대단히 감사합니다", "roman": "fēi cháng gǎn xiè"},
    {"lang": "zh", "text": "谢谢你", "translation_ko": "감사합니다", "roman": "xiè xie nǐ"},
    {"lang": "zh", "text": "对不起", "translation_ko": "죄송합니다", "roman": "duì bu qǐ"},
    {"lang": "zh", "text": "没关系", "translation_ko": "괜찮습니다", "roman": "méi guān xi"},
    {"lang": "zh", "text": "早上好", "translation_ko": "좋은 아침입니다", "roman": "zǎo shang hǎo"},
    {"lang": "zh", "text": "请等一下", "translation_ko": "잠시만 기다려 주세요", "roman": "qǐng děng yī xià"},
    {"lang": "zh", "text": "请帮帮我", "translation_ko": "도와주세요", "roman": "qǐng bāng bang wǒ"},
    {"lang": "zh", "text": "多少钱", "translation_ko": "얼마인가요", "roman": "duō shǎo qián"},
    {"lang": "zh", "text": "再见", "translation_ko": "안녕히 계세요", "roman": "zài jiàn"},
    # Spanish
    {"lang": "es", "text": "Hola, mucho gusto", "translation_ko": "안녕하세요, 만나서 반갑습니다", "roman": "o-la mu-cho gus-to"},
    {"lang": "es", "text": "Muchas gracias", "translation_ko": "정말 감사합니다", "roman": "mu-chas gra-cias"},
    {"lang": "es", "text": "Buenos días", "translation_ko": "좋은 아침입니다", "roman": "bue-nos dí-as"},
    {"lang": "es", "text": "Buenas tardes", "translation_ko": "안녕하세요 (오후 인사)", "roman": "bue-nas tar-des"},
    {"lang": "es", "text": "Por favor", "translation_ko": "부탁합니다", "roman": "por fa-vor"},
    {"lang": "es", "text": "¿Cómo estás?", "translation_ko": "어떻게 지내시나요", "roman": "co-mo es-tás"},
    {"lang": "es", "text": "Lo siento mucho", "translation_ko": "정말 죄송합니다", "roman": "lo sien-to mu-cho"},
    {"lang": "es", "text": "Necesito ayuda", "translation_ko": "도움이 필요합니다", "roman": "ne-ce-si-to a-yu-da"},
    {"lang": "es", "text": "Hasta luego", "translation_ko": "나중에 봐요", "roman": "has-ta lue-go"},
    {"lang": "es", "text": "¿Cuánto cuesta?", "translation_ko": "얼마인가요", "roman": "cuán-to cues-ta"},
]


def _build_compiled_lexicon() -> list[dict[str, Any]]:
    compiled: list[dict[str, Any]] = []
    for item in _RAW_LEXICON:
        lang = item["lang"]
        src = item.get("kana") or item["text"]
        g2v = compile_phrase_g2v(src, lang=lang, roman=item.get("roman", ""))
        if not g2v["seq"]:
            continue
        compiled.append({
            "lang": lang,
            "text": item["text"],
            "translation_ko": item["translation_ko"],
            "roman": item.get("roman", ""),
            "is_custom": False,
            **g2v,
        })
    return compiled


COMPILED_LEXICON: list[dict[str, Any]] = _build_compiled_lexicon()


_DOMAIN_TOPIC_RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("카페", "커피", "음료", "주문"), ("아메리카노", "라떼", "커피", "포장", "매장", "계산", "영수증", "주문", "물 좀")),
    (("식당", "음식", "식사", "점심", "저녁"), ("점심", "먹", "식사", "메뉴판", "계산", "물 좀", "배고파")),
    (("회의", "업무", "회사", "발표", "화상", "줌"), ("회의", "화면", "마이크", "소리", "질문", "자료", "확인", "시작", "고생", "수고")),
    (("병원", "약국", "건강", "통증", "증상"), ("아파", "약국", "도와", "괜찮")),
    (("교통", "택시", "길", "위치", "여행"), ("어디", "지하철", "내려", "걸리", "화장실", "사진")),
    (("인사", "소개", "만남"), ("안녕", "반갑", "오랜만", "지내", "부탁", "감사", "고맙")),
    (("테스트", "발음", "모음", "숫자"), ("아 에 이 오 우", "아 이 우 에 오", "가 나 다", "하나 둘", "테스트")),
]


def _is_pure_domain_label(text: str) -> bool:
    norm = text.strip()
    if len(norm) > 10:
        return False
    for topics, _ in _DOMAIN_TOPIC_RULES:
        if any(norm == t or norm == f"{t} 상황" or norm == f"{t} 대화" or norm == f"{t} 주문" for t in topics):
            return True
    return False


def score_domain_hint_bonus(phrase_text: str, context_hint: str) -> float:
    """Return a small prior bonus when phrase_text matches a user's domain/topic hint."""
    hint = (context_hint or "").strip().lower()
    if not hint:
        return 0.0
    for topics, targets in _DOMAIN_TOPIC_RULES:
        if any(t in hint for t in topics):
            if any(tg in phrase_text for tg in targets):
                return 0.055
    return 0.0


def parse_custom_candidates(context_hint: str, default_lang: str = "auto") -> list[dict[str, Any]]:
    """Extract optional user-supplied candidate phrases from context_hint.

    Supports:
    - Comma, slash, pipe, or semicolon-separated candidate phrases
    - Explicit `후보: A, B` prefix
    - Single target phrase entered directly (when not a short domain label like '카페 주문')
    """
    raw = (context_hint or "").strip()
    if not raw:
        return []

    # Strip optional prefix like "후보:" or "candidates:"
    cleaned = re.sub(r"^(후보\s*문장|후보|선택지|문장|candidates?)\s*[:：]\s*", "", raw, flags=re.IGNORECASE)
    parts = [p.strip(" \"'“”‘’") for p in re.split(r"[,/|;\n]+", cleaned) if p.strip(" \"'“”‘’")]

    is_explicit_list = len(parts) >= 2 or cleaned != raw
    if not is_explicit_list:
        # If the user entered a single concrete utterance (not a generic topic tag), compile it too
        if len(parts) == 1 and len(parts[0]) >= 2 and not _is_pure_domain_label(parts[0]):
            custom_weight = 0.68
        else:
            return []
    else:
        custom_weight = 1.0

    out: list[dict[str, Any]] = []
    for phrase in parts[:24]:
        if len(phrase) < 2:
            continue
        has_hangul = any(0xAC00 <= ord(c) <= 0xD7A3 for c in phrase)
        has_kana = any(0x3040 <= ord(c) <= 0x30FF for c in phrase)
        lang = "ko" if has_hangul else ("ja" if has_kana else (default_lang if default_lang != "auto" else "en"))
        g2v = compile_phrase_g2v(phrase, lang=lang)
        if not g2v["seq"]:
            continue
        out.append({
            "lang": lang,
            "text": phrase,
            "translation_ko": phrase,
            "roman": "",
            "is_custom": True,
            "custom_weight": custom_weight,
            **g2v,
        })
    return out


def soft_posterior_dtw_similarity(
    active_posteriors: np.ndarray,
    ref_idxs: list[int],
) -> float:
    """Continuous DTW similarity in [0, 1] between frame posteriors (T, 8) and ref viseme indices.

    Uses soft confusion similarity `S = posteriors @ SIM_MATRIX` so boundary
    frames between e.g. OPEN and SPREAD incur smooth partial costs instead of
    quantization cliffs. Asymmetric step weights allow multi-frame vowel holds.
    """
    t_len = int(active_posteriors.shape[0])
    m_len = len(ref_idxs)
    if t_len == 0 or m_len == 0:
        return 0.0

    # Subsample very long frame sequences to <= 48 steps for fast O(T*M) DTW
    if t_len > 48:
        pick = np.linspace(0, t_len - 1, 48).round().astype(int)
        post = active_posteriors[pick]
        t_len = 48
    else:
        post = active_posteriors

    # Soft affinity of each frame t to each of the 8 viseme classes: (T, 8)
    affinities = np.clip(post @ SIM_MATRIX, 1e-4, 1.0)
    # Local cost matrix C[t, j] in [0, 1] for matching frame t to ref token j
    ref_aff = affinities[:, ref_idxs]  # (T, M)
    cost_mat = 1.0 - np.power(ref_aff, 0.75)

    dp = np.full((t_len, m_len), 1e9, dtype=np.float32)
    dp[0, 0] = float(cost_mat[0, 0])

    # Allow slight slack at start/end frames
    for i in range(1, t_len):
        dp[i, 0] = dp[i - 1, 0] + float(cost_mat[i, 0]) * 0.75
    for j in range(1, m_len):
        dp[0, j] = dp[0, j - 1] + float(cost_mat[0, j]) * 1.15

    for i in range(1, t_len):
        for j in range(1, m_len):
            c = float(cost_mat[i, j])
            # Horizontal (frame hold on same phoneme): cheap (0.72 * c)
            # Diagonal (advance both frame & phoneme): standard (1.0 * c)
            # Vertical (skip a reference phoneme in 1 frame): penalized (1.22 * c + 0.12)
            dp[i, j] = min(
                dp[i - 1, j - 1] + c,
                dp[i - 1, j] + c * 0.72,
                dp[i, j - 1] + c * 1.22 + 0.12,
            )

    norm_denom = t_len * 0.78 + m_len * 0.36
    avg_cost = float(dp[t_len - 1, m_len - 1]) / max(norm_denom, 1.0)
    return float(max(0.05, min(0.99, 1.0 - avg_cost)))


def discrete_nw_similarity(obs_seq: list[str], ref_seq: list[str]) -> float:
    """Normalized Needleman-Wunsch similarity over discrete viseme sequences."""
    n, m = len(obs_seq), len(ref_seq)
    if n == 0 or m == 0:
        return 0.0
    gap = 0.62
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap
    for j in range(1, m + 1):
        dp[0][j] = j * gap
    for i in range(1, n + 1):
        ia = VISEME_TO_IDX.get(obs_seq[i - 1], -1)
        for j in range(1, m + 1):
            ib = VISEME_TO_IDX.get(ref_seq[j - 1], -1)
            sub = 0.0 if ia == ib else (1.0 - float(SIM_MATRIX[ia, ib]) if ia >= 0 and ib >= 0 else 1.0)
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub,
                dp[i - 1][j] + gap,
                dp[i][j - 1] + gap,
            )
    dist = dp[n][m] / max(n, m)
    return float(max(0.05, min(0.99, 1.0 - dist)))


def anchor_prosody_consistency(
    obs_syllables: int,
    obs_bi_count: int,
    obs_ld_present: bool,
    obs_rd_count: int,
    entry: dict[str, Any],
) -> float:
    """Score articulatory anchor agreement (syllable count, bilabial stops, labiodentals, rounding)."""
    ref_syl = max(1, int(entry["syllables"]))
    obs_syl = max(1, obs_syllables)

    # Video aperture peaks often merge fast unstressed syllables (~0.55x..1.05x of phonological syllables)
    expected_peaks = max(1.0, ref_syl * 0.68)
    syl_diff = abs(obs_syl - expected_peaks) / max(expected_peaks, 2.0)
    syl_sim = math.exp(-0.85 * (syl_diff ** 2))

    # Bilabial anchor check (/m, b, p/ closures are among the most visually salient anchors)
    ref_bi = int(entry["bilabial_count"])
    bi_diff = abs(obs_bi_count - ref_bi)
    bi_sim = math.exp(-0.38 * bi_diff)
    if ref_bi == 0 and obs_bi_count >= 2:
        bi_sim *= 0.72
    elif ref_bi >= 2 and obs_bi_count == 0:
        bi_sim *= 0.68

    # Labiodental check (/f, v/)
    ref_ld = int(entry["labiodental_count"]) > 0
    if obs_ld_present and ref_ld:
        ld_sim = 1.0
    elif not obs_ld_present and not ref_ld:
        ld_sim = 0.94
    elif obs_ld_present and not ref_ld:
        ld_sim = 0.55
    else:
        ld_sim = 0.76

    # Rounding presence check (/o, u, w/)
    ref_rd = int(entry["round_count"])
    rd_sim = 1.0 if (obs_rd_count > 0) == (ref_rd > 0) else 0.74

    return float(0.42 * syl_sim + 0.34 * bi_sim + 0.14 * ld_sim + 0.10 * rd_sim)


_KO_SYLLABLE_DRAFT_MAP: dict[tuple[str, str], str] = {
    (S_BI, S_OP): "마/바",
    (S_BI, S_SP): "미/비",
    (S_BI, S_RD): "모/보",
    (S_BI, S_CU): "므/브",
    (S_DA, S_OP): "나/사/다",
    (S_DA, S_SP): "니/시/네",
    (S_DA, S_RD): "노/소/도",
    (S_DA, S_CU): "스/드/느",
    (S_PR, S_OP): "자/차",
    (S_PR, S_SP): "지/시/치",
    (S_PR, S_RD): "주/조/초",
    (S_LD, S_OP): "파(fa)",
    (S_LD, S_SP): "피(fi/ve)",
    (S_LD, S_RD): "포(fo)",
    ("", S_OP): "아/하",
    ("", S_SP): "이/에",
    ("", S_RD): "오/우",
    ("", S_CU): "으",
    ("", S_PR): "쉬/추",
}


def reconstruct_syllable_draft(
    frames: list[dict[str, Any]],
    peak_indices: list[int],
) -> str:
    """Reconstruct a syllable-by-syllable visual articulatory Hangul/phonetic draft around detected peaks."""
    if not frames:
        return ""
    if not peak_indices:
        # Fallback to dominant non-SIL visemes
        vis = [f.get("viseme", "SIL") for f in frames if f.get("viseme", "SIL") != "SIL"]
        if not vis:
            return ""
        collapsed = _collapse_consecutive(vis)[:8]
        return " - ".join(_KO_SYLLABLE_DRAFT_MAP.get(("", v), "아/어") for v in collapsed)

    drafts: list[str] = []
    n = len(frames)
    for idx_pos, pk in enumerate(peak_indices[:14]):
        prev_bound = peak_indices[idx_pos - 1] + 1 if idx_pos > 0 else max(0, pk - 5)
        onset_start = max(prev_bound, pk - 4)
        next_bound = peak_indices[idx_pos + 1] if idx_pos + 1 < len(peak_indices) else min(n, pk + 5)
        coda_end = min(next_bound, pk + 4)

        # Find strongest consonant onset immediately preceding the aperture peak
        onset = ""
        for k in range(onset_start, pk):
            vk = frames[k].get("viseme", "SIL")
            if vk in (S_BI, S_LD, S_PR, S_DA):
                onset = vk
                if vk in (S_BI, S_LD):
                    break

        # Determine vowel quality at peak window [pk-1 .. pk+1]
        win = frames[max(0, pk - 1) : min(n, pk + 2)]
        avg_puck = float(np.mean([w.get("pucker_score", 0.0) for w in win]))
        avg_spr = float(np.mean([w.get("spread_score", 0.0) for w in win]))
        avg_mar = float(np.mean([w.get("mar", 0.0) for w in win]))
        if avg_puck >= 0.38:
            nucleus = S_PR if (avg_mar < 0.12 and avg_spr > 0.2) else S_RD
        elif avg_spr >= 0.32 and avg_mar < 0.26:
            nucleus = S_SP
        elif avg_mar < 0.115:
            nucleus = S_CU
        else:
            nucleus = S_OP

        base_syl = _KO_SYLLABLE_DRAFT_MAP.get((onset, nucleus)) or _KO_SYLLABLE_DRAFT_MAP.get(("", nucleus), "아/어")

        # Check if followed by a clear bilabial closure before next peak
        has_bi_coda = any(frames[k].get("viseme") == S_BI for k in range(pk + 1, coda_end))
        if has_bi_coda:
            base_syl = f"{base_syl}(+ㅁ/ㅂ)"
        drafts.append(f"[{base_syl}]")

    return " ".join(drafts)
