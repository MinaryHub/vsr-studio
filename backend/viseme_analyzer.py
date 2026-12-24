"""Viseme segmentation, syllable prosody metrics, and local phonotactic/DTW estimator."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from backend.lip_tracker import encode_roi_thumbnail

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

# Short aliases for concise lexicon transcription
S_BI = "BILABIAL"
S_LD = "LABIODENTAL"
S_RD = "ROUND_VOWEL"
S_OP = "OPEN_VOWEL"
S_SP = "SPREAD_VOWEL"
S_CU = "CLOSE_UNROUNDED"
S_PR = "PALATAL_ROUND"
S_DA = "DENTAL_ALVEOLAR"

# Confusion costs between distinct viseme classes (lower = more homophene-like)
_PARTIAL_COST: dict[tuple[str, str], float] = {
    (S_RD, S_PR): 0.40,
    (S_PR, S_RD): 0.40,
    (S_SP, S_DA): 0.42,
    (S_DA, S_SP): 0.42,
    (S_CU, S_DA): 0.38,
    (S_DA, S_CU): 0.38,
    (S_CU, S_SP): 0.45,
    (S_SP, S_CU): 0.45,
    (S_OP, S_SP): 0.55,
    (S_SP, S_OP): 0.55,
    (S_OP, S_DA): 0.58,
    (S_DA, S_OP): 0.58,
    (S_BI, S_LD): 0.42,
    (S_LD, S_BI): 0.42,
    (S_LD, S_DA): 0.52,
    (S_DA, S_LD): 0.52,
    (S_RD, S_OP): 0.62,
    (S_OP, S_RD): 0.62,
}

# Multilingual viseme phrase lexicon (~62 everyday utterances)
VISEME_LEXICON: list[dict[str, Any]] = [
    # Korean
    {"lang": "ko", "text": "안녕하세요", "translation_ko": "안녕하세요", "roman": "an-nyeong-ha-se-yo", "seq": [S_OP, S_DA, S_OP, S_OP, S_SP, S_DA, S_SP, S_RD]},
    {"lang": "ko", "text": "안녕하세요 반갑습니다", "translation_ko": "안녕하세요 반갑습니다", "roman": "an-nyeong-ha-se-yo ban-gap-seum-ni-da", "seq": [S_OP, S_DA, S_OP, S_SP, S_RD, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "감사합니다", "translation_ko": "감사합니다", "roman": "gam-sa-ham-ni-da", "seq": [S_OP, S_BI, S_DA, S_OP, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "고맙습니다", "translation_ko": "고맙습니다", "roman": "go-map-seum-ni-da", "seq": [S_RD, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "죄송합니다", "translation_ko": "죄송합니다", "roman": "joe-song-ham-ni-da", "seq": [S_PR, S_SP, S_RD, S_OP, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "미안합니다", "translation_ko": "미안합니다", "roman": "mi-an-ham-ni-da", "seq": [S_BI, S_SP, S_OP, S_DA, S_OP, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "반갑습니다", "translation_ko": "반갑습니다", "roman": "ban-gap-seum-ni-da", "seq": [S_BI, S_OP, S_DA, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "도와주세요", "translation_ko": "도와주세요", "roman": "do-wa-ju-se-yo", "seq": [S_DA, S_RD, S_OP, S_PR, S_RD, S_DA, S_SP, S_RD]},
    {"lang": "ko", "text": "사랑합니다", "translation_ko": "사랑합니다", "roman": "sa-rang-ham-ni-da", "seq": [S_DA, S_OP, S_DA, S_OP, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "잠시만 기다려 주세요", "translation_ko": "잠시만 기다려 주세요", "roman": "jam-si-man gi-da-ryeo ju-se-yo", "seq": [S_DA, S_OP, S_BI, S_SP, S_BI, S_OP, S_SP, S_OP, S_PR, S_RD, S_SP, S_RD]},
    {"lang": "ko", "text": "네 알겠습니다", "translation_ko": "네 알겠습니다", "roman": "ne al-get-seum-ni-da", "seq": [S_DA, S_SP, S_OP, S_SP, S_DA, S_CU, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "이거 얼마예요", "translation_ko": "이거 얼마예요", "roman": "i-geo eol-ma-ye-yo", "seq": [S_SP, S_OP, S_BI, S_OP, S_SP, S_RD]},
    {"lang": "ko", "text": "어디로 가야 하나요", "translation_ko": "어디로 가야 하나요", "roman": "eo-di-ro ga-ya ha-na-yo", "seq": [S_OP, S_SP, S_RD, S_OP, S_DA, S_OP, S_RD]},
    {"lang": "ko", "text": "좋은 하루 보내세요", "translation_ko": "좋은 하루 보내세요", "roman": "jo-eun ha-ru bo-nae-se-yo", "seq": [S_RD, S_CU, S_OP, S_RD, S_BI, S_RD, S_SP, S_RD]},
    {"lang": "ko", "text": "오늘 날씨가 좋네요", "translation_ko": "오늘 날씨가 좋네요", "roman": "o-neul nal-ssi-ga jon-ne-yo", "seq": [S_RD, S_CU, S_OP, S_SP, S_OP, S_RD, S_SP, S_RD]},
    {"lang": "ko", "text": "천천히 말씀해 주세요", "translation_ko": "천천히 말씀해 주세요", "roman": "cheon-cheon-hi mal-sseum-hae ju-se-yo", "seq": [S_PR, S_OP, S_PR, S_SP, S_BI, S_OP, S_CU, S_BI, S_OP, S_RD, S_SP, S_RD]},
    {"lang": "ko", "text": "잘 지내셨어요", "translation_ko": "잘 지내셨어요", "roman": "jal ji-nae-syeot-seo-yo", "seq": [S_DA, S_OP, S_SP, S_OP, S_DA, S_OP, S_RD]},
    {"lang": "ko", "text": "지금 몇 시예요", "translation_ko": "지금 몇 시예요", "roman": "ji-geum myeot si-ye-yo", "seq": [S_SP, S_CU, S_BI, S_OP, S_SP, S_RD]},
    {"lang": "ko", "text": "여기 있어요", "translation_ko": "여기 있어요", "roman": "yeo-gi it-seo-yo", "seq": [S_OP, S_SP, S_DA, S_OP, S_RD]},
    {"lang": "ko", "text": "괜찮습니다", "translation_ko": "괜찮습니다", "roman": "gwaen-chan-seum-ni-da", "seq": [S_RD, S_SP, S_OP, S_CU, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "실례합니다", "translation_ko": "실례합니다", "roman": "sil-lye-ham-ni-da", "seq": [S_DA, S_SP, S_OP, S_BI, S_SP, S_OP]},
    {"lang": "ko", "text": "다시 말해 주세요", "translation_ko": "다시 말해 주세요", "roman": "da-si mal-hae ju-se-yo", "seq": [S_DA, S_OP, S_SP, S_BI, S_OP, S_PR, S_RD, S_SP, S_RD]},
    {"lang": "ko", "text": "밥 먹었어요", "translation_ko": "밥 먹었어요", "roman": "bap meo-geo-sseo-yo", "seq": [S_BI, S_OP, S_BI, S_OP, S_DA, S_OP, S_RD]},
    {"lang": "ko", "text": "조심하세요", "translation_ko": "조심하세요", "roman": "jo-sim-ha-se-yo", "seq": [S_RD, S_SP, S_BI, S_OP, S_DA, S_SP, S_RD]},
    {"lang": "ko", "text": "만나서 반갑습니다", "translation_ko": "만나서 반갑습니다", "roman": "man-na-seo ban-gap-seum-ni-da", "seq": [S_BI, S_OP, S_DA, S_OP, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP]},
    # English
    {"lang": "en", "text": "Hello", "translation_ko": "안녕하세요", "roman": "hə-loʊ", "seq": [S_OP, S_DA, S_RD]},
    {"lang": "en", "text": "Hello, nice to meet you", "translation_ko": "안녕하세요, 만나서 반갑습니다", "roman": "hə-loʊ naɪs tu miːt juː", "seq": [S_OP, S_RD, S_DA, S_OP, S_SP, S_RD, S_BI, S_SP, S_DA, S_RD]},
    {"lang": "en", "text": "Thank you very much", "translation_ko": "대단히 감사합니다", "roman": "θæŋk juː vɛ-ri mʌtʃ", "seq": [S_DA, S_OP, S_RD, S_LD, S_SP, S_BI, S_OP, S_PR]},
    {"lang": "en", "text": "How are you doing", "translation_ko": "잘 지내시나요", "roman": "haʊ ɑːr juː duː-ɪŋ", "seq": [S_OP, S_RD, S_OP, S_RD, S_DA, S_RD, S_SP]},
    {"lang": "en", "text": "Please help me", "translation_ko": "제발 도와주세요", "roman": "pliːz hɛlp miː", "seq": [S_BI, S_SP, S_DA, S_OP, S_BI, S_SP]},
    {"lang": "en", "text": "Excuse me", "translation_ko": "실례합니다", "roman": "ɪk-skjuːz miː", "seq": [S_SP, S_DA, S_RD, S_BI, S_SP]},
    {"lang": "en", "text": "Good morning", "translation_ko": "좋은 아침입니다", "roman": "ɡʊd mɔːr-nɪŋ", "seq": [S_RD, S_DA, S_BI, S_RD, S_DA, S_SP]},
    {"lang": "en", "text": "Good afternoon", "translation_ko": "안녕하세요 (오후 인사)", "roman": "ɡʊd æf-tər-nuːn", "seq": [S_RD, S_OP, S_LD, S_DA, S_RD]},
    {"lang": "en", "text": "See you later", "translation_ko": "나중에 봐요", "roman": "siː juː leɪ-tər", "seq": [S_DA, S_SP, S_RD, S_SP, S_OP]},
    {"lang": "en", "text": "I love you", "translation_ko": "사랑해요", "roman": "aɪ lʌv juː", "seq": [S_OP, S_SP, S_DA, S_OP, S_LD, S_RD]},
    {"lang": "en", "text": "What is your name", "translation_ko": "이름이 무엇인가요", "roman": "wʌt ɪz jʊər neɪm", "seq": [S_RD, S_OP, S_SP, S_RD, S_DA, S_SP, S_BI]},
    {"lang": "en", "text": "Where are you going", "translation_ko": "어디 가시나요", "roman": "wɛər ɑːr juː ɡoʊ-ɪŋ", "seq": [S_RD, S_OP, S_RD, S_RD, S_SP]},
    {"lang": "en", "text": "Have a nice day", "translation_ko": "좋은 하루 보내세요", "roman": "hæv ə naɪs deɪ", "seq": [S_OP, S_LD, S_OP, S_DA, S_OP, S_SP]},
    {"lang": "en", "text": "I am very happy", "translation_ko": "저는 정말 기뻐요", "roman": "aɪ æm vɛ-ri hæ-pi", "seq": [S_OP, S_BI, S_LD, S_OP, S_SP, S_OP, S_BI, S_SP]},
    {"lang": "en", "text": "Can you hear me", "translation_ko": "제 말 들리시나요", "roman": "kæn juː hɪər miː", "seq": [S_OP, S_DA, S_RD, S_SP, S_BI, S_SP]},
    {"lang": "en", "text": "Wait a minute please", "translation_ko": "잠시만 기다려 주세요", "roman": "weɪt ə mɪ-nɪt pliːz", "seq": [S_RD, S_SP, S_BI, S_SP, S_DA, S_BI, S_SP]},
    {"lang": "en", "text": "Yes I understand", "translation_ko": "네 이해했습니다", "roman": "jɛs aɪ ʌn-dər-stænd", "seq": [S_SP, S_DA, S_OP, S_DA, S_OP]},
    {"lang": "en", "text": "Welcome everyone", "translation_ko": "모두 환영합니다", "roman": "wɛl-kʌm ɛv-ri-wʌn", "seq": [S_RD, S_OP, S_BI, S_OP, S_LD, S_SP, S_RD, S_OP]},
    {"lang": "en", "text": "I am sorry", "translation_ko": "죄송합니다", "roman": "aɪ æm sɑː-ri", "seq": [S_OP, S_BI, S_DA, S_OP, S_SP]},
    {"lang": "en", "text": "Five four three two one", "translation_ko": "5, 4, 3, 2, 1", "roman": "faɪv fɔːr θriː tuː wʌn", "seq": [S_LD, S_OP, S_LD, S_RD, S_SP, S_RD, S_RD, S_OP]},
    # Japanese
    {"lang": "ja", "text": "こんにちは", "translation_ko": "안녕하세요", "roman": "ko-n-ni-chi-wa", "seq": [S_RD, S_DA, S_SP, S_PR, S_OP]},
    {"lang": "ja", "text": "おはようございます", "translation_ko": "좋은 아침입니다", "roman": "o-ha-yo-u go-za-i-ma-su", "seq": [S_RD, S_OP, S_RD, S_OP, S_SP, S_BI, S_OP, S_CU]},
    {"lang": "ja", "text": "ありがとうございます", "translation_ko": "감사합니다", "roman": "a-ri-ga-to-u go-za-i-ma-su", "seq": [S_OP, S_SP, S_OP, S_RD, S_OP, S_SP, S_BI, S_OP, S_CU]},
    {"lang": "ja", "text": "すみません", "translation_ko": "죄송합니다 / 실례합니다", "roman": "su-mi-ma-se-n", "seq": [S_DA, S_CU, S_BI, S_SP, S_BI, S_OP, S_DA, S_SP]},
    {"lang": "ja", "text": "はじめまして", "translation_ko": "처음 뵙겠습니다", "roman": "ha-ji-me-ma-shi-te", "seq": [S_OP, S_SP, S_BI, S_SP, S_BI, S_OP, S_PR, S_SP]},
    {"lang": "ja", "text": "さようなら", "translation_ko": "안녕히 가세요", "roman": "sa-yo-u-na-ra", "seq": [S_DA, S_OP, S_RD, S_DA, S_OP]},
    {"lang": "ja", "text": "おやすみなさい", "translation_ko": "안녕히 주무세요", "roman": "o-ya-su-mi-na-sa-i", "seq": [S_RD, S_OP, S_CU, S_BI, S_SP, S_OP, S_SP]},
    {"lang": "ja", "text": "お願いします", "translation_ko": "부탁드립니다", "roman": "o-ne-ga-i-shi-ma-su", "seq": [S_RD, S_SP, S_OP, S_SP, S_PR, S_BI, S_OP, S_CU]},
    # Chinese
    {"lang": "zh", "text": "你好", "translation_ko": "안녕하세요", "roman": "nǐ hǎo", "seq": [S_DA, S_SP, S_OP, S_RD]},
    {"lang": "zh", "text": "很高兴认识你", "translation_ko": "만나서 반갑습니다", "roman": "hěn gāo xìng rèn shi nǐ", "seq": [S_OP, S_RD, S_SP, S_PR, S_SP, S_DA, S_SP]},
    {"lang": "zh", "text": "非常感谢", "translation_ko": "대단히 감사합니다", "roman": "fēi cháng gǎn xiè", "seq": [S_LD, S_SP, S_PR, S_OP, S_DA, S_SP]},
    {"lang": "zh", "text": "谢谢你", "translation_ko": "감사합니다", "roman": "xiè xie nǐ", "seq": [S_SP, S_SP, S_DA, S_SP]},
    {"lang": "zh", "text": "对不起", "translation_ko": "죄송합니다", "roman": "duì bu qǐ", "seq": [S_RD, S_SP, S_BI, S_RD, S_PR, S_SP]},
    {"lang": "zh", "text": "早上好", "translation_ko": "좋은 아침입니다", "roman": "zǎo shang hǎo", "seq": [S_DA, S_OP, S_RD, S_PR, S_OP, S_RD]},
    {"lang": "zh", "text": "请等一下", "translation_ko": "잠시만 기다려 주세요", "roman": "qǐng děng yī xià", "seq": [S_SP, S_OP, S_SP, S_OP]},
    # Spanish
    {"lang": "es", "text": "Hola, mucho gusto", "translation_ko": "안녕하세요, 만나서 반갑습니다", "roman": "o-la mu-cho gus-to", "seq": [S_RD, S_DA, S_OP, S_BI, S_RD, S_PR, S_RD, S_DA, S_RD]},
    {"lang": "es", "text": "Muchas gracias", "translation_ko": "정말 감사합니다", "roman": "mu-chas gra-cias", "seq": [S_BI, S_RD, S_PR, S_OP, S_DA, S_SP, S_OP]},
    {"lang": "es", "text": "Buenos días", "translation_ko": "좋은 아침입니다", "roman": "bue-nos dí-as", "seq": [S_BI, S_RD, S_SP, S_RD, S_DA, S_SP, S_OP]},
    {"lang": "es", "text": "Por favor", "translation_ko": "부탁합니다", "roman": "por fa-vor", "seq": [S_BI, S_RD, S_LD, S_OP, S_LD, S_RD]},
    {"lang": "es", "text": "¿Cómo estás?", "translation_ko": "어떻게 지내시나요", "roman": "co-mo es-tás", "seq": [S_RD, S_BI, S_RD, S_SP, S_DA, S_OP]},
]


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return _PARTIAL_COST.get((a, b), 1.0)


def _weighted_edit_distance(obs: list[str], ref: list[str]) -> float:
    """Normalized Needleman-Wunsch / Levenshtein distance over viseme tokens."""
    n, m = len(obs), len(ref)
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return 1.0
    gap = 0.65
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap
    for j in range(1, m + 1):
        dp[0][j] = j * gap
    for i in range(1, n + 1):
        oi = obs[i - 1]
        for j in range(1, m + 1):
            rj = ref[j - 1]
            dp[i][j] = min(
                dp[i - 1][j - 1] + _sub_cost(oi, rj),
                dp[i - 1][j] + gap,
                dp[i][j - 1] + gap,
            )
    return dp[n][m] / max(n, m)


def _classify_frame_visemes(frames: list[dict[str, Any]]) -> list[str]:
    """Classify each frame into a viseme label using speaker-adaptive thresholds."""
    detected = [f for f in frames if f["detected"]]
    if not detected:
        return ["SIL"] * len(frames)

    mars = np.array([f["mar"] for f in detected], dtype=np.float32)
    p15 = float(np.percentile(mars, 15))
    p50 = float(np.percentile(mars, 50))
    p85 = float(np.percentile(mars, 85))
    mar_max = float(np.max(mars))
    mar_span = max(mar_max - p15, 0.05)

    # Adaptive openness cutoff so subtle speakers still yield open vs closed vowels
    open_thresh = max(0.14, p15 + 0.50 * mar_span)
    spread_min_mar = max(0.06, p15 + 0.16 * mar_span)
    sil_mar = min(0.055, p15 + 0.08 * mar_span)

    raw_labels: list[str] = []
    for i, f in enumerate(frames):
        if not f["detected"]:
            raw_labels.append("SIL")
            continue

        mar = f["mar"]
        pucker = f["pucker_score"]
        spread = f["spread_score"]
        bilabial = f["bilabial_score"]
        labiodental = f["labiodental_score"]
        jaw = f["jaw_open"]
        vel = f["velocity"]

        # Detect local closure valley flanked by open neighbors (classic /p, b, m/)
        prev_mar = frames[i - 1]["mar"] if i > 0 and frames[i - 1]["detected"] else mar
        next_mar = frames[i + 1]["mar"] if i + 1 < len(frames) and frames[i + 1]["detected"] else mar
        prev2_mar = frames[i - 2]["mar"] if i > 1 and frames[i - 2]["detected"] else prev_mar
        next2_mar = frames[i + 2]["mar"] if i + 2 < len(frames) and frames[i + 2]["detected"] else next_mar
        flanked_by_open = (max(prev_mar, prev2_mar) > sil_mar + 0.035) or (max(next_mar, next2_mar) > sil_mar + 0.035)

        if labiodental >= 0.42 and 0.025 <= mar <= 0.18 and pucker < 0.36:
            label = "LABIODENTAL"
        elif bilabial >= 0.52 and mar < 0.068 and flanked_by_open:
            label = "BILABIAL"
        elif mar <= sil_mar and vel < 0.14 and pucker < 0.32 and not flanked_by_open:
            label = "SIL"
        elif mar <= sil_mar and vel < 0.09 and pucker < 0.28:
            label = "SIL"
        elif pucker >= 0.42 and mar <= open_thresh * 1.12:
            if mar < 0.115 and spread > 0.18:
                label = "PALATAL_ROUND"
            else:
                label = "ROUND_VOWEL"
        elif mar >= open_thresh or (jaw >= 0.42 and pucker < 0.38):
            if spread >= 0.48 and mar < max(0.29, p85 + 0.03):
                label = "SPREAD_VOWEL"
            else:
                label = "OPEN_VOWEL"
        elif pucker >= 0.32 and mar >= 0.065:
            label = "PALATAL_ROUND" if mar < 0.13 else "ROUND_VOWEL"
        elif mar >= spread_min_mar and spread >= 0.26:
            label = "SPREAD_VOWEL"
        elif 0.042 <= mar <= 0.125 and pucker < 0.22 and spread >= 0.12:
            label = "CLOSE_UNROUNDED"
        elif mar < 0.062 and flanked_by_open and bilabial >= 0.32:
            label = "BILABIAL"
        elif mar > sil_mar + 0.015 or vel >= 0.10:
            label = "DENTAL_ALVEOLAR"
        else:
            label = "SIL"
        raw_labels.append(label)

    # 3-frame mode smoothing while preserving brief crisp BILABIAL closures
    smoothed = list(raw_labels)
    for i in range(1, len(raw_labels) - 1):
        if raw_labels[i] == "BILABIAL" and raw_labels[i - 1] != "SIL" and raw_labels[i + 1] != "SIL":
            continue
        if raw_labels[i] == "LABIODENTAL":
            continue
        window = [raw_labels[i - 1], raw_labels[i], raw_labels[i + 1]]
        most_common, count = Counter(window).most_common(1)[0]
        if count >= 2:
            smoothed[i] = most_common

    # Collapse very short isolated SIL islands (< 0.16s) inside active speech
    fps_est = 24.0
    if len(frames) >= 2 and frames[1]["t"] > frames[0]["t"]:
        fps_est = 1.0 / (frames[1]["t"] - frames[0]["t"])
    min_sil_frames = max(4, int(round(0.16 * fps_est)))

    i = 0
    while i < len(smoothed):
        if smoothed[i] == "SIL":
            j = i
            while j < len(smoothed) and smoothed[j] == "SIL":
                j += 1
            if i > 0 and j < len(smoothed) and (j - i) < min_sil_frames:
                # Reclassify brief mid-speech closure as BILABIAL if bilabial score peaks, else Dental/Alveolar
                seg_bi = max(frames[k]["bilabial_score"] for k in range(i, j))
                repl = "BILABIAL" if seg_bi >= 0.35 else "DENTAL_ALVEOLAR"
                for k in range(i, j):
                    smoothed[k] = repl
            i = j
        else:
            i += 1

    return smoothed


def _detect_syllable_peaks(frames: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Find syllable-like aperture peaks in smoothed MAR + jaw_open envelope."""
    n = len(frames)
    if n < 3:
        return {"syllable_count": 0, "syllable_rate_hz": 0.0, "isochrony_cv": 0.0, "active_speech_sec": 0.0, "peak_times": []}

    dt = max(frames[1]["t"] - frames[0]["t"], 1e-3)
    env = np.array([f["mar"] + 0.35 * f["jaw_open"] if f["detected"] else 0.0 for f in frames], dtype=np.float32)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    smooth_env = np.convolve(env, kernel, mode="same")

    active_mask = np.array([lbl != "SIL" for lbl in labels], dtype=bool)
    active_speech_sec = float(np.sum(active_mask) * dt)
    if active_speech_sec <= 0.05:
        return {"syllable_count": 0, "syllable_rate_hz": 0.0, "isochrony_cv": 0.0, "active_speech_sec": 0.0, "peak_times": []}

    active_vals = smooth_env[active_mask]
    baseline = float(np.percentile(active_vals, 25))
    peak_floor = baseline + max(0.035, (float(np.max(active_vals)) - baseline) * 0.22)
    min_gap_frames = max(2, int(round(0.14 / dt)))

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
    """Evenly align estimated utterance words across active viseme segments."""
    if not active_segments:
        return []
    words = [w for w in text.replace(",", " ").replace("?", " ").replace(".", " ").split() if w.strip()]
    if not words:
        words = [text]

    aligned: list[dict[str, Any]] = []
    seg_count = len(active_segments)
    word_count = len(words)
    for idx, seg in enumerate(active_segments):
        word_idx = min(word_count - 1, int(idx * word_count / max(seg_count, 1)))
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
) -> dict[str, Any]:
    """Run viseme segmentation, prosody analysis, and local language/phrase estimation."""
    labels = _classify_frame_visemes(frames)
    for f, lbl in zip(frames, labels):
        f["viseme"] = lbl

    # Merge consecutive frames into timed segments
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
            conf = min(0.93, 0.56 + min(duration_sec, 0.4) * 0.45 + min(summary.get("detected_ratio", 0.5), 1.0) * 0.18)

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

    # Non-SIL viseme sequence for DTW & phonotactic language scoring
    active_segments = [s for s in segments if s["viseme"] != "SIL"]
    # Collapse ultra-brief single-frame transition artifacts when building the DTW sequence
    # while keeping crisp BILABIAL/LABIODENTAL closures.
    dtw_seq: list[str] = []
    for s in active_segments:
        v = s["viseme"]
        if v in ("DENTAL_ALVEOLAR", "CLOSE_UNROUNDED") and s["duration_sec"] < 0.07:
            continue
        if dtw_seq and dtw_seq[-1] == v:
            continue
        dtw_seq.append(v)
    obs_seq = dtw_seq if dtw_seq else [s["viseme"] for s in active_segments]

    total_active_frames = max(sum(1 for l in labels if l != "SIL"), 1)
    viseme_counts = Counter(l for l in labels if l != "SIL")
    viseme_ratios = {k: round(viseme_counts.get(k, 0) / total_active_frames, 4) for k in VISEME_META if k != "SIL"}

    # Compute articulatory language logits
    ld_ratio = viseme_ratios.get("LABIODENTAL", 0.0)
    rd_ratio = viseme_ratios.get("ROUND_VOWEL", 0.0)
    cu_ratio = viseme_ratios.get("CLOSE_UNROUNDED", 0.0)
    op_ratio = viseme_ratios.get("OPEN_VOWEL", 0.0)
    sp_ratio = viseme_ratios.get("SPREAD_VOWEL", 0.0)
    bi_ratio = viseme_ratios.get("BILABIAL", 0.0)
    pr_ratio = viseme_ratios.get("PALATAL_ROUND", 0.0)
    spread_max = float(summary.get("spread_max", 0.0))
    pucker_max = float(summary.get("pucker_max", 0.0))
    cv = prosody["isochrony_cv"]

    # Base priors balanced across major languages
    logits: dict[str, float] = {
        "ko": 0.90,
        "en": 0.85,
        "ja": 0.50,
        "zh": 0.45,
        "es": 0.40,
    }
    reasons: list[str] = []

    if ld_ratio >= 0.05 or summary.get("labiodental_max", 0.0) >= 0.52:
        logits["en"] += 1.45
        logits["es"] += 0.65
        logits["zh"] += 0.55
        logits["ko"] -= 0.70
        logits["ja"] -= 0.85
        reasons.append(f"순치 마찰음(f/v) 조음 흔적(프레임 비율 {ld_ratio*100:.1f}%)이 뚜렷해 영어·중국어·스페인어 가능성이 높습니다.")
    else:
        logits["ko"] += 0.35
        logits["ja"] += 0.25
        reasons.append("뚜렷한 순치 마찰음(f/v)이 관찰되지 않아 한국어·일본어 등 비순치 언어권과 부합합니다.")

    if cu_ratio >= 0.08:
        logits["ko"] += 0.85
        logits["ja"] += 0.30
        reasons.append(f"입술을 당기지 않고 좁게 유지하는 평순 고모음('으' 계열, {cu_ratio*100:.1f}%) 패턴이 감지되었습니다.")

    if cv <= 0.34 and prosody["syllable_count"] >= 3:
        logits["ko"] += 0.65
        logits["ja"] += 0.50
        logits["es"] += 0.30
        reasons.append(f"음절 간격 변동계수(CV={cv:.2f})가 비교적 균일해 음절박자 언어(한국어·일본어 등) 리듬에 가깝습니다.")
    elif cv >= 0.36 and prosody["syllable_count"] >= 3:
        logits["en"] += 0.90
        reasons.append(f"음절 간격 변동계수(CV={cv:.2f})가 높아 강세박자 언어(영어 등)의 리듬 특성을 보입니다.")

    if sp_ratio >= 0.24 and spread_max >= 0.75 and pucker_max >= 0.85:
        logits["en"] += 1.05
        reasons.append(f"강한 평순 펼침(Spread 최대 {spread_max:.2f}, 비율 {sp_ratio*100:.1f}%)과 원순 오므림(Pucker 최대 {pucker_max:.2f}) 대비가 뚜렷합니다.")
    elif rd_ratio >= 0.14 and sp_ratio >= 0.12:
        logits["ko"] += 0.30
        logits["zh"] += 0.25
        reasons.append(f"원순 모음({rd_ratio*100:.1f}%)과 평순 모음({sp_ratio*100:.1f}%)의 교차 전환이 활발합니다.")

    if bi_ratio >= 0.13:
        logits["ko"] += 0.50
        logits["en"] += 0.10
        reasons.append(f"양순 폐쇄음(ㅁ/ㅂ/ㅍ · p/b/m) 접촉 구간({bi_ratio*100:.1f}%)이 반복적으로 나타납니다.")

    if pr_ratio >= 0.04:
        logits["en"] += 0.30
        logits["zh"] += 0.30

    if op_ratio >= 0.30:
        logits["es"] += 0.20
        if spread_max < 0.72:
            logits["ko"] += 0.25

    # Match observed viseme sequence against multilingual lexicon to refine language & speech estimate
    lex_matches: list[dict[str, Any]] = []
    if obs_seq:
        for entry in VISEME_LEXICON:
            dist = _weighted_edit_distance(obs_seq, entry["seq"])
            sim = max(0.05, 1.0 - dist)
            len_ratio = min(len(obs_seq), len(entry["seq"])) / max(len(obs_seq), len(entry["seq"]))
            score = sim * 0.80 + len_ratio * 0.20
            lex_matches.append({
                "lang": entry["lang"],
                "text": entry["text"],
                "translation_ko": entry["translation_ko"],
                "roman": entry["roman"],
                "seq_len": len(entry["seq"]),
                "dtw_similarity": round(score, 4),
            })
        best_by_lang: dict[str, float] = {}
        for m in lex_matches:
            lg = m["lang"]
            best_by_lang[lg] = max(best_by_lang.get(lg, 0.0), m["dtw_similarity"])
        for lg, best_sim in best_by_lang.items():
            logits[lg] += best_sim * 1.45

    if language_hint in LANG_META:
        logits[language_hint] += 2.6
        reasons.insert(0, f"사용자가 지정한 언어 힌트({LANG_META[language_hint]['name_ko']})를 우선 가중 반영했습니다.")

    probs = _softmax_dict(logits)
    ranked_langs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    primary_lang_code, primary_lang_prob = ranked_langs[0]

    # Pick top speech candidates prioritized by top languages + DTW similarity
    if obs_seq:
        def candidate_score(item: dict[str, Any]) -> float:
            lang_w = probs.get(item["lang"], 0.1)
            return item["dtw_similarity"] * 0.72 + lang_w * 0.45

        ranked_phrases = sorted(lex_matches, key=candidate_score, reverse=True)
        seen_texts: set[str] = set()
        unique_candidates: list[dict[str, Any]] = []
        for item in ranked_phrases:
            if item["text"] in seen_texts:
                continue
            seen_texts.add(item["text"])
            unique_candidates.append({
                "text": item["text"],
                "language_code": item["lang"],
                "language_name_ko": LANG_META[item["lang"]]["name_ko"],
                "translation_ko": item["translation_ko"],
                "roman": item["roman"],
                "confidence": round(min(0.89, max(0.24, candidate_score(item))), 2),
                "dtw_similarity": item["dtw_similarity"],
            })
            if len(unique_candidates) >= 4:
                break

        best = unique_candidates[0]
        phonetic_reading = _reconstruct_phonetic_string(active_segments)
        mar_range = summary.get("mar_range", 0.0)
        mar_max = summary.get("mar_max", 0.0)
        is_low_speech = (
            mar_range < 0.045
            or ((op_ratio + sp_ratio) < 0.05 and mar_max < 0.19)
            or (prosody["syllable_count"] <= 1 and mar_max < 0.16)
        )

        if is_low_speech:
            primary_text = "입 움직임이 매우 작거나 무발화 상태로 추정됩니다"
            translation_ko = primary_text
            speech_conf = 0.28
            notes = (
                "영상 전반에 걸쳐 명확한 개구·평순 모음 움직임이 감지되지 않았습니다(MAR 최대 "
                f"{mar_max:.3f}). 정면에서 입모양을 또렷하게 발음한 영상이나 Gemini API 키를 연결해 재분석해 보세요."
            )
            aligned = _align_phrase_to_segments("무발화", active_segments[:4])
            alternatives = []
        else:
            primary_text = best["text"]
            translation_ko = best["translation_ko"]
            speech_conf = best["confidence"]
            notes = (
                "로컬 MediaPipe 3D 비젬 동역학과 다국어 비젬 사전(DTW 편집 거리)으로 추정한 후보입니다. "
                "임의의 자유 문장이나 고정밀 문맥 추론이 필요하면 우측 상단 'AI 엔진 설정'에서 Gemini API 키를 연결하세요."
            )
            aligned = _align_phrase_to_segments(primary_text, active_segments)
            alternatives = unique_candidates[1:4]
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
        "confidence": round(speech_conf, 2),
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
    }
