/* VSR Studio — Browser-Side MediaPipe WASM + 3D Lip Kinematics + Viseme DTW Engine
 *
 * Used automatically on Vercel (where heavy Python OpenCV/MediaPipe/ffmpeg binaries
 * are unavailable). Processes videos 100% client-side with zero audio decoding.
 */

(function () {
  "use strict";

  const MEDIAPIPE_ESM_URL =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
  const MEDIAPIPE_WASM_URL =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
  const MODEL_URL = "/models/face_landmarker.task";

  const OUTER_LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
  ];
  const INNER_LIP_INDICES = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
  ];
  const KEY_BLENDSHAPES = [
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
  ];

  const VISEME_META = {
    SIL: { label_ko: "휴지/무발화", short_ko: "휴지", phonemes_ko: "-", phonemes_en: "sil", syllable_ko: "", color: "#64748B" },
    BILABIAL: { label_ko: "양순 폐쇄음", short_ko: "양순음", phonemes_ko: "ㅁ / ㅂ / ㅍ", phonemes_en: "p / b / m", syllable_ko: "ㅁ/ㅂ", color: "#B45309" },
    LABIODENTAL: { label_ko: "순치 마찰음", short_ko: "순치음", phonemes_ko: "(외래) f / v", phonemes_en: "f / v", syllable_ko: "ㅍ/ㅂ(f/v)", color: "#BE123C" },
    ROUND_VOWEL: { label_ko: "원순 모음", short_ko: "원순 모음", phonemes_ko: "오 / 우 / 워", phonemes_en: "o / u / w", syllable_ko: "오/우", color: "#0F6A73" },
    OPEN_VOWEL: { label_ko: "개구 저·중모음", short_ko: "개구 모음", phonemes_ko: "아 / 어 / 애", phonemes_en: "ɑ / ʌ / æ", syllable_ko: "아/어", color: "#D97706" },
    SPREAD_VOWEL: { label_ko: "평순 전설모음", short_ko: "평순 모음", phonemes_ko: "이 / 에", phonemes_en: "i / e", syllable_ko: "이/에", color: "#0284C7" },
    CLOSE_UNROUNDED: { label_ko: "평순 고모음", short_ko: "평순 고모음", phonemes_ko: "으", phonemes_en: "ɯ / ɨ", syllable_ko: "으", color: "#4F46E5" },
    PALATAL_ROUND: { label_ko: "경구개 원순음", short_ko: "경구개음", phonemes_ko: "쉬 / 추 / 쥬", phonemes_en: "ʃ / tʃ / dʒ / r", syllable_ko: "쉬/추", color: "#7C3AED" },
    DENTAL_ALVEOLAR: { label_ko: "치조·설단음", short_ko: "치조음", phonemes_ko: "ㄴ / ㄷ / ㅅ / ㅈ / ㄹ", phonemes_en: "t / d / s / z / n / l", syllable_ko: "ㄴ/ㅅ/ㄷ", color: "#059669" },
  };

  const LANG_META = {
    ko: { name_ko: "한국어", name_en: "Korean", bcp47: "ko-KR" },
    en: { name_ko: "영어", name_en: "English", bcp47: "en-US" },
    ja: { name_ko: "일본어", name_en: "Japanese", bcp47: "ja-JP" },
    zh: { name_ko: "중국어", name_en: "Chinese", bcp47: "zh-CN" },
    es: { name_ko: "스페인어", name_en: "Spanish", bcp47: "es-ES" },
    fr: { name_ko: "프랑스어", name_en: "French", bcp47: "fr-FR" },
    de: { name_ko: "독일어", name_en: "German", bcp47: "de-DE" },
  };

  const S_BI = "BILABIAL";
  const S_LD = "LABIODENTAL";
  const S_RD = "ROUND_VOWEL";
  const S_OP = "OPEN_VOWEL";
  const S_SP = "SPREAD_VOWEL";
  const S_CU = "CLOSE_UNROUNDED";
  const S_PR = "PALATAL_ROUND";
  const S_DA = "DENTAL_ALVEOLAR";

  const PARTIAL_COST = {
    "ROUND_VOWEL|PALATAL_ROUND": 0.4,
    "PALATAL_ROUND|ROUND_VOWEL": 0.4,
    "SPREAD_VOWEL|DENTAL_ALVEOLAR": 0.42,
    "DENTAL_ALVEOLAR|SPREAD_VOWEL": 0.42,
    "CLOSE_UNROUNDED|DENTAL_ALVEOLAR": 0.38,
    "DENTAL_ALVEOLAR|CLOSE_UNROUNDED": 0.38,
    "CLOSE_UNROUNDED|SPREAD_VOWEL": 0.45,
    "SPREAD_VOWEL|CLOSE_UNROUNDED": 0.45,
    "OPEN_VOWEL|SPREAD_VOWEL": 0.55,
    "SPREAD_VOWEL|OPEN_VOWEL": 0.55,
    "OPEN_VOWEL|DENTAL_ALVEOLAR": 0.58,
    "DENTAL_ALVEOLAR|OPEN_VOWEL": 0.58,
    "BILABIAL|LABIODENTAL": 0.42,
    "LABIODENTAL|BILABIAL": 0.42,
    "LABIODENTAL|DENTAL_ALVEOLAR": 0.52,
    "DENTAL_ALVEOLAR|LABIODENTAL": 0.52,
    "ROUND_VOWEL|OPEN_VOWEL": 0.62,
    "OPEN_VOWEL|ROUND_VOWEL": 0.62,
  };

  const VISEME_LEXICON = [
    // Korean
    { lang: "ko", text: "안녕하세요", translation_ko: "안녕하세요", roman: "an-nyeong-ha-se-yo", seq: [S_OP, S_DA, S_OP, S_OP, S_SP, S_DA, S_SP, S_RD] },
    { lang: "ko", text: "안녕하세요 반갑습니다", translation_ko: "안녕하세요 반갑습니다", roman: "an-nyeong-ha-se-yo ban-gap-seum-ni-da", seq: [S_OP, S_DA, S_OP, S_SP, S_RD, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "감사합니다", translation_ko: "감사합니다", roman: "gam-sa-ham-ni-da", seq: [S_OP, S_BI, S_DA, S_OP, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "고맙습니다", translation_ko: "고맙습니다", roman: "go-map-seum-ni-da", seq: [S_RD, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "죄송합니다", translation_ko: "죄송합니다", roman: "joe-song-ham-ni-da", seq: [S_PR, S_SP, S_RD, S_OP, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "미안합니다", translation_ko: "미안합니다", roman: "mi-an-ham-ni-da", seq: [S_BI, S_SP, S_OP, S_DA, S_OP, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "반갑습니다", translation_ko: "반갑습니다", roman: "ban-gap-seum-ni-da", seq: [S_BI, S_OP, S_DA, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "도와주세요", translation_ko: "도와주세요", roman: "do-wa-ju-se-yo", seq: [S_DA, S_RD, S_OP, S_PR, S_RD, S_DA, S_SP, S_RD] },
    { lang: "ko", text: "사랑합니다", translation_ko: "사랑합니다", roman: "sa-rang-ham-ni-da", seq: [S_DA, S_OP, S_DA, S_OP, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "잠시만 기다려 주세요", translation_ko: "잠시만 기다려 주세요", roman: "jam-si-man gi-da-ryeo ju-se-yo", seq: [S_DA, S_OP, S_BI, S_SP, S_BI, S_OP, S_SP, S_OP, S_PR, S_RD, S_SP, S_RD] },
    { lang: "ko", text: "네 알겠습니다", translation_ko: "네 알겠습니다", roman: "ne al-get-seum-ni-da", seq: [S_DA, S_SP, S_OP, S_SP, S_DA, S_CU, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "이거 얼마예요", translation_ko: "이거 얼마예요", roman: "i-geo eol-ma-ye-yo", seq: [S_SP, S_OP, S_BI, S_OP, S_SP, S_RD] },
    { lang: "ko", text: "어디로 가야 하나요", translation_ko: "어디로 가야 하나요", roman: "eo-di-ro ga-ya ha-na-yo", seq: [S_OP, S_SP, S_RD, S_OP, S_DA, S_OP, S_RD] },
    { lang: "ko", text: "좋은 하루 보내세요", translation_ko: "좋은 하루 보내세요", roman: "jo-eun ha-ru bo-nae-se-yo", seq: [S_RD, S_CU, S_OP, S_RD, S_BI, S_RD, S_SP, S_RD] },
    { lang: "ko", text: "오늘 날씨가 좋네요", translation_ko: "오늘 날씨가 좋네요", roman: "o-neul nal-ssi-ga jon-ne-yo", seq: [S_RD, S_CU, S_OP, S_SP, S_OP, S_RD, S_SP, S_RD] },
    { lang: "ko", text: "천천히 말씀해 주세요", translation_ko: "천천히 말씀해 주세요", roman: "cheon-cheon-hi mal-sseum-hae ju-se-yo", seq: [S_PR, S_OP, S_PR, S_SP, S_BI, S_OP, S_CU, S_BI, S_OP, S_RD, S_SP, S_RD] },
    { lang: "ko", text: "잘 지내셨어요", translation_ko: "잘 지내셨어요", roman: "jal ji-nae-syeot-seo-yo", seq: [S_DA, S_OP, S_SP, S_OP, S_DA, S_OP, S_RD] },
    { lang: "ko", text: "지금 몇 시예요", translation_ko: "지금 몇 시예요", roman: "ji-geum myeot si-ye-yo", seq: [S_SP, S_CU, S_BI, S_OP, S_SP, S_RD] },
    { lang: "ko", text: "여기 있어요", translation_ko: "여기 있어요", roman: "yeo-gi it-seo-yo", seq: [S_OP, S_SP, S_DA, S_OP, S_RD] },
    { lang: "ko", text: "괜찮습니다", translation_ko: "괜찮습니다", roman: "gwaen-chan-seum-ni-da", seq: [S_RD, S_SP, S_OP, S_CU, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "실례합니다", translation_ko: "실례합니다", roman: "sil-lye-ham-ni-da", seq: [S_DA, S_SP, S_OP, S_BI, S_SP, S_OP] },
    { lang: "ko", text: "다시 말해 주세요", translation_ko: "다시 말해 주세요", roman: "da-si mal-hae ju-se-yo", seq: [S_DA, S_OP, S_SP, S_BI, S_OP, S_PR, S_RD, S_SP, S_RD] },
    { lang: "ko", text: "밥 먹었어요", translation_ko: "밥 먹었어요", roman: "bap meo-geo-sseo-yo", seq: [S_BI, S_OP, S_BI, S_OP, S_DA, S_OP, S_RD] },
    { lang: "ko", text: "조심하세요", translation_ko: "조심하세요", roman: "jo-sim-ha-se-yo", seq: [S_RD, S_SP, S_BI, S_OP, S_DA, S_SP, S_RD] },
    { lang: "ko", text: "만나서 반갑습니다", translation_ko: "만나서 반갑습니다", roman: "man-na-seo ban-gap-seum-ni-da", seq: [S_BI, S_OP, S_DA, S_OP, S_BI, S_OP, S_BI, S_CU, S_BI, S_SP, S_OP] },
    // English
    { lang: "en", text: "Hello", translation_ko: "안녕하세요", roman: "hə-loʊ", seq: [S_OP, S_DA, S_RD] },
    { lang: "en", text: "Hello, nice to meet you", translation_ko: "안녕하세요, 만나서 반갑습니다", roman: "hə-loʊ naɪs tu miːt juː", seq: [S_OP, S_RD, S_DA, S_OP, S_SP, S_RD, S_BI, S_SP, S_DA, S_RD] },
    { lang: "en", text: "Thank you very much", translation_ko: "대단히 감사합니다", roman: "θæŋk juː vɛ-ri mʌtʃ", seq: [S_DA, S_OP, S_RD, S_LD, S_SP, S_BI, S_OP, S_PR] },
    { lang: "en", text: "How are you doing", translation_ko: "잘 지내시나요", roman: "haʊ ɑːr juː duː-ɪŋ", seq: [S_OP, S_RD, S_OP, S_RD, S_DA, S_RD, S_SP] },
    { lang: "en", text: "Please help me", translation_ko: "제발 도와주세요", roman: "pliːz hɛlp miː", seq: [S_BI, S_SP, S_DA, S_OP, S_BI, S_SP] },
    { lang: "en", text: "Excuse me", translation_ko: "실례합니다", roman: "ɪk-skjuːz miː", seq: [S_SP, S_DA, S_RD, S_BI, S_SP] },
    { lang: "en", text: "Good morning", translation_ko: "좋은 아침입니다", roman: "ɡʊd mɔːr-nɪŋ", seq: [S_RD, S_DA, S_BI, S_RD, S_DA, S_SP] },
    { lang: "en", text: "Good afternoon", translation_ko: "안녕하세요 (오후 인사)", roman: "ɡʊd æf-tər-nuːn", seq: [S_RD, S_OP, S_LD, S_DA, S_RD] },
    { lang: "en", text: "See you later", translation_ko: "나중에 봐요", roman: "siː juː leɪ-tər", seq: [S_DA, S_SP, S_RD, S_SP, S_OP] },
    { lang: "en", text: "I love you", translation_ko: "사랑해요", roman: "aɪ lʌv juː", seq: [S_OP, S_SP, S_DA, S_OP, S_LD, S_RD] },
    { lang: "en", text: "What is your name", translation_ko: "이름이 무엇인가요", roman: "wʌt ɪz jʊər neɪm", seq: [S_RD, S_OP, S_SP, S_RD, S_DA, S_SP, S_BI] },
    { lang: "en", text: "Where are you going", translation_ko: "어디 가시나요", roman: "wɛər ɑːr juː ɡoʊ-ɪŋ", seq: [S_RD, S_OP, S_RD, S_RD, S_SP] },
    { lang: "en", text: "Have a nice day", translation_ko: "좋은 하루 보내세요", roman: "hæv ə naɪs deɪ", seq: [S_OP, S_LD, S_OP, S_DA, S_OP, S_SP] },
    { lang: "en", text: "I am very happy", translation_ko: "저는 정말 기뻐요", roman: "aɪ æm vɛ-ri hæ-pi", seq: [S_OP, S_BI, S_LD, S_OP, S_SP, S_OP, S_BI, S_SP] },
    { lang: "en", text: "Can you hear me", translation_ko: "제 말 들리시나요", roman: "kæn juː hɪər miː", seq: [S_OP, S_DA, S_RD, S_SP, S_BI, S_SP] },
    { lang: "en", text: "Wait a minute please", translation_ko: "잠시만 기다려 주세요", roman: "weɪt ə mɪ-nɪt pliːz", seq: [S_RD, S_SP, S_BI, S_SP, S_DA, S_BI, S_SP] },
    { lang: "en", text: "Yes I understand", translation_ko: "네 이해했습니다", roman: "jɛs aɪ ʌn-dər-stænd", seq: [S_SP, S_DA, S_OP, S_DA, S_OP] },
    { lang: "en", text: "Welcome everyone", translation_ko: "모두 환영합니다", roman: "wɛl-kʌm ɛv-ri-wʌn", seq: [S_RD, S_OP, S_BI, S_OP, S_LD, S_SP, S_RD, S_OP] },
    { lang: "en", text: "I am sorry", translation_ko: "죄송합니다", roman: "aɪ æm sɑː-ri", seq: [S_OP, S_BI, S_DA, S_OP, S_SP] },
    { lang: "en", text: "Five four three two one", translation_ko: "5, 4, 3, 2, 1", roman: "faɪv fɔːr θriː tuː wʌn", seq: [S_LD, S_OP, S_LD, S_RD, S_SP, S_RD, S_RD, S_OP] },
    // Japanese
    { lang: "ja", text: "こんにちは", translation_ko: "안녕하세요", roman: "ko-n-ni-chi-wa", seq: [S_RD, S_DA, S_SP, S_PR, S_OP] },
    { lang: "ja", text: "おはようございます", translation_ko: "좋은 아침입니다", roman: "o-ha-yo-u go-za-i-ma-su", seq: [S_RD, S_OP, S_RD, S_OP, S_SP, S_BI, S_OP, S_CU] },
    { lang: "ja", text: "ありがとうございます", translation_ko: "감사합니다", roman: "a-ri-ga-to-u go-za-i-ma-su", seq: [S_OP, S_SP, S_OP, S_RD, S_OP, S_SP, S_BI, S_OP, S_CU] },
    { lang: "ja", text: "すみません", translation_ko: "죄송합니다 / 실례합니다", roman: "su-mi-ma-se-n", seq: [S_DA, S_CU, S_BI, S_SP, S_BI, S_OP, S_DA, S_SP] },
    { lang: "ja", text: "はじめまして", translation_ko: "처음 뵙겠습니다", roman: "ha-ji-me-ma-shi-te", seq: [S_OP, S_SP, S_BI, S_SP, S_BI, S_OP, S_PR, S_SP] },
    { lang: "ja", text: "さようなら", translation_ko: "안녕히 가세요", roman: "sa-yo-u-na-ra", seq: [S_DA, S_OP, S_RD, S_DA, S_OP] },
    // Chinese
    { lang: "zh", text: "你好", translation_ko: "안녕하세요", roman: "nǐ hǎo", seq: [S_DA, S_SP, S_OP, S_RD] },
    { lang: "zh", text: "很高兴认识你", translation_ko: "만나서 반갑습니다", roman: "hěn gāo xìng rèn shi nǐ", seq: [S_OP, S_RD, S_SP, S_PR, S_SP, S_DA, S_SP] },
    { lang: "zh", text: "非常感谢", translation_ko: "대단히 감사합니다", roman: "fēi cháng gǎn xiè", seq: [S_LD, S_SP, S_PR, S_OP, S_DA, S_SP] },
    { lang: "zh", text: "谢谢你", translation_ko: "감사합니다", roman: "xiè xie nǐ", seq: [S_SP, S_SP, S_DA, S_SP] },
    { lang: "zh", text: "对不起", translation_ko: "죄송합니다", roman: "duì bu qǐ", seq: [S_RD, S_SP, S_BI, S_RD, S_PR, S_SP] },
    // Spanish
    { lang: "es", text: "Hola, mucho gusto", translation_ko: "안녕하세요, 만나서 반갑습니다", roman: "o-la mu-cho gus-to", seq: [S_RD, S_DA, S_OP, S_BI, S_RD, S_PR, S_RD, S_DA, S_RD] },
    { lang: "es", text: "Muchas gracias", translation_ko: "정말 감사합니다", roman: "mu-chas gra-cias", seq: [S_BI, S_RD, S_PR, S_OP, S_DA, S_SP, S_OP] },
    { lang: "es", text: "Buenos días", translation_ko: "좋은 아침입니다", roman: "bue-nos dí-as", seq: [S_BI, S_RD, S_SP, S_RD, S_DA, S_SP, S_OP] },
    { lang: "es", text: "Por favor", translation_ko: "부탁합니다", roman: "por fa-vor", seq: [S_BI, S_RD, S_LD, S_OP, S_LD, S_RD] },
    { lang: "es", text: "¿Cómo estás?", translation_ko: "어떻게 지내시나요", roman: "co-mo es-tás", seq: [S_RD, S_BI, S_RD, S_SP, S_DA, S_OP] },
  ];

  let visionModulePromise = null;

  function clamp01(v) {
    return Math.max(0, Math.min(1, v));
  }

  function dist2d(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  }

  function round(v, d = 4) {
    const p = 10 ** d;
    return Math.round(v * p) / p;
  }

  function percentile(arr, p) {
    if (!arr.length) return 0;
    const sorted = [...arr].sort((a, b) => a - b);
    const idx = (p / 100) * (sorted.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function mean(arr) {
    return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
  }

  function std(arr) {
    if (arr.length < 2) return 0;
    const m = mean(arr);
    return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / arr.length);
  }

  function softmaxDict(scores) {
    const maxS = Math.max(...Object.values(scores));
    const exps = {};
    let total = 0;
    for (const [k, v] of Object.entries(scores)) {
      const e = Math.exp(v - maxS);
      exps[k] = e;
      total += e;
    }
    const out = {};
    for (const [k, v] of Object.entries(exps)) {
      out[k] = round(v / (total || 1), 4);
    }
    return out;
  }

  async function loadVisionModule() {
    if (!visionModulePromise) {
      visionModulePromise = import(MEDIAPIPE_ESM_URL);
    }
    return visionModulePromise;
  }

  async function createLandmarker() {
    const { FaceLandmarker, FilesetResolver } = await loadVisionModule();
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    const baseOpts = {
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      minFaceDetectionConfidence: 0.35,
      minFacePresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    };
    try {
      return await FaceLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        ...baseOpts,
      });
    } catch {
      return await FaceLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
        ...baseOpts,
      });
    }
  }

  async function loadVideoElement(sourceUrl) {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.crossOrigin = "anonymous";
    video.src = sourceUrl;

    await new Promise((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error("브라우저에서 영상을 디코딩할 수 없습니다. MP4(H.264) 또는 WebM 형식을 권장합니다."));
      };
      const cleanup = () => {
        video.removeEventListener("loadedmetadata", onLoaded);
        video.removeEventListener("error", onError);
      };
      video.addEventListener("loadedmetadata", onLoaded);
      video.addEventListener("error", onError);
      video.load();
    });

    // Handle MediaRecorder WebM blobs that initially report Infinity duration
    if (!Number.isFinite(video.duration) || video.duration <= 0) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 1200);
        const onSeeked = () => {
          clearTimeout(timer);
          video.removeEventListener("seeked", onSeeked);
          video.currentTime = 0;
          resolve();
        };
        video.addEventListener("seeked", onSeeked);
        video.currentTime = 1e6;
      });
    }

    return video;
  }

  async function seekVideo(video, t) {
    const target = Math.max(0, Math.min(video.duration || t, t));
    if (Math.abs((video.currentTime || 0) - target) < 0.008 && video.readyState >= 2) {
      return;
    }
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        video.removeEventListener("seeked", finish);
        resolve();
      };
      const timer = setTimeout(finish, 900);
      video.addEventListener("seeked", finish);
      video.currentTime = target;
    });
  }

  function cropAlignedMouthRoiDataUrl(srcCanvas, lms, outW = 160, outH = 112) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    let sumX = 0;
    let sumY = 0;
    let minX = w;
    let maxX = 0;
    let minY = h;
    let maxY = 0;
    for (const idx of OUTER_LIP_INDICES) {
      const px = lms[idx].x * w;
      const py = lms[idx].y * h;
      sumX += px;
      sumY += py;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    const cx = sumX / OUTER_LIP_INDICES.length;
    const cy = sumY / OUTER_LIP_INDICES.length;
    const lipW = maxX - minX;
    const lipH = maxY - minY;
    const cropW = Math.max(lipW * 1.9, lipH * 2.5, 48);
    const cropH = cropW * (outH / outW);

    const dx = (lms[263].x - lms[33].x) * w;
    const dy = (lms[263].y - lms[33].y) * h;
    const angle = Math.abs(dx) + Math.abs(dy) > 1e-3 ? Math.atan2(dy, dx) : 0;

    const roiCanvas = document.createElement("canvas");
    roiCanvas.width = outW;
    roiCanvas.height = outH;
    const ctx = roiCanvas.getContext("2d");
    ctx.fillStyle = "#14171A";
    ctx.fillRect(0, 0, outW, outH);

    ctx.save();
    ctx.translate(outW / 2, outH / 2);
    if (Math.abs(angle) > 0.025 && Math.abs(angle) < 0.7) {
      ctx.rotate(-angle);
    }
    const scaleX = outW / cropW;
    const scaleY = outH / cropH;
    ctx.scale(scaleX, scaleY);
    ctx.drawImage(srcCanvas, -cx, -cy);
    ctx.restore();

    return {
      canvas: roiCanvas,
      b64: roiCanvas.toDataURL("image/jpeg", 0.82).split(",")[1] || "",
    };
  }

  function buildContactSheet(roisWithTs, maxTiles = 36, cols = 6) {
    if (!roisWithTs.length) return { dataUrl: null, b64: "" };
    let chosen = roisWithTs;
    if (roisWithTs.length > maxTiles) {
      chosen = [];
      for (let i = 0; i < maxTiles; i++) {
        const idx = Math.round((i * (roisWithTs.length - 1)) / (maxTiles - 1));
        chosen.push(roisWithTs[idx]);
      }
    }
    const tileW = 160;
    const tileH = 112;
    const pad = 6;
    const rows = Math.ceil(chosen.length / cols);
    const canvas = document.createElement("canvas");
    canvas.width = cols * tileW + (cols + 1) * pad;
    canvas.height = rows * tileH + (rows + 1) * pad;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#161A1E";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    chosen.forEach((item, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = pad + c * (tileW + pad);
      const y = pad + r * (tileH + pad);
      ctx.drawImage(item.roiCanvas, x, y, tileW, tileH);

      ctx.fillStyle = "rgba(16, 20, 24, 0.85)";
      ctx.fillRect(x + 4, y + 4, 54, 18);
      ctx.fillStyle = "#F0F4F8";
      ctx.font = "11px monospace";
      ctx.fillText(`${item.t.toFixed(2)}s`, x + 8, y + 17);

      ctx.strokeStyle = "#3E4852";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, tileW - 1, tileH - 1);
    });

    const dataUrl = canvas.toDataURL("image/jpeg", 0.84);
    return { dataUrl, b64: dataUrl.split(",")[1] || "" };
  }

  function subCost(a, b) {
    if (a === b) return 0;
    return PARTIAL_COST[`${a}|${b}`] ?? 1.0;
  }

  function weightedEditDistance(obs, ref) {
    const n = obs.length;
    const m = ref.length;
    if (n === 0 && m === 0) return 0;
    if (n === 0 || m === 0) return 1;
    const gap = 0.65;
    const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
    for (let i = 1; i <= n; i++) dp[i][0] = i * gap;
    for (let j = 1; j <= m; j++) dp[0][j] = j * gap;
    for (let i = 1; i <= n; i++) {
      for (let j = 1; j <= m; j++) {
        dp[i][j] = Math.min(
          dp[i - 1][j - 1] + subCost(obs[i - 1], ref[j - 1]),
          dp[i - 1][j] + gap,
          dp[i][j - 1] + gap,
        );
      }
    }
    return dp[n][m] / Math.max(n, m);
  }

  function classifyFrameVisemes(frames, fps) {
    const detected = frames.filter((f) => f.detected);
    if (!detected.length) return frames.map(() => "SIL");

    const mars = detected.map((f) => f.mar);
    const p15 = percentile(mars, 15);
    const p85 = percentile(mars, 85);
    const marMax = Math.max(...mars);
    const marSpan = Math.max(marMax - p15, 0.05);

    const openThresh = Math.max(0.14, p15 + 0.5 * marSpan);
    const spreadMinMar = Math.max(0.06, p15 + 0.16 * marSpan);
    const silMar = Math.min(0.055, p15 + 0.08 * marSpan);

    const raw = [];
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f.detected) {
        raw.push("SIL");
        continue;
      }
      const { mar, pucker_score: pucker, spread_score: spread, bilabial_score: bilabial, labiodental_score: labiodental, jaw_open: jaw, velocity: vel } = f;
      const prevMar = i > 0 && frames[i - 1].detected ? frames[i - 1].mar : mar;
      const nextMar = i + 1 < frames.length && frames[i + 1].detected ? frames[i + 1].mar : mar;
      const prev2Mar = i > 1 && frames[i - 2].detected ? frames[i - 2].mar : prevMar;
      const next2Mar = i + 2 < frames.length && frames[i + 2].detected ? frames[i + 2].mar : nextMar;
      const flanked = Math.max(prevMar, prev2Mar) > silMar + 0.035 || Math.max(nextMar, next2Mar) > silMar + 0.035;

      let label;
      if (labiodental >= 0.42 && mar >= 0.025 && mar <= 0.18 && pucker < 0.36) label = "LABIODENTAL";
      else if (bilabial >= 0.52 && mar < 0.068 && flanked) label = "BILABIAL";
      else if (mar <= silMar && vel < 0.14 && pucker < 0.32 && !flanked) label = "SIL";
      else if (mar <= silMar && vel < 0.09 && pucker < 0.28) label = "SIL";
      else if (pucker >= 0.42 && mar <= openThresh * 1.12) label = mar < 0.115 && spread > 0.18 ? "PALATAL_ROUND" : "ROUND_VOWEL";
      else if (mar >= openThresh || (jaw >= 0.42 && pucker < 0.38)) label = spread >= 0.48 && mar < Math.max(0.29, p85 + 0.03) ? "SPREAD_VOWEL" : "OPEN_VOWEL";
      else if (pucker >= 0.32 && mar >= 0.065) label = mar < 0.13 ? "PALATAL_ROUND" : "ROUND_VOWEL";
      else if (mar >= spreadMinMar && spread >= 0.26) label = "SPREAD_VOWEL";
      else if (mar >= 0.042 && mar <= 0.125 && pucker < 0.22 && spread >= 0.12) label = "CLOSE_UNROUNDED";
      else if (mar < 0.062 && flanked && bilabial >= 0.32) label = "BILABIAL";
      else if (mar > silMar + 0.015 || vel >= 0.1) label = "DENTAL_ALVEOLAR";
      else label = "SIL";
      raw.push(label);
    }

    const smoothed = [...raw];
    for (let i = 1; i < raw.length - 1; i++) {
      if (raw[i] === "BILABIAL" && raw[i - 1] !== "SIL" && raw[i + 1] !== "SIL") continue;
      if (raw[i] === "LABIODENTAL") continue;
      const counts = {};
      for (const w of [raw[i - 1], raw[i], raw[i + 1]]) counts[w] = (counts[w] || 0) + 1;
      for (const [k, v] of Object.entries(counts)) {
        if (v >= 2) smoothed[i] = k;
      }
    }

    const minSilFrames = Math.max(3, Math.round(0.16 * fps));
    let i = 0;
    while (i < smoothed.length) {
      if (smoothed[i] === "SIL") {
        let j = i;
        while (j < smoothed.length && smoothed[j] === "SIL") j++;
        if (i > 0 && j < smoothed.length && j - i < minSilFrames) {
          let maxBi = 0;
          for (let k = i; k < j; k++) if (frames[k].bilabial_score > maxBi) maxBi = frames[k].bilabial_score;
          const repl = maxBi >= 0.35 ? "BILABIAL" : "DENTAL_ALVEOLAR";
          for (let k = i; k < j; k++) smoothed[k] = repl;
        }
        i = j;
      } else {
        i++;
      }
    }
    return smoothed;
  }

  function detectSyllablePeaks(frames, labels) {
    const n = frames.length;
    if (n < 3) return { syllable_count: 0, syllable_rate_hz: 0, isochrony_cv: 0, active_speech_sec: 0, peak_times: [] };
    const dt = Math.max(frames[1].t - frames[0].t, 0.001);
    const env = frames.map((f) => (f.detected ? f.mar + 0.35 * f.jaw_open : 0));
    const smooth = env.map((_, idx) => {
      const a = env[Math.max(0, idx - 1)];
      const b = env[idx];
      const c = env[Math.min(n - 1, idx + 1)];
      return a * 0.2 + b * 0.6 + c * 0.2;
    });
    const activeVals = [];
    for (let i = 0; i < n; i++) if (labels[i] !== "SIL") activeVals.push(smooth[i]);
    const activeSpeechSec = activeVals.length * dt;
    if (activeSpeechSec <= 0.05) {
      return { syllable_count: 0, syllable_rate_hz: 0, isochrony_cv: 0, active_speech_sec: 0, peak_times: [] };
    }
    const baseline = percentile(activeVals, 25);
    const floor = baseline + Math.max(0.035, (Math.max(...activeVals) - baseline) * 0.22);
    const minGap = Math.max(2, Math.round(0.14 / dt));
    const peaks = [];
    for (let i = 1; i < n - 1; i++) {
      if (labels[i] === "SIL") continue;
      if (smooth[i] >= smooth[i - 1] && smooth[i] >= smooth[i + 1] && smooth[i] >= floor) {
        if (!peaks.length || i - peaks[peaks.length - 1] >= minGap) peaks.push(i);
        else if (smooth[i] > smooth[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
      }
    }
    const peakTimes = peaks.map((idx) => round(frames[idx].t, 3));
    const rateHz = peaks.length / Math.max(activeSpeechSec, 0.3);
    let cv = 0.28;
    if (peakTimes.length >= 3) {
      const intervals = [];
      for (let i = 1; i < peakTimes.length; i++) intervals.push(peakTimes[i] - peakTimes[i - 1]);
      cv = std(intervals) / Math.max(mean(intervals), 0.001);
    }
    return {
      syllable_count: peaks.length,
      syllable_rate_hz: round(rateHz, 2),
      isochrony_cv: round(cv, 3),
      active_speech_sec: round(activeSpeechSec, 3),
      peak_times: peakTimes,
    };
  }

  function analyzeVisemesAndEstimate(frames, summary, roiB64ByIdx, languageHint) {
    const fps = summary.fps || 16;
    const labels = classifyFrameVisemes(frames, fps);
    frames.forEach((f, idx) => { f.viseme = labels[idx]; });

    const dt = frames.length >= 2 ? Math.max(frames[1].t - frames[0].t, 1 / fps) : 1 / fps;
    const segments = [];
    let i = 0;
    let segIdx = 0;
    while (i < frames.length) {
      const lbl = labels[i];
      let j = i;
      while (j < frames.length && labels[j] === lbl) j++;
      const chunk = frames.slice(i, j);
      const startSec = round(chunk[0].t, 3);
      const endSec = round(chunk[chunk.length - 1].t + dt, 3);
      const durSec = round(Math.max(endSec - startSec, dt), 3);
      const midFrame = chunk[Math.floor(chunk.length / 2)].frame_idx;
      const meta = VISEME_META[lbl];
      const conf = lbl === "SIL" ? 0.58 : Math.min(0.93, 0.56 + Math.min(durSec, 0.4) * 0.45 + Math.min(summary.detected_ratio, 1) * 0.18);
      segments.push({
        index: segIdx,
        start_sec: startSec,
        end_sec: endSec,
        duration_sec: durSec,
        viseme: lbl,
        label_ko: meta.label_ko,
        short_ko: meta.short_ko,
        phonemes_ko: meta.phonemes_ko,
        phonemes_en: meta.phonemes_en,
        color: meta.color,
        avg_mar: round(mean(chunk.map((c) => c.mar)), 4),
        avg_pucker: round(mean(chunk.map((c) => c.pucker_score)), 4),
        avg_spread: round(mean(chunk.map((c) => c.spread_score)), 4),
        confidence: round(conf, 2),
        thumbnail_b64: roiB64ByIdx.get(midFrame) || "",
      });
      segIdx++;
      i = j;
    }

    const prosody = detectSyllablePeaks(frames, labels);
    const activeSegments = segments.filter((s) => s.viseme !== "SIL");
    const dtwSeq = [];
    for (const s of activeSegments) {
      if ((s.viseme === "DENTAL_ALVEOLAR" || s.viseme === "CLOSE_UNROUNDED") && s.duration_sec < 0.07) continue;
      if (dtwSeq.length && dtwSeq[dtwSeq.length - 1] === s.viseme) continue;
      dtwSeq.push(s.viseme);
    }
    const obsSeq = dtwSeq.length ? dtwSeq : activeSegments.map((s) => s.viseme);

    const activeLabels = labels.filter((l) => l !== "SIL");
    const totalActive = Math.max(activeLabels.length, 1);
    const ratios = {};
    for (const k of Object.keys(VISEME_META)) {
      if (k === "SIL") continue;
      ratios[k] = round(activeLabels.filter((l) => l === k).length / totalActive, 4);
    }

    const ldR = ratios.LABIODENTAL || 0;
    const rdR = ratios.ROUND_VOWEL || 0;
    const cuR = ratios.CLOSE_UNROUNDED || 0;
    const opR = ratios.OPEN_VOWEL || 0;
    const spR = ratios.SPREAD_VOWEL || 0;
    const biR = ratios.BILABIAL || 0;
    const prR = ratios.PALATAL_ROUND || 0;
    const cv = prosody.isochrony_cv;

    const logits = { ko: 0.9, en: 0.85, ja: 0.5, zh: 0.45, es: 0.4 };
    const reasons = [];

    if (ldR >= 0.05 || (summary.labiodental_max || 0) >= 0.52) {
      logits.en += 1.45;
      logits.es += 0.65;
      logits.zh += 0.55;
      logits.ko -= 0.7;
      logits.ja -= 0.85;
      reasons.push(`순치 마찰음(f/v) 조음 흔적(프레임 비율 ${(ldR * 100).toFixed(1)}%)이 뚜렷해 영어·중국어·스페인어 가능성이 높습니다.`);
    } else {
      logits.ko += 0.35;
      logits.ja += 0.25;
      reasons.push("뚜렷한 순치 마찰음(f/v)이 관찰되지 않아 한국어·일본어 등 비순치 언어권과 부합합니다.");
    }

    if (cuR >= 0.08) {
      logits.ko += 0.85;
      logits.ja += 0.3;
      reasons.push(`입술을 당기지 않고 좁게 유지하는 평순 고모음('으' 계열, ${(cuR * 100).toFixed(1)}%) 패턴이 감지되었습니다.`);
    }

    if (cv <= 0.34 && prosody.syllable_count >= 3) {
      logits.ko += 0.65;
      logits.ja += 0.5;
      logits.es += 0.3;
      reasons.push(`음절 간격 변동계수(CV=${cv.toFixed(2)})가 비교적 균일해 음절박자 언어(한국어·일본어 등) 리듬에 가깝습니다.`);
    } else if (cv >= 0.36 && prosody.syllable_count >= 3) {
      logits.en += 0.9;
      reasons.push(`음절 간격 변동계수(CV=${cv.toFixed(2)})가 높아 강세박자 언어(영어 등)의 리듬 특성을 보입니다.`);
    }

    if (spR >= 0.24 && (summary.spread_max || 0) >= 0.75 && (summary.pucker_max || 0) >= 0.85) {
      logits.en += 1.05;
      reasons.push(`강한 평순 펼침(Spread 최대 ${summary.spread_max.toFixed(2)}, 비율 ${(spR * 100).toFixed(1)}%)과 원순 오므림(Pucker 최대 ${summary.pucker_max.toFixed(2)}) 대비가 뚜렷합니다.`);
    } else if (rdR >= 0.14 && spR >= 0.12) {
      logits.ko += 0.3;
      logits.zh += 0.25;
      reasons.push(`원순 모음(${(rdR * 100).toFixed(1)}%)과 평순 모음(${(spR * 100).toFixed(1)}%)의 교차 전환이 활발합니다.`);
    }

    if (biR >= 0.13) {
      logits.ko += 0.5;
      logits.en += 0.1;
      reasons.push(`양순 폐쇄음(ㅁ/ㅂ/ㅍ · p/b/m) 접촉 구간(${(biR * 100).toFixed(1)}%)이 반복적으로 나타납니다.`);
    }
    if (prR >= 0.04) { logits.en += 0.3; logits.zh += 0.3; }
    if (opR >= 0.3) {
      logits.es += 0.2;
      if ((summary.spread_max || 0) < 0.72) logits.ko += 0.25;
    }

    const lexMatches = [];
    if (obsSeq.length) {
      const bestByLang = {};
      for (const entry of VISEME_LEXICON) {
        const d = weightedEditDistance(obsSeq, entry.seq);
        const sim = Math.max(0.05, 1 - d);
        const lenRatio = Math.min(obsSeq.length, entry.seq.length) / Math.max(obsSeq.length, entry.seq.length);
        const score = sim * 0.8 + lenRatio * 0.2;
        lexMatches.push({ ...entry, dtw_similarity: round(score, 4) });
        bestByLang[entry.lang] = Math.max(bestByLang[entry.lang] || 0, score);
      }
      for (const [lg, bestSim] of Object.entries(bestByLang)) {
        logits[lg] += bestSim * 1.45;
      }
    }

    if (LANG_META[languageHint] && logits[languageHint] !== undefined) {
      logits[languageHint] += 2.6;
      reasons.unshift(`사용자가 지정한 언어 힌트(${LANG_META[languageHint].name_ko})를 우선 가중 반영했습니다.`);
    }

    const probs = softmaxDict(logits);
    const rankedLangs = Object.entries(probs).sort((a, b) => b[1] - a[1]);
    const [primaryCode, primaryProb] = rankedLangs[0];

    let primaryText = "감지된 발화 구간이 없습니다";
    let translationKo = primaryText;
    let phoneticReading = "(비젬 시퀀스 없음)";
    let speechConf = 0.15;
    let alternatives = [];
    let notes = "유효한 입술 움직임 구간이 감지되지 않았습니다.";
    let aligned = [];

    if (obsSeq.length) {
      const ranked = [...lexMatches].sort(
        (a, b) => b.dtw_similarity * 0.72 + (probs[b.lang] || 0.1) * 0.45 - (a.dtw_similarity * 0.72 + (probs[a.lang] || 0.1) * 0.45),
      );
      const seen = new Set();
      const unique = [];
      for (const item of ranked) {
        if (seen.has(item.text)) continue;
        seen.add(item.text);
        const cScore = item.dtw_similarity * 0.72 + (probs[item.lang] || 0.1) * 0.45;
        unique.push({
          text: item.text,
          language_code: item.lang,
          language_name_ko: LANG_META[item.lang].name_ko,
          translation_ko: item.translation_ko,
          roman: item.roman,
          confidence: round(Math.min(0.89, Math.max(0.24, cScore)), 2),
          dtw_similarity: item.dtw_similarity,
        });
        if (unique.length >= 4) break;
      }

      phoneticReading = activeSegments.map((s) => VISEME_META[s.viseme].syllable_ko).filter(Boolean).join(" · ") || "(명확한 발화 움직임 없음)";
      const isLowSpeech =
        (summary.mar_range || 0) < 0.045 ||
        ((opR + spR) < 0.05 && (summary.mar_max || 0) < 0.19) ||
        (prosody.syllable_count <= 1 && (summary.mar_max || 0) < 0.16);

      if (isLowSpeech) {
        primaryText = "입 움직임이 매우 작거나 무발화 상태로 추정됩니다";
        translationKo = primaryText;
        speechConf = 0.28;
        notes = `영상 전반에 걸쳐 명확한 개구·평순 모음 움직임이 감지되지 않았습니다(MAR 최대 ${(summary.mar_max || 0).toFixed(3)}). 정면에서 입모양을 또렷하게 발음한 영상이나 Gemini API 키를 연결해 재분석해 보세요.`;
        aligned = alignPhrase("무발화", activeSegments.slice(0, 4));
        alternatives = [];
      } else {
        primaryText = unique[0].text;
        translationKo = unique[0].translation_ko;
        speechConf = unique[0].confidence;
        notes = "브라우저 MediaPipe WASM 3D 비젬 동역학과 다국어 비젬 사전(DTW)으로 추정한 결과입니다. 자유 문장이나 고정밀 문맥 추론이 필요하면 우측 상단 'AI 엔진 설정'에서 Gemini API 키를 연결하세요.";
        aligned = alignPhrase(primaryText, activeSegments);
        alternatives = unique.slice(1, 4);
      }
    }

    return {
      viseme_segments: segments,
      prosody,
      viseme_ratios: ratios,
      language_estimation: {
        primary_code: primaryCode,
        primary_language: LANG_META[primaryCode].name_ko,
        primary_language_en: LANG_META[primaryCode].name_en,
        bcp47: LANG_META[primaryCode].bcp47,
        confidence: round(primaryProb, 2),
        candidates: rankedLangs.slice(0, 4).map(([code, prob]) => ({
          code,
          name_ko: LANG_META[code].name_ko,
          name_en: LANG_META[code].name_en,
          bcp47: LANG_META[code].bcp47,
          probability: round(prob, 4),
        })),
        reasoning: reasons.slice(0, 4),
      },
      speech_estimation: {
        primary_text: primaryText,
        translation_ko: translationKo,
        phonetic_reading: phoneticReading,
        confidence: round(speechConf, 2),
        alternatives,
        notes,
      },
      aligned_segments: aligned,
    };
  }

  function alignPhrase(text, activeSegments) {
    if (!activeSegments.length) return [];
    const words = text.replace(/[,?.]/g, " ").split(/\s+/).filter(Boolean);
    const list = words.length ? words : [text];
    return activeSegments.map((seg, idx) => ({
      index: idx,
      start_sec: seg.start_sec,
      end_sec: seg.end_sec,
      duration_sec: seg.duration_sec,
      viseme: seg.viseme,
      label_ko: seg.label_ko,
      phonemes_ko: seg.phonemes_ko,
      estimated_token: list[Math.min(list.length - 1, Math.floor((idx * list.length) / Math.max(activeSegments.length, 1)))],
      confidence: seg.confidence,
      thumbnail_b64: seg.thumbnail_b64,
    }));
  }

  function mergeGeminiResult(localPayload, geminiResp) {
    const data = geminiResp.result || {};
    const code = String(data.language_code || localPayload.language_estimation.primary_code).toLowerCase().slice(0, 2);
    const bcp47 = LANG_META[code]?.bcp47 || localPayload.language_estimation.bcp47;

    const candidates = (data.language_candidates || []).map((c) => {
      const cc = String(c.code || "ko").toLowerCase().slice(0, 2);
      return {
        code: cc,
        name_ko: c.name_ko || LANG_META[cc]?.name_ko || cc,
        name_en: cc.toUpperCase(),
        bcp47: LANG_META[cc]?.bcp47 || "ko-KR",
        probability: round(Number(c.probability || 0), 4),
      };
    });

    const baseSegs = localPayload.viseme_segments || [];
    const mergedAligned = (data.aligned_segments || []).map((seg, idx) => {
      const startS = Number(seg.start_sec || 0);
      const endS = Number(seg.end_sec || startS + 0.3);
      const midS = (startS + endS) * 0.5;
      let best = baseSegs[0] || null;
      let bestDiff = Infinity;
      for (const s of baseSegs) {
        const d = Math.abs((s.start_sec + s.end_sec) * 0.5 - midS);
        if (d < bestDiff) { bestDiff = d; best = s; }
      }
      return {
        index: idx,
        start_sec: round(startS, 3),
        end_sec: round(endS, 3),
        duration_sec: round(Math.max(0.05, endS - startS), 3),
        viseme: best ? best.viseme : "DENTAL_ALVEOLAR",
        label_ko: seg.articulatory_note || (best ? best.label_ko : "발화 구간"),
        phonemes_ko: best ? best.phonemes_ko : "",
        estimated_token: seg.estimated_token || "",
        confidence: round(clamp01(Number(data.speech_confidence || 0.55)), 2),
        thumbnail_b64: best ? best.thumbnail_b64 : "",
      };
    });

    return {
      ...localPayload,
      analysis_engine: "gemini_hybrid",
      model_used: geminiResp.model_used || "gemini-4-neon",
      language_estimation: {
        primary_code: code,
        primary_language: data.language_name_ko || LANG_META[code]?.name_ko || localPayload.language_estimation.primary_language,
        primary_language_en: code.toUpperCase(),
        bcp47,
        confidence: round(clamp01(Number(data.language_confidence || 0.6)), 2),
        candidates: candidates.length ? candidates : localPayload.language_estimation.candidates,
        reasoning: data.language_reasoning?.length ? data.language_reasoning : localPayload.language_estimation.reasoning,
      },
      speech_estimation: {
        primary_text: data.primary_text || localPayload.speech_estimation.primary_text,
        translation_ko: data.translation_ko || data.primary_text || "",
        phonetic_reading: data.phonetic_reading || localPayload.speech_estimation.phonetic_reading,
        confidence: round(clamp01(Number(data.speech_confidence || 0.55)), 2),
        alternatives: (data.alternatives || []).map((a) => ({
          text: a.text || "",
          language_code: String(a.language_code || code).toLowerCase().slice(0, 2),
          language_name_ko: String(a.language_code || code).toUpperCase(),
          translation_ko: a.translation_ko || a.text || "",
          roman: "",
          confidence: round(clamp01(Number(a.confidence || 0.35)), 2),
        })),
        notes: data.notes || "",
      },
      aligned_segments: mergedAligned.length ? mergedAligned : localPayload.aligned_segments,
    };
  }

  async function analyzeVideo({ sourceUrl, sourceLabel, languageHint = "auto", onProgress }) {
    const emit = typeof onProgress === "function" ? onProgress : () => {};
    emit(1, 15, "브라우저에서 MediaPipe 3D WASM 모델을 초기화하는 중…");

    const [video, landmarker] = await Promise.all([loadVideoElement(sourceUrl), createLandmarker()]);
    try {
      const origW = video.videoWidth || 640;
      const origH = video.videoHeight || 360;
      const rawDuration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 6.0;
      const durationSec = Math.min(20.0, rawDuration);
      const targetFps = durationSec > 10 ? 12 : 16;
      const totalSteps = Math.max(8, Math.min(240, Math.floor(durationSec * targetFps) + 1));
      const actualFps = totalSteps / Math.max(durationSec, 0.5);

      const scale = Math.min(1, 640 / origW);
      const procW = Math.max(2, Math.round(origW * scale));
      const procH = Math.max(2, Math.round(origH * scale));
      const workCanvas = document.createElement("canvas");
      workCanvas.width = procW;
      workCanvas.height = procH;
      const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });

      const framesOut = [];
      const roiB64ByIdx = new Map();
      const roiEntries = [];
      let lastTsMs = -1;

      emit(2, 24, `무음 영상에서 프레임별 입술 랜드마크 추출 중… (0 / ${totalSteps})`);

      for (let fi = 0; fi < totalSteps; fi++) {
        const t = Math.min(durationSec, fi / actualFps);
        await seekVideo(video, t);
        workCtx.drawImage(video, 0, 0, procW, procH);

        const tsMs = Math.max(lastTsMs + 1, Math.round(t * 1000));
        lastTsMs = tsMs;

        const result = landmarker.detectForVideo(workCanvas, tsMs);
        if (!result.faceLandmarks || !result.faceLandmarks.length) {
          framesOut.push({
            frame_idx: fi, t: round(t, 4), detected: false, mar: 0, outer_mar: 0,
            lip_width_norm: 0, lip_height_norm: 0, jaw_open: 0, pucker_score: 0,
            spread_score: 0, bilabial_score: 0, labiodental_score: 0, velocity: 0,
            blendshapes: {}, outer_lips: [], inner_lips: [], mouth_bbox: null,
          });
        } else {
          const lms = result.faceLandmarks[0];
          const px = (idx) => [lms[idx].x * procW, lms[idx].y * procH];
          const eyeDist = Math.max(dist2d(px(33), px(263)), 1);
          const innerVert = (dist2d(px(13), px(14)) + dist2d(px(82), px(87)) + dist2d(px(312), px(317))) / 3;
          const innerHoriz = Math.max(dist2d(px(78), px(308)), 1);
          const outerHoriz = Math.max(dist2d(px(61), px(291)), 1);
          const outerVert = dist2d(px(0), px(17));

          const mar = innerVert / innerHoriz;
          const outerMar = outerVert / outerHoriz;
          const lipWidthNorm = outerHoriz / eyeDist;
          const lipHeightNorm = outerVert / eyeDist;

          const bsMap = {};
          for (const k of KEY_BLENDSHAPES) bsMap[k] = 0;
          if (result.faceBlendshapes && result.faceBlendshapes.length) {
            for (const cat of result.faceBlendshapes[0].categories || []) {
              if (cat.categoryName in bsMap) bsMap[cat.categoryName] = round(cat.score, 4);
            }
          }

          const outerPoly = OUTER_LIP_INDICES.map((idx) => [round(lms[idx].x, 4), round(lms[idx].y, 4)]);
          const innerPoly = INNER_LIP_INDICES.map((idx) => [round(lms[idx].x, 4), round(lms[idx].y, 4)]);
          const xs = outerPoly.map((p) => p[0]);
          const ys = outerPoly.map((p) => p[1]);
          const minX = Math.min(...xs), maxX = Math.max(...xs);
          const minY = Math.min(...ys), maxY = Math.max(...ys);
          const padX = (maxX - minX) * 0.45;
          const padY = (maxY - minY) * 0.65;
          const mouthBbox = [
            round(Math.max(0, minX - padX), 4),
            round(Math.max(0, minY - padY), 4),
            round(Math.min(1, maxX + padX), 4),
            round(Math.min(1, maxY + padY), 4),
          ];

          const roi = cropAlignedMouthRoiDataUrl(workCanvas, lms, 160, 112);
          roiB64ByIdx.set(fi, roi.b64);
          roiEntries.push({ frame_idx: fi, t, mar, roiCanvas: roi.canvas, b64: roi.b64 });

          framesOut.push({
            frame_idx: fi, t: round(t, 4), detected: true, mar: round(mar, 4), outer_mar: round(outerMar, 4),
            lip_width_norm: round(lipWidthNorm, 4), lip_height_norm: round(lipHeightNorm, 4),
            jaw_open: 0, pucker_score: 0, spread_score: 0, bilabial_score: 0, labiodental_score: 0, velocity: 0,
            blendshapes: bsMap, outer_lips: outerPoly, inner_lips: innerPoly, mouth_bbox: mouthBbox,
          });
        }

        if (fi % 6 === 0 || fi === totalSteps - 1) {
          const pct = 24 + Math.round(((fi + 1) / totalSteps) * 56);
          emit(2, pct, `무음 영상 입술 랜드마크 추출 중… (${fi + 1} / ${totalSteps})`);
        }
      }

      const detected = framesOut.filter((f) => f.detected);
      if (!detected.length) {
        throw new Error("영상에서 얼굴이나 입술을 감지하지 못했습니다. 정면 얼굴과 입모양이 잘 보이는 밝은 영상을 사용해 주세요.");
      }

      emit(3, 86, "비젬 분할 및 사용 언어·발화 문장을 추정 중…");

      const widths = detected.map((f) => f.lip_width_norm);
      const mars = detected.map((f) => f.mar);
      const medianW = percentile(widths, 50);
      const p10Mar = percentile(mars, 10);
      const p95Mar = percentile(mars, 95);
      const marSpan = Math.max(p95Mar - p10Mar, 0.08);

      for (const f of framesOut) {
        if (!f.detected) continue;
        const bs = f.blendshapes;
        const wDelta = (f.lip_width_norm - medianW) / Math.max(medianW, 0.25);
        const puckerBs = Math.max(bs.mouthPucker || 0, (bs.mouthFunnel || 0) * 0.92);
        const spreadBs = ((bs.mouthStretchLeft || 0) + (bs.mouthStretchRight || 0)) * 0.5 + ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) * 0.35;
        const widthContract = clamp01(-wDelta / 0.18);
        const widthExpand = clamp01(wDelta / 0.16);
        const puckerScore = clamp01(puckerBs * 0.72 + widthContract * 0.58);
        const spreadScore = clamp01(spreadBs * 0.65 + widthExpand * 0.68);
        const press = ((bs.mouthPressLeft || 0) + (bs.mouthPressRight || 0)) * 0.5;
        const closeBs = bs.mouthClose || 0;
        const rollU = bs.mouthRollUpper || 0;
        const rollL = bs.mouthRollLower || 0;
        const shrugL = bs.mouthShrugLower || 0;
        const biClosure = f.mar < 0.055 ? 1 : clamp01((0.095 - f.mar) / 0.04);
        const bilabialScore = clamp01(biClosure * (0.45 + 0.65 * press + 0.45 * closeBs + 0.35 * rollU));
        const inLdBand = f.mar >= 0.025 && f.mar <= 0.175 ? 1 : 0.25;
        let ldRaw = Math.max(rollL * 1.15, shrugL * 0.95) * inLdBand;
        if (puckerScore > 0.38) ldRaw *= 0.25;
        let jawOpen = clamp01((bs.jawOpen || 0) * 0.65 + Math.min(f.mar / 0.45, 1) * 0.55);
        if (f.mar < 0.045 && jawOpen > 0.12) jawOpen = Math.min(jawOpen, 0.22);

        f.pucker_score = round(puckerScore, 4);
        f.spread_score = round(spreadScore, 4);
        f.bilabial_score = round(bilabialScore, 4);
        f.labiodental_score = round(clamp01(ldRaw), 4);
        f.jaw_open = round(jawOpen, 4);
      }

      let prevF = null;
      for (const f of framesOut) {
        if (!f.detected) { prevF = null; continue; }
        if (!prevF) f.velocity = 0;
        else {
          const dtF = Math.max(f.t - prevF.t, 1 / actualFps);
          const dMar = Math.abs(f.mar - prevF.mar) / dtF;
          const dW = Math.abs(f.lip_width_norm - prevF.lip_width_norm) / dtF;
          const dP = Math.abs(f.pucker_score - prevF.pucker_score) / dtF;
          f.velocity = round(clamp01((dMar * 1.4 + dW * 0.9 + dP * 0.6) / 4), 4);
        }
        prevF = f;
      }

      const activeRois = roiEntries.filter((item) => {
        const f = framesOut[item.frame_idx];
        return f && (f.mar > p10Mar + 0.015 || f.velocity > 0.08 || f.pucker_score > 0.25);
      });
      const sheetSource = activeRois.length >= 12 ? activeRois : roiEntries;
      const contactSheet = buildContactSheet(sheetSource, 36, 6);

      // Up to 8 evenly spaced Mouth ROI keyframe images for Gemini VLM enrichment
      const keyframeImagesB64 = [];
      const kfCount = Math.min(8, sheetSource.length);
      for (let i = 0; i < kfCount; i++) {
        const idx = Math.round((i * (sheetSource.length - 1)) / Math.max(1, kfCount - 1));
        if (sheetSource[idx]?.b64) keyframeImagesB64.push(sheetSource[idx].b64);
      }

      const marMin = Math.min(...mars);
      const marMax = Math.max(...mars);
      const summary = {
        total_frames: framesOut.length,
        detected_frames: detected.length,
        detected_ratio: round(detected.length / Math.max(framesOut.length, 1), 4),
        fps: round(actualFps, 3),
        duration_sec: round(durationSec, 3),
        width: origW,
        height: origH,
        mar_min: round(marMin, 4),
        mar_max: round(marMax, 4),
        mar_mean: round(mean(mars), 4),
        mar_std: round(std(mars), 4),
        mar_range: round(marMax - marMin, 4),
        pucker_max: round(Math.max(...detected.map((f) => f.pucker_score)), 4),
        spread_max: round(Math.max(...detected.map((f) => f.spread_score)), 4),
        labiodental_max: round(Math.max(...detected.map((f) => f.labiodental_score)), 4),
        median_lip_width_norm: round(medianW, 4),
      };

      const localEst = analyzeVisemesAndEstimate(framesOut, summary, roiB64ByIdx, languageHint);

      return {
        job_id: `wasm_${Date.now()}`,
        source_label: sourceLabel || "무음 영상",
        silent_video_url: sourceUrl,
        contact_sheet_url: contactSheet.dataUrl,
        contact_sheet_b64: contactSheet.b64,
        keyframe_images_b64: keyframeImagesB64,
        analysis_engine: "local_kinematic",
        model_used: "MediaPipe WASM 3D + Phonotactic DTW",
        gemini_warning: "",
        video_meta: {
          fps: summary.fps,
          frame_count: summary.total_frames,
          width: origW,
          height: origH,
          duration_sec: summary.duration_sec,
          file_size_bytes: 0,
          had_original_audio: false,
          audio_stream_count: 0,
          audio_stripped: true,
        },
        kinematics_summary: {
          ...summary,
          ...localEst.prosody,
          viseme_ratios: localEst.viseme_ratios,
        },
        frames: framesOut,
        viseme_segments: localEst.viseme_segments,
        language_estimation: localEst.language_estimation,
        speech_estimation: localEst.speech_estimation,
        aligned_segments: localEst.aligned_segments,
      };
    } finally {
      try {
        landmarker.close();
      } catch {
        // ignore close error
      }
      video.removeAttribute("src");
      video.load();
    }
  }

  window.VSRBrowserEngine = {
    analyzeVideo,
    mergeGeminiResult,
  };
})();
