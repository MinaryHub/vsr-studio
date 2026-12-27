/* VSR Studio v2 — High-Accuracy Browser MediaPipe WASM + 3D Lip Kinematics + Viterbi + G2V Soft-DTW
 *
 * Enhancements:
 * - 24 FPS sampling & 768px working resolution
 * - 3D Euclidean pose-invariant distances, head-yaw compensation, and 3D lip protrusion
 * - Inner-mouth pixel appearance analyzer (upper teeth ivory exposure & dark oral cavity)
 * - Edge-preserving 1D temporal smoothing preserving brief bilabial stops (/p, b, m/)
 * - 9-state Viterbi HMM decoder + frame-level 8D soft viseme posteriors
 * - Deterministic Multilingual G2V Compiler (Hangul phonological assimilation, English, Kana, Romance)
 * - Continuous Soft-DTW + Needleman-Wunsch + Articulatory Anchor ensemble + live custom candidate matching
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

  const S_BI = "BILABIAL";
  const S_LD = "LABIODENTAL";
  const S_RD = "ROUND_VOWEL";
  const S_OP = "OPEN_VOWEL";
  const S_SP = "SPREAD_VOWEL";
  const S_CU = "CLOSE_UNROUNDED";
  const S_PR = "PALATAL_ROUND";
  const S_DA = "DENTAL_ALVEOLAR";

  const ACTIVE_VISEMES = [S_BI, S_LD, S_RD, S_OP, S_SP, S_CU, S_PR, S_DA];
  const ALL_STATES = ["SIL", ...ACTIVE_VISEMES];
  const VISEME_TO_IDX = Object.fromEntries(ACTIVE_VISEMES.map((v, i) => [v, i]));
  const STATE_TO_IDX = Object.fromEntries(ALL_STATES.map((s, i) => [s, i]));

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

  // 8x8 soft visual similarity matrix
  const PAIR_SIM = [
    [S_RD, S_PR, 0.68],
    [S_SP, S_DA, 0.60],
    [S_CU, S_DA, 0.64],
    [S_CU, S_SP, 0.58],
    [S_OP, S_SP, 0.46],
    [S_OP, S_DA, 0.42],
    [S_BI, S_LD, 0.52],
    [S_LD, S_DA, 0.46],
    [S_RD, S_OP, 0.36],
    [S_PR, S_DA, 0.48],
    [S_PR, S_SP, 0.44],
  ];
  const SIM_MATRIX = Array.from({ length: 8 }, (_, i) =>
    Array.from({ length: 8 }, (__, j) => (i === j ? 1.0 : 0.0)),
  );
  for (const [va, vb, val] of PAIR_SIM) {
    const ia = VISEME_TO_IDX[va];
    const ib = VISEME_TO_IDX[vb];
    SIM_MATRIX[ia][ib] = val;
    SIM_MATRIX[ib][ia] = val;
  }

  // 9x9 Viterbi log-transition matrix
  const TRANS_LOG_MAT = (() => {
    const n = ALL_STATES.length;
    const mat = Array.from({ length: n }, () => new Array(n).fill(-0.55));
    ALL_STATES.forEach((st, i) => {
      if (st === "SIL") mat[i][i] = 0.42;
      else if (st === S_BI || st === S_LD) mat[i][i] = 0.22;
      else if (st === S_DA) mat[i][i] = 0.25;
      else mat[i][i] = 0.46;
    });
    const vowels = [S_RD, S_OP, S_SP, S_CU, S_PR];
    const cons = [S_BI, S_LD, S_DA];
    for (const c of cons) {
      const ci = STATE_TO_IDX[c];
      for (const v of vowels) {
        const vi = STATE_TO_IDX[v];
        mat[ci][vi] = -0.18;
        mat[vi][ci] = -0.22;
      }
    }
    return mat;
  })();

  // --- Deterministic Multilingual G2V Compiler ---
  const CHOSEONG = ["ㄱ","ㄲ","ㄴ","ㄷ","ㄸ","ㄹ","ㅁ","ㅂ","ㅃ","ㅅ","ㅆ","ㅇ","ㅈ","ㅉ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"];
  const JUNGSEONG = ["ㅏ","ㅐ","ㅑ","ㅒ","ㅓ","ㅔ","ㅕ","ㅖ","ㅗ","ㅘ","ㅙ","ㅚ","ㅛ","ㅜ","ㅝ","ㅞ","ㅟ","ㅠ","ㅡ","ㅢ","ㅣ"];
  const JONGSEONG = ["","ㄱ","ㄲ","ㄳ","ㄴ","ㄵ","ㄶ","ㄷ","ㄹ","ㄺ","ㄻ","ㄼ","ㄽ","ㄾ","ㄿ","ㅀ","ㅁ","ㅂ","ㅄ","ㅅ","ㅆ","ㅇ","ㅈ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"];

  const CODA_REP = {
    "": "", "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㄳ": "ㄱ", "ㅋ": "ㄱ", "ㄺ": "ㄱ",
    "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
    "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
    "ㅁ": "ㅁ", "ㄻ": "ㅁ",
    "ㅂ": "ㅂ", "ㅄ": "ㅂ", "ㅍ": "ㅂ", "ㄿ": "ㅂ",
    "ㅇ": "ㅇ",
  };
  const LIAISON_ONSET = {
    "ㄱ": ["","ㄱ"], "ㄲ": ["","ㄲ"], "ㄳ": ["ㄱ","ㅆ"],
    "ㄴ": ["","ㄴ"], "ㄵ": ["ㄴ","ㅈ"], "ㄶ": ["","ㄴ"],
    "ㄷ": ["","ㄷ"], "ㄹ": ["","ㄹ"], "ㄺ": ["ㄹ","ㄱ"],
    "ㄻ": ["ㄹ","ㅁ"], "ㄼ": ["ㄹ","ㅂ"], "ㄽ": ["ㄹ","ㅆ"],
    "ㄾ": ["ㄹ","ㅌ"], "ㄿ": ["ㄹ","ㅍ"], "ㅀ": ["","ㄹ"],
    "ㅁ": ["","ㅁ"], "ㅂ": ["","ㅂ"], "ㅄ": ["ㅂ","ㅆ"],
    "ㅅ": ["","ㅅ"], "ㅆ": ["","ㅆ"], "ㅈ": ["","ㅈ"],
    "ㅊ": ["","ㅊ"], "ㅋ": ["","ㅋ"], "ㅌ": ["","ㅌ"], "ㅍ": ["","ㅍ"],
  };
  const JUNG_VISEMES = {
    "ㅏ": [S_OP], "ㅐ": [S_OP], "ㅑ": [S_SP, S_OP], "ㅒ": [S_SP, S_OP],
    "ㅓ": [S_OP], "ㅔ": [S_SP], "ㅕ": [S_SP, S_OP], "ㅖ": [S_SP],
    "ㅗ": [S_RD], "ㅘ": [S_RD, S_OP], "ㅙ": [S_RD, S_SP], "ㅚ": [S_RD, S_SP], "ㅛ": [S_RD],
    "ㅜ": [S_RD], "ㅝ": [S_RD, S_OP], "ㅞ": [S_RD, S_SP], "ㅟ": [S_RD, S_SP], "ㅠ": [S_RD],
    "ㅡ": [S_CU], "ㅢ": [S_CU, S_SP], "ㅣ": [S_SP],
  };

  function collapseConsecutive(seq) {
    const out = [];
    for (const s of seq) {
      if (!out.length || out[out.length - 1] !== s) out.push(s);
    }
    return out;
  }

  function summarizeCompiled(seq, syllableCount, extraBi = null) {
    const bi = extraBi !== null ? extraBi : seq.filter((s) => s === S_BI).length;
    const ld = seq.filter((s) => s === S_LD).length;
    const rd = seq.filter((s) => s === S_RD || s === S_PR).length;
    return {
      seq,
      idxs: seq.map((s) => VISEME_TO_IDX[s]).filter((v) => v !== undefined),
      syllables: Math.max(1, syllableCount),
      bilabial_count: bi,
      labiodental_count: ld,
      round_count: rd,
    };
  }

  function compileKoreanG2V(text) {
    const syllables = [];
    for (const ch of text) {
      const code = ch.charCodeAt(0);
      if (code >= 0xac00 && code <= 0xd7a3) {
        const off = code - 0xac00;
        syllables.push([
          CHOSEONG[Math.floor(off / 588)],
          JUNGSEONG[Math.floor((off % 588) / 28)],
          JONGSEONG[off % 28],
          false,
        ]);
      } else if (/\s/.test(ch) && syllables.length) {
        syllables[syllables.length - 1][3] = true;
      }
    }
    for (let i = 0; i < syllables.length - 1; i++) {
      const [, , jong1, isBreak] = syllables[i];
      const [cho2, jung2] = syllables[i + 1];
      if (!jong1) continue;
      if (!isBreak && cho2 === "ㅇ" && jung2 === "ㅣ" && (jong1 === "ㄷ" || jong1 === "ㅌ")) {
        syllables[i][2] = "";
        syllables[i + 1][0] = jong1 === "ㄷ" ? "ㅈ" : "ㅊ";
        continue;
      }
      if (!isBreak && cho2 === "ㅇ" && LIAISON_ONSET[jong1]) {
        const [rem, nxt] = LIAISON_ONSET[jong1];
        syllables[i][2] = rem;
        syllables[i + 1][0] = nxt;
        continue;
      }
      if (!isBreak && cho2 === "ㅇ" && jong1 === "ㅎ") {
        syllables[i][2] = "";
        continue;
      }
      let rep = CODA_REP[jong1] || "";
      if (cho2 === "ㄴ" || cho2 === "ㅁ") {
        if (rep === "ㅂ") rep = "ㅁ";
        else if (rep === "ㄷ") rep = "ㄴ";
        else if (rep === "ㄱ") rep = "ㅇ";
      }
      if (rep === "ㄴ" && cho2 === "ㄹ") rep = "ㄹ";
      else if (rep === "ㄹ" && cho2 === "ㄴ") syllables[i + 1][0] = "ㄹ";
      syllables[i][2] = rep;
    }
    if (syllables.length && syllables[syllables.length - 1][2]) {
      syllables[syllables.length - 1][2] = CODA_REP[syllables[syllables.length - 1][2]] || "";
    }

    const seq = [];
    let biAnchors = 0;
    for (const [cho, jung, jong] of syllables) {
      if (["ㅁ","ㅂ","ㅃ","ㅍ"].includes(cho)) { seq.push(S_BI); biAnchors++; }
      else if (["ㅈ","ㅉ","ㅊ"].includes(cho) && ["ㅛ","ㅠ","ㅗ","ㅜ","ㅝ","ㅟ"].includes(jung)) seq.push(S_PR);
      else if (["ㅅ","ㅆ"].includes(cho) && ["ㅛ","ㅠ","ㅟ"].includes(jung)) seq.push(S_PR);
      else if (["ㄴ","ㄷ","ㄸ","ㅌ","ㄹ","ㅅ","ㅆ","ㅈ","ㅉ","ㅊ"].includes(cho)) seq.push(S_DA);

      for (const v of JUNG_VISEMES[jung] || [S_OP]) seq.push(v);
      if (jong === "ㅁ" || jong === "ㅂ") { seq.push(S_BI); biAnchors++; }
      else if (["ㄴ","ㄷ","ㄹ"].includes(jong)) seq.push(S_DA);
    }
    return summarizeCompiled(collapseConsecutive(seq), syllables.length || 1, biAnchors);
  }

  const EN_OVERRIDES = {
    hello: [[S_OP, S_DA, S_RD], 2],
    hi: [[S_OP, S_SP], 1],
    nice: [[S_DA, S_OP, S_SP, S_DA], 1],
    to: [[S_DA, S_RD], 1],
    too: [[S_DA, S_RD], 1],
    two: [[S_DA, S_RD], 1],
    meet: [[S_BI, S_SP, S_DA], 1],
    you: [[S_SP, S_RD], 1],
    your: [[S_SP, S_RD], 1],
    thank: [[S_DA, S_OP], 1],
    thanks: [[S_DA, S_OP, S_DA], 1],
    very: [[S_LD, S_SP, S_PR, S_SP], 2],
    much: [[S_BI, S_OP, S_PR], 1],
    how: [[S_OP, S_RD], 1],
    are: [[S_OP], 1],
    doing: [[S_DA, S_RD, S_SP], 2],
    good: [[S_RD, S_DA], 1],
    morning: [[S_BI, S_RD, S_DA, S_SP], 2],
    afternoon: [[S_OP, S_LD, S_DA, S_OP, S_DA, S_RD, S_DA], 3],
    evening: [[S_SP, S_LD, S_DA, S_SP], 2],
    night: [[S_DA, S_OP, S_SP, S_DA], 1],
    please: [[S_BI, S_DA, S_SP, S_DA], 1],
    help: [[S_OP, S_DA, S_BI], 1],
    me: [[S_BI, S_SP], 1],
    excuse: [[S_SP, S_DA, S_RD, S_DA], 2],
    sorry: [[S_DA, S_OP, S_PR, S_SP], 2],
    see: [[S_DA, S_SP], 1],
    later: [[S_DA, S_SP, S_DA, S_OP], 2],
    tomorrow: [[S_DA, S_RD, S_BI, S_OP, S_RD], 3],
    goodbye: [[S_RD, S_DA, S_BI, S_OP, S_SP], 2],
    love: [[S_DA, S_OP, S_LD], 1],
    what: [[S_RD, S_OP, S_DA], 1],
    where: [[S_RD, S_SP], 1],
    time: [[S_DA, S_OP, S_SP, S_BI], 1],
    is: [[S_SP, S_DA], 1],
    name: [[S_DA, S_SP, S_BI], 1],
    going: [[S_RD, S_SP], 2],
    have: [[S_OP, S_LD], 1],
    a: [[S_OP], 1],
    day: [[S_DA, S_SP], 1],
    i: [[S_OP, S_SP], 1],
    am: [[S_OP, S_BI], 1],
    happy: [[S_OP, S_BI, S_SP], 2],
    can: [[S_OP, S_DA], 1],
    hear: [[S_SP, S_OP], 1],
    wait: [[S_RD, S_SP, S_DA], 1],
    minute: [[S_BI, S_SP, S_DA, S_SP, S_DA], 2],
    yes: [[S_SP, S_DA], 1],
    no: [[S_DA, S_RD], 1],
    understand: [[S_OP, S_DA, S_OP, S_DA, S_OP, S_DA], 3],
    welcome: [[S_RD, S_SP, S_DA, S_OP, S_BI], 2],
    everyone: [[S_SP, S_LD, S_SP, S_RD, S_OP, S_DA], 3],
    five: [[S_LD, S_OP, S_SP, S_LD], 1],
    four: [[S_LD, S_RD], 1],
    three: [[S_DA, S_PR, S_SP], 1],
    one: [[S_RD, S_OP, S_DA], 1],
    fine: [[S_LD, S_OP, S_SP, S_DA], 1],
    today: [[S_DA, S_RD, S_DA, S_SP], 2],
    bathroom: [[S_BI, S_OP, S_DA, S_PR, S_RD, S_BI], 2],
    problem: [[S_BI, S_PR, S_OP, S_BI, S_DA, S_OP, S_BI], 2],
    ready: [[S_PR, S_SP, S_DA, S_SP], 2],
  };

  function compileEnglishWord(word) {
    const w = word.toLowerCase().replace(/[^a-z]/g, "");
    if (!w) return [[], 0];
    if (EN_OVERRIDES[w]) return [[...EN_OVERRIDES[w][0]], EN_OVERRIDES[w][1]];
    const core = w.length > 3 && w.endsWith("e") && /[aeiouy]/.test(w.slice(0, -1)) ? w.slice(0, -1) : w;
    const seq = [];
    let i = 0;
    let vowels = 0;
    while (i < core.length) {
      const two = core.slice(i, i + 2);
      const ch = core[i];
      if (two === "ph") { seq.push(S_LD); i += 2; }
      else if (two === "sh" || two === "ch") { seq.push(S_PR); i += 2; }
      else if (two === "th") { seq.push(S_DA); i += 2; }
      else if (two === "wh" || two === "qu") { seq.push(S_RD); i += 2; }
      else if (["oo","ou","ow","oa","ew"].includes(two)) { seq.push(S_RD); vowels++; i += 2; }
      else if (["ee","ea","ie","ey","ay","ai","ei"].includes(two)) { seq.push(S_SP); vowels++; i += 2; }
      else if (["ar","or","er","ir","ur"].includes(two)) { seq.push(two === "or" ? S_RD : S_OP); vowels++; i += 2; }
      else if ("pbm".includes(ch)) { seq.push(S_BI); i++; }
      else if ("fv".includes(ch)) { seq.push(S_LD); i++; }
      else if (ch === "w") { seq.push(S_RD); i++; }
      else if ("jr".includes(ch)) { seq.push(S_PR); i++; }
      else if ("tdszln".includes(ch)) { seq.push(S_DA); i++; }
      else if (ch === "a") { seq.push(S_OP); vowels++; i++; }
      else if ("eiy".includes(ch)) { seq.push(S_SP); vowels++; i++; }
      else if (ch === "o" || ch === "u") { seq.push(ch === "o" ? S_RD : S_OP); vowels++; i++; }
      else {
        if (ch === "c" && i + 1 < core.length && "eiy".includes(core[i + 1])) seq.push(S_DA);
        else if (ch === "x") seq.push(S_DA);
        i++;
      }
    }
    return [seq, Math.max(1, vowels)];
  }

  function compileEnglishG2V(text) {
    const words = text.match(/[A-Za-z']+/g) || [];
    const seq = [];
    let syl = 0;
    for (const w of words) {
      const [ws, wy] = compileEnglishWord(w);
      seq.push(...ws);
      syl += wy;
    }
    return summarizeCompiled(collapseConsecutive(seq), syl || 1);
  }

  const JA_MORA_MAP = {
    "あ":[S_OP],"い":[S_SP],"う":[S_CU],"え":[S_SP],"お":[S_RD],
    "か":[S_OP],"き":[S_SP],"く":[S_CU],"け":[S_SP],"こ":[S_RD],
    "が":[S_OP],"ぎ":[S_SP],"ぐ":[S_CU],"げ":[S_SP],"ご":[S_RD],
    "さ":[S_DA,S_OP],"し":[S_PR,S_SP],"す":[S_DA,S_CU],"せ":[S_DA,S_SP],"そ":[S_DA,S_RD],
    "ざ":[S_DA,S_OP],"じ":[S_PR,S_SP],"ず":[S_DA,S_CU],"ぜ":[S_DA,S_SP],"ぞ":[S_DA,S_RD],
    "た":[S_DA,S_OP],"ち":[S_PR,S_SP],"つ":[S_DA,S_CU],"て":[S_DA,S_SP],"と":[S_DA,S_RD],
    "だ":[S_DA,S_OP],"ぢ":[S_PR,S_SP],"づ":[S_DA,S_CU],"で":[S_DA,S_SP],"ど":[S_DA,S_RD],
    "な":[S_DA,S_OP],"に":[S_DA,S_SP],"ぬ":[S_DA,S_RD],"ね":[S_DA,S_SP],"の":[S_DA,S_RD],
    "は":[S_OP],"ひ":[S_SP],"ふ":[S_BI,S_CU],"へ":[S_SP],"ほ":[S_RD],
    "ば":[S_BI,S_OP],"び":[S_BI,S_SP],"ぶ":[S_BI,S_CU],"べ":[S_BI,S_SP],"ぼ":[S_BI,S_RD],
    "ぱ":[S_BI,S_OP],"ぴ":[S_BI,S_SP],"ぷ":[S_BI,S_CU],"ぺ":[S_BI,S_SP],"ぽ":[S_BI,S_RD],
    "ま":[S_BI,S_OP],"み":[S_BI,S_SP],"む":[S_BI,S_CU],"め":[S_BI,S_SP],"も":[S_BI,S_RD],
    "や":[S_SP,S_OP],"ゆ":[S_SP,S_RD],"よ":[S_SP,S_RD],
    "ら":[S_DA,S_OP],"り":[S_DA,S_SP],"る":[S_DA,S_RD],"れ":[S_DA,S_SP],"ろ":[S_DA,S_RD],
    "わ":[S_RD,S_OP],"を":[S_RD],"ん":[S_DA],
    "ゃ":[S_OP],"ゅ":[S_RD],"ょ":[S_RD],
  };

  function compileRomanceG2V(text) {
    const clean = text.toLowerCase()
      .replace(/[āáǎà]/g, "a").replace(/[ēéěè]/g, "e").replace(/[īíǐì]/g, "i")
      .replace(/[ōóǒò]/g, "o").replace(/[ūúǔù]/g, "u").replace(/[ǖǘǚǜ]/g, "ü").replace(/ñ/g, "n");
    const seq = [];
    let vowels = 0;
    let i = 0;
    while (i < clean.length) {
      const two = clean.slice(i, i + 2);
      const ch = clean[i];
      if (["ch","zh","sh","ll"].includes(two)) { seq.push(S_PR); i += 2; }
      else if (two === "qu") i += 2;
      else if ("pbmv".includes(ch)) { seq.push(S_BI); i++; }
      else if (ch === "f") { seq.push(S_LD); i++; }
      else if ("wouü".includes(ch)) { seq.push(S_RD); if (ch !== "w") vowels++; i++; }
      else if ("jqxr".includes(ch)) { seq.push(ch === "r" ? S_PR : S_SP); i++; }
      else if ("tdszcnl".includes(ch)) { seq.push(S_DA); i++; }
      else if (ch === "a") { seq.push(S_OP); vowels++; i++; }
      else if ("eiy".includes(ch)) { seq.push(S_SP); vowels++; i++; }
      else i++;
    }
    return summarizeCompiled(collapseConsecutive(seq), vowels || 1);
  }

  function compileJapaneseG2V(text, roman = "") {
    const seq = [];
    let mora = 0;
    for (let ch of text) {
      const code = ch.charCodeAt(0);
      if (code >= 0x30a1 && code <= 0x30f6) ch = String.fromCharCode(code - 0x60);
      if (JA_MORA_MAP[ch]) {
        seq.push(...JA_MORA_MAP[ch]);
        if (!["ゃ","ゅ","ょ","っ"].includes(ch)) mora++;
      }
    }
    if (!seq.length) return compileRomanceG2V(roman || text);
    return summarizeCompiled(collapseConsecutive(seq), mora || 1);
  }

  function compilePhraseG2V(text, lang = "auto", roman = "") {
    const hasHangul = /[\uac00-\ud7a3]/.test(text);
    const hasKana = /[\u3040-\u30ff]/.test(text);
    if (lang === "ko" || hasHangul) return compileKoreanG2V(text);
    if (lang === "ja" || hasKana) return compileJapaneseG2V(hasKana ? text : roman || text, roman);
    if (lang === "zh") return compileRomanceG2V(roman || text);
    if (lang === "es") return compileRomanceG2V(text);
    return compileEnglishG2V(text);
  }

  const RAW_LEXICON = [
    // Korean
    { lang: "ko", text: "안녕하세요", translation_ko: "안녕하세요", roman: "an-nyeong-ha-se-yo" },
    { lang: "ko", text: "안녕하세요 반갑습니다", translation_ko: "안녕하세요 반갑습니다", roman: "an-nyeong-ha-se-yo ban-gap-seum-ni-da" },
    { lang: "ko", text: "만나서 반갑습니다", translation_ko: "만나서 반갑습니다", roman: "man-na-seo ban-gap-seum-ni-da" },
    { lang: "ko", text: "반갑습니다", translation_ko: "반갑습니다", roman: "ban-gap-seum-ni-da" },
    { lang: "ko", text: "감사합니다", translation_ko: "감사합니다", roman: "gam-sa-ham-ni-da" },
    { lang: "ko", text: "정말 감사합니다", translation_ko: "정말 감사합니다", roman: "jeong-mal gam-sa-ham-ni-da" },
    { lang: "ko", text: "고맙습니다", translation_ko: "고맙습니다", roman: "go-map-seum-ni-da" },
    { lang: "ko", text: "죄송합니다", translation_ko: "죄송합니다", roman: "joe-song-ham-ni-da" },
    { lang: "ko", text: "미안합니다", translation_ko: "미안합니다", roman: "mi-an-ham-ni-da" },
    { lang: "ko", text: "실례합니다", translation_ko: "실례합니다", roman: "sil-lye-ham-ni-da" },
    { lang: "ko", text: "괜찮습니다", translation_ko: "괜찮습니다", roman: "gwaen-chan-seum-ni-da" },
    { lang: "ko", text: "괜찮아요", translation_ko: "괜찮아요", roman: "gwaen-cha-na-yo" },
    { lang: "ko", text: "네 알겠습니다", translation_ko: "네 알겠습니다", roman: "ne al-get-seum-ni-da" },
    { lang: "ko", text: "아니요 괜찮습니다", translation_ko: "아니요 괜찮습니다", roman: "a-ni-yo gwaen-chan-seum-ni-da" },
    { lang: "ko", text: "좋은 하루 보내세요", translation_ko: "좋은 하루 보내세요", roman: "jo-eun ha-ru bo-nae-se-yo" },
    { lang: "ko", text: "안녕히 계세요", translation_ko: "안녕히 계세요", roman: "an-nyeong-hi gye-se-yo" },
    { lang: "ko", text: "안녕히 가세요", translation_ko: "안녕히 가세요", roman: "an-nyeong-hi ga-se-yo" },
    { lang: "ko", text: "수고하셨습니다", translation_ko: "수고하셨습니다", roman: "su-go-ha-syeot-seum-ni-da" },
    { lang: "ko", text: "잘 부탁드립니다", translation_ko: "잘 부탁드립니다", roman: "jal bu-tak-deu-rim-ni-da" },
    { lang: "ko", text: "축하합니다", translation_ko: "축하합니다", roman: "chuk-ha-ham-ni-da" },
    { lang: "ko", text: "도와주세요", translation_ko: "도와주세요", roman: "do-wa-ju-se-yo" },
    { lang: "ko", text: "잠시만 기다려 주세요", translation_ko: "잠시만 기다려 주세요", roman: "jam-si-man gi-da-ryeo ju-se-yo" },
    { lang: "ko", text: "천천히 말씀해 주세요", translation_ko: "천천히 말씀해 주세요", roman: "cheon-cheon-hi mal-sseum-hae ju-se-yo" },
    { lang: "ko", text: "다시 한 번 말해 주세요", translation_ko: "다시 한 번 말해 주세요", roman: "da-si han beon mal-hae ju-se-yo" },
    { lang: "ko", text: "다시 말해 주세요", translation_ko: "다시 말해 주세요", roman: "da-si mal-hae ju-se-yo" },
    { lang: "ko", text: "조심하세요", translation_ko: "조심하세요", roman: "jo-sim-ha-se-yo" },
    { lang: "ko", text: "잠깐만요", translation_ko: "잠깐만요", roman: "jam-kkan-man-yo" },
    { lang: "ko", text: "제 말 들리세요", translation_ko: "제 말 들리세요", roman: "je mal deul-li-se-yo" },
    { lang: "ko", text: "문 좀 열어 주세요", translation_ko: "문 좀 열어 주세요", roman: "mun jom yeo-reo ju-se-yo" },
    { lang: "ko", text: "사진 좀 찍어 주세요", translation_ko: "사진 좀 찍어 주세요", roman: "sa-jin jom jji-geo ju-se-yo" },
    { lang: "ko", text: "잘 지내셨어요", translation_ko: "잘 지내셨어요", roman: "jal ji-nae-syeot-seo-yo" },
    { lang: "ko", text: "어디로 가야 하나요", translation_ko: "어디로 가야 하나요", roman: "eo-di-ro ga-ya ha-na-yo" },
    { lang: "ko", text: "화장실이 어디예요", translation_ko: "화장실이 어디예요", roman: "hwa-jang-si-ri eo-di-ye-yo" },
    { lang: "ko", text: "이거 얼마예요", translation_ko: "이거 얼마예요", roman: "i-geo eol-ma-ye-yo" },
    { lang: "ko", text: "지금 몇 시예요", translation_ko: "지금 몇 시예요", roman: "ji-geum myeot si-ye-yo" },
    { lang: "ko", text: "이름이 뭐예요", translation_ko: "이름이 뭐예요", roman: "i-reu-mi mwo-ye-yo" },
    { lang: "ko", text: "무슨 일 있어요", translation_ko: "무슨 일 있어요", roman: "mu-seun il i-sseo-yo" },
    { lang: "ko", text: "어디 아파요", translation_ko: "어디 아파요", roman: "eo-di a-pa-yo" },
    { lang: "ko", text: "밥 먹었어요", translation_ko: "밥 먹었어요", roman: "bap meo-geo-sseo-yo" },
    { lang: "ko", text: "식사하셨어요", translation_ko: "식사하셨어요", roman: "sik-sa-ha-syeot-seo-yo" },
    { lang: "ko", text: "오늘 날씨가 좋네요", translation_ko: "오늘 날씨가 좋네요", roman: "o-neul nal-ssi-ga jon-ne-yo" },
    { lang: "ko", text: "여기 있어요", translation_ko: "여기 있어요", roman: "yeo-gi i-sseo-yo" },
    { lang: "ko", text: "사랑합니다", translation_ko: "사랑합니다", roman: "sa-rang-ham-ni-da" },
    { lang: "ko", text: "사랑해요", translation_ko: "사랑해요", roman: "sa-rang-hae-yo" },
    { lang: "ko", text: "보고 싶었어요", translation_ko: "보고 싶었어요", roman: "bo-go si-peo-sseo-yo" },
    { lang: "ko", text: "물 좀 주세요", translation_ko: "물 좀 주세요", roman: "mul jom ju-se-yo" },
    { lang: "ko", text: "아이스 아메리카노 주세요", translation_ko: "아이스 아메리카노 주세요", roman: "a-i-seu a-me-ri-ka-no ju-se-yo" },
    { lang: "ko", text: "계산해 주세요", translation_ko: "계산해 주세요", roman: "gye-san-hae ju-se-yo" },
    { lang: "ko", text: "배고파요", translation_ko: "배고파요", roman: "bae-go-pa-yo" },
    { lang: "ko", text: "피곤해요", translation_ko: "피곤해요", roman: "pi-gon-hae-yo" },
    { lang: "ko", text: "집에 가고 싶어요", translation_ko: "집에 가고 싶어요", roman: "ji-be ga-go si-peo-yo" },
    { lang: "ko", text: "내일 만나요", translation_ko: "내일 만나요", roman: "nae-il man-na-yo" },
    { lang: "ko", text: "준비됐어요", translation_ko: "준비됐어요", roman: "jun-bi-dwae-sseo-yo" },
    { lang: "ko", text: "시작하겠습니다", translation_ko: "시작하겠습니다", roman: "si-jak-ha-get-seum-ni-da" },
    { lang: "ko", text: "확인해 보겠습니다", translation_ko: "확인해 보겠습니다", roman: "hwa-gin-hae bo-get-seum-ni-da" },
    { lang: "ko", text: "하나 둘 셋 넷 다섯", translation_ko: "1, 2, 3, 4, 5", roman: "ha-na dul set net da-seot" },
    // English
    { lang: "en", text: "Hello", translation_ko: "안녕하세요", roman: "hə-loʊ" },
    { lang: "en", text: "Hello, nice to meet you", translation_ko: "안녕하세요, 만나서 반갑습니다", roman: "hə-loʊ naɪs tu miːt juː" },
    { lang: "en", text: "Nice to meet you", translation_ko: "만나서 반갑습니다", roman: "naɪs tu miːt juː" },
    { lang: "en", text: "Thank you very much", translation_ko: "대단히 감사합니다", roman: "θæŋk juː vɛ-ri mʌtʃ" },
    { lang: "en", text: "Thank you", translation_ko: "감사합니다", roman: "θæŋk juː" },
    { lang: "en", text: "How are you doing", translation_ko: "잘 지내시나요", roman: "haʊ ɑːr juː duː-ɪŋ" },
    { lang: "en", text: "How are you today", translation_ko: "오늘 어떠신가요", roman: "haʊ ɑːr juː tə-deɪ" },
    { lang: "en", text: "I am doing fine", translation_ko: "잘 지내고 있습니다", roman: "aɪ æm duː-ɪŋ faɪn" },
    { lang: "en", text: "Please help me", translation_ko: "제발 도와주세요", roman: "pliːz hɛlp miː" },
    { lang: "en", text: "Can you help me", translation_ko: "도와주실 수 있나요", roman: "kæn juː hɛlp miː" },
    { lang: "en", text: "Excuse me", translation_ko: "실례합니다", roman: "ɪk-skjuːz miː" },
    { lang: "en", text: "Good morning", translation_ko: "좋은 아침입니다", roman: "ɡʊd mɔːr-nɪŋ" },
    { lang: "en", text: "Good afternoon", translation_ko: "안녕하세요 (오후 인사)", roman: "ɡʊd æf-tər-nuːn" },
    { lang: "en", text: "Good evening", translation_ko: "좋은 저녁입니다", roman: "ɡʊd iːv-nɪŋ" },
    { lang: "en", text: "Good night", translation_ko: "안녕히 주무세요", roman: "ɡʊd naɪt" },
    { lang: "en", text: "See you later", translation_ko: "나중에 봐요", roman: "siː juː leɪ-tər" },
    { lang: "en", text: "See you tomorrow", translation_ko: "내일 봐요", roman: "siː juː tə-mɑː-roʊ" },
    { lang: "en", text: "Goodbye", translation_ko: "안녕히 가세요", roman: "ɡʊd-baɪ" },
    { lang: "en", text: "I love you", translation_ko: "사랑해요", roman: "aɪ lʌv juː" },
    { lang: "en", text: "What is your name", translation_ko: "이름이 무엇인가요", roman: "wʌt ɪz jʊər neɪm" },
    { lang: "en", text: "What time is it", translation_ko: "지금 몇 시인가요", roman: "wʌt taɪm ɪz ɪt" },
    { lang: "en", text: "Where are you going", translation_ko: "어디 가시나요", roman: "wɛər ɑːr juː ɡoʊ-ɪŋ" },
    { lang: "en", text: "Where is the bathroom", translation_ko: "화장실이 어디인가요", roman: "wɛər ɪz ðə bæθ-ruːm" },
    { lang: "en", text: "How much is this", translation_ko: "이거 얼마인가요", roman: "haʊ mʌtʃ ɪz ðɪs" },
    { lang: "en", text: "Have a nice day", translation_ko: "좋은 하루 보내세요", roman: "hæv ə naɪs deɪ" },
    { lang: "en", text: "I am very happy", translation_ko: "저는 정말 기뻐요", roman: "aɪ æm vɛ-ri hæ-pi" },
    { lang: "en", text: "Can you hear me", translation_ko: "제 말 들리시나요", roman: "kæn juː hɪər miː" },
    { lang: "en", text: "Wait a minute please", translation_ko: "잠시만 기다려 주세요", roman: "weɪt ə mɪ-nɪt pliːz" },
    { lang: "en", text: "Yes I understand", translation_ko: "네 이해했습니다", roman: "jɛs aɪ ʌn-dər-stænd" },
    { lang: "en", text: "I do not know", translation_ko: "잘 모르겠습니다", roman: "aɪ duː nɑːt noʊ" },
    { lang: "en", text: "Welcome everyone", translation_ko: "모두 환영합니다", roman: "wɛl-kʌm ɛv-ri-wʌn" },
    { lang: "en", text: "I am sorry", translation_ko: "죄송합니다", roman: "aɪ æm sɑː-ri" },
    { lang: "en", text: "No problem", translation_ko: "문제없습니다", roman: "noʊ prɑː-bləm" },
    { lang: "en", text: "Are you ready", translation_ko: "준비되셨나요", roman: "ɑːr juː rɛ-di" },
    { lang: "en", text: "Five four three two one", translation_ko: "5, 4, 3, 2, 1", roman: "faɪv fɔːr θriː tuː wʌn" },
    { lang: "en", text: "One two three four five", translation_ko: "1, 2, 3, 4, 5", roman: "wʌn tuː θriː fɔːr faɪv" },
    // Japanese
    { lang: "ja", text: "こんにちは", translation_ko: "안녕하세요", roman: "ko-n-ni-chi-wa" },
    { lang: "ja", text: "おはようございます", translation_ko: "좋은 아침입니다", roman: "o-ha-yo-u go-za-i-ma-su" },
    { lang: "ja", text: "ありがとうございます", translation_ko: "감사합니다", roman: "a-ri-ga-to-u go-za-i-ma-su" },
    { lang: "ja", text: "すみません", translation_ko: "죄송합니다 / 실례합니다", roman: "su-mi-ma-se-n" },
    { lang: "ja", text: "はじめまして", translation_ko: "처음 뵙겠습니다", roman: "ha-ji-me-ma-shi-te" },
    { lang: "ja", text: "よろしくお願いします", translation_ko: "잘 부탁드립니다", roman: "yo-ro-shi-ku o-ne-ga-i-shi-ma-su" },
    { lang: "ja", text: "さようなら", translation_ko: "안녕히 가세요", roman: "sa-yo-u-na-ra" },
    { lang: "ja", text: "おやすみなさい", translation_ko: "안녕히 주무세요", roman: "o-ya-su-mi-na-sa-i" },
    { lang: "ja", text: "お願いします", translation_ko: "부탁드립니다", roman: "o-ne-ga-i-shi-ma-su" },
    { lang: "ja", text: "大丈夫です", translation_ko: "괜찮습니다", roman: "da-i-jo-u-bu de-su", kana: "だいじょうぶです" },
    { lang: "ja", text: "わかりました", translation_ko: "알겠습니다", roman: "wa-ka-ri-ma-shi-ta" },
    { lang: "ja", text: "助けてください", translation_ko: "도와주세요", roman: "ta-su-ke-te ku-da-sa-i", kana: "たすけてください" },
    // Chinese
    { lang: "zh", text: "你好", translation_ko: "안녕하세요", roman: "nǐ hǎo" },
    { lang: "zh", text: "您好", translation_ko: "안녕하세요 (존칭)", roman: "nín hǎo" },
    { lang: "zh", text: "很高兴认识你", translation_ko: "만나서 반갑습니다", roman: "hěn gāo xìng rèn shi nǐ" },
    { lang: "zh", text: "非常感谢", translation_ko: "대단히 감사합니다", roman: "fēi cháng gǎn xiè" },
    { lang: "zh", text: "谢谢你", translation_ko: "감사합니다", roman: "xiè xie nǐ" },
    { lang: "zh", text: "对不起", translation_ko: "죄송합니다", roman: "duì bu qǐ" },
    { lang: "zh", text: "没关系", translation_ko: "괜찮습니다", roman: "méi guān xi" },
    { lang: "zh", text: "早上好", translation_ko: "좋은 아침입니다", roman: "zǎo shang hǎo" },
    { lang: "zh", text: "请等一下", translation_ko: "잠시만 기다려 주세요", roman: "qǐng děng yī xià" },
    { lang: "zh", text: "请帮帮我", translation_ko: "도와주세요", roman: "qǐng bāng bang wǒ" },
    { lang: "zh", text: "多少钱", translation_ko: "얼마인가요", roman: "duō shǎo qián" },
    { lang: "zh", text: "再见", translation_ko: "안녕히 계세요", roman: "zài jiàn" },
    // Spanish
    { lang: "es", text: "Hola, mucho gusto", translation_ko: "안녕하세요, 만나서 반갑습니다", roman: "o-la mu-cho gus-to" },
    { lang: "es", text: "Muchas gracias", translation_ko: "정말 감사합니다", roman: "mu-chas gra-cias" },
    { lang: "es", text: "Buenos días", translation_ko: "좋은 아침입니다", roman: "bue-nos dí-as" },
    { lang: "es", text: "Buenas tardes", translation_ko: "안녕하세요 (오후 인사)", roman: "bue-nas tar-des" },
    { lang: "es", text: "Por favor", translation_ko: "부탁합니다", roman: "por fa-vor" },
    { lang: "es", text: "¿Cómo estás?", translation_ko: "어떻게 지내시나요", roman: "co-mo es-tás" },
    { lang: "es", text: "Lo siento mucho", translation_ko: "정말 죄송합니다", roman: "lo sien-to mu-cho" },
    { lang: "es", text: "Necesito ayuda", translation_ko: "도움이 필요합니다", roman: "ne-ce-si-to a-yu-da" },
    { lang: "es", text: "Hasta luego", translation_ko: "나중에 봐요", roman: "has-ta lue-go" },
    { lang: "es", text: "¿Cuánto cuesta?", translation_ko: "얼마인가요", roman: "cuán-to cues-ta" },
  ];

  const COMPILED_LEXICON = RAW_LEXICON.map((item) => {
    const g2v = compilePhraseG2V(item.kana || item.text, item.lang, item.roman || "");
    return { ...item, is_custom: false, ...g2v };
  }).filter((item) => item.seq.length > 0);

  function parseCustomCandidates(contextHint, defaultLang = "auto") {
    const raw = (contextHint || "").trim();
    if (!raw) return [];
    const cleaned = raw.replace(/^(후보\s*문장|후보|선택지|candidates?)\s*[:：]\s*/i, "");
    const parts = cleaned
      .split(/[,/|;\n]+/)
      .map((p) => p.replace(/^["'“”‘’\s]+|["'“”‘’\s]+$/g, ""))
      .filter((p) => p.length >= 2);
    const isExplicit = parts.length >= 2 || cleaned !== raw;
    if (!isExplicit) return [];
    const out = [];
    for (const phrase of parts.slice(0, 20)) {
      const hasHangul = /[\uac00-\ud7a3]/.test(phrase);
      const hasKana = /[\u3040-\u30ff]/.test(phrase);
      const lang = hasHangul ? "ko" : hasKana ? "ja" : defaultLang !== "auto" ? defaultLang : "en";
      const g2v = compilePhraseG2V(phrase, lang);
      if (g2v.seq.length) {
        out.push({
          lang,
          text: phrase,
          translation_ko: phrase,
          roman: "",
          is_custom: true,
          ...g2v,
        });
      }
    }
    return out;
  }

  let visionModulePromise = null;

  function clamp01(v) { return Math.max(0, Math.min(1, v)); }
  function dist3d(a, b) {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }
  function round(v, d = 4) { const p = 10 ** d; return Math.round(v * p) / p; }
  function percentile(arr, p) {
    if (!arr.length) return 0;
    const sorted = [...arr].sort((a, b) => a - b);
    const idx = (p / 100) * (sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }
  function mean(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
  function std(arr) {
    if (arr.length < 2) return 0;
    const m = mean(arr);
    return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / arr.length);
  }
  function softmaxDict(scores) {
    const maxS = Math.max(...Object.values(scores));
    const exps = {};
    let total = 0;
    for (const [k, v] of Object.entries(scores)) { const e = Math.exp(v - maxS); exps[k] = e; total += e; }
    const out = {};
    for (const [k, v] of Object.entries(exps)) out[k] = round(v / (total || 1), 4);
    return out;
  }

  function edgePreservingSmooth1D(vals, preserveMinimaBelow = null) {
    const n = vals.length;
    if (n < 3) return [...vals];
    const out = [...vals];
    for (let i = 1; i < n - 1; i++) {
      const v = vals[i];
      if (preserveMinimaBelow !== null && v <= preserveMinimaBelow && v <= vals[i - 1] && v <= vals[i + 1]) continue;
      out[i] = 0.22 * vals[i - 1] + 0.56 * v + 0.22 * vals[i + 1];
    }
    return out;
  }

  async function loadVisionModule() {
    if (!visionModulePromise) visionModulePromise = import(MEDIAPIPE_ESM_URL);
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
      const onLoaded = () => { cleanup(); resolve(); };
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
    if (Math.abs((video.currentTime || 0) - target) < 0.006 && video.readyState >= 2) return;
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

  function analyzeInnerMouthPixelsCanvas(srcCtx, procW, procH, lms, mar) {
    if (mar < 0.022) return [0, 0];
    const ixs = INNER_LIP_INDICES.map((i) => lms[i].x * procW);
    const iys = INNER_LIP_INDICES.map((i) => lms[i].y * procH);
    const oxs = OUTER_LIP_INDICES.map((i) => lms[i].x * procW);
    const oys = OUTER_LIP_INDICES.map((i) => lms[i].y * procH);

    const x1 = Math.max(0, Math.floor(Math.min(...oxs)) - 1);
    const y1 = Math.max(0, Math.floor(Math.min(...oys)) - 1);
    const x2 = Math.min(procW, Math.ceil(Math.max(...oxs)) + 2);
    const y2 = Math.min(procH, Math.ceil(Math.max(...oys)) + 2);
    const bw = x2 - x1;
    const bh = y2 - y1;
    if (bw < 6 || bh < 4) return [0, 0];

    const ixMin = Math.max(0, Math.floor(Math.min(...ixs)) - x1);
    const ixMax = Math.min(bw, Math.ceil(Math.max(...ixs)) - x1);
    const iyMin = Math.max(0, Math.floor(Math.min(...iys)) - y1);
    const iyMax = Math.min(bh, Math.ceil(Math.max(...iys)) - y1);
    if (ixMax - ixMin < 3 || iyMax - iyMin < 2) return [0, 0];

    const imgData = srcCtx.getImageData(x1, y1, bw, bh).data;
    // Sample central 70% horizontal band of inner-lip bounding box + outer ring reference
    const cx0 = ixMin + Math.floor((ixMax - ixMin) * 0.15);
    const cx1 = ixMax - Math.floor((ixMax - ixMin) * 0.15);
    const cy0 = iyMin + Math.floor((iyMax - iyMin) * 0.12);
    const cy1 = iyMax - Math.floor((iyMax - iyMin) * 0.12);

    const ringV = [];
    for (let y = 0; y < bh; y += 2) {
      for (let x = 0; x < bw; x += 2) {
        if (x >= ixMin && x <= ixMax && y >= iyMin && y <= iyMax) continue;
        const off = (y * bw + x) * 4;
        const r = imgData[off], g = imgData[off + 1], b = imgData[off + 2];
        ringV.push(Math.max(r, g, b));
      }
    }
    const refV = ringV.length >= 6 ? percentile(ringV, 50) : 140;
    const teethVThresh = Math.max(126, Math.min(196, refV * 0.96));
    const darkVThresh = Math.max(36, Math.min(88, refV * 0.48));

    let innerCount = 0;
    let teethHits = 0;
    let darkHits = 0;
    for (let y = cy0; y <= cy1; y++) {
      for (let x = cx0; x <= cx1; x++) {
        const off = (y * bw + x) * 4;
        const r = imgData[off], g = imgData[off + 1], b = imgData[off + 2];
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const sat255 = maxC > 0 ? ((maxC - minC) / maxC) * 255 : 0;
        innerCount++;
        if (maxC >= teethVThresh && sat255 <= 78) teethHits++;
        if (maxC <= darkVThresh) darkHits++;
      }
    }
    if (innerCount < 6) return [0, 0];
    return [
      round(clamp01((teethHits / innerCount) / 0.24), 4),
      round(clamp01((darkHits / innerCount) / 0.38), 4),
    ];
  }

  function cropAlignedMouthRoiDataUrl(srcCanvas, lms, outW = 192, outH = 136) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    let sumX = 0, sumY = 0, minX = w, maxX = 0, minY = h, maxY = 0;
    for (const idx of OUTER_LIP_INDICES) {
      const px = lms[idx].x * w;
      const py = lms[idx].y * h;
      sumX += px; sumY += py;
      if (px < minX) minX = px; if (px > maxX) maxX = px;
      if (py < minY) minY = py; if (py > maxY) maxY = py;
    }
    const cx = sumX / OUTER_LIP_INDICES.length;
    const cy = sumY / OUTER_LIP_INDICES.length;
    const cropW = Math.max((maxX - minX) * 1.88, (maxY - minY) * 2.45, 52);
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
    if (Math.abs(angle) > 0.02 && Math.abs(angle) < 0.72) ctx.rotate(-angle);
    ctx.scale(outW / cropW, outH / cropH);
    ctx.drawImage(srcCanvas, -cx, -cy);
    ctx.restore();

    return {
      canvas: roiCanvas,
      b64: roiCanvas.toDataURL("image/jpeg", 0.85).split(",")[1] || "",
    };
  }

  function selectExtremumKeyframes(frames, roiMap, p10Mar, maxTiles = 36) {
    let cands = frames.filter(
      (f) =>
        f.detected &&
        roiMap.has(f.frame_idx) &&
        (f.mar > p10Mar + 0.012 || f.velocity > 0.07 || f.pucker_score > 0.24 || f.bilabial_score > 0.45),
    );
    if (cands.length < 10) cands = frames.filter((f) => f.detected && roiMap.has(f.frame_idx));
    if (!cands.length) return [];

    const cueTag = (f) => {
      if (f.labiodental_score >= 0.42) return "LD";
      if (f.bilabial_score >= 0.55 && f.mar < 0.065) return "BI";
      if (f.pucker_score >= 0.42) return "RD";
      if (f.spread_score >= 0.35 && f.mar >= 0.07) return "SP";
      if (f.mar >= 0.16) return "OP";
      return "";
    };

    if (cands.length <= maxTiles) {
      return cands.map((f) => ({ t: f.t, tag: cueTag(f), ...roiMap.get(f.frame_idx) }));
    }

    const prio = new Set();
    for (let i = 1; i < cands.length - 1; i++) {
      const mPrev = cands[i - 1].mar, mCur = cands[i].mar, mNext = cands[i + 1].mar;
      const pCur = cands[i].pucker_score;
      if (mCur >= mPrev && mCur >= mNext && mCur > p10Mar + 0.04) prio.add(i);
      else if (mCur <= mPrev && mCur <= mNext && (cands[i].bilabial_score >= 0.45 || mPrev > mCur + 0.03 || mNext > mCur + 0.03)) prio.add(i);
      else if ((pCur >= 0.48 && pCur >= cands[i - 1].pucker_score && pCur >= cands[i + 1].pucker_score) || cands[i].labiodental_score >= 0.42) prio.add(i);
    }

    let chosen = [...prio].sort((a, b) => a - b);
    if (chosen.length > maxTiles) {
      const sub = [];
      for (let k = 0; k < maxTiles; k++) sub.push(chosen[Math.round((k * (chosen.length - 1)) / (maxTiles - 1))]);
      chosen = sub;
    } else if (chosen.length < maxTiles) {
      const uniform = [];
      for (let k = 0; k < maxTiles; k++) uniform.push(Math.round((k * (cands.length - 1)) / (maxTiles - 1)));
      const extras = uniform.filter((u) => !prio.has(u));
      const need = maxTiles - chosen.length;
      for (let k = 0; k < Math.min(need, extras.length); k++) {
        prio.add(extras[Math.round((k * (extras.length - 1)) / Math.max(1, Math.min(need, extras.length) - 1))]);
      }
      chosen = [...prio].sort((a, b) => a - b);
    }

    return chosen.map((idx) => ({
      t: cands[idx].t,
      tag: cueTag(cands[idx]),
      ...roiMap.get(cands[idx].frame_idx),
    }));
  }

  function buildContactSheet(roisWithMeta, cols = 6) {
    if (!roisWithMeta.length) return { dataUrl: null, b64: "" };
    const tileW = 192;
    const tileH = 136;
    const pad = 6;
    const rows = Math.ceil(roisWithMeta.length / cols);
    const canvas = document.createElement("canvas");
    canvas.width = cols * tileW + (cols + 1) * pad;
    canvas.height = rows * tileH + (rows + 1) * pad;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#161A1E";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    roisWithMeta.forEach((item, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = pad + c * (tileW + pad);
      const y = pad + r * (tileH + pad);
      ctx.drawImage(item.canvas, x, y, tileW, tileH);

      const label = `${item.t.toFixed(2)}s${item.tag ? " " + item.tag : ""}`;
      ctx.fillStyle = "rgba(16, 20, 24, 0.86)";
      ctx.fillRect(x + 4, y + 4, item.tag ? 76 : 54, 18);
      ctx.fillStyle = "#F0F4F8";
      ctx.font = "11px monospace";
      ctx.fillText(label, x + 8, y + 17);

      ctx.strokeStyle = "#3E4852";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, tileW - 1, tileH - 1);
    });

    const dataUrl = canvas.toDataURL("image/jpeg", 0.86);
    return { dataUrl, b64: dataUrl.split(",")[1] || "" };
  }

  function decodeViterbiAndPosteriors(frames, fps) {
    const n = frames.length;
    const numStates = ALL_STATES.length;
    const detected = frames.filter((f) => f.detected);
    if (!n || !detected.length) {
      return { decoded: frames.map(() => "SIL"), activePosteriors: frames.map(() => new Array(8).fill(0)) };
    }

    const mars = detected.map((f) => f.mar);
    const spreads = detected.map((f) => f.spread_score || 0);
    const p15 = percentile(mars, 15);
    const p85 = percentile(mars, 85);
    const marMax = Math.max(...mars);
    const marSpan = Math.max(marMax - p15, 0.05);
    const spreadRef = Math.max(0.4, percentile(spreads, 90));

    const openThresh = Math.max(0.135, p15 + 0.48 * marSpan);
    const spreadMinMar = Math.max(0.05, p15 + 0.13 * marSpan);
    const silMar = Math.min(0.052, p15 + 0.08 * marSpan);

    const emissions = Array.from({ length: n }, () => new Array(numStates).fill(-4.0));
    const activePosteriors = Array.from({ length: n }, () => new Array(8).fill(0));

    for (let i = 0; i < n; i++) {
      const f = frames[i];
      if (!f.detected) {
        emissions[i][0] = 3.0;
        continue;
      }
      const mar = f.mar;
      const pucker = f.pucker_score || 0;
      const spread = f.spread_score || 0;
      const spreadRel = Math.min(1.0, spread / spreadRef);
      const prot = f.protrusion_score || 0;
      const bilabial = f.bilabial_score || 0;
      const labiodental = f.labiodental_score || 0;
      const teeth = f.teeth_score || 0;
      const cavity = f.cavity_score || 0;
      const jaw = f.jaw_open || 0;
      const vel = f.velocity || 0;

      const prevMar = i > 0 && frames[i - 1].detected ? frames[i - 1].mar : mar;
      const nextMar = i + 1 < n && frames[i + 1].detected ? frames[i + 1].mar : mar;
      let leftMax = mar;
      for (let k = Math.max(0, i - 8); k < i; k++) {
        if (frames[k].detected && frames[k].mar > leftMax) leftMax = frames[k].mar;
      }
      let rightMax = mar;
      for (let k = i + 1; k < Math.min(n, i + 9); k++) {
        if (frames[k].detected && frames[k].mar > rightMax) rightMax = frames[k].mar;
      }
      const leftOpen = leftMax > silMar + 0.038;
      const rightOpen = rightMax > silMar + 0.038;
      const flankedBoth = leftOpen && rightOpen;
      const flankedAny = leftOpen || rightOpen;
      const localValley = mar <= prevMar + 0.004 && mar <= nextMar + 0.004 && flankedBoth;

      let sSil;
      if (mar <= silMar + 0.008 && pucker < 0.28 && !flankedBoth && bilabial < 0.56) {
        sSil = 2.85 + Math.max(0, silMar - mar) * 10;
      } else if (mar <= silMar && vel < 0.08 && !flankedAny && bilabial < 0.56) {
        sSil = 2.4;
      } else {
        sSil = -1.3 - mar * 6 - vel * 2.4;
      }

      let sBi = -1.6;
      if (mar < 0.048 && ((flankedBoth && bilabial >= 0.38 && spread < 0.09) || bilabial >= 0.58)) {
        sBi = 1.35 + bilabial * 2.65 + (localValley ? 0.55 : 0) - cavity * 2.2 - teeth * 1.6 - spread * 2.0;
      } else if (mar < 0.072 && localValley && bilabial >= 0.4 && cavity < 0.08 && spread < 0.09) {
        sBi = 1.15 + bilabial * 2.0;
      }

      let sLd = -1.8;
      if (mar >= 0.022 && mar <= 0.185 && pucker < 0.38) sLd = -0.5 + labiodental * 3.8 + teeth * 0.85;

      const roundDrive = pucker * 0.82 + prot * 0.26;
      let sRd =
        -0.85 +
        roundDrive * 4.15 +
        Math.min(mar / Math.max(openThresh, 0.14), 1.1) * 0.82 +
        cavity * 0.45 +
        (pucker >= 0.45 ? 0.55 : 0) -
        spread * 1.45;
      if (mar < 0.042 && cavity < 0.02) sRd -= 1.4;

      const openRatio = mar / Math.max(openThresh, 0.13);
      const sOp =
        -0.95 +
        Math.min(openRatio, 1.45) * 2.15 +
        jaw * 0.95 +
        cavity * 0.85 -
        pucker * 2.65 -
        spread * 1.85;

      const inSpMar = mar >= spreadMinMar * 0.8 && mar <= Math.max(0.25, p85 * 0.92) ? 1.0 : 0.4;
      let sSp = -0.8 + (spread * 2.15 + spreadRel * 1.25 + teeth * 0.9) * inSpMar - pucker * 1.85;
      if (mar < 0.04) sSp -= 1.2;

      let sCu = -1.35;
      if (mar >= 0.036 && mar <= 0.125 && pucker < 0.22 && spread < 0.36) {
        const flat = 1.0 - Math.abs(spread - 0.18) * 1.5;
        sCu = 0.8 + Math.max(0, flat) * 1.25 + teeth * 0.3 - cavity * 0.45;
      } else if (mar >= 0.006 && mar < 0.036 && flankedBoth && pucker < 0.18 && spread >= 0.07 && spread <= 0.3) {
        sCu = 1.75 + spread * 2.2;
      }

      let sPr = -1.55;
      if (mar >= 0.035 && mar <= 0.145 && pucker >= 0.26 && pucker <= 0.58 && teeth >= 0.22) {
        sPr = 0.15 + pucker * 1.85 + prot * 0.8 + teeth * 0.95 + spread * 0.35;
      }

      let sDa = -0.8;
      if (mar > silMar + 0.008 || vel >= 0.09 || teeth >= 0.25 || (flankedBoth && cavity >= 0.1)) {
        const narrowPref = 1.0 - Math.min(Math.abs(mar - 0.095) / 0.135, 1.0);
        sDa = 0.48 + narrowPref * 1.05 + teeth * 0.85 + vel * 0.5 - pucker * 1.15 - spread * 0.65;
      }

      const sc = [sSil, sBi, sLd, sRd, sOp, sSp, sCu, sPr, sDa];
      emissions[i] = sc;

      const act = sc.slice(1).map((v) => v * 1.65);
      const maxA = Math.max(...act);
      const exps = act.map((v) => Math.exp(v - maxA));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1e-6;
      activePosteriors[i] = exps.map((v) => v / sumE);
    }

    // Viterbi DP
    const dp = Array.from({ length: n }, () => new Array(numStates).fill(0));
    const back = Array.from({ length: n }, () => new Array(numStates).fill(0));
    dp[0] = [...emissions[0]];

    for (let t = 1; t < n; t++) {
      for (let nxt = 0; nxt < numStates; nxt++) {
        let bestVal = -1e9;
        let bestPrev = 0;
        for (let prv = 0; prv < numStates; prv++) {
          const val = dp[t - 1][prv] + TRANS_LOG_MAT[prv][nxt];
          if (val > bestVal) { bestVal = val; bestPrev = prv; }
        }
        back[t][nxt] = bestPrev;
        dp[t][nxt] = bestVal + emissions[t][nxt];
      }
    }

    const path = new Array(n).fill(0);
    let lastBest = 0;
    for (let s = 1; s < numStates; s++) if (dp[n - 1][s] > dp[n - 1][lastBest]) lastBest = s;
    path[n - 1] = lastBest;
    for (let t = n - 1; t > 0; t--) path[t - 1] = back[t][path[t]];

    const decoded = path.map((idx) => ALL_STATES[idx]);
    const maxMedialClosureFrames = Math.max(6, Math.round(0.75 * fps));
    let i = 0;
    while (i < n) {
      if (decoded[i] === "SIL") {
        let j = i;
        while (j < n && decoded[j] === "SIL") j++;
        if (i > 0 && j < n && j - i <= maxMedialClosureFrames) {
          for (let k = i; k < j; k++) {
            const fk = frames[k];
            const mk = fk.mar || 0;
            const spk = fk.spread_score || 0;
            const pkk = fk.pucker_score || 0;
            const bik = fk.bilabial_score || 0;
            const cavk = fk.cavity_score || 0;
            if (spk >= 0.075 && pkk < 0.22 && mk < 0.08) decoded[k] = S_CU;
            else if (mk < 0.028 && cavk < 0.06 && spk < 0.075 && bik >= 0.34) decoded[k] = S_BI;
            else decoded[k] = S_DA;
          }
        }
        i = j;
      } else i++;
    }

    return { decoded, activePosteriors };
  }

  function softPosteriorDtwSimilarity(activePost, refIdxs) {
    let post = activePost;
    let tLen = post.length;
    const mLen = refIdxs.length;
    if (!tLen || !mLen) return 0;

    if (tLen > 48) {
      const sub = [];
      for (let i = 0; i < 48; i++) sub.push(post[Math.round((i * (tLen - 1)) / 47)]);
      post = sub;
      tLen = 48;
    }

    // costMat[t][j]
    const costMat = Array.from({ length: tLen }, (_, t) => {
      const p = post[t];
      const aff8 = new Array(8).fill(0);
      for (let k = 0; k < 8; k++) {
        let s = 0;
        for (let c = 0; c < 8; c++) s += p[c] * SIM_MATRIX[c][k];
        aff8[k] = Math.max(1e-4, Math.min(1, s));
      }
      return refIdxs.map((rIdx) => 1.0 - Math.pow(aff8[rIdx], 0.75));
    });

    const dp = Array.from({ length: tLen }, () => new Array(mLen).fill(1e9));
    dp[0][0] = costMat[0][0];
    for (let i = 1; i < tLen; i++) dp[i][0] = dp[i - 1][0] + costMat[i][0] * 0.75;
    for (let j = 1; j < mLen; j++) dp[0][j] = dp[0][j - 1] + costMat[0][j] * 1.15;

    for (let i = 1; i < tLen; i++) {
      for (let j = 1; j < mLen; j++) {
        const c = costMat[i][j];
        dp[i][j] = Math.min(
          dp[i - 1][j - 1] + c,
          dp[i - 1][j] + c * 0.72,
          dp[i][j - 1] + c * 1.22 + 0.12,
        );
      }
    }
    const denom = tLen * 0.78 + mLen * 0.36;
    return Math.max(0.05, Math.min(0.99, 1.0 - dp[tLen - 1][mLen - 1] / Math.max(denom, 1)));
  }

  function discreteNwSimilarity(obsSeq, refSeq) {
    const n = obsSeq.length, m = refSeq.length;
    if (!n || !m) return 0;
    const gap = 0.62;
    const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
    for (let i = 1; i <= n; i++) dp[i][0] = i * gap;
    for (let j = 1; j <= m; j++) dp[0][j] = j * gap;
    for (let i = 1; i <= n; i++) {
      const ia = VISEME_TO_IDX[obsSeq[i - 1]] ?? -1;
      for (let j = 1; j <= m; j++) {
        const ib = VISEME_TO_IDX[refSeq[j - 1]] ?? -1;
        const sub = ia === ib ? 0 : ia >= 0 && ib >= 0 ? 1 - SIM_MATRIX[ia][ib] : 1;
        dp[i][j] = Math.min(dp[i - 1][j - 1] + sub, dp[i - 1][j] + gap, dp[i][j - 1] + gap);
      }
    }
    return Math.max(0.05, Math.min(0.99, 1 - dp[n][m] / Math.max(n, m)));
  }

  function anchorProsodyConsistency(obsSyl, obsBi, obsLd, obsRd, entry) {
    const refSyl = Math.max(1, entry.syllables || 1);
    const expPeaks = Math.max(1, refSyl * 0.68);
    const sylDiff = Math.abs(Math.max(1, obsSyl) - expPeaks) / Math.max(expPeaks, 2);
    const sylSim = Math.exp(-0.85 * sylDiff * sylDiff);

    const refBi = entry.bilabial_count || 0;
    let biSim = Math.exp(-0.38 * Math.abs(obsBi - refBi));
    if (refBi === 0 && obsBi >= 2) biSim *= 0.72;
    else if (refBi >= 2 && obsBi === 0) biSim *= 0.68;

    const refLd = (entry.labiodental_count || 0) > 0;
    const ldSim = obsLd && refLd ? 1.0 : !obsLd && !refLd ? 0.94 : obsLd && !refLd ? 0.55 : 0.76;
    const rdSim = (obsRd > 0) === ((entry.round_count || 0) > 0) ? 1.0 : 0.74;

    return 0.42 * sylSim + 0.34 * biSim + 0.14 * ldSim + 0.1 * rdSim;
  }

  const KO_DRAFT_MAP = {
    "BILABIAL|OPEN_VOWEL": "마/바",
    "BILABIAL|SPREAD_VOWEL": "미/비",
    "BILABIAL|ROUND_VOWEL": "모/보",
    "BILABIAL|CLOSE_UNROUNDED": "므/브",
    "DENTAL_ALVEOLAR|OPEN_VOWEL": "나/사/다",
    "DENTAL_ALVEOLAR|SPREAD_VOWEL": "니/시/네",
    "DENTAL_ALVEOLAR|ROUND_VOWEL": "노/소/도",
    "DENTAL_ALVEOLAR|CLOSE_UNROUNDED": "스/드/느",
    "PALATAL_ROUND|OPEN_VOWEL": "자/차",
    "PALATAL_ROUND|SPREAD_VOWEL": "지/시/치",
    "PALATAL_ROUND|ROUND_VOWEL": "주/조/초",
    "LABIODENTAL|OPEN_VOWEL": "파(fa)",
    "LABIODENTAL|SPREAD_VOWEL": "피(fi/ve)",
    "LABIODENTAL|ROUND_VOWEL": "포(fo)",
    "|OPEN_VOWEL": "아/하",
    "|SPREAD_VOWEL": "이/에",
    "|ROUND_VOWEL": "오/우",
    "|CLOSE_UNROUNDED": "으",
    "|PALATAL_ROUND": "쉬/추",
  };

  function reconstructSyllableDraft(frames, peakIdxs) {
    if (!frames.length) return "";
    if (!peakIdxs.length) {
      const vis = collapseConsecutive(frames.map((f) => f.viseme).filter((v) => v && v !== "SIL")).slice(0, 8);
      return vis.map((v) => KO_DRAFT_MAP[`|${v}`] || "아/어").join(" - ");
    }
    const drafts = [];
    const n = frames.length;
    peakIdxs.slice(0, 14).forEach((pk, idxPos) => {
      const onsetStart = Math.max(idxPos > 0 ? peakIdxs[idxPos - 1] + 1 : Math.max(0, pk - 5), pk - 4);
      const codaEnd = Math.min(idxPos + 1 < peakIdxs.length ? peakIdxs[idxPos + 1] : Math.min(n, pk + 5), pk + 4);
      let onset = "";
      for (let k = onsetStart; k < pk; k++) {
        const vk = frames[k].viseme;
        if ([S_BI, S_LD, S_PR, S_DA].includes(vk)) {
          onset = vk;
          if (vk === S_BI || vk === S_LD) break;
        }
      }
      const win = frames.slice(Math.max(0, pk - 1), Math.min(n, pk + 2));
      const avgPuck = mean(win.map((w) => w.pucker_score || 0));
      const avgSpr = mean(win.map((w) => w.spread_score || 0));
      const avgMar = mean(win.map((w) => w.mar || 0));
      const nucleus = avgPuck >= 0.38 ? (avgMar < 0.12 && avgSpr > 0.2 ? S_PR : S_RD) : avgSpr >= 0.32 && avgMar < 0.26 ? S_SP : avgMar < 0.115 ? S_CU : S_OP;
      let base = KO_DRAFT_MAP[`${onset}|${nucleus}`] || KO_DRAFT_MAP[`|${nucleus}`] || "아/어";
      let hasBiCoda = false;
      for (let k = pk + 1; k < codaEnd; k++) if (frames[k].viseme === S_BI) hasBiCoda = true;
      if (hasBiCoda) base += "(+ㅁ/ㅂ)";
      drafts.push(`[${base}]`);
    });
    return drafts.join(" ");
  }

  function detectSyllablePeaks(frames, labels) {
    const n = frames.length;
    if (n < 3) return { syllable_count: 0, syllable_rate_hz: 0, isochrony_cv: 0, active_speech_sec: 0, peak_times: [], peak_indices: [] };
    const dt = Math.max(frames[1].t - frames[0].t, 0.001);
    const env = frames.map((f) => (f.detected ? f.mar + 0.32 * (f.jaw_open || 0) + 0.12 * (f.cavity_score || 0) : 0));
    const smooth = env.map((_, idx) => env[Math.max(0, idx - 1)] * 0.22 + env[idx] * 0.56 + env[Math.min(n - 1, idx + 1)] * 0.22);
    const activeVals = [];
    for (let i = 0; i < n; i++) if (labels[i] !== "SIL") activeVals.push(smooth[i]);
    const activeSpeechSec = activeVals.length * dt;
    if (activeSpeechSec <= 0.05) {
      return { syllable_count: 0, syllable_rate_hz: 0, isochrony_cv: 0, active_speech_sec: 0, peak_times: [], peak_indices: [] };
    }
    const baseline = percentile(activeVals, 22);
    const floor = Math.max(0.065, baseline + Math.max(0.032, (Math.max(...activeVals) - baseline) * 0.2));
    const minGap = Math.max(2, Math.round(0.135 / dt));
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
      peak_indices: peaks,
    };
  }

  function alignPhrase(text, activeSegments) {
    if (!activeSegments.length) return [];
    const words = text.replace(/[,?.]/g, " ").split(/\s+/).filter(Boolean);
    const list = words.length ? words : [text];
    const totalDur = activeSegments.reduce((acc, s) => acc + Math.max(s.duration_sec, 0.04), 0) || 1;
    let cum = 0;
    return activeSegments.map((seg, idx) => {
      const d = Math.max(seg.duration_sec, 0.04);
      const ratio = (cum + d * 0.5) / totalDur;
      cum += d;
      return {
        index: idx,
        start_sec: seg.start_sec,
        end_sec: seg.end_sec,
        duration_sec: seg.duration_sec,
        viseme: seg.viseme,
        label_ko: seg.label_ko,
        phonemes_ko: seg.phonemes_ko,
        estimated_token: list[Math.min(list.length - 1, Math.floor(ratio * list.length))],
        confidence: seg.confidence,
        thumbnail_b64: seg.thumbnail_b64,
      };
    });
  }

  function analyzeVisemesAndEstimate(frames, summary, roiMap, languageHint, contextHint) {
    const fps = summary.fps || 24;
    const { decoded: labels, activePosteriors } = decodeViterbiAndPosteriors(frames, fps);
    frames.forEach((f, idx) => { f.viseme = labels[idx]; });

    const dt = frames.length >= 2 ? Math.max(frames[1].t - frames[0].t, 1 / fps) : 1 / fps;
    const segments = [];
    let i = 0, segIdx = 0;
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
      let conf = 0.58;
      if (lbl !== "SIL") {
        const actIdx = STATE_TO_IDX[lbl] - 1;
        const meanPost = actIdx >= 0 ? mean(activePosteriors.slice(i, j).map((row) => row[actIdx])) : 0.45;
        conf = Math.min(0.95, 0.48 + meanPost * 0.34 + Math.min(durSec, 0.35) * 0.25 + Math.min(summary.detected_ratio, 1) * 0.12);
      }
      segments.push({
        index: segIdx++,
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
        thumbnail_b64: roiMap.get(midFrame)?.b64 || "",
      });
      i = j;
    }

    const prosodyFull = detectSyllablePeaks(frames, labels);
    const peakIdxs = prosodyFull.peak_indices;
    let syllableDraft = reconstructSyllableDraft(frames, peakIdxs);
    const prosody = {
      syllable_count: prosodyFull.syllable_count,
      syllable_rate_hz: prosodyFull.syllable_rate_hz,
      isochrony_cv: prosodyFull.isochrony_cv,
      active_speech_sec: prosodyFull.active_speech_sec,
      peak_times: prosodyFull.peak_times,
    };

    const activeSegments = segments.filter((s) => s.viseme !== "SIL");
    const dtwSeq = [];
    for (const s of activeSegments) {
      if ((s.viseme === S_DA || s.viseme === S_CU) && s.duration_sec < 0.065) continue;
      if (dtwSeq.length && dtwSeq[dtwSeq.length - 1] === s.viseme) continue;
      dtwSeq.push(s.viseme);
    }
    const obsSeq = dtwSeq.length ? dtwSeq : activeSegments.map((s) => s.viseme);
    const obsActivePost = activePosteriors.filter((_, idx) => labels[idx] !== "SIL");

    const activeLabels = labels.filter((l) => l !== "SIL");
    const totalActive = Math.max(activeLabels.length, 1);
    const ratios = {};
    for (const k of ACTIVE_VISEMES) ratios[k] = round(activeLabels.filter((l) => l === k).length / totalActive, 4);

    const obsBiCount = obsSeq.filter((v) => v === S_BI).length;
    const obsRdCount = obsSeq.filter((v) => v === S_RD || v === S_PR).length;
    const ldR = ratios.LABIODENTAL || 0, rdR = ratios.ROUND_VOWEL || 0, cuR = ratios.CLOSE_UNROUNDED || 0;
    const opR = ratios.OPEN_VOWEL || 0, spR = ratios.SPREAD_VOWEL || 0, biR = ratios.BILABIAL || 0, prR = ratios.PALATAL_ROUND || 0;
    const obsLdPresent = ldR >= 0.045 || (summary.labiodental_max || 0) >= 0.5;
    const cv = prosody.isochrony_cv;

    let koEndingBigrams = 0;
    for (let k = 0; k < obsSeq.length - 1; k++) {
      const pair = `${obsSeq[k]}|${obsSeq[k + 1]}`;
      if (pair === "BILABIAL|CLOSE_UNROUNDED" || pair === "CLOSE_UNROUNDED|BILABIAL" || pair === "BILABIAL|SPREAD_VOWEL") koEndingBigrams++;
    }

    const logits = { ko: 0.88, en: 0.85, ja: 0.5, zh: 0.45, es: 0.4 };
    const taggedReasons = [];

    if (obsLdPresent) {
      logits.en += 1.5; logits.es += 0.65; logits.zh += 0.55; logits.ko -= 0.75; logits.ja -= 0.85;
      taggedReasons.push(["en", `순치 마찰음(f/v) 조음 패턴(비율 ${(ldR * 100).toFixed(1)}%)이 뚜렷해 영어·스페인어·중국어 가능성이 높습니다.`]);
    } else {
      logits.ko += 0.35; logits.ja += 0.25;
      taggedReasons.push(["ko", "뚜렷한 순치 마찰음(f/v)이 관찰되지 않아 한국어·일본어 등 비순치 언어권과 부합합니다."]);
    }

    if (cuR >= 0.095 || koEndingBigrams >= 2) {
      logits.ko += 0.85; logits.ja += 0.28;
      taggedReasons.push(["ko", `평순 고모음('으' 계열 ${(cuR * 100).toFixed(1)}%) 및 양순-평순 연쇄(-습니/-합니 계열) 조음 전이가 포착되었습니다.`]);
    }

    if (cv <= 0.34 && prosody.syllable_count >= 3) {
      logits.ko += 0.65; logits.ja += 0.52; logits.es += 0.3;
      taggedReasons.push(["ko", `음절 간격 변동계수(CV=${cv.toFixed(2)})가 균일해 음절박자 언어(한국어·일본어 등) 운율에 가깝습니다.`]);
    } else if (cv >= 0.36 && prosody.syllable_count >= 3) {
      logits.en += 0.92;
      taggedReasons.push(["en", `음절 간격 변동계수(CV=${cv.toFixed(2)})가 높아 강세박자 언어(영어 등)의 운율 특성을 보입니다.`]);
    }

    if ((spR >= 0.22 && summary.spread_max >= 0.72 && summary.pucker_max >= 0.82) || (summary.teeth_max >= 0.45 && summary.spread_max >= 0.7)) {
      logits.en += 1.05;
      taggedReasons.push(["en", `강한 평순 펼침(Spread 최대 ${summary.spread_max.toFixed(2)})·상악 치아 노출(${Math.round(summary.teeth_max * 100)}%)과 원순 오므림(${summary.pucker_max.toFixed(2)}) 대비가 뚜렷합니다.`]);
    } else if (rdR >= 0.14 && spR >= 0.12) {
      logits.ko += 0.3; logits.zh += 0.25;
      taggedReasons.push(["any", `원순 모음(${(rdR * 100).toFixed(1)}%)과 평순 모음(${(spR * 100).toFixed(1)}%)의 교차 전환이 활발합니다.`]);
    }

    if (biR >= 0.13) {
      logits.ko += 0.48; logits.en += 0.12;
      taggedReasons.push(["any", `양순 폐쇄음(ㅁ/ㅂ/ㅍ · p/b/m) 접촉 구간(${(biR * 100).toFixed(1)}%, ${obsBiCount}회)이 명확히 관측됩니다.`]);
    }
    if (prR >= 0.04) { logits.en += 0.28; logits.zh += 0.32; }
    if (opR >= 0.3) {
      logits.es += 0.2;
      if (summary.spread_max < 0.72) logits.ko += 0.25;
    }

    const customEntries = parseCustomCandidates(contextHint, languageHint);
    const candidatePool = [...customEntries, ...COMPILED_LEXICON];
    const lexMatches = [];

    if (obsSeq.length && obsActivePost.length) {
      const bestByLang = {};
      for (const entry of candidatePool) {
        const softSim = softPosteriorDtwSimilarity(obsActivePost, entry.idxs);
        const nwSim = discreteNwSimilarity(obsSeq, entry.seq);
        const ancSim = anchorProsodyConsistency(prosody.syllable_count, obsBiCount, obsLdPresent, obsRdCount, entry);
        let combined = 0.52 * softSim + 0.26 * nwSim + 0.22 * ancSim;
        if (entry.is_custom) combined = Math.min(0.99, combined + 0.08);
        lexMatches.push({ ...entry, dtw_similarity: round(combined, 4) });
        if (!entry.is_custom) bestByLang[entry.lang] = Math.max(bestByLang[entry.lang] || 0, combined);
      }
      for (const [lg, bSim] of Object.entries(bestByLang)) {
        if (logits[lg] !== undefined) logits[lg] += bSim * 1.55;
      }
    }

    if (LANG_META[languageHint] && logits[languageHint] !== undefined) {
      logits[languageHint] += 2.6;
      taggedReasons.unshift(["hint", `사용자가 지정한 언어 힌트(${LANG_META[languageHint].name_ko})를 우선 가중 반영했습니다.`]);
    }

    const probs = softmaxDict(logits);
    const rankedLangs = Object.entries(probs).sort((a, b) => b[1] - a[1]);
    const [primaryCode, primaryProb] = rankedLangs[0];
    const rankTag = (t) => (t === "hint" ? 0 : t === primaryCode ? 1 : t === "any" ? 2 : 3);
    const reasons = [...taggedReasons].sort((a, b) => rankTag(a[0]) - rankTag(b[0])).map((r) => r[1]);

    let primaryText = "감지된 발화 구간이 없습니다";
    let translationKo = primaryText;
    let phoneticReading = "(비젬 시퀀스 없음)";
    let speechConf = 0.15;
    let alternatives = [];
    let notes = "유효한 입술 움직임 구간이 감지되지 않았습니다.";
    let aligned = [];

    if (obsSeq.length && lexMatches.length) {
      const scoreFn = (it) => it.dtw_similarity * 0.76 + (probs[it.lang] || 0.1) * 0.36 + (it.is_custom ? 0.12 : 0);
      const ranked = [...lexMatches].sort((a, b) => scoreFn(b) - scoreFn(a));
      const seen = new Set();
      const unique = [];
      for (const item of ranked) {
        if (seen.has(item.text)) continue;
        seen.add(item.text);
        unique.push({
          text: item.text,
          language_code: item.lang,
          language_name_ko: (LANG_META[item.lang] || LANG_META.ko).name_ko,
          translation_ko: item.translation_ko,
          roman: item.roman,
          confidence: round(Math.min(0.93, Math.max(0.24, scoreFn(item))), 2),
          dtw_similarity: item.dtw_similarity,
        });
        if (unique.length >= 4) break;
      }

      phoneticReading = activeSegments.map((s) => VISEME_META[s.viseme].syllable_ko).filter(Boolean).join(" · ") || "(명확한 발화 움직임 없음)";
      const isLowSpeech =
        summary.mar_range < 0.045 ||
        (opR + spR < 0.05 && summary.mar_max < 0.19 && summary.cavity_max < 0.08) ||
        (prosody.syllable_count <= 1 && summary.mar_max < 0.16 && summary.cavity_max < 0.08);

      if (isLowSpeech) {
        primaryText = "입 움직임이 매우 작거나 무발화 상태로 추정됩니다";
        translationKo = primaryText;
        speechConf = 0.28;
        notes = `구강 개방 음영 및 개구·평순 모음 움직임이 거의 감지되지 않았습니다(MAR 최대 ${summary.mar_max.toFixed(3)}, 구강 개방도 ${summary.cavity_max.toFixed(2)}). 정면에서 입모양을 또렷하게 발음한 영상이나 Gemini API 키를 연결해 재분석해 보세요.`;
        aligned = alignPhrase("무발화", activeSegments.slice(0, 4));
        alternatives = [];
        syllableDraft = "";
      } else {
        primaryText = unique[0].text;
        translationKo = unique[0].translation_ko;
        speechConf = unique[0].confidence;
        const prefix = customEntries.length ? "사용자 후보 문장 G2V 매칭 및 " : "";
        notes = `${prefix}3D 포즈 보정 입술 동역학, 치아·구강 픽셀 단서, 9-상태 Viterbi 및 연속 Soft-DTW로 추정한 결과입니다. 사전 외 자유 문장 판독은 우측 상단 'AI 엔진 설정'에서 Gemini 4 VLM 키를 연결하거나 힌트 칸에 후보 문장(쉼표 구분)을 입력하면 정확도가 더욱 높아집니다.`;
        aligned = alignPhrase(primaryText, activeSegments);
        alternatives = unique.slice(1, 4);
      }
    }

    return {
      viseme_segments: segments,
      prosody,
      viseme_ratios: ratios,
      active_posteriors: obsActivePost,
      obs_anchors: {
        syllables: prosody.syllable_count,
        bilabial_count: obsBiCount,
        labiodental_present: obsLdPresent,
        round_count: obsRdCount,
      },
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
        syllable_draft: syllableDraft,
        confidence: round(speechConf, 2),
        alternatives,
        notes,
      },
      aligned_segments: aligned,
    };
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

    // Cross-verify & rerank Gemini candidates using G2V Soft-DTW against measured posteriors
    const pool = [];
    const pText = String(data.primary_text || "").trim();
    if (pText) {
      pool.push({
        text: pText,
        language_code: code,
        translation_ko: data.translation_ko || pText,
        vlm_conf: clamp01(Number(data.speech_confidence || 0.6)),
        is_primary: true,
      });
    }
    for (const a of data.alternatives || []) {
      const aText = String(a.text || "").trim();
      if (!aText || pool.some((x) => x.text === aText)) continue;
      pool.push({
        text: aText,
        language_code: String(a.language_code || code).toLowerCase().slice(0, 2),
        translation_ko: a.translation_ko || aText,
        vlm_conf: clamp01(Number(a.confidence || 0.4)),
        is_primary: false,
      });
    }

    const post = localPayload._active_posteriors || [];
    const anchors = localPayload._obs_anchors || null;
    for (const item of pool) {
      if (post.length > 0) {
        const g2v = compilePhraseG2V(item.text, item.language_code);
        if (g2v.idxs.length) {
          const softS = softPosteriorDtwSimilarity(post, g2v.idxs);
          const ancS = anchors
            ? anchorProsodyConsistency(anchors.syllables, anchors.bilabial_count, anchors.labiodental_present, anchors.round_count, g2v)
            : softS;
          const kinFit = 0.72 * softS + 0.28 * ancS;
          item.final_conf = 0.68 * item.vlm_conf + 0.32 * kinFit + (item.is_primary ? 0.04 : 0);
          continue;
        }
      }
      item.final_conf = item.vlm_conf;
    }
    pool.sort((a, b) => b.final_conf - a.final_conf);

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
        viseme: best ? best.viseme : S_DA,
        label_ko: seg.articulatory_note || (best ? best.label_ko : "발화 구간"),
        phonemes_ko: best ? best.phonemes_ko : "",
        estimated_token: seg.estimated_token || "",
        confidence: round(clamp01(Number(pool[0]?.final_conf || data.speech_confidence || 0.55)), 2),
        thumbnail_b64: best ? best.thumbnail_b64 : "",
      };
    });

    const top = pool[0];
    return {
      ...localPayload,
      analysis_engine: "gemini_hybrid",
      model_used: geminiResp.model_used || "gemini-4-neon",
      language_estimation: {
        primary_code: code,
        primary_language: data.language_name_ko || LANG_META[code]?.name_ko || localPayload.language_estimation.primary_language,
        primary_language_en: code.toUpperCase(),
        bcp47,
        confidence: round(clamp01(Number(data.language_confidence || 0.65)), 2),
        candidates: candidates.length ? candidates : localPayload.language_estimation.candidates,
        reasoning: data.language_reasoning?.length ? data.language_reasoning : localPayload.language_estimation.reasoning,
      },
      speech_estimation: {
        primary_text: top ? top.text : localPayload.speech_estimation.primary_text,
        translation_ko: top ? top.translation_ko : localPayload.speech_estimation.translation_ko,
        phonetic_reading: data.phonetic_reading || localPayload.speech_estimation.phonetic_reading,
        syllable_draft: String(data.visual_phoneme_trace || "").trim() || localPayload.speech_estimation.syllable_draft || "",
        confidence: top ? round(Math.max(0.2, Math.min(0.96, top.final_conf)), 2) : localPayload.speech_estimation.confidence,
        alternatives: pool.slice(1, 4).map((r) => ({
          text: r.text,
          language_code: r.language_code,
          language_name_ko: r.language_code.toUpperCase(),
          translation_ko: r.translation_ko,
          roman: "",
          confidence: round(Math.max(0.15, Math.min(0.92, r.final_conf)), 2),
        })),
        notes: data.notes || "",
      },
      aligned_segments: mergedAligned.length ? mergedAligned : localPayload.aligned_segments,
    };
  }

  async function analyzeVideo({ sourceUrl, sourceLabel, languageHint = "auto", contextHint = "", onProgress }) {
    const emit = typeof onProgress === "function" ? onProgress : () => {};
    emit(1, 15, "브라우저에서 MediaPipe 3D WASM 모델을 초기화하는 중…");

    const [video, landmarker] = await Promise.all([loadVideoElement(sourceUrl), createLandmarker()]);
    try {
      const origW = video.videoWidth || 640;
      const origH = video.videoHeight || 360;
      const rawDuration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 6.0;
      const durationSec = Math.min(20.0, rawDuration);
      const targetFps = durationSec > 12 ? 16 : 24;
      const totalSteps = Math.max(10, Math.min(360, Math.floor(durationSec * targetFps) + 1));
      const actualFps = totalSteps / Math.max(durationSec, 0.5);

      const scale = Math.min(1, 768 / origW);
      const procW = Math.max(2, Math.round(origW * scale));
      const procH = Math.max(2, Math.round(origH * scale));
      const workCanvas = document.createElement("canvas");
      workCanvas.width = procW;
      workCanvas.height = procH;
      const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });

      const framesOut = [];
      const roiMap = new Map();
      let lastTsMs = -1;

      emit(2, 24, `무음 영상 24 FPS 정밀 입술·치아·3D 돌출 계측 중… (0 / ${totalSteps})`);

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
            lip_width_norm: 0, lip_height_norm: 0, protrusion_raw: 0, protrusion_score: 0,
            teeth_score: 0, cavity_score: 0, head_yaw: 0, jaw_open: 0, pucker_score: 0,
            spread_score: 0, bilabial_score: 0, labiodental_score: 0, velocity: 0,
            blendshapes: {}, outer_lips: [], inner_lips: [], mouth_bbox: null,
          });
        } else {
          const lms = result.faceLandmarks[0];
          const p3 = (idx) => [lms[idx].x * procW, lms[idx].y * procH, (lms[idx].z || 0) * procW];
          const eyeDist3d = Math.max(dist3d(p3(33), p3(263)), 1);
          const innerVert = (dist3d(p3(13), p3(14)) + dist3d(p3(82), p3(87)) + dist3d(p3(312), p3(317))) / 3;
          const innerHoriz = Math.max(dist3d(p3(78), p3(308)), 1);
          const outerHoriz = Math.max(dist3d(p3(61), p3(291)), 1);
          const outerVert = dist3d(p3(0), p3(17));

          const mar = innerVert / innerHoriz;
          const outerMar = outerVert / outerHoriz;
          const lipWidthNorm = outerHoriz / eyeDist3d;
          const lipHeightNorm = outerVert / eyeDist3d;

          const lipCenterZ = ((lms[13].z || 0) + (lms[14].z || 0) + (lms[0].z || 0) + (lms[17].z || 0)) * 0.25;
          const rigidRefZ = ((lms[2].z || 0) + (lms[152].z || 0)) * 0.5;
          const protrusionRaw = ((rigidRefZ - lipCenterZ) * procW) / eyeDist3d;

          const dLeft = Math.abs(lms[1].x - lms[234].x);
          const dRight = Math.abs(lms[454].x - lms[1].x);
          const headYaw = (dLeft - dRight) / Math.max(dLeft + dRight, 1e-4);

          const [teethScore, cavityScore] = analyzeInnerMouthPixelsCanvas(workCtx, procW, procH, lms, mar);

          const bsMap = {};
          for (const k of KEY_BLENDSHAPES) bsMap[k] = 0;
          if (result.faceBlendshapes && result.faceBlendshapes.length) {
            for (const cat of result.faceBlendshapes[0].categories || []) {
              if (cat.categoryName in bsMap) bsMap[cat.categoryName] = round(cat.score, 4);
            }
          }

          const outerPoly = OUTER_LIP_INDICES.map((idx) => [round(lms[idx].x, 4), round(lms[idx].y, 4)]);
          const innerPoly = INNER_LIP_INDICES.map((idx) => [round(lms[idx].x, 4), round(lms[idx].y, 4)]);
          const xs = outerPoly.map((p) => p[0]), ys = outerPoly.map((p) => p[1]);
          const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
          const padX = (maxX - minX) * 0.45, padY = (maxY - minY) * 0.65;
          const mouthBbox = [
            round(Math.max(0, minX - padX), 4),
            round(Math.max(0, minY - padY), 4),
            round(Math.min(1, maxX + padX), 4),
            round(Math.min(1, maxY + padY), 4),
          ];

          const roi = cropAlignedMouthRoiDataUrl(workCanvas, lms, 192, 136);
          roiMap.set(fi, roi);

          framesOut.push({
            frame_idx: fi, t: round(t, 4), detected: true, mar: round(mar, 4), outer_mar: round(outerMar, 4),
            lip_width_norm: round(lipWidthNorm, 4), lip_height_norm: round(lipHeightNorm, 4),
            protrusion_raw: round(protrusionRaw, 4), protrusion_score: 0,
            teeth_score: teethScore, cavity_score: cavityScore, head_yaw: round(headYaw, 4),
            jaw_open: 0, pucker_score: 0, spread_score: 0, bilabial_score: 0, labiodental_score: 0, velocity: 0,
            blendshapes: bsMap, outer_lips: outerPoly, inner_lips: innerPoly, mouth_bbox: mouthBbox,
          });
        }

        if (fi % 8 === 0 || fi === totalSteps - 1) {
          const pct = 24 + Math.round(((fi + 1) / totalSteps) * 56);
          emit(2, pct, `무음 영상 3D 입술·치아 단서 추출 중… (${fi + 1} / ${totalSteps})`);
        }
      }

      const detected = framesOut.filter((f) => f.detected);
      if (!detected.length) {
        throw new Error("영상에서 얼굴이나 입술을 감지하지 못했습니다. 정면 얼굴과 입모양이 잘 보이는 밝은 영상을 사용해 주세요.");
      }

      emit(3, 86, "9-상태 Viterbi 및 G2V 연속 Soft-DTW로 언어·발화를 추정 중…");

      const smMars = edgePreservingSmooth1D(detected.map((f) => f.mar), 0.058);
      detected.forEach((f, idx) => { f.mar = round(smMars[idx], 4); });

      const frontal = detected.filter((f) => Math.abs(f.head_yaw) < 0.22);
      const refPool = frontal.length >= 6 ? frontal : detected;
      const medianW = percentile(refPool.map((f) => f.lip_width_norm), 50);
      const p30Prot = percentile(refPool.map((f) => f.protrusion_raw), 30);
      const mars = detected.map((f) => f.mar);
      const p10Mar = percentile(mars, 10);
      const p95Mar = percentile(mars, 95);

      for (const f of framesOut) {
        if (!f.detected) continue;
        const bs = f.blendshapes;
        const yawAbs = Math.abs(f.head_yaw);
        const poseRel = 1.0 - clamp01((yawAbs - 0.16) / 0.36) * 0.78;
        const wDelta = (f.lip_width_norm - medianW) / Math.max(medianW, 0.25);
        const protScore = clamp01(((f.protrusion_raw - p30Prot) / 0.032) * poseRel);

        const puckerBs = Math.max(bs.mouthPucker || 0, (bs.mouthFunnel || 0) * 0.92);
        const spreadBs = ((bs.mouthStretchLeft || 0) + (bs.mouthStretchRight || 0)) * 0.5 + ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) * 0.35;
        const widthContract = clamp01(-wDelta / 0.175) * poseRel;
        const widthExpand = clamp01(wDelta / 0.155) * poseRel;

        let puckerScore = clamp01(puckerBs * 0.56 * poseRel + widthContract * 0.48 + protScore * 0.26);
        if (f.mar < 0.045 && f.cavity_score < 0.02 && yawAbs > 0.2) puckerScore *= 0.25;
        const spreadScore = clamp01(spreadBs * 0.58 + widthExpand * 0.62 + f.teeth_score * 0.18);

        const press = ((bs.mouthPressLeft || 0) + (bs.mouthPressRight || 0)) * 0.5;
        const closeBs = bs.mouthClose || 0, rollU = bs.mouthRollUpper || 0, rollL = bs.mouthRollLower || 0, shrugL = bs.mouthShrugLower || 0;
        const noCavityBonus = f.cavity_score < 0.05 && f.teeth_score < 0.08 ? 1.0 : 0.55;
        const unspreadFactor = spreadScore >= 0.08 || wDelta > 0.03 ? 0.45 : 1.0;
        const biClosure = f.mar < 0.052 ? 1 : clamp01((0.088 - f.mar) / 0.036);
        const bilabialScore = clamp01(biClosure * noCavityBonus * unspreadFactor * (0.36 + 1.25 * press + 0.55 * closeBs + 0.4 * rollU));

        const inLdBand = f.mar >= 0.022 && f.mar <= 0.18 ? 1 : 0.25;
        let ldRaw = (Math.max(rollL * 1.12, shrugL * 0.92) + f.teeth_score * (rollL > 0.15 ? 0.28 : 0)) * inLdBand;
        if (puckerScore > 0.38) ldRaw *= 0.25;

        let jawOpen = clamp01((bs.jawOpen || 0) * 0.58 + Math.min(f.mar / 0.44, 1) * 0.48 + f.cavity_score * 0.2);
        if (f.mar < 0.045 && jawOpen > 0.12) jawOpen = Math.min(jawOpen, 0.22);

        f.protrusion_score = round(protScore, 4);
        f.pucker_score = round(puckerScore, 4);
        f.spread_score = round(spreadScore, 4);
        f.bilabial_score = round(bilabialScore, 4);
        f.labiodental_score = round(clamp01(ldRaw), 4);
        f.jaw_open = round(jawOpen, 4);
      }

      const smPuck = edgePreservingSmooth1D(detected.map((f) => f.pucker_score));
      const smSpr = edgePreservingSmooth1D(detected.map((f) => f.spread_score));
      detected.forEach((f, idx) => {
        f.pucker_score = round(smPuck[idx], 4);
        f.spread_score = round(smSpr[idx], 4);
      });

      let prevF = null;
      for (const f of framesOut) {
        if (!f.detected) { prevF = null; continue; }
        if (!prevF) f.velocity = 0;
        else {
          const dtF = Math.max(f.t - prevF.t, 1 / actualFps);
          const dMar = Math.abs(f.mar - prevF.mar) / dtF;
          const dW = Math.abs(f.lip_width_norm - prevF.lip_width_norm) / dtF;
          const dP = Math.abs(f.pucker_score - prevF.pucker_score) / dtF;
          f.velocity = round(clamp01((dMar * 1.45 + dW * 0.85 + dP * 0.6) / 4), 4);
        }
        prevF = f;
      }

      const extremumRois = selectExtremumKeyframes(framesOut, roiMap, p10Mar, 36);
      const contactSheet = buildContactSheet(extremumRois, 6);
      const keyframeImagesB64 = [];
      const kfCount = Math.min(8, extremumRois.length);
      for (let i = 0; i < kfCount; i++) {
        const idx = Math.round((i * (extremumRois.length - 1)) / Math.max(1, kfCount - 1));
        if (extremumRois[idx]?.b64) keyframeImagesB64.push(extremumRois[idx].b64);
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
        protrusion_max: round(Math.max(...detected.map((f) => f.protrusion_score)), 4),
        teeth_max: round(Math.max(...detected.map((f) => f.teeth_score)), 4),
        cavity_max: round(Math.max(...detected.map((f) => f.cavity_score)), 4),
        head_yaw_max: round(Math.max(...detected.map((f) => Math.abs(f.head_yaw))), 4),
        median_lip_width_norm: round(medianW, 4),
      };

      const localEst = analyzeVisemesAndEstimate(framesOut, summary, roiMap, languageHint, contextHint);

      return {
        job_id: `wasm_${Date.now()}`,
        source_label: sourceLabel || "무음 영상",
        silent_video_url: sourceUrl,
        contact_sheet_url: contactSheet.dataUrl,
        contact_sheet_b64: contactSheet.b64,
        keyframe_images_b64: keyframeImagesB64,
        _active_posteriors: localEst.active_posteriors,
        _obs_anchors: localEst.obs_anchors,
        analysis_engine: "local_kinematic",
        model_used: "MediaPipe WASM 3D + Viterbi + Soft-DTW",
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
      try { landmarker.close(); } catch { /* ignore */ }
      video.removeAttribute("src");
      video.load();
    }
  }

  window.VSRBrowserEngine = {
    analyzeVideo,
    mergeGeminiResult,
    compilePhraseG2V,
  };
})();
