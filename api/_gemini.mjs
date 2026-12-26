import { GoogleGenAI } from "@google/genai";

export const SUPPORTED_MODELS = ["gemini-4-neon", "gemini-helium", "gemini-4-carbon"];

export const BCP47_BY_CODE = {
  ko: "ko-KR",
  en: "en-US",
  ja: "ja-JP",
  zh: "zh-CN",
  es: "es-ES",
  fr: "fr-FR",
  de: "de-DE",
};

export const LIP_READ_SCHEMA = {
  type: "object",
  properties: {
    detected_speech: { type: "boolean" },
    language_code: { type: "string" },
    language_name_ko: { type: "string" },
    language_confidence: { type: "number" },
    language_candidates: {
      type: "array",
      items: {
        type: "object",
        properties: {
          code: { type: "string" },
          name_ko: { type: "string" },
          probability: { type: "number" },
        },
        required: ["code", "name_ko", "probability"],
      },
    },
    language_reasoning: {
      type: "array",
      items: { type: "string" },
    },
    primary_text: { type: "string" },
    translation_ko: { type: "string" },
    phonetic_reading: { type: "string" },
    speech_confidence: { type: "number" },
    alternatives: {
      type: "array",
      items: {
        type: "object",
        properties: {
          text: { type: "string" },
          language_code: { type: "string" },
          translation_ko: { type: "string" },
          confidence: { type: "number" },
        },
        required: ["text", "language_code", "translation_ko", "confidence"],
      },
    },
    aligned_segments: {
      type: "array",
      items: {
        type: "object",
        properties: {
          start_sec: { type: "number" },
          end_sec: { type: "number" },
          estimated_token: { type: "string" },
          articulatory_note: { type: "string" },
        },
        required: ["start_sec", "end_sec", "estimated_token", "articulatory_note"],
      },
    },
    notes: { type: "string" },
  },
  required: [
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
};

let envKeyCache = { checked: false, key: "", valid: false, message: "" };

export function resolveApiKey(headerKey) {
  if (headerKey && String(headerKey).trim()) {
    return String(headerKey).trim();
  }
  const envKey = (process.env.GOOGLE_API_KEY || process.env.GEMINI_API_KEY || "").trim();
  return envKey || null;
}

export async function readJsonBody(req) {
  if (req.body && typeof req.body === "object") return req.body;
  if (typeof req.body === "string" && req.body.trim()) return JSON.parse(req.body);
  return await new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => {
      try {
        const raw = Buffer.concat(chunks).toString("utf8");
        resolve(raw.trim() ? JSON.parse(raw) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

export async function verifyGeminiKey(apiKey, forceRefresh = false) {
  const cleanKey = (apiKey || "").trim();
  if (!cleanKey) {
    return { valid: false, model_tested: "gemini-helium", message: "API 키가 비어 있습니다." };
  }

  const isEnvKey = cleanKey === resolveApiKey(null);
  if (!forceRefresh && isEnvKey && envKeyCache.checked && envKeyCache.key === cleanKey) {
    return {
      valid: envKeyCache.valid,
      model_tested: "gemini-helium",
      message: envKeyCache.message,
    };
  }

  let res;
  try {
    const ai = new GoogleGenAI({ apiKey: cleanKey, httpOptions: { timeout: 12000 } });
    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      input: "ok",
      store: false,
    });
    const ok = Boolean(interaction && interaction.output_text !== undefined && interaction.output_text !== null);
    res = {
      valid: ok,
      model_tested: "gemini-helium",
      message: ok
        ? "Gemini API 키 인증에 성공했습니다. (gemini-helium 응답 확인)"
        : "응답이 비어 있습니다.",
    };
  } catch (err) {
    const errText = String(err?.message || err);
    const isAuthErr = /API_KEY_INVALID|400|401|403/i.test(errText);
    res = {
      valid: false,
      model_tested: "gemini-helium",
      message: isAuthErr
        ? "유효하지 않거나 만료된 Gemini API 키입니다. 로컬 브라우저 WASM 동역학 엔진으로 동작합니다."
        : `Gemini 연결 확인 실패: ${errText.slice(0, 180)}`,
    };
  }

  if (isEnvKey) {
    envKeyCache = { checked: true, key: cleanKey, valid: res.valid, message: res.message };
  }
  return res;
}

export async function checkEnvKeyValid() {
  const envKey = resolveApiKey(null);
  if (!envKey) return false;
  const r = await verifyGeminiKey(envKey, false);
  return Boolean(r.valid);
}

function buildPrompt(payload) {
  const ks = payload.kinematics_summary || {};
  const visemeRatios = ks.viseme_ratios || {};
  const segments = Array.isArray(payload.viseme_segments) ? payload.viseme_segments : [];
  const lines = [];
  for (const seg of segments.slice(0, 40)) {
    if (seg.viseme === "SIL") continue;
    lines.push(
      `- ${Number(seg.start_sec || 0).toFixed(2)}s~${Number(seg.end_sec || 0).toFixed(2)}s: ` +
        `${seg.viseme} (${seg.label_ko || ""}, ${seg.phonemes_ko || ""} / ${seg.phonemes_en || ""}), ` +
        `MAR=${Number(seg.avg_mar || 0).toFixed(3)}, pucker=${Number(seg.avg_pucker || 0).toFixed(2)}`,
    );
  }
  const timelineStr = lines.length ? lines.join("\n") : "(활성 발화 세그먼트 없음)";
  const langHint = payload.language_hint && payload.language_hint !== "auto" ? payload.language_hint : "자동 감지(지정 안 됨)";
  const ctxHint = (payload.context_hint || "").trim() || "없음";

  return `당신은 세계 최고 수준의 시각 음성인식(Visual Speech Recognition, 독화술·입모양 판독) 및 조음 음성학 전문가입니다.
제공된 이미지는 오디오 없이 추출된 시간순 입술 영역(Mouth ROI) 콘택트 시트와 주요 키프레임입니다.

[분석 목표]
오직 화자의 입술 개폐, 입꼬리 펼침/오므림, 치아 노출, 양순 폐쇄(ㅁ/ㅂ/ㅍ), 순치 마찰(f/v), 턱 움직임, 표정/문맥 단서만을 바탕으로:
1. 화자가 사용하는 언어를 추정하고 확률 분포와 조음 음성학적 근거를 제시하세요.
2. 화자가 말하는 문장(발화 내용)을 가장 자연스럽게 추정하세요.
3. 동형입모양(homophene) 가능성을 고려해 대안 후보 2~4개를 함께 제시하세요.
4. 타임스탬프 구간별 단어/조음 단서를 정렬하세요.
5. 모든 설명, 근거, 번역, 주의사항은 반드시 한국어로 작성하세요.

[MediaPipe 3D 입술 동역학 계측 데이터]
- 영상 길이: ${Number(ks.duration_sec || 0).toFixed(2)}초 (${Number(ks.fps || 16).toFixed(1)} FPS 샘플링)
- 입 벌림(MAR) 범위: min=${Number(ks.mar_min || 0).toFixed(3)}, max=${Number(ks.mar_max || 0).toFixed(3)}, mean=${Number(ks.mar_mean || 0).toFixed(3)}
- 원순(Pucker) 최대: ${Number(ks.pucker_max || 0).toFixed(2)}, 평순(Spread) 최대: ${Number(ks.spread_max || 0).toFixed(2)}, 순치(f/v) 최대: ${Number(ks.labiodental_max || 0).toFixed(2)}
- 추정 음절 수: ${ks.syllable_count || 0}개, 음절 속도: ${Number(ks.syllable_rate_hz || 0).toFixed(2)} Hz, 음절 간격 변동계수(CV): ${Number(ks.isochrony_cv || 0).toFixed(3)}
- 비젬 프레임 비율: ${JSON.stringify(visemeRatios)}

[비젬 타임라인]
${timelineStr}

[사용자 추가 정보]
- 언어 힌트: ${langHint}
- 상황/주제 힌트: ${ctxHint}

[응답 규칙]
- 반드시 지정된 JSON 스키마만 출력하세요.
- language_code는 ISO 639-1 소문자(예: ko, en, ja, zh, es)로 작성하세요.
- 무음 입모양 추정 특성상 과신하지 말고, 입모양이 불분명하거나 동형입모양이 많으면 현실적인 confidence(0.25~0.88)를 부여하고 notes에 한계와 근거를 솔직히 명시하세요.`;
}

export async function analyzeWithGeminiPayload(apiKey, payload) {
  const preferred = SUPPORTED_MODELS.includes(payload.model) ? payload.model : "gemini-4-neon";
  const modelOrder = [preferred];
  if (!modelOrder.includes("gemini-helium")) modelOrder.push("gemini-helium");

  const inputs = [];
  if (payload.contact_sheet_b64) {
    inputs.push({
      type: "image",
      data: payload.contact_sheet_b64,
      mime_type: "image/jpeg",
    });
  }
  const keyframes = Array.isArray(payload.keyframe_images_b64) ? payload.keyframe_images_b64.slice(0, 8) : [];
  for (const imgB64 of keyframes) {
    if (typeof imgB64 === "string" && imgB64.length > 50) {
      inputs.push({
        type: "image",
        data: imgB64,
        mime_type: "image/jpeg",
      });
    }
  }
  inputs.push({ type: "text", text: buildPrompt(payload) });

  const ai = new GoogleGenAI({ apiKey, httpOptions: { timeout: 25000 } });
  let lastError = null;

  for (const modelName of modelOrder) {
    try {
      const interaction = await ai.interactions.create({
        model: modelName,
        input: inputs,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: LIP_READ_SCHEMA,
        },
        store: false,
      });
      const raw = String(interaction.output_text || "").trim();
      if (!raw) throw new Error(`${modelName} 응답이 비어 있습니다.`);
      const parsed = JSON.parse(raw);
      return { model_used: modelName, result: parsed };
    } catch (err) {
      lastError = err;
    }
  }

  throw new Error(`Gemini 분석 호출 실패: ${String(lastError?.message || lastError)}`);
}
