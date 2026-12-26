import {
  analyzeWithGeminiPayload,
  checkEnvKeyValid,
  readJsonBody,
  resolveApiKey,
} from "./_gemini.mjs";

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ detail: "Method Not Allowed" });
  }

  const headerKey = req.headers?.["x-gemini-api-key"] || req.headers?.["X-Gemini-Api-Key"] || "";
  const apiKey = resolveApiKey(headerKey);
  if (!apiKey) {
    return res.status(400).json({
      detail: "유효한 Gemini API 키가 설정되지 않았습니다. 'AI 엔진 설정'에서 키를 입력해 주세요.",
    });
  }

  const isEnvKey = !String(headerKey).trim();
  if (isEnvKey && !(await checkEnvKeyValid())) {
    return res.status(401).json({
      detail: "서버 기본 Gemini API 키가 유효하지 않습니다. 로컬 브라우저 엔진 결과를 표시합니다.",
    });
  }

  try {
    const payload = await readJsonBody(req);
    const out = await analyzeWithGeminiPayload(apiKey, payload);
    return res.status(200).json(out);
  } catch (err) {
    return res.status(502).json({
      detail: String(err?.message || err),
    });
  }
}
