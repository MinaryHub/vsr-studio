import { readJsonBody, verifyGeminiKey } from "./_gemini.mjs";

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ detail: "Method Not Allowed" });
  }
  try {
    const body = await readJsonBody(req);
    const result = await verifyGeminiKey(body?.api_key || "", true);
    return res.status(200).json(result);
  } catch (err) {
    return res.status(400).json({
      valid: false,
      model_tested: "gemini-helium",
      message: `요청 파싱 실패: ${String(err?.message || err)}`,
    });
  }
}
