import { SUPPORTED_MODELS, checkEnvKeyValid } from "./_gemini.mjs";

const SAMPLES = [
  {
    id: "ko_greeting",
    filename: "sample_ko_greeting.mp4",
    title: "한국어 인사 샘플",
    subtitle: "합성 정면 발화 · 약 4.4초 · 무음",
    description: "입술 개폐·양순 폐쇄·원순·평순 전환이 뚜렷한 무음 한국어 발화 시퀀스입니다.",
    duration_sec: 4.4,
    badge: "한국어 시연",
    available: true,
    video_url: "/samples/sample_ko_greeting.mp4",
    poster_url: "/samples/ko_greeting_poster.jpg",
    file_size_kb: 162,
  },
  {
    id: "en_greeting",
    filename: "sample_en_greeting.mp4",
    title: "영어 인사 샘플",
    subtitle: "합성 정면 발화 · 약 4.2초 · 무음",
    description: "강한 원순 오므림과 치아 노출, 양순 폐쇄 전환을 포함한 무음 영어 발화 시퀀스입니다.",
    duration_sec: 4.2,
    badge: "영어 시연",
    available: true,
    video_url: "/samples/sample_en_greeting.mp4",
    poster_url: "/samples/en_greeting_poster.jpg",
    file_size_kb: 162,
  },
  {
    id: "natural_face",
    filename: "sample_natural_face.mp4",
    title: "자연 인물 테스트 영상",
    subtitle: "실제 촬영 인물 · 약 6.0초 · 무음",
    description: "공개 인물 영상에서 오디오를 제거한 랜드마크 추적 및 무발화/미세 움직임 테스트 클립입니다.",
    duration_sec: 6.0,
    badge: "실제 영상",
    available: true,
    video_url: "/samples/sample_natural_face.mp4",
    poster_url: "/samples/natural_face_poster.jpg",
    file_size_kb: 195,
  },
];

export default async function handler(req, res) {
  if (req.method !== "GET") {
    return res.status(405).json({ detail: "Method Not Allowed" });
  }
  const envKeyValid = await checkEnvKeyValid();
  return res.status(200).json({
    ok: true,
    mode: "vercel_wasm",
    mediapipe_ready: true,
    ffmpeg_ready: false,
    gemini_env_key_valid: envKeyValid,
    supported_models: SUPPORTED_MODELS,
    samples: SAMPLES,
  });
}
