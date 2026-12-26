import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const PUBLIC_DIR = path.join(ROOT, "public");
const STATIC_DIR = path.join(ROOT, "static");
const SAMPLES_DIR = path.join(ROOT, "samples");
const MODELS_DIR = path.join(ROOT, "models");

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyMatching(srcDir, dstDir, predicate) {
  if (!fs.existsSync(srcDir)) return 0;
  ensureDir(dstDir);
  let count = 0;
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    if (predicate && !predicate(entry.name)) continue;
    fs.copyFileSync(path.join(srcDir, entry.name), path.join(dstDir, entry.name));
    count += 1;
  }
  return count;
}

async function ensureModel(targetPath) {
  const localModel = path.join(MODELS_DIR, "face_landmarker.task");
  ensureDir(path.dirname(targetPath));
  if (fs.existsSync(localModel) && fs.statSync(localModel).size > 100_000) {
    fs.copyFileSync(localModel, targetPath);
    console.log(`[vercel-build] Copied local model -> ${path.relative(ROOT, targetPath)}`);
    return;
  }

  console.log(`[vercel-build] Downloading face_landmarker.task from official GCS...`);
  const resp = await fetch(MODEL_URL);
  if (!resp.ok) {
    throw new Error(`Failed to download face_landmarker.task: HTTP ${resp.status}`);
  }
  const buf = Buffer.from(await resp.arrayBuffer());
  if (buf.length < 100_000) {
    throw new Error(`Downloaded model seems too small: ${buf.length} bytes`);
  }
  fs.writeFileSync(targetPath, buf);
  console.log(`[vercel-build] Saved model (${(buf.length / (1024 * 1024)).toFixed(2)} MB)`);
}

async function main() {
  fs.rmSync(PUBLIC_DIR, { recursive: true, force: true });
  ensureDir(PUBLIC_DIR);

  // Copy index.html to root and all static assets to public/static/
  fs.copyFileSync(path.join(STATIC_DIR, "index.html"), path.join(PUBLIC_DIR, "index.html"));
  const staticCount = copyMatching(STATIC_DIR, path.join(PUBLIC_DIR, "static"));
  console.log(`[vercel-build] Copied ${staticCount} static files`);

  // Copy silent sample MP4 clips and posters
  const sampleCount = copyMatching(SAMPLES_DIR, path.join(PUBLIC_DIR, "samples"), (name) =>
    /\.(mp4|jpg|jpeg)$/i.test(name),
  );
  console.log(`[vercel-build] Copied ${sampleCount} sample files`);

  // Place MediaPipe FaceLandmarker model same-origin for zero-CORS WASM loading
  await ensureModel(path.join(PUBLIC_DIR, "models", "face_landmarker.task"));

  console.log("[vercel-build] Done -> public/");
}

main().catch((err) => {
  console.error("[vercel-build] ERROR:", err);
  process.exit(1);
});
