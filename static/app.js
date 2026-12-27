/* VSR Studio — Interactive Silent Lip-Reading Client */

(function () {
  "use strict";

  const VISEME_KO = {
    SIL: "휴지",
    BILABIAL: "양순음 (ㅁ/ㅂ/ㅍ)",
    LABIODENTAL: "순치음 (f/v)",
    ROUND_VOWEL: "원순 모음 (오/우)",
    OPEN_VOWEL: "개구 모음 (아/어)",
    SPREAD_VOWEL: "평순 모음 (이/에)",
    CLOSE_UNROUNDED: "평순 고모음 (으)",
    PALATAL_ROUND: "경구개음 (쉬/추)",
    DENTAL_ALVEOLAR: "치조음 (ㄴ/ㅅ/ㄷ)",
  };

  const VISEME_COLORS = {
    SIL: "rgba(100, 116, 139, 0.08)",
    BILABIAL: "rgba(180, 83, 9, 0.16)",
    LABIODENTAL: "rgba(190, 18, 60, 0.18)",
    ROUND_VOWEL: "rgba(15, 106, 115, 0.16)",
    OPEN_VOWEL: "rgba(217, 119, 6, 0.15)",
    SPREAD_VOWEL: "rgba(2, 132, 199, 0.15)",
    CLOSE_UNROUNDED: "rgba(79, 70, 229, 0.15)",
    PALATAL_ROUND: "rgba(124, 58, 237, 0.15)",
    DENTAL_ALVEOLAR: "rgba(5, 150, 105, 0.13)",
  };

  const state = {
    activeTab: "upload",
    selectedFile: null,
    selectedSampleId: null,
    recordedBlob: null,
    cameraStream: null,
    mediaRecorder: null,
    recordedChunks: [],
    recordStartMs: 0,
    recordTimerId: null,
    camGuideRaf: null,
    apiKey: sessionStorage.getItem("vsr_gemini_api_key") || "",
    envKeyValid: false,
    runtimeMode: "fastapi",
    samplesMap: {},
    activeObjectUrl: null,
    analysisData: null,
    rafId: null,
    chartDragging: false,
    activeSegmentIdx: -1,
  };

  const el = (id) => document.getElementById(id);

  // DOM refs
  const engineStatusDot = el("engineStatusDot");
  const engineStatusText = el("engineStatusText");
  const toggleSettingsBtn = el("toggleSettingsBtn");
  const settingsDrawer = el("settingsDrawer");
  const geminiApiKeyInput = el("geminiApiKeyInput");
  const verifyKeyBtn = el("verifyKeyBtn");
  const clearKeyBtn = el("clearKeyBtn");
  const keyVerifyMessage = el("keyVerifyMessage");
  const modelSelect = el("modelSelect");

  const tabBtns = {
    upload: el("tabUpload"),
    camera: el("tabCamera"),
    samples: el("tabSamples"),
  };
  const tabPanels = {
    upload: el("panelUpload"),
    camera: el("panelCamera"),
    samples: el("panelSamples"),
  };

  const dropZone = el("dropZone");
  const videoFileInput = el("videoFileInput");
  const uploadPrimaryLabel = el("uploadPrimaryLabel");
  const uploadSecondaryLabel = el("uploadSecondaryLabel");

  const cameraPreview = el("cameraPreview");
  const cameraGuideCanvas = el("cameraGuideCanvas");
  const camRecIndicator = el("camRecIndicator");
  const camTimerText = el("camTimerText");
  const cameraFallback = el("cameraFallback");
  const cameraFallbackMsg = el("cameraFallbackMsg");
  const startCameraBtn = el("startCameraBtn");
  const recordToggleBtn = el("recordToggleBtn");
  const cameraStatusText = el("cameraStatusText");
  const camPoseChip = el("camPoseChip");
  const camSizeChip = el("camSizeChip");
  const camLightChip = el("camLightChip");

  const samplesGrid = el("samplesGrid");
  const languageHintSelect = el("languageHintSelect");
  const contextHintInput = el("contextHintInput");
  const analyzeBtn = el("analyzeBtn");

  const alertBanner = el("alertBanner");
  const progressPanel = el("progressPanel");
  const progressTitle = el("progressTitle");
  const progressStepText = el("progressStepText");
  const progressBarFill = el("progressBarFill");

  const emptyOverview = el("emptyOverview");
  const resultsSection = el("resultsSection");

  const analysisVideo = el("analysisVideo");
  const lipOverlayCanvas = el("lipOverlayCanvas");
  const mouthZoomWrap = el("mouthZoomWrap");
  const mouthZoomCanvas = el("mouthZoomCanvas");
  const hudTime = el("hudTime");
  const hudMar = el("hudMar");
  const hudViseme = el("hudViseme");
  const videoMetaSummary = el("videoMetaSummary");
  const audioStrippedBadge = el("audioStrippedBadge");
  const toggleOverlay = el("toggleOverlay");
  const togglePip = el("togglePip");
  const openContactSheetBtn = el("openContactSheetBtn");

  const primaryLangCode = el("primaryLangCode");
  const primaryLangName = el("primaryLangName");
  const langConfidenceText = el("langConfidenceText");
  const langBarsContainer = el("langBarsContainer");
  const langReasonsList = el("langReasonsList");

  const engineUsedBadge = el("engineUsedBadge");
  const primarySpeechText = el("primarySpeechText");
  const translationRow = el("translationRow");
  const translationText = el("translationText");
  const syllableDraftRow = el("syllableDraftRow");
  const syllableDraftText = el("syllableDraftText");
  const phoneticReadingText = el("phoneticReadingText");
  const speakBtn = el("speakBtn");
  const syncPlaySpeakBtn = el("syncPlaySpeakBtn");
  const speechConfidenceText = el("speechConfidenceText");
  const alternativesList = el("alternativesList");
  const analysisNoteText = el("analysisNoteText");

  const kinematicsStatsRow = el("kinematicsStatsRow");
  const kinematicsChart = el("kinematicsChart");
  const filmstripCountLabel = el("filmstripCountLabel");
  const visemeFilmstrip = el("visemeFilmstrip");
  const timelineTableBody = el("timelineTableBody");

  const contactSheetModal = el("contactSheetModal");
  const contactSheetImg = el("contactSheetImg");
  const closeContactSheetBtn = el("closeContactSheetBtn");

  // Utilities
  function showAlert(msg, kind = "error") {
    alertBanner.hidden = !msg;
    alertBanner.textContent = msg || "";
    alertBanner.classList.toggle("warning", kind === "warning");
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function updateAnalyzeButtonState() {
    let ready = false;
    if (state.activeTab === "upload") ready = Boolean(state.selectedFile);
    if (state.activeTab === "camera") ready = Boolean(state.recordedBlob);
    if (state.activeTab === "samples") ready = Boolean(state.selectedSampleId);
    analyzeBtn.disabled = !ready;
  }

  function updateHeaderStatus() {
    const modeVal = modelSelect.value;
    const useLocalOnly = modeVal.startsWith("local:");
    const hasValidGemini = Boolean(state.apiKey) || state.envKeyValid;
    const isWasm = state.runtimeMode === "vercel_wasm";
    if (!useLocalOnly && hasValidGemini) {
      engineStatusDot.className = "status-dot ready-gemini";
      engineStatusText.textContent = isWasm
        ? "Gemini 4 VLM + 브라우저 WASM 준비됨"
        : "Gemini 4 VLM + MediaPipe 3D 준비됨";
    } else {
      engineStatusDot.className = "status-dot ready-local";
      engineStatusText.textContent = isWasm
        ? "브라우저 MediaPipe WASM 3D 엔진 준비됨"
        : "로컬 MediaPipe 3D 조음 엔진 준비됨";
    }
  }

  // Initialization: fetch /api/status
  async function loadStatus() {
    if (state.apiKey) {
      geminiApiKeyInput.value = state.apiKey;
      keyVerifyMessage.textContent = "저장된 세션 API 키가 적용되어 있습니다.";
    }
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      state.runtimeMode = data.mode || "fastapi";
      state.envKeyValid = Boolean(data.gemini_env_key_valid);
      state.samplesMap = {};
      (data.samples || []).forEach((s) => {
        state.samplesMap[s.id] = s;
      });
      updateHeaderStatus();
      renderSamples(data.samples || []);
    } catch (err) {
      engineStatusText.textContent = "서버 연결 확인 필요";
      samplesGrid.innerHTML = `<p class="field-note">샘플 목록을 불러오지 못했습니다.</p>`;
    }
  }

  function renderSamples(samples) {
    if (!samples.length) {
      samplesGrid.innerHTML = `<p class="field-note">사용 가능한 샘플 영상이 없습니다.</p>`;
      return;
    }
    samplesGrid.innerHTML = "";
    samples.forEach((s) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "sample-card";
      card.dataset.sampleId = s.id;
      card.id = `sampleCard_${s.id}`;
      card.innerHTML = `
        <div class="sample-poster">
          ${s.poster_url ? `<img src="${s.poster_url}" alt="${s.title}" />` : ""}
          <span class="sample-badge">${s.badge || "무음 샘플"}</span>
        </div>
        <div class="sample-body">
          <h3 class="sample-title">${s.title}</h3>
          <p class="sample-sub">${s.subtitle} · ${s.file_size_kb} KB</p>
          <p class="sample-desc">${s.description}</p>
        </div>
      `;
      card.addEventListener("click", () => {
        state.selectedSampleId = s.id;
        samplesGrid.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));
        card.classList.add("selected");
        showAlert("");
        updateAnalyzeButtonState();
      });
      samplesGrid.appendChild(card);
    });
  }

  // Settings drawer
  toggleSettingsBtn.addEventListener("click", () => {
    const isHidden = settingsDrawer.hidden;
    settingsDrawer.hidden = !isHidden;
    toggleSettingsBtn.setAttribute("aria-expanded", String(isHidden));
  });

  modelSelect.addEventListener("change", updateHeaderStatus);

  verifyKeyBtn.addEventListener("click", async () => {
    const key = geminiApiKeyInput.value.trim();
    if (!key) {
      keyVerifyMessage.textContent = "검증할 Gemini API 키를 입력해 주세요.";
      return;
    }
    verifyKeyBtn.disabled = true;
    keyVerifyMessage.textContent = "Gemini API 키 인증을 확인하고 있습니다…";
    try {
      const res = await fetch("/api/verify-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: key }),
      });
      const data = await res.json();
      keyVerifyMessage.textContent = data.message || "";
      if (data.valid) {
        state.apiKey = key;
        sessionStorage.setItem("vsr_gemini_api_key", key);
        keyVerifyMessage.style.color = "var(--success)";
      } else {
        keyVerifyMessage.style.color = "var(--danger)";
      }
      updateHeaderStatus();
    } catch {
      keyVerifyMessage.textContent = "키 검증 요청에 실패했습니다.";
      keyVerifyMessage.style.color = "var(--danger)";
    } finally {
      verifyKeyBtn.disabled = false;
    }
  });

  clearKeyBtn.addEventListener("click", () => {
    state.apiKey = "";
    geminiApiKeyInput.value = "";
    sessionStorage.removeItem("vsr_gemini_api_key");
    keyVerifyMessage.style.color = "";
    keyVerifyMessage.textContent = "세션 API 키가 초기화되었습니다. 로컬 동역학 엔진이 기본 사용됩니다.";
    updateHeaderStatus();
  });

  // Tab switching
  function switchTab(tabName) {
    state.activeTab = tabName;
    Object.keys(tabBtns).forEach((k) => {
      const active = k === tabName;
      tabBtns[k].classList.toggle("active", active);
      tabBtns[k].setAttribute("aria-selected", String(active));
      tabPanels[k].hidden = !active;
    });
    showAlert("");
    updateAnalyzeButtonState();
    if (tabName === "camera") {
      drawCameraGuide();
    }
  }

  Object.keys(tabBtns).forEach((k) => {
    tabBtns[k].addEventListener("click", () => switchTab(k));
  });

  // File upload & Drag-drop
  function handlePickedFile(file) {
    if (!file) return;
    if (file.size > 60 * 1024 * 1024) {
      showAlert("파일 크기가 60MB를 초과합니다. 20초 이내의 짧은 영상으로 줄여 주세요.");
      return;
    }
    state.selectedFile = file;
    dropZone.classList.add("has-file");
    uploadPrimaryLabel.textContent = `선택됨: ${file.name}`;
    uploadSecondaryLabel.textContent = `${formatBytes(file.size)} · 분석 시작 시 오디오 트랙을 자동 제거합니다.`;
    showAlert("");
    updateAnalyzeButtonState();
  }

  dropZone.addEventListener("click", () => videoFileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      videoFileInput.click();
    }
  });
  videoFileInput.addEventListener("change", (e) => handlePickedFile(e.target.files?.[0]));

  ["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) handlePickedFile(f);
  });

  // Live silent camera recording + real-time pose/lip/lighting HUD
  const LIVE_OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
  const LIVE_INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];
  let liveLandmarker = null;
  let liveLandmarkerLoading = false;
  let liveMonitorTimer = null;
  let liveLastOverlay = null;
  const liveLightCanvas = document.createElement("canvas");
  liveLightCanvas.width = 64;
  liveLightCanvas.height = 48;
  const liveLightCtx = liveLightCanvas.getContext("2d", { willReadFrequently: true });

  function setChipState(chipEl, text, status) {
    if (!chipEl) return;
    chipEl.textContent = text;
    chipEl.classList.remove("ok", "warn");
    if (status === "ok" || status === "warn") chipEl.classList.add(status);
  }

  function resetLiveQualityChips() {
    setChipState(camPoseChip, "정면 각도: 대기", "");
    setChipState(camSizeChip, "입술 크기: 대기", "");
    setChipState(camLightChip, "조명 상태: 대기", "");
    liveLastOverlay = null;
  }

  async function ensureLiveLandmarker() {
    if (liveLandmarker || liveLandmarkerLoading) return liveLandmarker;
    liveLandmarkerLoading = true;
    const cdnBases = [
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18",
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0",
    ];
    for (const base of cdnBases) {
      try {
        const visionMod = await import(`${base}/vision_bundle.mjs`);
        const FilesetResolver = visionMod.FilesetResolver;
        const FaceLandmarker = visionMod.FaceLandmarker;
        const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
        liveLandmarker = await FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "/models/face_landmarker.task" },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: false,
          minFaceDetectionConfidence: 0.35,
          minTrackingConfidence: 0.35,
        });
        break;
      } catch (_err) {
        // Try fallback CDN or run gracefully with static guide
      }
    }
    liveLandmarkerLoading = false;
    return liveLandmarker;
  }

  function drawCameraGuide(liveInfo) {
    const rect = cameraGuideCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    cameraGuideCanvas.width = Math.round(rect.width * dpr);
    cameraGuideCanvas.height = Math.round(rect.height * dpr);
    const ctx = cameraGuideCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const cx = rect.width * 0.5;
    const cy = rect.height * 0.48;
    const rx = Math.min(rect.width * 0.19, rect.height * 0.30);
    const ry = rx * 1.32;

    ctx.save();
    ctx.strokeStyle = liveInfo
      ? liveInfo.poseOk
        ? "rgba(16, 185, 129, 0.55)"
        : "rgba(245, 158, 11, 0.72)"
      : "rgba(255, 255, 255, 0.52)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();

    if (liveInfo && liveInfo.lms && liveInfo.vw > 0 && liveInfo.vh > 0) {
      // Map mirrored object-fit:cover coordinates onto canvas
      const scale = Math.max(rect.width / liveInfo.vw, rect.height / liveInfo.vh);
      const dispW = liveInfo.vw * scale;
      const dispH = liveInfo.vh * scale;
      const offX = (rect.width - dispW) * 0.5;
      const offY = (rect.height - dispH) * 0.5;
      const mapPt = (pt) => [offX + (1.0 - pt.x) * dispW, offY + pt.y * dispH];

      ctx.setLineDash([]);
      ctx.strokeStyle = liveInfo.poseOk ? "rgba(16, 185, 129, 0.92)" : "rgba(245, 158, 11, 0.92)";
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      LIVE_OUTER_LIPS.forEach((idx, k) => {
        const [px, py] = mapPt(liveInfo.lms[idx]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.stroke();

      ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      LIVE_INNER_LIPS.forEach((idx, k) => {
        const [px, py] = mapPt(liveInfo.lms[idx]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.stroke();
    } else {
      // Static lip band guide inside lower third of oval
      const lipY = cy + ry * 0.38;
      ctx.strokeStyle = "rgba(246, 173, 85, 0.78)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([]);
      ctx.strokeRect(cx - rx * 0.48, lipY - ry * 0.14, rx * 0.96, ry * 0.28);
    }
    ctx.restore();
  }

  function startLiveCameraMonitor() {
    stopLiveCameraMonitor();
    ensureLiveLandmarker();
    let lastTs = -1;
    liveMonitorTimer = setInterval(() => {
      if (!state.cameraStream || state.activeTab !== "camera" || cameraPreview.readyState < 2) return;
      const vw = cameraPreview.videoWidth || 0;
      const vh = cameraPreview.videoHeight || 0;
      if (!vw || !vh) return;

      // Measure mean brightness around central region
      let luma = 128;
      try {
        liveLightCtx.drawImage(cameraPreview, 0, 0, 64, 48);
        const data = liveLightCtx.getImageData(16, 12, 32, 24).data;
        let sum = 0;
        for (let i = 0; i < data.length; i += 4) {
          sum += data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
        }
        luma = sum / (data.length / 4);
      } catch (_e) {}

      if (luma < 65) {
        setChipState(camLightChip, "조명: 다소 어두움", "warn");
      } else if (luma > 240) {
        setChipState(camLightChip, "조명: 역광/과노출", "warn");
      } else {
        setChipState(camLightChip, "조명: 양호", "ok");
      }

      if (!liveLandmarker) {
        drawCameraGuide(null);
        return;
      }

      const nowMs = Math.max(lastTs + 1, Math.round(performance.now()));
      lastTs = nowMs;
      try {
        const res = liveLandmarker.detectForVideo(cameraPreview, nowMs);
        if (!res.faceLandmarks || !res.faceLandmarks.length) {
          setChipState(camPoseChip, "얼굴 미감지 — 화면 중앙 배치", "warn");
          setChipState(camSizeChip, "입술 크기: 미감지", "warn");
          liveLastOverlay = null;
          drawCameraGuide(null);
          return;
        }
        const lms = res.faceLandmarks[0];
        const dLeft = Math.abs(lms[1].x - lms[234].x);
        const dRight = Math.abs(lms[454].x - lms[1].x);
        const yaw = (dLeft - dRight) / Math.max(dLeft + dRight, 1e-4);
        const yawAbs = Math.abs(yaw);
        const poseOk = yawAbs <= 0.24;
        const approxDeg = Math.round(yawAbs * 48);

        if (poseOk) {
          setChipState(camPoseChip, `정면 각도: 양호 (${approxDeg}°)`, "ok");
        } else {
          setChipState(camPoseChip, `측면 주의 (${approxDeg}° · 정면 응시)`, "warn");
        }

        const lipPx = Math.round(Math.hypot((lms[291].x - lms[61].x) * vw, (lms[291].y - lms[61].y) * vh));
        if (lipPx >= 48) {
          setChipState(camSizeChip, `입술 해상도: 양호 (${lipPx}px)`, "ok");
        } else {
          setChipState(camSizeChip, `입술 작음 (${lipPx}px · 더 가까이)`, "warn");
        }

        liveLastOverlay = { lms, vw, vh, poseOk };
        drawCameraGuide(liveLastOverlay);
      } catch (_err) {
        drawCameraGuide(null);
      }
    }, 165);
  }

  function stopLiveCameraMonitor() {
    if (liveMonitorTimer) {
      clearInterval(liveMonitorTimer);
      liveMonitorTimer = null;
    }
    resetLiveQualityChips();
  }

  startCameraBtn.addEventListener("click", async () => {
    if (state.cameraStream) {
      stopCameraStream();
      startCameraBtn.textContent = "카메라 켜기";
      recordToggleBtn.disabled = true;
      cameraStatusText.textContent = "카메라가 종료되었습니다.";
      drawCameraGuide(null);
      return;
    }

    cameraFallback.hidden = true;
    cameraStatusText.textContent = "카메라 장치 접근을 요청 중… (마이크 제외)";
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("이 브라우저 환경은 카메라 API를 지원하지 않습니다.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      state.cameraStream = stream;
      cameraPreview.srcObject = stream;
      startCameraBtn.textContent = "카메라 끄기";
      recordToggleBtn.disabled = false;
      cameraStatusText.textContent = "준비 완료 — 각도·조명 배지가 초록색일 때 '녹화 시작'을 눌러 주세요.";
      drawCameraGuide(null);
      startLiveCameraMonitor();
    } catch (err) {
      cameraFallback.hidden = false;
      cameraFallbackMsg.textContent =
        "카메라 권한이 거부되었거나 현재 환경에서 웹캠을 사용할 수 없습니다. '무음 영상 업로드' 또는 '샘플 무음 영상' 탭을 이용해 보세요.";
      cameraStatusText.textContent = `카메라 사용 불가: ${err.message || "장치 없음"}`;
    }
  });

  function stopCameraStream() {
    stopLiveCameraMonitor();
    if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
      state.mediaRecorder.stop();
    }
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    cameraPreview.srcObject = null;
  }

  recordToggleBtn.addEventListener("click", () => {
    if (!state.cameraStream) return;

    if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
      state.mediaRecorder.stop();
      return;
    }

    state.recordedChunks = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : MediaRecorder.isTypeSupported("video/webm")
        ? "video/webm"
        : "";
    const rec = mimeType
      ? new MediaRecorder(state.cameraStream, { mimeType })
      : new MediaRecorder(state.cameraStream);
    state.mediaRecorder = rec;

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) state.recordedChunks.push(ev.data);
    };
    rec.onstop = () => {
      clearInterval(state.recordTimerId);
      camRecIndicator.hidden = true;
      recordToggleBtn.textContent = "다시 녹화";
      recordToggleBtn.classList.remove("btn-secondary");
      recordToggleBtn.classList.add("btn-amber");
      const blob = new Blob(state.recordedChunks, { type: mimeType || "video/webm" });
      state.recordedBlob = blob;
      const elapsedSec = ((Date.now() - state.recordStartMs) / 1000).toFixed(1);
      cameraStatusText.textContent = `무음 영상 캡처 완료 (${elapsedSec}초 · ${formatBytes(blob.size)}). '입모양 분석 시작'을 눌러 주세요.`;
      updateAnalyzeButtonState();
    };

    rec.start(250);
    state.recordStartMs = Date.now();
    camRecIndicator.hidden = false;
    recordToggleBtn.textContent = "녹화 중지";
    cameraStatusText.textContent = "영점 측정 중 (0.5초간 입을 살짝 다물어 주세요)…";

    state.recordTimerId = setInterval(() => {
      const elapsed = (Date.now() - state.recordStartMs) / 1000;
      camTimerText.textContent = `00:${String(Math.floor(elapsed)).padStart(2, "0")}.${Math.floor((elapsed % 1) * 10)}`;
      if (elapsed >= 0.55 && elapsed < 0.75 && rec.state === "recording") {
        cameraStatusText.textContent = "영점 보정 완료 — 지금 또렷하게 말씀하세요! (최대 15초)";
      }
      if (elapsed >= 15.0 && rec.state === "recording") {
        rec.stop();
      }
    }, 100);
  });

  // Progress UI helper
  function setProgress(step, pct, title) {
    progressPanel.hidden = false;
    progressTitle.textContent = title;
    progressStepText.textContent = `STEP ${step} / 3`;
    progressBarFill.style.width = `${pct}%`;
    [1, 2, 3].forEach((n) => {
      const node = el(`pstep${n}`);
      node.classList.toggle("done", n < step);
      node.classList.toggle("active", n === step);
    });
  }

  // Analyze submit
  analyzeBtn.addEventListener("click", async () => {
    showAlert("");
    const [engineMode, modelName] = modelSelect.value.split(":");
    const resolvedModel = modelName === "none" ? "gemini-4-neon" : modelName;

    // Vercel Browser WASM Mode (zero upload limit, client-side muted frame decoding)
    if (state.runtimeMode === "vercel_wasm") {
      if (!window.VSRBrowserEngine) {
        showAlert("브라우저 MediaPipe WASM 엔진 스크립트를 불러오지 못했습니다.");
        return;
      }

      let sourceUrl = "";
      let sourceLabel = "무음 영상";
      if (state.activeTab === "samples") {
        const sample = state.samplesMap[state.selectedSampleId];
        if (!sample || !sample.video_url) {
          showAlert("선택한 샘플 영상 정보를 찾을 수 없습니다.");
          return;
        }
        sourceUrl = sample.video_url;
        sourceLabel = sample.title;
      } else {
        const fileOrBlob = state.activeTab === "camera" ? state.recordedBlob : state.selectedFile;
        if (!fileOrBlob) return;
        if (state.activeObjectUrl) {
          URL.revokeObjectURL(state.activeObjectUrl);
        }
        state.activeObjectUrl = URL.createObjectURL(fileOrBlob);
        sourceUrl = state.activeObjectUrl;
        sourceLabel = state.activeTab === "camera" ? "실시간 카메라 녹화 (무음)" : fileOrBlob.name;
      }

      analyzeBtn.disabled = true;
      try {
        let data = await window.VSRBrowserEngine.analyzeVideo({
          sourceUrl,
          sourceLabel,
          languageHint: languageHintSelect.value,
          contextHint: contextHintInput.value.trim(),
          onProgress: (step, pct, title) => setProgress(step, pct, title),
        });

        const hasValidGemini = Boolean(state.apiKey) || state.envKeyValid;
        if (engineMode !== "local" && hasValidGemini) {
          setProgress(3, 93, "Gemini 4 멀티모달 VLM으로 발화 문장을 정밀 판독 중…");
          const headers = { "Content-Type": "application/json" };
          if (state.apiKey) headers["X-Gemini-Api-Key"] = state.apiKey;
          try {
            const seLocal = data.speech_estimation || {};
            const localHyps = [
              seLocal.primary_text ? `${seLocal.primary_text} (${Math.round((seLocal.confidence || 0) * 100)}%)` : "",
              ...(seLocal.alternatives || []).map((a) => `${a.text} (${Math.round((a.confidence || 0) * 100)}%)`),
            ].filter(Boolean);
            const gemRes = await fetch("/api/gemini-analyze", {
              method: "POST",
              headers,
              body: JSON.stringify({
                model: resolvedModel,
                language_hint: languageHintSelect.value,
                context_hint: contextHintInput.value.trim(),
                kinematics_summary: data.kinematics_summary,
                viseme_segments: data.viseme_segments,
                syllable_draft: seLocal.syllable_draft || "",
                local_hypotheses: localHyps,
                top_dtw_similarity: seLocal.top_dtw_similarity || seLocal.confidence || 0,
                has_custom_candidates: Boolean(
                  seLocal.has_custom_candidates || contextHintInput.value.includes(",") || /^후보\s*[:：]/.test(contextHintInput.value.trim()),
                ),
                contact_sheet_b64: data.contact_sheet_b64,
                keyframe_images_b64: data.keyframe_images_b64,
              }),
            });
            const gemPayload = await gemRes.json();
            if (gemRes.ok) {
              data = window.VSRBrowserEngine.mergeGeminiResult(data, gemPayload);
            } else {
              data.gemini_warning = `Gemini VLM 호출에 실패하여 브라우저 동역학 엔진 결과로 표시합니다: ${gemPayload.detail || gemRes.status}`;
            }
          } catch (gemErr) {
            data.gemini_warning = `Gemini VLM 연결 오류로 브라우저 동역학 엔진 결과로 표시합니다: ${gemErr.message}`;
          }
        }

        setProgress(3, 100, "분석이 완료되었습니다.");
        setTimeout(() => {
          progressPanel.hidden = true;
        }, 400);

        if (data.gemini_warning) {
          showAlert(data.gemini_warning, "warning");
        }
        state.analysisData = data;
        renderResults(data);
      } catch (err) {
        progressPanel.hidden = true;
        showAlert(err.message || "브라우저 영상 분석 중 오류가 발생했습니다.");
      } finally {
        updateAnalyzeButtonState();
      }
      return;
    }

    // Local FastAPI Backend Mode (ffmpeg -an + Python MediaPipe)
    const formData = new FormData();
    formData.append("language_hint", languageHintSelect.value);
    formData.append("context_hint", contextHintInput.value.trim());
    formData.append("engine_mode", engineMode);
    formData.append("model", resolvedModel);

    if (state.activeTab === "samples") {
      formData.append("sample_id", state.selectedSampleId);
    } else if (state.activeTab === "camera") {
      formData.append("video", state.recordedBlob, "webcam_silent.webm");
    } else {
      formData.append("video", state.selectedFile, state.selectedFile.name);
    }

    const headers = {};
    if (state.apiKey) headers["X-Gemini-Api-Key"] = state.apiKey;

    analyzeBtn.disabled = true;
    setProgress(1, 22, "오디오 트랙을 제거하고 24 FPS 정속 비디오로 변환 중…");
    const t2 = setTimeout(() => setProgress(2, 58, "3D 포즈 보정 입술 랜드마크 및 치아·돌출 단서 계측 중…"), 700);
    const t3 = setTimeout(() => setProgress(3, 86, "9-상태 Viterbi 및 G2V Soft-DTW로 언어·발화 추정 중…"), 2200);

    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers,
        body: formData,
      });
      clearTimeout(t2);
      clearTimeout(t3);

      const data = await res.json();
      if (!res.ok) {
        progressPanel.hidden = true;
        showAlert(data.detail || "분석에 실패했습니다.");
        return;
      }

      setProgress(3, 100, "분석이 완료되었습니다.");
      setTimeout(() => {
        progressPanel.hidden = true;
      }, 450);

      if (data.gemini_warning) {
        showAlert(data.gemini_warning, "warning");
      }

      state.analysisData = data;
      renderResults(data);
    } catch (err) {
      clearTimeout(t2);
      clearTimeout(t3);
      progressPanel.hidden = true;
      showAlert(`서버 요청 중 오류가 발생했습니다: ${err.message}`);
    } finally {
      updateAnalyzeButtonState();
    }
  });

  // Render full results workspace
  function renderResults(data) {
    emptyOverview.hidden = true;
    resultsSection.hidden = false;

    const vm = data.video_meta;
    const ks = data.kinematics_summary;
    videoMetaSummary.textContent = `${data.source_label} · ${vm.width}×${vm.height} · ${vm.fps} FPS · ${vm.duration_sec.toFixed(2)}s`;
    audioStrippedBadge.textContent =
      state.runtimeMode === "vercel_wasm"
        ? "오디오 디코딩 차단 (시각 프레임 전용)"
        : vm.had_original_audio
          ? "원본 오디오 제거됨 (스트림 0개)"
          : "무음 검증 완료 (스트림 0개)";

    if (data.contact_sheet_url) {
      contactSheetImg.src = data.contact_sheet_url;
      openContactSheetBtn.disabled = false;
    } else {
      openContactSheetBtn.disabled = true;
    }

    // Load video & attach sync loop
    analysisVideo.src = data.silent_video_url;
    analysisVideo.load();

    // Language card
    const le = data.language_estimation;
    primaryLangCode.textContent = (le.primary_code || "ko").toUpperCase();
    primaryLangName.textContent = le.primary_language || "-";
    langConfidenceText.textContent = `${Math.round((le.confidence || 0) * 100)}%`;

    langBarsContainer.innerHTML = "";
    (le.candidates || []).forEach((cand, idx) => {
      const pct = Math.round((cand.probability || 0) * 100);
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span>${cand.name_ko}</span>
        <div class="prob-track"><div class="prob-fill ${idx > 0 ? "secondary" : ""}" style="width:${pct}%"></div></div>
        <span class="prob-pct mono">${pct}%</span>
      `;
      langBarsContainer.appendChild(row);
    });

    langReasonsList.innerHTML = "";
    (le.reasoning || []).forEach((r) => {
      const li = document.createElement("li");
      li.textContent = r;
      langReasonsList.appendChild(li);
    });

    // Speech card
    const se = data.speech_estimation;
    const isGemini = data.analysis_engine === "gemini_hybrid";
    engineUsedBadge.textContent = isGemini
      ? `${data.model_used} + G2V 교차검증`
      : "3D Viterbi + G2V Soft-DTW";
    engineUsedBadge.classList.toggle("gemini", isGemini);

    primarySpeechText.textContent = se.primary_text || "-";
    if (se.translation_ko && se.translation_ko !== se.primary_text) {
      translationRow.hidden = false;
      translationText.textContent = se.translation_ko;
    } else {
      translationRow.hidden = true;
    }
    if (se.syllable_draft) {
      syllableDraftRow.hidden = false;
      syllableDraftText.textContent = se.syllable_draft;
    } else {
      syllableDraftRow.hidden = true;
    }
    phoneticReadingText.textContent = se.phonetic_reading || "-";
    speechConfidenceText.textContent = `추정 신뢰도 ${Math.round((se.confidence || 0) * 100)}%`;
    analysisNoteText.textContent = se.notes || "";

    alternativesList.innerHTML = "";
    if (se.alternatives && se.alternatives.length) {
      se.alternatives.forEach((alt) => {
        const li = document.createElement("li");
        li.className = "alt-item";
        const pct = Math.round((alt.confidence || 0) * 100);
        li.innerHTML = `
          <div>
            <span class="alt-text">${alt.text}</span>
            ${alt.translation_ko && alt.translation_ko !== alt.text ? `<span class="alt-meta">${alt.translation_ko}</span>` : ""}
          </div>
          <span class="mono muted">${pct}%</span>
        `;
        alternativesList.appendChild(li);
      });
    } else {
      alternativesList.innerHTML = `<li class="alt-item"><span class="muted">표시할 대안 후보가 없습니다.</span></li>`;
    }

    // Summary stat chips
    const teethPct = Math.round((ks.teeth_max || 0) * 100);
    const cavityPct = Math.round((ks.cavity_max || 0) * 100);
    const protPct = Math.round((ks.protrusion_max || 0) * 100);
    kinematicsStatsRow.innerHTML = `
      <span class="stat-chip">감지율 ${Math.round((ks.detected_ratio || 0) * 100)}%</span>
      <span class="stat-chip">음절 ${ks.syllable_count || 0}개</span>
      <span class="stat-chip">속도 ${(ks.syllable_rate_hz || 0).toFixed(1)} Hz</span>
      <span class="stat-chip">MAR 폭 ${(ks.mar_range || 0).toFixed(3)}</span>
      <span class="stat-chip">3D 돌출 ${protPct}%</span>
      <span class="stat-chip">치아 노출 ${teethPct}%</span>
      <span class="stat-chip">구강 개방 ${cavityPct}%</span>
    `;

    renderFilmstrip(data.viseme_segments || []);
    renderTimelineTable(data.aligned_segments || []);
    drawKinematicsChart(0);
    startSyncLoop();

    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderFilmstrip(segments) {
    visemeFilmstrip.innerHTML = "";
    const active = segments.filter((s) => s.viseme !== "SIL");
    const list = active.length ? active : segments;
    filmstripCountLabel.textContent = `${list.length} 구간`;

    list.forEach((seg) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "film-tile";
      btn.dataset.startSec = String(seg.start_sec);
      btn.dataset.endSec = String(seg.end_sec);
      btn.innerHTML = `
        ${seg.thumbnail_b64 ? `<img src="data:image/jpeg;base64,${seg.thumbnail_b64}" alt="${seg.label_ko}" />` : `<div style="height:82px;background:#14171A;"></div>`}
        <div class="film-meta">
          <div class="film-time mono">${seg.start_sec.toFixed(2)}s · ${seg.duration_sec.toFixed(2)}s</div>
          <div class="film-label">${seg.short_ko || seg.label_ko}</div>
        </div>
      `;
      btn.addEventListener("click", () => seekTo(seg.start_sec, true));
      visemeFilmstrip.appendChild(btn);
    });
  }

  function renderTimelineTable(aligned) {
    timelineTableBody.innerHTML = "";
    aligned.forEach((seg, idx) => {
      const tr = document.createElement("tr");
      tr.dataset.idx = String(idx);
      tr.dataset.startSec = String(seg.start_sec);
      tr.dataset.endSec = String(seg.end_sec);
      const dotColor = {
        SIL: "#64748B",
        BILABIAL: "#B45309",
        LABIODENTAL: "#BE123C",
        ROUND_VOWEL: "#0F6A73",
        OPEN_VOWEL: "#D97706",
        SPREAD_VOWEL: "#0284C7",
        CLOSE_UNROUNDED: "#4F46E5",
        PALATAL_ROUND: "#7C3AED",
        DENTAL_ALVEOLAR: "#059669",
      }[seg.viseme] || "#0F6A73";

      tr.innerHTML = `
        <td class="mono">${seg.start_sec.toFixed(2)}s – ${seg.end_sec.toFixed(2)}s</td>
        <td>${seg.thumbnail_b64 ? `<img class="table-thumb" src="data:image/jpeg;base64,${seg.thumbnail_b64}" alt="${seg.label_ko}" />` : "-"}</td>
        <td><span class="viseme-tag"><span class="viseme-dot" style="background:${dotColor}"></span>${seg.label_ko}</span></td>
        <td class="mono">${seg.phonemes_ko || "-"}</td>
        <td><strong>${seg.estimated_token || "-"}</strong></td>
        <td class="mono">${Math.round((seg.confidence || 0) * 100)}%</td>
      `;
      tr.addEventListener("click", () => seekTo(seg.start_sec, true));
      timelineTableBody.appendChild(tr);
    });
  }

  function seekTo(sec, shouldPlay = false) {
    if (!state.analysisData) return;
    const clamped = Math.max(0, Math.min(state.analysisData.video_meta.duration_sec || 0, sec));
    analysisVideo.currentTime = clamped;
    drawOverlayForTime(clamped);
    drawKinematicsChart(clamped);
    if (shouldPlay) {
      analysisVideo.play().catch(() => {});
    }
  }

  // Exact letterbox rectangle for object-fit: contain video rendering
  function getVideoContentRect(video) {
    const vw = video.clientWidth;
    const vh = video.clientHeight;
    const nw = video.videoWidth || (state.analysisData?.video_meta.width || 16);
    const nh = video.videoHeight || (state.analysisData?.video_meta.height || 9);
    const videoRatio = nw / nh;
    const boxRatio = vw / vh;
    let rw = vw;
    let rh = vh;
    let ox = 0;
    let oy = 0;
    if (videoRatio > boxRatio) {
      rh = vw / videoRatio;
      oy = (vh - rh) * 0.5;
    } else {
      rw = vh * videoRatio;
      ox = (vw - rw) * 0.5;
    }
    return { ox, oy, rw, rh, nw, nh };
  }

  function findFrameForTime(t) {
    const frames = state.analysisData?.frames;
    if (!frames || !frames.length) return null;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t < t) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(frames[lo - 1].t - t) < Math.abs(frames[lo].t - t)) return frames[lo - 1];
    return frames[lo];
  }

  function drawPolygon(ctx, pts, rect, stroke, fill, lineWidth = 1.6) {
    if (!pts || pts.length < 3) return;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = rect.ox + p[0] * rect.rw;
      const y = rect.oy + p[1] * rect.rh;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
  }

  function drawOverlayForTime(t) {
    if (!state.analysisData) return;
    const rect = getVideoContentRect(analysisVideo);
    const dpr = window.devicePixelRatio || 1;
    const cw = analysisVideo.clientWidth;
    const ch = analysisVideo.clientHeight;
    if (!cw || !ch) return;

    if (lipOverlayCanvas.width !== Math.round(cw * dpr) || lipOverlayCanvas.height !== Math.round(ch * dpr)) {
      lipOverlayCanvas.width = Math.round(cw * dpr);
      lipOverlayCanvas.height = Math.round(ch * dpr);
    }
    const ctx = lipOverlayCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const frame = findFrameForTime(t);
    if (!frame) return;

    hudTime.textContent = `${t.toFixed(2)}s`;
    hudMar.textContent = `MAR ${(frame.mar || 0).toFixed(3)}`;
    hudViseme.textContent = frame.detected ? (VISEME_KO[frame.viseme] || "추적 중") : "미감지";

    if (toggleOverlay.checked && frame.detected) {
      // Subtle mouth bounding bracket
      if (frame.mouth_bbox) {
        const [x1, y1, x2, y2] = frame.mouth_bbox;
        const bx = rect.ox + x1 * rect.rw;
        const by = rect.oy + y1 * rect.rh;
        const bw = (x2 - x1) * rect.rw;
        const bh = (y2 - y1) * rect.rh;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, bw, bh);
      }
      // Outer & inner lip polygons
      drawPolygon(ctx, frame.outer_lips, rect, "rgba(79, 209, 197, 0.92)", "rgba(15, 106, 115, 0.14)", 1.7);
      drawPolygon(ctx, frame.inner_lips, rect, "rgba(246, 173, 85, 0.95)", "rgba(217, 119, 6, 0.22)", 1.4);

      // Vertical MAR caliper line connecting inner top (idx 15) and inner bottom (idx 5)
      if (frame.inner_lips && frame.inner_lips.length >= 16) {
        const top = frame.inner_lips[15];
        const bot = frame.inner_lips[5];
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(rect.ox + top[0] * rect.rw, rect.oy + top[1] * rect.rh);
        ctx.lineTo(rect.ox + bot[0] * rect.rw, rect.oy + bot[1] * rect.rh);
        ctx.stroke();
      }
    }

    // 3x Mouth Zoom PiP crop from actual <video> pixels
    mouthZoomWrap.hidden = !togglePip.checked;
    if (togglePip.checked && frame.detected && frame.mouth_bbox && analysisVideo.readyState >= 2) {
      const [x1, y1, x2, y2] = frame.mouth_bbox;
      const sx = Math.max(0, x1 * rect.nw);
      const sy = Math.max(0, y1 * rect.nh);
      const sw = Math.max(16, (x2 - x1) * rect.nw);
      const sh = Math.max(12, (y2 - y1) * rect.nh);
      const pCtx = mouthZoomCanvas.getContext("2d");
      pCtx.clearRect(0, 0, mouthZoomCanvas.width, mouthZoomCanvas.height);
      pCtx.drawImage(
        analysisVideo,
        sx,
        sy,
        Math.min(sw, rect.nw - sx),
        Math.min(sh, rect.nh - sy),
        0,
        0,
        mouthZoomCanvas.width,
        mouthZoomCanvas.height
      );
      if (toggleOverlay.checked && frame.inner_lips) {
        pCtx.strokeStyle = "rgba(246, 173, 85, 0.85)";
        pCtx.lineWidth = 1.3;
        pCtx.beginPath();
        frame.inner_lips.forEach((p, idx) => {
          const px = ((p[0] - x1) / Math.max(x2 - x1, 0.01)) * mouthZoomCanvas.width;
          const py = ((p[1] - y1) / Math.max(y2 - y1, 0.01)) * mouthZoomCanvas.height;
          if (idx === 0) pCtx.moveTo(px, py);
          else pCtx.lineTo(px, py);
        });
        pCtx.closePath();
        pCtx.stroke();
      }
    }

    // Highlight matching filmstrip tile & timeline table row
    visemeFilmstrip.querySelectorAll(".film-tile").forEach((tile) => {
      const s = Number(tile.dataset.startSec);
      const e = Number(tile.dataset.endSec);
      tile.classList.toggle("active", t >= s && t <= e);
    });
    timelineTableBody.querySelectorAll("tr").forEach((row) => {
      const s = Number(row.dataset.startSec);
      const e = Number(row.dataset.endSec);
      row.classList.toggle("active", t >= s && t <= e);
    });
  }

  function drawKinematicsChart(currentTime) {
    const data = state.analysisData;
    if (!data || !data.frames?.length) return;

    const rect = kinematicsChart.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    kinematicsChart.width = Math.round(rect.width * dpr);
    kinematicsChart.height = Math.round(rect.height * dpr);
    const ctx = kinematicsChart.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width;
    const h = rect.height;
    const padL = 42;
    const padR = 14;
    const padT = 14;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const dur = Math.max(data.video_meta.duration_sec || 1, 0.5);

    ctx.clearRect(0, 0, w, h);

    // Viseme background bands
    (data.viseme_segments || []).forEach((seg) => {
      if (seg.viseme === "SIL") return;
      const x1 = padL + (seg.start_sec / dur) * plotW;
      const x2 = padL + (seg.end_sec / dur) * plotW;
      ctx.fillStyle = VISEME_COLORS[seg.viseme] || "rgba(15, 106, 115, 0.08)";
      ctx.fillRect(x1, padT, Math.max(1, x2 - x1), plotH);
    });

    // Horizontal grid lines
    ctx.strokeStyle = "#E4E0D8";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#717D88";
    ctx.font = "11px 'JetBrains Mono', monospace";
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      const val = (1 - i / 4).toFixed(2);
      ctx.fillText(val, 6, y + 3.5);
    }

    // Time ticks
    const tickCount = Math.min(8, Math.max(4, Math.floor(dur)));
    for (let i = 0; i <= tickCount; i++) {
      const t = (i / tickCount) * dur;
      const x = padL + (t / dur) * plotW;
      ctx.fillText(`${t.toFixed(1)}s`, Math.min(w - 32, Math.max(padL, x - 12)), h - 7);
    }

    const frames = data.frames.filter((f) => f.detected);
    const maxMarScale = Math.max(0.45, ...frames.map((f) => f.mar || 0)) * 1.1;

    function plotSeries(accessor, color, width = 2) {
      if (!frames.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      frames.forEach((f, idx) => {
        const x = padL + (f.t / dur) * plotW;
        const v = Math.max(0, Math.min(1, accessor(f)));
        const y = padT + (1 - v) * plotH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    plotSeries((f) => f.spread_score || 0, "#0284C7", 1.6);
    plotSeries((f) => f.pucker_score || 0, "#C26A08", 1.8);
    plotSeries((f) => (f.mar || 0) / maxMarScale, "#0F6A73", 2.3);

    // Playhead cursor
    const cx = padL + Math.max(0, Math.min(1, currentTime / dur)) * plotW;
    ctx.strokeStyle = "#182026";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = "#C26A08";
    ctx.beginPath();
    ctx.arc(cx, padT, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  function scrubChart(clientX) {
    if (!state.analysisData) return;
    const rect = kinematicsChart.getBoundingClientRect();
    const padL = 42;
    const padR = 14;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR)));
    seekTo(ratio * (state.analysisData.video_meta.duration_sec || 0), false);
  }

  kinematicsChart.addEventListener("pointerdown", (e) => {
    state.chartDragging = true;
    scrubChart(e.clientX);
  });
  window.addEventListener("pointermove", (e) => {
    if (state.chartDragging) scrubChart(e.clientX);
  });
  window.addEventListener("pointerup", () => {
    state.chartDragging = false;
  });

  function startSyncLoop() {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    const tick = () => {
      if (state.analysisData && !resultsSection.hidden) {
        const t = analysisVideo.currentTime || 0;
        drawOverlayForTime(t);
        drawKinematicsChart(t);
      }
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  toggleOverlay.addEventListener("change", () => drawOverlayForTime(analysisVideo.currentTime || 0));
  togglePip.addEventListener("change", () => drawOverlayForTime(analysisVideo.currentTime || 0));

  // Web Speech API TTS synthesis
  function speakEstimatedText(syncWithVideo = false) {
    if (!state.analysisData) return;
    const text = state.analysisData.speech_estimation?.primary_text;
    const bcp47 = state.analysisData.language_estimation?.bcp47 || "ko-KR";
    if (!text) return;

    if (!("speechSynthesis" in window)) {
      showAlert("이 브라우저는 음성 합성(TTS)을 지원하지 않습니다.", "warning");
      return;
    }

    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = bcp47;
    utter.rate = 0.96;
    const voices = window.speechSynthesis.getVoices();
    const matched = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(bcp47.slice(0, 2).toLowerCase()));
    if (matched) utter.voice = matched;

    if (syncWithVideo) {
      analysisVideo.currentTime = 0;
      analysisVideo.play().catch(() => {});
    }
    window.speechSynthesis.speak(utter);
  }

  speakBtn.addEventListener("click", () => speakEstimatedText(false));
  syncPlaySpeakBtn.addEventListener("click", () => speakEstimatedText(true));

  // Contact sheet modal
  openContactSheetBtn.addEventListener("click", () => {
    contactSheetModal.hidden = false;
  });
  closeContactSheetBtn.addEventListener("click", () => {
    contactSheetModal.hidden = true;
  });
  contactSheetModal.addEventListener("click", (e) => {
    if (e.target === contactSheetModal) contactSheetModal.hidden = true;
  });

  window.addEventListener("resize", () => {
    if (state.activeTab === "camera") drawCameraGuide();
    if (state.analysisData && !resultsSection.hidden) {
      drawOverlayForTime(analysisVideo.currentTime || 0);
      drawKinematicsChart(analysisVideo.currentTime || 0);
    }
  });

  loadStatus();
})();
