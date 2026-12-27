# VSR Studio — 무음 영상·카메라 입모양 기반 사용 언어 및 발화 추정기

음성 트랙이 없는 영상(업로드 파일 또는 실시간 카메라 무음 녹화)에서 **입모양 움직임만으로 사용 언어와 발화 내용을 추정**하는 시각 음성인식(Visual Speech Recognition, Lip-Reading) 웹 애플리케이션입니다.

> 모든 입력 영상은 분석 전 서버에서 `ffmpeg -an`으로 오디오 트랙을 물리적으로 완전히 제거하며, `ffprobe`로 오디오 스트림 `0개` 여부를 검증한 뒤 시각 정보만 분석합니다.

## 주요 기능

- **3가지 입력 모드**
  - **무음 영상 업로드**: MP4, WebM, MOV, AVI 등(최대 60MB, 20초 자동 트리밍) 드래그 앤 드롭 업로드
  - **실시간 카메라 녹화**: `getUserMedia({ audio: false })` 기반 순수 비디오 캡처 + 정면 입모양 가이드 오버레이
  - **내장 샘플 무음 영상**: 한국어 인사(`sample_ko_greeting.mp4`), 영어 인사(`sample_en_greeting.mp4`), 자연 인물 테스트(`sample_natural_face.mp4`) 즉시 체험
- **3D 포즈 보정 입술 동역학 & 구강 픽셀 추적 ([`backend/lip_tracker.py`](backend/lip_tracker.py), [`static/browser_engine.js`](static/browser_engine.js))**
  - MediaPipe Tasks `FaceLandmarker`로 프레임별(24 FPS) 내·외곽 입술 3D 랜드마크 40개와 ARKit 블렌드셰이프를 계측하고 LAB `CLAHE` 조명 정규화 적용
  - 3D 유클리드 거리 및 머리 좌우 회전(`head_yaw`) 보정으로 고개 회전에 의한 가짜 원순 왜곡을 억제하고, 비강-턱 강체 기준면 대비 **3D 입술 전방 돌출(`protrusion_score`)** 산출
  - 구강 내부 픽셀 분석으로 **상악 치아 노출(`teeth_score`)** 및 **구강 암부 개방(`cavity_score`)** 단서를 추출해 순치음(`f/v`), 치조 마찰음(`s/z`), 실제 개구 발화 여부를 정밀 판별
  - 모음 개구 극대점·양순 폐쇄(`ㅁ/ㅂ/ㅍ`) 극소점·원순/순치 극점을 보존하는 고해상도(`192×136`) 입술 콘택트 시트 생성
- **하이브리드 언어 및 발화 고정밀 추정 (v2)**
  - **9-상태 Viterbi HMM & 연속 Soft-DTW 엔진 ([`backend/viseme_analyzer.py`](backend/viseme_analyzer.py), [`backend/g2v_lexicon.py`](backend/g2v_lexicon.py))**: 프레임별 8차원 비젬 사후확률(Posterior)과 9-상태 Viterbi 최적 경로 디코딩, 한국어 어미 바이그램(`-습니/-합니` 등) 음소배열론, 연속 Soft-DTW + Needleman-Wunsch + 조음 앵커(음절 수·양순음 횟수·원순·순치) 앙상블로 한국어·영어·일본어·중국어·스페인어 확률과 발화 문장 및 **음절 조음 초안(`syllable_draft`)** 복원
  - **한국어 음운 변동 G2V 컴파일러 & 후보 문장 매칭**: 한글 자모 분해 후 연음·비음화(`ㅂ+ㄴ→ㅁ+ㄴ`)·구개음화(`ㄷ/ㅌ+이→ㅈ/ㅊ+이`)·유음화를 자동 적용한 118개 다국어 표준 문장 사전을 내장하며, 화면의 힌트 입력란에 **`후보: 문장1, 문장2, 문장3`** 형태로 후보 문장을 입력하면 사전 외 문장도 즉시 G2V 컴파일하여 실시간 매칭
  - **Gemini 4 멀티모달 VLM + G2V 교차 검증 ([`backend/gemini_lipreader.py`](backend/gemini_lipreader.py), [`api/_gemini.mjs`](api/_gemini.mjs), 선택)**: `google-genai` / `@google/genai` Interactions API(`gemini-4-neon`, `gemini-helium`, `gemini-4-carbon`)에 15 FPS 무음 영상·극점 콘택트 시트·3D/구강 계측치를 전달해 **Chain-of-Phonetics** 2단계 추론을 수행하고, VLM 후보들을 실측 G2V Soft-DTW 점수와 결합해 재순위화(Reranking)
- **인터랙티브 웹 인터페이스 (`static/`)**
  - 광학 입술 추적 비디오 스테이지(윤곽선 오버레이 + 실시간 `3× 입모양 확대` PiP)
  - 클릭·드래그 탐색을 지원하는 입술 조음 동역학 파형(`MAR` / `Pucker` / `Spread`) 및 `3D 돌출`·`치아 노출`·`구강 개방` 지표 칩
  - 음절 조음 초안 배지, 입모양 비젬 필름스트립, 구간별 타임라인 표, 콘택트 시트 모달
  - 브라우저 `speechSynthesis` 기반 추정 음성 듣기 및 영상 싱크 재생

## 요구 사항

- **Python** 3.10 이상 (로컬 FastAPI 서버 실행 시)
- **ffmpeg** & **ffprobe** (로컬 서버 `PATH`에 설치 필요)
  - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - macOS: `brew install ffmpeg`

## 내 PC에 설치 및 빠른 실행

### 1) Windows (원클릭 자동 설치·실행)

```powershell
git clone https://github.com/MinaryHub/vsr-studio.git
cd vsr-studio
.\run_windows.bat
```

(`run_windows.bat`을 탐색기에서 더블클릭해도 `.venv` 가상환경 생성, 패키지·모델 자동 설치 후 기본 브라우저가 자동으로 열립니다.)

### 2) macOS / Linux (원클릭 자동 설치·실행)

```bash
git clone https://github.com/MinaryHub/vsr-studio.git
cd vsr-studio
./run_local.sh
```

### Vercel 배포 (브라우저 WASM + Node.js 서버리스)

Vercel 환경에서는 무거운 Python 바이너리(`mediapipe`/`opencv`/`ffmpeg`) 대신 **브라우저 MediaPipe Tasks Vision WASM (24 FPS, 3D 포즈 보정 + 9-상태 Viterbi + G2V Soft-DTW)**과 경량 **Node.js 서버리스 함수(`api/*.mjs`)**로 자동 전환됩니다.

- 빌드 명령: `npm run build` (`scripts/vercel-build.mjs`가 `public/` 생성 및 `face_landmarker.task` 자동 포함)
- 출력 디렉터리: `public`
- 선택 환경 변수: `GOOGLE_API_KEY` (또는 `GEMINI_API_KEY`) — 설정 시 `/api/gemini-analyze`를 통해 Gemini 4 VLM 멀티모달 판독 및 G2V 재순위화 활성화

### (선택) Gemini 4 VLM 고정밀 추론 및 후보 문장 힌트 활용

- 환경 변수(`GOOGLE_API_KEY`)로 API 키를 지정하거나, 웹 화면 우측 상단 **`AI 엔진 설정`** 드로어에서 브라우저 세션에만 저장·검증해 사용할 수 있습니다.
- 특정 도메인·상황에서 발화 후보가 예상되는 경우, **`후보 문장 또는 상황 힌트`** 입력란에 `후보: 아이스 아메리카노 주세요, 따뜻한 라떼 주세요, 계산해 주세요`처럼 쉼표(`,`)로 구분해 입력하면 로컬 엔진에서도 실시간 G2V 컴파일을 통해 높은 정확도로 판별합니다.

```bash
export GOOGLE_API_KEY="your-gemini-api-key"
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

키가 없거나 유효하지 않으면 자동으로 로컬 MediaPipe 3D + Viterbi + Soft-DTW 엔진으로 동작합니다.

## 테스트 실행

```bash
pytest -v
```

`tests/test_pipeline.py`는 다음을 검증합니다:
1. 한국어 음운 변동(비음화·구개음화·연음) G2V 컴파일러 및 다국어·사용자 후보 문장 파서 검증
2. `ffmpeg -an` 오디오 스트림 완전 제거 검증 (`ffprobe` 스트림 0개)
3. 내장 샘플 3종에 대한 MediaPipe 3D 입술·돌출·치아·구강 개방 계측 검증
4. `/api/status` 및 `/api/analyze`에서 언어 힌트 없이 한국어·영어 샘플 1순위 정확 판독, 무발화 고개 회전 억제, 사용자 후보 문장 실시간 G2V 매칭 검증

## 프로젝트 구조

```text
vsr-studio/
├── api/                     # Vercel Node.js 서버리스 API (status, verify-key, gemini-analyze)
├── backend/
│   ├── main.py              # FastAPI 서버 및 미디어/분석 API
│   ├── video_io.py          # ffmpeg 오디오 제거(-an) 및 CFR MP4 정규화
│   ├── lip_tracker.py       # CLAHE + 3D 포즈 보정 입술·돌출·치아·구강 추적 및 극점 콘택트 시트
│   ├── g2v_lexicon.py       # 한국어 음운 변동·다국어 G2V 컴파일러, 118문장 사전, 연속 Soft-DTW
│   ├── viseme_analyzer.py   # 9-상태 Viterbi HMM, 바이그램 음소배열론, 앙상블 언어·발화 추정
│   └── gemini_lipreader.py  # Gemini 4 Chain-of-Phonetics VLM 판독 및 G2V 교차 재순위화
├── static/
│   ├── index.html           # 웹 UI 마크업
│   ├── styles.css           # 디자인 시스템 (Vanilla CSS)
│   ├── browser_engine.js    # 브라우저 MediaPipe 3D WASM + Viterbi + 다국어 G2V Soft-DTW 엔진
│   └── app.js               # 카메라 캡처, 오버레이, 파형, 필름스트립, TTS 로직
├── samples/                 # 내장 무음 테스트 영상 3종 및 포스터
├── scripts/
│   ├── build_samples.py     # 정면 인물 이미지 기반 무음 발화 샘플 생성 스크립트
│   └── vercel-build.mjs     # Vercel 정적 번들(public/) 및 모델 패키징 스크립트
├── tests/
│   └── test_pipeline.py     # pytest 음운 G2V·파이프라인·정확도 자동화 테스트
├── vercel.json              # Vercel 빌드 및 서버리스 함수 설정
├── requirements.txt
├── package.json
└── LICENSE
```

## 참고 및 한계

- 시각적 입모양 추정 특성상 **동형입모양(Homophene)**(예: 한국어 `ㅁ/ㅂ/ㅍ`, 영어 `p/b/m`, `k/g`) 때문에 동일한 입모양으로 여러 발화 후보가 존재할 수 있습니다.
- 추정 결과는 확률적 참고치로 해석해야 하며, 정면 얼굴과 충분한 조명이 확보된 짧은 발화 영상에서 가장 정확합니다.

## 라이선스

MIT License — Copyright (c) 2026 MinaryHub
