# VSR Studio — 무음 영상·카메라 입모양 기반 사용 언어 및 발화 추정기

음성 트랙이 없는 영상(업로드 파일 또는 실시간 카메라 무음 녹화)에서 **입모양 움직임만으로 사용 언어와 발화 내용을 추정**하는 시각 음성인식(Visual Speech Recognition, Lip-Reading) 웹 애플리케이션입니다.

> 모든 입력 영상은 분석 전 서버에서 `ffmpeg -an`으로 오디오 트랙을 물리적으로 완전히 제거하며, `ffprobe`로 오디오 스트림 `0개` 여부를 검증한 뒤 시각 정보만 분석합니다.

## 주요 기능

- **3가지 입력 모드**
  - **무음 영상 업로드**: MP4, WebM, MOV, AVI 등(최대 60MB, 20초 자동 트리밍) 드래그 앤 드롭 업로드
  - **실시간 카메라 녹화**: `getUserMedia({ audio: false })` 기반 순수 비디오 캡처 + 정면 입모양 가이드 오버레이
  - **내장 샘플 무음 영상**: 한국어 인사(`sample_ko_greeting.mp4`), 영어 인사(`sample_en_greeting.mp4`), 자연 인물 테스트(`sample_natural_face.mp4`) 즉시 체험
- **3D 입술 랜드마크 & 블렌드셰이프 추적 (`backend/lip_tracker.py`)**
  - MediaPipe Tasks `FaceLandmarker`로 프레임별 내·외곽 입술 랜드마크 40개와 ARKit 블렌드셰이프를 계측
  - 입 벌림(`MAR`), 원순 오므림(`pucker_score`), 평순 펼침(`spread_score`), 양순 폐쇄(`bilabial_score`), 순치 마찰(`labiodental_score`) 지표를 산출하고 얼굴 기울기를 보정한 입술 영역(Mouth ROI) 콘택트 시트 생성
  - 최초 실행 시 공식 `face_landmarker.task` 모델 번들을 자동 다운로드
- **하이브리드 언어 및 발화 추정**
  - **로컬 3D 조음 동역학 엔진 (`backend/viseme_analyzer.py`)**: 화자별 상대 임계값 기반 비젬(Viseme) 분할, 음절 리듬 변동계수(CV), 순치음/평순고모음 비율 및 다국어 비젬 사전 DTW 편집 거리로 API 키 없이도 즉시 한국어·영어·일본어·중국어·스페인어 확률과 발화 후보를 추정
  - **Gemini 4 멀티모달 VLM (`backend/gemini_lipreader.py`, 선택)**: `google-genai` Interactions API(`gemini-4-neon`, `gemini-helium`, `gemini-4-carbon`)에 무음 영상·콘택트 시트·조음 계측 데이터를 전달해 자유 문장, 한국어 의미, 동형입모양(Homophene) 대안 후보, 타임스탬프 정렬 결과 생성
- **인터랙티브 웹 인터페이스 (`static/`)**
  - 광학 입술 추적 비디오 스테이지(윤곽선 오버레이 + 실시간 `3× 입모양 확대` PiP)
  - 클릭·드래그 탐색을 지원하는 입술 조음 동역학 파형(`MAR` / `Pucker` / `Spread`)
  - 입모양 비젬 필름스트립, 구간별 타임라인 표, 콘택트 시트 모달
  - 브라우저 `speechSynthesis` 기반 추정 음성 듣기 및 영상 싱크 재생

## 요구 사항

- **Python** 3.10 이상
- **ffmpeg** & **ffprobe** (시스템 `PATH`에 설치 필요)
  - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - macOS: `brew install ffmpeg`

## 빠른 시작

```bash
git clone https://github.com/MinaryHub/vsr-studio.git
cd vsr-studio

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 서버 실행
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

브라우저에서 `http://localhost:8000`에 접속합니다.

### Vercel 배포 (브라우저 WASM + Node.js 서버리스)

Vercel 환경에서는 무거운 Python 바이너리(`mediapipe`/`opencv`/`ffmpeg`) 대신 **브라우저 MediaPipe Tasks Vision WASM**과 경량 **Node.js 서버리스 함수(`api/*.mjs`)**로 자동 전환됩니다.

- 빌드 명령: `npm run build` (`scripts/vercel-build.mjs`가 `public/` 생성 및 `face_landmarker.task` 자동 포함)
- 출력 디렉터리: `public`
- 선택 환경 변수: `GOOGLE_API_KEY` (또는 `GEMINI_API_KEY`) — 설정 시 `/api/gemini-analyze`를 통해 Gemini 4 VLM 멀티모달 판독 활성화

### (선택) Gemini 4 VLM 고정밀 추론 연동

환경 변수로 API 키를 지정하거나, 웹 화면 우측 상단 **`AI 엔진 설정`** 드로어에서 브라우저 세션에만 저장·검증해 사용할 수 있습니다.

```bash
export GOOGLE_API_KEY="your-gemini-api-key"
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

키가 없거나 유효하지 않으면 자동으로 로컬 MediaPipe 3D + 비젬 DTW 엔진으로 동작합니다.

## 테스트 실행

```bash
pytest -v
```

`tests/test_pipeline.py`는 다음을 검증합니다:
1. `ffmpeg -an` 오디오 스트림 완전 제거 검증 (`ffprobe` 스트림 0개)
2. 내장 샘플 3종에 대한 MediaPipe 3D 입술 추적 및 동적 `MAR` 변화 확인
3. `/api/status` 및 `/api/analyze`(샘플/멀티파트 업로드) 엔드포인트 동작 검증

## 프로젝트 구조

```text
vsr-studio/
├── backend/
│   ├── main.py              # FastAPI 서버 및 미디어/분석 API
│   ├── video_io.py          # ffmpeg 오디오 제거(-an) 및 CFR MP4 정규화
│   ├── lip_tracker.py       # MediaPipe Tasks 3D 입술·블렌드셰이프 추적 (모델 자동 다운로드)
│   ├── viseme_analyzer.py   # 비젬 분할, 운율 지표, 다국어 DTW 추정 엔진
│   └── gemini_lipreader.py  # Gemini 4 Interactions API 멀티모달 VLM 연동
├── static/
│   ├── index.html           # 웹 UI 마크업
│   ├── styles.css           # 디자인 시스템 (Vanilla CSS)
│   └── app.js               # 카메라 캡처, 오버레이, 파형, 필름스트립, TTS 로직
├── samples/                 # 내장 무음 테스트 영상 3종 및 포스터
├── scripts/
│   └── build_samples.py     # 정면 인물 이미지 기반 무음 발화 샘플 생성 스크립트
├── tests/
│   └── test_pipeline.py     # pytest 파이프라인·API 자동화 테스트
├── models/                  # 런타임에 face_landmarker.task 자동 저장 (.gitignore)
├── runtime_jobs/            # 임시 분석 작업 폴더 (.gitignore)
├── requirements.txt
└── LICENSE
```

## 참고 및 한계

- 시각적 입모양 추정 특성상 **동형입모양(Homophene)**(예: 한국어 `ㅁ/ㅂ/ㅍ`, 영어 `p/b/m`, `k/g`) 때문에 동일한 입모양으로 여러 발화 후보가 존재할 수 있습니다.
- 추정 결과는 확률적 참고치로 해석해야 하며, 정면 얼굴과 충분한 조명이 확보된 짧은 발화 영상에서 가장 정확합니다.

## 라이선스

MIT License — Copyright (c) 2026 MinaryHub
