#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "========================================================"
echo "  VSR Studio v2 - 로컬 PC 자동 설치 및 실행 (macOS/Linux)"
echo "========================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[오류] python3(3.10 이상)가 설치되어 있지 않습니다."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[오류] ffmpeg가 설치되어 있지 않습니다. 먼저 아래 명령으로 설치해 주세요:"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "  brew install ffmpeg"
  else
    echo "  sudo apt-get update && sudo apt-get install -y ffmpeg"
  fi
  exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[1/3] Python 가상환경(.venv)을 생성합니다..."
  python3 -m venv .venv
fi

echo "[2/3] 필수 패키지(FastAPI, MediaPipe, OpenCV, Gemini SDK)를 설치합니다..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q

PORT="${PORT:-8000}"
APP_URL="http://127.0.0.1:${PORT}"

echo "[3/3] VSR Studio 서버를 기동합니다..."
(
  sleep 2
  if [[ "$(uname -s)" == "Darwin" ]] && command -v open >/dev/null 2>&1; then
    open "${APP_URL}" >/dev/null 2>&1 || true
  elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${APP_URL}" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "${PORT}"
