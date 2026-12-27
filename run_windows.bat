@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================================
echo   VSR Studio v2 - 로컬 PC 자동 설치 및 실행 (Windows)
echo ========================================================
echo.

where python >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "PY_CMD=py -3"
    ) else (
        echo [오류] Python 3.10 이상이 설치되어 있지 않습니다.
        echo https://www.python.org/downloads/ 에서 Python 설치 시 "Add Python to PATH"를 체크해 주세요.
        pause
        exit /b 1
    )
)

where ffmpeg >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [안내] ffmpeg가 PATH에서 감지되지 않았습니다. winget으로 자동 설치를 시도합니다...
    where winget >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
        echo [안내] ffmpeg 설치가 완료되었다면 새 터미널 창에서 run_windows.bat을 다시 실행해 주세요.
    ) else (
        echo [오류] ffmpeg를 수동으로 설치해 주세요: winget install Gyan.FFmpeg
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Python 가상환경(.venv)을 생성합니다...
    %PY_CMD% -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [오류] 가상환경 생성에 실패했습니다.
        pause
        exit /b 1
    )
)

echo [2/3] 필수 패키지(FastAPI, MediaPipe, OpenCV, Gemini SDK)를 확인 및 설치합니다...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [오류] 패키지 설치 중 문제가 발생했습니다.
    pause
    exit /b 1
)

set "PORT=8000"
echo.
echo [3/3] VSR Studio 서버를 시작하고 기본 웹 브라우저를 엽니다...
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%PORT%"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port %PORT%

pause
