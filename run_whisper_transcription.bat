@echo off
REM Double-clickable launcher (Windows) for the Whisper STT lab.
cd /d "%~dp0"

echo ==============================================
echo  Whisper STT Implementation
echo ==============================================
echo.

where ffmpeg >nul 2>&1
if not %errorlevel%==0 (
    echo ERROR: ffmpeg is not installed (needed to read/split audio).
    echo Install it:  choco install ffmpeg   ^(or download from ffmpeg.org^)
    echo.
    pause
    exit /b 1
)

if not exist .env (
    echo ERROR: no .env file found.
    echo Copy .env.example to .env and paste your OpenAI API key in.
    echo.
    pause
    exit /b 1
)

where conda >nul 2>&1
if %errorlevel%==0 (
    conda run --no-capture-output -n bootcamp-env python whisper_transcription.py %*
) else (
    python whisper_transcription.py %*
)

echo.
pause
