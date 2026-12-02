@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0.."

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [ERROR] 未找到 .venv\Scripts\uvicorn.exe，请先在项目根目录创建虚拟环境并执行 pip install -e ".[dev]"
    pause
    exit /b 1
)

echo ============================================
echo   ComfyUI + LoRA Studio (Windows 5080)
echo ============================================
echo [INFO] 正在启动服务: http://0.0.0.0:8000
echo [INFO] 本机访问:     http://127.0.0.1:8000
echo.

start "" "http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 0.0.0.0 --port 8000

pause
