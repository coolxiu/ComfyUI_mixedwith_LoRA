@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

cd /d "%~dp0.."

set "COMFY_PATH_FILE=%~dp0comfyui_path.txt"
set "COMFY_DIR="

if exist "%COMFY_PATH_FILE%" (
    set /p COMFY_DIR=<"%COMFY_PATH_FILE%"
)

if "%COMFY_DIR%"=="" (
    echo [INFO] 首次使用一键全启脚本，请输入您台式机 ComfyUI 根目录路径（例如 D:\AI\ComfyUI）：
    set /p COMFY_DIR="ComfyUI 路径: "
    if "!COMFY_DIR!"=="" (
        echo [ERROR] 未输入路径，已取消。
        pause
        exit /b 1
    )
    echo !COMFY_DIR!>"%COMFY_PATH_FILE%"
    echo [INFO] 已保存路径到 scripts\comfyui_path.txt，下次双击将自动读取。
)

if not exist "%COMFY_DIR%\main.py" (
    echo [ERROR] 在 "%COMFY_DIR%" 下未找到 main.py，请检查路径或删除 scripts\comfyui_path.txt 后重试。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [ERROR] 未找到 .venv\Scripts\uvicorn.exe，请先执行 pip install -e ".[dev]"
    pause
    exit /b 1
)

echo [1/2] 正在新窗口启动 ComfyUI (--listen 0.0.0.0 --port 8188)...
if exist "%COMFY_DIR%\venv\Scripts\python.exe" (
    start "ComfyUI Server" /D "%COMFY_DIR%" "%COMFY_DIR%\venv\Scripts\python.exe" main.py --listen 0.0.0.0 --port 8188
) else if exist "%COMFY_DIR%\.venv\Scripts\python.exe" (
    start "ComfyUI Server" /D "%COMFY_DIR%" "%COMFY_DIR%\.venv\Scripts\python.exe" main.py --listen 0.0.0.0 --port 8188
) else (
    start "ComfyUI Server" /D "%COMFY_DIR%" python main.py --listen 0.0.0.0 --port 8188
)

echo [INFO] 等待 ComfyUI 初始化 (5 秒)...
timeout /t 5 /nobreak >nul

echo [2/2] 正在启动 ComfyUI + LoRA Studio (http://127.0.0.1:8000)...
start "" "http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 0.0.0.0 --port 8000

pause
