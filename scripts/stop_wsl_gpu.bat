@echo off
chcp 65001 >nul
echo [INFO] 正在关闭 WSL2 以释放全部内存与 RTX 5080 显存...
wsl --shutdown
echo [OK] WSL2 已关闭，可以放心办公或打游戏了。
pause
