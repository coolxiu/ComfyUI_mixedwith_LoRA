# ComfyUI + LoRA Studio

个人向的 **ComfyUI 工作流生图 + LoRA 微调** 闭环工作台，专为单张 **RTX 5080（16GB 显存）** 与 **Mac 开发 + Windows/WSL2 5080 算力机** 协作模式设计。

## 核心特性

- **闭环管理**：数据集上传与打标（支持批量前置触发词）→ 启动 LoRA 训练 → 实时 SSE 日志 → 自动同步 `.safetensors` 到 ComfyUI → 工作流生图与多权重横向对比（Strength Sweep）。
- **单卡 16GB 显存互斥保护**：训练前自动检查 ComfyUI `/queue`（若 ComfyUI 正在跑手动任务则拒绝冲突；空闲时自动调用 `POST /free` 卸载显存模型；未启动 ComfyUI 时自动放行离线训练）。
- **环境隔离与跨平台清理**：支持 `mock`（零显卡联调）、`ai_toolkit`（Flux.1 FP8 & SDXL）、`kohya`（SDXL）独立虚拟环境，取消任务时跨平台清理整个子进程树（POSIX `killpg` / Windows `taskkill /T /F`）。

---

## 快速启动（模式一：Mac 本地 Mock 零显卡联调）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 启动服务（默认 config.yaml 开启 mock_mode: true，监听 0.0.0.0:8000）
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

打开浏览器访问 `http://127.0.0.1:8000`，即可体验完整闭环（创建数据集 → 跑 Mock 训练 → 自动入库 LoRA → 跑 `0.4 / 0.7 / 1.0` Strength Sweep 对比图）。

运行自动化测试：

```bash
pytest -v
```

---

## 模式二：Mac 跑中控 + 隔空调用 Windows 5080 的 ComfyUI 生图

1. 在 Windows 5080 上启动 ComfyUI 并允许局域网访问：
   ```bash
   python main.py --listen 0.0.0.0 --port 8188
   ```
2. 在 Mac 上修改 `config.yaml`（或通过环境变量覆盖）：
   ```bash
   COMFYUI_MOCK_MODE=false COMFYUI_BASE_URL=http://<Windows局域网IP>:8188 \
     uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## 模式三：Mac 开发 + Windows/WSL2 5080 完整跑 LoRA 训练与生图

1. **Windows 5080 端准备（推荐 WSL2 Ubuntu）**：
   - Windows 侧安装最新 NVIDIA 5080 驱动，`wsl --install` 安装 Ubuntu。
   - **RTX 5080 (Blackwell / `sm_120`) 注意事项**：ComfyUI 和 `ai-toolkit` 的独立虚拟环境均需安装 **CUDA 12.8+ 对应的 PyTorch（2.6/2.7+）**。
   - 在 `config.yaml` 中将 `comfyui.loras_dir` 指向 ComfyUI 的 `models/loras` 目录，将 `trainers.ai_toolkit` 指向独立安装的 `ai-toolkit` 虚拟环境与仓库路径，并将 `comfyui.mock_mode` 设为 `false`。
2. **从 Mac 一键同步代码到 Windows/WSL2**：
   ```bash
   chmod +x scripts/sync_to_remote.sh
   ./scripts/sync_to_remote.sh <user>@<Windows局域网IP>:~/comfyui-lora-studio
   ```
3. **在 Windows/WSL2 启动本服务**，然后直接用 **Mac 浏览器**打开 `http://<Windows局域网IP>:8000` 操作。不炼丹、准备打游戏前在 Windows 终端执行 `wsl --shutdown` 即可 100% 释放内存和显存。
