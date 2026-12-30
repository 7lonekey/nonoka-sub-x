# 高精度本地 GPU 语音识别引擎（Qwen3-ASR 1.7B / Whisper Large-v3）

本说明介绍 Nonoka Sub X 新增的两个高精度本地 GPU 语音识别引擎，均原生接入 `nonoka_x.transcription.joint` 流水线，无需云端 API Key，且支持复用本地已有的 Hugging Face Hub 模型缓存。

## 引擎一览

| 引擎 ID（及别名） | 显示名称 | 底层模型 | 对齐与说话人分轨 | 显存参考 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3-asr-local`（别名 `qwen3-local`、`qwen3-asr-1.7b`） | Qwen3-ASR 1.7B（高精度） | `Qwen/Qwen3-ASR-1.7B-hf`（原生 `transformers` CUDA bf16 批解码） | Silero VAD + FireRedVAD 唱歌检测 + WeSpeaker PLDA 声纹分轨 + `Qwen3-ForcedAligner-0.6B` 强制对齐 + 断句模型 | 约 6 GB |
| `whisper-large-v3`（别名 `whisper-hq`） | Whisper Large-v3（全量高精度） | `Systran/faster-whisper-large-v3`（完整 32 层解码器，非 turbo，`beam=5`） | 原生词级时间戳 + WeSpeaker PLDA 声纹分轨 + 断句模型 | 约 5 GB |

## 模型自动发现与下载

两个引擎均不硬编码本机路径，按以下顺序自动查找权重目录（同时兼容直接权重目录与 Hugging Face Hub `models--Org--Repo/snapshots/<rev>` 缓存结构）：

1. 显式环境变量：`NONOKA_QWEN3_ASR_1_7B_DIR` / `NONOKA_WHISPER_LARGE_V3_DIR`
2. Nonoka 托管运行目录（`runtime/models-hq/<slug>`）
3. 附加搜索目录列表：`NONOKA_LOCAL_MODEL_DIRS`（按系统路径分隔符分隔，如 Windows 使用 `;`）
4. 标准 Hugging Face 缓存（`HUGGINGFACE_HUB_CACHE`、`HF_HOME/hub`、`~/.cache/huggingface/hub`）

如需一键下载模型：

```bash
# 下载 Qwen3-ASR 1.7B
python scripts/download_hq_asr_models.py qwen3-asr-1.7b

# 下载全量 Whisper Large-v3
python scripts/download_hq_asr_models.py whisper-large-v3

# 同时下载两个模型（支持 HF_ENDPOINT / HF_TOKEN / HTTPS_PROXY）
python scripts/download_hq_asr_models.py all
```

## 与现有本地模型缓存协同

若本机此前已在其他工具中缓存过 `Systran/faster-whisper-large-v3` 或 `Qwen/Qwen3-ASR-1.7B-hf`，只需将对应目录或缓存根目录加入 `NONOKA_LOCAL_MODEL_DIRS`（或分别设置 `NONOKA_WHISPER_LARGE_V3_DIR` / `NONOKA_QWEN3_ASR_1_7B_DIR`），即可直接复用，无需重复下载。
