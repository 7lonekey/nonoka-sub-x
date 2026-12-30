# 本地高精度转写与视频画面纠错

需要完整的 Whisper 工作组时，选本机「Whisper 工程」，在工程内切换 Large-v3 权重。需要独立转写时，选下表中的高精度引擎。两种方式都能复用本机模型缓存，语音识别无需云端 API Key。识别完成后，可以另配本机视觉模型，让纠错时的字幕参考画面。

## 独立的本地 GPU 引擎

| 引擎 ID（及别名） | 显示名称 | 底层模型 | 对齐与说话人分轨 | 显存参考 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3-asr-local`（别名 `qwen3-local`、`qwen3-asr-1.7b`） | Qwen3-ASR 1.7B（高精度） | `Qwen/Qwen3-ASR-1.7B-hf`（原生 `transformers` CUDA bf16 批解码） | Silero VAD + FireRedVAD 唱歌检测 + WeSpeaker PLDA 声纹分轨 + `Qwen3-ForcedAligner-0.6B` 强制对齐 + 断句模型 | 约 6 GB |
| `whisper-large-v3`（别名 `whisper-hq`） | Whisper Large-v3（全量高精度） | `Systran/faster-whisper-large-v3`（完整 32 层解码器，非 turbo，`beam=5`） | 原生词级时间戳 + WeSpeaker PLDA 声纹分轨 + 断句模型 | 约 5 GB |

这两个引擎使用 `nonoka_x.transcription.joint` 流水线。表中显存为识别阶段的参考值，实际占用随设备、批大小和素材变化，另行运行的视觉模型还需要额外显存。

## 模型自动发现与下载

本机 Whisper 工程的全量权重与独立的 `whisper-large-v3` 共用查找逻辑。按以下顺序查找，既可以指定权重目录，也可以复用 Hugging Face Hub 的 `models--Org--Repo/snapshots/<rev>` 快照。

1. 用 `NONOKA_WHISPER_LARGE_V3_DIR` 或 `NONOKA_QWEN3_ASR_1_7B_DIR` 分别指定权重目录。
2. 检查 Nonoka 托管模型目录，以及运行目录下的 `models-hq/<引擎 ID>` 和 `models/<引擎 ID>`。
3. 依次搜索 `NONOKA_LOCAL_MODEL_DIRS` 中的目录，Windows 用分号分隔，Linux 和 macOS 用冒号分隔。
4. 检查 `HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`HF_HOME` 下的 `hub` 和默认 Hugging Face 缓存，最后检查用户缓存中的 `nonoka-hq-models/<引擎 ID>`。

在项目根目录按需运行以下命令。

```bash
# 下载 Qwen3-ASR 1.7B
python scripts/download_hq_asr_models.py qwen3-asr-1.7b

# 下载全量 Whisper Large-v3
python scripts/download_hq_asr_models.py whisper-large-v3

# 同时下载两个模型
python scripts/download_hq_asr_models.py all
```

如果已缓存所需仓库，直接把缓存根目录加入 `NONOKA_LOCAL_MODEL_DIRS` 即可。下载脚本的 Qwen 子目录名为 `qwen3-asr-1.7b`，引擎查找的目录名为 `qwen3-asr-local`。使用脚本下载 Qwen 后，请把 `NONOKA_QWEN3_ASR_1_7B_DIR` 指向脚本输出的实际模型目录。修改环境变量后，从能读取这些变量的环境重新启动桌面应用。

## 在 FineSub Whisper 工作组中切换全量 Large-v3

1. 在「设置 → 运行环境」检查工具层、Python 环境层和 Whisper 模型层。保留工作组所需的模型，另行准备 `Systran/faster-whisper-large-v3` 的完整 CTranslate2 快照，目录内应有 `model.bin` 和 `config.json`。
2. 在「设置 → 转写引擎」选择本机「Whisper 工程」（`finesub`），打开「Whisper 权重」，选择「Large-v3（全量高精度）」。此处记录后续任务的默认值。要恢复内置权重，选「默认（Turbo）」。
3. 只想对一段素材试用时，在该任务转写区的「更多选项 → Whisper 权重」中临时选择。单次选择优先，也可临时切回 Turbo。若明确选择了全量权重却找不到模型，任务会提示检查目录，不会自动退回 Turbo。

工作组只替换 Whisper 解码权重。仍可使用 BS-RoFormer 人声分离、Qwen3-ASR 裁判校验和字幕稳定化。要区分说话人，确保相关模型已安装，在任务中开启「说话人分离」，使用 Nemotron-3 等组件。全量 Large-v3 的解码器有 32 层，通常比 Turbo 更慢、占用更多显存。独立的 `whisper-large-v3` 使用上表中的对齐与分轨流程。

## 为两个独立引擎开启 BS-RoFormer 人声分离

`whisper-large-v3` 和 `qwen3-asr-local` 的人声分离默认关闭。背景音乐或音效盖过对白时，在转写任务的「更多选项 → 人声分离」选择「开启」。已分离的人声轨可以保持关闭。对应请求字段为顶层 `separate: true`。

- **准备模型。** 可以复用 Whisper 模型层中的 `separator`。自行准备时，将 `model_bs_roformer_*.ckpt` 与同名的 `.yaml` 放在一起。程序优先检查托管目录，再查 `AUDIO_SEPARATOR_MODEL_DIR`、`NONOKA_LOCAL_MODEL_DIRS` 所列目录及其 `audio-separator` 子目录，最后查本机的 `audio-separator` 缓存。
- **显存错峰。** FFmpeg 先提取音频，BS-RoFormer 在 GPU 锁内分离人声。分离结束后释放模型、回收内存并清理可用的 CUDA 缓存，再由 Whisper 或 Qwen3-ASR 加载识别模型。临时音轨在转写结束时清理。另一个进程中常驻的本地大模型仍会占用显存。
- **查看任务日志。** 缺少配套模型或依赖、分离失败或人声文件无效时，任务会说明原因并使用原音频继续转写。可先用一小段有背景音乐的素材确认出现「人声分离完成，正在使用人声音轨转写」。

## 用本机多模态 Qwen 参考视频画面纠错

### 配置服务和路由

1. 启动本机 OpenAI 兼容服务，或用 `local-llm-ondemand` 按需加载本机多模态 Qwen。确认实际加载的模型支持图像输入，例如 Qwen3.5-VL 或 Qwen2.5-VL。需要 `mmproj` 的服务还应加载与权重匹配的视觉模块。服务须能通过 `/v1/chat/completions` 接收内嵌 JPEG 的 `image_url`。如使用按需加载，确认代理与模型都在本机运行，且代理不会把画面转发到远端。
2. 打开「设置 → 纠错与翻译」，全局提供商选择「OpenAI 兼容提供商」（`openai-compat`）。填写服务实际暴露的模型 ID、对应的 API Key 和 Base URL，例如 `http://127.0.0.1:8080/v1`。端口和路径以实际服务为准，Base URL 不包含末尾的 `/chat/completions`。
3. 勾选「支持视频画面纠错（需本地模型已加载视觉模块 / mmproj）」并保存。该开关默认关闭，适用于这个提供商下选用的模型，不能根据模型名自动判断。已经配置好模型时，可单独保存开关。切换到纯文本模型前请关闭它。卡片上的「测试」只检查文本连通性。
4. 检查「其他配置 → 按环节指定模型 → 纠错与翻译」。选择「跟随全局模型」时使用全局路由，完整的环节设置优先。若全局要用其他提供商，可先保存兼容提供商的地址与凭据，再切回所需的全局模型，在此处单独指定已配置的兼容提供商与视觉模型。仅纠错环节选用兼容提供商时，开关也在此弹窗中显示。
5. 选择有画面的视频，开启任务的「纠错与翻译」，在该区「更多选项 → 纠错参考」选择「视频多模态」。建议先试一小段带画面文字的视频，确认本机服务能处理图像请求。想只用字幕时改回「仅识别文本」。

### 地址和媒体限制

- 只有已保存的开关为开启、纠错路由命中 `openai-compat` 且 Base URL 为合法本机回环地址时，兼容服务才能接收画面。只接受 HTTP 或 HTTPS，主机仅限 `localhost`、`127.0.0.1` 或 `[::1]`，可带路径和 1 至 65535 的十进制端口，端口不带前导零。IPv6 示例为 `http://[::1]:8080/v1`。
- 局域网和远端地址、`localhost.example` 等伪装域名、其他回环 IP、用户信息、查询参数和片段都不能用于视频纠错。开关会回显已保存的选择，即使此时地址不合格，视频选项也会保持禁用。
- 本机 FFmpeg 从纠错视频片段抽取 JPEG 帧，随文本直接发给本机端点，跳过 Gemini Files API 预上传。此路径只提供画面，不支持单独音频纠错或音频复核。纯音频素材无法选择视频，混合批次中的纯音频项在这条路由上只用文本。开关不改变 Gemini 免费池、其他提供商或原生搜索的限制。

### 调整抽帧与显存

在启动桌面应用前按需设置以下环境变量。它们只影响本机兼容端点的视频抽帧。数值越大，通常需要更多上下文、显存和处理时间。参数越界时，视频请求会报错。

| 环境变量 | 默认值 | 有效范围 | 作用 |
| --- | ---: | --- | --- |
| `NONOKA_OPENAI_VIDEO_FPS` | 0.25 | 0.001 至 60 | 目标帧率，默认约每 4 秒取 1 帧 |
| `NONOKA_OPENAI_VIDEO_MAX_FRAMES` | 12 | 1 至 64 的整数 | 每个视频片段的帧数上限，长片段会降低采样密度 |
| `NONOKA_OPENAI_VIDEO_MAX_EDGE` | 512 | 1 至 2048 的整数 | 每帧长边的像素上限，等比例缩小 |

显存紧张时，可先把每段帧数上限降到 6、长边降到 384，并避免转写时常驻大型视觉模型。纠错窗口通常已经按 0.25 fps 制作，提高二次抽帧的帧率无法恢复窗口中未保留的画面。
