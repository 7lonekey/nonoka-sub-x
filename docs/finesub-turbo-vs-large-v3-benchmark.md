# FineSub Whisper 模型对比实测：默认 Turbo vs 全量 Large-v3

> **复核说明**：本文所有差异片段的「参考原文」与「裁判结论」均由 **`Gemini_Neon`** 直接听取对应时间段的原声音频进行逐句人工级复核并标注；实验过程与数据未筛选美化，正反面结果均如实呈现。

---

## 1. 测试环境与变量控制

- **硬件与运行时**：Windows + RTX 5090 D，Nonoka X GPU Python 3.12.1 + Nonoka X 官方模型层（BS-RoFormer + Qwen3-ASR-0.6B-hf + Silero VAD）。
- **唯一自变量（`options.whisper_model`）**：
  - **Turbo（默认）**：FineSub 内置 `faster-whisper-large-v3-turbo`（4 层解码器）
  - **Large-v3（全量）**：本机全量 `Systran/faster-whisper-large-v3`（32 层解码器）
- **严格锁定的控制变量（每组 A/B 完全一致）**：
  - 同一代码基线（`feat/local-hq-asr-only` @ `86334b8`），走 Nonoka 生产入口 `finesub_transcribe.__main__.apply_context` + `engine.transcribe`；
  - `target = "stable"`（完整执行：**BS-RoFormer 人声分离 → VAD → Whisper ASR → Qwen3-ASR 0.6B 裁判 → 稳定化**）；
  - `separate = True`、`device = "cuda"`、`gpu_tier = "auto"`、`diarization = {"level": "off"}`、`knowledge = "none"`；
  - 沿用 `bridge.py` 确定性策略（`FINESUB_SEPARATOR_ACCEL=0`、`FINESUB_REFEREE_ACCEL=0`、`HF_HUB_OFFLINE=1`）；
  - 每次运行均为**独立新子进程 + 独立空 `task_dir`**，互不共享缓存与显存状态；外层每 `200ms` 轮询 `nvidia-smi` 记录显存基线与净增峰值。
  - **一致性校验**：三组素材在 Turbo 与 Large-v3 下的 `audio_coverage`（音频时长、VAD 有效语音时长、分段数）均 **100% 一致**。

---

## 2. 三组素材运行成本汇总

| 素材组（时长 / 有效语音 / VAD 段数） | `whisper_model` | 字幕条数 | 分离 | ASR | 稳定化 | 核心总耗时 | 净增峰值显存 (`nvidia-smi`) | ASR 峰值内存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **日语组 1 · 影视强情绪配音**（2m28s / `77.6s` / 42 段） | Turbo（默认） | 40 | `16.1s` | `27.8s` | `2.7s` | **`46.76s`** | `+4352 MiB` (4.25 GiB) | `3.86 GiB` |
| **日语组 1 · 影视强情绪配音**（2m28s / `77.6s` / 42 段） | Large-v3（全量） | 32 | `15.0s` | `26.7s` | `5.0s` | **`46.69s`** | `+5030 MiB` (4.91 GiB) | `5.16 GiB` |
| **日语组 2 · 快语速经济新闻**（10m13s / `537.3s` / 184 段） | Turbo（默认） | 142 | `18.5s` | `14.9s` | `4.7s` | **`38.12s`** | `+4507 MiB` (4.40 GiB) | `3.76 GiB` |
| **日语组 2 · 快语速经济新闻**（10m13s / `537.3s` / 184 段） | Large-v3（全量） | 154 | `18.5s` | `39.8s` | `6.2s` | **`64.61s`** | `+5211 MiB` (5.09 GiB) | `4.97 GiB` |
| **英文组 · 高噪实机长片**（26m48s / `1211.6s` / 448 段） | Turbo（默认） | 650 | `52.1s` | `40.5s` | `25.3s` | **`117.92s`** | `+4495 MiB` (4.39 GiB) | `4.29 GiB` |
| **英文组 · 高噪实机长片**（26m48s / `1211.6s` / 448 段） | Large-v3（全量） | 629 | `52.6s` | `94.2s` | `22.0s` | **`168.93s`** | `+5288 MiB` (5.16 GiB) | `5.73 GiB` |

> **成本小结**：中长片场景下，Large-v3 的 ASR 阶段耗时约为 Turbo 的 **2.3–2.7×**，整条 FineSub 流水线总耗时增加 **+43%–69%**，真实峰值显存净增仅多出 **+0.66–0.77 GiB**。

---

## 3. 最终字幕差异片段复核（`Gemini_Neon` 裁判）

### 3.1 日语组 2：快语速经济新闻（公开可复现素材）
- **素材**：TBS NEWS DIG《Nスタ解説》[日銀「物価上昇2％」到達も生活実感とズレ？カギ握る“基調的な物価上昇率”](https://www.youtube.com/watch?v=gQ9ZaVEXFiU)（10m13s，`language="ja"`，演播室多主持人快语速交互 + 密集财经术语与数字）

| 时间段 | 参考原文（`Gemini_Neon` 原声复核） | Turbo（默认） | Large-v3（全量） | 裁判结论（`Gemini_Neon`） |
| --- | --- | --- | --- | --- |
| `00:35.9` | `2%に基調物価の意味で達したという` | `1%に貴重物価の意味で達したという` | `2%に貴重物価の意味で達したという` | **Large-v3 胜**（关键数字 `2%` 正确，Turbo 听成 `1%`） |
| `04:16` / `04:20` / `04:27` / `05:05` / `09:37` | **全篇核心术语（5 处）**：`基調的な物価上昇率` / `基調的` | **5 处全错**为 `貴重的な` / `貴重的` | **5 处全对**为 `基調的な` / `基調的` | **Large-v3 完胜**（核心财经术语准确度碾压） |
| `07:41.3` | `企業は価格転嫁をしやすくなってきた` | `価格転換をしやすくなってきた` | `価格転嫁をしやすくなってきた` | **Large-v3 胜**（标准术语 `価格転嫁` 正确） |
| `05:08.3` | `中東情勢とかナフサの影響も入っていない` | `中等情勢とかナフサの…` | `中東情勢とかナフスタの…` | **平局**（各错一词：`中等` vs `ナフスタ`） |
| `01:44.3` | `ロシアによるウクライナ侵攻や中東情勢の悪化で` | `ウクライナ侵攻や…` | `ウクライナ振興や…` | **Turbo 胜**（Large-v3 同音错成 `振興`） |
| `08:16.7` | `頭ではなんとなく理解できるんですけど`（极快语速） | `頭ではなく理解できるんですけど` | `頭ではどらくり返ってくるんですけど` | **Turbo 胜**（快语速下 Turbo 保住 `理解できる`） |
| `09:04.5` | `そこに円安だって効いてくるじゃないか` | `円安だって効いてくるじゃないか` | `円安だって聞いてくるじゃないか` | **Turbo 胜**（Large-v3 同音错成 `聞いてくる`） |
| `10:11.0` | *(结尾主持人轻哼 `うーん`，无台词)* | *(无)* | `ありがとうございます` | **Turbo 胜**（Large-v3 结尾轻哼处出现幻觉） |

---

### 3.2 日语组 1：强情绪配音 + 强 BGM 短片
- **素材**：日语动画/影视配音片段（2m28s，`language="ja"`，含哭腔、喘息、大喊、重叠人声与强电影配乐）

| 时间段 | 参考原文（`Gemini_Neon` 原声复核） | Turbo（默认） | Large-v3（全量） | 裁判结论（`Gemini_Neon`） |
| --- | --- | --- | --- | --- |
| `00:15.9` | `構えろ！` | `スカイド!` | `かまいろ!` | **Large-v3 胜**（接近原词） |
| `00:38.8–00:49.0` | `探偵さん！どうしてここに… 私、確か… クロック…` | `探偵さん! どうしてここに… 私…どうしか… クロック…` | `たんだよ 出してここに私たしかっ` | **Turbo 胜**（喘息哭腔下保住人称与人名） |
| `01:06.7–01:12.2` | `ははは、よろしい。探偵さん、手を組む気になりましたか？` | `よろしい探偵さん / 手を組む気になりましたか` | `ははは、よろしい。探偵さん、手を組む気になりましたか?` | **Large-v3 胜**（保留笑声与自然标点） |
| `01:48.5–01:54.4` | `足…` / `探偵さんだけは私を裏切らないって` | `おしり` / `探偵さんだけは私を裏切らないって` | `アシ` / `アンテンさんだけは 私を裏切らないって` | **平局**（`足 -> おしり` vs `探偵さん -> アンテンさん`） |
| `01:58.5–02:02.4` | `金？権力？それとも武器？` | `金権力 / それとも / 無機` | `金、権力 / それとも武器?` | **Large-v3 胜**（同音词 `武器` vs `無機`） |
| `02:05.9–02:11.3` | `私だから？卑しいシンデレラだからダメなの！？` | `私だから / いやシンデレラだから / ダメなの` | `悔しいだから / 悔しいシンテレラだからダメなの` | **Turbo 胜**（`私` 和 `シンデレラ` 正确） |
| `02:14.8–02:19.2` | *(哭笑声，无台词)* | `笑` / `おめでとうございます` | *(无)* | **Large-v3 胜**（Turbo 出现末尾幻觉） |

---

### 3.3 英文组：高噪实机长片（含枪战高噪 + 西英代码切换）
- **素材**：`GTAVI_An_Extended_Look` 无损音轨（26m48s，`language="en"`，含美式俚语/口音、强背景饶舌乐、枪战多人高喊及突发西语对白）

#### A. 英文主语境（6 处典型争议片段）
| 时间段 | 参考原文（`Gemini_Neon` 原声复核） | Turbo（默认） | Large-v3（全量） | 裁判结论（`Gemini_Neon`） |
| --- | --- | --- | --- | --- |
| `00:03.0–00:08.9` | `Yo, crackheads! / I guess they know we're coming.` | `Yo, Crackets! / I get the know we're coming.` | `Yo, crackheads! / I guess they know we're coming.` | **Large-v3 完胜** |
| `02:21.4–02:35.9` | `Yo, Raymond around?` / `Yo, come with Ray right now. Ray wants someone at the mama house to pick him up.` / `What the fuck's going on, boy?` | `Yo, Raven around?` / `Yo, let me wait right now.` / *(整句漏掉)* / `He didn't even know the fuck going on, boy.` | `Yo, Raymond around?` / `Yo, come with Ray right now.` / `Ray wants someone at the mama house to pick him up.` / `What the fuck's going on, boy?` | **Large-v3 完胜**（人名、整句召回、短语四处全中） |
| `03:01.2–03:02.4` | `We in a holding pen right here.` | `we ain't a holding patent right here.` | `We in a holding pen right here.` | **Large-v3 完胜** |
| `03:53.0–04:05.0` | *(枪战多人喊话 7 句)* `Let's get these workers out of here, man! Move your asses! Let's go! Shit! Wrong way, this way! No, come on! Go! Go! Move! Move!` / `This what I get?` | 仅剩 `out of here man / wait this way`（**漏掉 7 句**），`This what I get.` 对 | **完整抓出 7 句喊话**，仅 `This what I get?` 听成 `This would I do` | **Large-v3 明显胜**（高噪召回率优势显著） |
| `04:38.7–04:45.4` | `Whoa, Rochelle, stay with me.` / `Whoa, cover!` | `Roachelle, stay with me.` / `Roachelle, cover!` | `Whoa, Rochelle, stay with me.` / `Whoa, cover!` | **Large-v3 胜**（人名拼写及 `Whoa` 准确） |
| `05:26.4–05:34.6` | `Get in here 'fore they get your ass.` / `You ain't hear all that outside?` | `You didn't hear before they get your ass.` / `You didn't hear all that outside?` | `You in here before they get your ass.` / `You hear all that outside?` | **Large-v3 略胜**（前句语义正确，后句 Turbo 补出否定词） |

#### B. 锁定 `language="en"` 下的西语/英语切换（Code-Switching）
*(注：清晰西语如 `Oye, mi hermano.`、`cabrón`、`Tenemos un problema!`、`Mierda, mierda, granada!` 两版均准确识别。以下为有差异的 5 处：)*

| 时间段 | 参考原文（`Gemini_Neon` 原声复核） | Turbo（默认） | Large-v3（全量） | 裁判结论（`Gemini_Neon`） |
| --- | --- | --- | --- | --- |
| `05:22.6` | `¡Oh, coño!` | `How corno?` | `Oh, corny-oh.` | **平局偏 Turbo**（Large-v3 偏向英语谐音） |
| `13:40.9` | `¡Vamos, vamos! ¡Maldita loca del diablo! Enséñame qué clase de chofera tú eres.` | `Vamos, vamos! Maldita lo que el diablo! Enséñame clase de chofera, tú eres.` | `Vamos, vamos! Matita loca el diablo! Enséñame que hace de chofera tú eres.` | **Turbo 略胜**（`Maldita` 与 `clase de chofera` 更准） |
| `21:15.2` | `...introduce you to Andres' new security detail...` | `...Undress's new security detail?` | `...Andres' new security detail...` | **Large-v3 胜**（西语人名 `Andres'` 正确） |
| `21:35.8` | `Buenas noches, señoras.` | `Buena, no che senoras.` | `Bueno, no ching, senoras.` | **Turbo 胜** |
| `24:35.3` | `¡Hijo de la gran puta!` | `I'm like a puta!` | `You're not gonna poop, though.` | **Turbo 完胜**（Large-v3 强英语先验导致翻车） |

---

## 4. 综合结论（`Gemini_Neon` 裁判建议）

1. **维持默认 Turbo 非常合理**：速度快约 43%–69%、显存省约 0.7–0.8 GiB，且在锁定单语时的突发跨语种切换、极快口语吞音与部分强哭腔日语上表现更稳，并非被 Large-v3 全维度淘汰。
2. **提供可选的全量 Large-v3 开关确有真实收益**：即便叠加了 FineSub 的 BS-RoFormer、Qwen3-ASR 0.6B 裁判与稳定化，全量 32 层 Large-v3 仍在以下两类高频场景中带来肉眼可见的最终字幕提升：
   - **日语新闻 / 财经 / 专业术语与数字**（如全篇 5 处 `基調的な物価上昇率`、`価格転嫁`、`2%` 均显著优于 Turbo）；
   - **英文强 BGM / 口音 / 俚语 / 高噪多人喊话长片**（专有名词准确度与高噪召回率明显领先）。
3. **运行成本可控**：额外显存代价稳定在 **< 0.8 GiB**，对 12GB+ 显存用户几乎无额外门槛。
