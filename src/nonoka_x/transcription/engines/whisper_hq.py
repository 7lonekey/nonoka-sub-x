"""Local Whisper Large-v3 (`whisper-large-v3`): full 32-layer high-precision local GPU transcription.

Unlike FineSub's default 4-decoder-layer `faster-whisper-large-v3-turbo`, this
engine runs full `Systran/faster-whisper-large-v3` (32 decoder layers, beam=5,
word-level timestamps) via CTranslate2 / `faster-whisper` in Nonoka's managed
Python environment layer.

It automatically discovers an existing local Hugging Face / CTranslate2 snapshot
via `NONOKA_WHISPER_LARGE_V3_DIR`, `NONOKA_LOCAL_MODEL_DIRS`, or standard
Hugging Face Hub caches, assigns speakers via WeSpeaker + PLDA voiceprint
clustering when available, and can also serve as the line source for
`moss-diarization-aligner`（「引擎增强」）.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ...runtime import ASR_RUNTIME
from .. import DIARIZATION_LEVELS, EngineEnvironment, EngineFeatures, EngineSpec, Issue, Readiness, ReadinessContext
from ..enhance import GPU_LOCK
from ..reporting import current_reporter
from ..units import Transcript, Turn, Unit
from . import WHISPER_HQ, JointAsrError
from .cloud import JOINT_MODELS, MEDIA, CloudEngine, media_issues
from .local_models import cluster_segment_speakers, resolve_local_model_dir
from .vocal_sep import vocal_source

if TYPE_CHECKING:
    import numpy as np
    from .moss_pro import SpeechSpans

ENGINE_ID = WHISPER_HQ
LABEL = "Whisper Large-v3（全量高精度）"
MODEL_REPO = "Systran/faster-whisper-large-v3"
MODEL_NAME = "whisper-large-v3"
MODEL_ENV_VAR = "NONOKA_WHISPER_LARGE_V3_DIR"
REQUIRED_FILES = ("model.bin", "config.json")

TARGET_SR = 16000


def resolve_model_dir(runtime: Any | None = None) -> Path | None:
    """Locate a local full `Systran/faster-whisper-large-v3` CTranslate2 directory, if present."""

    return resolve_local_model_dir(
        MODEL_REPO,
        env_var=MODEL_ENV_VAR,
        slug=MODEL_NAME,
        required_files=REQUIRED_FILES,
        runtime=runtime,
        runtime_model_id=MODEL_NAME,
    )


def resolve_whisper_option(options: Mapping[str, Any], runtime: Any | None = None) -> Path | None:
    """Resolve the Whisper project's task choice over its saved setting, before process isolation."""

    choice = options.get("whisper_model", options.get("whisperModel"))
    if choice in (None, "", "default", "large-v3-turbo"):
        return None
    if choice != "large-v3":
        raise ValueError("Whisper 权重仅支持默认（Turbo）或 large-v3（全量）。")
    directory = resolve_model_dir(runtime)
    if directory is None:
        raise FileNotFoundError(
            f"未找到 Whisper Large-v3 全量模型（{MODEL_REPO}）。请设置 {MODEL_ENV_VAR} 指向包含 "
            "model.bin 和 config.json 的目录，或将模型缓存根目录加入 NONOKA_LOCAL_MODEL_DIRS。"
        )
    # The engine process runs in the task directory, not the worker's directory.
    return directory.resolve()


def _decode_audio(source: Path) -> np.ndarray:
    import numpy as np

    from ..audio import decode_pcm16k

    return np.frombuffer(decode_pcm16k(source, sample_format="f32le"), dtype=np.float32).copy()


def transcribe(
    source: Path,
    *,
    language: str | None,
    duration: float,
    gpu_tier: str | None,
    device: str | None,
    speech: SpeechSpans | None = None,
    voiceprints: Any | None = None,
    separate: bool = False,
) -> tuple[Transcript, dict[str, Any]]:
    """Transcribe `source` locally with full Whisper Large-v3 (`beam_size=5`, `word_timestamps=True`)."""

    import torch  # noqa: F401 - ensures CUDA runtime DLLs are loaded for CTranslate2
    from faster_whisper import WhisperModel

    from ..audio import current_runtime
    from ..enhance.device import ct2_cuda_unusable_reason, ct2_flash_attention

    model_dir = resolve_model_dir(current_runtime())
    if model_dir is None:
        raise JointAsrError(
            f"未找到 {MODEL_REPO} 本地模型。请设置环境变量 {MODEL_ENV_VAR} 指向模型目录，"
            "或设置 NONOKA_LOCAL_MODEL_DIRS 指向包含 faster-whisper-large-v3 的缓存目录。"
        )
    wants_cpu = str(device or "").strip().lower() == "cpu" or str(gpu_tier or "").strip().lower() == "cpu"
    cuda_reason = None if wants_cpu else ct2_cuda_unusable_reason()
    use_cuda = not wants_cpu and cuda_reason is None
    compute_device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"

    report = current_reporter()
    with vocal_source(source, separate=separate) as path:
        report.stage("asr", "正在读取音频")
        audio = _decode_audio(path)
    lang_code = (language or "").strip().lower().split("-")[0] or None

    raw_segments: list[dict[str, Any]] = []
    detected_lang = lang_code or "auto"

    with GPU_LOCK:
        model = None
        try:
            report.stage("asr", f"正在加载 {LABEL} 模型")
            model = WhisperModel(
                str(model_dir),
                device=compute_device,
                compute_type=compute_type,
                local_files_only=True,
                flash_attention=ct2_flash_attention() if use_cuda else False,
            )
            report.stage("asr", f"正在使用 {LABEL} 识别")
            segments_iter, info = model.transcribe(
                audio,
                language=lang_code,
                task="transcribe",
                beam_size=5,
                best_of=5,
                patience=1.0,
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                condition_on_previous_text=False,
                vad_filter=True,
                word_timestamps=True,
            )
            detected_lang = str(getattr(info, "language", "") or detected_lang)
            total_minutes = max(1, int(round(duration / 60.0)))
            last_reported = -1
            for segment in segments_iter:
                seg_start = min(duration, max(0.0, float(segment.start)))
                seg_end = min(duration, max(seg_start, float(segment.end)))
                seg_text = str(segment.text or "").strip()
                words_out: list[dict[str, Any]] = []
                for word in segment.words or ():
                    w_text = str(getattr(word, "word", "") or "").strip()
                    if not w_text:
                        continue
                    w_start = min(duration, max(0.0, float(getattr(word, "start", seg_start))))
                    w_end = min(duration, max(w_start, float(getattr(word, "end", w_start))))
                    words_out.append({"start": round(w_start, 3), "end": round(w_end, 3), "text": w_text})
                if words_out or seg_text:
                    raw_segments.append(
                        {
                            "start": round(seg_start, 3),
                            "end": round(seg_end, 3),
                            "text": seg_text,
                            "words": words_out,
                        }
                    )
                completed_min = min(total_minutes, int(seg_end / 60.0))
                if completed_min > last_reported:
                    last_reported = completed_min
                    report.progress(
                        "asr",
                        completed=completed_min,
                        total=total_minutes,
                        unit="分钟",
                        message=f"正在识别（{LABEL}）",
                    )
        finally:
            del model
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

    embed = voiceprints.embed() if voiceprints is not None else None
    speakers = cluster_segment_speakers(raw_segments, audio, embed)

    turns: list[Turn] = []
    for seg, speaker in zip(raw_segments, speakers):
        word_items = seg["words"]
        if word_items:
            seg_units = [
                Unit(start=w["start"], end=w["end"], text=w["text"], speaker=speaker)
                for w in word_items
            ]
        elif seg["text"]:
            seg_units = [Unit(start=seg["start"], end=seg["end"], text=seg["text"], speaker=speaker)]
        else:
            continue
        if turns and turns[-1].speaker == speaker:
            turns[-1].units.extend(seg_units)
        else:
            turns.append(Turn(speaker=speaker, units=seg_units))

    transcript = Transcript(ENGINE_ID, MODEL_REPO, duration, "word", turns)
    return transcript, {
        "model_dir": str(model_dir),
        "segments": len(raw_segments),
        "detected_language": detected_lang,
        "device": compute_device,
        "compute_type": compute_type,
    }


SPEC = EngineSpec(
    id=ENGINE_ID,
    label=LABEL,
    kind="local-gpu",
    features=EngineFeatures(
        speakers=True,
        word_timestamps=True,
        separate=True,
        diarization_levels=DIARIZATION_LEVELS,
    ),
    keys=(),
    environment=EngineEnvironment(
        components=(ASR_RUNTIME, MEDIA),
        models=(),
        optional_models=("speaker-embedding", "separator", *JOINT_MODELS),
        gpu="required",
    ),
    billing="",
)


class WhisperHqEngine(CloudEngine):
    """Full `Systran/faster-whisper-large-v3` (32 decoder layers) as a high-precision `TranscriptionEngine`."""

    spec = SPEC
    label = LABEL
    local = True

    def readiness(self, context: ReadinessContext) -> Readiness:
        issues: list[Issue] = []
        issues.extend(media_issues(self._runtime))
        if self._runtime is None:
            issues.append(Issue("runtime_unavailable", "无法查询本机运行环境（Python 环境层）"))
        else:
            try:
                asr_ready = bool(self._runtime.component_ready(ASR_RUNTIME))
            except LookupError:
                asr_ready = False
            if not asr_ready:
                issues.append(Issue("missing_component", "还没装好 Python 环境层，请到「设置 → 运行环境」安装"))
        if resolve_model_dir(self._runtime) is None:
            issues.append(
                Issue(
                    "missing_model",
                    f"未检测到 {MODEL_REPO} 本地模型：请设置 {MODEL_ENV_VAR} 或 NONOKA_LOCAL_MODEL_DIRS "
                    "指向已有模型目录，或运行 scripts/download_hq_asr_models.py 下载",
                )
            )
        device = str(context.device or "").strip().lower()
        tier = str((context.options or {}).get("gpu_tier") or "").strip().lower()
        if device == "cpu" or tier == "cpu":
            issues.append(Issue("gpu_required", f"{self.label} 需要 NVIDIA 显卡（约 5 GB 显存），不支持 CPU 模式"))
        return Readiness(tuple(issues))

    def key_issues(self, store: Any, options: Mapping[str, Any]) -> list[Issue]:
        return []


__all__ = [
    "ENGINE_ID",
    "LABEL",
    "MODEL_ENV_VAR",
    "MODEL_NAME",
    "MODEL_REPO",
    "SPEC",
    "WhisperHqEngine",
    "resolve_model_dir",
    "transcribe",
]
