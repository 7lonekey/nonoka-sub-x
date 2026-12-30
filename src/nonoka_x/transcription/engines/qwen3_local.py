"""Local Qwen3-ASR 1.7B (`qwen3-asr-1.7b`): high-accuracy multilingual local GPU transcription.

Runs `Qwen/Qwen3-ASR-1.7B-hf` directly through native `transformers` in Nonoka's
managed Python environment layer (CUDA bf16 batched decode), paired with
Nonoka's existing joint-ASR pipeline:

- Silero VAD + optional FireRedVAD singing detection (`SpeechSpans.with_sung`)
  splits long audio into clean acoustic chunks (<= 28 s) at natural pauses;
- Qwen3-ASR 1.7B decodes chunks in length-sorted padded GPU batches;
- optional WeSpeaker + PLDA voiceprint clustering assigns consistent speaker
  labels (`S01`, `S02`, ...);
- `joint.py` then aligns word timestamps via `Qwen3-ForcedAligner-0.6B`
  (`models-joint`) and splits subtitle lines with `sentence-boundary`.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ...runtime import ASR_RUNTIME
from .. import DIARIZATION_LEVELS, EngineEnvironment, EngineFeatures, EngineSpec, Issue, Readiness, ReadinessContext
from ..enhance import GPU_LOCK
from ..reporting import current_reporter
from ..units import Transcript, Unit, segment_turns
from . import QWEN3_LOCAL, JointAsrError
from .cloud import JOINT_MODELS, MEDIA, CloudEngine, media_issues
from .local_models import cluster_segment_speakers, resolve_local_model_dir
from .vocal_sep import vocal_source

if TYPE_CHECKING:
    import numpy as np
    from .moss_pro import SpeechSpans

ENGINE_ID = QWEN3_LOCAL
LABEL = "Qwen3-ASR 1.7B（高精度）"
MODEL_REPO = "Qwen/Qwen3-ASR-1.7B-hf"
MODEL_NAME = "qwen3-asr-local"
MODEL_ENV_VAR = "NONOKA_QWEN3_ASR_1_7B_DIR"
REQUIRED_FILES = ("config.json", "tokenizer.json")

TARGET_SR = 16000
MAX_CHUNK_SEC = 28.0
MIN_CHUNK_SEC = 0.25
MERGE_GAP_SEC = 0.6
PAD_SEC = 0.15
BATCH_CLIPS = 8
BATCH_MAX_PADDED_SEC = 120.0
MAX_NEW_TOKENS = 384

#: Nonoka language codes -> Qwen3-ASR processor language names.
LANGUAGE_NAMES: Mapping[str, str] = {
    "zh": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
}


def resolve_model_dir(runtime: Any | None = None) -> Path | None:
    """Locate a local `Qwen/Qwen3-ASR-1.7B-hf` weights directory, if present."""

    return resolve_local_model_dir(
        MODEL_REPO,
        env_var=MODEL_ENV_VAR,
        slug=MODEL_NAME,
        required_files=REQUIRED_FILES,
        runtime=runtime,
        runtime_model_id=MODEL_NAME,
    )


def plan_speech_chunks(
    spans: Sequence[tuple[float, float]],
    duration: float,
    *,
    max_chunk_sec: float = MAX_CHUNK_SEC,
    merge_gap_sec: float = MERGE_GAP_SEC,
    pad_sec: float = PAD_SEC,
) -> list[tuple[float, float]]:
    """Merge nearby speech spans and split overly long ones into `<= max_chunk_sec` windows."""

    cleaned = sorted(
        (max(0.0, float(s)), min(duration, float(e)))
        for s, e in spans
        if float(e) - float(s) >= MIN_CHUNK_SEC
    )
    if not cleaned:
        if duration <= 0:
            return []
        out: list[tuple[float, float]] = []
        cursor = 0.0
        while cursor < duration:
            end = min(duration, cursor + max_chunk_sec)
            out.append((round(cursor, 3), round(end, 3)))
            cursor = end
        return out

    merged: list[list[float]] = []
    for start, end in cleaned:
        if merged and start - merged[-1][1] <= merge_gap_sec and (end - merged[-1][0]) <= max_chunk_sec:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    chunks: list[tuple[float, float]] = []
    for start, end in merged:
        lo = max(0.0, start - pad_sec)
        hi = min(duration, end + pad_sec)
        if hi - lo <= max_chunk_sec:
            chunks.append((round(lo, 3), round(hi, 3)))
            continue
        cursor = lo
        while cursor < hi:
            piece_end = min(hi, cursor + max_chunk_sec)
            if hi - piece_end < 2.0:
                piece_end = hi
            chunks.append((round(cursor, 3), round(piece_end, 3)))
            cursor = piece_end
    return chunks


def _plan_batches(lengths: Sequence[int]) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda idx: lengths[idx])
    cap = BATCH_MAX_PADDED_SEC * TARGET_SR
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in order:
        longest = lengths[idx]
        if current and (len(current) >= BATCH_CLIPS or (len(current) + 1) * longest > cap):
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches


def _decode_audio(source: Path) -> np.ndarray:
    import numpy as np

    from ..audio import decode_pcm16k

    return np.frombuffer(decode_pcm16k(source, sample_format="f32le"), dtype=np.float32).copy()


def _prepare_inputs(processor: Any, clips: Sequence[np.ndarray], language: str | None) -> Any:
    import numpy as np

    audios = [np.asarray(clip, dtype=np.float32) for clip in clips]
    lang_code = (language or "").strip().lower().split("-")[0]
    lang_name = LANGUAGE_NAMES.get(lang_code)
    if lang_name:
        try:
            return processor.apply_transcription_request(audio=audios, language=lang_name)
        except TypeError:
            pass
    return processor.apply_transcription_request(audio=audios)


def _decode_texts(processor: Any, tail: Any) -> list[str]:
    rows = list(tail)
    try:
        out: list[str] = []
        for row in rows:
            decoded = processor.decode(row, return_format="transcription_only")
            if isinstance(decoded, str):
                out.append(decoded.strip())
            elif isinstance(decoded, Sequence):
                out.append(" ".join(str(item or "").strip() for item in decoded).strip())
            else:
                out.append(str(decoded or "").strip())
        return out
    except TypeError:
        raw = processor.batch_decode(tail, skip_special_tokens=True)
        cleaned: list[str] = []
        for text in raw:
            value = str(text or "").strip()
            if "<asr_text>" in value:
                value = value.split("<asr_text>", 1)[1].strip()
            cleaned.append(value)
        return cleaned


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
    """Transcribe `source` locally with Qwen3-ASR 1.7B, returning `(Transcript, metadata)`."""

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from ..audio import current_runtime
    from ..enhance.device import cuda_usable

    model_dir = resolve_model_dir(current_runtime())
    if model_dir is None:
        raise JointAsrError(
            f"未找到 {MODEL_REPO} 本地模型。请设置环境变量 {MODEL_ENV_VAR} 指向模型目录，"
            "或运行 scripts/download_hq_asr_models.py 下载。"
        )
    wants_cpu = str(device or "").strip().lower() == "cpu" or str(gpu_tier or "").strip().lower() == "cpu"
    use_cuda = not wants_cpu and cuda_usable()
    target_device = "cuda" if use_cuda else "cpu"
    dtype = (
        torch.bfloat16
        if use_cuda and torch.cuda.is_bf16_supported()
        else (torch.float16 if use_cuda else torch.float32)
    )

    report = current_reporter()
    with vocal_source(source, separate=separate) as path:
        report.stage("asr", "正在读取音频并切分人声片段")
        audio = _decode_audio(path)
        if speech is None:
            from .moss_pro import SpeechSpans

            speech = SpeechSpans(path)
        # SpeechSpans reads lazily. Finish chunk detection while the vocal WAV still exists.
        spans = speech.with_sung(duration) if speech.available else []
    chunks = plan_speech_chunks(spans, duration)
    if not chunks:
        return Transcript(ENGINE_ID, MODEL_REPO, duration, "segment", []), {"chunks": 0, "device": target_device}

    clips = [audio[int(lo * TARGET_SR):max(int(lo * TARGET_SR) + 1, int(hi * TARGET_SR))] for lo, hi in chunks]
    batches = _plan_batches([len(clip) for clip in clips])
    texts = [""] * len(clips)

    with GPU_LOCK:
        model = None
        processor = None
        try:
            report.stage("asr", f"正在加载 {LABEL} 模型")
            processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForMultimodalLM.from_pretrained(
                str(model_dir),
                local_files_only=True,
                dtype=dtype,
            )
            model = model.to(target_device)
            model.eval()

            total_minutes = max(1, int(round(duration / 60.0)))
            done_audio_sec = 0.0
            report.stage("asr", f"正在使用 {LABEL} 识别")
            for batch in batches:
                batch_clips = [clips[idx] for idx in batch]
                inputs = _prepare_inputs(processor, batch_clips, language)
                inputs = inputs.to(model.device, model.dtype)
                prompt_len = int(inputs["input_ids"].shape[1])
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
                replies = _decode_texts(processor, generated[:, prompt_len:])
                for idx, text in zip(batch, replies):
                    texts[idx] = text
                    done_audio_sec += max(0.0, chunks[idx][1] - chunks[idx][0])
                completed_min = min(total_minutes, max(0, int(done_audio_sec / 60.0)))
                report.progress("asr", completed=completed_min, total=total_minutes, unit="分钟", message=f"正在识别（{LABEL}）")
        finally:
            del model, processor
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

    raw_segments = [
        {"start": lo, "end": hi, "text": text}
        for (lo, hi), text in zip(chunks, texts)
        if text and hi > lo
    ]
    embed = voiceprints.embed() if voiceprints is not None else None
    speakers = cluster_segment_speakers(raw_segments, audio, embed)
    units = [
        Unit(start=seg["start"], end=seg["end"], text=seg["text"], speaker=speaker)
        for seg, speaker in zip(raw_segments, speakers)
    ]
    transcript = Transcript(ENGINE_ID, MODEL_REPO, duration, "segment", segment_turns(units))
    return transcript, {
        "model_dir": str(model_dir),
        "chunks": len(chunks),
        "segments": len(units),
        "device": target_device,
    }


SPEC = EngineSpec(
    id=ENGINE_ID,
    label=LABEL,
    kind="local-gpu",
    features=EngineFeatures(
        speakers=True,
        word_timestamps=False,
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


class Qwen3LocalEngine(CloudEngine):
    """Local Qwen3-ASR 1.7B (`Qwen/Qwen3-ASR-1.7B-hf`) as a high-precision `TranscriptionEngine`."""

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
                    f"未检测到 {MODEL_REPO} 本地模型：请运行 scripts/download_hq_asr_models.py 下载，"
                    f"或设置 {MODEL_ENV_VAR} 指向模型目录",
                )
            )
        device = str(context.device or "").strip().lower()
        tier = str((context.options or {}).get("gpu_tier") or "").strip().lower()
        if device == "cpu" or tier == "cpu":
            issues.append(Issue("gpu_required", f"{self.label} 需要 NVIDIA 显卡（约 6 GB 显存），不支持 CPU 模式"))
        return Readiness(tuple(issues))

    def key_issues(self, store: Any, options: Mapping[str, Any]) -> list[Issue]:
        return []


__all__ = [
    "ENGINE_ID",
    "LABEL",
    "MODEL_ENV_VAR",
    "MODEL_NAME",
    "MODEL_REPO",
    "Qwen3LocalEngine",
    "SPEC",
    "plan_speech_chunks",
    "resolve_model_dir",
    "transcribe",
]
