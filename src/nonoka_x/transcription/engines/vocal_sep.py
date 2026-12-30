"""Optional local BS-RoFormer preprocessing for the high-precision ASR engines."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
import warnings
import wave
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from .. import audio
from ..enhance import GPU_LOCK
from ..reporting import current_reporter
from .cloud import EngineCancelled
from .local_models import LOCAL_MODEL_DIRS_ENV


def _model_dirs(runtime: Any | None) -> Iterator[Path]:
    if runtime is not None:
        try:
            managed = runtime.model_dir("separator")
        except (LookupError, OSError):
            managed = None
        if managed is not None:
            yield Path(managed)
            yield Path(managed) / "audio-separator"

    override = os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "").strip()
    if override:
        yield Path(override).expanduser()
    for entry in os.environ.get(LOCAL_MODEL_DIRS_ENV, "").split(os.pathsep):
        if entry.strip():
            root = Path(entry.strip()).expanduser()
            yield root / "audio-separator"
            yield root
    yield Path.home() / ".cache" / "audio-separator"


def resolve_checkpoint(runtime: Any | None = None) -> Path | None:
    """Find an installed checkpoint with its matching RoFormer configuration."""
    if runtime is None:
        runtime = audio.current_runtime()
    for directory in _model_dirs(runtime):
        try:
            for path in sorted(directory.glob("model_bs_roformer_*.ckpt")):
                if path.is_file() and path.with_suffix(".yaml").is_file():
                    return path.absolute()
        except OSError:
            continue
    return None


def _fallback(reason: str) -> None:
    report = current_reporter()
    message = f"{reason}，将使用原音频继续转写"
    report.stage("asr", message)
    report.debug(message)


def _failure(error: Exception | SystemExit) -> None:
    if isinstance(error, ImportError):
        _fallback("人声分离依赖不完整，请检查 Python 环境层的 audio-separator 和 torch")
    elif isinstance(error, audio.MediaToolMissing):
        _fallback("人声分离无法使用运行环境中的 FFmpeg")
    else:
        # Library messages can include private media and model paths.
        _fallback(f"BS-RoFormer 人声分离失败（{type(error).__name__}）")


def _separate(source: Path, checkpoint: Path, folder: Path) -> Path | None:
    import torch
    from audio_separator.separator import Separator

    class LocalSeparator(Separator):
        # audio-separator 0.44.5 otherwise fetches its index and missing files in load_model().
        def download_model_files(self, model_filename: str) -> tuple[str, str, str, str, str]:
            return model_filename, "MDXC", "BS-RoFormer", str(checkpoint), str(checkpoint.with_suffix(".yaml"))

        def check_ffmpeg_installed(self) -> None:
            """The managed FFmpeg already decoded the mix. WAV output uses soundfile."""

    # Keep stereo for separation, including video sources. The ASR decoder downmixes afterwards.
    report = current_reporter()
    report.stage("asr", "正在为人声分离提取音频")
    mix = folder / "mix.wav"
    audio._run_ffmpeg([audio.tool("ffmpeg"), "-nostdin", "-loglevel", "error", "-i", str(source),
                       "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(mix)])

    with GPU_LOCK:
        separator = None
        try:
            report.stage("asr", "正在加载 BS-RoFormer 人声分离模型")
            with warnings.catch_warnings():  # Separator changes the process-wide warning filters.
                separator = LocalSeparator(
                    model_file_dir=str(checkpoint.parent),
                    output_dir=str(folder),
                    output_format="WAV",
                    output_single_stem="Vocals",
                    use_soundfile=True,
                    log_level=logging.WARNING,
                )
            separator.load_model(model_filename=checkpoint.name)
            report.stage("asr", "正在使用 BS-RoFormer 分离人声")
            outputs = separator.separate(str(mix), custom_output_names={"Vocals": "vocals"})
        except EngineCancelled:
            raise
        except (Exception, SystemExit) as error:
            # MDXC may call sys.exit on a bad checkpoint. Drop the traceback before collecting.
            _failure(error)
            return None
        finally:
            # A retained RoFormer module can keep its parameters alive after the wrapper is gone.
            model = getattr(getattr(separator, "model_instance", None), "model_run", None)
            if model is not None:
                try:
                    model.to("meta")
                except Exception:
                    report.debug("未能提前卸载人声分离权重，继续回收模型和显存")
            del model, separator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # The library may swallow a write failure or return a filename for a silent, unwritten stem.
    vocals = folder / "vocals.wav"
    if not outputs or not vocals.is_file() or vocals.is_symlink():
        _fallback("人声分离未生成有效的人声音轨")
        return None
    with wave.open(str(vocals), "rb") as wav:
        wav.setpos(max(0, wav.getnframes() - 1))
        if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
            _fallback("分离出的人声音轨为空或不完整")
            return None
    report.stage("asr", "人声分离完成，正在使用人声音轨转写")
    return vocals


@contextmanager
def vocal_source(source: Path, *, separate: bool = False) -> Iterator[Path]:
    """Yield the original source or a temporary vocal WAV, with the GPU free before decoding."""
    if not separate:
        current_reporter().stage("asr", "未开启人声分离，使用原音频转写")
        yield source
        return

    with ExitStack() as cleanup:
        vocals = None
        try:
            checkpoint = resolve_checkpoint()
            if checkpoint is None:
                _fallback("未找到 BS-RoFormer 人声分离模型或配套 YAML 配置")
            else:
                folder = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="nonoka-vocals-"))
                vocals = _separate(source, checkpoint, Path(folder))
        except EngineCancelled:
            raise
        except Exception as error:
            _failure(error)
        if vocals is None:
            cleanup.close()
        # Consumer exceptions belong to ASR. Never turn them into a second yield.
        yield vocals or source


__all__ = ["resolve_checkpoint", "vocal_source"]
