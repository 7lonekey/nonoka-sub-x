"""Unit tests for high-precision local GPU ASR engines (Qwen3-ASR 1.7B & Whisper Large-v3)."""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
import wave
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from nonoka_x.transcription import ReadinessContext, engines as transcription_engines, joint
from nonoka_x.transcription.engines import local_models, moss_pro, qwen3_local, vocal_sep, whisper_hq
from nonoka_x.transcription.engines.cloud import EngineCancelled

_ROOT = Path(__file__).resolve().parents[1]


class _FakeRuntime:
    def __init__(self, *, asr_ready: bool = True, media_ready: bool = True) -> None:
        self._asr_ready = asr_ready
        self._media_ready = media_ready

    def component_ready(self, name: str) -> bool:
        if name == "asr-runtime":
            return self._asr_ready
        if name == "media":
            return self._media_ready
        return False

    def model_dir(self, model_id: str) -> Path | None:
        return None


class HighPrecisionLocalAsrTests(unittest.TestCase):
    def test_engines_registered_in_worker_and_joint(self) -> None:
        self.assertIn(transcription_engines.QWEN3_LOCAL, transcription_engines.BACKENDS)
        self.assertIn(transcription_engines.WHISPER_HQ, transcription_engines.BACKENDS)
        self.assertIn(transcription_engines.QWEN3_LOCAL, transcription_engines.GPU_BACKENDS)
        self.assertIn(transcription_engines.WHISPER_HQ, transcription_engines.GPU_BACKENDS)
        self.assertIn(transcription_engines.QWEN3_LOCAL, transcription_engines.SEGMENT_BACKENDS)
        self.assertEqual(transcription_engines.resolve_backend("qwen3-asr-1.7b"), transcription_engines.QWEN3_LOCAL)
        self.assertEqual(transcription_engines.resolve_backend("whisper-hq"), transcription_engines.WHISPER_HQ)
        self.assertIn(transcription_engines.QWEN3_LOCAL, joint.ENGINE_CLASSES)
        self.assertIn(transcription_engines.WHISPER_HQ, joint.ENGINE_CLASSES)

        worker_source = (_ROOT / "src" / "nonoka_x" / "worker.py").read_text(encoding="utf-8")
        tree = ast.parse(worker_source)
        registered: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "TRANSCRIPTION_ENGINES":
                assert isinstance(node.value, ast.Tuple)
                registered = [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
        self.assertIn("nonoka_x.transcription.engines.qwen3_local:Qwen3LocalEngine", registered)
        self.assertIn("nonoka_x.transcription.engines.whisper_hq:WhisperHqEngine", registered)

    def test_resolve_hf_snapshot_and_direct_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_dir = root / "models--Systran--faster-whisper-large-v3"
            snap = repo_dir / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("abc123", encoding="utf-8")
            (snap / "model.bin").write_bytes(b"weights")
            (snap / "config.json").write_text("{}", encoding="utf-8")

            with patch.dict(os.environ, {local_models.LOCAL_MODEL_DIRS_ENV: str(root)}, clear=False):
                self.assertEqual(whisper_hq.resolve_model_dir(), snap)
                wh_engine = whisper_hq.WhisperHqEngine(runtime=_FakeRuntime())
                self.assertTrue(wh_engine.readiness(ReadinessContext(device="cuda")).ready)
                self.assertFalse(wh_engine.readiness(ReadinessContext(device="cpu")).ready)

            qwen_dir = root / "qwen3-asr-1.7b"
            qwen_dir.mkdir()
            (qwen_dir / "config.json").write_text("{}", encoding="utf-8")
            (qwen_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            with patch.dict(os.environ, {qwen3_local.MODEL_ENV_VAR: str(qwen_dir)}, clear=False):
                self.assertEqual(qwen3_local.resolve_model_dir(), qwen_dir)
                q_engine = qwen3_local.Qwen3LocalEngine(runtime=_FakeRuntime())
                readiness = q_engine.readiness(ReadinessContext(device="cuda"))
                self.assertTrue(readiness.ready, readiness.issues)
                cpu_readiness = q_engine.readiness(ReadinessContext(device="cpu"))
                self.assertFalse(cpu_readiness.ready)
                self.assertTrue(any(i.code == "gpu_required" for i in cpu_readiness.issues))

    def test_plan_speech_chunks_merges_and_splits(self) -> None:
        chunks = qwen3_local.plan_speech_chunks([(0.5, 5.0), (5.3, 12.0), (20.0, 85.0)], duration=90.0)
        self.assertGreaterEqual(len(chunks), 4)
        for lo, hi in chunks:
            self.assertGreater(hi, lo)
            self.assertLessEqual(hi - lo, qwen3_local.MAX_CHUNK_SEC + 2.5)

    def test_cluster_segment_speakers_fallback_without_embed(self) -> None:
        labels = local_models.cluster_segment_speakers(
            [{"start": 0.0, "end": 2.0}, {"start": 3.0, "end": 5.0}],
            pcm16k=None,
            embed=None,
        )
        self.assertEqual(labels, ["S01", "S01"])

    def test_qwen3_decode_texts_handles_2d_batch_per_row(self) -> None:
        class _FakeProcessor:
            def decode(self, ids, return_format="raw"):
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    raise TypeError("decode only accepts 1D token sequences")
                assert return_format == "transcription_only"
                return f"text-{ids[0]}"

        replies = qwen3_local._decode_texts(_FakeProcessor(), [[10, 11], [20, 21]])
        self.assertEqual(replies, ["text-10", "text-20"])


HQ_ENGINES = (whisper_hq, qwen3_local)


@pytest.fixture
def separator(tmp_path, monkeypatch):
    """Use real disposable files and the production context manager, with no external tools or models."""
    checkpoint = tmp_path / "model_bs_roformer_test.ckpt"
    checkpoint.touch()
    checkpoint.with_suffix(".yaml").touch()
    source = tmp_path / "source.wav"
    source.touch()
    runtime = Mock()
    runtime.model_dir.return_value = tmp_path
    monkeypatch.setattr(vocal_sep.audio, "current_runtime", lambda: runtime)
    monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)
    monkeypatch.delenv(local_models.LOCAL_MODEL_DIRS_ENV, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    temporary = partial(tempfile.TemporaryDirectory, dir=tmp_path)
    monkeypatch.setattr(vocal_sep, "tempfile", SimpleNamespace(TemporaryDirectory=temporary))
    monkeypatch.setattr(vocal_sep.audio, "tool", lambda name: name)
    monkeypatch.setattr(vocal_sep.audio, "_run_ffmpeg", lambda args: Path(args[-1]).touch())
    events = []
    report = Mock()
    monkeypatch.setattr(vocal_sep, "current_reporter", lambda: report)
    monkeypatch.setattr(vocal_sep, "gc", SimpleNamespace(collect=lambda: events.append("collect")))
    state = SimpleNamespace(source=source, checkpoint=checkpoint, runtime=runtime, report=report,
                            events=events, infer=Mock(), vocals=None)

    class Separator:
        def __init__(self, *, model_file_dir, output_dir, **kwargs):
            self.folder = Path(model_file_dir)
            state.vocals = Path(output_dir) / "vocals.wav"

        def load_model(self, *, model_filename):
            assert vocal_sep.GPU_LOCK.locked()
            assert self.folder / model_filename == checkpoint
            events.append("load separator")
            self.model_instance = SimpleNamespace(model_run=SimpleNamespace(to=events.append))

        def separate(self, mix, *, custom_output_names):
            assert vocal_sep.GPU_LOCK.locked() and Path(mix).is_file()
            assert custom_output_names == {"Vocals": "vocals"}
            state.infer()
            with wave.open(str(state.vocals), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00")
            return [state.vocals.name]

    monkeypatch.setitem(sys.modules, "audio_separator.separator", SimpleNamespace(Separator=Separator))
    yield state
    assert source.is_file()
    assert not list(tmp_path.glob("nonoka-vocals-*"))
    assert not vocal_sep.GPU_LOCK.locked()


@pytest.fixture(params=HQ_ENGINES, ids=lambda engine: engine.ENGINE_ID)
def asr(request, separator, monkeypatch):
    """Exercise both real transcribe functions, including their separate GPU critical sections."""
    engine = request.param
    events = separator.events
    torch = MagicMock()
    torch.cuda.is_available.return_value = True
    torch.cuda.empty_cache.side_effect = lambda: events.append("empty_cache")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "nonoka_x.transcription.enhance.device", SimpleNamespace(
        cuda_usable=lambda: True, ct2_cuda_unusable_reason=lambda: None, ct2_flash_attention=lambda: False))
    monkeypatch.setattr(engine, "resolve_model_dir", lambda runtime: separator.checkpoint.parent)
    monkeypatch.setattr(engine, "gc", Mock())

    def decode(path):
        assert not engine.GPU_LOCK.locked() and path.is_file()
        events.append("decode")
        return bytes(16000)

    def load(*args, **kwargs):
        assert engine.GPU_LOCK.locked()
        if separator.vocals is not None:
            assert not separator.vocals.parent.exists()
        events.append("load ASR")
        model = MagicMock()
        model.to.return_value = model
        model.transcribe.return_value = ([], None)
        return model

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForMultimodalLM=SimpleNamespace(from_pretrained=load), AutoProcessor=Mock()))
    inputs = Mock()
    inputs.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 1))}
    monkeypatch.setattr(qwen3_local, "_prepare_inputs", lambda *_: inputs)
    monkeypatch.setattr(qwen3_local, "_decode_texts", lambda *_: ["hello"])
    speech = Mock()
    speech.return_value.available = True
    speech.return_value.with_sung.return_value = [(0.0, 1.0)]
    monkeypatch.setattr(moss_pro, "SpeechSpans", speech)
    decoded = Mock(side_effect=decode)
    monkeypatch.setattr(engine, "_decode_audio", decoded)
    run = partial(engine.transcribe, separator.source, language="en", duration=1.0, gpu_tier="auto", device="cuda")
    return SimpleNamespace(engine=engine, run=run, decoded=decoded, speech=speech)


def test_separation_is_optional_and_off_without_any_model_lookup(asr, separator):
    spec = asr.engine.SPEC
    assert spec.features.separate is True
    assert "separator" in spec.environment.optional_models and "separator" not in spec.environment.models
    asr.run()
    asr.run(separate=False)
    separator.runtime.model_dir.assert_not_called()
    separator.infer.assert_not_called()
    assert separator.vocals is None
    assert [call.args[0] for call in asr.decoded.call_args_list] == [separator.source] * 2
    assert separator.report.stage.call_count == 2
    assert all("未开启人声分离" in call.args[1] for call in separator.report.stage.call_args_list)


def test_separator_unloads_and_empties_cuda_before_loading_asr(asr, separator):
    asr.run(separate=True)
    separator.runtime.model_dir.assert_called_once_with("separator")
    separator.infer.assert_called_once()
    asr.decoded.assert_called_once_with(separator.vocals)
    assert separator.events == ["load separator", "meta", "collect", "empty_cache", "decode", "load ASR", "empty_cache"]
    assert not separator.vocals.parent.exists()


@pytest.mark.parametrize("asr", [qwen3_local], indirect=True)
@pytest.mark.parametrize("shared", [False, True], ids=["vocal-spans", "shared-spans"])
def test_qwen_detects_speech_before_cleanup_and_preserves_shared_spans(asr, separator, shared):
    speech = Mock(source=separator.source, available=True) if shared else asr.speech.return_value

    def detect(duration):
        assert separator.vocals.is_file()
        if shared:
            assert speech.source == separator.source
        else:
            asr.speech.assert_called_once_with(separator.vocals)
        return [(0.0, duration)]

    speech.with_sung.side_effect = detect
    asr.run(separate=True, speech=speech if shared else None)
    asr.decoded.assert_called_once_with(separator.vocals)
    speech.with_sung.assert_called_once_with(1.0)
    if shared:
        asr.speech.assert_not_called()
    assert not separator.vocals.parent.exists()


def test_vocal_directory_is_removed_even_when_asr_decode_raises(asr, separator):
    asr.decoded.side_effect = ValueError("decode failed")
    with pytest.raises(ValueError, match="decode failed"):
        asr.run(separate=True)
    asr.decoded.assert_called_once_with(separator.vocals)
    assert not separator.vocals.parent.exists()
    assert "load ASR" not in separator.events


@pytest.mark.parametrize("failure,reason", [
    ("checkpoint", "未找到"), ("yaml", "未找到"), ("dependency", "依赖不完整"),
    ("inference", "RuntimeError"), ("exit", "SystemExit"),
])
def test_separator_failure_falls_back_to_original_audio(asr, separator, monkeypatch, failure, reason):
    if failure == "checkpoint":
        separator.checkpoint.unlink()
    elif failure == "yaml":
        separator.checkpoint.with_suffix(".yaml").unlink()
    elif failure == "dependency":
        monkeypatch.setitem(sys.modules, "audio_separator.separator", None)
    else:
        separator.infer.side_effect = SystemExit(1) if failure == "exit" else RuntimeError("private detail")
    asr.run(separate=True)
    asr.decoded.assert_called_once_with(separator.source)
    assert "load ASR" in separator.events
    if failure in ("inference", "exit"):
        assert separator.events[:4] == ["load separator", "meta", "collect", "empty_cache"]
        assert not separator.vocals.parent.exists()
    else:
        separator.infer.assert_not_called()
    message = separator.report.debug.call_args.args[0]
    assert reason in message and "原音频" in message and "private detail" not in message
    separator.report.stage.assert_any_call("asr", message)


def test_cancelled_separation_releases_resources_without_starting_asr(asr, separator):
    separator.infer.side_effect = EngineCancelled("cancelled")
    with pytest.raises(EngineCancelled):
        asr.run(separate=True)
    asr.decoded.assert_not_called()
    assert separator.events == ["load separator", "meta", "collect", "empty_cache"]
    assert not separator.vocals.parent.exists()


if __name__ == "__main__":
    unittest.main()
