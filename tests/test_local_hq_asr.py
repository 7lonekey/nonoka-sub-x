"""Unit tests for high-precision local GPU ASR engines (Qwen3-ASR 1.7B & Whisper Large-v3)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nonoka_x.transcription import ReadinessContext, engines as transcription_engines, joint
from nonoka_x.transcription.engines import local_models, qwen3_local, whisper_hq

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


if __name__ == "__main__":
    unittest.main()
