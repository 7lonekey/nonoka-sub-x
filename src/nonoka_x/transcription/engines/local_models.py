"""Shared local model discovery and voiceprint clustering for high-precision local ASR engines.

Keeps machine-specific paths out of source code by resolving model directories
through explicit environment variables, Nonoka's managed runtime directories,
optional user-configured search roots (`NONOKA_LOCAL_MODEL_DIRS`), and standard
Hugging Face Hub caches (`HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`,
`~/.cache/huggingface/hub`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

#: Semicolon/colon-separated extra directories to search for cached HF snapshots or model folders.
LOCAL_MODEL_DIRS_ENV = "NONOKA_LOCAL_MODEL_DIRS"

#: Cosine similarity threshold in WeSpeaker PLDA space for grouping segments into one speaker.
CLUSTER_COSINE_THETA = 0.78


def _has_required_files(directory: Path, required_files: Sequence[str]) -> bool:
    if not directory.is_dir():
        return False
    return all((directory / name).is_file() for name in required_files)


def _resolve_candidate(path: Path, repo_id: str, required_files: Sequence[str]) -> Path | None:
    """Resolve a direct model directory, an HF repo cache dir, or a parent cache dir."""

    try:
        if not path.is_dir():
            return None
    except OSError:
        return None

    if _has_required_files(path, required_files):
        return path

    # Hugging Face hub repo directory: <root>/models--Org--Repo/snapshots/<rev>/
    snapshots = path / "snapshots"
    if snapshots.is_dir():
        ref_main = path / "refs" / "main"
        preferred: list[Path] = []
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev and Path(rev).name == rev and rev != "..":
                    preferred.append(snapshots / rev)
            except (OSError, UnicodeError):
                pass
        try:
            others = sorted(
                (item for item in snapshots.iterdir() if item.is_dir()),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            others = []
        for candidate in (*preferred, *others):
            if _has_required_files(candidate, required_files):
                return candidate

    # Parent cache directory containing `models--Org--Repo` or `<repo_name>`
    hf_name = "models--" + repo_id.replace("/", "--")
    short_name = repo_id.rsplit("/", 1)[-1]
    for child in (path / hf_name, path / "hub" / hf_name, path / short_name):
        if child != path and child.is_dir():
            resolved = _resolve_candidate(child, repo_id, required_files)
            if resolved is not None:
                return resolved
    return None


def _extra_search_roots() -> list[Path]:
    roots: list[Path] = []
    raw = os.environ.get(LOCAL_MODEL_DIRS_ENV, "").strip()
    if raw:
        for part in raw.split(os.pathsep):
            cleaned = part.strip()
            if cleaned:
                roots.append(Path(cleaned).expanduser())
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        hf_hub = os.environ.get(name, "").strip()
        if hf_hub:
            roots.append(Path(hf_hub).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def resolve_local_model_dir(
    repo_id: str,
    *,
    env_var: str,
    slug: str,
    required_files: Sequence[str],
    runtime: Any | None = None,
    runtime_model_id: str = "",
) -> Path | None:
    """Find a locally available directory for `repo_id`, or `None` when not installed."""

    candidates: list[Path] = []
    direct = os.environ.get(env_var, "").strip()
    if direct:
        candidates.append(Path(direct).expanduser())

    if runtime is not None:
        if runtime_model_id:
            try:
                managed = runtime.model_dir(runtime_model_id)
                if managed is not None:
                    candidates.append(Path(managed))
            except (LookupError, AttributeError):
                pass
        layers = getattr(runtime, "layers", None)
        paths = getattr(layers, "paths", None)
        runtime_root = getattr(paths, "runtime", None) or getattr(paths, "root", None)
        if isinstance(runtime_root, Path):
            candidates.append(runtime_root / "models-hq" / slug)
            candidates.append(runtime_root / "models" / slug)

    for root in _extra_search_roots():
        candidates.extend((root, root / slug))
    # The default destination of scripts/download_hq_asr_models.py.
    candidates.append(Path.home() / ".cache" / "nonoka-hq-models" / slug)

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        resolved = _resolve_candidate(candidate, repo_id, required_files)
        if resolved is not None:
            return resolved
    return None


def cluster_segment_speakers(
    segments: Sequence[Mapping[str, Any]],
    pcm16k: Any,
    embed: Any | None,
    *,
    sr: int = 16000,
    theta: float = CLUSTER_COSINE_THETA,
) -> list[str]:
    """Assign `S01`, `S02`, ... speaker labels to time-ordered segments using PLDA voiceprints.

    When `embed` is `None` (the speaker-embedding model is not installed) or no
    segment is long enough to embed, returns `"S01"` for every segment so
    downstream subtitle generation still completes cleanly.
    """

    count = len(segments)
    if count == 0:
        return []
    if embed is None or pcm16k is None:
        return ["S01"] * count

    import numpy as np

    min_samples = int(0.8 * sr)
    max_samples = int(15.0 * sr)
    embeddings: list[tuple[int, np.ndarray, float]] = []
    total_samples = len(pcm16k)

    for index, seg in enumerate(segments):
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start, float(seg.get("end", start)))
        lo = min(total_samples, int(start * sr))
        hi = min(total_samples, int(end * sr))
        if hi - lo < min_samples:
            continue
        if hi - lo > max_samples:
            mid = (lo + hi) // 2
            lo = max(0, mid - max_samples // 2)
            hi = min(total_samples, lo + max_samples)
        piece = np.asarray(pcm16k[lo:hi], dtype=np.float32)
        frames = max(1, (len(piece) - 1) // 160 + 1)
        mask = np.ones(frames, dtype=np.float32)
        try:
            vec = embed(piece, mask)
        except Exception:  # noqa: BLE001 - degraded segment falls back to nearest neighbor
            continue
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            embeddings.append((index, vec / norm, min(10.0, end - start)))

    if not embeddings:
        return ["S01"] * count

    # Online centroid clustering in time order (greedy, deterministic, O(N * K)).
    centroids: list[np.ndarray] = []
    weights: list[float] = []
    assigned: dict[int, int] = {}

    for index, vec, weight in embeddings:
        best_cluster = -1
        best_sim = theta
        for cid, centroid in enumerate(centroids):
            sim = float(np.dot(vec, centroid))
            if sim >= best_sim:
                best_sim = sim
                best_cluster = cid
        if best_cluster < 0:
            best_cluster = len(centroids)
            centroids.append(vec.copy())
            weights.append(weight)
        else:
            prev_w = weights[best_cluster]
            merged = centroids[best_cluster] * prev_w + vec * weight
            norm = float(np.linalg.norm(merged))
            if norm > 0:
                centroids[best_cluster] = merged / norm
            weights[best_cluster] = prev_w + weight
        assigned[index] = best_cluster

    # Fill unembedded short segments from their closest assigned neighbor in time.
    labels: list[str] = []
    last_cid = 0
    for index in range(count):
        if index in assigned:
            last_cid = assigned[index]
        else:
            # Look ahead slightly if before the first embedded segment
            if index < embeddings[0][0]:
                last_cid = assigned[embeddings[0][0]]
        labels.append(f"S{last_cid + 1:02d}")
    return labels


__all__ = [
    "CLUSTER_COSINE_THETA",
    "LOCAL_MODEL_DIRS_ENV",
    "cluster_segment_speakers",
    "resolve_local_model_dir",
]
