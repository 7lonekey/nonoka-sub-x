#!/usr/bin/env python3
"""Download high-precision local ASR models for Nonoka Sub X.

Supports:
  - `qwen3-asr-1.7b`: Qwen/Qwen3-ASR-1.7B-hf (multilingual SOTA LLM-ASR)
  - `whisper-large-v3`: Systran/faster-whisper-large-v3 (full 32-layer Whisper)

Uses `huggingface_hub` when installed, or falls back to direct Hugging Face
Hub file listing + streaming downloads with stdlib only. Respects `HF_ENDPOINT`,
`HF_TOKEN`, and `HTTPS_PROXY`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

MODELS = {
    "qwen3-asr-1.7b": {
        "repo": "Qwen/Qwen3-ASR-1.7B-hf",
        "description": "Qwen3-ASR 1.7B (native transformers checkpoint, ~3.8 GB)",
    },
    "whisper-large-v3": {
        "repo": "Systran/faster-whisper-large-v3",
        "description": "Full 32-layer faster-whisper-large-v3 (CTranslate2, ~3.1 GB)",
    },
}


def _download_with_hf_hub(repo_id: str, target_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )


def _download_with_stdlib(repo_id: str, target_dir: Path) -> None:
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    token = (os.environ.get("HF_TOKEN") or "").strip()
    headers = {"User-Agent": "nonoka-sub-x"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_url = f"{endpoint}/api/models/{repo_id}"
    with urlopen(Request(api_url, headers=headers), timeout=30) as resp:  # noqa: S310
        info = json.loads(resp.read().decode("utf-8"))
    siblings = [item.get("rfilename") for item in info.get("siblings") or [] if item.get("rfilename")]
    if not siblings:
        raise RuntimeError(f"No files returned for {repo_id}")

    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in siblings:
        if filename.startswith(".") or filename.lower().endswith((".md", ".png", ".jpg")):
            continue
        dest = target_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{endpoint}/{repo_id}/resolve/main/{filename}"
        print(f"  downloading {filename} ...", flush=True)
        partial = dest.with_name(dest.name + ".part")
        with urlopen(Request(url, headers=headers), timeout=300) as resp, open(partial, "wb") as out:  # noqa: S310
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(partial, dest)


def download_model(key: str, root: Path) -> Path:
    spec = MODELS[key]
    repo_id = spec["repo"]
    dest = root / key
    print(f"[{key}] {repo_id} -> {dest}", flush=True)
    try:
        _download_with_hf_hub(repo_id, dest)
    except ImportError:
        _download_with_stdlib(repo_id, dest)
    print(f"[{key}] ready: {dest}", flush=True)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models",
        nargs="*",
        choices=[*MODELS.keys(), "all"],
        default=["qwen3-asr-1.7b"],
        help="Model(s) to download (default: qwen3-asr-1.7b)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path.home() / ".cache" / "nonoka-hq-models",
        help="Destination root directory (default: ~/.cache/nonoka-hq-models)",
    )
    args = parser.parse_args(argv)
    wanted = list(MODELS.keys()) if "all" in args.models else list(dict.fromkeys(args.models))
    for key in wanted:
        download_model(key, args.dir.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
