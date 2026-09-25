"""Argument handling and run directories, shared by both runners."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


def prescan_gpu(argv: list[str]) -> None:
    """Set CUDA_VISIBLE_DEVICES from -g/--gpu.

    torch reads the variable at import time, so this runs before the first
    import that could pull torch in, ahead of argparse.
    """
    for i, arg in enumerate(argv):
        if arg in ("--gpu", "-g"):
            ids, j = [], i + 1
            while j < len(argv) and not argv[j].startswith("-"):
                ids.append(argv[j])
                j += 1
            if ids:
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
            return
        for prefix in ("--gpu=", "-g="):
            if arg.startswith(prefix):
                os.environ["CUDA_VISIBLE_DEVICES"] = arg[len(prefix):]
                return


def run_directory(out: str, dataset: str, model: str, slug: str) -> Path:
    """A fresh directory for this run. Never reuses an existing one."""
    base = Path(out) / dataset / model
    stamp = datetime.now().strftime("%m%d_%H%M")
    run_dir = base / f"{slug}_{stamp}"
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = base / f"{slug}_{stamp}_{n}"
    run_dir.mkdir(parents=True)
    return run_dir


def _git_revision() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).parent, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def write_config(run_dir: Path, config: dict) -> None:
    """Record the settings and library versions behind a run."""
    import platform

    versions = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "librosa"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None

    payload = {
        **config,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": versions,
        "git_revision": _git_revision(),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
