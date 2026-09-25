"""Fetch benchmark audio and metadata.

    python -m datasets.download mmau
    python -m datasets.download all

Writes under UNCERTAINTY_DATA_DIR (see datasets/__init__.py). MMAR, MMSU and
SAKURA are pinned to the revisions behind the paper's runs; MMAU tracks the
repository head.

AQUA-Bench is not downloadable: request the twelve question JSONs from its
authors and put them in <root>/AQUA-Bench/evaluation-data/.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import DATA_DIR  # noqa: E402

REPOS = {
    # MMAU is unpinned: the revision behind the paper's runs was not recorded.
    "mmau":  ("gamma-lab-umd/MMAU-test-mini", None),
    "mmar":  ("BoJack/MMAR", "3bd051123480e80d273ae9e8e9f1653f49010ac7"),
    "mmsu":  ("ddwang2000/MMSU", "548e2283105825bf908a7db5c09c00dbcf42bd4c"),
}

SAKURA_TRACKS = {
    "animal":   ("SLLM-multi-hop/AnimalQA",   "2d688069e631732f2efaff0caa327f2a42a7bc6e"),
    "gender":   ("SLLM-multi-hop/GenderQA",   "480072252c31754a355a38aa83a76a39d0607501"),
    "emotion":  ("SLLM-multi-hop/EmotionQA",  "e22b78d8a8396377aac0bde5d67871a78cc3a3f4"),
    "language": ("SLLM-multi-hop/LanguageQA", "c01798546b81f307deea7c7e262fdb61a310e886"),
}

MMSU_SHARDS = [f"data/train-0000{i}-of-00003.parquet" for i in range(3)]

MMSU_COLUMNS = ["id", "task_name", "question", "choice_a", "choice_b", "choice_c",
                "choice_d", "answer_gt", "category", "sub-category",
                "sub-sub-category", "linguistics_sub_discipline"]

SAKURA_COLUMNS = ["file", "attribute_label", "single_instruction", "single_answer",
                  "multi_instruction", "multi_answer"]


def _snapshot(name: str, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    repo_id, revision = REPOS[name]
    print(f"downloading {repo_id}" + (f"@{revision[:8]}" if revision else ""))
    return Path(snapshot_download(repo_id=repo_id, repo_type="dataset",
                                  revision=revision, allow_patterns=patterns))


def _write_json(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path} ({len(rows)} rows)")


def mmau() -> None:
    """Audio is embedded in the parquet rows; the id lives in other_attributes."""
    import pyarrow.parquet as pq

    root = DATA_DIR / "MMAU"
    snapshot = _snapshot("mmau", ["*.json", "**/*.parquet"])

    meta = root / "mmau-test-mini.json"
    if not meta.exists():
        found = sorted(snapshot.rglob("*test-mini*.json"))
        if not found:
            raise RuntimeError(
                "mmau-test-mini.json is not in the snapshot. Download it from "
                f"https://github.com/Sakshi113/MMAU and save it as {meta}.")
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_bytes(found[0].read_bytes())
        print(f"wrote {meta}")

    wanted = {Path(it["audio_id"]).name
              for it in json.loads(meta.read_text(encoding="utf-8"))}
    audio_dir = root / "test-mini-audios"
    audio_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for shard in sorted(snapshot.rglob("*.parquet")):
        table = pq.read_table(shard, columns=["context", "other_attributes"])
        for row in table.to_pylist():
            try:
                name = json.loads(row["other_attributes"])["id"] + ".wav"
            except (TypeError, ValueError, KeyError):
                continue
            if name in wanted:
                (audio_dir / name).write_bytes(row["context"]["bytes"])
                written += 1
    if written < len(wanted):
        raise RuntimeError(
            f"only {written}/{len(wanted)} MMAU clips were written to {audio_dir}")
    print(f"wrote {written}/{len(wanted)} clips to {audio_dir}")


def mmar() -> None:
    """Metadata and a tarball of audio."""
    root = DATA_DIR / "MMAR"
    snapshot = _snapshot("mmar", ["mmar-audio.tar.gz", "MMAR-meta.json"])

    meta = root / "mmar-meta.json"
    source = snapshot / "MMAR-meta.json"
    if not source.exists():
        raise RuntimeError(f"MMAR-meta.json is not in {snapshot}")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_bytes(source.read_bytes())
    print(f"wrote {meta}")

    tarball = snapshot / "mmar-audio.tar.gz"
    if not tarball.exists():
        raise RuntimeError(f"mmar-audio.tar.gz is not in {snapshot}")
    print(f"extracting {tarball.stat().st_size / 1e9:.1f} GB")
    with tarfile.open(tarball) as archive:
        archive.extractall(root)
    print(f"extracted to {root}")


def mmsu() -> None:
    """Metadata and audio both come from the parquet shards."""
    import pyarrow.parquet as pq

    root = DATA_DIR / "MMSU"
    snapshot = _snapshot("mmsu", ["data/*.parquet"])

    rows = []
    for shard in MMSU_SHARDS:
        rows.extend(pq.read_table(snapshot / shard, columns=MMSU_COLUMNS).to_pylist())
    _write_json(root / "mmsu-meta.json", rows)

    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for shard in MMSU_SHARDS:
        table = pq.read_table(snapshot / shard, columns=["id", "audio"])
        for row in table.to_pylist():
            (audio_dir / f"{row['id']}.wav").write_bytes(row["audio"]["bytes"])
            written += 1
    print(f"wrote {written} clips to {audio_dir}")


def sakura() -> None:
    """Four separate repos. Filenames collide across tracks, so audio is
    written per track."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    root = DATA_DIR / "SAKURA"
    rows = []
    for track, (repo_id, revision) in SAKURA_TRACKS.items():
        print(f"downloading {repo_id}@{revision[:8]}")
        path = hf_hub_download(repo_id=repo_id, repo_type="dataset", revision=revision,
                               filename="data/test-00000-of-00001.parquet")
        table = pq.read_table(path, columns=SAKURA_COLUMNS + ["audio"])
        audio_dir = root / track
        audio_dir.mkdir(parents=True, exist_ok=True)
        for row in table.to_pylist():
            (audio_dir / row["file"]).write_bytes(row.pop("audio")["bytes"])
            row["track"] = track
            rows.append(row)
        print(f"  {track}: {len(table)} clips")
    _write_json(root / "sakura-meta.json", rows)


FETCH = {"mmau": mmau, "mmar": mmar, "mmsu": mmsu, "sakura": sakura}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", nargs="+", choices=sorted(FETCH) + ["all"])
    args = parser.parse_args(argv)

    names = sorted(FETCH) if "all" in args.benchmark else args.benchmark
    print(f"data directory: {DATA_DIR}")
    for name in names:
        print(f"\n===== {name} =====")
        FETCH[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
