"""Turn per-item scores into the numbers the paper reports.

Every metric is scored by AUROC for error detection: a wrong answer is the
positive class, and the score is oriented so higher means more likely wrong.
.5 is chance. Confidence-shaped metrics are inverted first, so every column
reads the same direction.

Benchmarks that expand one question into several rows (MMAU shows each
question once per answer position) weight each row by 1/rows, so a question
contributes the same total weight however many options it has.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from metrics_mcq import CONFIDENCE_METRICS as _MCQ_CONFIDENCE
from metrics_open_ended import CONFIDENCE_METRICS as _OE_CONFIDENCE

CONFIDENCE_METRICS = _MCQ_CONFIDENCE | _OE_CONFIDENCE


def auroc(scores, is_correct, weights=None) -> float | None:
    """Weighted AUROC with errors as the positive class."""
    n = len(scores)
    if n == 0 or n != len(is_correct):
        return None
    if weights is None:
        weights = [1.0] * n

    labels = [0 if c else 1 for c in is_correct]
    n_pos = sum(w for w, l in zip(weights, labels) if l)
    n_neg = sum(weights) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    triples = sorted(zip(scores, labels, weights), key=lambda x: -x[0])
    area, tp, i = 0.0, 0.0, 0
    while i < len(triples):
        j = i + 1
        while j < len(triples) and triples[j][0] == triples[i][0]:
            j += 1
        group = triples[i:j]
        pos_g = sum(w for _, l, w in group if l)
        neg_g = sum(w for _, l, w in group if not l)
        area += (neg_g / n_neg) * (2 * tp + pos_g) / (2 * n_pos)
        tp += pos_g
        i = j
    return area


def item_weights(item_ids) -> list[float]:
    """1/rows for each row, so every question carries equal total weight."""
    counts = Counter(item_ids)
    return [1.0 / counts[i] for i in item_ids]


def _usable(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def score_rows(rows: list[dict], metric_names) -> dict:
    """Accuracy and one AUROC per metric, over rows carrying `scores` and `correct`."""
    weights = item_weights([r.get("item_id", i) for i, r in enumerate(rows)])
    total = sum(weights)
    n_correct = sum(w for r, w in zip(rows, weights) if r["correct"])

    table = {}
    for name in metric_names:
        kept = [(r["scores"][name], r["correct"], w)
                for r, w in zip(rows, weights)
                if _usable(r.get("scores", {}).get(name))]
        if not kept:
            table[name] = {"auroc": None, "n": 0}
            continue
        values = [-v if name in CONFIDENCE_METRICS else v for v, _, _ in kept]
        table[name] = {
            "auroc": auroc(values, [c for _, c, _ in kept], [w for _, _, w in kept]),
            "n": len(kept),
        }

    return {
        "n_rows": len(rows),
        "n_questions": round(total, 3),
        "accuracy": (n_correct / total) if total else None,
        "metrics": table,
    }


def render(summary: dict, title: str) -> str:
    """The summary as a markdown table."""
    accuracy = summary["accuracy"]
    lines = [
        f"# {title}",
        "",
        f"Accuracy: **{'--' if accuracy is None else f'{accuracy * 100:.1f}%'}**  "
        f"({summary['n_rows']} rows, {summary['n_questions']:g} questions)",
        "",
        "AUROC for error detection; .5 is chance, higher is better.",
        "",
        "| Metric | AUROC | n |",
        "|---|---:|---:|",
    ]
    for name, entry in summary["metrics"].items():
        value = entry["auroc"]
        lines.append(f"| {name} | {'--' if value is None else f'{value:.3f}'} | {entry['n']} |")
    return "\n".join(lines) + "\n"


def write(summary: dict, run_dir: Path, title: str) -> None:
    """Write summary.json and summary.md into a run directory."""
    run_dir = Path(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(render(summary, title), encoding="utf-8")
