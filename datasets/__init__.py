"""The five benchmarks, and where their audio lives.

Everything resolves under one directory:

    export UNCERTAINTY_DATA_DIR=/path/to/audio_datasets

Unset, it falls back to the repository's own data/. Expected layout:

    <root>/AQUA-Bench/evaluation-data/*.json   question JSONs
    <root>/ESC-50/audio/                       AQUA-Bench animal track
    <root>/music_instrument_sounds/            AQUA-Bench music track
    <root>/VocalSound/data_44k/                AQUA-Bench vocal track
    <root>/MMAU/mmau-test-mini.json            + test-mini-audios/
    <root>/MMAR/mmar-meta.json                 + audio/
    <root>/MMSU/mmsu-meta.json                 + audio/
    <root>/SAKURA/sakura-meta.json             + <track>/

python -m datasets.download <name> fetches everything but AQUA-Bench.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, TypedDict


def data_dir() -> Path:
    override = os.environ.get("UNCERTAINTY_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / "data"


DATA_DIR = data_dir()

NAMES = ("aqua-bench", "mmau", "mmar", "mmsu", "sakura")

#: Benchmarks whose questions can be asked without the answer choices.
OPEN_ENDED_NAMES = ("aqua-bench", "mmau", "mmar", "mmsu")

#: Fixed option count, or None when it varies per item.
N_OPTIONS = {"aqua-bench": 5, "mmau": None, "mmar": None, "mmsu": None, "sakura": None}


def load(name: str, counterbalanced: bool = True, open_ended: bool = False):
    """Build one benchmark.

    counterbalanced shows each question once per option slot. Open-ended
    prompting shows no options, so one row per question is enough.
    """
    name = {"aqua": "aqua-bench"}.get(name, name)
    if name not in NAMES:
        raise ValueError(f"Unknown benchmark {name!r}. Known: {', '.join(NAMES)}.")
    if open_ended:
        counterbalanced = False

    if name == "aqua-bench":
        from datasets.aqua_bench import AQUABench
        return AQUABench(counterbalanced=counterbalanced)
    if name == "mmau":
        from datasets.mmau import MMAU
        return MMAU(counterbalanced=counterbalanced)
    if name == "mmar":
        from datasets.mmar import MMAR
        return MMAR(counterbalanced=counterbalanced)
    if name == "mmsu":
        from datasets.mmsu import MMSU
        return MMSU(counterbalanced=counterbalanced)
    from datasets.sakura import SAKURA
    return SAKURA(counterbalanced=counterbalanced)


def arrangement(item_id: str, n: int, gt_index: int, position: int) -> list[int]:
    """Choice indices in display order, with the answer shown at `position`.

    Seeded on (item_id, display letter), so the layout is fixed without a
    cache on disk.
    """
    import random

    letters = [chr(65 + i) for i in range(n)]
    gt_letter, slot_letter = letters[gt_index], letters[position]

    non_gt = [x for x in letters if x != gt_letter]
    shuffled = random.Random(f"{item_id}:{slot_letter}").sample(non_gt, len(non_gt))
    other_slots = [x for x in letters if x != slot_letter]

    label_to_orig = {slot_letter: gt_letter, **dict(zip(other_slots, shuffled))}
    return [ord(label_to_orig[letters[slot]]) - 65 for slot in range(n)]


# ── The item schema and the base every benchmark implements ──────────────────

class MCQItem(TypedDict):
    """One multiple-choice audio question."""

    item_id: str
    variant_id: str
    track: str
    variant: str
    type: str
    audio_input: object          # np.ndarray, mono at 16 kHz
    audio_path: str
    question: str
    options: dict[str, str]      # {"A": "Dog", "B": "Cat", ...}
    answer_choice_rule: str      # per-item decision rule, or ""
    text_input: str              # question + options + rule, rendered
    ground_truth: str            # the correct option letter
    answer_text: str
    accepted_labels: list        # every letter whose text equals the answer


class MCQDataset:
    """What a benchmark provides."""

    name: str = ""

    #: True while several rows share one question, so evaluate.py can weight
    #: them 1/rows.
    rows_share_seq_id: bool = False

    #: Item types whose open-ended prompt offers an abstention.
    open_ended_abstention_types: frozenset = frozenset()

    def open_ended_keep(self, idx: int) -> bool:
        """Whether this question still makes sense with no options shown."""
        return True

    def _build_rows(self, counterbalanced: bool) -> None:
        """Expand self._items into display rows, one per option slot."""
        self.counterbalanced = counterbalanced
        self.rows_share_seq_id = counterbalanced
        if counterbalanced:
            self._rows = [(i, p) for i in range(len(self._items))
                          for p in range(len(self._base_options(i)[0]))]
        else:
            self._rows = [(i, None) for i in range(len(self._items))]

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        """This question's options in their original order, its answer letter,
        and every letter counted as correct."""
        raise NotImplementedError

    def _item_key(self, base: int) -> str:
        """The string the option permutation is seeded from."""
        return str(self._source_indices[base])

    def _display(self, idx: int) -> tuple[dict, str, frozenset]:
        """This row's options, its answer letter, and every accepted letter."""
        base, position = self._rows[idx]
        options, answer, accepted = self._base_options(base)
        if position is None:
            return options, answer, accepted

        texts = list(options.values())
        order = arrangement(self._item_key(base), len(texts),
                            ord(answer) - 65, position)
        shown = {chr(65 + slot): texts[c] for slot, c in enumerate(order)}
        answer_text = options[answer]
        return (shown, chr(65 + position),
                frozenset(k for k, v in shown.items() if v == answer_text))

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> MCQItem:
        raise NotImplementedError

    def raw(self, idx: int):
        """The source row behind this display row."""
        return self._items[self._rows[idx][0]]

    def seq_id(self, idx: int) -> int:
        """Row position in the unfiltered corpus, shared by a question's rows."""
        return self._source_indices[self._rows[idx][0]]

    def gt_position(self, idx: int) -> Optional[str]:
        """The slot holding the answer, or None in original option order."""
        position = self._rows[idx][1]
        return None if position is None else chr(65 + position)

    def variant_id(self, idx: int) -> str:
        return f"{self.seq_id(idx)}-{self.gt_position(idx) or 'original'}"

    def question_text(self, idx: int) -> str:
        """The question, without loading audio."""
        return ""

    def result_meta(self, idx: int) -> dict:
        """Fields stamped onto this item's result row."""
        return {}

    def breakdown_dims(self) -> dict:
        """Result-row keys to break accuracy down by, and their value order."""
        return {}

    def option_counts(self) -> frozenset:
        """Every distinct option count here, so the token maps cover them all."""
        return frozenset(len(self._base_options(i)[0])
                         for i in range(len(self._items)))

    def accepted_labels(self, idx: int) -> frozenset:
        """Every option letter counted as correct for this row."""
        return self._display(idx)[2]

    def score(self, idx: int, letter) -> bool:
        return letter is not None and letter in self.accepted_labels(idx)


#: Wordings that assume a visible answer menu, so the question cannot be
#: answered once the options are removed.
OPTION_REFERENCING = re.compile(
    r"which of (the )?following|which one|choose (the|one)|select (the|one)|"
    r"option[s]? (a|b|c|below)|the correct answer (is|choice)|"
    r"from the (choices|options)|provided options|the following options|the given options",
    re.I,
)


def is_option_referencing(question: str) -> bool:
    return bool(OPTION_REFERENCING.search(question or ""))
