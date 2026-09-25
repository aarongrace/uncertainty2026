"""MMAU test-mini: 1,000 audio reasoning questions over sound, music and speech.

Raw item:

    {
      "id": "<uuid>",
      "audio_id": "./test-mini-audios/<uuid>.wav",
      "question": "...",
      "choices": ["Man", "Woman", "Child", "Robot"],       # 2, 4, 5 or 8
      "answer": "Man",                                     # choice text
      "task": "sound" | "music" | "speech",
      "category": "Reasoning" | "Information Extraction",  # sometimes a list
      "sub-category": "...",
      "difficulty": "easy" | "medium" | "hard"
    }

Choices are shown as lettered options and the ground-truth letter comes from
the answer text's position.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa

from datasets import DATA_DIR, MCQDataset, MCQItem

MMAU_ROOT = DATA_DIR / "MMAU"


def resolve(audio_id: str) -> Path:
    """Absolute path for an MMAU audio_id ("./test-mini-audios/<uuid>.wav")."""
    return MMAU_ROOT / audio_id.removeprefix("./")

_DATA = MMAU_ROOT / "mmau-test-mini.json"

# Ordered category values for analysis breakdowns (see breakdown_dims()).
TASKS        = ["sound", "music", "speech"]
CATEGORIES   = ["Information Extraction", "Reasoning"]
DIFFICULTIES = ["easy", "medium", "hard"]

_INSTRUCTION = "Answer with the letter of the best option."


def _norm(value) -> str:
    """Collapse an occasionally-list-valued field to a single string."""
    if isinstance(value, list):
        return "|".join(str(x) for x in value)
    return value if value is not None else ""


def _options(raw: dict) -> dict[str, str]:
    """{"A": choices[0], "B": choices[1], ...} for this item's choice count."""
    return {chr(65 + i): text for i, text in enumerate(raw["choices"])}


def _accepted_letters(raw: dict) -> frozenset[str]:
    """EVERY option letter whose text equals `answer`."""
    choices = raw["choices"]
    answer = raw["answer"]
    accepted = frozenset(chr(65 + i) for i, text in enumerate(choices) if text == answer)
    if not accepted:
        raise ValueError(
            f"MMAU item {raw.get('id')!r}: answer {answer!r} not found in choices "
            f"{choices!r}."
        )
    return accepted


def _ground_truth_letter(raw: dict) -> str:
    """The FIRST option letter whose text equals `answer` — a deterministic
    DISPLAY letter only. Scoring uses _accepted_letters(), the full set,
    never this one alone.
    """
    return min(_accepted_letters(raw))


class MMAU(MCQDataset):

    name = "mmau"

    def __init__(self, counterbalanced: bool = True, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        with _DATA.open(encoding="utf-8") as f:
            corpus = json.load(f)
        self._source_indices = list(range(len(corpus)))
        self._items: list[dict] = corpus
        self._build_rows(counterbalanced)

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        raw = self._items[base]
        return _options(raw), _ground_truth_letter(raw), _accepted_letters(raw)

    def _item_key(self, base: int) -> str:
        return str(self._items[base]["id"])

    def question_text(self, idx: int) -> str:
        return self.raw(idx)["question"]

    def result_meta(self, idx: int) -> dict:
        raw = self.raw(idx)
        return {
            "item_id":        raw["id"],
            "audio_filename": str(resolve(raw["audio_id"])),
            "task":           raw["task"],
            "category":       _norm(raw.get("category")),
            "sub_category":   _norm(raw.get("sub-category")),
            "difficulty":     raw["difficulty"],
            "gt_position":    self.gt_position(idx),
        }

    def breakdown_dims(self) -> dict[str, list[str]]:
        return {
            "task":       list(TASKS),
            "category":   list(CATEGORIES),
            "difficulty": list(DIFFICULTIES),
        }

    def __getitem__(self, idx: int) -> MCQItem:
        raw = self.raw(idx)
        options, answer, accepted = self._display(idx)
        audio_path = resolve(raw["audio_id"])
        options_block = "\n".join(f"{k}) {v}" for k, v in options.items())
        return {
            "item_id":            raw["id"],
            "variant_id":         self.variant_id(idx),
            "accepted_labels":    accepted,
            "track":              raw["task"],
            "variant":            "base",
            "type":               _norm(raw.get("category")),
            "audio_input":        librosa.load(str(audio_path),
                                               sr=self.sample_rate, mono=True)[0],
            "audio_path":         str(audio_path),
            "question":           raw["question"],
            "options":            options,
            "answer_choice_rule": "",
            "text_input":         f"{raw['question']}\n{options_block}\n{_INSTRUCTION}",
            "ground_truth":       answer,
            "answer_text":        raw["answer"],
        }
