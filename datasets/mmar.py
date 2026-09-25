"""MMAR: 1,000 audio reasoning questions over sound, music, speech and mixes.

Raw item:

    {
      "id": "<clip id + timestamp>",
      "audio_path": "./audio/<id>.wav",
      "question": "...",
      "choices": ["Owl", "Robot", "Rooster", "Parrot"],   # 2 to 6
      "answer": "Parrot",                                 # choice text
      "modality": "sound" | "music" | "speech" | "mix-...",
      "category": "Signal Layer" | "Perception Layer" |
                  "Semantic Layer" | "Cultural Layer",
      "sub-category": "...",
      "language": "en" | "zh" | ... | None
    }

Five items whose recorded answer does not match any single choice are listed
in EXCLUDED_ITEM_IDS and dropped at load, leaving 995.

Source: BoJack/MMAR, CC BY-NC 4.0.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa

from datasets import MCQDataset, MCQItem
from datasets import DATA_DIR

MMAR_ROOT = DATA_DIR / "MMAR"


def resolve(audio_path: str) -> Path:
    """Absolute path for an MMAR audio_path field ("./audio/<clip>.wav")."""
    return MMAR_ROOT / audio_path.removeprefix("./")

_DATA = MMAR_ROOT / "mmar-meta.json"

MODALITIES = [
    "sound", "music", "speech",
    "mix-sound-music", "mix-sound-speech", "mix-music-speech",
    "mix-sound-music-speech",
]
CATEGORIES = ["Signal Layer", "Perception Layer", "Semantic Layer", "Cultural Layer"]

EXCLUDED_ITEM_IDS = frozenset({
    "BV1NtQuYTELJ_00-00-00_00-00-26",   # answer = two choices' text joined by "\n"
    "BV1mifMY4Ebq_00-02-41_00-03-10",   # answer = three choices' text joined by "\n"
    "BV1NX4y1p7Xq_00-33-16_00-33-45",   # answer is a reworded fragment of choice D
    "BV16j411E7Z9_00-00-13_00-00-34",   # answer is a truncated prefix of choice D
    "BV1P4411677K_0-00_0-20",           # answer paraphrases choice A, matches none exactly
})

_INSTRUCTION = "Answer with the letter of the best option."


def _norm(value) -> str:
    """None or a list -> a single string."""
    if isinstance(value, list):
        return "|".join(str(x) for x in value)
    return value if value is not None else ""


def _filtered_choices(raw: dict) -> list[str]:
    """`choices` with blank padding entries dropped, order preserved."""
    return [c for c in raw["choices"] if c.strip() != ""]


def _options(raw: dict) -> dict[str, str]:
    """{"A": choices[0], "B": choices[1], ...} over the FILTERED choice list."""
    return {chr(65 + i): text for i, text in enumerate(_filtered_choices(raw))}


def _accepted_letters(raw: dict) -> frozenset[str]:
    """Every option letter whose text equals `answer`, after stripping."""
    choices = _filtered_choices(raw)
    answer = raw["answer"].strip()
    accepted = frozenset(
        chr(65 + i) for i, text in enumerate(choices) if text.strip() == answer
    )
    if not accepted:
        raise ValueError(
            f"MMAR item {raw.get('id')!r}: answer {raw['answer']!r} not found "
            f"in choices {choices!r} (even after whitespace normalization). "
            "This id should be in EXCLUDED_ITEM_IDS."
        )
    return accepted


def _ground_truth_letter(raw: dict) -> str:
    """The first option letter whose text matches `answer`, a display letter
    only. Scoring uses the full _accepted_letters() set."""
    return min(_accepted_letters(raw))


class MMAR(MCQDataset):

    name = "mmar"

    def __init__(self, counterbalanced: bool = True, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        with _DATA.open(encoding="utf-8") as f:
            corpus = json.load(f)
        self._source_indices = [i for i, raw in enumerate(corpus)
                                if raw["id"] not in EXCLUDED_ITEM_IDS]
        self._items: list[dict] = [corpus[i] for i in self._source_indices]
        self._build_rows(counterbalanced)

    def question_text(self, idx: int) -> str:
        return self.raw(idx)["question"]

    def result_meta(self, idx: int) -> dict:
        raw = self.raw(idx)
        return {
            "item_id":       raw["id"],
            "audio_filename": str(resolve(raw["audio_path"])),
            "modality":      raw["modality"],
            "category":      raw["category"],
            "sub_category":  _norm(raw.get("sub-category")),
            "language":      _norm(raw.get("language")),
            "source":        _norm(raw.get("source")),
            "url":           _norm(raw.get("url")),
            "timestamp":     _norm(raw.get("timestamp")),
            "gt_position":   self.gt_position(idx),
        }

    def breakdown_dims(self) -> dict[str, list[str]]:
        return {
            "modality": list(MODALITIES),
            "category": list(CATEGORIES),
        }

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        raw = self._items[base]
        return (_options(raw), _ground_truth_letter(raw), _accepted_letters(raw))

    def _item_key(self, base: int) -> str:
        return str(self._items[base]["id"])

    def __getitem__(self, idx: int) -> MCQItem:
        raw = self.raw(idx)
        options, answer, accepted = self._display(idx)
        audio_path = resolve(raw["audio_path"])
        options_block = "\n".join(f"{k}) {v}" for k, v in options.items())
        return {
            "item_id":      raw["id"],
            "variant_id":   self.variant_id(idx),
            "accepted_labels": accepted,
            "track":        raw["modality"],
            "variant":      "base",
            "type":         raw["category"],
            "audio_input":  librosa.load(str(audio_path),
                                         sr=self.sample_rate, mono=True)[0],
            "audio_path":   str(audio_path),
            "question":     raw["question"],
            "options":      options,
            "answer_choice_rule": "",
            "text_input":   f"{raw['question']}\n{options_block}\n{_INSTRUCTION}",
            "ground_truth": answer,
            "answer_text":  raw["answer"],
        }

