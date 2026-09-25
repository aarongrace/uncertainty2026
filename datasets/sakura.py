"""SAKURA: multi-hop reasoning over an audio attribute, in four tracks.

Each source row yields two items: a single-hop question (name the attribute)
and a multi-hop question (reason one step further from it). Options and the
answer letter are embedded in the text, so this module parses them out:

    single_instruction: "... which animal ...? (a) sheep (b) cat (c) rooster (d) crow"
    single_answer:      "(b) cat"

The gender track is binary on both hops; the other three offer four options.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import librosa

from datasets import MCQDataset, MCQItem
from datasets import DATA_DIR

SAKURA_ROOT = DATA_DIR / "SAKURA"
SAKURA_META = SAKURA_ROOT / "sakura-meta.json"


def resolve(track: str, file: str) -> Path:
    """Absolute path for a SAKURA (track, file) pair. Filenames collide across
    tracks, so audio lives in a per-track subdirectory."""
    return SAKURA_ROOT / track / file

TRACKS = ["animal", "gender", "emotion", "language"]
HOPS = ["single", "multi"]

_INSTRUCTION = "Answer with the letter of the best option."

_MARKER = re.compile(r"\(([a-zA-Z])\)\s*")


def _parse_instruction(text: str) -> tuple[str, dict[str, str]]:
    """Split a raw SAKURA instruction into (bare stem, {letter: option_text})."""
    matches = list(_MARKER.finditer(text))
    if not matches:
        raise ValueError(f"No inline options found in instruction: {text!r}")
    stem = text[: matches[0].start()].strip()
    options: dict[str, str] = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        options[m.group(1).upper()] = text[start:end].strip()
    return stem, options


def _parse_answer(text: str) -> tuple[str, str]:
    """Split a raw SAKURA answer like " (a) sad" into ("A", "sad")."""
    text = text.strip()
    m = _MARKER.match(text)
    if not m:
        raise ValueError(f"Unparseable SAKURA answer: {text!r}")
    return m.group(1).upper(), text[m.end():].strip()


class SAKURA(MCQDataset):

    name = "sakura"

    def __init__(self, counterbalanced: bool = True, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        with SAKURA_META.open(encoding="utf-8") as f:
            corpus = json.load(f)

        self._items: list[dict] = []
        for row in corpus:
            for hop in HOPS:
                stem, options = _parse_instruction(row[f"{hop}_instruction"])
                answer, answer_text = _parse_answer(row[f"{hop}_answer"])
                self._items.append({
                    "item_id": f"{row['track']}/{row['file']}/{hop}",
                    "track": row["track"], "file": row["file"], "hop": hop,
                    "attribute_label": row["attribute_label"],
                    "question": stem, "options": options,
                    "answer": answer, "answer_text": answer_text,
                })
        self._source_indices = list(range(len(self._items)))
        self._build_rows(counterbalanced)

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        item = self._items[base]
        return item["options"], item["answer"], frozenset({item["answer"]})

    def _item_key(self, base: int) -> str:
        return self._items[base]["item_id"]

    def question_text(self, idx: int) -> str:
        return self.raw(idx)["question"]

    def result_meta(self, idx: int) -> dict:
        raw = self.raw(idx)
        return {
            "item_id":        raw["item_id"],
            "audio_filename": str(resolve(raw["track"], raw["file"])),
            "track":          raw["track"],
            "hop":            raw["hop"],
            "attribute_label": raw["attribute_label"],
            # Joins this item to its sibling hop on the same clip.
            "audio_group_id": f"{raw['track']}/{raw['file']}",
            "gt_position":    self.gt_position(idx),
        }

    def breakdown_dims(self) -> dict[str, list[str]]:
        return {"track": list(TRACKS), "hop": list(HOPS)}

    def __getitem__(self, idx: int) -> MCQItem:
        raw = self.raw(idx)
        options, answer, accepted = self._display(idx)
        audio_path = resolve(raw["track"], raw["file"])
        options_block = "\n".join(f"{k}) {v}" for k, v in options.items())
        return {
            "item_id":      raw["item_id"],
            "variant_id":   self.variant_id(idx),
            "accepted_labels": accepted,
            "track":        raw["track"],
            "variant":      "base",
            "type":         raw["hop"],
            "audio_input":  librosa.load(str(audio_path),
                                         sr=self.sample_rate, mono=True)[0],
            "audio_path":   str(audio_path),
            "question":     raw["question"],
            "options":      options,
            "answer_choice_rule": "",
            "text_input":   f"{raw['question']}\n{options_block}\n{_INSTRUCTION}",
            "ground_truth": answer,
            "answer_text":  raw["answer_text"],
        }

