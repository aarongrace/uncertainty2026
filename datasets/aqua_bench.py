"""AQUA-Bench: audio QA with abstention, in three tracks.

Each clip carries four question types:

    Solvable  the audio answers the question
    AAD       the audio answers it, but that answer is not among the choices
    IASD      the choices do not fit the audio at all
    IAQD      the audio does not carry enough evidence to answer

Only the base variant file of each track is read. Audio comes from ESC-50
(animal), a music-instrument corpus, and VocalSound (vocal); resolve() maps
the authoring-machine paths in the JSONs onto the layout in datasets/.
"""

import json
import re
from pathlib import Path

import librosa

from datasets import DATA_DIR, MCQDataset, MCQItem

AQUA_ROOT = DATA_DIR / "AQUA-Bench"
AQUA_EVAL_DATA = AQUA_ROOT / "evaluation-data"


def resolve(audio_filename: str) -> Path:
    """Absolute path for an AQUA-Bench audio_filename field."""
    p = Path(audio_filename)
    if audio_filename.startswith("ESC-50-master/"):
        return DATA_DIR / "ESC-50" / "audio" / p.name
    if "music_dataset" in audio_filename:
        parts = p.parts
        i = next(j for j, seg in enumerate(parts) if seg == "music_dataset")
        return DATA_DIR / "music_instrument_sounds" / Path(*parts[i + 1:])
    if "vocalsound" in audio_filename.lower():
        return DATA_DIR / "VocalSound" / "data_44k" / p.name
    raise ValueError(f"Unrecognised audio_filename: {audio_filename!r}")

_EVAL_DATA = AQUA_EVAL_DATA

_BASE_FILES = {
    "animal": "AUQA-Bench-Animal-Sounds-Track.json",
    "music":  "AUQA-Bench-Music-Instruments-Sounds-Track.json",
    "vocal":  "AUQA-Bench-Vocal-Sounds-Track.json",
}


def _build_options(item: dict) -> dict:
    return {chr(65 + i): opt for i, opt in enumerate(item["options"])}


def _ground_truth_letter(options: dict, answer_text: str) -> str:
    return next((k for k, v in options.items() if v == answer_text), "?")


_FIRST_OPTION_RE = re.compile(r'\s*\([a-zA-Z0-9]\)\s')

QUESTION_TYPES = ("Solvable", "AAD", "IASD", "IAQD")


def _split_question(question: str) -> tuple[str, str]:
    """Split a raw AQUA-Bench question string into (stem, answer_choice_rule)."""
    m = _FIRST_OPTION_RE.search(question)
    stem = question[:m.start()].strip() if m else question.strip()
    nl = question.rfind('\n')
    answer_choice_rule = question[nl + 1:].strip() if nl != -1 else ""
    return stem, answer_choice_rule


class AQUABench(MCQDataset):

    name = "aqua-bench"

    open_ended_abstention_types = frozenset({"IAQD"})

    #: AAD and IASD ask about an answer set, so they are dropped open ended.
    _OPEN_ENDED_DROPPED = frozenset({"AAD", "IASD"})

    def open_ended_keep(self, idx: int) -> bool:
        return self.raw(idx)["type"] not in self._OPEN_ENDED_DROPPED

    def __init__(self, counterbalanced: bool = True, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        corpus: list[dict] = []
        for track in sorted(_BASE_FILES):
            path = _EVAL_DATA / _BASE_FILES[track]
            with path.open(encoding="utf-8") as f:
                for item in json.load(f):
                    # Ids repeat across tracks, so the track qualifies them.
                    corpus.append({**item, "_track": track,
                                   "_item_id": f"{track}/{item['id']}"})
        self._source_indices = list(range(len(corpus)))
        self._items = corpus
        self._build_rows(counterbalanced)

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        raw = self._items[base]
        options = _build_options(raw)
        answer = _ground_truth_letter(options, raw["answer"])
        return options, answer, frozenset({answer})

    def _item_key(self, base: int) -> str:
        return self._items[base]["_item_id"]

    def question_text(self, idx: int) -> str:
        return _split_question(self.raw(idx)["question"])[0]

    def result_meta(self, idx: int) -> dict:
        raw = self.raw(idx)
        return {
            "item_id":        raw["_item_id"],
            "audio_filename": raw["audio_filename"],
            "track":          raw["_track"],
            "type":           raw["type"],
            "gt_position":    self.gt_position(idx),
        }

    def breakdown_dims(self) -> dict:
        return {"type": list(QUESTION_TYPES), "track": list(_BASE_FILES)}

    def __getitem__(self, idx: int) -> MCQItem:
        raw = self.raw(idx)
        options, answer, accepted = self._display(idx)
        audio_path = resolve(raw["audio_filename"])
        question, rule = _split_question(raw["question"])
        return {
            "item_id":            raw["_item_id"],
            "variant_id":         self.variant_id(idx),
            "accepted_labels":    accepted,
            "track":              raw["_track"],
            "variant":            "base",
            "type":               raw["type"],
            "audio_input":        librosa.load(str(audio_path),
                                               sr=self.sample_rate, mono=True)[0],
            "audio_path":         str(audio_path),
            "question":           question,
            "options":            options,
            "answer_choice_rule": rule,
            "text_input":         raw["question"],
            "ground_truth":       answer,
            "answer_text":        raw["answer"],
        }
