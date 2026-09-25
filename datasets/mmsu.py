"""MMSU: 5,000 spoken-language understanding and reasoning questions, 47 tasks.

Raw item:

    {
      "id": "accent_identification_<uuid>",
      "task_name": "accent_identification",          # 47 values
      "question": "What accent does the speaker...",
      "choice_a": "Philippines", "choice_b": "Ireland",
      "choice_c": "India", "choice_d": "South Africa",   # c and d may be null
      "answer_gt": "India",                              # choice text
      "category": "Perception" | "Reasoning",
      "sub-category": "Linguistics" | "Paralinguistics",
      "sub-sub-category": "Phonology" | "Semantics" |
                          "Speaker Traits" | "Speaking Style"
    }

Null choices are dropped, so a task with only choice_a/choice_b is binary.
Without answer choices, the 36 task families in OPEN_ENDED_TASKS are kept.

Source: ddwang2000/MMSU, MIT.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa

from datasets import MCQDataset, MCQItem
from datasets import DATA_DIR

MMSU_ROOT = DATA_DIR / "MMSU"


def resolve(item_id: str) -> Path:
    """Absolute path for an MMSU item id."""
    return MMSU_ROOT / "audio" / f"{item_id}.wav"

_DATA = MMSU_ROOT / "mmsu-meta.json"

TASKS = [
    "accent_identification", "age_prediction", "background_scene_recognition",
    "casual_reasoning", "code_switch_question_answering",
    "consonant_vowel_perception", "content_grounding", "continuation_writing",
    "couplet_matching", "deixis_resolution", "dialogue_reasoning",
    "dialogue_turn_counting", "disfluency_detection", "emotion_recognition",
    "emotional_context_reasoning", "gender_prediction",
    "homophone_based_reasoning", "idiom_reasoning", "intent_detection",
    "intonation_based_reasoning", "intonation_perception", "logical_reasoning",
    "long_speech_summarization", "near_homophone_perception",
    "non_verbal_sound_detection", "pause_based_reasoning", "pause_perception",
    "pitch_comparison", "plosive_sound_identification", "polysemy_reasoning",
    "prolonged_sound_perception", "prolonged_sound_reasoning",
    "puns_interpretation", "sarcasm_detection", "speaker_identity_recognition",
    "speech_act_classification", "speech_duration_estimation",
    "speech_stress_perception", "speech_translation", "speed_comparison",
    "stress_based_reasoning", "syllable_perception",
    "syntactic_structure_matching", "synthetic_speech_detection",
    "total_speaker_counting", "vocal_range_comparison", "volume_comparison",
]

OPEN_ENDED_EXCLUDED_TASKS = [
    "casual_reasoning", "consonant_vowel_perception", "continuation_writing",
    "couplet_matching", "emotional_context_reasoning", "gender_prediction",
    "intonation_based_reasoning", "long_speech_summarization",
    "speaker_identity_recognition", "speech_translation",
    "syntactic_structure_matching",
]

#: TASKS minus OPEN_ENDED_EXCLUDED_TASKS -- derived, so the two lists cannot
#: drift apart.
OPEN_ENDED_TASKS = [t for t in TASKS if t not in OPEN_ENDED_EXCLUDED_TASKS]

CATEGORIES = ["Perception", "Reasoning"]
SUB_CATEGORIES = ["Linguistics", "Paralinguistics"]
SUB_SUB_CATEGORIES = ["Phonology", "Semantics", "Speaker Traits", "Speaking Style"]

_CHOICE_COLS = ["choice_a", "choice_b", "choice_c", "choice_d"]
_INSTRUCTION = "Answer with the letter of the best option."


def _filtered_choices(raw: dict) -> list[str]:
    """`[choice_a, ..., choice_d]` with null and blank slots dropped, order
    preserved."""
    return [raw[c] for c in _CHOICE_COLS if raw[c] is not None and raw[c].strip() != ""]


def _options(raw: dict) -> dict[str, str]:
    """{"A": choice_a, "B": choice_b, ...} over the FILTERED choice list."""
    return {chr(65 + i): text for i, text in enumerate(_filtered_choices(raw))}


def _accepted_letters(raw: dict) -> frozenset[str]:
    """Every option letter whose text equals `answer_gt`."""
    choices = _filtered_choices(raw)
    answer = raw["answer_gt"]
    accepted = frozenset(chr(65 + i) for i, text in enumerate(choices) if text == answer)
    if not accepted:
        raise ValueError(
            f"MMSU item {raw.get('id')!r}: answer_gt {answer!r} not found in "
            f"choices {choices!r}."
        )
    return accepted


def _ground_truth_letter(raw: dict) -> str:
    """The first option letter whose text equals `answer_gt`."""
    return min(_accepted_letters(raw))


class MMSU(MCQDataset):

    name = "mmsu"

    def __init__(self, counterbalanced: bool = True, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        with _DATA.open(encoding="utf-8") as f:
            corpus = json.load(f)
        self._source_indices = list(range(len(corpus)))
        self._items: list[dict] = corpus
        self._build_rows(counterbalanced)

    def open_ended_keep(self, idx: int) -> bool:
        return self.raw(idx)["task_name"] in OPEN_ENDED_TASKS

    def question_text(self, idx: int) -> str:
        return self.raw(idx)["question"]

    def result_meta(self, idx: int) -> dict:
        raw = self.raw(idx)
        return {
            "item_id":        raw["id"],
            "audio_filename": str(resolve(raw["id"])),
            "task_name":      raw["task_name"],
            "category":       raw["category"],
            "sub_category":   raw.get("sub-category") or "",
            "sub_sub_category": raw.get("sub-sub-category") or "",
            "linguistics_sub_discipline": raw.get("linguistics_sub_discipline") or "",
            "gt_position":    self.gt_position(idx),
        }

    def breakdown_dims(self) -> dict[str, list[str]]:
        return {
            "category":         list(CATEGORIES),
            "sub_category":     list(SUB_CATEGORIES),
            "sub_sub_category": list(SUB_SUB_CATEGORIES),
        }

    def _base_options(self, base: int) -> tuple[dict, str, frozenset]:
        raw = self._items[base]
        return (_options(raw), _ground_truth_letter(raw), _accepted_letters(raw))

    def _item_key(self, base: int) -> str:
        return str(self._items[base]["id"])

    def __getitem__(self, idx: int) -> MCQItem:
        raw = self.raw(idx)
        options, answer, accepted = self._display(idx)
        audio_path = resolve(raw["id"])
        options_block = "\n".join(f"{k}) {v}" for k, v in options.items())
        return {
            "item_id":      raw["id"],
            "variant_id":   self.variant_id(idx),
            "accepted_labels": accepted,
            "track":        raw["task_name"],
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
            "answer_text":  raw["answer_gt"],
        }

