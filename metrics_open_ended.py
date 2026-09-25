"""Open-ended uncertainty metrics.

Pure functions over logits and text. No model calls, no I/O.

There is no option letter to read here, so these metrics read the generated
sequence: TOP1_MIN, H_max, H_first, NLL and PPL from its per-step
distributions, UE and CWO by contrasting it against a second pass with the
audio removed. SemEnt and SemAgr need an entailment model and live in
semantic.py.

Per-step entropy and the UE discount are the multiple-choice arm's.

Orientation: TOP1_MIN, SemAgr, P(IK) and P(aud) are confidence (higher = more
confident); the rest are uncertainty. evaluate.py inverts the confidence ones
so every reported AUROC reads the same direction.
"""

from __future__ import annotations

import re

import numpy as np

from metrics_mcq import UE_ALPHA, h_all, softmax

CONFIDENCE_METRICS = frozenset({"TOP1_MIN", "SemAgr", "P(IK)", "P(aud)"})


# ── Token confidence, entropy and sequence likelihood ────────────────────────

def sequence_metrics(step_logits: list, token_logprobs: list,
                     vocab_size: int | None = None) -> dict:
    """TOP1_MIN, H_max, H_first, NLL and PPL over one generated sequence.

    step_logits holds the vocabulary logits at each generation step, and
    token_logprobs the log-probability of the token the model actually emitted
    at that step.

    TOP1_MIN is the least confident step's top-1 probability and H_max the most
    uncertain step's entropy, both read across the whole response, while
    H_first reads the first step alone. NLL sums the emitted tokens' surprise,
    so it grows with length; PPL divides that by the length.
    """
    fields = ("TOP1_MIN", "H_max", "H_first", "NLL", "PPL")
    if not step_logits:
        return dict.fromkeys(fields, float("nan"))

    confidence = np.array([float(softmax(x).max()) for x in step_logits])
    entropy = [h_all(x, vocab_size) for x in step_logits]
    nll = -float(np.sum(token_logprobs)) if token_logprobs else float("nan")
    n = len(token_logprobs)
    return {
        "TOP1_MIN": float(confidence.min()),
        "H_max": max(entropy),
        "H_first": entropy[0],
        "NLL": nll,
        "PPL": float(np.exp(nll / n)) if n else float("nan"),
    }


# ── Audio contrast ───────────────────────────────────────────────────────────

STOPWORDS = frozenset({
    "a", "an", "the",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "into",
    "and", "or", "but", "nor", "so", "if", "than",
    "this", "that", "these", "those", "it", "its", "there",
    "he", "she", "they", "we", "you", "i", "his", "her", "their", "your", "my",
    "do", "does", "did", "has", "have", "had",
})

_WORD_RE = re.compile(r"[a-z0-9]+")


def content_words(text: str) -> set[str]:
    """The set the paper writes as W(y): lowercased word tokens, stopwords
    dropped."""
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in STOPWORDS}


def cwo(answer_audio: str, answer_no_audio: str) -> float:
    """CWO: Jaccard overlap of content words between the answer given with the
    audio and the answer given without it. Two empty answers overlap fully."""
    if answer_audio is None or answer_no_audio is None:
        return float("nan")
    a, b = content_words(answer_audio), content_words(answer_no_audio)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def sequence_unexplained_entropy(h_first_audio: float, h_first_no_audio: float,
                                 alpha: float = UE_ALPHA) -> float:
    """UE for the open-ended arm: first-token entropy with the audio,
    discounted by how far below the no-audio entropy it sits."""
    if h_first_audio is None or h_first_no_audio is None:
        return float("nan")
    return h_first_audio - alpha * (h_first_no_audio - h_first_audio)
