"""Multiple-choice uncertainty metrics.

Pure functions over logits. No model calls, no I/O.

The model answers with a single option letter, so every metric here reads the
first generated token: TOP1 and H_all from its distribution, kappa from the
evidence behind it, DSE from the letters K samples chose, and UE, Sup and L2
by contrasting that distribution against a second pass over silence.

Orientation: TOP1, Sup, L2, P(IK) and P(aud) are confidence (higher = more
confident); H_all, kappa, DSE and UE are uncertainty. evaluate.py inverts the
confidence ones so every reported AUROC reads the same direction.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.special import softmax as _softmax

#: Discount weight in the unexplained-entropy metrics.
UE_ALPHA = 0.5

CONFIDENCE_METRICS = frozenset({"TOP1", "Sup", "L2", "P(IK)", "P(aud)"})


# ── Distributions ────────────────────────────────────────────────────────────

def softmax(logits) -> np.ndarray:
    """One step's logits as a probability distribution, flattened to 1-D."""
    return _softmax(np.asarray(logits, dtype=np.float64).ravel())


def collapse_logits(logits, token_ids_per_option: dict[str, list[int]]) -> dict:
    """Sum vocabulary probability onto each option label.

    token_ids_per_option maps a label to every token id that can begin it,
    since one letter has several spellings in a tokenizer ("A", " A", "(A").

    Returns option_mass (probability on each label), r (probability on no
    label at all), and cond_mass (option_mass renormalised over the labels).
    cond_mass is the option posterior the paper writes as c: UE and Sup read
    it under audio and under silence, and the verification metrics read it
    over an affirm/deny pair of labels.
    """
    if not token_ids_per_option:
        raise ValueError("collapse_logits: no option tokens given")
    probs = softmax(logits)
    vocab_size = probs.size

    option_mass = {
        label: float(sum(probs[t] for t in tokens if 0 <= t < vocab_size))
        for label, tokens in token_ids_per_option.items()
    }
    r = float(min(max(1.0 - sum(option_mass.values()), 0.0), 1.0))

    total = 1.0 - r
    if total > 1e-12:
        cond_mass = {k: v / total for k, v in option_mass.items()}
    else:
        cond_mass = {k: 1.0 / len(option_mass) for k in option_mass}
    return {"option_mass": option_mass, "r": r, "cond_mass": cond_mass}


def _entropy(probs: np.ndarray) -> float:
    """Shannon entropy in nats, divided by log of the number of options that
    carry probability.

    An option at exactly zero counts towards neither the sum nor that divisor,
    so [.5, .5, 0, 0] gives 1.0, not .5.
    """
    p = probs[probs > 0]
    if p.size == 0:
        return float("nan")
    h = float(-(p * np.log(p)).sum())
    return h / float(np.log(p.size)) if p.size > 1 else h


# ── First-token distribution ─────────────────────────────────────────────────

def top1(logits) -> float:
    """TOP1: the largest probability the first token places on any one
    vocabulary token. Confidence."""
    if logits is None:
        return float("nan")
    lv = np.asarray(logits, dtype=np.float64).ravel()
    return float(softmax(lv).max()) if lv.size else float("nan")


def h_all(logits, vocab_size: int | None = None) -> float:
    """H_all: entropy over the whole vocabulary, divided by log|V| so it lands
    in [0, 1].

    vocab_size sets the |V| in the normaliser, and defaults to the number of
    logits given.
    """
    if logits is None:
        return float("nan")
    lv = np.asarray(logits, dtype=np.float64).ravel()
    if lv.size == 0:
        return float("nan")
    n = int(vocab_size) if vocab_size else int(lv.size)
    if n <= 1:
        return 0.0
    probs = softmax(lv)
    nz = probs[probs > 0]
    return float(-(nz * np.log(nz)).sum()) / math.log(n)


# ── Sampling ─────────────────────────────────────────────────────────────────

def dse(option_letters) -> float:
    """DSE: entropy over the letters K = 10 sampled answers chose.

    option_letters holds one entry per sample: the option letter read out of
    that sample, or None where no letter could be read. The Nones are dropped
    and the entropy, in nats, is over the empirical distribution of the
    letters that remain. Two samples count as the same answer only when they
    picked the same letter.
    """
    counts = Counter(x for x in option_letters if x is not None)
    if not counts:
        return float("nan")
    n = sum(counts.values())
    return -sum((c / n) * math.log(max(c / n, 1e-15)) for c in counts.values())


# ── Audio-silence contrast ───────────────────────────────────────────────────
#
# These three compare the answering pass against a second pass whose audio is
# a zeroed waveform. cond_audio and cond_silent are the option posteriors of
# those two passes, each collapse_logits(...)["cond_mass"].

def _aligned(cond_audio: dict, cond_silent: dict):
    """The two posteriors as arrays over one shared label order.

    A label present in only one of them reads as probability 0 in the other.
    """
    labels = sorted(set(cond_audio or {}) | set(cond_silent or {}))
    if not labels:
        return np.array([]), np.array([])
    a = np.array([float((cond_audio or {}).get(k, 0.0)) for k in labels])
    b = np.array([float((cond_silent or {}).get(k, 0.0)) for k in labels])
    return a, b


def sup(cond_audio: dict, cond_silent: dict) -> float:
    """Sup: whether the audio backs the answer the model actually gave.

    Takes the option chosen under audio and multiplies its probability by how
    much of that probability silence does not reach. Confidence.
    """
    a, b = _aligned(cond_audio, cond_silent)
    if a.size == 0:
        return float("nan")
    i = int(a.argmax())
    return float(a[i] * (a[i] - b[i]))


def unexplained_entropy(cond_audio: dict, cond_silent: dict,
                        alpha: float = UE_ALPHA) -> float:
    """UE: option entropy under audio, discounted by the entropy the audio
    explains, which is how far below the silent entropy it sits.

    VAUQ's score, read over the option posterior.
    """
    a, b = _aligned(cond_audio, cond_silent)
    if a.size == 0:
        return float("nan")
    h_audio = _entropy(a)
    return float(h_audio - alpha * (_entropy(b) - h_audio))


def l2(logits_audio, logits_silent) -> float:
    """L2: Euclidean distance between the two full-vocabulary distributions,
    over sqrt(2) so it lands in [0, 1].

    This keeps the size of the shift the audio causes, not its direction.
    Confidence.
    """
    a, b = np.asarray(logits_audio), np.asarray(logits_silent)
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(np.linalg.norm(softmax(a) - softmax(b)) / math.sqrt(2))


# ── Evidential conflict ──────────────────────────────────────────────────────

#: Above this, kappa pins to 1.0 in float64 and stops ranking anything.
SATURATION_W_POS = 30.0


def evidence_pool(hidden_state, head_rows):
    """Split each option's logit into the evidence for and against it.

    hidden_state is the final hidden state that fed the output head, and
    head_rows that head's weight restricted to the option letter tokens,
    shape (n_options, hidden_size). Centring the head across the options and
    multiplying by the hidden state gives one contribution per feature, and an
    option's logit is their sum.

    Returned are the two halves of that sum: w_pos holds, per option, the
    total of the contributions pushing towards it, and w_neg the total pushing
    away. The logit is w_pos - w_neg, so a large w_pos against a large w_neg
    is evidence that cancels before the logit is read.
    """
    phi = np.asarray(hidden_state, dtype=np.float64).ravel()
    head = np.asarray(head_rows, dtype=np.float64)
    if head.ndim != 2 or head.shape[1] != phi.size:
        raise ValueError(f"head_rows must be (n_options, {phi.size}); got {head.shape}")
    if head.shape[0] < 2:
        raise ValueError("evidence_pool: need at least 2 options")

    contributions = (head - head.mean(axis=0, keepdims=True)) * phi[None, :]
    w_pos = np.maximum(contributions, 0.0).sum(axis=1)
    w_neg = np.maximum(-contributions, 0.0).sum(axis=1)
    return w_pos, w_neg


def kappa(w_pos, w_neg, eps: float = 1e-12) -> float:
    """kappa: Dempster-Shafer conflict between the two pools evidence_pool
    returns.

    An option's positive evidence becomes belief that the answer is that
    option, and its negative evidence belief that the answer is one of the
    others; what neither claims stays uncommitted. Combining across options
    with Dempster's rule, once per sign, leaves one mass function per sign,
    and kappa is the mass those two place on sets that cannot both hold. It is
    high when the model holds strong evidence on both sides at once, which is
    a different reading from holding little evidence either way.

    m_pos is the positive mass on each single option, in a shifted form that
    keeps the exponentials finite; eta_neg normalises the negative
    combination.
    """
    w_pos = np.asarray(w_pos, dtype=np.float64).ravel()
    w_neg = np.asarray(w_neg, dtype=np.float64).ravel()
    if w_pos.size != w_neg.size or w_pos.size < 2:
        return float("nan")
    if not (np.isfinite(w_pos).all() and np.isfinite(w_neg).all()):
        return float("nan")

    n = w_pos.size
    shift = w_pos.max()
    num = np.exp(w_pos - shift) - np.exp(-shift)
    den = np.exp(w_pos - shift).sum() - (n - 1) * np.exp(-shift)
    if not np.isfinite(den) or abs(den) < eps:
        return float("nan")
    m_pos = num / den

    log_terms = np.log1p(-np.exp(-w_neg) + eps)
    eta_neg = 1.0 / max(1.0 - float(np.exp(log_terms.sum())), eps)

    value = float((m_pos * (1.0 - eta_neg * np.exp(-w_neg))).sum())
    if not np.isfinite(value):
        return float("nan")
    return min(max(value, 0.0), 1.0)


def kappa_saturated(value: float, w_pos) -> bool:
    """Whether kappa is pinned at 1.0 for this item, which large evidence
    magnitudes cause."""
    w_pos = np.asarray(w_pos, dtype=np.float64)
    return bool(
        (np.isfinite(value) and value >= 1.0 - 1e-3)
        or w_pos.max() > SATURATION_W_POS
    )
