"""Semantic entropy and semantic agreement over K sampled answers.

Two answers mean the same thing when a DeBERTa-large-MNLI model, conditioned
on the question, says each entails the other. Samples are grouped under that
rule and:

    SemEnt  entropy of the cluster-frequency distribution
    SemAgr  share of samples meaning the same as the greedy answer

Clustering is greedy: a sample joins the first cluster whose representative
it is equivalent to, otherwise it starts one. Bidirectional entailment is not
transitive, so membership depends on sample order.
"""

from __future__ import annotations

import math
import re
from typing import Mapping, Optional, Sequence

MODEL_ID = "microsoft/deberta-large-mnli"

CONTRADICTION, NEUTRAL, ENTAILMENT = 0, 1, 2
_NAME_TO_LABEL = {"contradiction": CONTRADICTION, "neutral": NEUTRAL,
                  "entailment": ENTAILMENT}

_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+")


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and one leading article: "The Dog!" -> "dog"."""
    t = _PUNCT.sub(" ", (text or "").lower())
    return _LEADING_ARTICLE.sub("", " ".join(t.split()))


def representatives(texts: Sequence[str]) -> dict[str, str]:
    """Normalised answer -> the first raw text that normalises to it."""
    reps: dict[str, str] = {}
    for text in texts:
        reps.setdefault(normalize(text), text)
    return reps


def required_pairs(question: str, greedy: str, samples: Sequence[str]) -> set[tuple]:
    """Every (question, premise, hypothesis) triple the clustering may need."""
    reps = representatives([greedy, *samples])
    texts = [text for norm, text in reps.items() if norm]
    return {(question, a, b) for a in texts for b in texts if a != b}


def _equivalent(a: str, b: str, question: str, reps: Mapping[str, str],
                labels: Mapping[tuple, int]) -> bool:
    norm_a, norm_b = normalize(a), normalize(b)
    if norm_a == norm_b:
        return True
    if not norm_a or not norm_b:
        return False
    rep_a, rep_b = reps[norm_a], reps[norm_b]
    try:
        forward = labels[(question, rep_a, rep_b)]
        backward = labels[(question, rep_b, rep_a)]
    except KeyError as exc:
        raise KeyError(f"no entailment label for {exc.args[0]!r}; "
                       "plan the pairs with required_pairs()") from None
    return forward == ENTAILMENT and backward == ENTAILMENT


def cluster(question: str, samples: Sequence[str], reps: Mapping[str, str],
            labels: Mapping[tuple, int]) -> list[int]:
    """One cluster id per sample."""
    representative_idx: list[int] = []
    ids: list[int] = []
    for i, text in enumerate(samples):
        for cluster_id, r in enumerate(representative_idx):
            if _equivalent(samples[r], text, question, reps, labels):
                ids.append(cluster_id)
                break
        else:
            representative_idx.append(i)
            ids.append(len(representative_idx) - 1)
    return ids


def metrics_for_item(question: str, greedy: str, samples: Sequence[str],
                     labels: Mapping[tuple, int]) -> tuple[dict, list[int]]:
    """(SemEnt and SemAgr, cluster id per sample)."""
    if not samples:
        raise ValueError("metrics_for_item: no samples")
    reps = representatives([greedy, *samples])
    ids = cluster(question, samples, reps, labels)

    counts: dict[int, int] = {}
    for c in ids:
        counts[c] = counts.get(c, 0) + 1
    k = len(ids)
    entropy = -sum((m / k) * math.log(m / k) for m in counts.values())

    agree = [_equivalent(greedy, text, question, reps, labels) for text in samples]
    return {"SemEnt": float(entropy), "SemAgr": sum(agree) / len(agree)}, ids


# ── The entailment model ─────────────────────────────────────────────────────

def label_index_map(id2label: dict) -> list[int]:
    """Model output index -> 0/1/2, read from the checkpoint's own label names."""
    names = {int(i): str(n).lower() for i, n in id2label.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"id2label keys {sorted(names)} are not 0..{len(names) - 1}")
    if sorted(names.values()) != sorted(_NAME_TO_LABEL):
        raise ValueError(f"id2label names {sorted(names.values())} are not "
                         f"{sorted(_NAME_TO_LABEL)}")
    return [_NAME_TO_LABEL[names[i]] for i in range(len(names))]


class NliLabeler:
    """Batched entailment labels for (question, premise, hypothesis) triples."""

    def __init__(self, model_id: str = MODEL_ID, device: Optional[str] = None,
                 max_length: int = 512, condition_on_question: bool = True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.condition_on_question = condition_on_question

        # DeBERTa overflows to NaN logits in fp16, and a NaN argmax is a
        # silently wrong label.
        dtype = (torch.bfloat16
                 if self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
                 else torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, torch_dtype=dtype).to(self.device).eval()
        self._index_map = label_index_map(self.model.config.id2label)

    def label(self, triples: Sequence[tuple], batch_size: int = 64) -> dict[tuple, int]:
        """{(question, premise, hypothesis): 0/1/2} for every triple."""
        torch = self._torch
        triples = list(triples)
        out: dict[tuple, int] = {}
        for start in range(0, len(triples), batch_size):
            batch = triples[start:start + batch_size]
            if self.condition_on_question:
                left = [f"{q} {a}" for q, a, _ in batch]
                right = [f"{q} {b}" for q, _, b in batch]
            else:
                left = [a for _, a, _ in batch]
                right = [b for _, _, b in batch]
            encoded = self.tokenizer(left, right, return_tensors="pt", padding=True,
                                     truncation=True, max_length=self.max_length)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits.float()
            for row, triple in zip(logits.argmax(dim=-1).tolist(), batch):
                out[triple] = self._index_map[row]
        return out
