"""Model adapters, and the plumbing every adapter shares.

An adapter answers only model-specific questions: which weights to load, how
to shape a conversation for its chat template, how to turn conversations into
tensors. Everything else here is the same for all of them.

    af3               nvidia/audio-flamingo-3-hf
    phi4              microsoft/Phi-4-multimodal-instruct
    qwen2-audio       Qwen/Qwen2-Audio-7B-Instruct
    qwen2.5-omni-7b   Qwen/Qwen2.5-Omni-7B          (Thinker only)
    qwen2.5-omni-3b   Qwen/Qwen2.5-Omni-3B          (Thinker only)

Importing this module needs no GPU: transformers is imported inside load().
"""

from __future__ import annotations

import contextlib
from typing import Any, Optional

import librosa
import numpy as np

SOURCE_SAMPLE_RATE = 16_000

#: (role, text). The first turn must be "user"; audio attaches there.
Turn = tuple[str, str]

MODEL_NAMES = ("af3", "phi4", "qwen2-audio", "qwen2.5-omni-7b", "qwen2.5-omni-3b")

MODEL_ALIASES = {
    "q3b": "qwen2.5-omni-3b", "q7b": "qwen2.5-omni-7b",
    "q2a": "qwen2-audio", "phi": "phi4", "omni": "qwen2.5-omni-7b",
}


def canonical_model_name(name: str) -> str:
    resolved = MODEL_ALIASES.get(name, name)
    if resolved not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}. Known: {', '.join(MODEL_NAMES)}.")
    return resolved


def release(adapter) -> None:
    """Drop a loaded model and hand its memory back."""
    import gc

    adapter.model = None
    adapter.processor = None
    gc.collect()
    with contextlib.suppress(Exception):
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_adapter(name: str) -> "ModelAdapter":
    """Construct an adapter."""
    name = canonical_model_name(name)
    if name == "af3":
        from models.af3 import AF3Adapter
        return AF3Adapter()
    if name == "phi4":
        from models.phi4 import Phi4Adapter
        return Phi4Adapter()
    if name == "qwen2-audio":
        from models.qwen2_audio import Qwen2AudioAdapter
        return Qwen2AudioAdapter()
    from models.qwen_omni import QwenOmniAdapter
    return QwenOmniAdapter(size=name.rsplit("-", 1)[1])


# ── Audio ────────────────────────────────────────────────────────────────────

def audio_front_end(processor):
    """The processor's audio front end."""
    for attr in ("feature_extractor", "audio_processor"):
        front_end = getattr(processor, attr, None)
        if front_end is not None:
            return front_end
    raise AttributeError(
        f"{type(processor).__name__} has neither .feature_extractor nor "
        ".audio_processor."
    )


def load_waveform(path: str) -> np.ndarray:
    """Read an audio file as mono at 16 kHz."""
    return librosa.load(str(path), sr=SOURCE_SAMPLE_RATE, mono=True)[0]


def resample_for(audio: np.ndarray, processor) -> np.ndarray:
    sr = audio_front_end(processor).sampling_rate
    if sr == SOURCE_SAMPLE_RATE:
        return audio
    return librosa.resample(audio, orig_sr=SOURCE_SAMPLE_RATE, target_sr=sr)


def pad_to_window(audio: np.ndarray, processor) -> np.ndarray:
    """Zero-pad to the feature extractor's fixed window (30 s for Whisper-style)."""
    n = audio_front_end(processor).n_samples
    if audio.shape[-1] >= n:
        return audio
    return np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(0, n - audio.shape[-1])])


def silence_like(audio: np.ndarray) -> np.ndarray:
    """A silent waveform of the same shape, for the contrastive reference pass."""
    return np.zeros_like(audio)


# ── Adapter contract ─────────────────────────────────────────────────────────

def validate_turns(turns: list[Turn]) -> None:
    if not turns:
        raise ValueError("turns must be non-empty")
    if turns[0][0] != "user":
        raise ValueError(f"the first turn must be 'user', got {turns[0][0]!r}")


class ModelAdapter:
    """How to talk to one audio language model."""

    name: str = ""
    model_id: str = ""
    supports_system_turn: bool = False

    def __init__(self) -> None:
        self.model = None
        self.processor = None

    def load(self) -> None:
        raise NotImplementedError

    def prepare_audio(self, raw_audio):
        """Convert a 16 kHz waveform into whatever this processor expects."""
        return resample_for(raw_audio, self.processor)

    def build_conversation(self, turns: list[Turn], audio: Any,
                           system: Optional[str] = None) -> list[dict]:
        raise NotImplementedError

    def build_inputs(self, conversations: list[list[dict]]) -> dict:
        raise NotImplementedError

    def generate_kwargs(self) -> dict:
        return {}

    def compose_system_text(self, preamble: str) -> Optional[str]:
        return preamble if self.supports_system_turn else None

    def output_head(self):
        """The module projecting hidden state to logits, or None."""
        getter = getattr(self.model, "get_output_embeddings", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                return None
        return None

    def vocab_size(self) -> int:
        config = self.model.config
        text_config = getattr(config, "text_config", None)
        if text_config is not None and hasattr(text_config, "vocab_size"):
            return text_config.vocab_size
        return config.vocab_size

    @property
    def tokenizer(self):
        return self.processor.tokenizer


# ── Running the model ────────────────────────────────────────────────────────

def build_conversations(adapter, turns_per_item, audios, system=None) -> list:
    system_text = adapter.compose_system_text(system) if system else None
    return [adapter.build_conversation(t, a, system=system_text)
            for t, a in zip(turns_per_item, audios)]


def stop_token_ids(adapter) -> set[int]:
    """Every id that ends a generation for this adapter.

    An adapter may widen the stop set through generate_kwargs(); metric
    extraction has to use the same one, or a stop token is counted as a
    generated token while disappearing from the decoded text.
    """
    ids = {adapter.tokenizer.eos_token_id, adapter.tokenizer.pad_token_id}

    def add(value):
        if isinstance(value, int):
            ids.add(value)
        elif value:
            ids.update(value)

    # A checkpoint can carry extra stop ids in its generation_config without
    # the adapter naming them.
    config = getattr(adapter.model, "generation_config", None)
    add(getattr(config, "eos_token_id", None))
    add(adapter.generate_kwargs().get("eos_token_id"))
    ids.discard(None)
    return ids


def answer_and_logits(adapter, inputs: dict) -> tuple[list[str], list]:
    """Decode one token per row, and return the logits it was drawn from.

    One call, so the recorded answer and the step-0 metrics always describe
    the same generation. Reads `logits`, not `scores`: a repetition penalty
    warps the latter, and every step-0 metric would then measure the
    processor.
    """
    import torch

    with torch.no_grad():
        output = adapter.model.generate(
            **inputs, max_new_tokens=1, do_sample=False,
            output_logits=True, return_dict_in_generate=True,
            pad_token_id=adapter.tokenizer.pad_token_id,
            **adapter.generate_kwargs(),
        )
    step0 = getattr(output, "logits", None) or output.scores
    n = inputs["input_ids"].shape[0]
    logits = [step0[0][i].float().cpu().numpy() for i in range(n)]

    input_len = inputs["input_ids"].shape[1]
    texts = adapter.processor.batch_decode(
        output.sequences[:, input_len:], skip_special_tokens=True)
    return [t.strip() for t in texts], logits


def first_token_logits(adapter, inputs: dict) -> list:
    """The step-0 logit vector per row."""
    return answer_and_logits(adapter, inputs)[1]


def generate_text(adapter, inputs: dict, max_new_tokens: int,
                  do_sample: bool = False, temperature: float = 1.0) -> list[str]:
    """Generate and decode only the newly produced tokens."""
    import torch

    input_len = inputs["input_ids"].shape[1]
    kwargs: dict = {
        "max_new_tokens": max_new_tokens, "do_sample": do_sample,
        "pad_token_id": adapter.tokenizer.pad_token_id,
        **adapter.generate_kwargs(),
    }
    if do_sample:
        kwargs["temperature"] = temperature
    with torch.no_grad():
        output_ids = adapter.model.generate(**inputs, **kwargs)
    return adapter.processor.batch_decode(
        output_ids[:, input_len:], skip_special_tokens=True,
    )


def generate_with_step_logits(adapter, inputs: dict, max_new_tokens: int,
                              do_sample: bool = False, temperature: float = 1.0):
    """Generate, and keep every step's full-vocabulary logits.

    Returns one dict per row: {"text", "n_tokens", "step_logits", "token_logprobs"}.
    """
    import torch

    input_len = inputs["input_ids"].shape[1]
    kwargs: dict = {
        "max_new_tokens": max_new_tokens, "do_sample": do_sample,
        "output_logits": True, "return_dict_in_generate": True,
        "pad_token_id": adapter.tokenizer.pad_token_id,
        **adapter.generate_kwargs(),
    }
    if do_sample:
        kwargs["temperature"] = temperature
    with torch.no_grad():
        output = adapter.model.generate(**inputs, **kwargs)

    sequences = output.sequences[:, input_len:]
    steps = output.logits
    eos_ids = stop_token_ids(adapter)

    rows = []
    for i in range(sequences.shape[0]):
        token_ids, step_logits, logprobs = [], [], []
        for t in range(sequences.shape[1]):
            tid = int(sequences[i, t])
            if tid in eos_ids:
                break
            logits = steps[t][i].float()
            token_ids.append(tid)
            step_logits.append(logits.cpu().numpy())
            logprobs.append(float(torch.log_softmax(logits, dim=-1)[tid]))
        text = adapter.processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        rows.append({
            "text": text.strip(),
            "n_tokens": len(token_ids),
            "step_logits": step_logits,
            "token_logprobs": logprobs,
        })
    return rows


@contextlib.contextmanager
def capture_head_features(adapter):
    """Capture the hidden state the output head consumes during the enclosed call.

    Yields a holder whose .value is (batch, hidden) or None when the model
    exposes no head, which simply means kappa is not scored for that model.
    """
    class _Holder:
        value = None

    holder = _Holder()
    try:
        head = adapter.output_head()
    except Exception:
        head = None
    if head is None or not hasattr(head, "register_forward_pre_hook"):
        yield holder
        return

    store: dict = {}

    def _hook(_module, args):
        if args and hasattr(args[0], "detach"):
            store["phi"] = args[0].detach()

    handle = head.register_forward_pre_hook(_hook)
    try:
        yield holder
    finally:
        handle.remove()
        tensor = store.get("phi")
        if tensor is not None:
            holder.value = tensor[:, -1, :].float().cpu().numpy()


def collect_token_ids(tokenizer, surfaces_per_label: dict[str, list[str]]) -> dict:
    """Token ids for each label, keeping only surfaces that encode to one token.

    Byte-level BPE makes this necessary: "A" and " A" are different tokens, and
    which one a model emits depends on the preceding text.
    """
    result = {}
    for label, surfaces in surfaces_per_label.items():
        ids = {tokenizer.encode(s, add_special_tokens=False)[0]
               for s in surfaces
               if len(tokenizer.encode(s, add_special_tokens=False)) == 1}
        result[label] = sorted(ids)
    return result


def sample_answers(adapter, inputs: dict, k: int, temperature: float,
                   max_new_tokens: int, seed: int = 0) -> list[list[str]]:
    """Draw k sampled answers per row. Returns one list of texts per row.

    Seeded per draw, so a rerun produces the same samples. top_k/top_p are
    cleared: a model whose generation_config truncates the distribution would
    otherwise sample from a different one than the others.
    """
    import random

    import torch

    kwargs = dict(adapter.generate_kwargs())
    kwargs["top_k"], kwargs["top_p"] = 0, 1.0
    input_len = inputs["input_ids"].shape[1]
    out: list[list[str]] = [[] for _ in range(inputs["input_ids"].shape[0])]

    for draw in range(k):
        random.seed(seed + draw)
        torch.manual_seed(seed + draw)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + draw)
        with torch.no_grad():
            ids = adapter.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature,
                pad_token_id=adapter.tokenizer.pad_token_id, **kwargs,
            )
        for i, text in enumerate(adapter.processor.batch_decode(
                ids[:, input_len:], skip_special_tokens=True)):
            out[i].append(text.strip())
    return out
