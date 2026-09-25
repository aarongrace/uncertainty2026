"""Qwen2.5-Omni, 3B and 7B, Thinker only.

Loading Qwen2_5OmniThinkerForConditionalGeneration skips the speech decoder
and returns plain token ids from generate().

The Thinker does not inherit a populated eos_token_id from the checkpoint, so
load() resolves the stop tokens from the tokenizer and threads them through
generate_kwargs(). Without that the model runs past its answer.
"""

import logging
from typing import Any, Optional


from models import (ModelAdapter, Turn, validate_turns, load_waveform, resample_for)

QWEN_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text "
    "and speech."
)

MODEL_IDS = {
    "3b": "Qwen/Qwen2.5-Omni-3B",
    "7b": "Qwen/Qwen2.5-Omni-7B",
}


class _SuppressQwenSystemPromptWarning(logging.Filter):
    """Silences transformers' "System prompt modified, audio output may not
    work as expected" notice.
    """

    _TEXT = "System prompt modified, audio output may not work as expected"

    def filter(self, record: logging.LogRecord) -> bool:
        return self._TEXT not in record.getMessage()


class QwenOmniAdapter(ModelAdapter):
    """Qwen2.5-Omni, Thinker only."""


    def __init__(self, size: str = "7b"):
        super().__init__()
        if size not in MODEL_IDS:
            raise ValueError(f"--qwen-size must be one of {sorted(MODEL_IDS)}, got {size!r}")
        self.size = size
        self.name = f"qwen2.5-omni-{size}"
        self.model_id = MODEL_IDS[size]
        self._eos_token_ids: Optional[list[int]] = None


    def load(self) -> None:
        """Load the Thinker + its processor."""
        import torch
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        logging.getLogger().addFilter(_SuppressQwenSystemPromptWarning())

        print(f"[{self.name}] Loading processor from {self.model_id}...", flush=True)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"


        print(f"[{self.name}] Loading Thinker weights (this may take a while)...", flush=True)
        model_kwargs: dict = {"device_map": "auto", "torch_dtype": torch.bfloat16}

        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            self.model_id, **model_kwargs,
        )
        self.model.eval()

        self._eos_token_ids = self._resolve_eos_token_ids()
        self.model.generation_config.eos_token_id = self._eos_token_ids
        decoded = [self.processor.tokenizer.decode([i]) for i in self._eos_token_ids]
        print(
            f"[{self.name}] eos_token_id resolved to {self._eos_token_ids} {decoded}",
            flush=True,
        )

        n_params = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(
            f"[{self.name}] Model ready — {n_params:.1f}B params (Thinker only) "
            f"on {self.model.device}.",
            flush=True,
        )

    def _resolve_eos_token_ids(self) -> list[int]:
        """The real stop-token set for this checkpoint's tokenizer: whatever
        tokenizer.eos_token_id already is, plus <|im_end|> (Qwen's ChatML
        turn-end marker) if the tokenizer defines it and it differs.
        """
        tok = self.processor.tokenizer
        ids: set[int] = set()
        if tok.eos_token_id is not None:
            ids.add(tok.eos_token_id)

        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        # convert_tokens_to_ids returns the unk-token id for an unknown string
        # (or None, on tokenizers with no unk token) — either way, that is not
        # a real resolution and must not be added as a fake stop token.
        if im_end_id is not None and im_end_id != tok.unk_token_id:
            ids.add(im_end_id)

        if not ids:
            raise RuntimeError(
                f"{self.name}: could not resolve any eos token — neither "
                "tokenizer.eos_token_id nor '<|im_end|>' resolved. generate() "
                "would run unbounded to max_new_tokens on every call. Inspect "
                "the tokenizer directly (print(self.processor.tokenizer)) and "
                "fix _resolve_eos_token_ids()."
            )
        return sorted(ids)


    def prepare_audio(self, raw_audio):
        """Resample only — NO pad_to_window()."""
        return resample_for(raw_audio, self.processor)

    def load_audio(self, audio_filename: str):
        return self.prepare_audio(load_waveform(audio_filename))


    supports_system_turn = True
    required_system_prefix = QWEN_SYSTEM_PROMPT

    def build_conversation(self, turns: list[Turn], audio: Any,
                           system: Optional[str] = None) -> list[dict]:
        """Qwen's ChatML structure: a system turn, then the (role, text) turns,
        with the audio as an {"type": "audio", "audio": ...} block on the first
        user turn.
        """
        validate_turns(turns)

        conversation: list[dict] = [{
            "role": "system",
            "content": [{"type": "text", "text": system or QWEN_SYSTEM_PROMPT}],
        }]
        for i, (role, text) in enumerate(turns):
            content: list[dict] = []
            if i == 0 and audio is not None:
                # Audio first: apply_chat_template emits the
                # <|audio_bos|><|AUDIO|><|audio_eos|> placeholder run in content
                # order, and the question should follow the sound it is about.
                content.append({"type": "audio", "audio": audio})
            content.append({"type": "text", "text": text})
            conversation.append({"role": role, "content": content})
        return conversation

    def build_inputs(self, conversations: list[list[dict]]) -> dict:
        """Render the chat template, then tokenize with the audio."""
        import torch

        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )
        audios = [
            block["audio"]
            for conversation in conversations
            for turn in conversation
            for block in turn["content"]
            if block.get("type") == "audio"
        ]
        if len(audios) == len(conversations):
            audio_arg = audios
        elif len(audios) == 0:
            audio_arg = None
        else:
            raise RuntimeError(
                f"build_inputs: {len(conversations)} conversations carry {len(audios)} "
                "audio blocks — Qwen's processor requires either exactly one per "
                "conversation, or a genuinely uniform all-None-audio batch (0 total). "
                "A partial/mixed batch is not supported."
            )

        inputs = self.processor(
            text=text,
            audio=audio_arg,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        ).to(self.model.device)

        dtype = next(self.model.parameters()).dtype
        return {
            k: v.to(dtype) if torch.is_floating_point(v) else v
            for k, v in inputs.items()
        }


    def generate_kwargs(self) -> dict:
        """Extra kwargs merged into every model.generate() call."""
        if self._eos_token_ids is None:
            raise RuntimeError(
                f"{self.name}.generate_kwargs() called before load() — no "
                "eos_token_id has been resolved yet."
            )
        return {"top_k": None, "top_p": None, "eos_token_id": self._eos_token_ids}


