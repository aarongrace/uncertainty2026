"""Phi-4-multimodal-instruct.

Runs in its own environment: it loads with trust_remote_code=True against
Transformers 4.48.

The audio kwarg is `audios=`, plural, taking (waveform, sample_rate) tuples.
Left padding is required. There is no chat template, so build_inputs()
renders the special-token string directly.

`<|audio_1|>` is prompt text the processor rewrites into audio_embed_sizes
copies of token 200011; build_inputs() checks that count every batch.

kappa saturates at 1.0 on this model.
"""

from __future__ import annotations

from typing import Any, Optional


from models import (ModelAdapter, Turn, validate_turns, audio_front_end, load_waveform, resample_for)

MODEL_ID = "microsoft/Phi-4-multimodal-instruct"

PHI4_SYSTEM_PROMPT = "You are a careful audio multiple-choice assistant."

PHI4_AUDIO_PLACEHOLDER = "<|audio_1|>"

PHI4_REVISION = "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"

PHI4_AUDIO_SPECIAL_TOKEN_ID = 200011

_DEFAULT_ATTN_IMPLEMENTATION = "sdpa"


class Phi4Adapter(ModelAdapter):
    """Phi-4-multimodal-instruct (remote code)."""

    def __init__(self):
        super().__init__()
        self.name = "phi4"
        self.model_id = MODEL_ID


    def load(self) -> None:
        """Load the model + processor."""
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        print(f"[{self.name}] Loading processor from {self.model_id}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True, revision=PHI4_REVISION,
        )
        # See the module docstring: this checkpoint ships 'right', which would
        # make generate() continue from a pad token on every short sequence in
        # a batch. Set explicitly so a tokenizer revision cannot change it back.
        self.processor.tokenizer.padding_side = "left"

        attn = _DEFAULT_ATTN_IMPLEMENTATION

        print(f"[{self.name}] Loading weights (this may take a while)...", flush=True)
        model_kwargs: dict = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16,
            "trust_remote_code": True,
            "revision": PHI4_REVISION,
        }
        if attn is not None:
            model_kwargs["_attn_implementation"] = attn

        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=FutureWarning,
                message=r"Please specify CheckpointImpl\.NO_REENTRANT.*",
            )
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, **model_kwargs,
                )
            except TypeError:
                # A transformers/remote-code revision that wants the public
                # spelling instead. Retried rather than guessed at, and only
                # for this one kwarg, so a genuine TypeError still surfaces.
                if "_attn_implementation" not in model_kwargs:
                    raise
                model_kwargs["attn_implementation"] = model_kwargs.pop(
                    "_attn_implementation",
                )
                print(f"[{self.name}] retrying load with attn_implementation="
                      f"{model_kwargs['attn_implementation']!r}", flush=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, **model_kwargs,
                )
        self.model.eval()

        # Read the setting back: a silently ignored request is otherwise
        # invisible until the first batch.
        if attn is not None:
            effective = getattr(self.model.config, "_attn_implementation", None)
            print(f"[{self.name}] config._attn_implementation={effective!r} "
                  f"(requested {attn!r})", flush=True)
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            self.model.generation_config.pad_token_id = pad_id

        n_params = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(
            f"[{self.name}] Model ready — {n_params:.1f}B params on "
            f"{self.model.device}.",
            flush=True,
        )


    def prepare_audio(self, raw_audio):
        """Resample only — NO pad_to_window()."""
        return resample_for(raw_audio, self.processor)

    def load_audio(self, audio_filename: str):
        return self.prepare_audio(load_waveform(audio_filename))


    supports_system_turn = True

    def build_conversation(self, turns: list[Turn], audio: Any,
                           system: Optional[str] = None) -> list[dict]:
        """The same block structure the other adapters produce."""
        validate_turns(turns)

        conversation: list[dict] = [
            {"role": "system", "content": system or PHI4_SYSTEM_PROMPT},
        ]
        for i, (role, text) in enumerate(turns):
            content: list[dict] = []
            if i == 0 and audio is not None:
                # The waveform rides on the block, exactly as the other adapters
                # do; build_inputs() reads it back off the same key.
                content.append({
                    "type": "audio",
                    "audio_url": "in-memory://clip.wav",
                    "audio": audio,
                })
            content.append({"type": "text", "text": text})
            conversation.append({"role": role, "content": content})
        return conversation

    def render_prompt(self, conversation: list[dict]) -> str:
        """One conversation -> Phi's documented special-token string."""
        pieces: list[str] = []
        for turn in conversation:
            role, content = turn["role"], turn["content"]
            if role == "system":
                pieces.append(f"<|system|>{content}<|end|>")
                continue
            has_audio = isinstance(content, list) and any(
                b.get("type") == "audio" for b in content
            )
            text = "".join(
                b.get("text", "") for b in content if b.get("type") == "text"
            ) if isinstance(content, list) else str(content)
            if role == "user":
                prefix = PHI4_AUDIO_PLACEHOLDER if has_audio else ""
                pieces.append(f"<|user|>{prefix}{text}<|end|>")
            elif role == "assistant":
                pieces.append(f"<|assistant|>{text}<|end|>")
            else:
                raise ValueError(f"unsupported role {role!r}")
        pieces.append("<|assistant|>")
        return "".join(pieces)

    def build_inputs(self, conversations: list[list[dict]]) -> dict:
        """Render each conversation, then hand the batch to the processor."""
        prompts = [self.render_prompt(c) for c in conversations]

        audios = [
            block["audio"]
            for conversation in conversations
            for turn in conversation
            if isinstance(turn.get("content"), list)
            for block in turn["content"]
            if block.get("type") == "audio"
        ]

        processor_kwargs: dict = {
            "text": prompts, "return_tensors": "pt", "padding": True,
        }
        if len(audios) == len(conversations):
            sr = audio_front_end(self.processor).sampling_rate
            processor_kwargs["audios"] = [(a, sr) for a in audios]
        elif len(audios) != 0:
            raise RuntimeError(
                f"build_inputs: {len(conversations)} conversations carry "
                f"{len(audios)} audio blocks — this processor requires either "
                "exactly one per conversation, or a genuinely uniform "
                "all-None-audio batch (0 total). A partial/mixed batch is not "
                "supported."
            )

        inputs = self.processor(**processor_kwargs)
        inputs = {
            k: (v.to(self.model.device) if hasattr(v, "to") else v)
            for k, v in dict(inputs).items()
        }

        if audios and "input_audio_embeds" not in inputs:
            raise RuntimeError(
                "build_inputs: the processor returned no 'input_audio_embeds' "
                "for an audio-bearing batch. The audio kwarg is `audios` "
                "(PLURAL) taking (waveform, sample_rate) tuples on this model; "
                "a wrong name is ignored with only a warning and produces a "
                "text-only run whose outputs look normal."
            )
        if audios:
            self._verify_audio_span(inputs)
        return inputs

    @staticmethod
    def _verify_audio_span(inputs: dict) -> None:
        """The projected-audio marker count must equal audio_embed_sizes."""
        ids = inputs.get("input_ids")
        sizes = inputs.get("audio_embed_sizes")
        if ids is None or sizes is None:
            return

        marked = int((ids == PHI4_AUDIO_SPECIAL_TOKEN_ID).sum())
        expected = int(sum(int(s) for s in sizes))
        if marked != expected or marked == 0:
            raise RuntimeError(
                f"build_inputs: the audio span does not verify. input_ids "
                f"carries {marked} position(s) marked "
                f"{PHI4_AUDIO_SPECIAL_TOKEN_ID} (_AUDIO_SPECIAL_TOKEN_ID) but "
                f"the processor reports audio_embed_sizes summing to "
                f"{expected}. Either this checkpoint renumbered the marker, or "
                f"the audio was not spliced where expected. Check the processor's "
                f"audio handling before continuing."
            )


    def generate_kwargs(self) -> dict:
        """Neutralise the checkpoint's sampling defaults."""
        return {"top_k": None, "top_p": None}


    def output_head(self):
        """Supported — the standard accessor, same as every other adapter."""
        return self.model.get_output_embeddings()
