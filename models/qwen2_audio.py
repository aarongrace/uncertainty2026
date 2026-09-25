"""Qwen2-Audio-7B-Instruct.

The audio kwarg is `audio=`, singular. Passing `audios=` is ignored with a
warning and produces no input_features, so the model answers from the prompt
text alone.

generate_kwargs() clears top_k/top_p: the shipped generation_config is
do_sample=True with top_p=.5 and top_k=20, which would truncate the
distribution DSE samples from. repetition_penalty is left alone; step-0
metrics read `logits`, not `scores`.
"""

from __future__ import annotations

from typing import Any, Optional


from models import (ModelAdapter, Turn, validate_turns, load_waveform, resample_for)

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

QWEN2_AUDIO_SYSTEM_PROMPT = "You are a careful audio question-answering assistant."


class Qwen2AudioAdapter(ModelAdapter):
    """Qwen2-Audio-7B-Instruct."""


    def __init__(self):
        super().__init__()
        self.name = "qwen2-audio"
        self.model_id = MODEL_ID


    def load(self) -> None:
        """Load the model + processor."""
        import torch
        from transformers import Qwen2AudioForConditionalGeneration, Qwen2AudioProcessor

        print(f"[{self.name}] Loading processor from {self.model_id}...", flush=True)
        self.processor = Qwen2AudioProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"


        print(f"[{self.name}] Loading weights (this may take a while)...", flush=True)
        model_kwargs: dict = {"device_map": "auto", "torch_dtype": torch.bfloat16}

        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.model_id, **model_kwargs,
        )
        self.model.eval()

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
        """Qwen2-Audio's ChatML structure."""
        validate_turns(turns)

        conversation: list[dict] = [
            {"role": "system", "content": system or QWEN2_AUDIO_SYSTEM_PROMPT},
        ]
        for i, (role, text) in enumerate(turns):
            content: list[dict] = []
            if i == 0 and audio is not None:
                # Audio first: apply_chat_template emits the placeholder run in
                # content order, and the question should follow the sound it is
                # about.
                content.append({
                    "type": "audio",
                    # Rendered around, never read. A sentinel rather than a real
                    # path so nothing downstream is tempted to re-read the file.
                    "audio_url": "in-memory://clip.wav",
                    "audio": audio,
                })
            content.append({"type": "text", "text": text})
            conversation.append({"role": role, "content": content})
        return conversation

    def build_inputs(self, conversations: list[list[dict]]) -> dict:
        """Render the ChatML text, then hand it to the processor with the audio."""
        import torch

        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )

        audios = [
            block["audio"]
            for conversation in conversations
            for turn in conversation
            if isinstance(turn.get("content"), list)
            for block in turn["content"]
            if block.get("type") == "audio"
        ]

        if len(audios) == len(conversations):
            audio_arg = audios
        elif len(audios) == 0:
            audio_arg = None
        else:
            raise RuntimeError(
                f"build_inputs: {len(conversations)} conversations carry "
                f"{len(audios)} audio blocks — this processor requires either "
                "exactly one per conversation, or a genuinely uniform all-None-audio "
                "batch (0 total). A partial/mixed batch is not supported."
            )

        processor_kwargs: dict = {
            "text": text,
            "audio": audio_arg,
            "return_tensors": "pt",
            "padding": True,
        }
        if audio_arg is not None:
            processor_kwargs["sampling_rate"] = self.processor.feature_extractor.sampling_rate

        inputs = self.processor(**processor_kwargs).to(self.model.device)

        if audio_arg is not None and "input_features" not in inputs:
            raise RuntimeError(
                "build_inputs: the processor returned no 'input_features' despite "
                f"{len(audio_arg)} waveform(s) being passed. The audio did NOT reach "
                "the model, and every downstream logit would be a text-only read. "
                "Check the processor's audio kwarg name (it is `audio=`, singular — "
                "`audios=` is ignored with only a warning)."
            )

        dtype = next(self.model.parameters()).dtype
        return {
            k: v.to(dtype) if torch.is_floating_point(v) else v
            for k, v in inputs.items()
        }


    def generate_kwargs(self) -> dict:
        """Neutralise the shipped sampling defaults — see the module docstring."""
        return {"top_k": None, "top_p": None}


