"""Audio Flamingo 3 (nvidia/audio-flamingo-3-hf).

Audio attaches to the first turn as {"type": "audio", "path": ...}, and its
feature extractor expects a fixed 30 s window, so prepare_audio() pads.
"""

from typing import Any, Optional


from models import (ModelAdapter, Turn, validate_turns, load_waveform, pad_to_window, resample_for)


class AF3Adapter(ModelAdapter):
    """AudioFlamingo3 (nvidia/audio-flamingo-3-hf, 8.3B)."""

    name = "af3"
    model_id = "nvidia/audio-flamingo-3-hf"


    def load(self) -> None:
        """Load AF3 + its processor."""
        import torch
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

        print(f"[af3] Loading processor from {self.model_id}...", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"

        print("[af3] Loading model weights (this may take a while)...", flush=True)
        model_kwargs: dict = {"device_map": "auto", "torch_dtype": torch.bfloat16}

        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            self.model_id, **model_kwargs,
        )
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(
            f"[af3] Model ready — {n_params:.1f}B params on {self.model.device}.",
            flush=True,
        )


    def prepare_audio(self, raw_audio):
        """Resample + pad to AF3's fixed 30 s Whisper window."""
        audio = resample_for(raw_audio, self.processor)
        return pad_to_window(audio, self.processor)

    def load_audio(self, audio_filename: str):
        return self.prepare_audio(load_waveform(audio_filename))


    def build_conversation(self, turns: list[Turn], audio: Any,
                           system: Optional[str] = None) -> list[dict]:
        """AF3's chat-template structure: content is a list of typed blocks, and
        audio is an {"type": "audio", "path": ...} block on the first turn.
        """
        validate_turns(turns)
        conversation = []
        if system:
            conversation.append({
                "role": "system",
                "content": [{"type": "text", "text": system}],
            })
        for i, (role, text) in enumerate(turns):
            content: list[dict] = [{"type": "text", "text": text}]
            if i == 0 and audio is not None:
                content.append({"type": "audio", "path": audio})
            conversation.append({"role": role, "content": content})
        return conversation

    def build_inputs(self, conversations: list[list[dict]]) -> dict:
        """AF3's processor tokenizes straight from the conversation list."""
        import torch

        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            processor_kwargs={"padding": True},
        ).to(self.model.device)

        dtype = next(self.model.parameters()).dtype
        return {
            k: v.to(dtype) if torch.is_floating_point(v) else v
            for k, v in inputs.items()
        }


