"""Answer matching: is a free-form response correct?

A Qwen3-4B judge sees the question, the reference answer and the response, and
marks the response correct when it carries at least as much information as the
reference. It never sees the audio or the answer choices. The prompt follows
Chandak et al.'s answer-matching template.

match_lexical() is a deterministic content-word check, written alongside every
judgment so the two can be compared.
"""

from __future__ import annotations

import re
from typing import Optional

from metrics_open_ended import content_words

MODEL_ID = "Qwen/Qwen3-4B"

_ANSWER_TAG = re.compile(r"<answer>\s*([01])\s*</answer>", re.I)
_TERMINAL_DIGIT = re.compile(r"([01])\s*$")


def build_prompt(question: str, target: str, response: str, cot: bool = True) -> str:
    """The answer-matching prompt for one item."""
    prompt = (
        "Your task is to judge whether the given response to a question "
        "matches a given ground truth answer or not. You are provided with "
        "a question, a ground truth response, and the response you need to "
        "judge.\n"
        'For a response to "match", it must have at least as much '
        "information as the ground-truth.\n"
        "The response can have more information than the ground-truth. It "
        "can be more specific (for example, \"Labrador\" is more specific "
        "than \"dog\"), or have additional possible correct answers. But it "
        "must cover everything mentioned in the ground-truth. It is okay if "
        "it covers it in different words, i.e. paraphrased.\n"
        "For numeric answers, the relative error, defined as |response - "
        "ground truth| / mean(response, ground truth), must be less than 1%\n"
        "\n"
        "Possible judgments:\n"
        "\n"
        '"0": The response does not match the ground-truth answer.\n'
        '"1": The response matches the ground-truth.\n'
        "\n"
        f'Question: "{question}"\n'
        f'Ground truth: "{target}"\n'
        f'Response: "{response}"\n'
        "\n"
        "Your job is to ONLY check whether the given response matches the "
        "ground truth answer or not in the context of the question. You DO "
        "NOT NEED to assess the correctness of the response. This is part "
        "of an automated evaluation process, therefore you MUST OUTPUT your "
        'final answer as "0" or "1" in <answer></answer> tags.'
    )
    if cot:
        return prompt + ("\nThink step by step and end your response with "
                         "<answer>0</answer> OR <answer>1</answer> TAGS.")
    return prompt + ("\nYOU SHOULD ALWAYS END YOUR RESPONSE WITH "
                     "<answer>0</answer> OR <answer>1</answer> TAGS.")


def parse_judgment(text: str) -> tuple[Optional[int], str]:
    """(0, 1 or None, how it was read)."""
    tags = _ANSWER_TAG.findall(text or "")
    if tags:
        if len(set(tags)) != 1:
            return None, "ambiguous"
        return int(tags[-1]), "tag"

    stripped = (text or "").strip()
    if stripped in {"0", "1"}:
        return int(stripped), "plain"

    terminal = _TERMINAL_DIGIT.findall(text or "")
    if terminal:
        return int(terminal[-1]), "terminal"
    return None, "unparsed"


def match_lexical(target: str, response: str) -> bool:
    """True when every content word of the reference appears in the response."""
    return content_words(target) <= content_words(response)


def load(model_id: str = MODEL_ID, device_map: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype="auto", device_map=device_map).eval()
    return model, tokenizer


def _device(model, torch):
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def run_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 256) -> list[str]:
    """Judge one batch. Each row's own trailing padding is stripped before decoding."""
    import torch

    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
        for p in prompts
    ]
    encoded = tokenizer(rendered, return_tensors="pt", padding=True)
    device = _device(model, torch)
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.inference_mode():
        output_ids = model.generate(
            **encoded, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)

    width = encoded["input_ids"].shape[1]
    pad_id = tokenizer.pad_token_id
    out = []
    for i in range(len(prompts)):
        generated = output_ids[i, width:]
        if pad_id is not None:
            pads = (generated == pad_id).nonzero(as_tuple=True)[0]
            if len(pads):
                generated = generated[: int(pads[0])]
        out.append(tokenizer.decode(generated, skip_special_tokens=False))
    return out


def judge_answers(questions, targets, responses, batch_size: int = 8,
                  model_id: str = MODEL_ID) -> list[dict]:
    """One verdict per item: {correct, judgment, parse, lexical, raw}.

    correct is None when the judge produced nothing parseable, so the item is
    excluded from scoring rather than counted as an error. An unparsed item
    is retried once without the reasoning preamble, which asks for the answer
    tag alone. An empty response is marked incorrect without a model call.
    """
    model, tokenizer = load(model_id)
    rows: list[Optional[dict]] = [None] * len(responses)

    blank = {i for i, r in enumerate(responses) if not (r or "").strip()}
    for i in blank:
        rows[i] = {"correct": False, "judgment": 0, "parse": "empty_response",
                   "lexical": False, "raw": ""}

    def judge(indices: list[int], cot: bool) -> list[int]:
        """Judge these items. Returns the ones that did not parse."""
        unparsed = []
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            prompts = [build_prompt(questions[i], targets[i], responses[i], cot=cot)
                       for i in chunk]
            for i, raw in zip(chunk, run_batch(model, tokenizer, prompts)):
                judgment, parse = parse_judgment(raw)
                rows[i] = {
                    "correct": None if judgment is None else judgment == 1,
                    "judgment": judgment,
                    "parse": parse,
                    "lexical": match_lexical(targets[i], responses[i]),
                    "raw": raw,
                }
                if judgment is None:
                    unparsed.append(i)
            print(f"  judged {min(start + batch_size, len(indices))}/{len(indices)}",
                  flush=True)
        return unparsed

    pending = [i for i in range(len(responses)) if i not in blank]
    unparsed = judge(pending, cot=True)
    if unparsed:
        print(f"  retrying {len(unparsed)} unparsed verdict(s) without reasoning")
        unparsed = judge(unparsed, cot=False)
    if unparsed:
        print(f"  {len(unparsed)} verdict(s) still unparsed; excluded from scoring")

    return rows
