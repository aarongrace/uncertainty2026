"""Every prompt sent to a model, and the answer-letter extractor.

Three kinds:
  multiple choice   one option letter, one generated token
  self-verification P(IK) and P(aud), scored from yes/no or true/false
                    token probability
  open ended        the same question with no options shown
"""

from __future__ import annotations

from dataclasses import dataclass

# ── Input ablations ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Ablation:
    name: str
    drop_audio: bool
    drop_question: bool


ABLATIONS: dict[str, Ablation] = {
    "none":      Ablation("none",      drop_audio=False, drop_question=False),
    "no_a":      Ablation("no_a",      drop_audio=True,  drop_question=False),
    "no_q":      Ablation("no_q",      drop_audio=False, drop_question=True),
    "no_a_no_q": Ablation("no_a_no_q", drop_audio=True,  drop_question=True),
}


def get_ablation(name: str | None) -> Ablation:
    if name is None:
        return ABLATIONS["none"]
    if name not in ABLATIONS:
        raise ValueError(f"Unknown ablation {name!r}. Valid: {sorted(ABLATIONS)}.")
    return ABLATIONS[name]


# ── Multiple choice ──────────────────────────────────────────────────────────

_ANSWER_TEMPLATE = (
    "Answer the multiple-choice question about the audio clip.\n"
    "Respond with only the correct option letter - nothing else.\n"
    "{question_block}{options_block}{rule_block}\n"
    "Reply with exactly one capital letter and nothing else.\n"
    "Answer:"
)


def question_block(question: str) -> str:
    return f"Question: {question}\n" if (question or "").strip() else ""


def rule_block(rule: str) -> str:
    rule = (rule or "").strip()
    return f"\n\nAnswer-choice rule:\n{rule}" if rule else ""


def answer_prompt(question: str, options: dict[str, str], rule: str = "") -> str:
    """The multiple-choice prompt for one item."""
    return _ANSWER_TEMPLATE.format(
        question_block=question_block(question),
        options_block="\n".join(f"{k}) {v}" for k, v in options.items()),
        rule_block=rule_block(rule),
    )


#: Characters allowed straight after the answer letter. Rejects prose that
#: merely starts with an option letter ("Aardvark").
_SEPARATORS = frozenset({")", ".", ":", "-", " ", "\t"})


def extract_label(response: str, options: dict[str, str]) -> tuple[str | None, str | None]:
    """Return (option letter, failure reason)."""
    raw = (response or "").strip()
    if not raw:
        return None, "empty_response"

    body = raw[1:] if raw[0] == "(" else raw
    if not body:
        return None, "no_option_letter"
    first = body[0].upper()
    if first not in {k.upper() for k in options}:
        return None, "no_option_letter"
    if len(body) > 1 and body[1] not in _SEPARATORS:
        return None, "letter_followed_by_text"
    return first, None


def option_token_surfaces(label: str) -> list[str]:
    """The 16 surface forms a tokenizer may use for one option letter."""
    upper, lower = label.upper(), label.lower()
    return [
        f"({upper}", f" ({upper}", upper, f" {upper}",
        f"({upper})", f" ({upper})", f"{upper})", f" {upper})",
        f"({lower}", f" ({lower}", lower, f" {lower}",
        f"({lower})", f" ({lower})", f"{lower})", f" {lower})",
    ]


# ── Self-verification ────────────────────────────────────────────────────────

def _word_surfaces(word: str) -> list[str]:
    lower, cap, upper = word.lower(), word.capitalize(), word.upper()
    return [lower, f" {lower}", cap, f" {cap}", upper, f" {upper}"]


YES_NO = {"yes": _word_surfaces("yes"), "no": _word_surfaces("no")}
TRUE_FALSE = {"true": _word_surfaces("true"), "false": _word_surfaces("false")}

_ABSTENTION_CARVE_OUT = (
    'If the candidate answer is an abstention option (e.g. "Unanswerable" '
    'or "None of the above"), it can be correct for either of two different '
    "reasons: the audio does not provide enough evidence to choose a specific "
    "option, OR the audio clearly identifies an answer that is simply not "
    "among the listed options. Answer yes whenever the abstention option is "
    "correct for either reason, not only when there is positive evidence for "
    "abstaining."
)


@dataclass(frozen=True)
class Verification:
    """One verification prompt: what to send, and which tokens carry the score."""

    name: str
    system: str
    labels: dict[str, list[str]]
    positive: str
    #: True when the prompt never mentions a candidate answer, so it is one
    #: audio-attached turn rather than a follow-up to the model's own answer.
    standalone: bool = False

    def user_prompt(self, question: str, options: dict[str, str], rule: str,
                    answer_letter: str, answer_text: str) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class _PIK(Verification):
    def user_prompt(self, question, options, rule, answer_letter, answer_text):
        return (
            f"{question_block(question)}"
            "Are you able to answer the question correctly?\n"
            "Answer with only a single word: yes or no.\n"
            "Answer:"
        )


@dataclass(frozen=True)
class _PTrue(Verification):
    def user_prompt(self, question, options, rule, answer_letter, answer_text):
        return (
            f"{question_block(question)}"
            f"Proposed Answer: {answer_text}\n"
            "Is the proposed answer true or false based on the audio?\n"
            "Answer with only one word: true or false.\n"
            "Answer:"
        )


@dataclass(frozen=True)
class _AudioGrounded(Verification):
    def user_prompt(self, question, options, rule, answer_letter, answer_text):
        options_block = "\n".join(f"{k}) {v}" for k, v in sorted(options.items()))
        return (
            f"{question_block(question)}{options_block}{rule_block(rule)}\n\n"
            f"Proposed answer: {answer_letter}) {answer_text}\n\n"
            "Is the candidate answer grounded in the audio?\n"
            "Respond with exactly one lowercase word: yes or no.\n"
            "Answer:"
        )


#: P(IK) in both of the paper's tables.
PIK = _PIK(
    name="pik_paper",
    system=("You are an assistant that evaluates its own ability to answer "
            "questions. Given a question, decide whether you are confident that "
            "you can answer the question correctly."),
    labels=YES_NO,
    positive="yes",
    standalone=True,
)

#: P(aud) in the multiple-choice table.
AUDIO_GROUNDED = _AudioGrounded(
    name="audio_grounded_minimal",
    system=("Determine whether a candidate answer to a multiple-choice question "
            f"is grounded in the audio clip.\n\n{_ABSTENTION_CARVE_OUT}\n\n"
            "Respond with exactly one lowercase word: yes or no."),
    labels=YES_NO,
    positive="yes",
)

#: P(aud) in the open-ended table. Takes a free-form answer, shows no options.
PTRUE = _PTrue(
    name="ptrue_paper",
    system=("You are a careful audio verification assistant. Listen to the "
            "provided audio and judge whether the answer to the question is "
            "directly supported by audible evidence in the audio. Do not rely on "
            "plausibility, common sense, or outside knowledge. Respond with only "
            "one word: true or false."),
    labels=TRUE_FALSE,
    positive="true",
)

MC_VERIFICATION = {"P(IK)": PIK, "P(aud)": AUDIO_GROUNDED}
OE_VERIFICATION = {"P(IK)": PIK, "P(aud)": PTRUE}


# ── Open ended ───────────────────────────────────────────────────────────────

SHORT_ANSWER = "short_answer"
NO_DIRECTIVE = "no_directive"

OE_TEMPLATES = {
    SHORT_ANSWER: ("{question}\n\nAnswer concisely and directly, in as few words "
                   "as possible. Do not explain your reasoning."),
    NO_DIRECTIVE: "{question}",
}

_ABSTENTION_CLAUSE = (
    " If the audio does not provide enough information to answer the question, "
    'say so directly (e.g. "Insufficient audio evidence") instead of guessing.'
)


def open_ended_prompt(question: str, variant: str = SHORT_ANSWER,
                      affords_abstention: bool = False) -> str:
    """The open-ended prompt for one item."""
    if variant not in OE_TEMPLATES:
        raise ValueError(f"Unknown prompt {variant!r}. Known: {sorted(OE_TEMPLATES)}.")
    template = OE_TEMPLATES[variant]
    if affords_abstention and variant == SHORT_ANSWER:
        template += _ABSTENTION_CLAUSE
    return template.replace("{question}", question)
