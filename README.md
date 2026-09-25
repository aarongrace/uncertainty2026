# Uncertainty estimation for audio question answering

Code for *Broadening Uncertainty Estimation for Audio Question Answering
Across Methods, Formats, and Inputs* (ICASSP 2027).

We compare probability-based, sampling-based, self-verification, evidential
and contrastive uncertainty measures across four open-weight audio-language
models and five audio QA benchmarks, in multiple-choice and open-ended
formats, and under removal of the audio or the question.

We evaluate each metric using AUROC for error detection, treating incorrect answers as the positive class. Scores are oriented so that higher values indicate a greater likelihood of error, with .5 corresponding to chance.


## Layout

```
metrics_mcq.py           multiple-choice metrics
metrics_open_ended.py    open-ended metrics
evaluate.py              AUROC, item weighting, results tables
prompts.py               answer, verification and open-ended prompts
judge.py                 Qwen3-4B answer matching
semantic.py              NLI clustering for SemEnt and SemAgr
run_multiple_choice.py
run_open_ended.py
datasets/                one file per benchmark, plus download.py
models/                  one file per model, plus shared plumbing
```

## Setup

```bash
pip install -r requirements.txt
export UNCERTAINTY_DATA_DIR=/path/to/audio_datasets
python -m datasets.download mmau
```

Phi-4 needs its own environment: it loads with `trust_remote_code=True`
against Transformers 4.48. Use Python 3.10 with `torch==2.6.0` and
`transformers==4.48.2` and run that model from there.

AQUA-Bench is not downloadable. Request the twelve question JSONs from its
authors (Kuan and Lee, ICASSP 2026) and place them in
`$UNCERTAINTY_DATA_DIR/AQUA-Bench/evaluation-data/`. Its audio comes from
ESC-50, a music-instrument corpus and VocalSound; `datasets/__init__.py`
gives the expected layout.

## Multiple choice

```bash
python run_multiple_choice.py -m af3 -d mmau -g 0
```

The model answers with a single option token; TOP1 and H_all come from that
token's logits, kappa from the output head, DSE from K = 10 sampled answers,
UE/Sup/L2 from a second pass with the audio replaced by silence, and
P(IK)/P(aud) from one pass per verification prompt.

| Flag | Values |
|---|---|
| `-m` | `af3`, `phi4`, `qwen2-audio`, `qwen2.5-omni-7b`, `qwen2.5-omni-3b`, `all` |
| `-d` | `aqua-bench`, `mmau`, `mmar`, `mmsu`, `sakura`, `all` |
| `--gt-position` | **`all`**, `original`, or one of `A` to `E` |
| `--ablation` | **`none`**, `no_q`, `no_a`, `no_a_no_q` |
| `-n` | first N rows; **all rows** |

Bold is the default. `-m` and `-d` are required, and `all` on either sweeps
every value, one run per pair.

Removing the audio leaves UE, Sup and L2 undefined, so those columns are
dropped from the run.

### Answer position

Every benchmark shows each question once per option slot, so the answer sits
at every position an equal number of times. A question expands into as many
rows as it has options: AQUA-Bench's 4,320 questions become 21,600 rows,
MMAU's 1,000 become 3,974, MMAR's 995 become 3,629, MMSU's 5,000 become
19,094, and SAKURA's 4,000 become 14,000. Rows from one question are weighted
1/rows, so each question counts once. `--gt-position` with a letter evaluates
that slot alone, and `original` leaves the benchmark's own option order.

## Open ended

```bash
python run_open_ended.py -m af3 -d mmau -g 0
```

The same questions with no answer choices. Four stages run in order, and
`--stages` runs a subset:

| Stage | Model | Produces |
|---|---|---|
| `generate` | the audio LM | greedy answer, no-audio answer, K sampled answers |
| `judge` | Qwen3-4B | correctness by answer matching |
| `semantic` | DeBERTa-large-MNLI | SemEnt, SemAgr |
| `verify` | the audio LM | P(IK), P(aud) |
| `report` | — | NLL, UE, CWO, and one AUROC per metric |

`-r/--run-dir` scores a run that already exists.

Some questions cannot be answered without the choices and are filtered out.
AQUA-Bench keeps the Solvable and IAQD types. MMSU keeps 36 of its 47 task
families. `--drop-option-referencing` additionally removes questions whose
wording names a menu ("which of the following"). SAKURA is multiple-choice
only: too many of its questions depend on the answer choices.

## Metrics

Multiple choice, from the first generated token:

| Paper | `metrics_mcq.py` | |
|---|---|---|
| *TOP1* | `top1` | largest probability on any vocabulary token |
| `H_all` | `h_all` | full-vocabulary entropy, over log&#124;V&#124; |
| *κ* | `kappa` | Dempster–Shafer conflict between signed head evidence |
| *DSE* | `dse` | entropy over the option letters K samples chose |
| *UE* | `unexplained_entropy` | option entropy, discounted by what the audio explains |
| *Sup* | `sup` | chosen option's gain over silence, weighted by its probability |
| *L2* | `l2` | distance between the audio and silent distributions |
| *P(IK)*, *P(aud)* | `prompts.MC_VERIFICATION` | affirmation probability under a verification prompt |

Open ended, over the generated sequence:

| Paper | `metrics_open_ended.py` | |
|---|---|---|
| `TOP1_MIN`, `H_max`, `H_first`, `NLL`, `PPL` | `sequence_metrics` | per-token reductions; NLL and PPL read the generated tokens' log-probabilities |
| *SemEnt*, *SemAgr* | `semantic.metrics_for_item` | entropy and greedy agreement over NLI clusters |
| *UE* | `sequence_unexplained_entropy` | first-token UE |
| *CWO* | `cwo` | content-word overlap, audio vs no-audio answer |
| *P(IK)*, *P(aud)* | `prompts.OE_VERIFICATION` | as above |

`TOP1` and `H_all` are computed over the full vocabulary. *UE*, *Sup* and the
two verification metrics read option probabilities normalised over the option
letters.

The multiple-choice contrastive reference is a zeroed waveform of the same
length: silence, not absent audio, which is what the `no_a` ablation does.
The open-ended contrastive pass removes the audio.

*P(aud)* uses a different prompt in each table: `audio_grounded_minimal` for
multiple choice, `ptrue_paper` for open ended. Both are in `prompts.py`.

## Output

```
results/<dataset>/<model>/<slug>_<MMDD_HHMM>/
    results.json   one row per item: answer, correctness, every metric
    config.json    settings, library versions, git revision
    summary.json   accuracy and one AUROC per metric
    summary.md     the same numbers as a table
```

## Default settings

| | |
|---|---|
| Decoding | greedy |
| Sampling | K = 10, temperature 1.0 |
| Multiple-choice sample budget | 1 token |
| Open-ended budgets | 128 tokens greedy, 64 per sample |
| Contrastive α | 0.5 |
| Judge | `Qwen/Qwen3-4B` |
| Entailment | `microsoft/deberta-large-mnli`, question-conditioned |

The paper's multiple-choice table is one command:

```bash
python run_multiple_choice.py -m all -d all -g 0
```

Runs are sequential. Nothing here schedules jobs or manages a GPU pool.

## Citation

```bibtex
@inproceedings{grace2027broadening,
  title     = {Broadening Uncertainty Estimation for Audio Question Answering
               Across Methods, Formats, and Inputs},
  author    = {Grace, Aaron Isidore and Wang, Weiran},
  booktitle = {ICASSP},
  year      = {2027}
}
```

MIT licensed. The benchmarks and checkpoints carry their own licenses and are
not redistributed here.
