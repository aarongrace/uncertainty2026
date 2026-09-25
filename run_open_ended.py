#!/usr/bin/env python3
"""Open-ended evaluation: one model, one benchmark.

    python run_open_ended.py -m af3 -d mmau -g 0

The same questions as the multiple-choice arm, asked with no answer choices.
Five stages, in order:

    generate  greedy answer, a second answer with the audio removed, and K
              sampled answers
    judge     Qwen3-4B answer matching, for correctness
    semantic  DeBERTa-large-MNLI clustering, for SemEnt and SemAgr
    verify    P(IK) and P(aud), from the model that produced the answers
    report    NLL, UE and CWO, then one AUROC per metric

--stages runs a subset. --run-dir scores a run that already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli import prescan_gpu, run_directory, write_config  # noqa: E402

prescan_gpu(sys.argv[1:])


import datasets  # noqa: E402
import evaluate  # noqa: E402
import judge  # noqa: E402
import metrics_open_ended as metrics  # noqa: E402
from metrics_mcq import collapse_logits  # noqa: E402
import models  # noqa: E402
import prompts  # noqa: E402
import semantic  # noqa: E402

STAGES = ("generate", "judge", "semantic", "verify", "report")

#: Every metric the paper's open-ended table reports.
METRICS = ("TOP1_MIN", "H_max", "H_first", "NLL", "PPL", "SemEnt", "SemAgr",
           "UE", "CWO", "P(IK)", "P(aud)")

SAMPLES_K = 10
SAMPLE_TEMPERATURE = 1.0
SAMPLE_MAX_TOKENS = 64
MAX_TOKENS = 128


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="run_open_ended.py",
        description="Open-ended uncertainty evaluation for one model on one benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("examples:\n"
                "  python run_open_ended.py -m af3 -d mmau\n"
                "  python run_open_ended.py -m phi4 -d mmsu -n 50\n"
                "  python run_open_ended.py -m af3 -d mmau --stages generate\n"
                "  python run_open_ended.py -m af3 -r results/mmau/af3/oe_0412_1830\n"),
    )
    p.add_argument("-m", "--model", required=True, metavar="NAME",
                   choices=sorted(models.MODEL_NAMES) + ["all"],
                   help=f"One of: {', '.join(models.MODEL_NAMES)}, or all.")
    p.add_argument("-d", "--dataset", default=None, metavar="NAME",
                   choices=sorted(datasets.OPEN_ENDED_NAMES) + ["all"],
                   help=f"One of: {', '.join(sorted(datasets.OPEN_ENDED_NAMES))}, "
                        "or all. Required unless --run-dir is given.")
    p.add_argument("-r", "--run-dir", default=None, type=Path,
                   help="Score this existing run instead of generating one.")
    p.add_argument("--stages", nargs="+", default=None, choices=STAGES, metavar="STAGE",
                   help=f"One or more of: {', '.join(STAGES)}. Default: all, or "
                        "everything but generate when --run-dir is given.")
    p.add_argument("--prompt", default=prompts.SHORT_ANSWER,
                   choices=sorted(prompts.OE_TEMPLATES), metavar="VARIANT")
    p.add_argument("--samples", type=int, default=SAMPLES_K, metavar="K",
                   help=f"Sampled answers per item (default: {SAMPLES_K}). 0 leaves "
                        "SemEnt and SemAgr unscored.")
    p.add_argument("--no-contrastive", action="store_true",
                   help="Skip the no-audio pass, leaving UE and CWO unscored.")
    p.add_argument("--drop-option-referencing", action="store_true",
                   help="Also drop questions whose wording assumes a visible menu.")
    p.add_argument("-b", "--batch-size", type=int, default=8, metavar="N")
    p.add_argument("--judge-batch-size", type=int, default=8, metavar="N")
    p.add_argument("-n", "--limit", type=int, default=None, metavar="N")
    p.add_argument("-g", "--gpu", nargs="+", default=None, metavar="ID")
    p.add_argument("-o", "--out", default="results", metavar="DIR")
    return p.parse_args(argv)


def select_items(benchmark, drop_option_referencing: bool, limit) -> list[int]:
    """Row indices to evaluate, after the open-ended filters."""
    order = [i for i in sorted(range(len(benchmark)), key=benchmark.seq_id)
             if benchmark.open_ended_keep(i)]
    if drop_option_referencing:
        order = [i for i in order
                 if not datasets.is_option_referencing(benchmark.question_text(i))]
    return order[:limit] if limit else order


def load_rows(run_dir: Path) -> list[dict]:
    return json.loads((run_dir / "results.json").read_text(encoding="utf-8"))


def save_rows(run_dir: Path, rows: list[dict]) -> None:
    (run_dir / "results.json").write_text(
        json.dumps(rows, indent=2, default=float) + "\n", encoding="utf-8")


def generate(args, model: str, dataset_name: str) -> Path:
    """Generate answers and per-token metrics. Returns the run directory."""
    benchmark = datasets.load(dataset_name, open_ended=True)
    order = select_items(benchmark, args.drop_option_referencing, args.limit)

    run_dir = run_directory(args.out, dataset_name, model, "oe")
    print(f"  model={model} dataset={dataset_name} items={len(order)} "
          f"samples=K{args.samples} contrastive={not args.no_contrastive}")
    print(f"  output={run_dir}")

    adapter = models.build_adapter(model)
    adapter.load()
    vocab = adapter.vocab_size()
    abstention = benchmark.open_ended_abstention_types

    write_config(run_dir, {
        "model": model, "model_id": adapter.model_id, "dataset": dataset_name,
        "rows": len(order),
        "prompt": args.prompt, "metrics": list(METRICS),
        "max_tokens": MAX_TOKENS, "batch_size": args.batch_size,
        "samples_k": args.samples,
        "sample_temperature": SAMPLE_TEMPERATURE,
        "sample_max_tokens": SAMPLE_MAX_TOKENS,
        "contrastive": not args.no_contrastive,
        "drop_option_referencing": args.drop_option_referencing,
        "judge": judge.MODEL_ID, "entailment": semantic.MODEL_ID,
        "decoding": "greedy",
    })

    rows = []
    for start in range(0, len(order), args.batch_size):
        batch = order[start:start + args.batch_size]
        items = [benchmark[i] for i in batch]
        audio = [adapter.prepare_audio(i["audio_input"]) for i in items]
        texts = [
            prompts.open_ended_prompt(
                item["question"], args.prompt,
                affords_abstention=benchmark.result_meta(idx).get("type") in abstention)
            for idx, item in zip(batch, items)
        ]
        turns = [[("user", text)] for text in texts]

        inputs = adapter.build_inputs(models.build_conversations(adapter, turns, audio))
        greedy = models.generate_with_step_logits(adapter, inputs, MAX_TOKENS)

        silent = None
        if not args.no_contrastive:
            # The manuscript removes the audio here rather than silencing it.
            no_audio_inputs = adapter.build_inputs(models.build_conversations(
                adapter, turns, [None] * len(items)))
            silent = models.generate_with_step_logits(adapter, no_audio_inputs, MAX_TOKENS)

        sampled = None
        if args.samples:
            sampled = models.sample_answers(adapter, inputs, args.samples,
                                            SAMPLE_TEMPERATURE, SAMPLE_MAX_TOKENS,
                                            seed=start)

        for k, (idx, item, g) in enumerate(zip(batch, items, greedy)):
            scores = metrics.sequence_metrics(g["step_logits"],
                                              g["token_logprobs"], vocab)
            row = {
                "item_id": item["item_id"],
                "seq_id": benchmark.seq_id(idx),
                "question": item["question"],
                "prompt": texts[k],
                "target": item["answer_text"],
                "answer": g["text"],
                "n_tokens": g["n_tokens"],
                "scores": scores,
                **benchmark.result_meta(idx),
            }
            if silent is not None:
                row["answer_no_audio"] = silent[k]["text"]
                h_silent = metrics.sequence_metrics(
                    silent[k]["step_logits"], silent[k]["token_logprobs"],
                    vocab)["H_first"]
                scores["UE"] = metrics.sequence_unexplained_entropy(
                    scores["H_first"], h_silent)
                scores["CWO"] = metrics.cwo(g["text"], silent[k]["text"])
            if sampled is not None:
                row["samples"] = sampled[k]
            rows.append(row)
        print(f"  {min(start + args.batch_size, len(order))}/{len(order)}", flush=True)

    save_rows(run_dir, rows)
    return run_dir


def run_judge(run_dir: Path, batch_size: int) -> None:
    """Add a correctness verdict to every row."""
    rows = load_rows(run_dir)
    verdicts = judge.judge_answers(
        [r["question"] for r in rows], [r["target"] for r in rows],
        [r["answer"] for r in rows], batch_size=batch_size)
    for row, verdict in zip(rows, verdicts):
        row["correct"] = verdict["correct"]
        row["judge"] = verdict
    save_rows(run_dir, rows)

    scored = [r for r in rows if r["correct"] is not None]
    unparsed = len(rows) - len(scored)
    n = sum(1 for r in scored if r["correct"])
    agree = sum(1 for r in scored if r["judge"]["lexical"] == r["correct"])
    print(f"  {n}/{len(scored)} correct; {agree}/{len(scored)} agree with the "
          f"lexical check; {unparsed} unparsed and excluded")


def run_semantic(run_dir: Path) -> None:
    """Add SemEnt and SemAgr from NLI clustering over each row's samples."""
    rows = load_rows(run_dir)
    scored = [r for r in rows if r.get("samples")]
    if not scored:
        print("  no sampled answers in this run; nothing to cluster")
        return

    pairs: set[tuple] = set()
    for row in scored:
        pairs |= semantic.required_pairs(row["question"], row["answer"], row["samples"])
    print(f"  labelling {len(pairs)} entailment pair(s)")
    labels = semantic.NliLabeler().label(sorted(pairs))

    for row in scored:
        values, ids = semantic.metrics_for_item(
            row["question"], row["answer"], row["samples"], labels)
        row["scores"].update(values)
        row["clusters"] = ids
    save_rows(run_dir, rows)


def run_verification(run_dir: Path, model: str, batch_size: int) -> None:
    """Add P(IK) and P(aud), re-running the model that produced the answers."""
    rows = load_rows(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model") not in (None, model):
        raise SystemExit(
            f"error: this run was generated by {config['model']!r}; "
            f"verification re-runs the generating model, not {model!r}.")
    dataset = config.get("dataset") or run_dir.parent.parent.name
    benchmark = datasets.load(dataset, open_ended=True)
    by_seq = {benchmark.seq_id(i): i for i in range(len(benchmark))}

    adapter = models.build_adapter(model)
    adapter.load()

    for column, variant in prompts.OE_VERIFICATION.items():
        label_ids = models.collect_token_ids(adapter.tokenizer, variant.labels)
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            items = [benchmark[by_seq[r["seq_id"]]] for r in batch]
            audio = [adapter.prepare_audio(i["audio_input"]) for i in items]

            turns = []
            for row in batch:
                user = variant.user_prompt(row["question"], {}, "", "", row["answer"])
                if variant.standalone:
                    turns.append([("user", user)])
                else:
                    turns.append([("user", row["prompt"]),
                                  ("assistant", row["answer"]), ("user", user)])

            inputs = adapter.build_inputs(models.build_conversations(
                adapter, turns, audio, system=variant.system))
            for row, logit_vector in zip(batch,
                                         models.first_token_logits(adapter, inputs)):
                cond = collapse_logits(logit_vector, label_ids)["cond_mass"]
                row["scores"][column] = cond[variant.positive]
        print(f"  {column} done")
    save_rows(run_dir, rows)


def report(run_dir: Path) -> None:
    all_rows = load_rows(run_dir)
    judged = [r for r in all_rows if "correct" in r]
    # A verdict the judge never produced is not evidence of an error.
    rows = [r for r in judged if r["correct"] is not None]
    if not rows:
        print("  no judged rows; run the judge stage first")
        return
    dataset, model = run_dir.parent.parent.name, run_dir.parent.name
    summary = evaluate.score_rows(rows, METRICS)
    summary["model"], summary["dataset"] = model, dataset
    summary["judge_failures"] = len(judged) - len(rows)
    evaluate.write(summary, run_dir, f"{dataset} / {model} (open ended)")
    print(f"  accuracy {summary['accuracy'] * 100:.1f}%  -> {run_dir / 'summary.md'}")


def run_stages(args, model: str, dataset_name) -> None:
    """The requested stages, in order, for one model on one benchmark."""
    run_dir = args.run_dir
    for stage in STAGES:
        if stage not in args.stages:
            continue
        print(f"\n===== {stage} =====", flush=True)
        if stage == "generate":
            run_dir = generate(args, model, dataset_name)
        elif stage == "judge":
            run_judge(run_dir, args.judge_batch_size)
        elif stage == "semantic":
            run_semantic(run_dir)
        elif stage == "verify":
            run_verification(run_dir, model, args.batch_size)
        else:
            report(run_dir)

    print(f"\ndone: {run_dir}")


def main(argv=None) -> int:
    args = parse_args(argv)
    model_names = (list(models.MODEL_NAMES) if args.model == "all"
                   else [models.canonical_model_name(args.model)])
    dataset_names = (list(datasets.OPEN_ENDED_NAMES) if args.dataset == "all"
                     else [args.dataset])

    if args.stages is None:
        args.stages = ([s for s in STAGES if s != "generate"] if args.run_dir
                       else list(STAGES))
    if "generate" in args.stages and args.dataset is None:
        raise SystemExit("error: -d/--dataset is required to generate.")
    if "generate" not in args.stages and args.run_dir is None:
        raise SystemExit("error: --run-dir is required when not generating.")
    if args.run_dir is not None and not args.run_dir.exists():
        raise SystemExit(f"error: {args.run_dir} does not exist")
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpu)

    for model in model_names:
        for dataset_name in dataset_names:
            run_stages(args, model, dataset_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
