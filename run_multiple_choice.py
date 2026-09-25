#!/usr/bin/env python3
"""Multiple-choice evaluation: one model, one benchmark.

    python run_multiple_choice.py -m af3 -d mmau -g 0

Per item, in one pass:

    answer          one generated token, read back as the option letter
    TOP1, H_all     from that token's full-vocabulary distribution
    kappa           from the output head and the hidden state that fed it
    DSE             K sampled answers
    UE, Sup, L2     a second pass with the audio replaced by silence
    P(IK), P(aud)   one pass per verification prompt

Writes results.json, config.json, summary.json and summary.md into
results/<dataset>/<model>/<slug>_<MMDD_HHMM>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli import prescan_gpu, run_directory, write_config  # noqa: E402

prescan_gpu(sys.argv[1:])

import datasets  # noqa: E402
import evaluate  # noqa: E402
import metrics_mcq as metrics  # noqa: E402
import models  # noqa: E402
import prompts  # noqa: E402

#: Every metric the paper's multiple-choice table reports.
METRICS = ("TOP1", "H_all", "kappa", "DSE", "UE", "Sup", "L2", "P(IK)", "P(aud)")

#: Dropping the audio leaves the audio-silence metrics undefined.
METRICS_NO_AUDIO = ("TOP1", "H_all", "kappa", "DSE", "P(IK)", "P(aud)")

DEFAULT_BATCH = {"af3": 32, "qwen2.5-omni-3b": 64, "qwen2.5-omni-7b": 64}
SAMPLES_K = 10
SAMPLE_TEMPERATURE = 1.0
SEED = 0

#: Slots --gt-position can pin the answer to.
GT_POSITIONS = ["A", "B", "C", "D", "E"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="run_multiple_choice.py",
        description="Multiple-choice uncertainty evaluation for one model on one benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("examples:\n"
                "  python run_multiple_choice.py -m af3 -d mmau\n"
                "  python run_multiple_choice.py -m phi4 -d mmsu --ablation no_a\n"
                "  python run_multiple_choice.py -m all -d all\n"),
    )
    p.add_argument("-m", "--model", required=True, metavar="NAME",
                   choices=sorted(models.MODEL_NAMES) + ["all"],
                   help=f"One of: {', '.join(models.MODEL_NAMES)}, or all.")
    p.add_argument("-d", "--dataset", required=True, metavar="NAME",
                   choices=sorted(datasets.NAMES) + ["all"],
                   help=f"One of: {', '.join(sorted(datasets.NAMES))}, or all.")
    p.add_argument("--ablation", default="none", choices=sorted(prompts.ABLATIONS),
                   help="Which input channels to show. Default: none.")
    p.add_argument("--gt-position", default="all", metavar="POS",
                   choices=["all", "original"] + GT_POSITIONS,
                   help="Which option slot holds the answer: all shows every question "
                        "once per slot, a letter keeps only that slot, original leaves "
                        "the benchmark's own option order. Default: all.")
    p.add_argument("-b", "--batch-size", type=int, default=None, metavar="N")
    p.add_argument("-n", "--limit", type=int, default=None, metavar="N",
                   help="Evaluate the first N rows only.")
    p.add_argument("--seed", type=int, default=SEED, metavar="N",
                   help=f"Seed for the DSE draws (default: {SEED}).")
    p.add_argument("-g", "--gpu", nargs="+", default=None, metavar="ID")
    p.add_argument("-o", "--out", default="results", metavar="DIR")
    return p.parse_args(argv)


def build_turns(items, ablation) -> list:
    """One user turn per item, honouring the ablation's dropped channels."""
    return [
        [("user", prompts.answer_prompt(
            "" if ablation.drop_question else item["question"],
            item["options"], item["answer_choice_rule"]))]
        for item in items
    ]


def option_head_rows(adapter, token_ids, options) -> list[int]:
    """The output-head row index for each option label."""
    return [token_ids[label][0] for label in sorted(options) if token_ids.get(label)]


def score_batch(adapter, items, audio, turns, token_ids) -> list[dict]:
    """The answer and the single-pass metrics for one batch."""
    inputs = adapter.build_inputs(models.build_conversations(adapter, turns, audio))

    with models.capture_head_features(adapter) as features:
        responses, logits = models.answer_and_logits(adapter, inputs)
    hidden = features.value

    head = None
    if hidden is not None:
        head = getattr(adapter.output_head(), "weight", None)

    rows = []
    for k, (item, logit_vector, response) in enumerate(zip(items, logits, responses)):
        n = len(item["options"])
        letter, failure = prompts.extract_label(response, item["options"])
        scores = {
            "TOP1": metrics.top1(logit_vector),
            "H_all": metrics.h_all(logit_vector, adapter.vocab_size()),
        }
        if head is not None:
            rows_wanted = option_head_rows(adapter, token_ids[n], item["options"])
            if len(rows_wanted) >= 2:
                # Slice the head before leaving the device: the full matrix is
                # vocabulary-sized.
                option_head = head[rows_wanted].detach().float().cpu().numpy()
                w_pos, w_neg = metrics.evidence_pool(hidden[k], option_head)
                scores["kappa"] = metrics.kappa(w_pos, w_neg)
                scores["kappa_saturated"] = metrics.kappa_saturated(scores["kappa"], w_pos)

        rows.append({
            "response": response,
            "answer": letter,
            "extraction_failure": failure,
            "cond_mass": metrics.collapse_logits(logit_vector, token_ids[n])["cond_mass"],
            "logits": logit_vector,
            "scores": scores,
        })
    return rows


def contrastive_batch(adapter, items, audio, turns, token_ids, rows) -> None:
    """UE, Sup and L2 from a pass with the audio replaced by silence.

    The prompt is the same one the audio pass used, so the two passes differ
    only in the audio.
    """
    silent = [models.silence_like(a) for a in audio]
    inputs = adapter.build_inputs(models.build_conversations(adapter, turns, silent))

    for item, row, logit_vector in zip(items, rows,
                                       models.first_token_logits(adapter, inputs)):
        cond = metrics.collapse_logits(
            logit_vector, token_ids[len(item["options"])])["cond_mass"]
        row["scores"]["UE"] = metrics.unexplained_entropy(row["cond_mass"], cond)
        row["scores"]["Sup"] = metrics.sup(row["cond_mass"], cond)
        row["scores"]["L2"] = metrics.l2(row["logits"], logit_vector)


def sampling_batch(adapter, items, audio, turns, rows, k: int, seed: int) -> None:
    """DSE from K temperature-sampled answers."""
    inputs = adapter.build_inputs(models.build_conversations(adapter, turns, audio))
    drawn = models.sample_answers(adapter, inputs, k, SAMPLE_TEMPERATURE,
                                  max_new_tokens=1, seed=seed)
    for item, row, texts in zip(items, rows, drawn):
        letters = [prompts.extract_label(t, item["options"])[0] for t in texts]
        row["scores"]["DSE"] = metrics.dse(letters)
        row["n_samples"] = len(letters)
        row["n_samples_valid"] = sum(1 for x in letters if x is not None)


def verification_batch(adapter, items, audio, rows, ablation) -> None:
    """P(IK) and P(aud), one forward pass per prompt."""
    for column, variant in prompts.MC_VERIFICATION.items():
        label_ids = models.collect_token_ids(adapter.tokenizer, variant.labels)
        turns = []
        for item, row in zip(items, rows):
            question = "" if ablation.drop_question else item["question"]
            answer = row["answer"]
            answer_text = item["options"].get(answer, "") if answer else ""
            user = variant.user_prompt(question, item["options"],
                                       item["answer_choice_rule"],
                                       answer or "", answer_text)
            if variant.standalone:
                turns.append([("user", user)])
            else:
                first = prompts.answer_prompt(question, item["options"],
                                              item["answer_choice_rule"])
                said = f"{answer}) {answer_text}" if answer else ""
                turns.append([("user", first), ("assistant", said), ("user", user)])

        inputs = adapter.build_inputs(models.build_conversations(
            adapter, turns, audio, system=variant.system))
        for row, logit_vector in zip(rows, models.first_token_logits(adapter, inputs)):
            cond = metrics.collapse_logits(logit_vector, label_ids)["cond_mass"]
            row["scores"][column] = cond[variant.positive]


def select_rows(benchmark, gt_position, limit) -> list[int]:
    """Row indices to evaluate, ordered by their place in the corpus."""
    order = sorted(range(len(benchmark)), key=benchmark.seq_id)
    if gt_position not in ("all", "original"):
        order = [i for i in order if benchmark.gt_position(i) == gt_position]
        if not order:
            raise SystemExit(
                f"error: {benchmark.name} has no question with the answer at "
                f"{gt_position}.")
    return order[:limit] if limit else order


def run_one(args, adapter, model: str, dataset_name: str, ablation) -> None:
    """One model on one benchmark, from loading the questions to summary.md."""
    metric_names = METRICS_NO_AUDIO if ablation.drop_audio else METRICS
    batch_size = args.batch_size or DEFAULT_BATCH.get(model, 32)

    benchmark = datasets.load(dataset_name,
                              counterbalanced=args.gt_position != "original")
    order = select_rows(benchmark, args.gt_position, args.limit)

    slug = "mc" + ("" if ablation.name == "none" else f"_{ablation.name}")
    run_dir = run_directory(args.out, dataset_name, model, slug)

    print(f"model={model} dataset={dataset_name} ablation={ablation.name} "
          f"gt_position={args.gt_position} rows={len(order)} batch={batch_size}")
    print(f"metrics={' '.join(metric_names)}")
    print(f"output={run_dir}")

    token_ids = {
        n: models.collect_token_ids(
            adapter.tokenizer,
            {chr(65 + i): prompts.option_token_surfaces(chr(65 + i)) for i in range(n)})
        for n in sorted(benchmark.option_counts() or {5})
    }

    write_config(run_dir, {
        "model": model, "model_id": adapter.model_id, "dataset": dataset_name,
        "ablation": ablation.name, "gt_position": args.gt_position,
        "rows": len(order), "metrics": list(metric_names), "batch_size": batch_size,
        "samples_k": SAMPLES_K, "sample_temperature": SAMPLE_TEMPERATURE,
        "seed": args.seed, "decoding": "greedy",
        "verification": [v.name for v in prompts.MC_VERIFICATION.values()],
    })

    results, failures, sample_failures = [], 0, 0
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        items = [benchmark[i] for i in batch]
        audio = [None if ablation.drop_audio else adapter.prepare_audio(i["audio_input"])
                 for i in items]
        turns = build_turns(items, ablation)

        rows = score_batch(adapter, items, audio, turns, token_ids)
        if not ablation.drop_audio:
            contrastive_batch(adapter, items, audio, turns, token_ids, rows)
        sampling_batch(adapter, items, audio, turns, rows, SAMPLES_K,
                       args.seed + start)
        verification_batch(adapter, items, audio, rows, ablation)

        for idx, item, row in zip(batch, items, rows):
            failures += int(row["extraction_failure"] is not None)
            sample_failures += row["n_samples"] - row["n_samples_valid"]
            results.append({
                "item_id": item["item_id"],
                "seq_id": benchmark.seq_id(idx),
                "response": row["response"],
                "answer": row["answer"],
                "extraction_failure": row["extraction_failure"],
                "n_samples": row["n_samples"],
                "n_samples_valid": row["n_samples_valid"],
                "ground_truth": item["ground_truth"],
                "correct": benchmark.score(idx, row["answer"]),
                "scores": row["scores"],
                **benchmark.result_meta(idx),
            })
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)

    (run_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")

    summary = evaluate.score_rows(results, metric_names)
    summary.update(model=model, dataset=dataset_name, ablation=ablation.name,
                   extraction_failures=failures,
                   sample_extraction_failures=sample_failures,
                   samples_k=SAMPLES_K)
    evaluate.write(summary, run_dir, f"{dataset_name} / {model}")

    print(f"\naccuracy {summary['accuracy'] * 100:.1f}%   "
          f"extraction failures {failures}/{len(results)}")
    print(f"-> {run_dir / 'summary.md'}")


def main(argv=None) -> int:
    args = parse_args(argv)
    model_names = (list(models.MODEL_NAMES) if args.model == "all"
                   else [models.canonical_model_name(args.model)])
    dataset_names = list(datasets.NAMES) if args.dataset == "all" else [args.dataset]
    ablation = prompts.get_ablation(args.ablation)

    for model in model_names:
        adapter = models.build_adapter(model)
        adapter.load()
        try:
            for dataset_name in dataset_names:
                run_one(args, adapter, model, dataset_name, ablation)
        finally:
            models.release(adapter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
