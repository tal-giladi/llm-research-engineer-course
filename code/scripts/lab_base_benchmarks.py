"""Lesson 21.2 lab: run standard base-model benchmarks on your own model.

    pip install -e ".[eval]"
    py scripts/capstone.py --save              # once: trains and saves the model
    py scripts/lab_base_benchmarks.py          # the capstone GPT
    py scripts/lab_base_benchmarks.py --hf HuggingFaceTB/SmolLM2-135M   # any HF model, same questions

Each run adds its results to ``reports/base_benchmarks.json`` (read by scorecard.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmre.evaluation.lm_eval_adapter import CourseLM, as_lm_eval_model, load_model
from llmre.evaluation.scorecard import wilson_interval

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "reports" / "base_benchmarks.json"
# task -> (metric, chance level, why)
TASKS = {
    "hellaswag": ("acc_norm", 0.25),  # 4 endings
    "arc_easy": ("acc_norm", 0.25),  # 4 answers in almost every question
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=CODE / "checkpoints" / "capstone.pt")
    ap.add_argument("--hf", help="evaluate this Hugging Face model instead of the capstone")
    ap.add_argument("--limit", type=int, default=200, help="questions per benchmark")
    args = ap.parse_args()

    import lm_eval
    import torch

    lm = None
    if args.hf:
        name = args.hf
        model_kw = dict(model="hf", model_args=f"pretrained={args.hf}", batch_size=8,
                        device="cuda" if torch.cuda.is_available() else "cpu")
    else:
        name = "capstone"
        lm = CourseLM(*load_model(args.ckpt))
        model_kw = dict(model=as_lm_eval_model(lm))

    out = lm_eval.simple_evaluate(
        tasks=list(TASKS), num_fewshot=0, limit=args.limit, bootstrap_iters=0, **model_kw
    )

    rows = []
    print(f"\n{name}: {args.limit} questions per benchmark, 0-shot")
    for task, (metric, chance) in TASKS.items():
        acc = out["results"][task][f"{metric},none"]
        n = out["n-samples"][task]["effective"]
        low, high = wilson_interval(round(acc * n), n)
        rows.append(dict(task=task, metric=metric, score=acc, low=low, high=high, n=n,
                         n_total=out["n-samples"][task]["original"], chance=chance,
                         harness=f"lm-eval {lm_eval.__version__}"))
        print(f"  {task:10s} {metric} = {acc:.3f}   95% [{low:.3f}, {high:.3f}]   chance {chance:.2f}")
    if lm is not None:
        share = lm.n_truncated / lm.n_requests
        rows = [{**r, "truncated": share} for r in rows]
        print(f"  prompts that did not fit in {lm.block_size} tokens: {share:.1%}")

    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    saved[name] = rows
    OUT.write_text(json.dumps(saved, indent=2) + "\n")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
