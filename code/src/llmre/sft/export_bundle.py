"""Lesson 15.1 input: write ``sft_bundle.pt`` (config, model, tokenizer_merges).

Run from code/:  python -m llmre.sft.export_bundle --output sft_bundle.pt

If you already have your own SFT model and tokenizer in memory, save the bundle
with the three-key ``torch.save`` shown in lesson 15.1 instead. This command is
for readers who have no saved SFT run: it builds a TINY stand-in on CPU in about
a minute so the reward-model and PPO commands of Module 15 have a real input:

    1. train the course byte-level BPE tokenizer on the demo preference/RL text
    2. build a small GPT whose block_size fits every formatted demo sequence
    3. SFT it for a few steps with response-only loss on the CHOSEN answers
    4. save {"config", "model", "tokenizer_merges"}

The stand-in is not a useful assistant; it only exercises the pipeline.
All weights are float32 on CPU; ids are int64.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from llmre.model.config import GPTConfig
from llmre.model.gpt import GPT
from llmre.sft.chat_template import SPECIAL_TOKENS, render_with_response_mask
from llmre.sft.masking import build_labels, masked_cross_entropy
from llmre.tokenizer.bpe import BPETokenizer

_DATA = Path(__file__).resolve().parents[3] / "data"
DEMO_FILES = [
    _DATA / "preferences-demo" / "train.jsonl",
    _DATA / "preferences-demo" / "validation.jsonl",
    _DATA / "rl-prompts-demo" / "prompts.jsonl",
]


def _rows(paths):
    rows = []
    for path in paths:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f if line.strip()]
    return rows


def build_demo_bundle(vocab_size=512, n_layer=2, n_head=4, n_embd=64,
                      sft_steps=30, lr=1e-3, seed=0, verbose=True):
    """Return the bundle dict. Every demo sequence fits the context window."""
    torch.manual_seed(seed)
    rows = _rows(DEMO_FILES)
    if not rows:
        raise FileNotFoundError("demo data not found under code/data/")

    texts = [r[k] for r in rows for k in ("prompt", "chosen", "rejected") if k in r]
    tokenizer = BPETokenizer()
    tokenizer.train("\n".join(texts + SPECIAL_TOKENS * 20), vocab_size=vocab_size)

    # Longest full chat (prompt + either answer) decides block_size, plus room for
    # 15.2's generated tokens; rounded up to a multiple of 64.
    def encode_chat(prompt, answer):
        return render_with_response_mask(
            [{"role": "user", "content": prompt},
             {"role": "assistant", "content": answer}], tokenizer.encode)

    longest = max(len(encode_chat(r["prompt"], r.get(k, ""))[0])
                  for r in rows for k in ("chosen", "rejected"))
    block_size = -(-(longest + 128) // 64) * 64

    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=block_size,
                    n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                    dropout=0.0, bias=True)
    model = GPT(cfg)

    sft_rows = [r for r in rows if "chosen" in r]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for step in range(sft_steps):
        r = sft_rows[step % len(sft_rows)]
        ids, mask = encode_chat(r["prompt"], r["chosen"])
        ids = torch.tensor([ids], dtype=torch.long)        # (1, T) int64
        mask = torch.tensor([mask], dtype=torch.long)      # (1, T) int64
        labels = build_labels(ids, mask)                    # (1, T), prompt = ignore
        logits, _ = model(ids)                              # (1, T, V) float32
        loss = masked_cross_entropy(logits[:, :-1], labels[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and (step == 0 or step == sft_steps - 1):
            print(f"sft step {step + 1}/{sft_steps}: response-only loss {loss.item():.3f}")
    model.eval()

    if verbose:
        print(f"tokenizer vocab={tokenizer.vocab_size}, block_size={block_size} "
              f"(longest demo chat {longest} tokens), params={model.num_params():,}")
    return {
        "config": asdict(cfg),
        "model": model.state_dict(),
        "tokenizer_merges": [[a, b, new_id]
                             for (a, b), new_id in tokenizer.merges.items()],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="sft_bundle.pt")
    parser.add_argument("--sft-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    bundle = build_demo_bundle(sft_steps=args.sft_steps, seed=args.seed)
    torch.save(bundle, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
