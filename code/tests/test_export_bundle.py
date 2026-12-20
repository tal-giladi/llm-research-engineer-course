"""Lesson 15.1: the demo SFT bundle loads into the reward trainer."""

import torch

from llmre.model.config import GPTConfig
from llmre.model.gpt import GPT
from llmre.preference.train import encode_pairs, read_jsonl, tokenizer_from_merges
from llmre.sft.export_bundle import DEMO_FILES, build_demo_bundle


def test_demo_bundle_round_trips_and_fits_demo_pairs(tmp_path):
    bundle = build_demo_bundle(sft_steps=1, verbose=False)
    path = tmp_path / "sft_bundle.pt"
    torch.save(bundle, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**saved["config"])
    model = GPT(cfg)
    model.load_state_dict(saved["model"])
    tokenizer = tokenizer_from_merges(saved["tokenizer_merges"])
    assert tokenizer.vocab_size == cfg.vocab_size
    for path in DEMO_FILES[:2]:
        assert encode_pairs(read_jsonl(path), tokenizer, cfg)
