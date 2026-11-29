"""Who owns which matrix? Owned-placement Muon on the course GPT (09.2 extension).

Builds the course GPT at GPT-2-small shape (12 layers, C = 768; no training),
takes the matrices Muon would update (03.4's ``split_params_for_muon``), and for
W = 2, 4, 8, 16 simulated ranks prints:

* the Newton-Schulz load imbalance (max / mean FLOPs per rank) for a naive
  round-robin assignment and for LPT (``lpt_assign``);
* the elements Muon's optimizer step moves between ranks under FSDP's row
  shards (gather + scatter) versus under ``Owned`` (zero).

It then checks, on a small GPT, that orthogonalizing under ``Owned`` gives the
same tensors as the single-process ``newton_schulz``.

    cd code && PYTHONPATH=src python experiments/owned_sharding_costs.py

CPU only, a few seconds.
"""

from __future__ import annotations

import torch

from llmre.distributed.owned_sharding import (
    imbalance,
    lpt_assign,
    newton_schulz_costs,
    optimizer_step_comm_elements,
    owned_muon_orthogonalize,
    rank_loads,
    round_robin_assign,
)
from llmre.model.config import GPTConfig
from llmre.model.gpt import GPT
from llmre.optim.muon import newton_schulz, split_params_for_muon


def muon_shapes(cfg: GPTConfig) -> list[tuple[int, int]]:
    with torch.device("meta"):
        model = GPT(cfg)
    muon, _ = split_params_for_muon(model)
    return [tuple(p.shape) for p in muon]


def main() -> None:
    cfg = GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768)
    shapes = muon_shapes(cfg)
    numel = sum(m * n for m, n in shapes)
    costs = newton_schulz_costs(shapes)
    print(f"GPT-2 small: {len(shapes)} Muon matrices, {numel / 1e6:.1f}M elements, "
          f"{sum(costs) / 1e9:.1f} GFLOP of Newton-Schulz per step")
    print(f"{'W':>3} {'round-robin':>12} {'LPT':>6} {'shard: elements moved':>22} {'owned':>6}")
    for w in (2, 4, 8, 16, 64):
        rr = imbalance(rank_loads(costs, round_robin_assign(costs, w), w))
        lpt = imbalance(rank_loads(costs, lpt_assign(costs, w), w))
        moved = optimizer_step_comm_elements(shapes, w, "shard")
        owned = optimizer_step_comm_elements(shapes, w, "owned")
        print(f"{w:>3} {rr:>12.3f} {lpt:>6.3f} {moved / 1e6:>19.1f} M {owned:>6}")

    small = GPTConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2, n_embd=32)
    torch.manual_seed(0)
    muon, _ = split_params_for_muon(GPT(small))
    updates = {f"m{i}": torch.randn_like(p) for i, p in enumerate(muon)}
    costs = newton_schulz_costs([tuple(u.shape) for u in updates.values()])
    owners = dict(zip(updates, lpt_assign(costs, 3)))
    out, per_rank = owned_muon_orthogonalize(updates, owners, world_size=3)
    same = all(torch.equal(out[k], newton_schulz(u)) for k, u in updates.items())
    print(f"small GPT, 3 ranks owning {[len(r) for r in per_rank]} matrices: "
          f"identical to single-process Newton-Schulz: {same}")


if __name__ == "__main__":
    main()
