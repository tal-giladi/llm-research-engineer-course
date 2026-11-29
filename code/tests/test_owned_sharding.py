"""Tests for llmre.distributed.owned_sharding (09.2 advanced extension, 2026-11-29).

1. Newton-Schulz on row shards is NOT the orthogonalized matrix (the hand example
   of the lesson), while gather-then-orthogonalize and ``Owned`` both reduce
   exactly to 03.4's single-process ``newton_schulz``.
2. LPT assignment: valid, never worse than round-robin on the lesson's examples,
   within Graham's bound of the brute-force optimum, and tight on 3,3,2,2,2.
3. Communication counts: ``Owned`` moves nothing in the optimizer step, the row
   shard placement moves about ``2 (W-1)/W`` of every matrix.
4. Block-aligned bounds cover all rows, cut no block, while the flat split does.
"""

import itertools

import torch

from llmre.distributed.collectives import _chunk_bounds
from llmre.distributed.owned_sharding import (
    block_aligned_bounds,
    blocks_split_by_shards,
    gather_scatter_newton_schulz,
    imbalance,
    lpt_assign,
    newton_schulz_costs,
    optimizer_step_comm_elements,
    owned_muon_orthogonalize,
    rank_loads,
    round_robin_assign,
    shardwise_newton_schulz,
)
from llmre.optim.muon import CUBIC_COEFFS, newton_schulz, orthogonalize_svd

EXACT = dict(steps=30, coeffs=CUBIC_COEFFS, dtype=None)


def test_hand_example_shardwise_is_not_orthogonal():
    G = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    right = orthogonalize_svd(G)
    assert torch.allclose(right, torch.tensor([[2, 1], [-1, 2]], dtype=torch.float64) / 5**0.5, atol=1e-12)
    wrong = shardwise_newton_schulz(G, world_size=2, **EXACT)
    assert torch.allclose(wrong, torch.tensor([[0.5**0.5, 0.5**0.5], [0.0, 1.0]], dtype=torch.float64), atol=1e-9)
    # rows of the shard-wise result are unit length but not orthogonal (cosine 1/sqrt(2))
    gram = wrong @ wrong.T
    assert abs(gram[0, 1].item() - 0.5**0.5) < 1e-9
    assert not torch.allclose(wrong, right, atol=1e-3)


def test_gather_scatter_reduces_to_single_process():
    torch.manual_seed(0)
    G = torch.randn(10, 6, dtype=torch.float64)
    O, moved = gather_scatter_newton_schulz(G, world_size=4, **EXACT)
    assert torch.equal(O, newton_schulz(G, **EXACT))
    # owner (rank 0) holds rows 0..2 of 10; the other 7 rows go there and back
    assert moved == 2 * 7 * 6


def test_owned_equals_single_process_bitwise_bf16():
    torch.manual_seed(1)
    shapes = {"attn.qkv": (16, 48), "attn.proj": (16, 16), "mlp.fc": (64, 16), "mlp.proj": (16, 64)}
    updates = {k: torch.randn(*s) for k, s in shapes.items()}
    costs = newton_schulz_costs(list(shapes.values()))
    owners = dict(zip(shapes, lpt_assign(costs, 2)))
    out, per_rank = owned_muon_orthogonalize(updates, owners, world_size=2)  # default bf16 quintic
    assert sorted(sum(per_rank, [])) == sorted(shapes)
    for k in shapes:
        assert torch.equal(out[k], newton_schulz(updates[k]))


def test_lpt_lesson_examples():
    costs = [4, 7, 4, 5]
    assert rank_loads(costs, round_robin_assign(costs, 2), 2) == [8.0, 12.0]
    owners = lpt_assign(costs, 2)
    assert sorted(rank_loads(costs, owners, 2)) == [9.0, 11.0]
    # Graham's bound is tight for W=2 on 3,3,2,2,2: LPT gives 7, the optimum is 6
    tight = [3, 3, 2, 2, 2]
    assert max(rank_loads(tight, lpt_assign(tight, 2), 2)) == 7.0


def _optimum(costs, w):
    return min(max(rank_loads(costs, a, w)) for a in itertools.product(range(w), repeat=len(costs)))


def test_lpt_within_graham_bound_of_brute_force():
    g = torch.Generator().manual_seed(2)
    for w in (2, 3):
        for _ in range(25):
            costs = torch.randint(1, 20, (6,), generator=g).tolist()
            lpt = max(rank_loads(costs, lpt_assign(costs, w), w))
            opt = _optimum(costs, w)
            assert opt <= lpt <= (4 / 3 - 1 / (3 * w)) * opt + 1e-9


def test_imbalance():
    assert imbalance([5.0, 5.0]) == 1.0
    assert imbalance([12.0, 8.0]) == 1.2


def test_optimizer_comm_counts():
    shapes = [(8, 4), (12, 4)]
    assert optimizer_step_comm_elements(shapes, 4, "owned") == 0
    # rank 0 holds 2 of 8 rows and 3 of 12 rows
    assert optimizer_step_comm_elements(shapes, 4, "shard") == 2 * (6 * 4) + 2 * (9 * 4)
    big = [(1024, 1024)]
    w = 8
    assert optimizer_step_comm_elements(big, w, "shard") == 2 * (w - 1) * 1024 * 1024 // w


def test_block_aligned_vs_flat():
    rows, w, block = 512, 3, 128
    flat = _chunk_bounds(rows, w)
    assert flat == [(0, 171), (171, 342), (342, 512)]
    assert blocks_split_by_shards(flat, block) == 2
    aligned = block_aligned_bounds(rows, w, block)
    assert aligned == [(0, 256), (256, 384), (384, 512)]
    assert blocks_split_by_shards(aligned, block) == 0
    # covers every row exactly once, even with a partial last block and empty ranks
    for rows, w in [(300, 4), (100, 3), (128, 2)]:
        b = block_aligned_bounds(rows, w, block)
        assert b[0][0] == 0 and b[-1][1] == rows
        assert all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))
        assert blocks_split_by_shards(b, block) == 0
