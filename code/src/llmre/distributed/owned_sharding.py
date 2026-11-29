"""Optimizer-aware sharding: whole-matrix ownership for Muon, block-aligned shards.

Companion code for the advanced extension of lesson ``09.2 · ZeRO & FSDP``
(``lessons/module-09/lesson-02.md``, added 2026-11-29). It **extends** two
things you already built and changes neither of them:

* ``llmre.distributed.collectives`` (lesson 09.1) — its ``_chunk_bounds`` is the
  even, flat split that ZeRO / FSDP use to shard a tensor. We reuse it as the
  "row shard" placement.
* ``llmre.optim.muon`` (lesson 03.4) — ``newton_schulz`` and
  ``newton_schulz_flops`` are used unchanged. Newton-Schulz needs the **whole**
  matrix, which is exactly why an even flat split is the wrong placement for it.

Three placements are modelled, named as in TorchTitan's FlexShard:

* ``Shard`` — FSDP2's even row split: every rank holds ``~1/W`` of every matrix.
* ``Owned`` — one rank holds a whole matrix (and its momentum). Muon's update for
  that matrix then needs no communication at all.
* ``BlockShard`` — split only on quantization-block boundaries, so a block-wise
  FP8 scale never straddles two ranks.

As everywhere in ``llmre.distributed``, this is a **single-process simulation**:
"ranks" are list indices and "communication" is counted, not performed.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence

import torch

from llmre.distributed.collectives import _chunk_bounds
from llmre.optim.muon import newton_schulz, newton_schulz_flops


# ---------------------------------------------------------------- the problem


def shardwise_newton_schulz(G: torch.Tensor, world_size: int, **ns_kwargs) -> torch.Tensor:
    """The **wrong** way: run Newton-Schulz on each rank's row shard separately.

    This is what you get if each FSDP rank orthogonalizes only the rows it holds.
    Each shard comes out orthogonal *on its own*, but rows from different shards
    are not orthogonal to each other, so the stacked result is not the
    orthogonalized matrix. ``(m, n)`` in, ``(m, n)`` out.
    """
    parts = [G[a:b] for a, b in _chunk_bounds(G.size(0), world_size) if b > a]
    return torch.cat([newton_schulz(p, **ns_kwargs) for p in parts], dim=0)


def gather_scatter_newton_schulz(
    G: torch.Tensor, world_size: int, owner: int = 0, **ns_kwargs
) -> tuple[torch.Tensor, int]:
    """The correct but communicating way under a row-shard placement.

    Every non-owner rank sends its rows of ``G`` to ``owner`` (a gather), the
    owner runs Newton-Schulz on the full matrix, and sends each rank its rows of
    the result back (a scatter). Returns ``(result, elements_moved)`` where
    ``elements_moved`` counts matrix elements crossing between ranks, both ways:
    ``2 * (numel - owner_rows * n)``, about ``2 (W-1)/W * numel``.
    """
    bounds = _chunk_bounds(G.size(0), world_size)
    shards = [G[a:b] for a, b in bounds]               # what each rank holds
    full = torch.cat(shards, dim=0)                     # gather at the owner
    O = newton_schulz(full, **ns_kwargs)
    a, b = bounds[owner]
    remote = G.numel() - (b - a) * G.size(1)            # elements not already on the owner
    return O, 2 * remote


# ------------------------------------------------------ who owns which matrix


def round_robin_assign(costs: Sequence[float], world_size: int) -> list[int]:
    """Owner of item ``i`` is ``i % W``: the naive assignment, blind to cost."""
    return [i % world_size for i in range(len(costs))]


def lpt_assign(costs: Sequence[float], world_size: int) -> list[int]:
    """Longest-processing-time-first: biggest job to the currently least-loaded rank.

    Sort the items from most to least expensive and give each to the rank with
    the smallest total so far (ties: lowest rank id). Graham (1969) proved the
    largest load is at most ``(4/3 - 1/(3W))`` times the best possible. Returns
    ``owners`` with ``owners[i]`` the rank that owns item ``i``.
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    owners = [0] * len(costs)
    heap = [(0.0, r) for r in range(world_size)]       # (load, rank), min-heap
    order = sorted(range(len(costs)), key=lambda i: (-costs[i], i))
    for i in order:
        load, r = heapq.heappop(heap)
        owners[i] = r
        heapq.heappush(heap, (load + costs[i], r))
    return owners


def rank_loads(costs: Sequence[float], owners: Sequence[int], world_size: int) -> list[float]:
    """Total cost on each rank for a given assignment."""
    loads = [0.0] * world_size
    for c, r in zip(costs, owners):
        loads[r] += c
    return loads


def imbalance(loads: Sequence[float]) -> float:
    """``max / mean`` of the per-rank loads: 1.0 is perfect balance.

    The optimizer step ends when the slowest rank finishes, so its time is set by
    the maximum, not the mean.
    """
    mean = sum(loads) / len(loads)
    return max(loads) / mean if mean > 0 else 1.0


def newton_schulz_costs(shapes: Sequence[tuple[int, int]], steps: int = 5) -> list[int]:
    """Newton-Schulz FLOPs per matrix (03.4's ``newton_schulz_flops``)."""
    return [newton_schulz_flops(m, n, steps) for m, n in shapes]


def owned_muon_orthogonalize(
    updates: Mapping[str, torch.Tensor],
    owners: Mapping[str, int],
    world_size: int,
    **ns_kwargs,
) -> tuple[dict[str, torch.Tensor], list[list[str]]]:
    """Simulate Muon's orthogonalization under the ``Owned`` placement.

    Each rank runs Newton-Schulz only on the matrices it owns, on its own full
    copy of the (momentum-blended) update: no gather, no scatter. Returns the
    orthogonalized updates for every matrix and, per rank, the names it handled.
    The result is identical to running ``newton_schulz`` on every matrix in one
    process, because each matrix is still orthogonalized whole and exactly once.
    """
    per_rank: list[list[str]] = [[] for _ in range(world_size)]
    for name in updates:
        per_rank[owners[name]].append(name)
    out: dict[str, torch.Tensor] = {}
    for r in range(world_size):                         # "in parallel" on real hardware
        for name in per_rank[r]:
            out[name] = newton_schulz(updates[name], **ns_kwargs)
    return out, per_rank


def optimizer_step_comm_elements(
    shapes: Sequence[tuple[int, int]], world_size: int, placement: str
) -> int:
    """Elements moved between ranks by Muon's orthogonalization in one step.

    * ``"shard"`` — gather each matrix at an owner and scatter the result back:
      ``2 * (W-1)/W * numel`` per matrix (rounded to whole rows, owner = rank 0).
    * ``"owned"`` — 0: the owner already holds the whole matrix.

    Only the optimizer step is counted. The forward all-gather of the weights and
    the gradient reduction happen under both placements (with ``Owned`` the
    gradient is *reduced* to the owner instead of reduce-scattered).
    """
    if placement == "owned":
        return 0
    if placement != "shard":
        raise ValueError(f"unknown placement {placement!r}")
    total = 0
    for m, n in shapes:
        a, b = _chunk_bounds(m, world_size)[0]
        total += 2 * (m * n - (b - a) * n)
    return total


# ---------------------------------------------------- block-aligned sharding


def block_aligned_bounds(rows: int, world_size: int, block: int) -> list[tuple[int, int]]:
    """``BlockShard``: split ``rows`` among ranks on multiples of ``block`` only.

    Whole blocks are dealt out as evenly as possible (the first ranks get one
    extra block when they do not divide); the last block may be partial. Ranks
    can end up with no rows when there are fewer blocks than ranks.
    """
    n_blocks = -(-rows // block)
    bounds = []
    for a, b in _chunk_bounds(n_blocks, world_size):
        bounds.append((min(a * block, rows), min(b * block, rows)))
    return bounds


def blocks_split_by_shards(bounds: Sequence[tuple[int, int]], block: int) -> int:
    """How many quantization blocks are cut by a shard boundary.

    Each such block has rows on two ranks, so its scale (e.g. the amax of a
    128 x 128 FP8 tile) cannot be computed by one rank alone: either an extra
    collective exchanges partial maxima, or the weights are gathered in BF16.
    """
    cut = 0
    for a, b in bounds[1:]:
        if b > a and a % block != 0:
            cut += 1
    return cut
