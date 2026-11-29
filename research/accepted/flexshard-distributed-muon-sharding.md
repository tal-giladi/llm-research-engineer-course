# FlexShard: whole-parameter and block-aligned sharding for distributed Muon and FP8 all-gathers (TorchTitan)

- **Topic ID:** flexshard-distributed-muon-sharding
- **Status:** ADD
- **Next review:** n/a
- **Course change:** lessons/module-09/lesson-02.md (appended 'Advanced extension: optimizer-aware sharding for Muon (added 2026-11-29)'); code/src/llmre/distributed/owned_sharding.py; code/tests/test_owned_sharding.py; code/experiments/owned_sharding_costs.py; quiz/parts/09.2.json (09.2-060 to 09.2-067)
- **Candidates:** C-20261025-01, C-20261113-01, C-20261127-02

## Summary

FSDP2 shards parameters row/column-wise, which conflicts with matrix-whole optimizer steps (Muon) and with blockwise quantization scales. FlexShard adds Owned (one rank owns a whole parameter) and BlockShard (tile-aligned) placements. Taught as an extension of 09.2: why shard-wise Newton-Schulz is wrong, the gather/scatter cost 2(W-1)/W·mn, Owned/BlockShard placements, LPT owner assignment, block-aligned FP8 shards, and the memory arithmetic of the EUROPA 1T run.

## Evidence

- https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/ — up to 79% faster optimizer step for DeepSeek-V3 on 256 H100s vs FSDP-only Muon; up to 20% faster Llama-3 405B step with FP8 block-aligned all-gathers (company claim; re-read 2026-11-29).
- https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/ — EUROPA consortium (Domyn, Fraunhofer IAIS/IIS) pretrains a 951.9B/32.8B-active MoE with Muon on 1,536 GH200 using FlexShard whole-expert ownership; optimizer step 41.7 s -> 2.2 s with Newton-Schulz on GPU; activation offload; per-stream allocator pools; upstreamed fixes https://github.com/pytorch/torchtitan/pull/5352 and https://github.com/pytorch/pytorch/pull/202343 (consortium claims; re-read 2026-11-29).
- https://github.com/meta-pytorch/flex_shard — FlexShard repository (verified 2026-11-29): placements `Shard(i)`, `BucketedBlockShard`, `BucketedOwned`, `BlockShard`, experimental `Fp8BucketedBlockShard`; `DistMuon` step "launches no NCCL kernel"; README calls the library experimental.
- https://arxiv.org/abs/2611.34529 — Yandex AliceAI-Foundation-80B-A3B report, §4.2.2 (verified 2026-11-29): independent distributed Muon under FSDP; MoE tensors split along the expert axis, owner GPU per matrix by longest-processing-time scheduling, Newton-Schulz pipelined with gathers; "approximately halves optimizer-step time in the final training run" (company claim). Candidate C-20261127-02. (The staged record said "about half the optimizer-step time"; the paper says the method halves it.)

## What would change the decision

n/a (added). A later review could extend the section if FlexShard's placements move out of experimental status into FSDP proper, or if a measured comparison of Owned vs layer-wise (Megatron) distributed Muon appears.

## History

- 2026-10-25 — WAIT — the TitanRL part of this candidate was added as 16.4; the FlexShard part adds little beyond 03.4's layer-wise distributed Newton-Schulz and is single-team so far — weekly/2026-W43.md — candidates C-20261025-01
- 2026-11-15 — WAIT — trigger met (independent 1T-scale use with merged upstream fixes); qualifies as a 09.2 extension; budget only — weekly/2026-W46.md — candidates C-20261113-01
- 2026-11-22 — WAIT — still qualifies as a 09.2 extension; this week's one ADD went to the author-approved DSA foundation (queue #1); first in line next week — weekly/2026-W47.md — candidates none new
- 2026-11-29 — ADD — three independent implementations of whole-matrix ownership for distributed Muon (TorchTitan/FlexShard, EUROPA's 1T run with merged upstream fixes, Yandex's LPT-scheduled FSDP version) plus Megatron's layer-wise variant; added as an advanced extension of 09.2 with a CPU simulation and tests — weekly/2026-W48.md — candidates C-20261127-02
