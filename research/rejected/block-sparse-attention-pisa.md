# PISA: hierarchical block-sparse attention with O(N log N) scoring

- **Topic ID:** block-sparse-attention-pisa
- **Status:** REJECT
- **Next review:** n/a
- **Course change:** none
- **Candidates:** C-20260928-01, C-20261109-01

## Summary

Replaces exhaustive query-block/key-block scoring in block-sparse attention with a coarse-to-fine pyramid top-K selection over O(log N) levels, with fused Triton kernels for training and inference.

## Evidence

- https://arxiv.org/abs/2609.31093 — single paper; no code confirmed, no reproduction, no serving-stack adoption.
- https://arxiv.org/abs/2611.07232 — RecSA: tree-summarized KV cache, O(log L) per-query selection, extrapolation to 1M-2M tokens from a 32K-trained Qwen3-4B (authors' numbers; no code).

## What would change the decision

Public code plus an independent reproduction, or adoption in a serving or training stack. Learned/top-k block-sparse attention in general (also seen in the Qwen3.8-Next report and TLX block-sparse variant) would be reviewed together with deferred/sparse-attention-decoding-ffd.md as one possible 12.5 extension.

Reopen on public code plus an independent reproduction, or adoption of hierarchical block selection in vLLM/SGLang or a released model.

## History

- 2026-10-04 — WAIT — single unreproduced paper in a crowded sparse-attention space — weekly/2026-W40.md — candidates C-20260928-01
- 2026-11-15 — WAIT — RecSA joins as a second hierarchical-selection paper; no code; to be re-judged against the DSA foundation once it exists; date unchanged — weekly/2026-W46.md — candidates C-20261109-01
- 2026-11-29 — REJECT — re-judged against the new 12.6 DSA foundation as the 2026-11-08 scope decision asks: no public code, no reproduction and no stack adoption after nine weeks; the hierarchical-selection idea adds little beyond 12.6's indexer + top-k at teaching level — weekly/2026-W48.md
