# Convergence bounds for asynchronous GRPO under stale rollouts (GMC-GRPO)

- **Topic ID:** async-grpo-staleness-convergence
- **Status:** REJECT
- **Next review:** n/a
- **Course change:** none
- **Candidates:** C-20261002-02

## Summary

A convergence bound for GRPO-style updates with rollout staleness that separates estimator variance from bias, and group-mass capping as an alternative to ratio clipping, improving the delay term from O(eps^-4) to O(eps^-2).

## Evidence

- https://arxiv.org/abs/2610.01896 — single paper; Qwen3 experiments by the authors; no code confirmed.
- https://arxiv.org/abs/2610.01896 — GMC-GRPO paper; no code link found in search 2026-11-29. Related practical work exists (NeMo RL async GRPO with age-based eviction; VCPO https://arxiv.org/abs/2602.17616 with code; collapse scaling laws https://arxiv.org/abs/2607.01083) but none adopts group-mass capping.

## What would change the decision

Code plus adoption in an async RL stack (verl, OpenRLHF, TRL, Megatron RL) or an independent reproduction under large staleness; home would be F.1 section 2.4.

Reopen on released code plus adoption in verl/OpenRLHF/TRL/NeMo RL, or an independent reproduction under large staleness. A broader 'asynchronous RL staleness' topic would be a new candidate, not this one.

## History

- 2026-10-04 — WAIT — fits an existing section well, but single paper without code or adoption — weekly/2026-W40.md — candidates C-20261002-02
- 2026-11-29 — REJECT — single theory paper, no code after eight weeks and no stack adoption; the practical side of stale rollouts (truncated IS, staleness limits) is already taught in 16.4 and F.1 — weekly/2026-W48.md
