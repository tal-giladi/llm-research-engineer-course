# Sliding-window + linear-attention hybrids and the 'Seesaw Effect' on long context

- **Topic ID:** sliding-window-linear-attention-hybrids
- **Status:** REJECT
- **Next review:** n/a
- **Course change:** none
- **Candidates:** C-20261008-04

## Summary

Claims a trade-off between linear-attention and sliding-window components in hybrid long-context models (one improves only at the other's expense) and proposes sliding-window linear attention.

## Evidence

- https://arxiv.org/abs/2610.10114 — single paper, under review.
- https://arxiv.org/abs/2611.33257 — Sliding-Window Gated DeltaNet (daily 2026-11-26), single group.

## What would change the decision

Publication after review plus an independent reproduction of the Seesaw/Matthew framing, or adoption in a released hybrid model; it would then extend 12.5.

Reopen on peer-reviewed publication plus an independent reproduction of the Seesaw effect, or a released hybrid model built on sliding-window + linear attention with published ablations.

## History

- 2026-10-11 — WAIT — single unreviewed paper on a design space (hybrid attention) the course covers in 12.5; not yet settled — weekly/2026-W41.md — candidates C-20261008-04
- 2026-11-29 — REJECT — the Seesaw framing is still a single unreviewed paper after seven weeks; the only new item (SWGDN, 2611.33257) is another single-group variant; 12.5 already teaches linear + full attention hybrids — weekly/2026-W48.md
