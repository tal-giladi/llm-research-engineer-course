# On-policy distillation variants: co-evolving teacher (DCE/SRCL) and same-family scaling laws

- **Topic ID:** on-policy-distillation-variants
- **Status:** REJECT
- **Next review:** n/a
- **Course change:** none (the base technique is taught in lesson 17.4)
- **Candidates:** C-20260928-02, C-20261001-02, C-20261008-01, C-20261010-01, C-20261011-04, C-20261012-02, C-20261013-02, C-20261014-03, C-20261015-04, C-20261024-01, C-20261101-01, C-20261102-03, C-20261103-04, C-20261104-04, C-20261106-03, C-20261111-01

## Summary

Two specific extensions of on-policy distillation: a teacher that improves alongside the student over recursive rounds plus training on shorter verified rewrites (DCE + SRCL), and a scaling study claiming peak student quality improves with teacher scale only up to about the student's own scale.

## Evidence

- https://arxiv.org/abs/2609.30652 — DCE/SRCL, single paper; compared only against an on-policy self-distillation baseline, not GRPO/DAPO.
- https://arxiv.org/abs/2609.32722 — same-family on-policy distillation scaling properties; single paper, no code confirmed.
- https://arxiv.org/abs/2610.07874 — NP-OPD (NAVER AI Lab): negative-policy rollouts for OPD; single paper (C-20261008-01).
- https://arxiv.org/abs/2610.09639 — 'on-policy distillation teaches new skills but not new knowledge'; bears on 17.4's KL-direction discussion; single paper, no code.
- https://arxiv.org/abs/2610.11659 — DIAL-OPD: learned value-weighted token selection for OPD; single paper.
- https://arxiv.org/abs/2610.13205 — relative-policy-difference transfer; single paper.
- https://arxiv.org/abs/2610.11291 — Semi-OPD: offline student rollouts often match or beat on-policy; single paper, no code; directly tests an assumption of 17.4.
- https://arxiv.org/abs/2609.36642 — PR-OPD: hidden-state alignment explains privileged self-distillation; code released.
- https://arxiv.org/abs/2610.19789 — 132-run (~12k GPU-hour) reality check: no self-distillation method consistently beats GRPO in agentic RL; argues for skepticism toward the whole cluster.
- Daily C-class lines: BranchOPD, CriticOPD (https://arxiv.org/abs/2610.20572).
- https://arxiv.org/abs/2610.31563 — AOPD: advantage-weighted teacher-following estimated from standard rollouts; no code (W43).
- https://arxiv.org/abs/2610.38681 — WISD: weakening-induced on-policy self-distillation (MIT HAN Lab authors, code released); single paper, no reproduction (W44). Multi-teacher OPD is tracked separately in deferred/multi-teacher-on-policy-distillation.md.
- https://arxiv.org/abs/2610.38160 — ATI-OPD: teacher rewrites the earliest high-disagreement segment, persistent-divergence loss masking; no code.
- https://arxiv.org/abs/2610.38637 — TESD: reward-driven teacher evolution in on-policy self-distillation; no code.
- https://arxiv.org/abs/2611.03133 — SPTA: teacher adapted by RLVR to the student's rollout prefixes before OPD; no code.
- https://arxiv.org/abs/2611.06542 — EvoOPD: evolving bank of privileged-information feedback strategies for black-box-teacher OPD; no code.
- https://arxiv.org/abs/2611.11450 — mismatch budget for OPD: OPD tolerates more rollout mismatch (FP8, async) than GRPO up to a budget; prefix shift under weight noise is not fixed by per-token correction (authors; code https://github.com/benyucong/train-inference-mismatch-opd). Cross-reference for 16.4/17.4 if reproduced.

## What would change the decision

Independent reproduction of the teacher-scale saturation result, or adoption of a co-evolving-teacher loop in a public training stack or technical report, would make either a short extension of 17.4.

Synthesis 2026-11-29. The live, adopted parts of OPD are in the course (17.4 single-teacher OPD, 17.4 multi-teacher extension). The rest of the family splits into four mechanisms (teacher adaptation, teacher intervention, feedback/token selection, scaling and data regime), each with only single-paper evidence. Reopen a specific variant only with an independent reproduction or adoption in a public training stack or model report; open it as a new, mechanism-named topic rather than reviving this umbrella file. This week's further variants (Muted Distillation 2611.28445, VOPD 2611.30325, CARE-OPD 2611.34756, Uni-MOPD 2611.34397, rollout reuse 2611.26803, DWE 2611.27131) stay as C-class lines.

## History

- 2026-10-04 — WAIT — single-paper variants of a technique now taught in 17.4; no reproduction or adoption — weekly/2026-W40.md — candidates C-20260928-02, C-20261001-02
- 2026-10-11 — WAIT — three more single-paper OPD variants this week confirm an active cluster, but none is reproduced or adopted; next review date unchanged — weekly/2026-W41.md — candidates C-20261008-01, C-20261010-01, C-20261011-04
- 2026-10-18 — WAIT — four more single papers, and a large controlled study finding no variant consistently beats GRPO; the cluster is active but less settled than before; Semi-OPD noted for 17.4 if reproduced; next review date unchanged — weekly/2026-W42.md — candidates C-20261012-02, C-20261013-02, C-20261014-03, C-20261015-04
- 2026-10-25 — WAIT — a tenth single-paper OPD variant, no code or reproduction; cluster still unconverged; next review date unchanged — weekly/2026-W43.md — candidates C-20261024-01
- 2026-11-01 — WAIT — an eleventh single-paper OPD variant (self-distillation from a weakened copy); code released but no reproduction; next review date unchanged — weekly/2026-W44.md — candidates C-20261101-01
- 2026-11-08 — WAIT — four more single-paper variants without code or reproduction (now fifteen); the multi-teacher branch was promoted separately this week; at the 2026-11-29 review resolve the family with a synthesis (group by mechanism: teacher adaptation, teacher intervention, feedback selection, scaling) and REJECT variants that have stayed unreproduced, instead of accumulating entries — weekly/2026-W45.md — candidates C-20261102-03, C-20261103-04, C-20261104-04, C-20261106-03
- 2026-11-15 — WAIT — an OPD robustness study (not a variant) folded in for the 2026-11-29 synthesis; single paper with code; date unchanged — weekly/2026-W46.md — candidates C-20261111-01
- 2026-11-29 — REJECT — resolved with the synthesis W45 asked for: sixteen single-paper variants grouped by mechanism (teacher adaptation: DCE/SRCL, TESD, SPTA; teacher intervention: ATI-OPD, BranchOPD, CriticOPD; feedback/token selection: DIAL-OPD, AOPD, NP-OPD, EvoOPD, WISD, PR-OPD; scaling and data regime: same-family scaling, Semi-OPD, skills-not-knowledge, mismatch budget); none has been reproduced or adopted, and a 132-run study found no self-distillation variant consistently beating GRPO; the adopted branch (MOPD) is already in 17.4 — weekly/2026-W48.md
