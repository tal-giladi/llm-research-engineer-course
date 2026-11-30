# Staging — things worth considering

Temporary document for the current week. The daily run appends class **A** and **B**
candidates here (full records); the weekly review evaluates them, archives this content into
`weekly/YYYY-Www.md`, and resets this file. Nothing here is course material.

## Candidates

### C-20261130-01 · MXFP8 attention can break causality: shared block scales let masked future tokens change earlier predictions

- **Class:** B
- **Date discovered:** 2026-11-30
- **Date published:** 2026-11-26
- **Source:** https://arxiv.org/abs/2611.36044 (verified)
- **Organization/researchers:** Pushkar Patel, Romit Jain, Tejesh Bhalla (affiliations not shown on the abs page)
- **Category:** quantization
- **What changed:** The authors report that in Transformer Engine's stock MXFP8 attention, a 32-element MX scale block along the sequence dimension of V can mix visible and future (masked) tokens, so a future token changes the shared scale, hence the rounding of earlier values, hence earlier predictions. The causal mask zeroes the attention weight but not the token's influence on quantization (authors).
- **Technical summary:** Their kernel uses token-local scales inside value blocks that straddle the causal boundary and folds those scales into the attention weights, keeping native MXFP8 for both forward matmuls; a causal dequantized-input backward for training and an MXFP8 KV cache for inference. Qwen3-4B-Base at 32K: full-sequence vs prefix top-1 disagreement drops from 0.416% to 0.021% (BF16 reference 0.015%). Qwen3-4B training at 32K: +4.9% throughput, -5.2% peak memory vs BF16. Decode: 3.8-9.9% faster than vLLM FP8 attention + FP8 KV cache at 4K-32K, comparable on Qwen3-14B (all authors' numbers).
- **Why it might matter:** A clean, teachable example that block-scaled formats are not position-local: any quantization scale shared across the sequence axis is an information channel that the causal mask does not close. It also explains a concrete train/prefill vs incremental-decode mismatch. Fits the MX block-format section of the PTQ lesson and the mixed-precision lesson as a "common mistakes" item.
- **Evidence of adoption:** none; single paper, effect demonstrated on released models by the authors only. No Transformer Engine issue or fix located (GitHub API not available this session; not searched further).
- **Major organizations using it:** none
- **Open-source implementation:** none listed on the abs page
- **Paper:** https://arxiv.org/abs/2611.36044
- **Code:** none
- **Relationship to existing course material:** `lessons/module-08/lesson-08.md` (MXFP8 / block-scaled formats, section 2.5); `research/accepted/post-training-quantization-foundation.md`; related but distinct from `research/rejected/native-fp8-training-delta-matching.md` (another block-scaled FP8 attention numerical pitfall; that one is about the softmax-backward delta, not causality).
- **Potential course lesson:** at most a short "common mistakes" note in 08.8 (and possibly 08.3 mixed precision): "a scale block spanning the causal boundary leaks future tokens"; with a tiny hand-worked example of one shared absmax scale.
- **Confidence:** low (mechanism is simple and plausible, effect size is small and only the authors measure it; no code)
- **Recommendation:** monitor; reconsider if Transformer Engine (or another stack) acknowledges or fixes the issue, or code is released and independently reproduced. Weekly review may consider it only as a one-paragraph caveat, not a lesson.
