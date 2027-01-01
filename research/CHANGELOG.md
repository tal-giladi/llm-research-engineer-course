# Curriculum changelog

How the course evolves. Changes happen at most once a week, only when a development clears the
bar in [the weekly review protocol](research/PROTOCOL-weekly.md). New material extends the
existing lessons; it never replaces them. "No curriculum changes this week" is a normal entry.

## 2027-01-01 (Tal's request, outside the weekly cycle)

- **Added** [22.10 · Practice: post-training memory](lessons/module-22/lesson-10.md) with a new simulation: which models SFT, reward-model training, DPO, GRPO and PPO keep on the GPU, phase by phase, with LoRA/QLoRA, FSDP, offloading and a separate generation engine. The cluster planner (22.9) covers only pretraining and inference.
- **Fixed** the scenario links in every module 22 drill: docsify lowercases them, so settings such as the GPU and the global batch were ignored.

## 2026-12-16 (Tal's request, outside the weekly cycle)

- **Added** module 21, [Final evaluation: the benchmarks that still matter](lessons/module-21/lesson-01.md): six lessons and a module quiz on what current launches report (Terminal-Bench, DeepSWE, AutomationBench, HLE-Diamond, GPQA and others), how to run public benchmarks on your own model, AI-judge error rates, state-graded agent tasks, and a release scorecard. With `llmre/evaluation/lm_eval_adapter.py`, `scorecard.py`, `office_task.py`, four scripts and `tests/test_benchmarks.py`. `capstone.py` gained `--save`.
- **Moved** the parallelism simulations from module 21 to [module 22](lessons/module-22/lesson-01.md). Their content is unchanged. Older logs that say 21.x for a simulation mean 22.x.

## 2026-12-07 (Tal's request, outside the weekly cycle)

- **Moved** the 16.4 extension on score centering (added 2026-11-09) to the follow-up course, where it is now a full lesson: [Frontier LLM Research Engineering 14.5 · Score centering](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-05.md). 16.4 keeps a short "Going further" pointer. Removed here: `code/src/llmre/rl/score_centering.py`, `code/tests/test_rl_score_centering.py`, `code/experiments/rl_score_centering.py` and quiz questions 16.4-013 to 16.4-018.
- **Moved** the two bonus frontier updates, F.1 (MLPerf post-training) and F.2 (Dr. GRPO, DAPO, GVPO), to the follow-up course. It already taught most of them; GVPO is now in [14.1](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-01.md) and the MLPerf benchmark in [14.3](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-03.md). Removed here: `lessons/frontier/`, `code/src/llmre/rl/gvpo.py`, `code/src/llmre/evaluation/pass_at_k.py`, `code/tests/test_frontier_updates.py` and the F.1 and F.2 quiz questions.

## 2026-12-05 (Tal's request, outside the weekly cycle)

- **Moved** the 09.2 extension "optimizer-aware sharding for Muon" (added 2026-11-29) to the follow-up course, where it is now a full lesson: [Frontier LLM Research Engineering 07.6 · Sharding Muon](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-07/lesson-06.md). 09.2 keeps a short "Going further" pointer. Removed here: `code/src/llmre/distributed/owned_sharding.py`, `code/tests/test_owned_sharding.py`, `code/experiments/owned_sharding_costs.py` and quiz questions 09.2-060 to 09.2-067 (ported to the frontier course).

## 2026-W49 (2026-12-02, requested by Tal outside the weekly cycle)

- **Split [03.3](lessons/module-03/lesson-03.md) in two.** Batch-size warmup (former §5 of 03.3) is now its own lesson, **[03.4 · Batch-size warmup (batch ramp)](lessons/module-03/lesson-04.md)**, with its exercise, debugging exercise and Check-yourself questions. Content unchanged; sections renumbered (5.x → x) and 03.3's "Where these sit" and "Tensor shapes" sections became §5 and §6.
- **Renumbered** Muon from 03.4 to **[03.5](lessons/module-03/lesson-05.md)** (file moved from `lesson-04.md` to `lesson-05.md`, content unchanged). Sidebar, "Next" links, cross-references in 09.2, code docstrings and the course outline updated; `experiments/muon_vs_adamw.py` now reads lessons 03.1–03.4 (same text as before the split). Links in older entries and reports were repointed to the moved file.

## 2026-W49 (2026-11-30, requested by Tal outside the weekly cycle)

- **Split [08.6](lessons/module-08/lesson-06.md) in two.** Speculative decoding is now its own lesson, **[08.7 · Speculative decoding: draft, verify, and why it is lossless](lessons/module-08/lesson-07.md)**, with a new section on how it is built on the KV cache (the verify step is a chunked cached forward; rejection is a cache rollback; two caches; it competes with batching for the same idle compute), a cache-through-one-round worked example, an exercise on choosing the draft length, a new debugging exercise (missing rollback) and 2 new quiz questions. 08.6 keeps the KV cache, prefill vs decode, batching and paging, gains a three-sentence explanation of GQA and a paged-cache "code this after reading" task, and now uses the course notation ($T$ context, $T_0$ prompt, $n_{\text{new}}$ generated tokens, $N$ parameters, $T_{\text{cache}}$/$T_{\text{new}}$ for chunks, $\gamma$ draft length). Nothing was removed.
- **Renumbered** post-training quantization from 08.7 to **[08.8](lessons/module-08/lesson-08.md)** (file moved from `lesson-07.md` to `lesson-08.md`, content unchanged). Sidebar, "Next" links, cross-references, code docstrings and quiz ids updated. In `serving.py` the cache length is now named `T` and the chunk length `T_new`, matching the lessons; behaviour unchanged.

## 2026-W48 (2026-11-29, weekly review)

- Added **an advanced extension on optimizer-aware sharding for Muon to [09.2](lessons/module-09/lesson-02.md)**: why Newton-Schulz on FSDP row shards is not Muon's update, worked by hand on a 2×2 shear; what the gather-and-scatter workaround costs ($2\frac{W-1}{W}$ of every matrix per step); the Shard, Owned and BlockShard placements of TorchTitan's FlexShard; assigning whole matrices to ranks with longest-processing-time first and Graham's $\tfrac43 - \tfrac1{3W}$ bound; block-aligned shards for FP8 all-gathers; and the memory arithmetic of EUROPA's 951.9B Muon run, with Yandex's AliceAI report as an independent implementation. With `code/src/llmre/distributed/owned_sharding.py`, `code/tests/test_owned_sharding.py` and `code/experiments/owned_sharding_costs.py`, plus 8 quiz questions. Sections 1–6 of 09.2 and all existing code are unchanged. [Review](research/weekly/2026-W48.md).

## 2026-W47 (2026-11-22, weekly review)

- Added **[12.6 · Sparse attention: DeepSeek Sparse Attention (lightning indexer + top-k)](lessons/module-12/lesson-06.md)**: why dense attention costs $O(T^2)$ and what sparsity can and cannot remove; the lightning indexer score and top-k key selection, worked by hand on four tokens; training the indexer by KL to the head-summed attention (dense warm-up, then sparse training with a detached input); a from-scratch `DSAttention` that reduces exactly to 12.3's GQA when nothing is dropped; DeepSeek-V3.2's per-layer cost at 4K-128K context (about 11× fewer prefill and 13× fewer decode multiply-adds at 128K, no saving in KV storage); and GLM-5 and Kimi K3.1 Pro as further adopters. With `code/src/llmre/attention/sparse.py`, `code/tests/test_sparse_attention.py` and `code/experiments/dsa_indexer_warmup.py`. No existing lesson or code was changed. [Review](research/weekly/2026-W47.md).

## 2026-W46 (2026-11-15, weekly review)

- Added **[08.7 · Post-training quantization: int8/int4 weights, scales, GPTQ and AWQ](lessons/module-08/lesson-07.md)**: integer grids with scales and zero-points at per-tensor, per-channel and per-group granularity; why the objective is the layer output error with $H = X^\top X$; GPTQ's column-by-column error compensation and AWQ's activation-aware channel scaling, each derived and worked by hand; the MXFP4 block format; post-training quantization vs quantization-aware training; bytes per weight and when a 4-bit model is faster. Code `code/src/llmre/model/quantize.py`, tests `code/tests/test_quantize.py`, experiment `code/experiments/ptq_gpt.py`.
- Added dated real-world examples from the Kimi K3.1 Pro model card: QAT in [08.7](lessons/module-08/lesson-07.md), a linear + sparse attention hybrid in [12.5](lessons/module-12/lesson-05.md), joint multi-domain RL in [17.4](lessons/module-17/lesson-04.md)'s multi-teacher extension.

## 2026-W46 (2026-11-14, requested by Tal outside the weekly cycle)

- Added **batch-size warmup (batch ramp) as §5 of [03.3](lessons/module-03/lesson-03.md)**: the gradient noise scale $B_{\text{simple}} = \operatorname{tr}(\Sigma)/\lVert G\rVert^2$ and the step/compute trade of McCandlish et al. 2018, worked by hand; the two-batch-size estimator; documented schedules (GPT-3, Gopher, Llama 3 405B, DeepSeek-V3, Merrill et al. 2025); implementing the ramp with gradient accumulation and a token-based learning-rate schedule; learning-rate rescaling; cost and common mistakes, plus an exercise, a debugging exercise and Check-yourself questions. With `llmre/optim/batch_schedule.py`, two tests in `tests/test_optim.py` and `experiments/noise_scale_toy.py`. Sections 1–4 are unchanged; later sections were renumbered and the lesson title gained ", batch ramp".

## 2026-W46 (2026-11-13, requested by Tal outside the weekly cycle)

- Added **post-training data lessons at the end of Modules 14-16**: [14.4 · Where SFT data comes from, and how to build a clean set](lessons/module-14/lesson-04.md), [15.5 · Where preference data comes from, and how to build it](lessons/module-15/lesson-05.md) and [16.5 · Where RL prompts come from, and how to build a verifiable set](lessons/module-16/lesson-05.md). Each lists the current public datasets with licenses (checked 2026-11-13), builds the data from scratch, and runs a lab on real Hugging Face data whose measured results are in the lesson. With `llmre/sft/data.py`, `llmre/preference/data.py`, `llmre/rl/data.py`, `tests/test_posttrain_data.py` and `scripts/lab_{sft,preference,rl}_data.py`. Existing lessons are unchanged except their "Next" links; no lesson was renumbered.

## 2026-W46 (2026-11-09, requested by Tal outside the weekly cycle)

- Added **an advanced extension on score centering to [16.4](lessons/module-16/lesson-04.md)**: the drift/signal split of the off-policy policy gradient, why group centering leaves drift at each prefix, top-k tail reconstruction, composition with importance weights, and when each correction fits. With `llmre/rl/score_centering.py`, `tests/test_rl_score_centering.py` and `experiments/rl_score_centering.py`. `mismatch.py` and the existing lesson text are unchanged. [Topic](research/accepted/rl-score-centering.md).

## 2026-W45 (2026-11-08)

- Added **[17.4 · Advanced extension: multi-teacher on-policy distillation](lessons/module-17/lesson-04.md)**: merging domain-specialist teachers into one student by routing each prompt to its domain's teacher. Covers the MOPD loss written as an RL advantage (the teacher–student log-ratio, as in MiMo-V2-Flash), with a proof that its expected gradient is 17.4's reverse-KL gradient; the truncated importance weight from 16.4; and how per-token vs per-sequence loss averaging decides which domain the student learns. An exact two-domain toy shows a single teacher losing the other domain and a token-averaged loss starving the short-answer domain. Also covers TRL's `AsyncDistillationTrainer` with its per-teacher metrics, and Open-MOPD's diagnosis. With `llmre/reasoning/mopd.py`, `tests/test_mopd.py` and `experiments/mopd_two_domains.py`. Sections 1–7 of 17.4 and `distill.py` are unchanged. [Review](research/weekly/2026-W45.md).

## 2026-W44 (2026-11-01)

- Added **[08.6 · Inference serving: KV cache, prefill vs decode, batching, speculative decoding](lessons/module-08/lesson-06.md)**: the KV cache built from scratch for the course GPT and checked against the 06.3 loop; why prefill is compute-bound and decode memory-bound (08.2's roofline), and why batching amortizes the weights but not the cache; continuous (iteration-level) batching; paged KV memory with block tables; lossless draft-and-verify speculative decoding with its proof and speedup formula; serving metrics; and why rollout generation dominates RL post-training cost. With `llmre/model/serving.py`, `tests/test_serving.py` and `experiments/serving_costs.py`. Extends 06.3 and 08.2; `GPT.generate` is unchanged and stays the reference. [Review](research/weekly/2026-W44.md).

## 2026-W43 (2026-10-25)

- Added **[16.4 · Training–inference mismatch: when on-policy RL is secretly off-policy](lessons/module-16/lesson-04.md)**: why the inference engine that samples rollouts and the trainer that updates the policy assign different probabilities to the same tokens with the same weights (reduction order, batch-dependent kernels, precision, sampling transforms, MoE routing); batch variance and batch-invariant kernels (vLLM, TorchTitan's TitanRL); measuring the mismatch (log-ratio statistics, K3); and correcting it with the decoupled three-policy GRPO objective, truncated importance sampling and rejection. An exactly solvable toy shows the uncorrected update converging to the wrong policy, and why importance weights cannot fix top-k/top-p truncation. With `llmre/rl/mismatch.py`, `tests/test_rl_mismatch.py` and `experiments/rl_mismatch.py`. Extends 16.1–16.3; `grpo_objective` is unchanged. [Review](research/weekly/2026-W43.md).

## 2026-W42 (2026-10-18)

- Added **[03.4 · Muon: orthogonalized momentum for weight matrices](lessons/module-03/lesson-05.md)**: the SVD and spectral norm, why the steepest step for a weight matrix under the spectral norm is its orthogonal factor $UV^\top$, Newton-Schulz iterations that compute it with matrix multiplications only (worked by hand), the Muon/AdamW parameter split, MuonClip's QK-Clip, the compute and memory cost, and what an independent budget-matched benchmark says about equal-data vs equal-time wins. With `llmre/optim/muon.py`, `tests/test_muon.py` and `experiments/muon_vs_adamw.py`. Extends 03.1–03.2; AdamW stays the course default and nothing is replaced. [Review](research/weekly/2026-W42.md).

## 2026-W41 (2026-10-11)

- Added **[08.5 · Fused linear cross-entropy: the loss without the logits](lessons/module-08/lesson-05.md)**: computing the LM-head cross-entropy, its gradients, and per-token log-probs and entropy without ever building the $(B, T, V)$ logits tensor. Two schemes: row-chunked with gradients in the forward pass (Liger Kernel) and vocabulary-tiled with an online logsumexp (Cut Cross-Entropy). With `llmre/training/fused_ce.py` and `tests/test_fused_ce.py`. Extends 08.4's online softmax; the plain `lm_head` + `F.cross_entropy` loss of 06.1 stays the reference. [17.4](lessons/module-17/lesson-04.md) gains a dated extension noting that TRL v1.15.0 now uses a fused LM head by default. [Review](research/weekly/2026-W41.md).

## 2026-W40 (2026-10-04)

- Added **[17.4 · Logit distillation: forward vs reverse KL & on-policy distillation](lessons/module-17/lesson-04.md)**: matching the teacher's full next-token distribution (forward KL covers modes, reverse KL seeks one, generalized JSD in between) and on-policy distillation, where the student generates and the teacher grades every token. With `llmre/reasoning/distill.py` and `tests/test_distill.py`. Extends 17.3's sequence-level distillation; nothing replaced. [Review](research/weekly/2026-W40.md).

## 2026-W39 (2026-09-27)

- Added **[12.5 · Linear attention, Gated DeltaNet & hybrid stacks](lessons/module-12/lesson-05.md)**: linear attention as an RNN, the (gated) delta rule, and the 3:1 hybrid layouts of Qwen3-Next and Kimi Linear, with `llmre/attention/gated_deltanet.py` and `tests/test_gated_deltanet.py`. Extends 12.3 (GQA); nothing replaced. [Review](research/weekly/2026-W39.md).

## 2026-09-26 — before the weekly system

- Added **Frontier updates** (bonus): [F.1 · MLPerf post-training / RLVR as a benchmark](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-03.md) and [F.2 · GRPO fixes: Dr. GRPO, DAPO, GVPO](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-01.md), with `llmre/evaluation/pass_at_k.py` and `llmre/rl/gvpo.py`. Added directly at the author's request, before this review process existed; recorded retroactively in the registry.
