# Curriculum map & dependency graph

This course is a single continuous story: every module solves a problem created by the one
before it. Use this page to answer, before any lesson, *"what must I understand first?"*

## The spine

```text
Probability ─▶ Cross-entropy ─▶ Language modeling
     │
     ▼
Tokenization ─▶ Attention ─▶ Transformer ─▶ GPT-2
     │
     ▼
Pretraining loop ─▶ GPU systems ─▶ Distributed training ─▶ Scaling ─▶ Data
     │
     ▼
Modern architectures (RoPE/RMSNorm/SwiGLU/GQA/MoE) ─▶ Evaluation
     │
     ▼
SFT ─▶ RLHF (reward model + PPO) ─▶ DPO ─▶ Reasoning RL (GRPO/RLVR)
     │
     ▼
DeepSeek-R1 ─▶ Tool use ─▶ Agents ─▶ Research engineering ─▶ Capstone
```

Two supporting chains feed the spine:

```text
Calculus ─▶ Chain rule ─▶ Gradients ─▶ Jacobians/VJPs ─▶ Backprop ─▶ Autograd
Gradient descent ─▶ SGD ─▶ Momentum ─▶ Adam ─▶ AdamW ─▶ schedules/clipping
```

## Module dependency table

| Module | Depends on | Unlocks | Codebase area |
|---|---|---|---|
| 0 · PyTorch foundations | — | everything | (whole repo) |
| 1 · Probability & LM | 0 | the training loss; evaluation | `evaluation/` |
| 2 · Gradients & backprop | 0, 1 | optimization; understanding autograd | (understanding) |
| 3 · Optimization | 2 | pretraining | `optim/` |
| 4 · Tokenization & data | 0, 1 | model input; data engineering | `tokenizer/`, `data/` |
| 5 · Transformer | 1, 2, 4 | GPT-2 | `attention/`, `model/` |
| 6 · GPT-2 | 5 | pretraining; everything downstream | `model/` |
| 7 · Pretraining infra | 3, 6 | GPU/systems; scaling | `training/` |
| 8 · GPU performance | 6, 7 | distributed; efficient attention | `attention/`, `training/` |
| 9 · Distributed training | 7, 8 | large-scale training; MoE | `distributed/` |
| 10 · Scaling laws | 7 | compute planning | `experiments/` |
| 11 · Data engineering | 4 | pretraining data; contamination in eval | `data/` |
| 12 · Modern architectures | 5, 6, 9 | Llama/DeepSeek-style models; MoE | `model/`, `attention/` |
| 13 · Evaluation | 1, 6, 11 | every experiment; alignment eval | `evaluation/` |
| 14 · SFT | 6, 13 | instruction following; RLHF/DPO | `sft/` |
| 15 · RLHF / DPO | 3, 14 | alignment; reasoning RL | `preference/`, `rl/` |
| 16 · Reasoning RL | 15 | reasoning models | `rl/`, `reasoning/` |
| 17 · Reasoning models | 16 | DeepSeek-R1 analogue | `reasoning/` |
| 18 · Tool use | 6, 14 | agents | `tools/` |
| 19 · Agents & research eng | 18 | capstone | `agents/` |
| 20 · Capstone | all | — | (whole repo) |
| 21 · Final evaluation: the benchmarks that still matter | 13, 18, 19, 20 | model release, comparing models | `evaluation/`, `scripts/scorecard.py` |
| 22 · Parallelism at scale: simulations (practice) | 7, 8, 9, 12 | production layout decisions | `simulations/` (browser, no Python) |

## Paper placement

Papers are introduced exactly where the machinery to understand them exists. The full ordered
list with verified links, prerequisites, and "read this / skip that" guides is on the
[**Paper curriculum**](papers/index.md) page. Rough placement:

- After **3.5 (Muon, added 2026-10-18; was 3.4 until 2026-12-02)**: Muon (Jordan et al.), Old Optimizer, New Norm, Muon is Scalable for LLM Training (Moonlight), Kimi K2 (MuonClip), When Does Muon Actually Win? (paired-budget benchmark). Lesson [3.5](lessons/module-03/lesson-05.md) depends on 2.3, 3.1, 3.2 and 3.3 (section 7 also on 5.2); code `optim/muon.py`.
- After **6 (GPT-2)**: GPT-2, GPT-3.
- After **7–10 (systems/scaling)**: Scaling Laws, Chinchilla, Megatron-LM, ZeRO.
- After **8 (GPU)**: FlashAttention.
- After **8.5 (fused linear cross-entropy, added 2026-10-11)**: Cut Cross-Entropy (Cut Your Losses in Large-Vocabulary Language Models), Liger Kernel; TRL v1.15.0 fused LM head as the production default. Lesson [8.5](lessons/module-08/lesson-05.md) depends on 1.4, 6.1, 8.2 and 8.4; code `training/fused_ce.py`.
- After **8.6 (inference serving, added 2026-11-01)**: Orca (iteration-level scheduling), vLLM / PagedAttention, SGLang (RadixAttention), Sarathi-Serve (chunked prefill), DistServe (prefill/decode disaggregation); RollPacker and AReaL for rollout cost in RL. Lesson [8.6](lessons/module-08/lesson-06.md) depends on 5.2, 5.3, 6.3, 7.4 and 8.2; code `model/serving.py`.
- After **8.7 (speculative decoding, added 2026-11-01 inside 8.6, its own lesson since 2026-11-30)**: Fast Inference via Speculative Decoding (Leviathan et al.), Speculative Sampling (Chen et al.); vLLM's speculative decoding docs. Lesson [8.7](lessons/module-08/lesson-07.md) depends on 6.3 and 8.6; code `model/serving.py` (the speculative functions).
- After **8.8 (post-training quantization, added 2026-11-15 as 8.7, renumbered 2026-11-30)**: GPTQ, Optimal Brain Compression, AWQ, LLM.int8(), SmoothQuant, Microscaling (MX) data formats; vLLM's quantization formats; Kimi K3.1 Pro's MXFP4/MXFP8 QAT release as the QAT contrast. Lesson [8.8](lessons/module-08/lesson-08.md) depends on 5.4, 8.3 and 8.6; code `model/quantize.py`.
- After **12 (architectures)**: RoPE/RoFormer, LLaMA, Llama 3, OLMo 2, Switch Transformers, DeepSeekMoE, DeepSeek-V3.
- After **12.5 (linear/hybrid attention, added 2026-09-27)**: Transformers are RNNs (linear attention), DeltaNet parallelization, Gated DeltaNet, Kimi Linear. Lesson [12.5](lessons/module-12/lesson-05.md) depends on 5.2 and 12.3; code `attention/gated_deltanet.py`.
- After **12.6 (sparse attention / DSA, added 2026-11-22)**: DeepSeek-V3.2 (DeepSeek Sparse Attention: lightning indexer, top-k selection, dense warm-up + sparse training), GLM-5 as the second adopter, Kimi K3.1 Pro's linear + sparse hybrid; DeepSeek-V2 for MLA background. Lesson [12.6](lessons/module-12/lesson-06.md) depends on 1.3, 5.2, 8.6, 12.3 and 12.5; code `attention/sparse.py`.
- After **14 (SFT)**: FLAN, Self-Instruct.
- After **14.4 (SFT data sources and cleaning, added 2026-11-13)**: LIMA, Tulu 3 (Sections 3-4), OLMo 3 (Dolci), Magpie, Persona Hub, Evol-Instruct, OpenThoughts. Lesson [14.4](lessons/module-14/lesson-04.md) depends on 11.1, 11.2, 11.3, 14.1 and 14.2; code `sft/data.py`.
- After **15 (RLHF/DPO)**: InstructGPT, Anthropic HH-RLHF, Constitutional AI, RLAIF, DPO.
- After **15.5 (preference data, added 2026-11-13)**: UltraFeedback, HelpSteer2/HelpSteer3, Tulu 3 (Section 5), The Delta Learning Hypothesis, A Long Way to Go (length correlations), Length-Controlled AlpacaEval, RewardBench 2. Lesson [15.5](lessons/module-15/lesson-05.md) depends on 14.4, 15.1, 15.3 and 15.4; code `preference/data.py`.
- After **16–17 (reasoning)**: Chain-of-Thought, STaR, Let's Verify Step by Step, DeepSeekMath, DeepSeek-R1.
- After **16.4 (GRPO when the generator and trainer disagree: training–inference mismatch, added 2026-10-25)**: Batch size-invariance for policy optimization (decoupled PPO), the vLLM batch-invariance docs and TorchTitan's TitanRL post, Stabilizing RL with LLMs (Qwen), Diagnosing Training Inference Mismatch (zero-mismatch reference), Jackpot, AIS. Lesson [16.4](lessons/module-16/lesson-04.md) depends on 6.3, 7.3, 8.3, 15.2, 16.1 and 16.2; code `rl/mismatch.py`.
- After **16.5 (RL prompt data, added 2026-11-13)**: DeepSeekMath, DeepSeek-R1, Tulu 3 (Section 6), DAPO, Skywork-OR1, POLARIS, IFEval/IFBench, From Accuracy to Robustness (verifier errors), Spurious Rewards, One-shot RLVR. Lesson [16.5](lessons/module-16/lesson-05.md) depends on 14.4, 16.1, 16.2 and 16.3; code `rl/data.py`.
- After **17.4 (logit & on-policy distillation, added 2026-10-04)**: Distilling the Knowledge in a Neural Network, Sequence-Level KD, GKD (on-policy distillation), MiniLLM, Qwen3 strong-to-weak distillation. Lesson [17.4](lessons/module-17/lesson-04.md) depends on 14.2, 15.2, 16.1 and 17.3; code `reasoning/distill.py`.
- After **18–19 (tools/agents)**: Toolformer, Gorilla, ReAct, SWE-agent.

## What "done" means

A module is complete only when you can **explain** it, **derive** the key mathematics,
**implement** it, **test** it, **benchmark** it, **debug** it, **relate** it to a paper, and
say **why** modern LLM systems use it. Track your own level on the
[Readiness matrix](curriculum/readiness-matrix.md).
