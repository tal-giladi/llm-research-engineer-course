---
id: "21.9"
module: 21
minutes: 5
practice_minutes: 60
prerequisites: ["07.4", "08.6", "08.7", "08.8", "09.3", "21.1", "21.2", "21.3", "21.4", "21.5", "21.6", "21.7", "21.8"]
objectives:
  - Plan a training run end to end, from cluster and model to a layout that fits, its step time, MFU, wall time and cost.
  - Use the layout search, and explain why the winning layout wins.
  - Size an inference deployment from TP, precision, batch, target load and cost per token.
volatility: implementation
sources:
  - title: "The Llama 3 Herd of Models (arXiv 2407.21783), Table 4: 405B parallelism layouts and BF16 MFU"
    url: https://arxiv.org/abs/2407.21783
  - title: "DeepSeek-V3 Technical Report (arXiv 2412.19437): PP16, EP64, ZeRO-1, FP8 training"
    url: https://arxiv.org/abs/2412.19437
  - title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473)"
    url: https://arxiv.org/abs/2104.04473
  - title: "vLLM documentation: parallelism and scaling"
    url: https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
last_verified: "2026-12-06"
---

# 21.9 · Practice: the cluster planner

These drills put every axis together, the way a production run is planned: pick the cluster, the model and the workload, then decide every parallelism, memory, precision, overlap and reliability setting together. They cover both training and inference.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-03">09.3</a> §6 "Putting the axes together", <a href="#/lessons/module-07/lesson-04">07.4 · Throughput, FLOPs, MFU, memory accounting</a>, <a href="#/lessons/module-08/lesson-06">08.6 · Inference serving</a>, <a href="#/lessons/module-08/lesson-07">08.7 · Speculative decoding</a>, <a href="#/lessons/module-08/lesson-08">08.8 · Quantization</a>, and 21.1–21.8.</p>
<p><strong>You will practice:</strong> making the full set of layout decisions a production run needs, and checking each one against the cost it adds.</p>
</div>

[Simulation: Cluster planner](../../simulations/cluster-planner/index.html)

What the planner covers. For training: GPU type and count, sequence length, global and micro-batch, TP + sequence parallelism, CP, PP with schedule and virtual stages, EP and expert-TP, ZeRO 0–3, recompute, matmul precision, optimizer state, gradient dtype, fused cross-entropy, overlap of each axis, MoE imbalance and capacity, checkpoint storage, async checkpointing, restart time and failure rate. For inference: TP, PP, attention-DP with expert parallelism, weight and KV precision, prompt and output length, concurrency, speculative decoding and target load. Every model and GPU number can be edited.

Ranks are laid out in Megatron order (TP innermost, then CP, DP and PP). The layout table shows which link each group runs over.

## Training drills

### 1. Too few micro-batches, in a full run

[Open: Llama 3.1 70B on 1,024 H100s, global batch 256](../../simulations/cluster-planner/index.html?model=llama3-70b&gpu=H100-SXM&gpus=1024&tp=8&pp=8&schedule=1f1b&vpp=1&seq=8192&globalBatch=256)

Read the warnings and "micro-batches / step", then double the GPUs to 2,048.

<details><summary>Answer</summary>

DP = 1024 / (8 × 8) = 16, so $m$ = 256 / 16 = **16** micro-batches for 8 stages. That is under the $4 \times PP$ guideline, and the planner warns. At 2,048 GPUs DP doubles and $m$ halves to **8**, so the bubble grows and the extra GPUs buy much less than 2×. A fixed global batch caps how far you can scale data parallelism under PP. The fixes are a larger global batch (if the optimizer tolerates it), less PP (more TP or CP), or an interleaved or zero-bubble schedule.
</details>

### 2. Replay a published layout: Llama 3 405B

[Open: 16,384 H100s, TP 8, PP 16, interleaved, 8k sequence, 16M-token batch](../../simulations/cluster-planner/index.html?model=llama3-405b&gpu=H100-SXM&gpus=16384&tp=8&pp=16&schedule=interleaved&vpp=2&seq=8192&globalBatch=2048&recompute=none)

Does it fit? Try selective, then full recompute.

<details><summary>Answer</summary>

With no recompute the first stage needs about **126 GB**, because interleaved 1F1B keeps about 1.5 × PP micro-batches of activations alive there. Selective recompute brings it to about **93 GB**, still too much. Full recompute brings it to about **33 GB** and fits, at about **27% MFU**. Without the memory problem the step would run near 36%. Meta reports **38–43%** BF16 MFU for this layout (Table 4 of the paper). The gap is about the model, not the run: this planner stores every activation in BF16 and has no stage rebalancing or memory tricks. When a real layout lands just past "does not fit", read it as "needs engineering", not "impossible".
</details>

### 3. Let the search choose

[Open: Llama 3.1 70B on 256 H100s, 8k sequence, batch 512](../../simulations/cluster-planner/index.html?model=llama3-70b&gpu=H100-SXM&gpus=256&seq=8192&globalBatch=512)

Click "Find the fastest layouts that fit", then load the top row and read its layout table.

<details><summary>Answer</summary>

The top rows keep the TP × CP group within 8 GPUs (one NVLink domain), use PP to cut memory, and keep DP small enough that there are many micro-batches per step. They do not use TP 16 or ZeRO-3 across nodes. Load a row near the bottom and compare where its step time goes. The search keeps only layouts that fit and ranks them by modelled tokens/s, so near-ties are not meaningful. Treat the top few as candidates to benchmark for real.
</details>

### 4. An MoE run: DeepSeek-V3-style

[Open: DeepSeek-V3 on 2,048 H100s, PP 16, EP 64, no TP, FP8](../../simulations/cluster-planner/index.html?model=deepseek-v3&gpu=H100-SXM&gpus=2048&tp=1&pp=16&schedule=1f1b&vpp=1&ep=64&seq=4096&globalBatch=15360&precision=fp8&recompute=selective&epOverlap=0.9)

DeepSeek reports this shape on 2,048 H800s: PP 16, EP 64, ZeRO-1, no TP. What does this model need to fit it?

<details><summary>Answer</summary>

Weights and optimizer state are small per GPU, because EP 64 spreads 671B parameters. Activations are the problem: with selective recompute the first stage still needs far more than 80 GB, because the model stores MLA's full Q/K/V and the token dispatch buffers. Full recompute fits. DeepSeek instead recomputes only specific parts (RMSNorm, MLA up-projections), stores some activations in FP8, and hides the all-to-all under compute with DualPipe. None of those are in this planner. The drill shows which levers a real MoE run has to pull, and why "EP all-to-all hidden" has to be close to 100% for this design to work.
</details>

### 5. Wall time, failures and cost

Back on drill 2 with full recompute, read the reliability block. Then set the failure rate to 2× and turn async checkpointing off.

<details><summary>Answer</summary>

At 16k GPUs the cluster fails every few hours. The planner multiplies tokens/s by goodput to get wall time, so the same layout costs millions of dollars more when goodput drops. Training throughput and reliability decisions add up in the same total, which is why [21.8](lesson-08.md) belongs in the plan.
</details>

## Inference drills

Switch "What are you planning?" to **Inference deployment**.

### 6. Serving Llama 3.1 70B: TP and precision

[Open: TP 4, FP8 weights and KV](../../simulations/cluster-planner/index.html?mode=infer&model=llama3-70b&gpu=H100-SXM&itp=4&weightBits=8&kvBits=8&batch=64)

Compare TP 4 BF16, TP 4 FP8, TP 8 FP8 and TP 2 FP8 on tokens/s per GPU (decode tokens/s ÷ GPUs) and time per output token.

<details><summary>Answer</summary>

FP8 halves the weight bytes. Decode is memory-bound, so time per token drops from about 20 ms to about 11 ms at TP 4, and the freed memory roughly triples the KV-cache room (about 170 → 500 sequences). TP 8 FP8 is the fastest per user (about 8.5 ms per token) but delivers fewer tokens/s per GPU. TP 2 FP8 fits the weights in about 38 GB per GPU and gives the most tokens/s per GPU, at a higher time to first token and a lower concurrency limit. The choice is a product decision: latency SLO against cost per token.
</details>

### 7. The batch-size trade-off

Stay on TP 4 FP8 and read both charts. Then set concurrency to 1, 16, 64 and 256.

<details><summary>Answer</summary>

At batch 1 the GPUs read 70 GB of weights to produce one token per step: about 8 ms per token, but only about 125 tokens/s for the whole instance. At 256 the same weight reads serve 256 sequences, giving about 13k tokens/s, while time per token only grows to about 20 ms as KV-cache reads take over. Continuous batching (08.6) exists to keep this number high. Your latency target decides where on the curve you sit.
</details>

### 8. Wide expert parallelism needs a big NVLink domain

[Open: DeepSeek-V3 on 8 H200s, TP 8](../../simulations/cluster-planner/index.html?mode=infer&model=deepseek-v3&gpu=H200-SXM&itp=8&weightBits=8&kvBits=8&batch=256)

Note tokens/s per GPU. Then set attention-DP to 8, turn EP on, and set concurrency to 2,048. Then switch the GPU to GB200 NVL72.

<details><summary>Answer</summary>

On one 8-GPU H200 node, about 89 GB of FP8 weights per GPU leaves room for roughly 400 sequences. That gives about **1,000** tokens/s per GPU at batch 256. Spreading the experts over 64 H200s frees memory for thousands of sequences, but every MoE layer's all-to-all now crosses the network. It dominates the step, and tokens/s per GPU falls to about **300**. On GB200 NVL72 the same 64-GPU group sits inside one NVLink domain, and tokens/s per GPU rises to about **1,300–1,900**. Large-scale MoE serving uses wide EP on rack-scale NVLink for this reason.
</details>

### 9. Speculative decoding

On TP 4 FP8 at batch 8, set draft tokens to 4 with 70% acceptance.

<details><summary>Answer</summary>

Each verification step now accepts about $(1 - 0.7^5)/(1 - 0.7) \approx 2.8$ tokens for little more than the cost of one memory-bound step, so time per output token falls about 2.7×. Two caveats. The planner ignores the draft model's own cost. And at large batch, decode becomes compute-bound and the speed-up fades. Speculative decoding pays most at low batch and strict latency (08.7).
</details>

## What production decides here

Everything on the left panel. To start, pick the GPU count and batch from the token budget and deadline. Pick TP and CP within the NVLink domain, PP until it fits, and EP for MoE. Set ZeRO and recompute to close the memory gap at the lowest cost. Overlap every axis. Size checkpointing and restart for the MTBF. For serving, pick TP, precision and concurrency from the latency target and cost per token.

## Next

You have practiced every axis from module 9 at production scale. Back to the [course outline](../../curriculum/course-outline.md), or revisit [09.3](../module-09/lesson-03.md) with the simulations open beside it.
