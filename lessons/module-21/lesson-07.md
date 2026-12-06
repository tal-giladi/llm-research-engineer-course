---
id: "21.7"
module: 21
minutes: 5
practice_minutes: 30
prerequisites: ["09.1", "09.2", "09.4", "21.2"]
objectives:
  - Read a compute/communication timeline and find exposed communication.
  - Predict which overlap (DDP buckets, FSDP prefetch, TP GEMM overlap) removes which stall.
  - Choose a bucket size and per-GPU token count that let communication hide.
volatility: implementation
sources:
  - title: "PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)"
    url: https://arxiv.org/abs/2006.15704
  - title: "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (arXiv 2304.11277)"
    url: https://arxiv.org/abs/2304.11277
  - title: "Megatron-LM repository (tp-comm-overlap, overlap-grad-reduce, overlap-param-gather)"
    url: https://github.com/NVIDIA/Megatron-LM
last_verified: "2026-12-06"
---

# 21.7 · Practice: overlap

These drills show one training step on one GPU as three lanes: compute, NVLink, network. Red on the compute lane is time the GPU stands still waiting for a collective.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-01">09.1 · DDP buckets</a>, <a href="#/lessons/module-09/lesson-02">09.2 · FSDP all-gather and reduce-scatter</a>, <a href="#/lessons/module-09/lesson-04">09.4 · no_sync</a>, <a href="#/lessons/module-21/lesson-02">21.2</a>.</p>
<p><strong>You will practice:</strong> the 09.3 §6 rule "overlap every transfer with compute", and seeing when overlap cannot help.</p>
</div>

[Simulation: Overlap timeline](../../simulations/overlap-timeline/index.html)

## Drills

### 1. DDP: what overlap can and cannot hide

[Open: Llama 3.1 8B, DDP over 64 GPUs, one 16k-token micro-batch](../../simulations/overlap-timeline/index.html?model=llama3-8b&sharding=ddp&dp=64&seq=16384&microBatches=1)

Toggle "DDP: launch buckets during backward" off and on. Then set the sequence to 4096 and micro-batches to 4.

<details><summary>Answer</summary>

With overlap on, buckets start as soon as their layers' gradients are ready. The all-reduce runs almost entirely under the backward, the GPU is busy about **98%** of the time, and the step takes about **1.4 s**. With it off, the whole all-reduce waits until the backward ends, and the step takes about **2.2 s**.

With 4096-token micro-batches and accumulation 4, the earlier micro-batches run under no_sync and only the **last** backward can hide the sync. That backward is now 4× shorter than the 16 GB of BF16 gradients takes to cross a 50 GB/s network card, so much of the red stays even with overlap on. The fixes are more tokens per micro-batch, BF16 instead of FP32 reduction, or fewer, larger DP groups.
</details>

### 2. Bucket size

Back on the 16k setup, try buckets of 5, 25, 100 and 1000 MB.

<details><summary>Answer</summary>

5 MB buckets mean thousands of separate all-reduces, each paying the ring's latency, so the GPU waits about **460 ms**. At 25 and 100 MB the wait is about **26 ms**. At 1000 MB the first bucket fires only after many layers have finished backward, and the last, large bucket is exposed: about **64 ms**. PyTorch's 25 MB default sits in the flat middle. In the 4096-token setup the sync cannot hide anyway, and fewer, larger buckets win slightly because they pay less latency. The best bucket size depends on whether the step is compute-bound.
</details>

### 3. FSDP: prefetch, and when it is not enough

[Open: FSDP over 64 GPUs](../../simulations/overlap-timeline/index.html?model=llama3-8b&sharding=fsdp&dp=64)

Turn prefetch off and on. Then set the sequence length to 16384. Then set DP to 8.

<details><summary>Answer</summary>

Prefetch issues the next layer's all-gather while the current layer computes. It helps only if the all-gather is shorter than the layer's compute. Here, one layer's all-gather over the network takes about 4× its forward, so most of the red stays, and the page warns about it. A 16k sequence quadruples the compute per layer, so the gathers hide much better. DP 8 keeps the whole shard group on NVLink, so the gather is 10× faster. That is the HSDP idea: shard inside a node, replicate across nodes.
</details>

### 4. TP all-reduce overlap

[Open: 70B, TP 8, DP 8](../../simulations/overlap-timeline/index.html?model=llama3-70b&tp=8&dp=8&sharding=ddp)

Toggle "TP: overlap all-reduce with GEMM chunks".

<details><summary>Answer</summary>

Without it, every layer pass stops for its all-reduce, and the NVLink lane shows short blocks that each put red on the compute lane. With it (Megatron's `tp-comm-overlap`, which splits the GEMM and pipelines chunks against reduce-scatter and all-gather), most of each block runs under the matmul. The step gets shorter by roughly the size of the TP lane.
</details>

## What production decides here

- Bucket size and gradient reduction dtype.
- FSDP prefetch depth, and FSDP versus HSDP.
- TP and EP communication overlap flags.
- Tokens per GPU per step, the main lever that makes compute long enough to hide communication.

## Next

[21.8 · Practice: failures and checkpointing](lesson-08.md)
