---
id: "21.2"
module: 21
minutes: 5
practice_minutes: 35
prerequisites: ["09.1", "09.2", "09.4", "21.1"]
objectives:
  - Pick the lowest ZeRO stage that fits a model, and explain the cost of going higher.
  - Find activation memory as the limit that ZeRO cannot fix, and fix it with recompute.
  - Predict how gradient accumulation and bucket overlap change exposed data-parallel time.
volatility: concept
sources:
  - title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054)"
    url: https://arxiv.org/abs/1910.02054
  - title: "PyTorch FSDP2 (fully_shard) documentation"
    url: https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
  - title: "Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)"
    url: https://arxiv.org/abs/2205.05198
last_verified: "2026-12-06"
---

# 21.2 · Practice: data parallelism and ZeRO

These are hands-on drills for choosing a sharding stage. You already know what each stage shards. Here you see what each one costs on a real cluster shape.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-01">09.1 · DDP and buckets</a>, <a href="#/lessons/module-09/lesson-02">09.2 · ZeRO & FSDP</a>, <a href="#/lessons/module-09/lesson-04">09.4 · Accumulation and no_sync</a>, <a href="#/lessons/module-21/lesson-01">21.1</a>.</p>
<p><strong>You will practice:</strong> reading the per-GPU memory stack for DDP and ZeRO 1/2/3 side by side, and seeing where the gradient sync shows up in step time.</p>
</div>

[Simulation: Data parallelism and ZeRO / FSDP](../../simulations/data-parallel-zero/index.html)

## Drills

### 1. One node, four stages

[Open: Llama 3.1 8B on 8 H100s](../../simulations/data-parallel-zero/index.html?model=llama3-8b&gpus=8&seq=4096&accum=4)

Before you look, say which of DDP and ZeRO-1/2/3 fit in 80 GB.

<details><summary>Answer</summary>

DDP needs about **162 GB**: 16 GB of weights, 32 GB of FP32 gradients and 96 GB of AdamW state, plus activations. ZeRO-1 needs about **78 GB**, which fits with almost no headroom. ZeRO-2 needs about **50 GB** and ZeRO-3 about **36 GB**. All four have nearly the same step time, because the 8 GPUs share NVLink. Inside one node the extra traffic of a higher stage is almost free, so ZeRO-2 is the comfortable choice here.
</details>

### 2. The same model on 8 nodes: "ZeRO-3 is always best" is wrong

[Open: 64 GPUs](../../simulations/data-parallel-zero/index.html?model=llama3-8b&gpus=64&seq=4096&accum=4&zero=3)

Compare the step time of ZeRO-1 with ZeRO-3.

<details><summary>Answer</summary>

ZeRO-1 takes about **2.6 s** per step and ZeRO-3 about **6 s**, at 31% MFU against 13%. ZeRO-3 all-gathers every layer's weights in both forward and backward, and reduce-scatters gradients, for every one of the 4 micro-batches. All of that traffic crosses 50 GB/s network cards. ZeRO-1 fits in 67 GB, so climbing higher only adds traffic. The rule from 09.2: climb only as far as memory forces you.
</details>

### 3. Forgetting activations

[Open: 32k-token sequences](../../simulations/data-parallel-zero/index.html?model=llama3-8b&gpus=64&seq=32768&accum=4&zero=3)

At ZeRO-3, model state is down to a few GB. Does it fit?

<details><summary>Answer</summary>

It does not fit: the total is about **107 GB**, and about **99 GB** of that is activations. ZeRO shards weights, gradients and optimizer state. It never touches activations, which grow with sequence length × micro-batch. Set "Activation recompute" to **Full** and the total drops to about **21 GB**, at the cost of roughly one extra forward pass (a third more compute). For long sequences, context parallelism ([21.5](lesson-05.md)) is the other fix.
</details>

### 4. A model that only ZeRO-3 can hold

[Open: Llama 3.1 70B on 64 GPUs](../../simulations/data-parallel-zero/index.html?model=llama3-70b&gpus=64&seq=4096&accum=4&recompute=full&zero=3)

Which stage is the lowest that fits?

<details><summary>Answer</summary>

Only ZeRO-3 fits. DDP needs about 1.28 TB per GPU, ZeRO-1 about 448 GB, ZeRO-2 about 170 GB and ZeRO-3 about **35 GB**. Now ZeRO-3's traffic is the price of running at all: about **52 s** per step at 14% MFU, because 140 GB of weights are gathered twice per micro-batch over the network. In practice a 70B model is trained with tensor and pipeline parallelism inside the node plus a lower ZeRO stage outside it. [21.9](lesson-09.md) compares the two.
</details>

### 5. Accumulation and the bucket timeline

Go back to drill 2 with ZeRO-1 and change "Gradient accumulation steps" from 1 to 16. Then turn "Overlap gradient sync with backward" off.

<details><summary>Answer</summary>

With ZeRO-1, DDP-style no_sync means the gradient all-reduce runs once per optimizer step, whatever the accumulation count. More micro-batches spread that fixed cost over more tokens, so MFU rises from about **12%** at 1 step to about **50%** at 16. The timeline only overlaps the all-reduce with the **last** micro-batch's backward. Turning overlap off puts the whole sync after the backward. ZeRO-2 behaves the other way: it reduce-scatters every micro-batch, so its traffic grows with accumulation.
</details>

## What production decides here

- ZeRO stage, or FSDP sharding versus HSDP (shard within a node, replicate across nodes).
- Gradient reduction dtype: FP32 is safer, BF16 halves the traffic.
- Micro-batch × accumulation, which sets the global batch together with DP size ([09.4](../module-09/lesson-04.md)).
- Activation recompute policy.

## Next

[21.3 · Practice: tensor and sequence parallelism](lesson-03.md)
