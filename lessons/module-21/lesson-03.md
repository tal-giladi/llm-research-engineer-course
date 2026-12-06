---
id: "21.3"
module: 21
minutes: 5
practice_minutes: 30
prerequisites: ["09.3", "12.3", "21.1"]
objectives:
  - Show with numbers why tensor parallelism stays inside the NVLink domain.
  - Predict when TP replicates KV heads, and what sequence parallelism saves.
  - Choose a TP degree for inference decode from latency and all-reduce cost.
volatility: concept
sources:
  - title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)"
    url: https://arxiv.org/abs/1909.08053
  - title: "Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)"
    url: https://arxiv.org/abs/2205.05198
  - title: "NVIDIA GB200 NVL72 (72-GPU NVLink domain)"
    url: https://www.nvidia.com/en-us/data-center/gb200-nvl72/
last_verified: "2026-12-06"
---

# 21.3 · Practice: tensor and sequence parallelism

These drills cover tensor parallelism on one layer: what it saves, what it costs, and the cliff at the edge of the NVLink domain.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-03">09.3 · Tensor / pipeline / expert parallelism</a> §2 (column-then-row split, attention by heads, sequence parallelism, TP in inference), <a href="#/lessons/module-12/lesson-03">12.3 · MQA / GQA</a>, <a href="#/lessons/module-21/lesson-01">21.1</a>.</p>
<p><strong>You will practice:</strong> the common mistake from 09.3, "running tensor parallelism across slow links", until you can spot it from the numbers.</p>
</div>

[Simulation: Tensor and sequence parallelism](../../simulations/tensor-parallel/index.html)

## Drills

### 1. Running tensor parallelism across slow links

[Open: Llama 3.1 70B, TP 8 on H100](../../simulations/tensor-parallel/index.html?model=llama3-70b&gpu=H100-SXM&tp=8&seq=8192)

Note the compute share. Then set TP to 16.

<details><summary>Answer</summary>

At TP 8 one layer computes for about **11 ms** and spends about **2.8 ms** on its four all-reduces over NVLink, so about 80% of the time is compute. At TP 16 the group spans two HGX servers. The same all-reduces now run at about 42 GB/s instead of about 360 GB/s, so communication becomes **several times** the compute and the compute share collapses. The "Every TP degree" table shows the cliff exactly at the NVLink domain size.

The same mistake across a whole run: [70B on 512 GPUs at TP 8](../../simulations/cluster-planner/index.html?model=llama3-70b&gpu=H100-SXM&gpus=512&tp=8&pp=4&schedule=1f1b&vpp=1&seq=8192&globalBatch=512) runs at about **44% MFU**, while [TP 16](../../simulations/cluster-planner/index.html?model=llama3-70b&gpu=H100-SXM&gpus=512&tp=16&pp=4&schedule=1f1b&vpp=1&seq=8192&globalBatch=512) drops to about **10%**, with a step 4× longer.
</details>

### 2. Move the domain edge instead of the TP degree

Keep TP 16 and switch the GPU preset to **GB200 NVL72**.

<details><summary>Answer</summary>

Now 16 GPUs fit inside one 72-GPU NVLink domain, so TP 16 is fast again: the TP all-reduces run on NVLink, and per-GPU compute halves compared with TP 8. Rack-scale NVLink changes which layouts are reasonable. The fix for "TP across slow links" is to keep TP inside the domain, whatever size the domain is.
</details>

### 3. More TP than KV heads

[Open: TP 16, Llama 3.1 70B](../../simulations/tensor-parallel/index.html?model=llama3-70b&gpu=GB200-NVL72&tp=16)

Read the warning.

<details><summary>Answer</summary>

Llama 3.1 70B has 8 KV heads. Heads are split across TP ranks, so with TP 16 each KV head has to live on 2 GPUs: the KV projection weights and the KV cache are duplicated. Query heads (64) still split cleanly. In inference this wastes KV-cache memory, the resource that limits batch size.
</details>

### 4. What sequence parallelism saves

At TP 8, turn "Sequence parallelism" off, then on again, and read "activations / layer".

<details><summary>Answer</summary>

Without SP, the norm inputs and outputs (four tensors of width `hidden` per token) are copied on every TP rank. With SP they are split by token, so all activation memory divides by TP. The communication volume stays the same, because each all-reduce becomes a reduce-scatter plus an all-gather. Megatron turns SP on whenever TP > 1 for this reason.
</details>

### 5. TP for inference latency

Look at the last chart (decode at batch 32).

<details><summary>Answer</summary>

Time per output token falls as TP grows, because each GPU reads 1/TP of the weights per token and decode is memory-bound. But each layer still does two all-reduces, so their share keeps growing. Past the NVLink domain the latency gets worse again. For serving, pick the smallest TP that fits the weights plus enough KV cache, then add replicas. Use a larger TP only when per-user latency is the goal.
</details>

## What production decides here

- TP degree: never larger than the NVLink domain, and a divisor of both the query heads and the FFN width.
- Sequence parallelism on whenever TP > 1.
- TP communication overlap (Megatron `tp-comm-overlap`). Try "Communication hidden" at 50%.
- For inference: TP per replica against the replica count ([21.9](lesson-09.md) drill 4).

## Next

[21.4 · Practice: pipeline schedules](lesson-04.md)
