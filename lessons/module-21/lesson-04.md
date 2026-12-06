---
id: "21.4"
module: 21
minutes: 5
practice_minutes: 35
prerequisites: ["07.2", "09.3"]
objectives:
  - Pick a micro-batch count that keeps the pipeline bubble small, and recognize too few micro-batches.
  - Compare GPipe, 1F1B, interleaved 1F1B and zero-bubble schedules on bubble and activation memory.
  - Explain why one slow stage slows the whole pipeline.
volatility: concept
sources:
  - title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473)"
    url: https://arxiv.org/abs/2104.04473
  - title: "Zero Bubble Pipeline Parallelism (arXiv 2401.10241)"
    url: https://arxiv.org/abs/2401.10241
  - title: "GPipe (arXiv 1811.06965)"
    url: https://arxiv.org/abs/1811.06965
last_verified: "2026-12-06"
---

# 21.4 · Practice: pipeline schedules

These drills run a real schedule simulation: every forward, backward and weight-gradient block is placed in time from its dependencies, so the bubble you see is measured, not assumed.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-03">09.3 · Tensor / pipeline / expert parallelism</a> §3 (the bubble $(S-1)/(m+S-1)$, activation memory, load balance), <a href="#/lessons/module-07/lesson-02">07.2 · Micro-batch, global batch, grad accumulation</a>.</p>
<p><strong>You will practice:</strong> the common mistake from 09.3, "too few pipeline micro-batches", and the memory price of each schedule that fixes it.</p>
</div>

[Simulation: Pipeline schedules](../../simulations/pipeline-schedules/index.html)

Time in the simulation is measured in units of one micro-batch's forward pass on one stage. Backward takes 2 units by default.

## Drills

### 1. Too few pipeline micro-batches

[Open: 8 stages, 8 micro-batches, 1F1B](../../simulations/pipeline-schedules/index.html?schedule=1f1b&p=8&m=8)

Predict the idle share, then change micro-batches to 32 and 64.

<details><summary>Answer</summary>

With $m = 8$, about **48%** of GPU time is idle: $7/15 = 47\%$ from the formula, plus a little send time. At $m = 32$ it is about **20%**, and at $m = 64$ about **12%**. The timeline shows why: fill and drain cost $S - 1$ slots, and that cost does not grow with $m$, so more micro-batches spread it thinner. The rule of thumb $m \geq 4S$ keeps the bubble under about 20%. In a real run, $m$ = global batch / (DP × micro-batch size), so adding data-parallel replicas at a fixed global batch quietly reduces $m$. The planner warns about this ([21.9](lesson-09.md) drill 1).
</details>

### 2. GPipe against 1F1B

[Open: 8 stages, 32 micro-batches](../../simulations/pipeline-schedules/index.html?schedule=gpipe&p=8&m=32)

Compare the "All schedules" table rows for GPipe and 1F1B.

<details><summary>Answer</summary>

The bubbles are about the same (**18% vs 20%**), but GPipe holds the activations of all **32** micro-batches on every stage, while 1F1B holds at most **8** on the first stage and 1 on the last. 1F1B starts each backward as early as possible, so activations are freed early. Its gain is memory, not bubble.
</details>

### 3. Interleaving: a smaller bubble for more memory

Select "Interleaved 1F1B", keep $m = 32$, and try 2 and 4 virtual stages.

<details><summary>Answer</summary>

With v = 2 the bubble is about **11%**, and with v = 4 about **8%**. With v virtual stages, each fill and drain step is 1/v as long. The price is activation memory on the first stage: **11.5** micro-batches' worth at v = 2, against 8 for 1F1B ($p(1 + \frac{p-1}{pv})$), plus v times more point-to-point sends. Now set $m = 12$: Megatron's interleaved schedule requires $m$ to be a multiple of $p$, and the simulation refuses it.
</details>

### 4. One slow stage

Back on 1F1B with $p = 8$, $m = 32$, set "Extra work on the last stage" to 30%.

<details><summary>Answer</summary>

The step grows from about 120 to about **147** units, and the idle share rises to about **32%**. Every other stage waits for the slow last stage, which carries the LM head and the loss over the full vocabulary. Production layouts give the first and last stages fewer transformer layers to compensate. Llama 3 did this for its 405B run.
</details>

### 5. Zero-bubble: trading memory for the last of the bubble

Select "Zero-bubble family" with $p = 8$, $m = 32$, then raise "extra micro-batches of activations".

<details><summary>Answer</summary>

Splitting backward into input-gradient (B, on the critical path) and weight-gradient (W, can wait) work lets W fill idle slots. With 1F1B's memory budget, this greedy scheduler gets about **13%** (1F1B: 20%). With 8 extra micro-batches of activations it gets about **7%**. The paper's hand-built ZB-H1 order does better at 1F1B memory than this greedy order. The trade it shows is the same: the bubble shrinks as you allow more activation memory.
</details>

## What production decides here

- PP degree and micro-batch count, so that $m \geq 4p$.
- Schedule: 1F1B by default, interleaved when the bubble matters and memory allows, zero-bubble variants in newer stacks.
- Layers per stage, with lighter first and last stages.
- Whether pipeline parallelism is needed at all. Inside an NVL72 domain, TP + DP often removes it.

## Next

[21.5 · Practice: context parallelism](lesson-05.md)
