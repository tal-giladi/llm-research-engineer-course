---
id: "21.6"
module: 21
minutes: 5
practice_minutes: 30
prerequisites: ["12.4", "09.3", "21.1"]
objectives:
  - Connect router skew to expert and GPU load imbalance, and to step time.
  - Predict the effect of a capacity factor (dropped tokens) and of bias-based balancing.
  - Explain why node-limited routing cuts network traffic for wide expert parallelism.
volatility: concept
sources:
  - title: "DeepSeek-V3 Technical Report (arXiv 2412.19437): auxiliary-loss-free balancing, node-limited routing"
    url: https://arxiv.org/abs/2412.19437
  - title: "Switch Transformers: capacity factor (arXiv 2101.03961)"
    url: https://arxiv.org/abs/2101.03961
  - title: "GShard (arXiv 2006.16668)"
    url: https://arxiv.org/abs/2006.16668
last_verified: "2026-12-06"
---

# 21.6 · Practice: expert parallelism

These drills run a routing simulation. Tokens pick their top-k experts from a skewed popularity distribution, and the simulation measures the load on each expert and each GPU, the dropped tokens and the traffic.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-12/lesson-04">12.4 · Mixture of Experts (DeepSeek-style)</a> (router, top-k, load balancing), <a href="#/lessons/module-09/lesson-03">09.3</a> §5 (expert parallelism, all-to-all), <a href="#/lessons/module-21/lesson-01">21.1</a>.</p>
<p><strong>You will practice:</strong> reading imbalance numbers the way a run's dashboard shows them, and the routing knobs that control them.</p>
</div>

[Simulation: Expert parallelism](../../simulations/expert-parallel/index.html)

The defaults are DeepSeek-V3-shaped: 256 routed experts, top-8, hidden size 7168, spread over 64 GPUs. Results depend on the random seed, so expect your numbers to vary a little.

## Drills

### 1. Skew becomes step time

[Open: no skew](../../simulations/expert-parallel/index.html?skew=0)

Read "busiest GPU / average", then move the skew slider to 0.4 and then 1.0.

<details><summary>Answer</summary>

With no skew, the busiest GPU is only a little above average, from sampling noise alone. As skew rises, a few experts attract most tokens. The GPUs that hold them get several times the average work, and every other GPU waits for them at the next all-to-all. Compare "expert compute (busiest GPU)" with "compute if perfectly balanced": the gap between the two is the cost of the skew in step time.
</details>

### 2. Capacity factor: drop or wait

Keep skew at 0.4 and set the capacity factor to 1.0, then 1.25, then 2.0.

<details><summary>Answer</summary>

A capacity of 1.0 caps every expert at exactly the average load. Overflow assignments are **dropped**: those tokens skip that expert and keep only the residual. This bounds the step time but hurts quality. Raising the factor drops fewer tokens, but the busiest GPU's work and buffers grow. "No limit" (dropless, as in DeepSeek-V3 and most current MoE training) never drops, and pays in imbalance instead. So the knob trades quality against speed and memory.
</details>

### 3. Balancing without an auxiliary loss

At skew 0.4, raise "Aux-loss-free bias updates" to 100–200.

<details><summary>Answer</summary>

After each batch the update lowers the routing bias of overloaded experts and raises underloaded ones. DeepSeek-V3 uses this rule, and the bias only affects which experts are selected, not the gating weights. The chart shows max/mean load falling over the updates. A larger γ converges faster but oscillates more. Unlike an auxiliary loss, this rule adds no gradient that competes with the language-modeling objective.
</details>

### 4. Node-limited routing

[Open: EP 64 across 8 nodes](../../simulations/expert-parallel/index.html?ep=64&skew=0.4)

Read "over the network", then set "Max nodes a token may use" to 4, then 2.

<details><summary>Answer</summary>

Without a limit, a token's 8 experts are scattered over about 5 nodes, so it crosses the network about **4.6** times (once per remote node, then fans out over NVLink inside it). Limiting each token to the best 4 nodes (DeepSeek-V3's choice) cuts that to about **3.5**, and a limit of 2 cuts it to about **1.75**. Dispatch plus combine time falls from about 17 ms to 13 ms and 6 ms. Expert load barely changes, so little routing freedom is lost. Sending tokens in FP8 halves the dispatch bytes as well.
</details>

### 5. EP inside the domain

Set EP to 8, then try the GB200 NVL72 preset with EP 64.

<details><summary>Answer</summary>

At EP 8 every expert is on NVLink, so the all-to-all is cheap. Each GPU then holds 32 experts, which costs memory. On NVL72, EP 64 fits inside one NVLink domain, so wide expert parallelism no longer pays the network price. This is a major reason rack-scale systems suit large MoE models.
</details>

## What production decides here

- EP degree and placement relative to the NVLink domain.
- Dropless or capacity factor, and the balancing method (auxiliary loss, bias, or both).
- Node or device limit per token, and dispatch precision.
- Overlapping the all-to-all with compute (DualPipe, two-batch overlap). Try "EP all-to-all hidden" in [21.9](lesson-09.md).

## Next

[21.7 · Practice: overlap](lesson-07.md)
