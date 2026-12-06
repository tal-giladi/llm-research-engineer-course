---
id: "21.5"
module: 21
minutes: 5
practice_minutes: 25
prerequisites: ["08.4", "09.3", "21.3"]
objectives:
  - Show with numbers why causal context parallelism needs zigzag chunks.
  - Decide whether the K/V ring hides under attention compute, and when it stops hiding.
  - Choose between ring attention and Ulysses from the head counts.
volatility: concept
sources:
  - title: "Ring Attention with Blockwise Transformers (arXiv 2310.01889)"
    url: https://arxiv.org/abs/2310.01889
  - title: "DeepSpeed Ulysses (arXiv 2309.14509)"
    url: https://arxiv.org/abs/2309.14509
  - title: "The Llama 3 Herd of Models (arXiv 2407.21783), context parallelism for long-context training"
    url: https://arxiv.org/abs/2407.21783
last_verified: "2026-12-06"
---

# 21.5 · Practice: context parallelism

These drills cover ring attention across GPUs: load balance under a causal mask, the ring against the attention compute, and when Ulysses is the alternative.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-03">09.3 · Tensor / pipeline / expert parallelism</a> §4 (ring attention, online-softmax merge, zigzag), <a href="#/lessons/module-08/lesson-04">08.4 · FlashAttention</a>, <a href="#/lessons/module-21/lesson-03">21.3</a>.</p>
<p><strong>You will practice:</strong> the 09.3 mistakes "splitting a causal sequence into plain contiguous chunks" and "confusing sequence and context parallelism".</p>
</div>

[Simulation: Context parallelism](../../simulations/context-parallel/index.html)

## Drills

### 1. Contiguous chunks under a causal mask

[Open: 128k tokens, CP 4, contiguous](../../simulations/context-parallel/index.html?model=llama3-70b&cp=4&tp=2&seq=131072&split=contiguous)

Look at "Attention work per GPU", then switch to zigzag.

<details><summary>Answer</summary>

With contiguous chunks the work per GPU is **14%, 43%, 71%, 100%** of the busiest GPU, so the load balance (average / max) is about **57%**. GPU 0's queries only see their own early keys, while GPU 3's queries see everything. Zigzag gives each GPU one early and one late piece, which brings every GPU to **100%**. At CP 8 contiguous balance drops to about **53%**. Step through the ring table: under contiguous chunks, GPU 0 skips every block except its own.
</details>

### 2. Does the ring hide?

Keep zigzag, then raise CP to 8 with TP 2 (16 GPUs).

<details><summary>Answer</summary>

CP × TP = 16 is more than one 8-GPU node, so the K/V ring crosses the network, as the warning says. Each ring step must move a K/V chunk while the GPU computes attention on the chunk it holds. At 128k tokens the attention work per step is still large, so most of the transfer is hidden. Shorten the sequence to 16k: the attention per step shrinks quadratically while the K/V chunk shrinks only linearly, and "ring exposed after overlap" grows. Context parallelism pays off for long sequences and costs extra for short ones.
</details>

### 3. Ring against Ulysses

[Open: CP 8, TP 1](../../simulations/context-parallel/index.html?model=llama3-70b&cp=8&tp=1&seq=131072)

Read the Ulysses warning, then set TP to 2.

<details><summary>Answer</summary>

Ulysses swaps a token split for a head split with an all-to-all, so it needs the heads on each rank to divide by CP. Llama 3.1 70B has 8 KV heads. With TP 1 and CP 8, that works for KV heads (8/8) and query heads (64/8). With TP 2, each rank has 4 KV heads, and 4 is not divisible by 8, so Ulysses is out. Ring attention has no head constraint, which is one reason long-context recipes use it (or combine both).
</details>

### 4. Sequence parallelism is not context parallelism

Compare "activations / layer / GPU" at CP 1 and CP 8, with TP 2 in both.

<details><summary>Answer</summary>

Sequence parallelism, already on inside TP here, only splits norms and dropout among the TP ranks. Attention still sees the full 128k sequence on every TP rank. Context parallelism splits the whole layer by token, attention included, so per-GPU activations fall about 8× from CP 1 to CP 8. The chart shows the 1/CP curve.
</details>

## What production decides here

- CP degree for long-context stages. Llama 3 used CP 16 for its 128k phase.
- Zigzag or other load-balanced chunking whenever the mask is causal.
- Ring, Ulysses, or both (heads constraint, network topology).
- Placing CP next to TP inside the NVLink domain when possible.

## Next

[21.6 · Practice: expert parallelism](lesson-06.md)
