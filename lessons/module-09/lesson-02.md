# 09.2 · ZeRO & FSDP

<div class="prereq">
<p><strong>Prerequisites:</strong> data parallelism, all-reduce, all-gather and reduce-scatter from <a href="#/lessons/module-09/lesson-01">09.1 · Data parallelism, all-reduce, DDP</a>; the four memory buckets — parameters, gradients, Adam optimizer state ($2\times$ params), activations — and the $16P$-bytes fixed cost from <a href="#/lessons/module-07/lesson-04">07.4 · Throughput, FLOPs, MFU, memory accounting</a>.</p>
<p><strong>You will learn:</strong> exactly what a training step holds in memory and why plain data parallelism <strong>replicates all of it</strong> on every worker; how <strong>ZeRO</strong> removes that redundancy by <em>sharding</em> the optimizer state (stage 1), then the gradients (stage 2), then the parameters (stage 3) across the <code>W</code> data-parallel workers — with the per-worker memory formula for each stage, worked in bytes; and how PyTorch's <strong>FSDP</strong> realizes stage-3 by all-gathering each layer's parameters just in time for its forward/backward and freeing them immediately after, trading extra communication for a large memory saving.</p>
<p><strong>Why this matters for ML:</strong> the $16P$-byte fixed cost is the wall that stops a billion-parameter model from training on a single GPU no matter how small you make the batch. ZeRO/FSDP is how the field trains models far larger than one device's memory while still using ordinary data parallelism — it is the default for large open-model training today.</p>
</div>

<div class="callout warn"><p><strong>Single-CPU note.</strong> As in 09.1, we cannot run a real sharded multi-GPU job here. This lesson is mostly <em>memory arithmetic</em> — which is exact and CPU-verifiable with <code>py</code> — plus a description of the FSDP all-gather/free dance built on the <code>all_gather</code> / <code>reduce_scatter</code> collectives from 09.1. Real-hardware behaviour is in the <code>&lt;div class="hw"&gt;</code> box.</p></div>

## 1. Intuition: data parallelism wastes memory `W` times over

Recall from [07.4](lessons/module-07/lesson-04.md) what one training step must hold, per parameter, in fp32:

- the **parameter** itself — 4 bytes,
- its **gradient** — 4 bytes,
- Adam's **optimizer state**, the two moment buffers $m$ and $v$ — 8 bytes (in plain DDP the step runs after the all-reduce, but every worker runs it on its own full copy of the weights, so every worker keeps its own full, identical $m$ and $v$),

for a fixed $16$ bytes per parameter, or $16P$ bytes for a $P$-parameter model, before any activations. For $P = 124.4$M (GPT-2 small) that is $\approx 1.99$ GB; for $P = 7.5$B it is $120$ GB — already past any single GPU.

Now here is the waste. In plain data parallelism ([09.1](lessons/module-09/lesson-01.md)), **every one of the `W` workers holds a complete copy of all $16P$ bytes.** The workers differ only in which *data* they process; their parameters, gradients (after the all-reduce), and optimizer state are identical. So across the cluster you are storing the same $16P$ bytes `W` times. If you have 64 GPUs, 63 of those copies are pure redundancy.

**ZeRO** (Zero Redundancy Optimizer) is the observation that you don't need to replicate what you can *partition*. Split the $16P$ bytes into `W` disjoint pieces, give each worker one piece, and reconstruct the full tensor only for the brief moment a worker actually needs it. The catch is that reconstruction costs communication — so ZeRO is a spectrum, trading progressively more communication for progressively less memory.

<div class="callout key"><p>Plain data parallelism replicates the full $16P$ bytes on all <code>W</code> workers. ZeRO <strong>shards</strong> those bytes across the workers so each holds only $\approx 1/W$ of them, all-gathering the pieces on demand. Same math, same result — less redundant storage, more communication.</p></div>

## 2. The memory a step holds, in bytes

Let $P$ be the parameter count and use the fp32 accounting of [07.4](lessons/module-07/lesson-04.md). The three model-sized buckets are:

$$
\underbrace{4P}_{\text{params}} \;+\; \underbrace{4P}_{\text{grads}} \;+\; \underbrace{8P}_{\text{Adam } m,\,v} \;=\; 16P \text{ bytes}.
$$

(Activations are the fourth bucket; they scale with batch × context, not with $P$, and are attacked separately by activation checkpointing in [Module 8](lessons/module-08/lesson-01.md). ZeRO is about the three model-sized buckets.)

Worked, for $P = 7.5\times 10^9$:

$$
16P = 16 \cdot 7.5\times 10^9 = 1.2\times 10^{11}\ \text{bytes} = 120\ \text{GB per worker}.
$$

That is the plain-DP cost on *every* worker, whether `W` is 1 or 1000. An 80 GB A100 cannot hold it. ZeRO's job is to make that per-worker number fall as `W` grows.

<div class="callout pt"><p>Real large-model training uses <strong>mixed precision</strong> (Module 8), which changes the constants: fp16 params (2 bytes) + fp16 grads (2 bytes) + fp32 optimizer state comprising a master weight copy, $m$, and $v$ (12 bytes) also totals $16P$ — the number the ZeRO paper uses. We keep the pure-fp32 breakdown from 07.4 for continuity; the <em>sharding structure</em> (each stage divides one more bucket by <code>W</code>) is identical either way.</p></div>

## 3. The three ZeRO stages

ZeRO shards the three buckets one at a time. Each stage keeps the previous stage's sharding and adds one more. Below, `W` is the number of data-parallel workers and $P$ the parameter count; the formulas give **per-worker** bytes.

### Stage 1 — shard the optimizer state ($P_{os}$)

The optimizer state ($m$ and $v$, $8P$ bytes) is only touched *inside* `optimizer.step()`. Between steps it just sits there. So ZeRO-1 gives each worker only $1/W$ of it: worker `w` owns the $m,v$ for parameters $w\cdot P/W \ldots (w{+}1)\cdot P/W$. During the step, worker `w` updates *only its slice* of the parameters (the ones it holds the optimizer state for), then an all-gather shares the updated parameters so everyone again has the full weights for the next forward pass.

<div class="callout"><p><strong>"But every worker works on all the parameters — how can it own only a slice?"</strong> Split one training step into two phases. <em>Forward + backward</em>: unchanged from plain DP — every worker holds the full weights, runs the whole model on its own micro-batch, and the all-reduce leaves every worker with the same full averaged gradient. <em>Optimizer step</em>: in plain DP all $W$ workers now run the identical Adam update on identical inputs and get identical new weights — the same work done $W$ times, with $W$ identical copies of $m,v$. ZeRO-1 removes only that duplication: worker <code>w</code> runs Adam on its $1/W$ slice (so it needs $m,v$ only for that slice), and the all-gather rebuilds the full updated weights on everyone. Tiny example, $P=4$, $W=2$: both workers compute all 4 gradients; worker 0 updates $\theta_0,\theta_1$, worker 1 updates $\theta_2,\theta_3$; after the all-gather both hold all 4 new values — exactly what plain DP would give. "Owns a slice" refers only to who does the update and stores $m,v$, not to forward/backward.</p></div>

**One ZeRO-1 training step, in order:**

1. Every worker holds the full weights, but $m$ and $v$ only for its own $1/W$ slice.
2. Every worker runs the full model forward on its own $1/W$ of the batch.
3. Backward gives every worker full gradients, computed from its own data only.
4. All-reduce the gradients, so every worker has the same summed gradients.
5. Every worker runs the step on its own slice only: it uses its slice's gradients and its $m,v$ to update its slice's weights, and ignores the other gradients (another worker owns those slices).
6. All-gather the updated weights (not reduce): every worker sends its updated slice to everyone, so all workers again hold the full, identical updated weights.

$m$ and $v$ never move between workers. Each worker needs only its own, at the next step, for the same slice.

**Reduce vs gather.** *Reduce* combines the pieces into one result, usually by summing them. *Gather* puts the pieces side by side without changing any of them. With 2 workers holding $[1,2]$ and $[3,4]$: all-reduce gives both $[4,6]$, and all-gather gives both $[1,2,3,4]$. Gradients are all-reduced because every worker has its own version of the same gradient and you want the total. Updated weights are all-gathered because each worker has the only correct copy of a different slice.

Per worker: full params + full grads + sharded optimizer state.

$$
4P + 4P + \frac{8P}{W} = 8P + \frac{8P}{W}\ \text{bytes}.
$$

### Stage 2 — also shard the gradients ($P_{os+g}$)

Once worker `w` only *updates* its slice of parameters, it only *needs* the gradients for that slice. Every other gradient can be discarded after it has been reduced. So instead of an all-reduce (which leaves the full averaged gradient on everyone), ZeRO-2 uses a **reduce-scatter** ([09.1](lessons/module-09/lesson-01.md)): it averages the gradients and leaves each worker with only *its* $1/W$ slice. The other $(W-1)/W$ of the gradient never has to be stored.

**Worked example: 3 workers, 6 weights.** To keep the numbers simple, the update here is `θ -= 0.1 · g` on the summed gradient. Real Adam would also use the worker's $m$ and $v$ for its slice.

```text
Start: every worker holds all 6 weights

    θ = [1, 1, 1, 1, 1, 1]

Ownership:

    worker 0 owns θ0, θ1
    worker 1 owns θ2, θ3
    worker 2 owns θ4, θ5


Backward, each worker on its own data:

    worker 0:  g = [1, 2, 3, 4, 5, 6]
    worker 1:  g = [2, 2, 2, 2, 2, 2]
    worker 2:  g = [0, 1, 0, 1, 0, 1]


Reduce-scatter: each worker receives the sum only for its own 2 weights,
then frees the other 4 gradients

    worker 0:  [1+2+0, 2+2+1] = [3, 5]
    worker 1:  [3+2+0, 4+2+1] = [5, 7]
    worker 2:  [5+2+0, 6+2+1] = [7, 9]


Step, each worker on its own slice only:

    worker 0:  θ0, θ1 = 1 - 0.3, 1 - 0.5 = [0.7, 0.5]
    worker 1:  θ2, θ3 = 1 - 0.5, 1 - 0.7 = [0.5, 0.3]
    worker 2:  θ4, θ5 = 1 - 0.7, 1 - 0.9 = [0.3, 0.1]


All-gather the weights: every worker now holds

    θ = [0.7, 0.5, 0.5, 0.3, 0.3, 0.1]
```

The result is the same as ZeRO-1. ZeRO-1's all-reduce would have left every worker holding all 6 summed gradients, `[3, 5, 5, 7, 7, 9]`, and each would have used only 2 of them. In ZeRO-2 each worker keeps only 2 gradients instead of 6.

In practice the reduce-scatter runs during backward, one bucket of layers at a time, so a worker never holds the full gradient at once.

Per worker: full params + sharded grads + sharded optimizer state.

$$
4P + \frac{4P}{W} + \frac{8P}{W} = 4P + \frac{12P}{W}\ \text{bytes}.
$$

### Stage 3 — also shard the parameters ($P_{os+g+p}$)

The last replicated bucket is the parameters themselves ($4P$). ZeRO-3 shards those too: worker `w` permanently stores only its $1/W$ slice of the weights. But a forward pass needs a layer's *full* weights to compute it — so just before a layer runs, ZeRO-3 **all-gathers** that layer's parameters from all workers, computes, then **frees** the gathered copy immediately, keeping only its own slice. The same all-gather-then-free happens again in backward.

Per worker: sharded params + sharded grads + sharded optimizer state.

$$
\frac{4P}{W} + \frac{4P}{W} + \frac{8P}{W} = \frac{16P}{W}\ \text{bytes}.
$$

<div class="callout key"><p>Per-worker memory (fp32, model-sized buckets only):<br>
<strong>Plain DP:</strong> $16P$<br>
<strong>ZeRO-1</strong> (optimizer state): $8P + \dfrac{8P}{W}$<br>
<strong>ZeRO-2</strong> (+ gradients): $4P + \dfrac{12P}{W}$<br>
<strong>ZeRO-3</strong> (+ parameters): $\dfrac{16P}{W}$<br>
As <code>W → ∞</code>, ZeRO-3 drives per-worker model memory to zero; stages 1 and 2 have a floor ($8P$ and $4P$) because they keep at least one full-model bucket resident.</p></div>

Step through one training step below, stage by stage. Four GPUs each hold P (parameters), G (gradients) and O (optimizer state) tiles; switch between **DDP baseline** and **ZeRO 1/2/3** to see which tiles stay resident, which are only borrowed temporarily, and which collective (all-reduce, reduce-scatter, all-gather) moves them. The memory bars use the mixed-precision constants from the callout above (2 + 2 + 12 bytes per parameter), so the totals differ from the fp32 formulas here, but the sharding pattern is the same.

<iframe src="assets/interactive/zero-stages.html" title="ZeRO stages 1-3 compared with DDP, one training step on four GPUs" style="width:100%;height:1600px;border:0;border-radius:14px" onload="try{var f=this,w=f.contentWindow,d=f.contentDocument,m=d.querySelector('main'),s=function(){f.style.height=(m.offsetHeight+4)+'px'};s();w.addEventListener('resize',s);d.addEventListener('click',function(){setTimeout(s,0)},true);d.addEventListener('toggle',s,true);d.addEventListener('input',s,true)}catch(e){}"></iframe>

## 4. Worked example: 7.5B parameters on 64 workers

Take $P = 7.5\times 10^9$ and $W = 64$, fp32. Plug into the four formulas:

```python
P, W = 7.5e9, 64
base = 16 * P
z1   = 8 * P + 8 * P / W
z2   = 4 * P + 12 * P / W
z3   = 16 * P / W
for name, b in [("plain DP", base), ("ZeRO-1", z1), ("ZeRO-2", z2), ("ZeRO-3", z3)]:
    print(f"{name:9s} {b/1e9:7.2f} GB   ({b/P:.4f} bytes/param)")
```

which prints:

```text
plain DP   120.00 GB   (16.0000 bytes/param)
ZeRO-1      60.94 GB   (8.1250 bytes/param)
ZeRO-2      31.41 GB   (4.1875 bytes/param)
ZeRO-3       1.88 GB   (0.2500 bytes/param)
```

The numbers tell the whole story. Plain DP needs 120 GB per worker — impossible on an 80 GB GPU. ZeRO-1 nearly halves it (the $8P$ optimizer state is the biggest single bucket) to 60.9 GB — now it fits. ZeRO-2 roughly halves again to 31.4 GB, leaving lots of room for activations and a bigger batch. ZeRO-3 collapses it to 1.88 GB per worker ($16P/64$), because *nothing* model-sized is fully resident — at the cost of all-gathering every layer's weights on every forward and backward.

Notice the diminishing floors: ZeRO-1 and ZeRO-2 can never go below $8P$ and $4P$ respectively (each keeps a full-model bucket), so on huge `W` they plateau. Only ZeRO-3 keeps falling as $16P/W$. That is the trade you are buying: ZeRO-3's memory is best, its communication cost is highest.

## 5. FSDP: PyTorch's stage-3, and the all-gather/free dance

**FSDP** (Fully Sharded Data Parallel) is PyTorch's native implementation of ZeRO-3. "Fully sharded" means all three buckets are sharded, so each worker permanently stores only $1/W$ of the model. The mechanism is a just-in-time reconstruction, unit by unit (FSDP groups layers into "wrapping units"):

1. **All-gather** the unit's parameters. Before a unit runs its forward, FSDP calls an all-gather ([09.1](lessons/module-09/lesson-01.md)) so every worker temporarily holds that unit's *full* weights.
2. **Compute** the unit's forward. The full weights exist only for this moment.
3. **Free** the gathered weights. Immediately after the unit's forward, the non-owned $(W-1)/W$ of the weights is discarded, dropping back to the $1/W$ shard.
4. **Repeat in backward.** The same all-gather → compute → free happens again for each unit during the backward pass, and gradients are combined with a **reduce-scatter** so each worker keeps only its gradient shard (stage 2's trick).

At any instant, the *full* weights of at most one (or a few, if prefetching) units are materialized — not the whole model. That is why per-worker memory is $\approx 16P/W$ plus the transient cost of the largest unit's full parameters.

The `all_gather` you built in [09.1](lessons/module-09/lesson-01.md) is exactly the primitive step 1 uses. Conceptually, reconstructing a sharded parameter is:

```python
from llmre.distributed import all_gather
# each worker holds a shard of a layer's weight; all_gather rebuilds the full tensor
full_weight = all_gather([shard_from_worker_w for w in range(W)])   # (full_rows, ...)
# ... run the layer's forward/backward with full_weight ...
# then drop full_weight, keeping only this worker's shard
```

On real hardware every worker runs this simultaneously and ends up with an identical `full_weight`; here we simulate it as a single concatenation. `code/tests/test_distributed.py` checks that `all_gather` concatenates shards to the right shape and content.

<div class="callout pt"><p>FSDP's cost is the extra communication: it all-gathers every unit's parameters <strong>twice per step</strong> (once in forward, once in backward), where plain DDP communicates gradients only <strong>once</strong>. To hide it, FSDP <em>prefetches</em> — it starts all-gathering unit <em>k+1</em>'s parameters while unit <em>k</em> is still computing, overlapping communication with compute just as DDP overlaps the gradient all-reduce with backward (09.1). Well-tuned FSDP therefore keeps throughput close to DDP while using a fraction of the memory.</p></div>

<div class="callout warn"><p>ZeRO-3 / FSDP are not free lunches. The all-gather-per-layer traffic means they are most efficient when the interconnect is fast (NVLink within a node, high-bandwidth fabric across nodes); on a slow interconnect the communication stops hiding under compute and throughput drops. A common practical recipe is to use FSDP (or ZeRO-3) <em>within</em> a fast-linked group and plain data parallelism across groups — a hybrid you'll see again in <a href="#/lessons/module-09/lesson-03">09.3</a>.</p></div>

## 6. Which stage should you reach for?

A practical ladder, in order of increasing memory savings and communication cost:

- **Plain DDP** — the model + optimizer state fit comfortably on one GPU and you only want speed. No sharding. ([09.1](lessons/module-09/lesson-01.md).)
- **ZeRO-1** — you're just over the memory limit; sharding the $8P$ optimizer state (the biggest bucket) is often enough, and it adds almost no communication (only the parameter all-gather after the step).
- **ZeRO-2** — you need more room; reduce-scatter for gradients is a cheap extra step.
- **ZeRO-3 / FSDP** — the model itself doesn't fit even with grads and optimizer state sharded, or you want to maximize batch size / model size per GPU. Highest communication, lowest memory.

<div class="callout key"><p>Rule of thumb: climb the ZeRO ladder only as far as the memory wall forces you, because each rung adds communication. Stage 1 buys the most memory per unit of extra communication (it shards the largest, least-frequently-touched bucket); stage 3 buys the most memory overall but pays with per-layer all-gathers.</p></div>

## Research connection

<div class="callout paper"><p><strong>ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</strong> (Rajbhandari et al., 2019) introduces the three stages and the "zero redundancy" framing you just learned — the per-stage memory formulas in section 3 are its central result. It is paired with <strong>Megatron-LM</strong> (next lesson) as the two foundational systems papers of large-model training. Read it after this module; the reading guide and links are in <a href="#/papers/index">the paper curriculum</a>. Its ideas ship today as Microsoft <strong>DeepSpeed</strong> (ZeRO) and PyTorch <strong>FSDP</strong>.</p></div>

## Exercise

You are training a $P = 3\times 10^9$ parameter model on `W = 8` GPUs, each with 40 GB. Using the fp32 formulas (ignore activations): **(a)** does plain data parallelism fit? **(b)** does ZeRO-1? **(c)** does ZeRO-3? Give the per-worker GB for each.

<details><summary>Hint</summary>
Plain DP is $16P$; ZeRO-1 is $8P + 8P/W$; ZeRO-3 is $16P/W$. Convert bytes to GB by dividing by $10^9$.
</details>

<details><summary>Stronger hint</summary>
$P = 3\text{e}9$, $W = 8$. Plain DP $= 16 \cdot 3\text{e}9$. ZeRO-1 $= 8 \cdot 3\text{e}9 + 8 \cdot 3\text{e}9 / 8$. ZeRO-3 $= 16 \cdot 3\text{e}9 / 8$.
</details>

<details><summary>Solution</summary>

**(a)** Plain DP $= 16P = 16 \cdot 3\times 10^9 = 48\times 10^9$ bytes $= 48$ GB per worker. **Does not fit** in 40 GB.

**(b)** ZeRO-1 $= 8P + 8P/W = 24\times 10^9 + 24\times 10^9/8 = 24 + 3 = 27$ GB per worker. **Fits** in 40 GB, with ~13 GB left for activations.

**(c)** ZeRO-3 $= 16P/W = 48\times 10^9/8 = 6$ GB per worker. **Fits** easily, leaving ~34 GB for activations and a much larger batch — at the cost of per-layer all-gathers.

So the cheapest option that fits is ZeRO-1; you'd only climb to ZeRO-3 if you also needed the extra activation headroom or a larger batch.

</details>

## Common mistakes

- **Thinking data parallelism saves memory.** It only saves *time*. Every worker holds the full $16P$ bytes; DP does nothing for the memory wall. That is the entire reason ZeRO exists.
- **Forgetting activations.** ZeRO shards the three *model-sized* buckets. Activation memory (batch × context) is untouched and is often the real limit — pair ZeRO with activation checkpointing / mixed precision (Module 8).
- **Assuming ZeRO-3 is always best.** Its per-layer all-gathers are the heaviest communication of any stage; on a slow interconnect it can be slower overall than a stage that fits with less traffic. Climb only as far as memory forces you.
- **Confusing all-reduce with reduce-scatter.** Plain DDP all-reduces (full averaged gradient on everyone); ZeRO-2/3 reduce-scatters (each worker keeps only its gradient shard). The second is what makes gradient sharding possible.

## Check yourself

<details><summary>Why does plain data parallelism, even on 100 GPUs, not help a model that is too big to fit on one GPU?</summary>

Because data parallelism <em>replicates</em> the full model, gradients, and optimizer state on every worker — all $16P$ bytes, on each GPU. Adding workers adds throughput, not per-worker capacity. To fit a bigger model you must <em>shard</em> those bytes across workers, which is what ZeRO/FSDP do.

</details>

<details><summary>Order the three ZeRO stages by per-worker memory, and say which bucket each additionally shards.</summary>

ZeRO-1 ($8P + 8P/W$) shards the optimizer state; ZeRO-2 ($4P + 12P/W$) additionally shards the gradients; ZeRO-3 ($16P/W$) additionally shards the parameters. Memory: ZeRO-3 &lt; ZeRO-2 &lt; ZeRO-1 &lt; plain DP ($16P$).

</details>

<details><summary>In FSDP, at what moment does a worker hold a layer's <em>full</em> parameters, and what happens to them right after?</summary>

Just before that layer's forward (and again before its backward), FSDP <em>all-gathers</em> the shards so every worker briefly holds the full weights; it computes, then immediately <em>frees</em> the gathered copy, dropping back to its $1/W$ shard. Only one (or a few prefetched) units are ever fully materialized at once.

</details>

<details><summary>For $P = 7.5$B and $W = 64$, why does ZeRO-1 give 60.9 GB but ZeRO-3 give 1.88 GB — where did the extra savings come from?</summary>

ZeRO-1 still keeps the <em>full</em> params ($4P$) and <em>full</em> grads ($4P$) on every worker — $8P = 60$ GB — and only shards the $8P$ optimizer state down to $8P/64 \approx 0.9$ GB. ZeRO-3 additionally shards params and grads, so all three buckets become $1/64$ of their size: $16P/64 = 1.88$ GB. The extra savings are the params and grads no longer being replicated.

</details>

<div class="hw">
<p><strong>Hardware track — sharded training.</strong></p>
<p><strong>This lesson's code / arithmetic:</strong> pure single-CPU — any laptop, instant, 0 GPU-hours, CPU-only entirely. <strong>Real ZeRO/FSDP</strong> needs <code>W</code> GPUs with a fast interconnect (NVLink/InfiniBand) so the extra all-gather traffic hides under compute. Memory per worker follows the section-3 formulas; e.g. a 7.5B model needs ~120 GB/GPU on plain DP (won't fit an 80 GB A100) but ~1.9 GB/GPU of model state on ZeRO-3 over 64 GPUs, leaving the rest for activations. <strong>Throughput:</strong> ZeRO-1 ≈ DDP; ZeRO-3/FSDP is a few percent to ~20% slower per step when communication overlaps well, and much slower on a weak interconnect. <strong>Frameworks:</strong> DeepSpeed (ZeRO stages 1–3) and PyTorch FSDP; both are configuration on top of the DDP-style loop from 09.1.</p>
</div>

## Advanced extension: optimizer-aware sharding for Muon (added 2026-11-29)

> **Added 2026-11-29 by the weekly curriculum review** ([changelog](research/CHANGELOG.md)). Nothing above changes. ZeRO and FSDP as you just learned them are still how large models are sharded. This section covers one problem they run into with the Muon optimizer from [03.5](lessons/module-03/lesson-05.md), and the fix that frameworks have now shipped: decide *which rank holds which whole matrix* instead of splitting every matrix evenly.

**Prerequisites:** sections 1–5 above; Muon and Newton-Schulz from [03.5](lessons/module-03/lesson-05.md) (sections 2.3, 3 and 6); `all_gather` from [09.1](lessons/module-09/lesson-01.md); per-group scales from [08.8](lessons/module-08/lesson-08.md) (only for E.6).
**You will learn:** why an even row split, which is fine for AdamW, breaks Muon; what the gather-and-scatter workaround costs; the three placements *Shard*, *Owned* and *BlockShard*; how to assign whole matrices to ranks so the optimizer step stays balanced (longest-processing-time first); why FP8 all-gathers want block-aligned shards; and the memory arithmetic of a published 1T-parameter Muon run.
**Why this matters for ML:** Muon is now used to pretrain frontier-scale models (03.5 section 7). If your sharding fights the optimizer, the optimizer step can become one of the slowest parts of every training step.

### E.1 Intuition: AdamW does not care how you cut a matrix, Muon does

ZeRO (section 3) splits every tensor into $W$ flat, equal pieces. For AdamW that is harmless. Its update is **elementwise**: the new value of $\theta_i$ depends only on $g_i$, $m_i$ and $v_i$. A rank can update any slice of numbers without seeing the rest.

Muon's update is not elementwise. It orthogonalizes the momentum-blended update $U$ of a whole matrix with Newton-Schulz ([03.5](lessons/module-03/lesson-05.md) section 3), so every output entry depends on **every** entry of $U$. Under FSDP, rank $w$ holds only rows $w\cdot m/W \ldots (w{+}1)\cdot m/W$ of each matrix. If each rank orthogonalizes its own rows, the result is wrong. If the ranks first gather the matrix, they pay communication that AdamW never needed.

The fix is to change the placement. Instead of giving every rank a slice of every matrix, give each rank **a set of whole matrices**. That rank then runs Newton-Schulz on its matrices locally, with no communication at all. This is the same ZeRO idea (each rank stores and updates only its part of the optimizer state), but the parts are cut along matrix boundaries rather than at even byte offsets.

### E.2 Mathematics: shard-wise Newton-Schulz is not Newton-Schulz

Let $U \in \mathbb{R}^{m\times n}$ be the update, with reduced SVD $U = A\,\Sigma\,B^\top$ ($A$: $m\times r$ left singular vectors, $\Sigma$: $r\times r$ singular values, $B$: $n\times r$ right singular vectors, $r = \min(m,n)$). Exact Muon uses $O = A B^\top$, and Newton-Schulz approximates it. Now stack $U$ from two row blocks, $U = \begin{bmatrix} U_0 \\ U_1 \end{bmatrix}$, one per rank. Orthogonalizing each block on its own gives

$$
\tilde O = \begin{bmatrix} \operatorname{orth}(U_0) \\ \operatorname{orth}(U_1) \end{bmatrix}, \qquad \operatorname{orth}(X) = A_X B_X^\top .
$$

Each block of $\tilde O$ has orthonormal rows on its own. But nothing makes a row of the first block orthogonal to a row of the second, so in general $\tilde O \tilde O^\top \ne I$ and $\tilde O \ne O$.

**By hand.** Take $U = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ on $W = 2$ ranks, one row each.

- *Exact.* $U$ is a shear. Its orthogonal polar factor is a rotation with $\tan\varphi = 1/2$: $O = \frac{1}{\sqrt5}\begin{bmatrix} 2 & 1 \\ -1 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.894 & 0.447 \\ -0.447 & 0.894 \end{bmatrix}$. Check: the rows have length 1 and dot product $(2\cdot(-1) + 1\cdot 2)/5 = 0$.
- *Shard-wise.* A $1\times n$ matrix has a single singular direction, so $\operatorname{orth}$ only normalizes the row (this is the reduction test of 03.5). Rank 0 gets $[1, 1]/\sqrt2 = [0.707, 0.707]$ and rank 1 gets $[0, 1]$. The dot product of the two rows is $0.707$: they are 45° apart, not 90°. The update has been distorted, not just rounded.

**What the workaround costs.** To get $O$ right under row shards, every rank sends its rows to one *owner* rank (a gather), the owner runs Newton-Schulz, and the owner sends each rank its rows of $O$ back (a scatter). The owner already has $1/W$ of the rows, so per matrix

$$
\text{elements moved per optimizer step} = 2\cdot\frac{W-1}{W}\cdot mn,
$$

which summed over all Muon matrices is about $2P_{\text{Muon}}$ elements per step, on top of FSDP's usual traffic. AdamW pays none of it.

### E.3 Three placements

FlexShard ([repository](https://github.com/meta-pytorch/flex_shard), integrated into TorchTitan) names the options. Its README calls the owned placement `BucketedOwned`; the TorchTitan post calls it `Owned`.

| Placement | What each rank stores | Optimizer step for Muon | Good for |
|---|---|---|---|
| **Shard** (FSDP2's `Shard(0)`) | about $1/W$ of the rows of *every* matrix | gather → Newton-Schulz → scatter, $2\frac{W-1}{W}mn$ elements per matrix | elementwise optimizers (AdamW) |
| **Owned** | *whole* matrices, about $1/W$ of them | local, **zero** communication | Muon and other matrix optimizers |
| **BlockShard** | whole blocks of rows (for example 128-row tiles) | local per block | block-quantized (FP8) all-gathers (E.6) |

Forward and backward still need the full weights on every rank, as in FSDP. With **Owned**, the all-gather before a layer becomes, in effect, a broadcast from each matrix's owner, and the gradient is *reduced* to the owner instead of reduce-scattered. These collectives exist under both placements and move about the same number of bytes. The saving is the extra gather and scatter inside the optimizer step, and with it the wait for the slowest matrix.

Owned has two costs of its own:

1. **Memory is no longer exactly $1/W$ per rank.** A rank that owns a $3072\times768$ MLP matrix stores more than one that owns a $768\times768$ projection.
2. **Compute balance.** The optimizer step finishes when the busiest rank finishes. That leads to the scheduling problem in E.4.

### E.4 Who owns which matrix: longest-processing-time first

Each matrix $j$ has a Newton-Schulz cost $c_j = k\,(4r_j^2 s_j + 2r_j^3)$ FLOPs ($k$ steps, $r_j = \min$, $s_j = \max$ of its shape; 03.5's `newton_schulz_flops`). We want to give the matrices to $W$ ranks so that the largest per-rank total, the **makespan**, is as small as possible. Finding the best assignment exactly is NP-hard, but a greedy rule is close to optimal:

**LPT (longest processing time first):** sort the matrices from most to least expensive, then give each one to the rank whose total is currently smallest.

Graham (1969) proved that LPT's makespan is at most $\left(\tfrac43 - \tfrac1{3W}\right)$ times the optimum. Yandex's AliceAI report uses this rule for distributed Muon: "units are sorted from most to least expensive and assigned to the least-loaded compute groups" ([arXiv 2611.34529](https://arxiv.org/abs/2611.34529), section 4.2.2).

**By hand.** Costs $[4, 7, 4, 5]$ (in the order the model lists them), $W = 2$.

- *Round-robin* (matrix $i$ to rank $i \bmod 2$): rank 0 gets $4+4 = 8$ and rank 1 gets $7+5 = 12$. Makespan 12, imbalance $\max/\text{mean} = 12/10 = 1.2$.
- *LPT:* in sorted order $7, 5, 4, 4$. 7 goes to rank 0 and 5 to rank 1. The first 4 goes to the less-loaded rank 1 (total 9). The second 4 goes to rank 0, since $7 < 9$ (total 11). Makespan 11. The four matrices cannot be split better than 11/9, so here LPT is optimal.

**When LPT is not optimal.** With costs $[3, 3, 2, 2, 2]$ on $W = 2$, LPT gives $3+2+2 = 7$ against $3+2 = 5$, but the optimum is $3+3 = 6$ against $2+2+2 = 6$. The ratio $7/6$ is exactly Graham's bound for $W = 2$ ($\tfrac43 - \tfrac16 = \tfrac76$), so the bound cannot be improved.

**Too few matrices.** Ownership needs many more matrices than ranks. A dense model has only a few per layer (GPT-2 small: 48 Muon matrices in total). An MoE has one matrix per expert per projection: the 951.9B EUROPA model below has 384 routed experts per layer. That is why "whole-expert ownership" works at 1T scale: each rank owns complete expert matrices. The run below still gathered its *dense* matrices (attention projections) to an owner, but it overlapped that traffic with each rank's expert Newton-Schulz.

### E.5 Tensor shapes, dtype, device

| Object | Shape | dtype | Where |
|---|---|---|---|
| a Muon matrix $W_j$, its gradient and its momentum | $(m_j, n_j)$, whole on its owner under Owned; rows $\approx m_j/W$ on every rank under Shard | weights in bf16 or fp32 (08.3), momentum fp32 | owner GPU (or the host memory of that GPU, with offload) |
| update $U_j$ fed to Newton-Schulz | $(m_j, n_j)$ | bf16 inside the iteration (03.5) | owner GPU |
| owner table | one integer per matrix, fixed before training | int | every rank (same table) |
| FP8 weight tile and its scale (E.6) | $128\times128$ tile, 1 scale per tile | fp8 values, fp32 scale | must sit on one rank |

### E.6 BlockShard: keep a quantization block on one rank

FP8 training recipes quantize weights in blocks. The scale of each block is computed from the block's largest absolute value, the same per-group idea as in [08.8](lessons/module-08/lesson-08.md). Gathering weights in FP8 instead of BF16 halves the all-gather bytes. That only works if each rank can quantize its own shard, though, which requires that no block straddles two ranks.

**By hand.** Take a weight with 512 rows, 128-row blocks (4 blocks), and $W = 3$.

- *Even split* (FSDP): 171, 171 and 170 rows, so the boundaries fall at rows 171 and 342. Row 171 lies inside block 1 (rows 128–255) and row 342 inside block 2 (rows 256–383), so **2 of the 4 blocks are cut**. For each cut block, two ranks hold half of it each. They must exchange partial maxima in an extra collective before they can quantize, or else fall back to gathering in BF16.
- *Block-aligned:* deal whole blocks, 2 + 1 + 1, which gives 256, 128 and 128 rows. No block is cut, but rank 0 now stores $256/170.7 = 1.5\times$ the average. This is the same balance-versus-alignment trade as in E.3.

TorchTitan reports up to **20% faster end-to-end steps** on Llama 3 405B at 256 H100s from block-aligned FP8 all-gathers (~50% less all-gather volume) **(company claim)** ([TorchTitan update](https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/)).

### E.7 From scratch: `llmre.distributed.owned_sharding`

The new module `code/src/llmre/distributed/owned_sharding.py` sits next to 09.1's collectives and reuses 03.5's `newton_schulz` unchanged. Like the rest of `llmre.distributed`, it is a single-process simulation: ranks are list indices, and communication is counted rather than performed.

- `shardwise_newton_schulz(G, W)`: the wrong way (E.2).
- `gather_scatter_newton_schulz(G, W)`: the correct, communicating way. Returns the result and the number of elements moved.
- `round_robin_assign`, `lpt_assign`, `rank_loads`, `imbalance`, `newton_schulz_costs`: the scheduling of E.4.
- `owned_muon_orthogonalize(updates, owners, W)`: each rank orthogonalizes only the matrices it owns.
- `optimizer_step_comm_elements(shapes, W, "shard" | "owned")`: E.2's formula, and 0 under ownership.
- `block_aligned_bounds(rows, W, block)` and `blocks_split_by_shards(bounds, block)`: E.6.

Tests in `code/tests/test_owned_sharding.py` check the hand examples of E.2, E.4 and E.6 exactly. They check that LPT stays within Graham's bound of a brute-force optimum on random cases. Two **reduction tests** show that gather-and-scatter and `Owned` both give bit-for-bit the same tensors as single-process `newton_schulz`, which is the point of the whole design: placement changes where the work runs, never the result.

```bash
cd code && PYTHONPATH=src python experiments/owned_sharding_costs.py
```

It takes the 48 Muon matrices of GPT-2 small (12 layers, $C = 768$, built on the `meta` device so no memory is allocated) and prints:

```text
GPT-2 small: 48 Muon matrices, 84.9M elements, 1522.0 GFLOP of Newton-Schulz per step
  W  round-robin    LPT  shard: elements moved  owned
  2        1.143  1.000                84.9 M      0
  4        1.286  1.000               127.4 M      0
  8        1.286  1.024               148.6 M      0
 16        1.286  1.095               159.3 M      0
 64        1.714  1.714               167.2 M      0
small GPT, 3 ranks owning [2, 3, 3] matrices: identical to single-process Newton-Schulz: True
```

**Expected observations.** LPT balances the load almost perfectly while there are several matrices per rank. Round-robin does not, because it ignores that the $768\times3072$ MLP matrices cost far more than the $768\times768$ projection. The elements moved under Shard approach $2\times 84.9$M as $W$ grows, which is E.2's $2\frac{W-1}{W}$. At $W = 64$ there are fewer matrices than ranks: 16 ranks own nothing, and no schedule can beat an imbalance of $1.714$, which is set by the single largest matrix. That is the E.4 limit, and it is why whole-matrix ownership pays off for MoE experts and less so for dense models on many GPUs.

### E.8 At scale: what has been published

**Publicly documented (company or consortium claims for all numbers):**

- **TorchTitan + FlexShard** ([PyTorch blog, 2026-10-22](https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/)): Muon parameters are sharded with `Owned` and `BlockShard`, "eliminating the need for All Gather collectives before performing the optimizer update". The optimizer step is up to **79% shorter** than an FSDP-only implementation on DeepSeek-V3 at 256 H100s.
- **EUROPA 1T MoE** (Domyn, Fraunhofer IAIS/IIS; [PyTorch blog, 2026-11-12](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)): 951.9B total / 32.8B active parameters, 74 layers, 384 routed experts (top-8), 65,536-token sequences. It ran on 4 replicas of 384 GH200 GPUs, with 384-way FSDP and 4-way expert parallelism inside each node. Muon handles every matrix except the router and embeddings, about 99.5% of the parameters. Experts are sharded by whole expert, and the fixes were upstreamed to TorchTitan and PyTorch. Moving Newton-Schulz from the Grace CPU to the GPU, while the parameters stay offloaded, cut the optimizer step from **41.7 s to 2.2 s** and raised throughput from 441 to 597 tokens/s per GPU.
- **Yandex AliceAI-Foundation-80B-A3B** ([arXiv 2611.34529](https://arxiv.org/abs/2611.34529)): an independent implementation of the same idea under FSDP. MoE tensors are split along the expert axis, each matrix gets an owner GPU by LPT, and Newton-Schulz for one stage overlaps with gathering the next. They report that this "approximately halves optimizer-step time in the final training run".

**The memory arithmetic of the 1T run.** You can check these numbers with the formulas from section 2 and [03.5](lessons/module-03/lesson-05.md) section 6. Our arithmetic is marked as such.

- *Optimizer state.* Muon keeps one fp32 buffer per parameter and AdamW two. With 99.5% of $P = 951.9$B on Muon, the state is $(0.995\cdot 4 + 0.005\cdot 8)\,P \approx 3.83$ TB, or **≈ 10.0 GB per rank** over 384-way sharding. All-AdamW would need $8P/384 \approx$ **19.8 GB** (our arithmetic). The post says removing the second state was "instrumental" in fitting 65,536-token sequences.
- *Activations.* With activation checkpointing (keep only each layer's input, recompute the inside during backward), the stored layer inputs alone are $74 \times 65{,}536 \times 6{,}144 \times 2$ bytes $\approx 55.5$ GiB per GPU in bf16. That does not fit next to the weights in 96 GB of HBM, so they are copied to the Grace CPU's memory after the forward pass and brought back one layer before they are needed (+37% throughput, per the post).
- *Allocator pools (a debugging lesson).* PyTorch's CUDA caching allocator keeps a **separate pool per CUDA stream**, and memory freed on one stream is reused only by that stream. FSDP runs its communication on side streams. At peak, the side-stream pools held 27.3 GiB of which only 6.4 GiB was in use, so the compute stream could not find a 4 GiB block although 20+ GiB was free. Running the all-gather setup on the compute stream (FSDP2's `unshard_async_op`, being made public in PyTorch #202343) brought peak reserved memory from 88.1 to 74.6 GiB.

**Reasonable industry practice:** whole-matrix (or whole-expert) ownership for matrix optimizers at scale. Megatron Core's layer-wise distributed optimizer (03.5 section 6), TorchTitan/FlexShard and Yandex's implementation are three independent versions of it. **Inference:** that this becomes the default placement in general-purpose FSDP. FlexShard's own README still calls the library experimental.

### E.9 Side by side, and when to keep plain FSDP sharding

| | FSDP row shard + gather/scatter | Owned (whole matrices) |
|---|---|---|
| Optimizer-step communication (Muon) | $\approx 2\frac{W-1}{W}$ of every matrix | 0 |
| Per-rank memory | exactly $\approx 1/W$ | depends on which matrices a rank owns |
| Load balance of the optimizer step | even (but everyone waits for every gather) | needs a schedule (LPT); fails when there are fewer matrices than ranks |
| Correct for AdamW | yes | yes |
| Needs a new library or placement | no | yes (FlexShard, Megatron, custom code) |

**Keep plain row sharding** when the optimizer is elementwise (AdamW, SGD): ownership buys nothing there. Keep it, too, when a dense model has far fewer matrices than ranks, so that ownership leaves GPUs idle, and when per-rank memory must be exactly even because you are at the edge of HBM. For Muon on an MoE, ownership is the documented choice.

### Exercise: assign the experts

An MoE layer has 6 expert matrices with Newton-Schulz costs $[9, 8, 6, 5, 4, 4]$ (arbitrary units), and $W = 3$ ranks. **(a)** Assign them with LPT and give each rank's load and the imbalance. **(b)** What is the best possible makespan? **(c)** Under row sharding with gather-and-scatter, what fraction of each matrix crosses the network in the optimizer step?

<details><summary>Hint</summary>

Sort in decreasing order (it is already sorted), then repeatedly give the next matrix to the rank with the smallest total. For (b), the total is 36, so no schedule can beat $36/3 = 12$. Check whether 12 is reachable.

</details>

<details><summary>Stronger hint</summary>

The first three matrices go to ranks 0, 1 and 2 (totals 9, 8, 6). The next one (5) goes to rank 2. For (c), use E.2's formula $2\frac{W-1}{W}$.

</details>

<details><summary>Solution</summary>

**(a)** $9 \to r_0$ (9), $8 \to r_1$ (8), $6 \to r_2$ (6), $5 \to r_2$ (11), $4 \to r_1$ (12), and the last $4 \to r_0$ (13). Loads are $13, 12, 11$, mean 12, so the imbalance is $13/12 \approx 1.083$.

**(b)** $\{9\}$ cannot be paired to reach exactly 12 using the remaining costs ($9 + 3$ would need a 3), so 12 is impossible. With $\{9, 4\} = 13$, $\{8, 4\} = 12$ and $\{6, 5\} = 11$, the makespan 13 is optimal, and LPT found it. Graham's bound for $W = 3$ is $\tfrac43 - \tfrac19 = \tfrac{11}{9}$, so LPT can never be worse than $12 \cdot 11/9 \approx 14.7$ here.

**(c)** $2\cdot\frac{2}{3} = \frac43$ of each matrix's elements, i.e. more than the matrix itself, because two thirds of it travels to the owner and two thirds of the result travels back. Under Owned, none of it does.

</details>

### Debugging exercise

A colleague adds Muon to an FSDP job and, to avoid communication, calls `newton_schulz` on each rank's local shard of every matrix. Training runs, the loss goes down, but it is clearly worse than a single-GPU Muon run at the same step count. Worse, the gap grows when they go from 8 to 32 GPUs. What is wrong, and how would you prove it in a unit test?

<details><summary>Answer</summary>

Each rank orthogonalizes only its rows (E.2). The rows of the stacked update are orthonormal within each shard but not across shards, so the step is not Muon's step. With more GPUs each shard has fewer rows, and the update approaches "normalize each small group of rows", which is far from orthogonalizing the whole matrix. That is why the gap grows with $W$. The test: compare `shardwise_newton_schulz(G, W)` against `newton_schulz(G)` (they differ) and `owned_muon_orthogonalize` against `newton_schulz` (they are equal), as `code/tests/test_owned_sharding.py` does. The fix is to gather to an owner, or to use an Owned placement.

</details>

### Common mistakes

- **Applying Newton-Schulz to FSDP shards.** It silently changes the optimizer (E.2). Yandex's report states it directly: "Applying Newton–Schulz independently to FSDP shards is not equivalent to orthogonalizing the full matrix."
- **Assigning owners round-robin.** Matrix costs differ by large factors, and the step waits for the busiest rank. Use the Newton-Schulz FLOPs as costs and LPT.
- **Expecting ownership to cut forward/backward traffic.** It does not. Weights still have to reach every rank for compute. Only the optimizer-step gather and scatter disappear.
- **Owning more ranks than there are matrices.** With $W$ larger than the number of matrices, some ranks idle, and no schedule can fix it (E.7, $W = 64$). Own experts, and gather the few dense matrices.
- **Reading "free memory" from `nvidia-smi` when the allocator is per stream.** Memory cached by a side stream cannot serve the compute stream (E.8). Inspect the allocator's per-stream state, for example with a memory snapshot, before you conclude that there is fragmentation.

### What to read / what to skip

- **[TorchTitan update](https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/)**: read the FlexShard section (placements, Muon, FP8 all-gathers). Skim the rest of the post unless you use TorchTitan.
- **[EUROPA 1T MoE post](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)**: read all of it. It is short and every section is a memory or communication argument you can check with this lesson's arithmetic.
- **[AliceAI report, arXiv 2611.34529](https://arxiv.org/abs/2611.34529)**: read section 4.2.2 (distributed Muon) only. The architecture and data sections are outside this lesson.
- **[FlexShard README](https://github.com/meta-pytorch/flex_shard)**: skim the placement table. The API is experimental and will change.

### Check yourself (extension)

<details><summary>Why is an even flat split fine for AdamW but not for Muon?</summary>

AdamW's update is elementwise, so each rank can update any subset of entries on its own. Muon's Newton-Schulz mixes all entries of a matrix, so a rank holding only some rows cannot compute its part of the result without the rest of the matrix.

</details>

<details><summary>Under row sharding, how many elements does Muon's optimizer step move for one $m\times n$ matrix, and under Owned?</summary>

About $2\frac{W-1}{W}mn$: the gather to the owner plus the scatter of the result. Under Owned it moves zero, because the owner already holds the whole matrix and its momentum.

</details>

<details><summary>What does the LPT rule do, and what guarantee does it have?</summary>

It sorts the jobs from most to least expensive and gives each to the currently least-loaded rank. Its makespan is at most $(\tfrac43 - \tfrac1{3W})$ times the optimum (Graham 1969). The bound is tight, for example $7/6$ on costs $3,3,2,2,2$ with $W = 2$.

</details>

<details><summary>Why does block-aligned sharding matter for FP8 all-gathers?</summary>

Each FP8 block has one scale, computed from the whole block. If a shard boundary cuts a block, no single rank can compute that scale: an extra collective is needed, or the weights are gathered in BF16 at twice the bytes. Aligning the shards to blocks removes both, at the cost of less even memory.

</details>

<details><summary>Why did whole-expert ownership work for the 951.9B MoE when it would leave GPUs idle for GPT-2 small on 64 GPUs?</summary>

The MoE has hundreds of expert matrices per layer, many more than ranks, so LPT can balance them. GPT-2 small has 48 Muon matrices, so on 64 ranks at least 16 own nothing, and the step waits for the rank holding the largest matrix (imbalance 1.71 in E.7).

</details>

**Hardware track (extension).** Everything above runs on one CPU in a few seconds (0 GPU-hours). The real effect needs a multi-node FSDP job with Muon. The published numbers come from 256 H100s (TorchTitan) and 1,536 GH200s (EUROPA).

## Next

ZeRO/FSDP let a model *fit* by sharding its memory across data-parallel workers, but they still run every layer's full computation on each worker (after gathering its weights). When even a single layer's compute or activations are too big — or when you want to split the *math* itself across devices — you need model parallelism: splitting individual matmuls (tensor parallelism), assigning layer ranges to different devices (pipeline parallelism), and routing experts (expert parallelism).

Continue to [09.3 · Tensor / pipeline / expert parallelism](lessons/module-09/lesson-03.md).
