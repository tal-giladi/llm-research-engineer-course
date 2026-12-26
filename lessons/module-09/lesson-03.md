# 09.3 · Tensor / pipeline / expert parallelism

<div class="prereq">
<p><strong>Prerequisites:</strong> ZeRO/FSDP sharding of the model-state buckets and the all-gather / reduce-scatter collectives from <a href="#/lessons/module-09/lesson-02">09.2 · ZeRO &amp; FSDP</a>; all-reduce (and the fact that a ring all-reduce is a reduce-scatter followed by an all-gather) from <a href="#/lessons/module-09/lesson-01">09.1 · Data parallelism, all-reduce, DDP</a>; the Transformer block — attention + MLP, the MLP's $C\to 4C$ and $4C\to C$ Linears — from <a href="#/lessons/module-06/lesson-01">06.1 · Assembling GPT-2</a>; online softmax from <a href="#/lessons/module-08/lesson-04">08.4</a>.</p>
<p><strong>You will learn:</strong> the four ways to split the <em>model itself</em> when one device can't hold or compute it: <strong>tensor parallelism</strong> (split each matmul by width — the Megatron column-then-row split, worked with exact numbers — plus its <strong>sequence-parallel</strong> add-on); <strong>pipeline parallelism</strong> (split the layer stack into stages, and the "bubble" micro-batches shrink); <strong>context parallelism</strong> (split the sequence, ring attention); and <strong>expert parallelism</strong> for MoE. Then how they combine, how they map to hardware, and which framework does what.</p>
<p><strong>Why this matters for ML:</strong> data parallelism and ZeRO get you far, but frontier models are trained with several of these axes at once — data × tensor × pipeline, with context parallelism for long sequences and expert parallelism for MoE. Knowing what each axis splits, and what it costs in communication, is how you read a large-model training report and how you'd plan one.</p>
</div>

<div class="callout warn"><p><strong>Single-CPU note.</strong> No real multi-device run is possible here, so the examples below are <em>simulated in one process</em> — we compute each "device's" partial result with plain NumPy and combine them exactly as the collective would. That reproduces the numbers; the point of real model parallelism (fitting something that doesn't fit on one device, and computing it faster) can only be shown on real hardware, noted in the <code>&lt;div class="hw"&gt;</code> box.</p></div>

## 1. When data parallelism and ZeRO run out

Data parallelism ([09.1](lessons/module-09/lesson-01.md)) replicates the model and splits the *data*. ZeRO/FSDP ([09.2](lessons/module-09/lesson-02.md)) shard the model's *memory* but still run each layer's full computation on one device (after gathering its weights). Both assume a single device can, at least momentarily, hold and compute one layer for the whole sequence. When that breaks — a layer's weights or its activations are too large for one device — you must split the **model itself**. There are four axes to cut along:

| Axis | What it splits | What crosses the wire | Typical link |
|---|---|---|---|
| **Tensor** (section 2) | each matmul, by width | one all-reduce per block, every layer, forward and backward | fastest only (NVLink, within a node) |
| **Pipeline** (section 3) | the layer stack, by depth | activations at stage boundaries | slower is fine (across nodes) |
| **Context** (section 4) | the sequence, by token position | key/value blocks passed around a ring, inside attention | fast; overlapped with compute |
| **Expert** (section 5) | an MoE's experts | tokens, in an all-to-all, at every MoE layer | fast, high bandwidth |

Data parallelism / ZeRO (split the data / shard the memory) compose on top of all four. Section 6 puts them together.

<div class="callout key"><p>Four ways to cut up a model: <strong>tensor</strong> splits <em>within</em> a layer (width), <strong>pipeline</strong> splits <em>across</em> layers (depth), <strong>context</strong> splits the <em>sequence</em> (tokens), <strong>expert</strong> splits an MoE's <em>experts</em>. Each has a different communication cost, and that cost decides where on the hardware it runs.</p></div>

## 2. Tensor parallelism: split the matmul (Megatron style)

The dominant compute in a Transformer is matmuls against weight matrices ([07.4](lessons/module-07/lesson-04.md)). Tensor parallelism splits one such matmul across `W` devices so no device holds the whole weight. The elegant part, from **Megatron-LM**, is choosing *how* to split so that the two matmuls of an MLP need only **one** communication between them.

<div class="callout"><p><strong>How is this different from FlashAttention?</strong> They solve different problems. FlashAttention (<a href="#/lessons/module-08/lesson-04">08.4</a>) fixes a problem <em>inside one GPU</em>: its arithmetic units sit idle waiting for data from HBM. Tensor parallelism fixes problems <em>across GPUs</em>: one GPU has too little <strong>compute</strong> or too little <strong>memory capacity</strong> for the layer.<br><br>
<strong>1. FlashAttention does not cut FLOPs.</strong> It computes exactly the same math. It just never writes the $N \times N$ score matrix to HBM, working through it in tiles that fit in on-chip SRAM. Attention also isn't where most FLOPs go. Per token per layer, the weight matmuls (Q/K/V and output projections plus the MLP) cost about $24d^2$, and the attention scores (QKᵀ and the multiply by V) cost about $4Nd$. With $d = 4096$ and $N = 4096$ that is $\approx 403$M against $\approx 67$M FLOPs, so attention is about 14%. It only overtakes the weight matmuls when $N > 6d$, around 24k tokens here.<br><br>
<strong>2. FlashAttention tiles activations, not weights.</strong> The pieces it cuts are Q, K, V and the score matrix, the per-token data flowing through attention. $W_Q, W_K, W_V, W_O$ and the MLP weights stay on the GPU in full.<br><br>
<strong>3. It tiles in time, not across devices.</strong> Its tiles are processed one after another on the same GPU, and Q, K and V still sit in that GPU's HBM in full; only one block at a time is pulled into fast memory. Tiling changes how much is held in fast memory at a given moment, not how much the GPU must store. The one thing it stops storing is the score matrix. With $N = 8192$, 64 heads and bf16 that is $8192^2 \times 64 \times 2 \approx 8.6$ GB per layer, a real saving, but it doesn't touch the weights. A 70B model is 140 GB of bf16 weights, more than an 80 GB GPU holds.<br><br>
Tensor parallelism <strong>shards the weight matrices across GPUs</strong>: GPU 0 keeps half of $W_Q$'s columns and GPU 1 the other half, and neither ever stores the full matrix. Each GPU does $1/W$ of the layer's FLOPs and stores $1/W$ of its weights. The price is traffic <em>between</em> GPUs, an all-reduce after every attention block and every MLP block in both forward and backward. That is why TP normally stays inside one NVLink-connected node.</p></div>

### The column-then-row trick for an MLP

A Transformer MLP is two matmuls with a nonlinearity between them ([06.1](lessons/module-06/lesson-01.md)):

$$
Y = \operatorname{ReLU}(X A)\, B,
$$

where $A$ is the $C \to 4C$ "up" projection and $B$ is the $4C \to C$ "down" projection. (We use ReLU here for a clean worked example; GPT-2 uses GELU — the splitting is identical.) Megatron splits the two weights *complementarily*:

- **Column-parallel on $A$.** Split $A$ by its **columns** into $[A_0 \mid A_1 \mid \dots]$, one block of columns per device. Device $d$ computes $X A_d$, producing its own slice of the hidden activations. Because ReLU is applied **element-wise**, each device can apply it to its own slice *independently* — no communication needed. This is why the split is placed before the nonlinearity.
- **Row-parallel on $B$.** Split $B$ by its **rows** into $\left[\begin{smallmatrix}B_0\\B_1\\\vdots\end{smallmatrix}\right]$, matching the hidden slices. Device $d$ computes $\operatorname{ReLU}(X A_d)\, B_d$, which is a **partial** output — it has the full output shape but contains only device $d$'s contribution.
- **All-reduce to finish.** The full output is the *sum* of the partials: $Y = \sum_d \operatorname{ReLU}(X A_d)\, B_d$. One all-reduce ([09.1](lessons/module-09/lesson-01.md)) sums them across devices, and every device ends with the complete $Y$.

The reason this pairing is bandwidth-thrifty: the intermediate $4C$-wide hidden activations never have to be communicated (each device keeps its own slice through the ReLU); only the final $C$-wide output is all-reduced, once per MLP in the forward pass (and once in backward).

<div class="callout key"><p>Megatron MLP: <strong>column-split the first matmul</strong> (so the element-wise nonlinearity stays local), <strong>row-split the second</strong> (so each device makes a partial output), then <strong>all-reduce the partials into the full output</strong>. One collective per MLP per pass — the wide hidden layer is never communicated.</p></div>

### Worked example, by hand

Take one token, $C = 2$ so the hidden width is $4$, and split across `W = 2` devices. Let

$$
X = [1,\ 2], \qquad
A = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 2 \end{bmatrix}, \qquad
B = \begin{bmatrix} 1 & 0 \\ 2 & 1 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}.
$$

**Single-device reference.** $XA = [1,\ 2,\ 4,\ 5]$, then $\operatorname{ReLU}$ leaves it unchanged (all positive), then $(XA)B = [1\cdot1 + 2\cdot2 + 4\cdot0 + 5\cdot1,\ \ 1\cdot0 + 2\cdot1 + 4\cdot1 + 5\cdot1] = [10,\ 11]$.

**Split across two devices.** Columns 1–2 of $A$ and rows 1–2 of $B$ go to device 0; columns 3–4 and rows 3–4 to device 1:

$$
A_0 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix},\ 
B_0 = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix};
\qquad
A_1 = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix},\ 
B_1 = \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix}.
$$

- **Device 0:** $h_0 = \operatorname{ReLU}(X A_0) = [1,\ 2]$; partial $y_0 = h_0 B_0 = [1\cdot1+2\cdot2,\ \ 1\cdot0+2\cdot1] = [5,\ 2]$.
- **Device 1:** $h_1 = \operatorname{ReLU}(X A_1) = [4,\ 5]$; partial $y_1 = h_1 B_1 = [4\cdot0+5\cdot1,\ \ 4\cdot1+5\cdot1] = [5,\ 9]$.
- **All-reduce (sum):** $y_0 + y_1 = [5{+}5,\ 2{+}9] = [10,\ 11]$ — exactly the single-device output.

Each device only ever held **half** of $A$ and **half** of $B$ and computed on a hidden slice of width 2 instead of 4 — that is the point: a matmul too big for one device, split across two, reassembled with one all-reduce. Verified:

```python
import numpy as np
X = np.array([[1., 2.]])
A = np.array([[1.,0.,2.,1.], [0.,1.,1.,2.]]); B = np.array([[1.,0.],[2.,1.],[0.,1.],[1.,1.]])
relu = lambda z: np.maximum(z, 0)
single = relu(X @ A) @ B                                   # [[10. 11.]]
y0 = relu(X @ A[:, :2]) @ B[:2, :]                         # device 0 partial [[5. 2.]]
y1 = relu(X @ A[:, 2:]) @ B[2:, :]                         # device 1 partial [[5. 9.]]
print(single, y0 + y1, np.allclose(single, y0 + y1))      # [[10. 11.]] [[10. 11.]] True
```

### Attention: split by heads

Attention is tensor-parallelized the same way, and it splits even more naturally: give each device a subset of the **attention heads** (06.1 showed heads are independent). The Q, K, V projections are column-parallel (device $d$ gets the columns that produce its heads), each device runs its heads' full attention locally, and the output projection is row-parallel, finished with one all-reduce — the same column-then-row shape as the MLP. So a Transformer block costs **two all-reduces in the forward pass** (one after attention, one after the MLP) and two in the backward pass.

### Sequence parallelism: tensor parallelism's add-on for the rest of the block

Tensor parallelism splits the matmuls, but a block also has LayerNorm, dropout and the residual add between them. Plain TP runs those on the *full* all-reduced output, so every TP device keeps a complete copy of their activations for all `T` tokens — memory that does not shrink as you add TP devices.

Megatron's **sequence parallelism** fixes this. Those operations work on each token separately, so each TP device can keep only its own `T/W` tokens for them. The trick is that an all-reduce is a **reduce-scatter followed by an all-gather** (the ring from [09.1](lessons/module-09/lesson-01.md)), and you can run something useful between the two halves:

1. **Reduce-scatter** the row-parallel partial outputs: sum them, but give each device only its own slice of tokens.
2. Run LayerNorm / dropout / residual on that slice — each device on `T/W` tokens.
3. **All-gather** the slices back to the full sequence right before the next column-parallel matmul, which needs every token.

Worked with two tokens on `W = 2` devices: the partial outputs are $y_0 = \left[\begin{smallmatrix}5 & 2\\1 & 0\end{smallmatrix}\right]$ and $y_1 = \left[\begin{smallmatrix}5 & 9\\3 & 4\end{smallmatrix}\right]$ (row = token). Plain TP all-reduces and both devices hold the full sum $\left[\begin{smallmatrix}10 & 11\\4 & 4\end{smallmatrix}\right]$, then both run LayerNorm on both tokens. With sequence parallelism, the reduce-scatter leaves device 0 with token 0's row $[10,\ 11]$ and device 1 with token 1's row $[4,\ 4]$; each runs LayerNorm on its one row; the all-gather then rebuilds the two-row matrix for the next matmul.

The bytes on the wire are the same (reduce-scatter + all-gather *is* the all-reduce, just split in two), and those activations now take `1/W` of the memory. That is why sequence parallelism is not a separate axis: it runs on the **same devices** as TP and is switched on together with it.

<div class="callout warn"><p><strong>Name clash.</strong> In Megatron, "sequence parallelism" means this TP add-on. Other papers and frameworks (DeepSpeed Ulysses, ring attention) use "sequence parallelism" for splitting the <em>whole</em> layer by token, attention included — which this course calls <strong>context parallelism</strong> (section 4). When you read a report, check which one it means.</p></div>

### Cost, and where it runs

Because tensor parallelism all-reduces on *every* layer's forward and backward, it is communication-heavy and is normally confined to devices with the fastest link — the GPUs *within* one node, over NVLink — at degree 2 to 8. Pipeline and data parallelism go across nodes.

### Tensor parallelism in inference

The same column-then-row split serves a trained model: each GPU holds a slice of every weight matrix, and each block still needs its all-reduces in the forward pass (training adds the backward ones on top). For inference it is the main tool: a model too big for one GPU, e.g. a 70B model in bf16 (~140 GB), is split across 2, 4 or 8 GPUs in one node with TP — vLLM's <code>--tensor-parallel-size 8</code> does exactly that. It also lowers per-token latency, because every GPU computes only a fraction of each matmul.

<div class="callout key"><p>Tensor parallelism: MLP and attention (by heads) both use column-then-row, so a block costs two all-reduces per pass. <strong>Sequence parallelism</strong> splits each all-reduce into reduce-scatter + all-gather and runs LayerNorm/dropout on <code>T/W</code> tokens in between — same bytes, less activation memory, same devices. TP needs the fastest link, so it stays within a node; it is used for both training and inference.</p></div>

## 3. Pipeline parallelism: split the layer stack

Tensor parallelism splits *within* a layer. **Pipeline parallelism** splits *across* layers: assign a contiguous range of layers to each device ("stage"). With 4 stages and 32 layers, stage 0 holds layers 0–7, stage 1 holds 8–15, and so on. A forward pass flows stage 0 → stage 1 → … → stage 3; backward flows in reverse. Each device stores and computes only its slice of the depth, so a model far deeper than one device can hold now fits. Only the activations at stage boundaries cross the wire, which is why pipeline parallelism tolerates slower links than TP.

### The bubble

The naive version is badly inefficient. If you push one batch through, then while stage 0 computes, stages 1–3 sit idle waiting for its output; when the batch reaches stage 3, stages 0–2 are idle. Most devices are idle most of the time — the wasted time is the **pipeline bubble**.

The fix is to split the batch into `m` **micro-batches** and feed them in a staggered stream (this reuses the micro-batch idea of [07.2](lessons/module-07/lesson-02.md)). As soon as stage 0 finishes micro-batch 1 and passes it to stage 1, it starts micro-batch 2 — so after a short fill, *all* stages are busy on different micro-batches at once, like an assembly line. The bubble is the fill + drain time at the ends of the pipe.

For `S` stages and `m` micro-batches, the bubble is the fraction of time lost to fill/drain:

$$
\text{bubble fraction} = \frac{S - 1}{m + S - 1}.
$$

The intuition: it takes $S-1$ "slots" to fill the pipe before the last stage starts, and another $S-1$ to drain it, spread over a schedule of $m + S - 1$ slots. More micro-batches `m` amortize the fixed $S-1$ fill/drain over more useful work, shrinking the bubble.

### Worked bubble

With `S = 4` stages:

```python
S = 4
for m in (1, 4, 8, 16, 32):
    print(f"m={m:2d}  bubble = {(S-1)/(m+S-1):.3f}")
# m= 1  bubble = 0.750
# m= 4  bubble = 0.429
# m= 8  bubble = 0.273
# m=16  bubble = 0.158
# m=32  bubble = 0.086
```

One micro-batch wastes 75% of the hardware; 8 micro-batches cut it to 27%; 32 to under 9%. This is why pipeline schedules use many micro-batches — and why more sophisticated schedules (GPipe, and the interleaved "1F1B" of Megatron/DeepSpeed) exist to shrink the bubble and the activation memory further.

<div class="callout key"><p>Pipeline bubble $= \dfrac{S-1}{m + S - 1}$ for $S$ stages and $m$ micro-batches. The bubble is fixed fill/drain overhead; raising $m$ amortizes it. Rule of thumb: use $m \gg S$ (e.g. $m \geq 4S$) to keep the bubble small.</p></div>

### Tradeoffs

- **Activation memory.** Micro-batches must be numerous to hide the bubble, but each in-flight micro-batch keeps its activations alive for its backward pass, so activation memory grows with the number of concurrent micro-batches — the schedule (GPipe vs. 1F1B) is largely about managing that.
- **Load balance.** A stage stalls if its input isn't ready, so the layers must be split so each stage has equal compute; an uneven split leaves fast stages idling on slow ones.
- **Inference.** Pipeline parallelism is used less than TP in inference, because its bubble adds latency to every generated token.

## 4. Context parallelism: split the sequence (ring attention)

Tensor parallelism, even with its sequence-parallel add-on, still runs **attention** on the full sequence on every TP device. Attention's memory grows with `T` (the score matrix is $T \times T$; FlashAttention avoids storing it, but the activations still grow with `T`), so at a context of hundreds of thousands of tokens one device can't hold one layer's attention for one sequence. **Context parallelism** cuts the sequence into `W` chunks and gives each device one chunk for the **whole layer** — every operation, attention included. With 4 devices and a 128k-token sequence, each device holds 32k tokens.

Everything except attention is per-token, so it just runs on the local chunk. Attention is the hard part: each query must see **every** key and value, and those live on other devices. **Ring attention** solves it:

1. Each device keeps the **queries** of its own chunk, and starts with its own **K/V chunk**.
2. It computes attention between its queries and the K/V chunk it currently holds, then **sends that K/V chunk to the next device in a ring** and receives one from the previous device.
3. After `W` steps every device's queries have seen every K/V chunk.
4. The partial results are merged with **online softmax** ([08.4](lessons/module-08/lesson-04.md)) — the same running max and running sum FlashAttention keeps — so no device ever needs the full row of scores. Sending the next chunk overlaps with computing on the current one, so the communication is mostly hidden.

### Worked merge, by hand

One query, four keys split into two chunks of two. Scores $s = [1,\ 2 \mid 0,\ 3]$, values (scalars for clarity) $v = [1,\ 2 \mid 3,\ 4]$. Exact attention output: $\sum_j e^{s_j} v_j / \sum_j e^{s_j} \approx 3.2327$.

- **Chunk 1** (local): max $m_1 = 2$; sum $\ell_1 = e^{1-2} + e^{2-2} = 0.3679 + 1 = 1.3679$; weighted values $n_1 = 0.3679\cdot1 + 1\cdot2 = 2.3679$.
- **Chunk 2** (arrived from the ring): max $m_2 = 3$; $\ell_2 = e^{0-3} + e^{3-3} = 0.0498 + 1 = 1.0498$; $n_2 = 0.0498\cdot3 + 1\cdot4 = 4.1494$.
- **Merge:** the new max is $3$, so rescale chunk 1 by $e^{m_1 - 3} = e^{-1} = 0.3679$: $\ell = 1.3679\cdot0.3679 + 1.0498 = 1.5530$, $n = 2.3679\cdot0.3679 + 4.1494 = 5.0205$, output $= n / \ell = 3.2327$ — the exact answer.

```python
import numpy as np
s = np.array([1., 2., 0., 3.]); v = np.array([1., 2., 3., 4.])
exact = (np.exp(s) * v).sum() / np.exp(s).sum()
def chunk(s, v):                       # one device's work on one K/V chunk
    m = s.max(); w = np.exp(s - m); return m, w.sum(), (w * v).sum()
(m1, l1, n1), (m2, l2, n2) = chunk(s[:2], v[:2]), chunk(s[2:], v[2:])
m = max(m1, m2)
l = l1 * np.exp(m1 - m) + l2 * np.exp(m2 - m)
n = n1 * np.exp(m1 - m) + n2 * np.exp(m2 - m)
print(exact, n / l)                    # 3.2327... 3.2327...
```

### Causal masking and load balance

With a causal mask, a query only attends to earlier keys. If device 0 holds the first chunk and device 3 the last, device 0's queries skip almost every K/V chunk while device 3's need all of them — device 3 does most of the work and the rest wait. Real implementations split the sequence into `2W` pieces and give each device one early and one late piece ("zigzag"), so every device does about the same amount of attention.

Context parallelism shrinks per-device activation and attention memory by `W` and is how models are trained on contexts of hundreds of thousands to millions of tokens. It runs on its own group of devices, on top of TP. (DeepSpeed Ulysses reaches the same goal differently: an all-to-all swaps a token split for a head split before attention, so each device runs full-sequence attention for a subset of heads, then swaps back.)

<div class="callout key"><p><strong>Context parallelism</strong> splits the whole layer by token. Everything but attention is local; attention passes K/V chunks around a ring and merges partial results with online softmax, overlapping the transfer with compute. Zigzag chunking balances causal attention. It is its own axis, unlike Megatron's sequence parallelism, which only splits LayerNorm/dropout inside the TP group.</p></div>

## 5. Expert parallelism: split an MoE's experts

**Expert parallelism** is specific to **Mixture-of-Experts** models. An MoE layer replaces the single MLP with many expert MLPs and a router that sends each token to only one or a few experts (you will build this in [Module 12.4](lessons/module-12/lesson-04.md)). Expert parallelism places different experts on different devices; the router then performs an **all-to-all** communication — every device sends each of its tokens to whichever device holds that token's chosen expert, and sends the results back. Because each token uses only a couple of experts, an MoE can have a huge total parameter count while each device stores and computes only its slice of the experts.

<div class="callout key"><p><strong>Expert parallelism</strong> splits an MoE's experts across devices and routes tokens to them with an all-to-all at every MoE layer — huge total parameters, small per-device compute.</p></div>

## 6. Putting the axes together

Real frontier training combines the axes, and the core design rule is: **put the heaviest communication on the fastest links.**

- **Tensor parallelism** (+ its sequence-parallel add-on) *within* a node — fast NVLink handles its per-layer all-reduces.
- **Context parallelism** for long sequences, also on fast links, with its ring transfers overlapped with compute.
- **Pipeline parallelism** *across* a few nodes — only activations cross the slower links.
- **Expert parallelism** for MoE — its all-to-all needs high bandwidth.
- **Data parallelism / ZeRO** *across* the remaining groups — one gradient all-reduce (or reduce-scatter) per step.

The classic data × tensor × pipeline combination is called **3D parallelism**; context and expert add a fourth and fifth axis. The total device count is the product of the degrees: TP 8 × PP 4 × DP 16 = 512 GPUs.

Every axis adds communication, and the universal performance trick — seen already with DDP (09.1) and FSDP (09.2) — is to **overlap it with computation**: start the next matmul (or send the next K/V chunk, or all-gather the next layer's weights) while the current collective is still in flight, so the network cost hides under compute instead of adding to it. A run is well-tuned when the bottleneck is arithmetic, not idle waiting.

<div class="callout key"><p>The device count is the product of the parallelism degrees. Map each axis to the hardware by its communication cost: tensor (and context) on the fastest links, pipeline across nodes, data parallelism outermost. Then overlap every transfer with compute.</p></div>

## 7. The frameworks, and what you'd implement yourself

- **Megatron-LM** (NVIDIA) — the reference implementation of **tensor** parallelism (section 2), its **sequence-parallel** add-on, **context** parallelism, and interleaved pipeline schedules. Reach for it when you need to split the model's math across devices.
- **DeepSpeed** (Microsoft) — home of **ZeRO** (09.2) and pipeline parallelism, with heavy optimizer/memory features (ZeRO-Offload, etc.), and **Ulysses** for long sequences. Reach for it for memory-efficient data parallelism and easy ZeRO stages.
- **PyTorch FSDP** — native **ZeRO-3-style** fully-sharded data parallelism (09.2), increasingly with tensor-parallel support. Reach for it to shard a model across data-parallel workers with minimal code.

<div class="callout pt"><p><strong>What you'd implement yourself vs. use a framework for.</strong> You have now built the primitives that these frameworks are made of: a ring all-reduce, an all-gather, and simulated data-parallel gradient averaging (<code>llmre/distributed/</code>). Implementing <em>correct</em> production versions — topology-aware NCCL collectives, overlapped communication, interleaved pipeline schedules, ring attention, all-to-all expert routing, fault tolerance across thousands of GPUs — is a large systems effort, which is exactly why Megatron/DeepSpeed/FSDP exist. In practice you <em>configure</em> these axes and <em>reason</em> about their memory and communication cost (this module); you rarely re-implement the collectives. The value of building the toy versions is that the config options — <code>tensor_parallel_size</code>, <code>pipeline_parallel_size</code>, <code>context_parallel_size</code>, <code>zero_stage</code>, <code>num_micro_batches</code> — are no longer magic.</p></div>

Hands-on practice for every axis in this lesson, alone and combined, at production scale: [module 22 simulations](../module-22/lesson-01.md), ending with the [cluster planner](../module-22/lesson-09.md).

## Research connection

<div class="callout paper"><p><strong>Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</strong> (Shoeybi et al., 2019) introduces the column-then-row tensor-parallel split of section 2 (for both the MLP and multi-head attention) and shows it scaling to billions of parameters. Together with <strong>ZeRO</strong> (09.2) it is one of the two foundational large-model systems papers, and both are cited by essentially every frontier-model report since. Its follow-up, <strong>Reducing Activation Recomputation in Large Transformer Models</strong> (Korthikanti et al., 2022), introduces the sequence-parallel add-on; <strong>Ring Attention with Blockwise Transformers</strong> (Liu et al., 2023) is the basis of context parallelism. Read them after this module; guide and link in <a href="#/papers/index">the paper curriculum</a>.</p></div>

## Exercise

You have 32 GPUs and a model that needs tensor parallelism degree 4 (a layer only fits when split across 4 GPUs) and whose 32 layers you want to spread over 4 pipeline stages. **(a)** How many GPUs do tensor × pipeline parallelism consume together, and how many independent data-parallel replicas can you run on the 32 GPUs? **(b)** With 4 pipeline stages, how many micro-batches do you need to keep the pipeline bubble below 10%?

<details><summary>Hint</summary>
(a) tensor-parallel size × pipeline-parallel size GPUs per replica; divide 32 by that. (b) solve $(S-1)/(m+S-1) < 0.10$ for $m$ with $S=4$.
</details>

<details><summary>Stronger hint</summary>
(a) $4 \times 4 = 16$ GPUs per replica. (b) $(4-1)/(m+3) < 0.1 \Rightarrow 3/(m+3) < 0.1 \Rightarrow m+3 > 30$.
</details>

<details><summary>Solution</summary>

**(a)** One replica of the model uses tensor-parallel size × pipeline-parallel size $= 4 \times 4 = 16$ GPUs. With 32 GPUs total you can run $32 / 16 = 2$ data-parallel replicas — so the full layout is 3D parallelism: tensor(4) × pipeline(4) × data(2) $= 32$. Each step, the two replicas process different data shards and all-reduce their gradients (09.1), while within each replica tensor parallelism all-reduces per layer and pipeline parallelism passes activations between stages.

**(b)** $\dfrac{S-1}{m+S-1} = \dfrac{3}{m+3} < 0.10 \Rightarrow m + 3 > 30 \Rightarrow m > 27$, so **$m \geq 28$ micro-batches**. (At $m = 28$ the bubble is $3/31 \approx 9.7\%$; at $m = 32$, $\approx 8.6\%$.)

</details>

## Common mistakes

- **Confusing tensor and pipeline parallelism.** Tensor parallelism splits *within* a layer (across a matmul's width) and all-reduces on every layer; pipeline parallelism splits *across* layers (depth) and passes activations between stages. They solve different fits and are usually combined.
- **Confusing sequence and context parallelism.** Megatron's sequence parallelism only splits LayerNorm/dropout by token, inside the TP group, at no extra communication. Context parallelism splits the whole layer, attention included, on its own group of devices. Reports use the names inconsistently — check which one is meant.
- **Running tensor parallelism across slow links.** Its per-layer all-reduce is heavy; put it on the fastest interconnect (within a node) or throughput collapses.
- **Too few pipeline micro-batches.** With $m$ near $S$, the bubble wastes a large fraction of the hardware; use $m \gg S$.
- **Splitting a causal sequence into plain contiguous chunks.** The device holding the last chunk does most of the attention work; use zigzag chunks.
- **Treating these as alternatives to data parallelism/ZeRO instead of layers on top of it.** Real frontier runs use all of them at once. Example: 8 GPUs in one node split each layer with tensor parallelism; 4 such nodes form a pipeline that together hold one full copy of the model (32 GPUs); that 32-GPU copy is then replicated 64 times with data parallelism (2,048 GPUs total), with ZeRO sharding optimizer state across the copies. Context and expert parallelism can be added as further axes. Each axis is picked for what it splits, and placed on the hardware by how much it communicates: the chattiest (tensor) on the fastest links inside a node, the quietest (data) across nodes.

## Check yourself

<details><summary>In the Megatron MLP split, why is the first matmul column-parallel and the second row-parallel, rather than the other way round?</summary>

Column-splitting the first matmul gives each device its own slice of the hidden activations, and because the nonlinearity (ReLU/GELU) is <em>element-wise</em>, each device can apply it to its slice with no communication. Row-splitting the second matmul then makes each device produce a partial full-width output, and a single all-reduce sums them. This ordering means the wide $4C$ hidden activations are never communicated — only the final $C$-wide output, once.

</details>

<details><summary>In the worked tensor-parallel example, device 0 produced partial output $[5, 2]$ and device 1 produced $[5, 9]$. What operation yields the correct final output, and what is it?</summary>

An all-reduce with sum: $[5,2] + [5,9] = [10, 11]$, which matches the single-device result $\operatorname{ReLU}(XA)B$. Each device's row-parallel second matmul yields a partial (full-shape but incomplete) output; summing the partials reconstructs the whole.

</details>

<details><summary>Sequence parallelism saves activation memory. Why doesn't it add communication?</summary>

It replaces each all-reduce with a reduce-scatter and an all-gather, and an all-reduce <em>is</em> exactly those two steps (the ring of 09.1). The same bytes move; sequence parallelism just runs LayerNorm/dropout on <code>T/W</code> tokens between the two halves instead of on all <code>T</code> tokens after them.

</details>

<details><summary>A pipeline has 8 stages. What bubble fraction do you get with 8 micro-batches, and with 64?</summary>

$(S-1)/(m+S-1)$ with $S=8$: at $m=8$, $7/15 \approx 0.467$ (47% wasted); at $m=64$, $7/71 \approx 0.099$ (≈10%). More micro-batches amortize the fixed 7-slot fill/drain.

</details>

<details><summary>In ring attention, a device has merged K/V chunks so far with running max 2 and running sum 1.3679. The next chunk has max 3. What must it do to the running sum before adding the new chunk's?</summary>

Rescale it to the new max: multiply by $e^{2-3} = e^{-1} \approx 0.3679$, giving $0.5032$, then add the new chunk's sum. The running weighted-value accumulator gets the same rescaling. That is online softmax — the merge is exact, not an approximation.

</details>

<details><summary>Why is expert parallelism able to give a model a very large total parameter count without a proportional increase in per-token compute?</summary>

In an MoE, the router sends each token to only one or a few of the many experts, so a token's forward pass touches only those experts' parameters — not all of them. Placing different experts on different devices (with an all-to-all to route tokens) means total parameters scale with the number of experts while per-token compute (and per-device work) scales only with the few experts actually used. (Built in <a href="#/lessons/module-12/lesson-04">Module 12.4</a>.)

</details>

<div class="hw">
<p><strong>Hardware track — model parallelism.</strong></p>
<p><strong>This lesson's code / arithmetic:</strong> pure single-CPU simulation — any laptop, instant, 0 GPU-hours, CPU-only entirely. <strong>Real tensor parallelism</strong> needs multiple GPUs on the <em>fastest</em> link (NVLink within a node), because it all-reduces on every layer's forward and backward; degree 2–8 within a node is typical. <strong>Pipeline parallelism</strong> tolerates slower links (only activations cross stage boundaries) and so spans nodes, but needs $m \gg S$ micro-batches to keep the bubble small. <strong>Context parallelism</strong> needs fast links for its ring transfers and pays off only at long sequence lengths. <strong>Frontier scale:</strong> tensor × pipeline × data, plus context for long sequences and expert for MoE, over hundreds to thousands of GPUs for weeks; the axis-to-topology mapping (heavy communication on fast links) is the heart of the systems design. <strong>GPU-hours:</strong> model parallelism is what makes a too-big model <em>trainable at all</em>; it does not reduce total compute ($6ND$ from 07.4 still holds) — it distributes it.</p>
</div>

## Next

You have now seen the full parallelism toolkit: data parallelism and ZeRO/FSDP (split the data and shard the memory, 09.1–09.2) and tensor / pipeline / context / expert parallelism (split the model itself, this lesson). Together these are how any model larger than one GPU is trained. The next module steps back from *how to train fast* to *how big to make the model and how much data to use in the first place* — the scaling laws that turn a compute budget into an optimal model size and token count.

Before moving on, [09.4 · Summary: batches, accumulation, and DDP](lessons/module-09/lesson-04.md) puts micro-batches, accumulation and DDP side by side. Then continue to [Module 10 · Scaling laws](lessons/module-10/lesson-01.md).
