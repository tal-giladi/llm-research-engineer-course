# 08.6 · Inference serving: KV cache, prefill vs decode, batching and paging

<div class="callout key"><p><strong>Added 2026-11-01 by the weekly curriculum review</strong> (<a href="#/research/CHANGELOG">changelog</a>). This extends Module 8; nothing earlier is replaced. The generation loop you wrote in <a href="#/lessons/module-06/lesson-03">06.3</a> is still the definition of autoregressive sampling, and it stays the reference every faster path is tested against. 06.3 promised that the KV cache would be built "in a later module". This is that lesson. It also covers what a serving engine does with the cache once it exists. Speculative decoding, which builds on the cache, is the next lesson, <a href="#/lessons/module-08/lesson-07">08.7</a> (split out on 2026-11-30).</p></div>

<div class="prereq">
<p><strong>Prerequisites:</strong> the autoregressive loop, temperature and top-$k$ from <a href="#/lessons/module-06/lesson-03">06.3 · Generation</a>; queries, keys, values and the causal mask from <a href="#/lessons/module-05/lesson-02">05.2</a> and <a href="#/lessons/module-05/lesson-03">05.3</a>; parameter and FLOP counting from <a href="#/lessons/module-07/lesson-04">07.4</a>; arithmetic intensity, the roofline and the A100 ridge point (≈153 FLOPs/byte) from <a href="#/lessons/module-08/lesson-02">08.2</a>. FlashAttention (<a href="#/lessons/module-08/lesson-04">08.4</a>) helps but is not required. GQA is not required either: the lesson names it a few times, and section 2.2 says in three sentences what it is. <a href="#/lessons/module-12/lesson-03">12.3</a> builds it later.</p>
<p><strong>You will learn:</strong> the <strong>KV cache</strong>, built from scratch for the course's own GPT and checked against the plain loop; the two phases of inference, <strong>prefill</strong> (compute-bound) and <strong>decode</strong> (memory-bound), and why that follows from 08.2's roofline; why batching amortizes the weights but not the cache; <strong>continuous (iteration-level) batching</strong> versus static batching; <strong>paged KV memory</strong> with block tables (vLLM's PagedAttention); the serving metrics (TTFT, TPOT, throughput, goodput); and why rollout generation is the largest cost in RL post-training (Module 16).</p>
<p><strong>Why this matters for ML:</strong> a research engineer runs inference constantly: evaluation (Module 13), sampling RL rollouts (16.2, 16.4), distillation teachers (17.4), agents (Module 19). The serving engine (vLLM, SGLang, TensorRT-LLM) is part of your training system. If you cannot predict its cost from first principles, you cannot budget an RL run or explain why a rollout batch is slow.</p>
</div>

<div class="hw">
<p><strong>Hardware track:</strong> CPU-only is enough. <code>tests/test_serving.py</code> (16 tests, 9 of them for this lesson, the rest for 08.7) runs in about 3 seconds. <code>experiments/serving_costs.py</code> runs in about 30 seconds on a laptop CPU, under 1 GB RAM, 0 GPU-hours; parts A and B are this lesson's, part C is 08.7's. The cost numbers for 7B models in sections 3 and 6 are worked from the roofline, not measured: reproducing them needs one 80 GB GPU and a serving engine, which this lesson does not require.</p>
</div>

**Notation.** The course's usual symbols: $B$ batch, $C = n_{\text{embd}}$ model width, $V$ vocabulary size, $n_h$ query heads, $d_h = C/n_h$ head dimension, $n_{\text{layer}}$ transformer blocks, $N$ parameters (07.4). Lengths: $T_0$ is the prompt length and $n_{\text{new}}$ the number of generated tokens (06.3's `max_new_tokens`). $T$ is the context length, the number of positions held in the cache. A forward over a **chunk** adds $T_{\text{new}}$ new positions on top of $T_{\text{cache}}$ already cached, so afterwards $T = T_{\text{cache}} + T_{\text{new}}$. From 12.3: $g$ is the number of key/value heads and $b$ the bytes per stored number. From 08.2: $P_{\max}$ is peak FLOP/s. 08.2 wrote HBM bandwidth as $B$; here $B$ is the batch, so bandwidth is $\beta$.

## 1. Intuition: the loop of 06.3 does almost all of its work twice

Look at what the 06.3 loop does when the sequence has $T$ tokens: it runs the whole model over all $T$ positions, gets $T$ rows of logits, and throws away all but the last. Then, one token later, it does it again over $T+1$ positions.

Most of that work repeats. In a causal model, the keys and values that position $j$ produces depend only on tokens $1..j$. Adding a new token at the end cannot change them. So we compute each position's $K$ and $V$ **once**, keep them in a **KV cache**, and at each new step run the model on the **one new token** only. Its query attends to the cached keys and values plus its own.

That splits inference into two phases with very different hardware behaviour:

- **Prefill**: process the whole prompt at once (many tokens in parallel), fill the cache, and produce the first output token. Big matmuls, so it is **compute-bound**, like training.
- **Decode**: one new token per sequence per step. Every step must stream **all the weights and the whole cache** from HBM to do a small amount of arithmetic, so it is **memory-bound**.

Everything else in this lesson follows from that asymmetry. Batching many sequences raises decode's arithmetic intensity. Continuous batching keeps the batch full. Paging keeps the cache from wasting memory, so the batch can be bigger. 08.7 then uses the same spare compute a different way: it checks several guessed tokens per weight read.

<div class="callout key"><p>Prefill is a training-like forward pass over the prompt. Decode reads every weight and every cached key/value to produce <em>one</em> token per sequence. On a modern GPU the first is limited by FLOPs and the second by bytes. Most serving techniques are ways to do more useful work per byte read during decode.</p></div>

## 2. Mathematics

### 2.1 The cached forward pass

Write the attention of one head at layer $\ell$ as in 05.2. For the token at position $i$ (1-indexed) with layer input $x_i \in \mathbb{R}^{C}$:

$$
q_i = x_i W_Q,\quad k_i = x_i W_K,\quad v_i = x_i W_V,\qquad
o_i = \sum_{j=1}^{i} \operatorname{softmax}_j\!\left(\frac{q_i \cdot k_j}{\sqrt{d_h}}\right) v_j .
$$

Here $W_Q, W_K, W_V \in \mathbb{R}^{C \times d_h}$ are the head's projections, $q_i, k_i, v_i \in \mathbb{R}^{d_h}$ are its query, key and value, and the softmax runs over $j = 1..i$ (the causal mask). The output $o_i$ needs $q_i$ (from the new token) and $k_j, v_j$ for all $j \le i$. The $k_j, v_j$ for $j < i$ were computed at earlier steps and do not change, because $x_j$ at every layer depends only on tokens $1..j$. The cache stores them:

$$
\mathcal{K}^{(\ell)}_{i} = [k_1; \dots; k_i],\qquad \mathcal{V}^{(\ell)}_{i} = [v_1; \dots; v_i],\qquad
\mathcal{K}^{(\ell)}_{i} = [\mathcal{K}^{(\ell)}_{i-1};\, k_i].
$$

A **chunk** of $T_{\text{new}}$ new tokens at positions $T_{\text{cache}}+1 .. T_{\text{cache}}+T_{\text{new}}$ is the general case: prefill is $T_{\text{cache}} = 0$, decode is $T_{\text{new}} = 1$, and 08.7's speculative verification is $T_{\text{new}} > 1$ with $T_{\text{cache}} > 0$. Query $i$ of the chunk sits at absolute position $T_{\text{cache}} + i$ and may attend to key $j$ only when $j \le T_{\text{cache}} + i$. The mask is 05.2's causal mask shifted right by $T_{\text{cache}}$: an additive matrix $M \in \mathbb{R}^{T_{\text{new}} \times T}$ with $M_{ij} = 0$ if $j \le T_{\text{cache}}+i$ and $-\infty$ otherwise.

**Cost of the work.** Generating $n_{\text{new}}$ tokens from a prompt of $T_0$ tokens with the 06.3 loop runs the model over $\sum_{T=T_0}^{T_0+n_{\text{new}}-1} T$ positions. With the cache it runs over $T_0$ (prefill) plus $n_{\text{new}} - 1$ (decode) positions. The last sampled token is never fed back. Attention still reads all $T$ cached keys per step, so that part stays $O(T)$ per step. The MLP and projections, which dominate for moderate contexts, become $O(1)$ per step instead of $O(T)$.

### 2.2 Cache size

Per layer, per token, the cache holds one key and one value vector per KV head. With $n_{\text{layer}}$ layers, $g$ KV heads, head dimension $d_h$, $b$ bytes per number, context length $T$ and batch $B$:

$$
\text{KV bytes} = 2 \cdot n_{\text{layer}} \cdot g \cdot d_h \cdot T \cdot b \cdot B .
$$

The 2 counts keys and values. This is the same formula, in the same order, as 12.3 section 3, and `kv_cache_bytes` in the code reproduces 12.3's Llama-2-70B numbers in a test.

**What $g$ and GQA are, in three sentences.** In standard multi-head attention (MHA, our GPT) every one of the $n_h$ query heads has its own key head and value head, so $g = n_h$. **Grouped-query attention** (GQA, 12.3) keeps all $n_h$ query heads but gives them only $g < n_h$ key/value heads, each one shared by a group of $n_h / g$ query heads (Llama 2-70B has $n_h = 64$ query heads and $g = 8$ KV heads). Only keys and values are cached, so the cache shrinks by the factor $n_h / g$ while the query side, and most of the quality, stays. In this lesson $g = n_h$ unless a line says otherwise.

### 2.3 Arithmetic intensity of a linear layer: prefill vs decode

Every projection and MLP layer is a matmul of $n_{\text{tok}}$ token rows, $(n_{\text{tok}}, d_{\text{in}}) \times (d_{\text{in}}, d_{\text{out}})$. From 08.2, with $b$ bytes per element:

$$
\text{FLOPs} = 2\,n_{\text{tok}}\,d_{\text{in}}\,d_{\text{out}},\qquad
\text{bytes} = b\,(d_{\text{in}} d_{\text{out}} + n_{\text{tok}}\,d_{\text{in}} + n_{\text{tok}}\,d_{\text{out}}),\qquad
\text{AI} = \frac{2\,n_{\text{tok}}\,d_{\text{in}} d_{\text{out}}}{b\,(d_{\text{in}} d_{\text{out}} + n_{\text{tok}}\,d_{\text{in}} + n_{\text{tok}}\,d_{\text{out}})} .
$$

For a square layer ($d_{\text{in}} = d_{\text{out}} = C$) in bf16 ($b = 2$) this is $\text{AI} = n_{\text{tok}}\,C / (C + 2n_{\text{tok}})$. When $n_{\text{tok}} \ll C$ the weight read dominates the bytes and $\text{AI} \approx n_{\text{tok}}$. That gives the key fact:

- **Decode**: $n_{\text{tok}} = B$ (one token per sequence). AI $\approx B$ FLOPs/byte.
- **Prefill**: $n_{\text{tok}} = B \cdot T_0$. AI is in the hundreds or thousands.

Compare with the A100 ridge $\text{AI}_{\text{ridge}} \approx 153$ from 08.2. Decode at batch 1 has AI ≈ 1, so it is about 150× below the ridge.

**Batching helps the weight read. It does not help the cache read.**

"Amortized" means: you pay a cost once and spread it over many uses. Compare the two big things a decode step reads from memory.

*The weights are shared.* All $B$ sequences in the batch go through the *same* weight matrices. The GPU reads a weight matrix from memory once, then multiplies it with all $B$ token rows. One read, $B$ uses. Double $B$ and you get twice the useful work for the same weight bytes. That is why the intensity above grows like $B$.

*The cache is private.* Sequence 1's query attends only to sequence 1's keys and values. Sequence 2 has a completely different prompt, so its cached $k, v$ are different numbers. Nothing can be shared. Each cached number is read once and used once, by one query.

How much work does one cached number buy? For one cached key $k_j$ the query computes the dot product $q \cdot k_j$: one multiply and one add per element, so 2 FLOPs per number. For one cached value $v_j$ it adds $p_j\,v_j$ to the output: again 2 FLOPs per number. In bf16 each number is 2 bytes, so the cache read runs at

$$
\frac{2 \text{ FLOPs}}{2 \text{ bytes}} = 1 \text{ FLOP/byte},
$$

and this does **not** change with $B$. More sequences means more caches to read, in exact proportion to the extra work.

A numerical example, with the 7B model of section 3 at context 1024 (0.54 GB of cache per sequence):

| batch $B$ | weight bytes read | cache bytes read | weight bytes per token | cache bytes per token |
|---|---|---|---|---|
| 1 | 14 GB | $1 \times 0.54 = 0.54$ GB | 14 GB | 0.54 GB |
| 64 | 14 GB | $64 \times 0.54 = 34.4$ GB | $14/64 = 0.22$ GB | 0.54 GB |

The weight cost per token fell 64×. The cache cost per token did not move. So at large batch the cache, not the weights, becomes the main memory traffic, and the cure has to shrink the cache itself (fewer KV heads with GQA, or storing the cache in fewer bits) rather than add more batch.

### 2.4 A roofline model of a decode step

With $N$ parameters, peak compute $P_{\max}$ and bandwidth $\beta$, one decode step over a batch of $B$ sequences at context $T$ takes at least

$$
t_{\text{step}} \;\ge\; \max\!\left(\frac{2 N B}{P_{\max}},\ \frac{b\,N + \text{KV bytes}(T, B)}{\beta}\right),
$$

and produces $B$ tokens. Here $2N$ is the forward FLOPs per token (07.4) and $b\,N$ the bytes of the weights. (`roofline_time` computes this. Attention FLOPs are $\approx 4\,n_{\text{layer}}\,g\,d_h\,T$ per token, small for moderate $T$, and left out here.)

## 3. Worked examples with tiny numbers

**Cache saves positions.** Prompt $T_0 = 4$, generate $n_{\text{new}} = 4$ tokens. The 06.3 loop runs the model over $4 + 5 + 6 + 7 = 22$ positions. With the cache it is a 4-position prefill plus 3 one-position decode steps: $7$ positions. For $T_0 = 1000$, $n_{\text{new}} = 1000$ the counts are $\sum_{T=1000}^{1999} T = 1{,}499{,}500$ versus $1{,}999$, about 750× fewer.

**Prefill vs decode intensity.** A square bf16 layer with $C = 4096$, $\text{AI} = n_{\text{tok}}\,C/(C + 2n_{\text{tok}})$:

| tokens $n_{\text{tok}}$ | case | AI (FLOPs/byte) | vs A100 ridge 153 |
|---|---|---|---|
| 1 | decode, batch 1 | $4096 / 4098 \approx 1.0$ | memory-bound, ~150× below |
| 64 | decode, batch 64 | $64 \cdot 4096 / 4224 \approx 62.1$ | still memory-bound |
| 4096 | prefill, one 4k prompt | $4096 \cdot 4096 / 12288 \approx 1365$ | compute-bound |

**A 7B model decoding on one A100.** Use a Llama-2-7B shape: $N \approx 7 \times 10^9$, $n_{\text{layer}} = 32$, $g = n_h = 32$ (MHA, no GQA), $d_h = 128$, bf16 ($b = 2$). A100: $P_{\max} = 312$ TFLOP/s, $\beta = 2.039$ TB/s.

- Weights: $2 \times 7 \times 10^9 = 14$ GB. KV per token: $2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$ bytes = 0.5 MiB.
- **Batch 1, context 1024.** KV $= 0.54$ GB. Bytes $= 14.54$ GB, so $14.54 / 2.039 \approx 7.1$ ms. FLOPs $= 1.4 \times 10^{10}$, so $0.045$ ms. Memory-bound by 160×. That is about **140 tokens/s**, and the arithmetic units are idle more than 99% of the time.
- **Batch 64, context 1024.** KV $= 64 \cdot 1024 \cdot 0.5$ MiB $= 34.4$ GB. Bytes $= 48.4$ GB, so 23.7 ms. FLOPs $= 9 \times 10^{11}$, so 2.9 ms. Still memory-bound. The step produces 64 tokens: about **2,700 tokens/s**, 19× the batch-1 throughput. But the KV cache is now 71% of the bytes read, and $14 + 34.4 = 48.4$ GB of the 80 GB is taken. Batch 128 would need 83 GB and does not fit. **Cache memory caps the batch size.** This is the motivation for GQA (fewer KV heads, section 2.2 and 12.3) and for paging (section 6).

**Continuous batching.** Eight requests needing $[10, 1, 1, 1, 10, 1, 1, 1]$ output tokens, batch size 4.

- *Static*: requests 1–4 run together until the longest finishes (10 steps), then requests 5–8 (10 steps). That is **20 steps**. Useful token slots are $26$ out of $20 \times 4 = 80$, so the batch is 32.5% busy.
- *Continuous*: after step 1, three requests are done, and requests 5, 6, 7 take their slots at step 2. After step 2, request 8 joins. Only the two 10-token requests remain after step 3, and they finish at step 11. That is **11 steps**, 59% busy.

**Paging.** Block size 16 tokens. A sequence of 37 tokens holds $\lceil 37/16 \rceil = 3$ blocks, 48 slots, so 11 slots are wasted. A contiguous allocator that reserves the maximum length (say 2048) for every request wastes 2011 slots on the same sequence.

## 4. Tensor shapes, dtype, device

| Tensor | Shape | dtype | Device |
|---|---|---|---|
| prompt ids (prefill input) | $(B, T_0)$ | int64 | model's |
| decode input | $(B, 1)$ | int64 | model's |
| cache, per layer, `k[l]` / `v[l]` | $(B, g, T, d_h)$, with $g = n_h$ in our GPT | activation dtype (bf16 in production; fp32/fp64 in our tests) | GPU in production; the largest inference allocation after the weights |
| new $q, k, v$ for a chunk | $(B, n_h, T_{\text{new}}, d_h)$ | activation dtype | model's |
| chunk mask $M$ | $(T_{\text{new}}, T)$, broadcast over $(B, n_h)$ | activation dtype (0 / $-\infty$) | model's |
| positions | $(T_{\text{new}},)$ = `arange(T_cache, T_cache + T_new)` | int64 | model's |
| chunk logits | $(B, T_{\text{new}}, V)$; only the last row is sampled from in plain decoding | activation dtype | model's |
| paged cache in vLLM-style engines | e.g. a pool of $n_{\text{blocks}}$ blocks of $\text{block\_size}$ token slots per layer (exact layout differs by engine and kernel) plus an int32 block table per sequence | bf16 / int32 | GPU |

The positions matter: with the learned absolute position embedding `wpe` of 06.1, a decode step with $T_{\text{cache}}$ positions already cached must use position $T_{\text{cache}}$ (0-indexed), not 0.

## 5. From scratch: `llmre.model.serving`

The code is in `code/src/llmre/model/serving.py`, tested in `code/tests/test_serving.py`; the experiment is `code/experiments/serving_costs.py`. It reuses the GPT's own weights (`c_attn`, `c_proj`, `ln_1`, `mlp`, `wte`, `wpe`, `lm_head`) and does not change `GPT.forward` or `GPT.generate`. In the code, `n_head` is $n_h$, `d_h` is $d_h$, `n_embd` is $C$, and `start` is $T_{\text{cache}}$.

### 5.1 The cache and the chunked attention

Two pieces work together. `KVCache` is just storage: for every layer it keeps one growing tensor of keys and one of values, with the token axis (dim 2) getting longer each step. `_attention_with_cache` is the attention layer itself, rewritten so it only computes $q, k, v$ for the **new** tokens, glues the new $k, v$ onto the end of the stored ones, and then attends over the whole thing.

Picture one decode step at layer $\ell$, batch 1, one head, with 5 tokens already cached:

```text
before:  cache.k[l] = [k1 k2 k3 k4 k5]          (old keys, computed at earlier steps)
new token x6 comes in  ->  c_attn(x6) gives q6, k6, v6   (only ONE row of work)
append:  cache.k[l] = [k1 k2 k3 k4 k5 k6]       (torch.cat on the token axis)
attend:  q6 . [k1 .. k6]  -> softmax -> weights -> sum of [v1 .. v6]
```

The query is new; the keys and values it looks at are old + new. That is the whole trick.

```python
class KVCache:
    def __init__(self, n_layer):
        self.n_layer = n_layer
        # One slot per transformer layer. Each layer has its own keys/values,
        # because each layer has its own W_K, W_V. Empty (None) until the first call.
        self.k = [None] * n_layer          # k[l]: (B, n_h, T, d_h) once filled
        self.v = [None] * n_layer          # v[l]: (B, n_h, T, d_h)

    @property
    def length(self):                      # T = how many token positions are stored
        return 0 if self.k[0] is None else self.k[0].size(2)   # dim 2 is the token axis

    def append(self, layer, k, v):
        # k, v: the keys/values of the NEW tokens only, (B, n_h, T_new, d_h).
        # T_new = whole prompt on prefill, 1 on a decode step.
        if self.k[layer] is None:
            # First call (prefill): nothing stored yet, the new keys ARE the cache.
            self.k[layer], self.v[layer] = k, v
        else:
            # Later calls: put the new rows AFTER the old ones on the token axis.
            # old (B, n_h, T_cache, d_h) + new (B, n_h, T_new, d_h)
            #   -> (B, n_h, T_cache + T_new, d_h)
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        # Return ALL keys/values so far (old + new). Attention needs every one of them.
        return self.k[layer], self.v[layer]


def _attention_with_cache(attn, x, cache, layer, start):
    # x: hidden states of the NEW tokens only, (B, T_new, C).
    # start = T_cache = how many positions were already in the cache before this call.
    B, T_new, C = x.shape

    # --- Step 1: project ONLY the new tokens (this is where the saving is). ---
    # Without a cache we would run c_attn over all T tokens again every step.
    q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)            # 3 x (B, T_new, C)
    q = q.view(B, T_new, attn.n_head, attn.d_h).transpose(1, 2)   # (B, n_h, T_new, d_h)
    k = k.view(B, T_new, attn.n_head, attn.d_h).transpose(1, 2)   # new keys
    v = v.view(B, T_new, attn.n_head, attn.d_h).transpose(1, 2)   # new values

    # --- Step 2: add the new k, v to the cache and get back old + new together. ---
    # q stays new-only: we only need outputs for the new tokens.
    # K, V cover every position 0 .. T-1, because a new token may look at all of them.
    K, V = cache.append(layer, k, v)                              # (B, n_h, T, d_h)
    T = K.size(2)                                                 # T = T_cache + T_new

    # --- Step 3: causal mask, shifted by `start`. ---
    # New query i sits at absolute position start + i. It may see key j iff j <= start + i.
    # Decode (T_new = 1): the single query sees every key, so the mask is all zeros.
    q_pos = torch.arange(start, start + T_new)[:, None]           # (T_new, 1) query positions
    k_pos = torch.arange(T)[None, :]                              # (1, T)     key positions
    mask = torch.zeros(T_new, T, dtype=x.dtype).masked_fill(k_pos > q_pos, float("-inf"))

    # --- Step 4: ordinary attention: new queries against old + new keys/values. ---
    # scores = q @ K^T: (B, n_h, T_new, d_h) @ (B, n_h, d_h, T) -> (B, n_h, T_new, T)
    # y = softmax(scores + mask) @ V:                          -> (B, n_h, T_new, d_h)
    y = scaled_dot_product_attention(q, K, V, mask=mask)          # the 05.2 function

    # --- Step 5: merge heads and apply the output projection, as in normal attention. ---
    return attn.c_proj(y.transpose(1, 2).contiguous().view(B, T_new, C))   # (B, T_new, C)
```

`forward_with_cache(model, idx_new, cache)` is `GPT.forward` with that attention: embed the new tokens at positions `start..start+T_new-1`, run each block as `x + attn(ln_1(x))` then `x + mlp(ln_2(x))`, apply `ln_f` and `lm_head`. `generate_cached` is one prefill followed by one-token decode steps, sampling with the same temperature/top-$k$ rule as 06.3. `KVCache.truncate(length)` keeps only the first `length` positions; this lesson does not need it, and 08.7 uses it to throw away rejected guesses.

`test_serving.py` checks, in float64: prefill logits equal `model(idx)` to $10^{-10}$; prefill-then-decode logits equal the full forward at every position; a 4-token chunk on top of a truncated cache equals the full forward too; and greedy `generate_cached` produces exactly the tokens of the plain loop.

One limitation is deliberate. 06.3 crops the context to `block_size` when it gets too long. With learned absolute positions, cropping shifts every token's position, so every cached key would be wrong and the cache would have to be rebuilt. `forward_with_cache` asserts that the sequence fits instead. Models with RoPE (12.1) and sliding-window attention can evict old entries, because a key's rotation depends only on its own position.

### 5.2 Schedulers and paging

`simulate_static_batching` and `simulate_continuous_batching` count decode steps for a list of output lengths (prefill is ignored, since both would pay it). `PagedKVAllocator` is the bookkeeping half of PagedAttention: a free list of physical blocks and a block table per sequence. `append_token` takes a new block only when the last one is full, and `free` returns a finished sequence's blocks. The attention kernel would then gather keys through the block table instead of from one contiguous tensor. We keep the contiguous `KVCache` for the math and use the allocator only to measure memory.

### 5.3 Run it

```bash
cd code && PYTHONPATH=src python experiments/serving_costs.py
```

What you should see for parts A and B (numbers from one laptop CPU; yours will differ, the pattern should not). Part C is 08.7's.

```text
A. KV cache (200 new tokens, 4-layer d=128 model, CPU)
   no cache :   1.34 s
   KV cache :   0.43 s   speedup 3.1x
   identical tokens: True

B. Static vs continuous batching (64 requests, long-tailed lengths)
   batch  4: static  2769 steps (45% busy) | continuous  1413 steps (87% busy)
   batch  8: static  2028 steps (30% busy) | continuous   813 steps (76% busy)
   batch 16: static  1192 steps (26% busy) | continuous   615 steps (50% busy)
```

Observations to check. (A) The speedup grows with the number of generated tokens; on a CPU it is modest because a tiny model's per-call overhead dominates. (B) With long-tailed lengths, static batching leaves most slots idle waiting for the longest request, and continuous batching roughly halves the steps.

## 6. What production engines do, and what it costs

<div class="callout pt"><p><strong>PUBLICLY DOCUMENTED.</strong></p>
<ul>
<li><strong>Iteration-level (continuous) batching</strong>: Orca (Yu et al., OSDI 2022) schedules one model iteration at a time, so finished requests leave and new ones join between steps. It is the default scheduler in vLLM, SGLang and TensorRT-LLM.</li>
<li><strong>Paged KV memory</strong>: vLLM's PagedAttention (Kwon et al., SOSP 2023) stores the cache in fixed-size blocks addressed through block tables, like virtual memory pages. It reports near-zero KV waste, block sharing across sequences, and 2–4× higher throughput than the systems it compared against (authors' measurements).</li>
<li><strong>Prefix caching</strong>: requests that share a prefix (a system prompt, or the $G$ samples of one GRPO prompt) can share its cached blocks. SGLang's RadixAttention (Zheng et al. 2023) keeps cached prefixes in a radix tree and reuses them automatically.</li>
<li><strong>Chunked prefill</strong>: a long prompt's prefill is split into chunks and batched together with other requests' decode steps, so decodes are not stalled behind it (Sarathi-Serve, Agrawal et al. 2024). Our `forward_with_cache` already supports chunks: it is the $T_{\text{cache}} > 0$, $T_{\text{new}} > 1$ case.</li>
<li><strong>Prefill/decode disaggregation</strong>: run the two phases on different GPUs, sized for each (DistServe, Zhong et al., OSDI 2024), and move the cache between them.</li>
</ul></div>

**Cost summary.**

| | compute | memory traffic per step | memory held |
|---|---|---|---|
| no cache (06.3) | $O(T)$ positions per step, $O(T^2)$ total | weights + activations for $T$ positions | activations only |
| KV cache, decode | 1 position per sequence | all weights + each sequence's whole cache | $2\,n_{\text{layer}}\,g\,d_h\,T\,b\,B$ |
| continuous batching | same per token | same | same; higher utilization |
| paging | same | gather through block table (small overhead) | waste $< 1$ block per sequence |

**Serving metrics.** **TTFT** (time to first token) is mostly prefill plus queueing. **TPOT** or inter-token latency is the decode step time. **Throughput** is tokens/s across all requests. **Goodput** is the request rate served within latency targets on both TTFT and TPOT, which is DistServe's metric. A scheduler that maximizes throughput can still miss latency targets. Say which metric you mean.

### 6.1 Why rollouts dominate RL post-training cost

In GRPO (16.1) each step samples $G$ completions for each prompt, often thousands of tokens long, then trains on them. Count the cost per token for a 7B model on one A100:

- **Training** costs about $6 N$ FLOPs per token (07.4) and is compute-bound. At 40% MFU (125 TFLOP/s) that is $4.2 \times 10^{10} / 1.25 \times 10^{14} \approx 0.34$ ms per token.
- **Generating** that token costs $2 N$ FLOPs, 3× fewer. But decode at batch 64 and context 1024 took 23.7 ms per 64 tokens in section 3, which is 0.37 ms per token: slightly *more* time per token than training on it, because decode runs at about 12% of peak.

Then add the synchronous-batch effect from section 3. The trainer cannot start until the longest completion in the batch finishes, and reasoning-length distributions are long-tailed, so many slots sit idle, as in part B of the experiment. Both effects push rollout above half of the step. This is INFERENCE from the cost model. The measured version is PUBLICLY DOCUMENTED: RollPacker (Gao et al. 2025) reports that the rollout stage takes about 70% of each training step across its three tasks, and AReaL (Fu et al. 2025) decouples generation from training because synchronous generation "must wait until the longest output in the batch is completed". This is also why RL stacks use a separate serving engine for rollouts, which creates the training–inference mismatch of [16.4](lessons/module-16/lesson-04.md).

## 7. Side by side, and when to keep the original

| | 06.3 loop | KV-cached decode | + continuous batching and paging |
|---|---|---|---|
| output | reference | same distribution (same tokens for greedy, up to float rounding) | same as KV-cached decode |
| work per new token | whole prefix | one position + cache read | same, with fewer idle batch slots |
| extra memory | none | the cache | the cache, with less than one block wasted per sequence |
| code complexity | 10 lines | positions, masks, cache management | a scheduler and a block allocator |
| use it when | testing, debugging, tiny models, one-off samples | always for real generation | serving many requests at once |

Keep the 06.3 loop as the test oracle. Every cached path in this lesson and in 08.7 is checked against it, and any change you make to a serving path should be too.

## Exercise: what does GQA buy the 7B model?

Redo the batch-64, context-1024 calculation of section 3 with $g = 8$ KV heads instead of 32 (GQA as described in section 2.2). What are the KV bytes, the step time and the tokens/s? What is the largest batch that fits in 80 GB at context 1024, before and after?

<details><summary>Hint</summary>

Only the KV term changes, by a factor $g / n_h = 8/32$. The weights (14 GB) and the FLOPs stay the same.

</details>

<details><summary>Stronger hint</summary>

KV per token becomes $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072$ bytes = 0.125 MiB. Max batch: $(80 - 14)$ GB divided by the KV per sequence at 1024 tokens.

</details>

<details><summary>Solution</summary>

KV $= 64 \cdot 1024 \cdot 131{,}072 \approx 8.6$ GB. Bytes $= 14 + 8.6 = 22.6$ GB, so $22.6 / 2.039 \approx 11.1$ ms, versus 2.9 ms of FLOPs: still memory-bound. Throughput $64 / 0.0111 \approx 5{,}800$ tokens/s, 2.1× the MHA figure. Max batch: per sequence MHA needs 0.537 GB, so $66 / 0.537 \approx 122$. GQA-8 needs 0.134 GB, so about 490. (In practice you also reserve memory for activations and fragmentation.) Larger batches move decode toward the ridge, which is why GQA is an inference optimization.

</details>

## Implementation exercise: prefix sharing for GRPO groups

GRPO samples $G$ completions of the **same** prompt. Write `generate_group(model, prompt, G, n_new, generator)` that prefills the prompt **once** (batch 1), then expands the cache to batch $G$ and decodes all $G$ completions together. Test that each completion's logits match running `generate_cached` on that completion alone. Measure how many prefill positions you saved.

<details><summary>Hint</summary>

After the prefill, every layer's `k[l]` is $(1, n_h, T_0, d_h)$. You need $(G, n_h, T_0, d_h)$, and you also need $G$ copies of the last-position logits to sample $G$ different first tokens.

</details>

<details><summary>Stronger hint</summary>

`cache.k[l] = cache.k[l].expand(G, -1, -1, -1)` creates a view without copying. The next `torch.cat` in `append` then materializes a $(G, \dots)$ tensor, which is fine. A paged engine would avoid the copy altogether by pointing $G$ block tables at the same prompt blocks.

</details>

<details><summary>Solution</summary>

```python
@torch.no_grad()
def generate_group(model, prompt, G, n_new, generator=None):
    cache = KVCache(model.cfg.n_layer)
    last = forward_with_cache(model, prompt, cache)[:, -1]           # (1, V)
    for l in range(cache.n_layer):
        cache.k[l] = cache.k[l].expand(G, -1, -1, -1)                # (G, n_h, T0, d_h)
        cache.v[l] = cache.v[l].expand(G, -1, -1, -1)
    logits = last.expand(G, -1)                                      # (G, V)
    out = prompt.expand(G, -1)                                       # (G, T0)
    for step in range(n_new):
        nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)  # (G, 1)
        out = torch.cat([out, nxt], dim=1)
        if step < n_new - 1:
            logits = forward_with_cache(model, nxt, cache)[:, -1]
    return out                                                       # (G, T0 + n_new)
```

The prefill runs over $T_0$ positions instead of $G \cdot T_0$. To test, take each row of `out`, run `model(row[None])` and compare its logits with the ones you sampled from (record them in the loop). For $T_0 = 1000$ and $G = 8$ you save 7,000 prefill positions per prompt. For long reasoning completions decode still dominates, which is why engines also share the prompt's *memory* (paging), not just its compute.

</details>

## Debugging exercise

A colleague's cached generation matches the plain loop for the first token and then drifts:

```python
def forward_with_cache_buggy(model, idx_new, cache):
    B, T_new = idx_new.shape
    pos = torch.arange(T_new)                   # positions for the new tokens
    x = model.transformer.wte(idx_new) + model.transformer.wpe(pos)
    ...
```

What is wrong, and why is the first token still right?

<details><summary>Answer</summary>

The positions restart at 0 on every call. During prefill the cache is empty, so `arange(T_new)` happens to be correct, and the first generated token, which comes from the prefill logits, is right. Every decode step then embeds the new token at position 0 instead of position $T_{\text{cache}}$, so its query, key and value are computed from the wrong input, and the outputs drift. Fix: `pos = torch.arange(cache.length, cache.length + T_new)`. `test_prefill_then_decode_matches_full_forward` catches this; a prefill-only test would not. The same bug in a RoPE model rotates the new query and key by the wrong angle.

</details>

## Common mistakes

- **Wrong positions on decode** (above), or a causal mask that is not offset by the cache length for multi-token chunks. Query $i$ of a chunk sees keys up to $T_{\text{cache}} + i$, not up to $i$.
- **Feeding the sampled token twice, or never.** Each committed token must enter the cache exactly once. After the last step, the final sampled token has not been fed, which is correct: nothing needs its keys yet.
- **Reading GPU memory as "free" for the batch.** Weights, cache, activations and allocator fragmentation all count. The KV cache grows with every generated token, so a batch that fits at step 1 may not fit at step 4000.
- **Assuming cached logits are bitwise equal to uncached ones.** Different matmul shapes can reduce in a different order, so the values agree only up to rounding. 16.4 shows why that matters for RL.
- **Quoting throughput without the batch size and context length.** The same model on the same GPU gives 140 or 2,700 tokens/s depending on both (section 3).

## What to read / what to skip

- **Efficient Memory Management for LLM Serving with PagedAttention** (vLLM, [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)): read the sections on KV-cache memory waste and on the block-table design; skim the kernel and distributed-execution details.
- **Orca** ([OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)): read the motivation for iteration-level scheduling; skip selective batching unless you build a scheduler.
- **Sarathi-Serve** ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310)) and **DistServe** ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)): read the introductions to see the prefill/decode interference problem and its two answers; skip the system details.
- **SGLang** ([arXiv 2312.07104](https://arxiv.org/abs/2312.07104)): read the RadixAttention section; skip the frontend language.
- **RL cost**: RollPacker ([arXiv 2509.21009](https://arxiv.org/abs/2509.21009)), section 2.2, for the measured rollout share; AReaL ([arXiv 2505.24298](https://arxiv.org/abs/2505.24298)), introduction, for why synchronous rollouts waste GPU time.

## Code this after reading

Make the paged allocator real. Write `PagedKVCache`, which keeps one preallocated pool per layer of shape $(n_{\text{blocks}}, n_h, \text{block\_size}, d_h)$ and uses `PagedKVAllocator`'s block tables to decide where each new key and value goes. Its `append` must return the same $(B, n_h, T, d_h)$ keys and values as `KVCache.append`, gathered through the block table. Test that `forward_with_cache` with a `PagedKVCache` gives the same logits as with `KVCache` for a batch of two sequences of different lengths, and report how many slots each one wastes.

## Research connection

<div class="callout paper"><p><strong>Efficient Memory Management for Large Language Model Serving with PagedAttention</strong> — Kwon et al., SOSP 2023, <a href="https://arxiv.org/abs/2309.06180">arXiv 2309.06180</a>. <strong>Orca: A Distributed Serving System for Transformer-Based Generative Models</strong> — Yu et al., OSDI 2022, <a href="https://www.usenix.org/conference/osdi22/presentation/yu">USENIX</a>. <strong>SGLang</strong> — Zheng et al., <a href="https://arxiv.org/abs/2312.07104">arXiv 2312.07104</a>. <strong>Sarathi-Serve</strong> — Agrawal et al., <a href="https://arxiv.org/abs/2403.02310">arXiv 2403.02310</a>. <strong>DistServe</strong> — Zhong et al., OSDI 2024, <a href="https://arxiv.org/abs/2401.09670">arXiv 2401.09670</a>. RL rollout cost: <strong>RollPacker</strong> — Gao et al., <a href="https://arxiv.org/abs/2509.21009">arXiv 2509.21009</a>; <strong>AReaL</strong> — Fu et al., <a href="https://arxiv.org/abs/2505.24298">arXiv 2505.24298</a>.</p></div>

**Documented vs inferred.** *Publicly documented:* the algorithms of all the papers above and their reported speedups (authors' measurements); the RollPacker rollout share. *Reasonable industry practice:* continuous batching and paged or block-based KV memory as the default in open serving engines; a separate serving engine for RL rollouts. *Inference:* the 7B-on-A100 numbers in sections 3 and 6.1, which are roofline lower bounds, not measurements. Real engines add kernel overheads, attention FLOPs and scheduling gaps.

## Check yourself

<details><summary>Why can the keys and values of earlier tokens be cached, and what in the architecture makes that true?</summary>

In a causal decoder the representation of position $j$ at every layer depends only on tokens $1..j$, because the mask stops position $j$ from attending to later positions. Adding a new token at the end cannot change $k_j$ or $v_j$ for $j$ already processed. A bidirectional encoder (BERT) has no such property: every new token would change every position.

</details>

<details><summary>A decode step at batch 1 takes 7 ms on an A100 for a 7B model. Which resource is the bottleneck, and what would buying a GPU with twice the FLOP/s do?</summary>

HBM bandwidth: the step must read 14 GB of weights (plus the cache) and does only about $1.4 \times 10^{10}$ FLOPs, which takes 0.045 ms at peak. Doubling peak FLOP/s changes almost nothing. Doubling bandwidth would roughly halve the step time.

</details>

<details><summary>Batching 64 sequences gave 19× the throughput, not 64×. Why?</summary>

Batching shares the weight read across 64 sequences, but each sequence still reads its own KV cache. At context 1024 the 64 caches add 34 GB per step, so the bytes per step grow from 14.5 GB to 48 GB. Throughput rises by $64 \times 14.5/48.4 \approx 19$.

</details>

<details><summary>A model has $n_h = 32$ query heads and $g = 4$ KV heads. How much smaller is its cache than the same model with MHA, and what does that buy at decode time?</summary>

The cache holds only keys and values, so it scales with $g$: it is $n_h / g = 8$ times smaller. Each decode step reads 8× fewer cache bytes, and the freed memory fits a larger batch, which moves decode closer to the ridge point.

</details>

<details><summary>Why does static batching waste so much in RL rollouts, and what fixes it inside one engine?</summary>

Reasoning completions have long-tailed lengths. A static batch runs until its longest member finishes, so most slots sit idle for most of the batch's lifetime. Continuous batching refills finished slots at the next iteration. Across the whole RL step, the trainer still waits for the slowest completion, which is what asynchronous RL systems (AReaL) and tail-aware schedulers (RollPacker) address.

</details>

<details><summary>Why does `forward_with_cache` refuse to go past `block_size` when 06.3's loop simply crops the context?</summary>

Cropping shifts every token's absolute position by one. With learned position embeddings, each cached key was computed with the old position, so all of them become wrong and the cache would have to be recomputed from scratch, which removes the benefit. Relative schemes (RoPE, 12.1) plus sliding-window attention let you evict old entries without recomputing the rest.

</details>

## Next

You can now predict where inference time goes: prefill is a training-like pass, decode is a bandwidth problem, and the cache is the memory that caps the batch. A decode step leaves the GPU's arithmetic mostly idle. Batching fills that idle compute with more sequences. The next lesson fills it with guesses instead: a small model drafts several tokens, and the big model checks them all in one cached chunk forward, without changing what it would have generated. When you reach [12.3](lessons/module-12/lesson-03.md), you will build GQA and shrink the cache directly, and in [16.4](lessons/module-16/lesson-04.md) you will see what happens when the rollout engine of section 6.1 and the trainer disagree about the numbers.

Continue to [08.7 · Speculative decoding: draft, verify, and why it is lossless](lessons/module-08/lesson-07.md).
