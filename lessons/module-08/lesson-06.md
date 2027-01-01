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

**What does adding a second request cost?**

A *request* is a call to the server. A *sequence* is one answer in progress: the prompt tokens followed by any output tokens sampled so far. In the usual case of one answer per request, two active requests give the server two sequences. They can come from different users, or from one user making two calls. The server can group them even if they arrived at different times.

Imagine two people are generating answers with the same model. Alice's prompt ends in “The capital of France is”. Ben's ends in “Two plus two is”. Both are ready for one decode step. Stack their latest token representations into two rows. At each linear layer, the GPU can apply the same weight matrix to both rows in one multiplication. In the idealized memory accounting from section 2.3, that is one read of the weights for two output tokens. This is what it means to *amortize* the weight read.

For example, suppose prefill has already produced “Paris” for Alice and “four” for Ben (treat each word as one token here). The next decode input has shape $(2,1)$. Row 0 contains “Paris” and row 1 contains “four”. The server keeps track of which row belongs to which request. Each row produces its own vocabulary scores, so the server samples Alice’s next token from row 0 and Ben’s from row 1 and sends each result back to its caller. At the following step, each sequence continues from the token it just received.

Now follow Alice's row into attention. Her query looks back at the keys for *her* positions and combines *her* values. Ben's query needs Ben's history. If both histories are equally long, adding Ben doubles the cache bytes the step must read. It also doubles the number of output tokens. The cache bytes **per output token** therefore stay the same.

What if **both sequences start with exactly the same prompt**? One caller might ask for two possible answers. Up through the last prompt token, both histories are identical. The server can prefill once and reuse that prefix for both. Suppose the two samples then choose different first tokens. From there, each continuation appends its own keys and values, and its queries still attend only to its own prefix and continuation. The calculation below assumes independent histories of equal length. Section 6 returns to the shared-prefix case.

You can see this in the arithmetic for one ordinary attention head. A cached key element participates in a multiply and an add when we calculate a query–key score. A cached value element participates in a multiply and an add when we form the weighted sum. In bf16, each element costs two bytes to read. That gives roughly two FLOPs per two bytes, or one FLOP/byte, for this part of decode. Adding more independent requests simply repeats that calculation on more histories.

### 2.4 A roofline model of a decode step

Let $W$ be the weight bytes and $K$ the cache bytes read for **one** sequence at context length $T$. Suppose all $B$ sequences have that length. A step reads about $W+BK$ bytes and produces $B$ tokens. Divide one by the other:

$$
\text{bytes per output token} = \frac{W+BK}{B} = \frac{W}{B}+K.
$$

Try doubling $B$ in that last expression. The first term halves. The second stays fixed. Even a very large batch still has to read $K$ bytes of history per output token under these assumptions.

To turn bytes into seconds, divide by memory bandwidth $\beta$. The GPU also has arithmetic to do, roughly $2N$ FLOPs per token for the model's linear layers. Divide that work by peak compute $P_{\max}$. A step must take at least as long as the slower of the two estimates:

$$
t_{\text{step}} \ge \max\!\left(\frac{2NB}{P_{\max}},\ \frac{W+BK}{\beta}\right).
$$

This is the estimate used by `roofline_time`. It counts the main weight and cache reads. Attention arithmetic, cache writes, other activations and kernel overhead can all increase the actual time. The attention arithmetic matters increasingly as $T$ grows.

## 3. Worked example on one A100

Take a 7B-parameter model in bf16. Its weights occupy about 14 GB. It has 32 layers, 32 KV heads per layer and 128 elements per head. From section 2.2, storing one position takes $2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$ bytes across the model. At 1,024 positions that is about **0.537 GB per sequence**. Here GB means $10^9$ bytes.

Use an A100 with 80 GB of memory, 2.039 TB/s of bandwidth and 312 TFLOP/s of peak bf16 compute. Read down the first column of estimates to follow one request, then see what changes when 63 more requests join it.

| One decode step at context 1,024 | 1 request | 64 requests |
|---|---:|---:|
| Weights read | 14 GB | 14 GB |
| Cache read | 0.537 GB | 34.4 GB |
| Time to read both at peak bandwidth | 7.1 ms | 23.7 ms |
| Time for the linear layers at peak compute | 0.045 ms | 2.9 ms |
| Output tokens produced | 1 | 64 |
| Estimated throughput at the roofline | 140 tokens/s | 2,700 tokens/s |

For the 64-request column, the longer of the two times is 23.7 ms. Each person gets one token in that step. Across all requests, the server produces $64/0.0237 \approx 2{,}700$ tokens per second. **The server delivers about 19 times as many tokens per second, even though each person waits longer between tokens.** These are idealized rates. They describe why a server operator and a person watching text appear might prefer different batch sizes.

Memory capacity sets another limit. At batch 64, the weights and live cache occupy about 48.4 GB. At batch 128 they alone would occupy almost 83 GB. That batch cannot fit on this GPU. To understand what can fit, let's follow the cache as it grows.

## 4. Follow one request through the tensors

Suppose a prompt contains four tokens and we want four output tokens. Prefill processes positions 0 through 3. The logits at position 3 give us the first output token. We have now *sampled* that token, but the model has only *processed* the four prompt tokens.

| Call | Input to the model | Positions stored after the call | What the last logit row predicts |
|---|---|---|---|
| Prefill | four prompt tokens | 0–3 | output token 1 |
| Decode 1 | output token 1 | 0–4 | output token 2 |
| Decode 2 | output token 2 | 0–5 | output token 3 |
| Decode 3 | output token 3 | 0–6 | output token 4 |

Generation stops as soon as we sample output token 4. Count the positions processed across the four calls. The cached loop processes $4+1+1+1=7$. The original loop processes $4+5+6+7=22$. Both loops still let the last query see every position up to and including its own.

For a batch of equal-length requests, the same trace has these shapes. Let $T$ be the cache length **after** appending the current input.

| Tensor | Shape | Contents |
|---|---|---|
| Input IDs | $(B,T_{\text{new}})$ | Integer IDs on the model device. In the trace, $T_{\text{new}}$ is 4 on prefill and 1 on each decode. |
| Position IDs | $(T_{\text{new}},)$ | Integers starting at the cache length **before** this call |
| New queries | $(B,n_h,T_{\text{new}},d_h)$ | One query per new position per query head |
| Keys and values stored at each layer | $(B,g,T,d_h)$ each | Old and new positions in activation dtype. Our GPT uses $g=n_h$. |
| Causal mask | $(T_{\text{new}},T)$ | One row per new query, one column per available key |
| Logits | $(B,T_{\text{new}},V)$ | A vocabulary score vector at each new position |

The tables above track positions and shapes. The page below follows actual numbers through a two-layer, one-head model with a hidden size of 2: it processes the prompt `A B`, picks the next token, then processes that token using each layer's cache. It shows which values each layer keeps in its own cache and which value moves on to the next layer.

[Simulation: KV cache, every number through two layers](../../simulations/kv-cache-exact-example/index.html)

## 5. From scratch with `llmre.model.serving`

### 5.1 The cache and the chunked attention

Open `code/src/llmre/model/serving.py` and follow `forward_with_cache` through the first decode call in the trace. The input is one token, the cache length is four, and the token's absolute position is 4. The function saves the starting length **before** it visits any layers. Every layer must assign the incoming token that same position.

At each layer, `_attention_with_cache` projects the incoming hidden state into one new query, key and value per head. `KVCache.append` concatenates the new key and value onto that layer's tensors along dimension 2, the position axis. The query now scores five keys. Softmax turns those scores into five weights, and their weighted sum of the five values is the attention output for the incoming position. The old positions have contributed to the answer without going through the MLP again.

Here is the middle of the computation, once the projections have been split into heads. Lowercase `k, v` hold only the incoming positions. Uppercase `K, V` include the history as well.

```python
K, V = cache.append(layer, k, v)
q_pos = torch.arange(start, start + T_new, device=x.device)[:, None]
k_pos = torch.arange(K.size(2), device=x.device)[None, :]
mask = torch.zeros(T_new, K.size(2), dtype=x.dtype, device=x.device)
mask = mask.masked_fill(k_pos > q_pos, float("-inf"))
y = scaled_dot_product_attention(q, K, V, mask=mask)
```

The same function accepts a chunk. Suppose the cache holds four positions and the next call supplies **two** tokens. There are now six keys and two queries. Read each row of the causal mask from left to right:

```text
key position       0    1    2    3    4    5
query position 4   ✓    ✓    ✓    ✓    ✓    ·
query position 5   ✓    ✓    ✓    ✓    ✓    ✓
```

The first query can read its own key at position 4. Position 5 is still in its future. This is why both the position embeddings and the mask need the starting cache length. **In a modern model the same offset goes into the RoPE rotation angles, because there are no position embeddings.**

`code/tests/test_serving.py` checks the result against a full forward pass on the same tokens. Comparing logits after prefill checks the empty-cache case. Comparing again after one decode token and after a multi-token chunk checks the position offset and mask. Float64 tests allow for rounding, and a separate greedy-generation test compares the output tokens.

The course GPT uses learned absolute positions. When the plain loop crops a full context, the oldest surviving token moves to position 0. Its cached representation was computed at position 1. Reproducing the cropped forward pass would require rebuilding the cache, so `forward_with_cache` requires the input to fit within `block_size`.

### 5.2 Schedulers and paging

So far all requests advanced together. What happens when one finishes early? Suppose eight requests, A through H, need **10, 1, 1, 1, 10, 1, 1, 1** output steps. Four can run at once. For this scheduling example, ignore prefill and count one unit of work each time a request advances.

With **static batching**, A–D start together. B, C and D finish after one step. Their slots sit empty for nine more steps while A finishes. E–H then repeat the pattern. The server does 26 useful units of work in 20 steps, using $26/(20 \times 4)=32.5\%$ of its available slots.

With **continuous batching**, the scheduler chooses the active requests before each step. Watch the second long request, E:

| Step | Active requests | Who finishes? |
|---|---|---|
| 1 | A, B, C, D | B, C, D |
| 2 | A, E, F, G | F, G |
| 3 | A, E, H | H |
| 4–9 | A, E | Neither |
| 10 | A, E | A |
| 11 | E | E |

E starts at step 2, so its tenth step is step 11. The same 26 units now take 11 steps, using about 59% of the slots. The final steps still have empty slots because the queue has run out of requests. `simulate_static_batching` and `simulate_continuous_batching` implement these two schedules.

When B leaves at step 1, how can the engine give its memory to E while allowing A's cache to keep growing? **Paged KV memory** divides a pool into fixed-size blocks. Each request keeps a *block table*, an ordered list of the physical blocks holding its history. With 16 positions per block, A might own blocks `[7, 2, 9]`. Its first 16 positions live in block 7, its next 16 in block 2, and position 32 is the first slot of block 9. The attention kernel follows that table to read A's history in order.

A 37-position history occupies three blocks. The last block holds five positions and has eleven free slots. The next token uses one of those slots. A new block is needed only after the last one fills. Reserving 2,048 contiguous slots up front for that same request would leave 2,011 unused. Paging reduces that unused capacity to less than one block per request. The 37 valid positions still have to be read during attention.

`PagedKVAllocator` implements the block tables and free list. Its `free` operation returns a finished request's blocks to the pool. The course attention implementation still uses contiguous tensors, so the allocator lets you study memory usage separately from the attention kernel.

In short, a serving engine has two memory and timing jobs on top of the cached forward pass:

| Component | What it does |
|---|---|
| Paging | Organizes the KV cache into memory blocks. As a conversation grows, the server allocates more blocks instead of reserving one large contiguous area up front. |
| Scheduler | Decides which requests the server processes next and which run together in a batch, considering available compute and KV-cache memory. |

The two depend on each other. Before every step, the scheduler asks the block allocator whether each running request can get the one slot its next token needs, and whether a waiting request's prompt fits. When the pool runs out, the scheduler *preempts* a request: it frees that request's blocks and puts it back in the queue, to be recomputed or restored later. `PagedKVAllocator.append_token` raises `MemoryError` at exactly that point, because the course code has no scheduler to make the decision.

### 5.3 Who builds the scheduler and the paged cache?

Usually not you. Writing a scheduler, an allocator and a paged attention kernel that are fast, correct under preemption, and safe with many concurrent requests is the job of an inference engine. The common open-source engines are **vLLM** and **SGLang**. NVIDIA's **TensorRT-LLM** fills the same role on NVIDIA hardware. All three implement continuous batching, paged KV memory, prefix caching and chunked prefill.

The research engineer's work sits around the engine:

1. **Choose and configure it.** The knobs map one-to-one onto this lesson. In vLLM:

   ```python
   from vllm import LLM, SamplingParams

   llm = LLM(
       model="Qwen/Qwen2.5-7B-Instruct",
       gpu_memory_utilization=0.90,   # fraction of GPU memory for weights + activations + KV pool
       max_num_seqs=256,              # most requests the scheduler runs in one step
       max_num_batched_tokens=8192,   # most tokens (prefill chunks + decodes) in one step
       block_size=16,                 # positions per KV block
       enable_prefix_caching=True,    # share blocks across identical prefixes
   )
   outs = llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=512, n=8))
   ```

   After loading the weights, vLLM profiles one forward pass. Whatever memory is left under `gpu_memory_utilization` becomes the block pool, and it logs how many blocks that is. Divide by the blocks one request needs and you get the concurrency the engine can sustain. Section 2.2's cache-size formula predicts that number.

2. **Measure it.** Report TTFT, TPOT, throughput and goodput (section 6) for your real prompt and output lengths. The scheduler's behaviour depends on the length distribution, as the long tail in section 5.2 showed.

3. **Wire it into training.** In RL post-training (module 16) the engine generates the rollouts. After every optimizer step the trainer must push new weights into the engine, and the engine's log-probabilities must agree with the trainer's (see [16.4](lessons/module-16/lesson-04.md) on batch invariance).

4. **Change it when the model changes.** A new attention variant changes what each cache block holds. Sliding-window attention can free blocks that slide out of the window. MLA (module 12) caches one compressed latent per position instead of per-head keys and values. Someone has to teach the engine the new layout and kernel, and on a research team that is often the engineer who proposed the variant.

You would write your own only for research on serving itself, for a model the engines do not support, or to learn the mechanism, which is what `llmre.model.serving` is for.

**Where PyTorch fits.** PyTorch has no request scheduler and no built-in paged KV cache. It supplies the tensors, the model code and the kernels, and the engines are built on top of it. vLLM, for example, is a Python and PyTorch program. At start-up it allocates each layer's pool as one big tensor. With the FlashAttention backend the shape is

$$(2,\ \text{num\_blocks},\ \text{block\_size},\ n_{\text{kv}},\ d_h),$$

where the leading 2 holds keys and values. Each step it builds two small integer tensors on the GPU. The **block table** of shape $(B, \text{max\_blocks})$ holds each request's physical block ids: `PagedKVAllocator.tables` padded into a rectangle. The **slot mapping** of shape $(T_{\text{new}},)$ gives each new token's flat slot, $\text{block} \times \text{block\_size} + \text{offset}$. A custom CUDA kernel writes the new keys and values into those slots, and the attention kernel receives the block table and follows it.

You can do the same with plain PyTorch on top of `PagedKVAllocator`. One layer's pool has shape $(\text{num\_blocks}, \text{block\_size}, n_{\text{kv}}, d_h)$ for keys and the same for values:

```python
import torch
import torch.nn.functional as F
from llmre.model.serving import PagedKVAllocator

num_blocks, block_size, n_kv_head, d_head = 64, 16, 4, 8
k_pool = torch.zeros(num_blocks, block_size, n_kv_head, d_head)
v_pool = torch.zeros_like(k_pool)
alloc = PagedKVAllocator(num_blocks, block_size)

def write_token(seq_id, k, v):              # k, v: (n_kv_head, d_head)
    blk, off = alloc.append_token(seq_id)   # may take a fresh block from the free list
    k_pool[blk, off] = k
    v_pool[blk, off] = v

def gather(pool, seq_id):                   # -> (n_kv_head, T, d_head)
    table = torch.tensor(alloc.tables[seq_id])
    T = alloc.lengths[seq_id]
    blocks = pool[table]                    # (n_blocks, block_size, h, d): a COPY
    return blocks.flatten(0, 1)[:T].transpose(0, 1)

# decode step for sequence 0: one query per head attends to its whole history
K, V = gather(k_pool, 0), gather(v_pool, 0)
y = F.scaled_dot_product_attention(q, K, V)  # q: (n_kv_head, 1, d_head)
```

Interleave writes from two sequences and their blocks interleave in the pool. Sequence 0 with 37 tokens and sequence 1 with 20 end up with tables `[0, 2, 4]` and `[1, 3]`, and `y` matches attention over a contiguous copy of the same keys and values. This is correct but slow. `pool[table]` copies the whole history into a new contiguous tensor on every step and every layer, which is exactly the memory traffic section 2.4 says dominates decode. A paged attention kernel reads the blocks where they lie, one tile per block, inside the same pass that computes the scores. That kernel is the part that cannot be written with plain tensor operations. vLLM uses FlashAttention's variable-length kernel with a `block_table` argument, or FlashInfer. In PyTorch itself, FlexAttention (`torch.nn.attention.flex_attention`) can express a paged layout by remapping indices inside its block mask, and PyTorch ships an experimental helper for it. Treat that helper as a private API that may change.

Hugging Face Transformers sits in between. `model.generate` keeps one cache object per call. `DynamicCache` grows by concatenation, like the course's `KVCache`. `StaticCache` pre-allocates the maximum length so `torch.compile` sees fixed shapes. Both are fine for evaluation scripts and debugging, and neither is a multi-request server.

### 5.4 Run it

From the `code` directory with `src` on your Python path, run:

```bash
python experiments/serving_costs.py
```

In part A, check `identical tokens` first. Then compare elapsed time for the same 200 generated tokens. One laptop run took 1.34 s with the plain loop and 0.43 s with the cache. Your timings will depend on your machine.

In part B, look at the batch of eight. For the supplied long-tailed lengths, static batching used 2,028 steps at 30% occupancy. Continuous batching used 813 at 76%. The number of requested output tokens stayed fixed. Finishing them in fewer steps is where the gain came from. Part C belongs to lesson 08.7.

## 6. What production engines do, and what it costs

Follow a request from arrival to completion. First it waits in a queue. Then prefill processes its prompt and produces the first output token. **Time to first token (TTFT)** measures that whole wait from arrival. Once text begins streaming, **time per output token (TPOT)** measures the average time between successive output tokens.

Imagine a long prompt arrives while Alice and Ben are streaming. Processing that whole prompt on the same GPU can delay their next tokens. Sarathi-Serve breaks long prefills into chunks so the scheduler can fit decode work between them. DistServe places prefill and decode on different GPUs and transfers the completed prompt cache to the decode GPU. Both designs address the pause Alice and Ben would experience.

Across many requests, **throughput** counts output tokens per second. **Goodput** counts requests served per second within the chosen TTFT and TPOT targets. The batch-64 estimate in section 3 illustrates the difference. If the target allows at most 20 ms between tokens, even the idealized 23.7 ms step misses it.

Other engine features follow directly from the cache and scheduler you just traced. Orca schedules individual iterations so short requests can release their slots early. vLLM's PagedAttention uses block tables so those slots can be filled without reserving every request's maximum context. When requests begin with *identical* token prefixes under the same model, their prefix keys and values are identical too. Paged engines can share those blocks until the sequences diverge. SGLang's RadixAttention organizes cached prefixes in a tree so a later request can find and reuse an earlier prefix.

### 6.1 Why rollouts dominate RL post-training cost

GRPO is an RL method that trains a model by sampling several answers per prompt and rewarding the better ones; it is taught in [16.1](lessons/module-16/lesson-01.md). In GRPO, the model generates several completions for each prompt. These generated trajectories are called *rollouts*. A synchronous training step waits for the whole group, then trains on the resulting tokens. Why can generating those tokens take as long as training on them?

Training on one token costs roughly $6N$ FLOPs. For our 7B model, at an assumed 40% of the A100's peak compute rate, that works out to about 0.34 ms per training token. Generation needs only about $2N$ FLOPs per token in the linear layers. Yet our decode estimate was 23.7 ms for 64 tokens, or **0.37 ms per token across the server**. Moving the weights and histories takes enough time to erase the arithmetic advantage.

Now look at step 11 of the schedule above. The trainer still needs E's final token, and only one slot is doing useful work. Long reasoning completions can stretch that tail. Continuous batching helps while more requests are waiting. Once the queue empties, the last completion sets the group's finish time. RollPacker reports that rollouts accounted for about 70% of step time across its three tasks. That figure is a measurement from those workloads. The A100 calculation explains a mechanism for the cost. AReaL explores a different arrangement in which training and generation can proceed asynchronously.

## 7. Choosing a generation path

Use the plain 06.3 loop as a reference when you change generation code. It recomputes the prefix, so it gives you an independent answer for any short test sequence. For repeated generation, the cache saves that recomputation. For a service handling many requests, continuous batching keeps slots occupied and paging lets their histories grow and shrink independently.

## Exercise: what does GQA buy the 7B model?

Keep the 64 requests, 1,024 positions per request and 14 GB weight estimate from section 3. Change only the cache from 32 KV heads to 8. Estimate the cache read, step time, throughput and largest batch that fits in 80 GB.

<details><summary>Hint</summary>

Keys and values occupy the same number of bytes per head as before. How many heads' worth of data will each sequence read now?

</details>

<details><summary>Solution</summary>

Eight heads use one quarter of the original cache. The batch reads about $34.36/4=8.59$ GB of cache. Adding the weights gives 22.59 GB, which takes 11.1 ms at peak bandwidth. The compute estimate stays at 2.9 ms, so use 11.1 ms for the step and divide 64 by 0.0111 s to get about 5,800 tokens/s.

For capacity, subtract the weights first. That leaves 66 billion bytes. Divide by the unrounded cache size per sequence and round down. With 32 KV heads, $\lfloor 66 \times 10^9 / 536{,}870{,}912 \rfloor = 122$ requests fit. With eight heads the result is 491. These are upper bounds before reserving space for activations or allowing the histories to grow.

</details>

## Implementation exercise: prefix sharing for GRPO groups

Generate $G$ completions of one prompt. All $G$ need exactly the same computation up to the first sample. Write `generate_group(model, prompt, G, n_new, generator)` for a single prompt row. Prefill it once, then let each row sample and extend its own continuation.

<details><summary>Hint</summary>

After prefill you need two things from that one row. Expand the final logits to $(G,V)$ so each completion can draw its first token. Expand each layer's prompt keys and values along the batch dimension so the first decode step can use the prompt history.

</details>

<details><summary>Solution</summary>

```python
@torch.no_grad()
def generate_group(model, prompt, G, n_new, generator=None):
    cache = KVCache(model.cfg.n_layer)
    logits = forward_with_cache(model, prompt, cache)[:, -1].expand(G, -1)
    for layer in range(cache.n_layer):
        cache.k[layer] = cache.k[layer].expand(G, -1, -1, -1)
        cache.v[layer] = cache.v[layer].expand(G, -1, -1, -1)

    output = prompt.expand(G, -1)
    for step in range(n_new):
        token = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)
        output = torch.cat([output, token], dim=1)
        if step + 1 < n_new:
            logits = forward_with_cache(model, token, cache)[:, -1]
    return output
```

`expand` initially shares storage. When `append` concatenates the next keys and values, each row acquires its own history tensor. A paged engine can keep full prompt blocks shared as each row grows its own suffix. For $G=8$ and $T_0=1000$, one prefill processes 1,000 positions and saves 7,000 repeated positions.

To check correctness, record the logits just before each sample. Replay each row's *actual sampled tokens* through the plain model and compare the final-position logits at the corresponding prefix lengths. This checks the distributions even when independent random draws would produce different text.

</details>

## Debugging exercise

A cached loop gives the correct logits during prefill. Its very next call disagrees with the reference. Find the bug:

```python
pos = torch.arange(T_new, device=idx_new.device)
x = model.transformer.wte(idx_new) + model.transformer.wpe(pos)
```

<details><summary>Answer</summary>

Use the four-token trace. Prefill needs positions `[0, 1, 2, 3]`, which this code supplies. The next input needs position `[4]`, but `arange(1)` gives `[0]`. Save `start = cache.length` before appending, then build `torch.arange(start, start + T_new, device=idx_new.device)`. Compare the first decode logits with the full five-token forward pass to catch the bug.

</details>

## Common mistakes

- **The model is right one token at a time but wrong several tokens at a time.** Your cached model can match the plain model when it reads the whole prompt at once (prefill) and when it adds one token per call (decode), and still go wrong when one call adds two or more new tokens. Section 2.1 calls such a call a *chunk*, and section 5.1 draws its mask. When this happens, the mask is the usual suspect. Write out the mask table for that call as section 5.1 does: one row for each new token, one column for each key, and every row and column labeled with the token's real place in the whole text, not its place inside the chunk. The first new token comes straight after the cached ones, so it must see every cached key plus itself, and nothing after itself. A common bug builds the mask as if the chunk started at the beginning of the text. Then the new tokens can't see the cached keys they need, or they see tokens that come after them.
- **The cache is one token too long or too short.** Write down which tokens you actually gave the model in each call, not which tokens it produced. A token the model has just picked is not in the cache yet. It goes in on the next call, when you feed it back as input.
- **A batch fits in GPU memory at the start and runs out later.** The cache grows with every new token, for every request in the batch. Redo the cache-size calculation from section 2.2 using the longest length the text will reach (prompt plus everything generated), not the prompt length. Also leave spare memory for the temporary results each layer creates and for the memory PyTorch keeps in reserve.
- **The cached and plain models give slightly different scores.** Allow a small difference when you compare them instead of demanding an exact match. Processing one token at a time instead of all at once adds the same numbers in a different order, and a computer rounds a little differently depending on that order.
- **A tokens-per-second number with no context.** When you report a speed, also say how many requests ran together, how long the texts were, and whether the number is for one user's stream or the total across the server. The same GPU can give numbers many times apart depending on these.

## What to read / what to skip

- For the scheduling timeline in section 5.2, read Orca's motivation for iteration-level scheduling. For the block table, read the vLLM paper's example of how a sequence grows one block at a time. [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180)
- For shared prompt histories, read the RadixAttention section. The tree lookup explains how an engine finds reusable blocks. [SGLang](https://arxiv.org/abs/2312.07104)
- For interference between long prefills and streaming requests, compare the introductions of the two systems papers. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [DistServe](https://arxiv.org/abs/2401.09670)
- For rollout cost, start with RollPacker section 2.2 and the opening motivation in AReaL. [RollPacker](https://arxiv.org/abs/2509.21009) · [AReaL](https://arxiv.org/abs/2505.24298)

## Code this after reading

Extend `PagedKVAllocator` into a `PagedKVCache` that stores actual keys and values. Give each layer a key pool and a value pool, each shaped $(n_{\text{blocks}}, n_h, \text{block size}, d_h)$. On append, use the request's block table and the offset within its last block to locate the destination. Gather the valid positions in logical order for the attention calculation.

Test two requests of different lengths sharing the physical pool. The course forward takes one starting position for its whole batch, so advance the requests in separate calls, each with its own cache view. Compare each request's logits with its own contiguous-cache reference. Count the unused slots in each final block and check that finishing one request releases only its blocks.

## Check yourself

<details><summary>If the batch doubles at fixed context length, which bytes double?</summary>

Each additional independent sequence brings its own history, so total KV bytes double. The batch still uses one set of weights. Divide the combined bytes by the new token count to find the read cost per output token.

</details>

<details><summary>Would doubling peak FLOP/s double throughput in the batch-64 example?</summary>

The compute term would fall from 2.9 ms to about 1.45 ms. Moving 48.4 GB would still take 23.7 ms at the same bandwidth, so the roofline estimate would stay the same.

</details>

<details><summary>Which part of serving improves when a short request finishes and a waiting request takes its slot?</summary>

Continuous batching lets the waiting request start sooner and increases the number of useful tokens produced in the remaining steps. Paging makes the finished request's cache blocks available for reuse.

</details>

## Next

Batching gave the GPU several different requests to advance in one weight read. What if only one person is waiting? A small model can propose several future tokens for that person. The larger model can then check them in one cached chunk, using the same offset mask you traced in section 5.1. Continue to [08.7 · Speculative decoding](lessons/module-08/lesson-07.md).
