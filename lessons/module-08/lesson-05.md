# 08.5 · Fused linear cross-entropy: the loss without the logits

<div class="callout key"><p><strong>Added 2026-10-11 by the weekly curriculum review</strong> (<a href="#/research/CHANGELOG">changelog</a>). This extends Module 8; nothing earlier is replaced. The <code>lm_head</code> + <code>F.cross_entropy</code> loss you wrote in <a href="#/lessons/module-06/lesson-01">06.1</a> is still the definition of the loss, and still the right code for small models. This lesson shows how production trainers compute exactly the same number without ever holding the full logits tensor, using the online-softmax trick from <a href="#/lessons/module-08/lesson-04">08.4</a>.</p></div>

<div class="prereq">
<p><strong>Prerequisites:</strong> cross-entropy as $\operatorname{logsumexp}(z) - z_y$ and the max-subtraction trick from <a href="#/lessons/module-01/lesson-04">01.4</a>; the $(B, T, V)$ logits tensor and why it is huge from <a href="#/lessons/module-06/lesson-01">06.1</a> (section 6) and <a href="#/lessons/module-07/lesson-04">07.4</a>; kernel fusion and memory-bound operations from <a href="#/lessons/module-08/lesson-02">08.2</a>; the online-softmax recurrence (running max $m$, running sum $\ell$, correction $\alpha$) and recomputation in backward from <a href="#/lessons/module-08/lesson-04">08.4</a>; the ignore-index trick from <a href="#/lessons/module-14/lesson-02">14.2</a> is useful but not required.</p>
<p><strong>You will learn:</strong> the gradient of cross-entropy with respect to the logits, $\operatorname{softmax}(z) - \text{onehot}(y)$, and why it lets you compute <em>all</em> gradients the moment a chunk of logits exists; <strong>chunking over positions</strong> (Liger Kernel's fused linear cross-entropy); <strong>tiling over the vocabulary</strong> with an online logsumexp and recomputation in backward (Cut Cross-Entropy); per-token <strong>log-probs and entropy</strong> computed the same way (what RL and distillation trainers need); a from-scratch implementation in <code>llmre.training.fused_ce</code> checked against <code>F.cross_entropy</code> and against the GPT model's own loss; and the memory and FLOP cost of each choice.</p>
<p><strong>Why this matters for ML:</strong> with modern vocabularies (128k–262k tokens) the logits are often the single largest activation in training, larger than all the transformer's per-layer activations for a small model. Every serious open training stack now avoids materializing them: Liger Kernel's fused linear cross-entropy is integrated into Hugging Face's Trainer, TRL, Axolotl and LLaMA-Factory, and TRL v1.15.0 (October 2026) made a fused LM head the default in six trainers. If you train long contexts or score RL rollouts, you will meet this; if you read a memory profile, you need to recognise it.</p>
</div>

<div class="hw">
<p><strong>Hardware track:</strong> CPU-only is enough. The implementation is the algorithm in pure PyTorch, not a Triton kernel. The tests (<code>tests/test_fused_ce.py</code>) run in about a second; the "Run it" comparison below ($N = 2048$, $C = 256$, $V = 32{,}000$) takes a few seconds and under 1 GB of RAM. 0 GPU-hours. The real speed and memory benefit needs a GPU kernel (Liger Kernel, Cut Cross-Entropy or TRL's fused LM head); we do not use them here.</p>
</div>

## 1. Intuition: you need two numbers per row, not $V$

Recall from [01.4](lessons/module-01/lesson-04.md) that the cross-entropy loss of one position is

$$\ell = \operatorname{logsumexp}(z) - z_y,$$

the log of the softmax denominator minus the logit of the correct token. For that you need exactly **two numbers per position**: one log-normalizer and one target logit. The naive code builds all $V$ logits for every position, writes them to memory, reads them back to take a logsumexp, then keeps a same-size tensor for backward. With $V = 151{,}936$ (a Qwen-size vocabulary) and $N = B \cdot T = 32{,}768$ tokens, that tensor is $32{,}768 \times 151{,}936 \times 4 \approx 19.9$ GB in fp32. That is the same number [17.4](lessons/module-17/lesson-04.md) quoted for distillation.

The fix is the same idea as FlashAttention ([08.4](lessons/module-08/lesson-04.md)): the softmax denominator can be accumulated **one tile at a time** with a running max and a running sum. The target logit is a single dot product $h \cdot w_y$. The gradient has a closed form you can compute from a tile and the final log-normalizer. So the full logits never need to exist.

There are two ways to cut the $(N, V)$ matrix into pieces:

- **Chunk the rows (positions).** Take $n$ positions at a time and build their full $(n, V)$ logits. That is enough for an exact loss *and* exact gradients for those rows, so you compute both and throw the chunk away. Memory: one chunk. This is Liger Kernel's fused linear cross-entropy. Chunking the rows by itself is nothing special. If you only chunked and left autograd to do the rest, autograd would still save every chunk's logits (or the softmax probabilities) for backward, and you would be back at the full $(N, V)$ tensor. The clever part is computing the gradient **during the forward pass**. While a chunk's logits are still in memory, Liger also computes $\partial L / \partial z = p - \text{onehot}(y)$ (divided by the number of valid tokens) for that chunk and turns it into that chunk's share of $\partial L / \partial h$ and $\partial L / \partial W$. Then it frees the chunk. Backward has nothing left to compute except scaling the stored gradients by the incoming `grad_output`, so the logits never need to be stored.
- **Tile the columns (vocabulary).** For all positions, walk across the vocabulary $B_v$ columns at a time and keep only the running max and sum. Memory: $O(N)$ statistics. In backward, recompute the tiles. This is Cut Cross-Entropy (CCE). A real kernel tiles both axes so each tile lives in on-chip SRAM.

## 2. Mathematics

### 2.1 The loss

Notation, all for one batch flattened to $N$ positions:

- $h_i \in \mathbb{R}^C$ — final hidden state at position $i$ (the output of `ln_f`), $i = 1..N$.
- $W \in \mathbb{R}^{V \times C}$ — the LM-head weight, row $w_j$ for token $j$ (the `nn.Linear(C, V)` layout; with weight tying it is also the token embedding).
- $z_{ij} = h_i \cdot w_j$ — logit of token $j$ at position $i$.
- $y_i$ — target token; $\mathcal{V} = \{ i : y_i \ne \text{ignore} \}$ the valid positions, $|\mathcal{V}|$ their count.
- $\operatorname{lse}_i = \log \sum_{j=1}^{V} e^{z_{ij}}$ — the log-normalizer.

$$
\mathcal{L} = \frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \big(\operatorname{lse}_i - z_{i y_i}\big),
\qquad z_{i y_i} = h_i \cdot w_{y_i}.
$$

The division is by the **global** valid count. A chunked implementation must use the same denominator in every chunk (see the debugging exercise).

### 2.2 The gradient with respect to the logits

We want $\partial \mathcal{L} / \partial z_{ij}$: how the loss moves when one logit (token $j$ at position $i$) moves a little. Take it in four small steps.

**Step 1: only row $i$ matters.** Logit $z_{ij}$ appears in exactly one term of the sum in $\mathcal{L}$, the term for position $i$. So we only need to differentiate that row's loss

$$\ell_i = \operatorname{lse}_i - z_{iy_i}.$$

It has two pieces. Differentiate each one separately.

**Step 2: the derivative of $\operatorname{lse}_i$ is the softmax.** Write $S_i = \sum_{k} e^{z_{ik}}$ (the softmax denominator), so $\operatorname{lse}_i = \log S_i$. Chain rule: the derivative of $\log S$ is $1/S$, and the derivative of $S_i$ with respect to $z_{ij}$ is just $e^{z_{ij}}$ (only one term of the sum contains $z_{ij}$). So

$$
\frac{\partial \operatorname{lse}_i}{\partial z_{ij}} = \frac{1}{S_i}\cdot e^{z_{ij}} = \frac{e^{z_{ij}}}{\sum_k e^{z_{ik}}} = p_{ij},
$$

the softmax probability of token $j$. Equivalently $p_{ij} = e^{z_{ij} - \operatorname{lse}_i}$, which is how the code computes it once $\operatorname{lse}_i$ is known.

Why are these the same? Two facts: $e^{a - b} = e^a / e^b$, and $e^{\log S} = S$ (exp undoes log). Since $\operatorname{lse}_i = \log S_i$:

$$
e^{z_{ij} - \operatorname{lse}_i} = \frac{e^{z_{ij}}}{e^{\operatorname{lse}_i}} = \frac{e^{z_{ij}}}{e^{\log S_i}} = \frac{e^{z_{ij}}}{S_i} = p_{ij}.
$$

So subtracting $\operatorname{lse}_i$ inside the exponent *is* dividing by the softmax denominator, just done in log space. Example with the tiny case below: $z = [0,\ \log 3]$ gives $S = 1 + 3 = 4$ and $\operatorname{lse} = \log 4$, so $p_0 = e^{0 - \log 4} = 1/4$ and $p_1 = e^{\log 3 - \log 4} = 3/4$.

Why the code prefers this form:

- **It needs one stored number per row.** The online pass (2.3) ends with $\operatorname{lse}_i$, a single scalar. With it, any tile of logits can be turned into probabilities later, without ever re-summing the whole row.
- **It cannot overflow.** $\operatorname{lse}_i \ge \max_j z_{ij}$, so $z_{ij} - \operatorname{lse}_i \le 0$ and $e^{z_{ij} - \operatorname{lse}_i} \le 1$. Computing $e^{z_{ij}}$ and $S_i$ directly would overflow fp32 once a logit passes about 88 ($e^{89} > 3.4 \times 10^{38}$).

**Step 3: the derivative of $-z_{iy_i}$ is $-1$ or $0$.** $z_{iy_i}$ is one specific logit, the one for the correct token. Moving $z_{ij}$ changes it only if $j$ *is* the correct token. So its derivative is $-1$ when $j = y_i$ and $0$ for every other $j$. The indicator $\mathbb{1}[j = y_i]$ writes exactly that (1 if true, 0 if false).

**Step 4: add the pieces, then scale.** One row gives $\partial \ell_i / \partial z_{ij} = p_{ij} - \mathbb{1}[j = y_i]$. The full loss divides by $|\mathcal{V}|$, so multiply by $1/|\mathcal{V}|$. Ignored positions are not in the sum at all, so their gradient is 0; the factor $\mathbb{1}[i \in \mathcal{V}]$ says that:

$$
g_{ij} \;=\; \frac{\partial \mathcal{L}}{\partial z_{ij}} \;=\; \frac{\mathbb{1}[i \in \mathcal{V}]}{|\mathcal{V}|}\,\big(p_{ij} - \mathbb{1}[j = y_i]\big).
$$

In vector form for one valid row: $g_i = (p_i - \text{onehot}(y_i)) / |\mathcal{V}|$, "predicted distribution minus true distribution".

**Tiny example.** Two tokens, logits $z = [0,\ \log 3]$, target $y = 0$, one valid position. Then $e^{z} = [1, 3]$, $p = [0.25,\ 0.75]$, and

$$g = p - \text{onehot}(0) = [0.25 - 1,\ 0.75 - 0] = [-0.75,\ +0.75].$$

Read it as gradient descent will ($z \leftarrow z - \eta\, g$): the correct token's logit goes **up** by $0.75\eta$, the wrong token's goes **down** by $0.75\eta$. The push on each wrong token is its own probability: the more confidently wrong, the harder it is pushed down. The row sums to $0$ (the $p$'s sum to 1, the one-hot sums to 1), and if the model were already certain ($p = [1, 0]$) the gradient would be all zeros.

**From logits back to $H$ and $W$.** The logits come from a matmul, $z = H W^\top$, with $H \in \mathbb{R}^{N\times C}$ stacking the $h_i$. Written per element, $z_{ij} = \sum_{c} h_{ic} W_{jc}$. So:

- $h_{ic}$ appears in every logit of row $i$ (all $j$), each time multiplied by $W_{jc}$. Chain rule: $\partial\mathcal{L}/\partial h_{ic} = \sum_j g_{ij} W_{jc}$. Each hidden state gets a $g$-weighted mix of the LM-head rows.
- $W_{jc}$ appears in every logit of column $j$ (all $i$), each time multiplied by $h_{ic}$. Chain rule: $\partial\mathcal{L}/\partial W_{jc} = \sum_i g_{ij} h_{ic}$. Each LM-head row gets a $g$-weighted sum of the hidden states.

Collect the $g_{ij}$ into $G \in \mathbb{R}^{N\times V}$ and those two sums are two matmuls:

$$
\frac{\partial \mathcal{L}}{\partial H} = G\,W \in \mathbb{R}^{N \times C},
\qquad
\frac{\partial \mathcal{L}}{\partial W} = G^\top H \in \mathbb{R}^{V \times C}.
$$

**Check the shapes.**

- $G\,W$: $(N, V)\cdot(V, C) = (N, C)$, the same shape as $H$.
- $G^\top H$: $(V, N)\cdot(N, C) = (V, C)$, the same shape as $W$.

**Tiny check.** One position, two tokens, $C = 2$:

$$
h = [1,\ 2], \qquad W = I_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad y = 0.
$$

Logits:

$$
z = h\,W^\top = [1,\ 2].
$$

Softmax, then subtract the one-hot:

$$
p = [0.268941,\ \ 0.731059]
$$

$$
g = p - \text{onehot}(0) = [-0.731059,\ \ 0.731059].
$$

Gradient for the hidden state:

$$
\frac{\partial \ell}{\partial h} = g\,W = [-0.731059,\ \ 0.731059].
$$

Gradient for the LM head, one row per token, row $j = g_j \cdot h$:

$$
\frac{\partial \ell}{\partial W} = g^\top h =
\begin{bmatrix}
-0.731059 \cdot [1,\ 2] \\
\ \ \,0.731059 \cdot [1,\ 2]
\end{bmatrix}
=
\begin{bmatrix}
-0.731059 & -1.462117 \\
\ \ \,0.731059 & \ \ \,1.462117
\end{bmatrix}.
$$

Section 3 does the same with $V = 4$.

Two consequences drive everything below:

1. **Row chunks are self-contained.** Row $i$ of $G$ needs only row $i$'s logits and $\operatorname{lse}_i$. Once a chunk's logits exist, its rows of $G$, its rows of $\partial\mathcal{L}/\partial H$, and its *additive contribution* $G_{\text{chunk}}^\top H_{\text{chunk}}$ to $\partial \mathcal{L}/\partial W$ can all be computed immediately.
2. **Column tiles need only $\operatorname{lse}_i$.** For a vocabulary tile $J$, $g_{ij} = (e^{z_{ij} - \operatorname{lse}_i} - \mathbb{1}[j=y_i])/|\mathcal V|$ needs that tile's logits plus the already-known scalar $\operatorname{lse}_i$. So backward can recompute the tile from $h_i$ and $w_j$ and never store it.

### 2.3 Online logsumexp over vocabulary tiles

Split the vocabulary into tiles $J_1, J_2, \dots$ of width $B_v$. Keep a running max $m$ and running sum $\ell = \sum e^{z - m}$ per row (08.4's recurrence, applied to the vocabulary axis instead of the key axis):

$$
m^{(k)} = \max\!\big(m^{(k-1)},\ \max_{j\in J_k} z_{j}\big),\quad
\ell^{(k)} = \ell^{(k-1)}\,e^{\,m^{(k-1)} - m^{(k)}} + \sum_{j \in J_k} e^{\,z_j - m^{(k)}},
$$

with $m^{(0)} = -\infty$, $\ell^{(0)} = 0$, and at the end $\operatorname{lse} = m + \log \ell$. The factor $\alpha = e^{m^{(k-1)} - m^{(k)}} \le 1$ re-expresses the old sum relative to the new max. The proof that this is exact is the one you checked in 08.4.

### 2.4 The difference between Liger Kernel and Cut Cross-Entropy

Section 1 said that Liger cuts the rows and Cut Cross-Entropy (CCE) cuts the columns. But Liger's GPU kernel also reads each row in column blocks, with the same online logsumexp as 2.3. So isn't it cutting by columns too?

Yes, but only in SRAM (the small, fast on-chip memory), after the full rows already exist in HBM (the large GPU memory).

**Liger: two separate steps per chunk of $n$ rows.**

1. **Matmul.** Compute $h W^\top$ for the chunk and write the full $(n, V)$ logits to HBM. Every column is there.
2. **Loss kernel.** Read those logits back into SRAM one column block at a time, keeping the running max and sum.

The column cut in step 2 saves SRAM: a whole row does not have to fit on the chip. It saves no HBM, because step 1 already wrote the full rows.

**CCE: the two steps merged into one.** Compute a small tile of logits from $h$ and $W$ inside SRAM, add it to the running max and sum, and drop it. The logits never reach HBM.

So "Liger cuts rows, CCE cuts columns" describes **how the logits are cut when they are created**. That is what sets the HBM memory. Inside SRAM, both work in column blocks.

**With numbers.** Take $N = 32{,}768$ rows, $V = 151{,}936$, fp32 (4 bytes), and Liger chunks of $n = 1{,}024$ rows:

- Liger: $1{,}024 \times 151{,}936 \times 4 = 622$ MB of logits in HBM at a time.
- CCE: no logits in HBM, only a few numbers per row. Each one costs $32{,}768 \times 4 = 131$ KB for all the rows.

**The price CCE pays: it computes the logits twice.** The gradient $p - \text{onehot}(y)$ needs the final $\operatorname{lse}$, because $p_{ij} = e^{z_{ij} - \operatorname{lse}_i}$. The final $\operatorname{lse}$ is known only after all the columns have been seen, and by then CCE has dropped the tiles. So its backward computes every tile again. Liger still has the chunk in HBM when $\operatorname{lse}$ is ready, so it gets the gradient right away and recomputes nothing.

| | Liger Kernel | Cut Cross-Entropy |
|---|---|---|
| logits created as | full rows, $n$ at a time | small tiles |
| logits in HBM | one $(n, V)$ chunk | none |
| column blocks in SRAM | yes, read back from HBM | yes, computed there |
| gradient computed | in the forward pass, from the chunk | in the backward pass, from recomputed tiles |
| logits computed | once | twice |

### 2.5 Entropy and log-probs, online

So far we used the logits to **train** (loss and gradient). RL and distillation trainers also use them to **score** text that already exists: they run the model over a sampled answer and ask, for every position, two questions. Neither needs a gradient, and neither should need the $(N, V)$ logits either.

**The two numbers.**

- **Log-prob of the token that is actually there**, $\log p_{iy_i}$. "How likely did the model think this token was?" RL needs it for the importance ratio $p_{\text{new}}/p_{\text{old}} = e^{\log p_{\text{new}} - \log p_{\text{old}}}$ (PPO, GRPO) and for the KL penalty against a reference model; distillation needs it to compare teacher and student.
- **Entropy of the whole distribution**, $H_i = -\sum_j p_{ij} \log p_{ij}$. "How unsure was the model at this position?" $H = 0$ means all probability is on one token; $H = \log V$ means probability is spread evenly over all $V$ tokens. Trainers log it to spot collapse (entropy falling to 0 means the policy has stopped exploring) and some add it as a bonus to the reward.

**Step 1: the log-prob is free.** From 2.2, $p_{ij} = e^{z_{ij} - \operatorname{lse}_i}$. Take the log of both sides:

$$
\log p_{iy_i} = z_{iy_i} - \operatorname{lse}_i.
$$

Both pieces are things we already compute for the loss: the target logit (one dot product $h_i \cdot w_{y_i}$) and $\operatorname{lse}_i$ (the online pass of 2.3). In fact it is just the row's loss with the sign flipped: $\log p_{iy_i} = -\ell_i$.

**Step 2: rewrite the entropy so it needs only one new sum.** The entropy has a $\log p_{ij}$ for **every** token $j$, not only the target, so it looks like it needs the whole row. Replace each $\log p_{ij}$ by $z_{ij} - \operatorname{lse}_i$ (same identity as step 1) and split the sum:

$$
H_i = -\sum_j p_{ij}\,(z_{ij} - \operatorname{lse}_i)
= \operatorname{lse}_i \underbrace{\sum_j p_{ij}}_{=\,1} - \sum_j p_{ij}\, z_{ij}
= \operatorname{lse}_i - \sum_j p_{ij}\, z_{ij}.
$$

The last sum is the **average logit**, weighted by the model's own probabilities. So entropy = log-normalizer minus average logit. We already have $\operatorname{lse}_i$; the only new thing to accumulate is $\sum_j p_{ij} z_{ij}$.

**Step 3: accumulate the average logit tile by tile.** We cannot compute $p_{ij}$ inside the online loop, because $p$ needs the final $\operatorname{lse}$ and the loop has not finished yet. So split $p$ into the part we have during the loop and the part we only have at the end. During the loop we keep the running max $m$ and running sum $\ell = \sum_j e^{z_j - m}$. At the end, $p_j = e^{z_j - m} / \ell$ (same identity as 2.2, with $\operatorname{lse} = m + \log \ell$). Therefore

$$
\sum_j p_j\, z_j = \frac{1}{\ell}\sum_j e^{z_j - m}\, z_j = \frac{s}{\ell},
\qquad s = \sum_j e^{z_j - m}\, z_j .
$$

$s$ is just $\ell$ with each term multiplied by its own logit. It updates exactly like $\ell$: when a new tile raises the max from $m^{(k-1)}$ to $m^{(k)}$, every old term $e^{z - m^{(k-1)}}$ must become $e^{z - m^{(k)}}$, which is multiplying it by $\alpha = e^{m^{(k-1)} - m^{(k)}}$. The extra factor $z$ in each term of $s$ does not change, so the whole old $s$ is multiplied by the same $\alpha$:

$$
s^{(k)} = s^{(k-1)}\,\alpha + \sum_{j \in J_k} e^{\,z_j - m^{(k)}}\, z_j,
\qquad s^{(0)} = 0.
$$

At the end:

$$
\log p_{iy_i} = z_{iy_i} - \operatorname{lse}_i,
\qquad
H_i = \operatorname{lse}_i - \frac{s_i}{\ell_i}.
$$

**Tiny example** (the same numbers as section 3): $z = [1,\ 2,\ 3,\ -1]$, target $y = 1$, two tiles of width 2.

- Tile 1, $z = [1, 2]$: $m = 2$. $\ell = e^{-1} + e^{0} = 1.367879$. $s = e^{-1}\cdot 1 + e^{0}\cdot 2 = 0.367879 + 2 = 2.367879$.
- Tile 2, $z = [3, -1]$: the max rises to $m = 3$, so $\alpha = e^{2-3} = 0.367879$. $\ell = 1.367879 \cdot 0.367879 + e^{0} + e^{-4} = 1.521530$. $s = 2.367879 \cdot 0.367879 + e^{0}\cdot 3 + e^{-4}\cdot(-1) = 0.871093 + 3 - 0.018316 = 3.852777$.
- End: $\operatorname{lse} = 3 + \log 1.521530 = 3.419717$. Average logit $s/\ell = 3.852777 / 1.521530 = 2.532174$.
- Log-prob: $z_y - \operatorname{lse} = 2 - 3.419717 = -1.419717$, so $p_y = e^{-1.419717} = 0.2418$.
- Entropy: $H = 3.419717 - 2.532174 = 0.887543$ nats. For comparison, a uniform distribution over 4 tokens has $\log 4 = 1.386$ nats, so this model is fairly sure but not certain (most mass on token 2).

**Result.** Per row we keep three running numbers ($m$, $\ell$, $s$) plus one dot product for the target logit. That is all it takes to get both the log-prob and the entropy, and the $(N, V)$ logits never exist. RL trainers usually divide the logits by the sampling temperature first (the same temperature the answer was sampled with); the code does that before the loop, and nothing else changes.

## 3. Numerical example by hand

One position ($B = 1$, $T = 1$, so $N = 1$), $C = 2$, $V = 4$, two vocabulary tiles of width $B_v = 2$. The target token is $y = 1$ (0-indexed): the correct next token is vocabulary entry 1, whose LM-head row is $w_1 = [0, 1]$.

$$
h = [1,\ 2],\quad
W = \begin{bmatrix} 1 & 0\\ 0 & 1\\ 1 & 1\\ -1 & 0 \end{bmatrix},\quad y = 1.
$$

Logits $z_j = h \cdot w_j$: $z = [1,\ 2,\ 3,\ -1]$.

**Naive.** $\operatorname{lse} = \log(e^1 + e^2 + e^3 + e^{-1}) = \log(2.71828 + 7.38906 + 20.08554 + 0.36788) = \log 30.56076 = 3.419717$. Loss $= 3.419717 - z_1 = 3.419717 - 2 = 1.419717$.

**Online, tile 1** ($z = [1, 2]$): $m = 2$, $\ell = e^{1-2} + e^{0} = 0.367879 + 1 = 1.367879$.

**Online, tile 2** ($z = [3, -1]$): the max rises to $m = 3$, so $\alpha = e^{2-3} = 0.367879$ and

$$\ell = 1.367879 \times 0.367879 + e^{0} + e^{-4} = 0.503215 + 1 + 0.018316 = 1.521530.$$

$\operatorname{lse} = 3 + \log 1.521530 = 3 + 0.419717 = 3.419717$. Same as naive. The target logit needs no tile at all: $z_y = h\cdot w_1 = 1\cdot 0 + 2 \cdot 1 = 2$.

**Gradient.** $p_j = e^{z_j - 3.419717}$: $p = [0.088947,\ 0.241783,\ 0.657233,\ 0.012038]$ (sums to 1). Subtract one at $y = 1$:

$$g = p - \text{onehot}(1) = [0.088947,\ -0.758217,\ 0.657233,\ 0.012038].$$

$\partial\ell/\partial h = g\,W = 0.088947\,[1,0] - 0.758217\,[0,1] + 0.657233\,[1,1] + 0.012038\,[-1,0] = [0.734142,\ -0.100984]$.

$\partial\ell/\partial W = g^\top h$: row $j$ is $g_j \cdot [1, 2]$, e.g. row 1 is $[-0.758217,\ -1.516435]$. In the vocabulary-tiled backward, tile 1 produces rows 0–1 of this and tile 2 rows 2–3. Each tile only needs its own logits and the scalar $3.419717$.

**Entropy.** $s$ accumulates $e^{z - m} z$ in the same two steps; at the end $s/\ell = \sum_j p_j z_j = 0.088947 + 0.483566 + 1.971699 - 0.012038 = 2.532174$, so $H = 3.419717 - 2.532174 = 0.887543$ nats. The test `test_hand_worked_example` checks every number above.

## 4. Tensor shapes, dtype, device

| tensor | shape | dtype | notes |
|---|---|---|---|
| `h` (hidden states, flattened) | $(N, C)$ | bf16 or fp32 | $N = B\cdot T$; output of `ln_f` |
| `weight` (LM head) | $(V, C)$ | same as `h` | tied to `wte` in GPT-2 |
| `targets` | $(N,)$ | int64 | `-100` (or `-1` in our GPT) = ignored |
| naive logits | $(N, V)$ | fp32 for the loss | the tensor we want to avoid |
| one row chunk of logits | $(n, V)$ | fp32 | chunked path; $n$ = `chunk_size` |
| one vocabulary tile | $(N, B_v)$ | fp32 | vocabulary-tiled path; a GPU kernel also tiles $N$ |
| `lse`, `m`, `l`, `s` | $(N,)$ | fp32 | the only per-row state kept |
| `grad_h`, `grad_w` | $(N,C)$, $(V,C)$ | as inputs | same size as the inputs, never $(N,V)$ |

Accumulate in fp32 even when `h` and `weight` are bf16: the logsumexp of 150k terms and the sum of $G^\top H$ over thousands of rows lose precision in bf16. Our code uses fp32 accumulators (fp64 if you pass fp64, which the tests do). Device: everything stays on the device of `h`; in our code that is the CPU.

## 5. From-scratch PyTorch

The full file is [`llmre.training.fused_ce`](../../code/src/llmre/training/fused_ce.py). Three functions matter.

**Chunk over positions, gradients in forward.** A custom `torch.autograd.Function` whose forward loops over row chunks, computes the loss *and* the gradients, and saves only `grad_h` and `grad_w`:

```python
# ---- setup, once for all chunks ----
W = weight.float()                          # (V, C) LM head, fp32 accumulation
is_real = targets != ignore_index           # (N,) False for padding positions
num_real = max(int(is_real.sum()), 1)       # loss is the mean over ALL real tokens, not per chunk
tgt = torch.where(is_real, targets, 0)      # (N,) padding -> index 0 so indexing never fails

total_loss = 0.0
grad_h = torch.zeros(N, C)                  # dL/dh, filled one chunk of rows at a time
grad_w = torch.zeros(V, C)                  # dL/dW, summed over chunks

# ---- one chunk of n = chunk_size rows at a time ----
for start in range(0, N, chunk_size):
    end = min(start + chunk_size, N)        # last chunk may be shorter
    h_c = h[start:end].float()              # (n, C)   hidden states of this chunk
    t_c = tgt[start:end]                    # (n,)     their target ids
    mask = is_real[start:end].float()       # (n,)     1 = real token, 0 = padding
    rows = torch.arange(end - start)        # (n,)     0..n-1, pairs each row with its target

    # forward: loss of this chunk
    logits = h_c @ W.t()                    # (n, V)   the only big tensor, one chunk of it
    lse = torch.logsumexp(logits, dim=-1)   # (n,)     log of the softmax denominator
    target_logit = logits[rows, t_c]        # (n,)     z_y for each row
    total_loss += ((lse - target_logit) * mask).sum()

    # gradient, right now, while logits are still in memory
    g = torch.exp(logits - lse[:, None])    # (n, V)   softmax probabilities p
    g[rows, t_c] -= 1.0                     # (n, V)   p - onehot(y)
    g *= (mask / num_real)[:, None]         # zero the padding rows, divide by the GLOBAL count
    grad_h[start:end] = g @ W               # (n, V) @ (V, C) -> (n, C)
    grad_w += g.t() @ h_c                   # (V, n) @ (n, C) -> (V, C)
    # logits and g are freed here; the next chunk reuses the memory

loss = total_loss / num_real
```

The real file does the same thing with shorter names (`acc` for the accumulation dtype, `v` for `mask`, `n_valid` for `num_real`).

`backward` only multiplies the saved gradients by the upstream scalar `grad_out`. This works because the loss is the last operation. Computing the gradient early costs nothing extra: backward would have needed the same softmax anyway.

**Tile over the vocabulary, recompute in backward.** The forward pass keeps only `lse`:

```python
m = torch.full((N,), float("-inf")); l = torch.zeros(N)
for j in range(0, V, block_v):
    z = h32 @ weight[j:j + block_v].t()       # (N, Bv) one tile
    m_new = torch.maximum(m, z.max(dim=-1).values)
    l = l * torch.exp(m - m_new) + torch.exp(z - m_new[:, None]).sum(dim=-1)
    m = m_new
lse = m + torch.log(l)
z_y = (h32 * weight[targets]).sum(dim=-1)     # target logit: one dot product per row
```

Its backward loops over the same tiles, recomputes `z`, forms `exp(z - lse) - onehot` restricted to the tile, and accumulates `grad_h += g @ w_t` and writes `grad_w[tile] = g.t() @ h`. That is the FlashAttention bargain again: one extra matmul instead of storing a huge intermediate.

**Scoring.** `fused_logprobs_and_entropy(h, weight, targets, block_v, temperature)` runs the online loop with the extra running sum `s` of section 2.5 and returns per-token `(logprobs, entropy)` under `torch.no_grad()`.

### Run it

```python
import torch, time
from llmre.training.fused_ce import (naive_linear_cross_entropy,
    chunked_linear_cross_entropy, vocab_tiled_linear_cross_entropy, logits_bytes)

torch.manual_seed(0)
N, C, V = 2048, 256, 32000
h = torch.randn(N, C, requires_grad=True)
w = (torch.randn(V, C) * 0.05).requires_grad_(True)
t = torch.randint(0, V, (N,))
for name, fn, kw in [("naive", naive_linear_cross_entropy, {}),
                     ("chunked", chunked_linear_cross_entropy, {"chunk_size": 256}),
                     ("vocab-tiled", vocab_tiled_linear_cross_entropy, {"block_v": 4096})]:
    h.grad = w.grad = None
    t0 = time.perf_counter(); loss = fn(h, w, t, **kw); loss.backward()
    print(name, round(loss.item(), 5), f"{time.perf_counter() - t0:.2f}s", h.grad.norm().item())
print("logits MB:", logits_bytes(N, V) / 1e6, "chunk MB:", logits_bytes(256, V) / 1e6,
      "tile MB:", logits_bytes(N, 4096) / 1e6)
```

Run it from `code/` with `PYTHONPATH=src`. **Expected observations:** all three print the same loss (about 10.686, close to $\log 32000 = 10.37$ plus noise from the random weights) and the same gradient norm. The largest intermediate drops from 262 MB (full logits) to 33 MB (one 256-row chunk, or one 4096-wide tile). On a CPU the timings are of the same order (around a second each) and their order varies by machine. The point of this code is which tensors exist, not speed.

## 6. What production kernels do, and the cost

**Liger Kernel** (LinkedIn; Hsu et al. 2024, [arXiv 2410.10989](https://arxiv.org/abs/2410.10989)) ships `LigerFusedLinearCrossEntropyLoss`, a Triton implementation of the row-chunked scheme of section 5: chunk-by-chunk computation with the gradient computed in the forward pass. Its README reports up to 80% memory reduction for the fused-linear kernels, and the paper reports about 60% lower memory and 20% higher throughput for its kernel set overall against Hugging Face baselines **(publicly documented, authors' measurements)**. Its README lists integrations with the Hugging Face Trainer, TRL's `SFTTrainer`, Axolotl, LLaMA-Factory and others **(publicly documented)**.

**Cut Cross-Entropy** (Apple; Wijmans et al., ICLR 2025 oral, [arXiv 2411.09009](https://arxiv.org/abs/2411.09009)) implements the vocabulary-tiled scheme: it computes only the target logit and evaluates the logsumexp on the fly in SRAM, never writing logits to global memory. It also skips gradient entries too small to matter at the working precision. For Gemma 2 2B the paper reports loss-computation memory falling from about 24 GB to about 1 MB, and classifier-head training memory from 28 GB to 1 GB, without slowing training or hurting convergence **(publicly documented, authors' measurements)**.

**TRL v1.15.0** (Hugging Face, released 2026-10-08, [release notes](https://github.com/huggingface/trl/releases/tag/v1.15.0)) added a fused LM head to its SFT, DPO, KTO, GRPO, RLOO and Distillation trainers: "a Triton kernel projects the hidden states through the LM head in tiles and reduces to per-token log-probs and entropy directly, so the `[batch, seq, vocab]` logits tensor is never built". It is on by default. On gemma-3-1b (262k vocabulary, one 79 GiB GPU, bf16, batch size 1), the notes report maximum trainable sequence length rising 5.8× for DPO, 6.9× for KTO, 4.0× for GRPO scoring and 4.3× for RLOO scoring compared with v1.14.2, and peak memory at 8,192 tokens dropping 52–82%. SFT's existing default `chunked_nll` loss was already memory-efficient and unchanged **(publicly documented, maintainer measurements; the notes say multi-GPU and real generation were not measured)**. This is section 2.5's scoring path, in production.

### Cost

FLOPs: the LM-head matmul costs $2NCV$ in forward and $4NCV$ in backward (two matmuls, for $\partial H$ and $\partial W$), whichever scheme you use. Then:

| scheme | extra peak memory (beyond inputs and grads) | extra FLOPs | HBM traffic on a GPU |
|---|---|---|---|
| naive (06.1) | $(N, V)$ logits + $(N, V)$ saved softmax/grad, fp32 | none | writes and reads $N V$ floats several times |
| row-chunked (Liger) | one $(n, V)$ chunk | none (backward work moved into forward) | $nV$ per chunk, written and read once |
| vocabulary-tiled (CCE) | $O(N)$ statistics; tiles live in SRAM | +$2NCV$ (recompute in backward) | almost none for logits |

Worked numbers for $N = 32{,}768$, $V = 151{,}936$, fp32: naive logits are 19.9 GB. A 1,024-row chunk is $1024 \times 151{,}936 \times 4 = 622$ MB. The $(N,)$ statistics are $32{,}768 \times 4 = 131$ KB each. The softmax and logsumexp are memory-bound ([08.2](lessons/module-08/lesson-02.md)): at a few FLOPs per element they are limited by bytes moved, so avoiding the round trip of $NV$ floats through HBM is also why these kernels are usually *faster*, not only smaller.

**Side effects to know.** The row-chunked scheme computes $\partial W$ in forward, so it must know the loss is final. Anything applied to the loss later (a weight, a second loss term on the same logits) must be folded into the kernel. Logit soft-capping (Gemma 2), z-loss, label smoothing and temperature all change $g_{ij}$, so the kernel has to implement them explicitly. TRL's notes say its fused head forces Liger's `fused_linear_cross_entropy` off, because both try to own the same LM-head computation.

## 7. Side by side, and when to keep the original

| | naive `lm_head` + `F.cross_entropy` (06.1) | row-chunked | vocabulary-tiled |
|---|---|---|---|
| result | exact | exact (same up to rounding order) | exact (same up to rounding order) |
| needs a custom backward | no (autograd) | yes (grads in forward) | yes (recompute) |
| full logits available | yes | per chunk only | never |
| good when | small $V$, short $T$, debugging, generation | simple, robust default | largest $V$ and $N$, minimal memory |

**Keep the original** when all $N$ rows of logits must be in memory at once, when you want autograd to handle any loss you write on the logits, or when the logits are small anyway (our GPT-2 runs in Modules 6–7). It is also the reference every fused kernel is tested against, as `test_fused_ce.py` does here.

**Needing the logits is not by itself a reason to keep the original.** Row-chunking builds full rows, so anything that looks at one row at a time still works: take what you need from the chunk, then free it.

- **Top-$k$ and top-$p$:** apply them to each row of the chunk and keep only the result.
- **A teacher's top-$k$ logits for offline distillation** ([17.4](lessons/module-17/lesson-04.md)): keep $k$ numbers per row instead of $V$.
- **Logging the full distribution:** write each chunk to disk before freeing it.
- **Generation/inference:** chunking is made for training, where every position needs logits. It also works for generation/inference, but it is rarely needed there: you only need the last position of each sequence, so the logits are $(B, V)$, not $(B \cdot T, V)$. With $B = 8$ and $V = 151{,}936$ in fp32 that is about 5 MB.

Liger's ready-made loss returns the loss, not the logits, so for these you write the chunk loop yourself.

The vocabulary-tiled scheme is the one that struggles here, because it never has a full row. Top-$k$ still works: keep the best $k$ so far and update them with each tile. Top-$p$ is harder: it needs the row's tokens sorted by probability, and the probabilities need the final $\operatorname{lse}$.

## Exercise: add z-loss to the vocabulary-tiled path

PaLM's auxiliary **z-loss** adds $\lambda\,\operatorname{lse}_i^2$ per valid row (with $\lambda \approx 10^{-4}$) to keep the log-normalizer near zero. Extend `_VocabTiledLinearCE` with a `z_loss` coefficient. Forward is easy. Derive the change to $g_{ij}$, implement it in backward, and test against `F.cross_entropy(h @ W.T, y) + lam * (torch.logsumexp(h @ W.T, -1)**2).mean()` (no ignored rows).

<details><summary>Hint</summary>

The forward only needs `lse`, which you already have. For backward, differentiate $\lambda\,\operatorname{lse}_i^2$ with respect to $z_{ij}$ using the chain rule and section 2.2's $\partial \operatorname{lse}_i / \partial z_{ij}$.

</details>

<details><summary>Stronger hint</summary>

$\partial(\lambda\,\operatorname{lse}_i^2)/\partial z_{ij} = 2\lambda\,\operatorname{lse}_i\,p_{ij}$. So the per-row factor in front of $p_{ij}$ changes from $1$ to $1 + 2\lambda\,\operatorname{lse}_i$, and the onehot term is unchanged. You need `lse` in backward, and it is already saved.

</details>

<details><summary>Solution</summary>

Forward: `loss = (((lse - z_y) + lam * lse**2) * valid).sum() / n_valid`. Backward, inside the tile loop, replace `g = torch.exp(z - lse[:, None])` with `g = torch.exp(z - lse[:, None]) * (1 + 2 * lam * lse)[:, None]`, then subtract the onehot and scale exactly as before. The $(N,)$ factor `1 + 2*lam*lse` is computed once outside the loop. Check: with `lam=0` you recover the original path.

</details>

## Debugging exercise

A colleague's chunked loss matches `F.cross_entropy` on unmasked data but is wrong on SFT batches where prompts are masked with `-100`:

```python
# h: (N, d)  final hidden states, one row per token. The transformer already ran
#            over the full sequence, so every row has seen its whole context.
# W: (V, d)  LM-head weight (V = vocabulary size)
# y: (N,)    target token ids; prompt positions are -100 (not scored)
# chunk_size: rows per chunk; we never build the full (N, V) logits at once

num_chunks = math.ceil(N / chunk_size)
total = 0.0
for start in range(0, N, chunk_size):
    end = start + chunk_size
    logits_chunk = h[start:end] @ W.t()          # (chunk_size, V)
    labels_chunk = y[start:end]                  # (chunk_size,)
    # Default reduction="mean": divides by the number of NON -100 labels
    # in THIS chunk only.
    chunk_mean = F.cross_entropy(logits_chunk, labels_chunk, ignore_index=-100)
    total = total + chunk_mean
# Average the per-chunk means.
loss = total / num_chunks
```

What is wrong, and when does it happen to give the right answer?

<details><summary>Answer</summary>

Each chunk is averaged over *its own* valid count, then chunks are averaged with equal weight. That is the mean of means, which equals the global mean only when every chunk has the same number of valid tokens. With prompt masking, a chunk that is mostly prompt has few valid tokens, and each of them is over-weighted. A chunk that is all prompt returns NaN (0/0) and poisons the loss. Fix: sum per-row losses (`reduction="sum"`) and divide once by the global valid count, as `chunked_linear_cross_entropy` does (`g *= (v / n_valid)`). This is the same "normalize by what?" question as gradient accumulation ([07.2](lessons/module-07/lesson-02.md)).

The fixed loop. Two changes: each chunk returns the **sum** of its token losses instead of their mean, and the division happens **once**, by the number of scored tokens in the whole batch.

```python
# Count the scored (non -100) tokens in the WHOLE batch, once, before the loop.
n_valid = (y != -100).sum().clamp_min(1)          # scalar; clamp avoids 0/0 if all masked

total = 0.0
for start in range(0, N, chunk_size):
    end = start + chunk_size
    logits_chunk = h[start:end] @ W.t()          # (chunk_size, V)
    labels_chunk = y[start:end]                  # (chunk_size,)
    # reduction="sum": add up the losses of the scored tokens in this chunk.
    # -100 rows add exactly 0, so an all-prompt chunk adds 0 (not NaN).
    chunk_sum = F.cross_entropy(logits_chunk, labels_chunk,
                                ignore_index=-100, reduction="sum")
    total = total + chunk_sum
# One division by the global count: every scored token has weight 1 / n_valid,
# no matter which chunk it landed in.
loss = total / n_valid
```

Tiny check. Labels `[-100, -100, -100, 5 | 3, 7, 2, 9]` with `chunk_size = 4`, and say every scored token has loss 1.0. Chunk 1 has one scored token, chunk 2 has four.

- Buggy: chunk means are 1.0 and 1.0, so the loss is $(1.0 + 1.0)/2 = 1.0$. That looks right only because all losses are equal. Make the lone token in chunk 1 cost 3.0 instead and you get $(3.0 + 1.0)/2 = 2.0$, while the true mean over 5 tokens is $(3 + 4)/5 = 1.4$. The single token in the prompt-heavy chunk got half the total weight.
- Fixed: sums are 3.0 and 4.0, so the loss is $(3.0 + 4.0)/5 = 1.4$, the same as `F.cross_entropy` on the full unchunked logits.

</details>

## Common mistakes

- **Per-chunk mean instead of global mean** (above).
- **Forgetting to accumulate $\partial W$ across chunks.** Each chunk adds $G_{\text{chunk}}^\top H_{\text{chunk}}$; overwriting instead of adding keeps only the last chunk's gradient.
- **Weight tying.** With tied embeddings the LM-head gradient must be *added* to the embedding gradient. A custom `Function` that returns `grad_w` for the `lm_head.weight` parameter gets this right through autograd. Code that writes `.grad` by hand can silently overwrite the embedding's gradient.
- **bf16 accumulation.** Summing $e^{z-m}$ over 150k vocabulary entries, or $G^\top H$ over thousands of rows, in bf16 loses digits. Accumulate in fp32.
- **Ignoring the upstream gradient.** If the loss is multiplied (loss scaling, gradient accumulation by `loss / k`), the precomputed gradients must be multiplied by `grad_out`. The test uses `2.5 * loss` to catch this.
- **Silently dropping a loss modifier.** Temperature, soft-capping, z-loss and label smoothing must be inside the kernel. A trainer that applies them to logits that no longer exist will either error out or quietly skip them.

## What to read / what to skip

- **Cut Cross-Entropy** ([arXiv 2411.09009](https://arxiv.org/abs/2411.09009)): read the method section on computing the loss as an indexed matmul plus a blockwise logsumexp, and the memory table. Skim the gradient-filtering and vocabulary-sorting details unless you write kernels.
- **Liger Kernel** ([arXiv 2410.10989](https://arxiv.org/abs/2410.10989)): read the fused linear cross-entropy section (chunking, gradient in forward); skip the per-kernel benchmarks for RMSNorm, RoPE and SwiGLU.
- **TRL v1.15.0 release notes** ([GitHub](https://github.com/huggingface/trl/releases/tag/v1.15.0)): read the fused LM head section and its measurement table, including what was not measured.

## Code this after reading

Make `fused_logprobs_and_entropy` differentiable with respect to `h` and `weight` for the log-prob output, which is what a GRPO loss needs ([16.1](lessons/module-16/lesson-01.md)). The gradient of $\log p_{iy_i}$ is $-(p_{ij} - \mathbb{1}[j = y_i])$, the negative of the cross-entropy gradient, times the upstream per-token gradient. Test it against `torch.log_softmax(h @ W.T, -1).gather(...)` with `torch.autograd.grad`.

## Research connection

<div class="callout paper"><p><strong>Cut Your Losses in Large-Vocabulary Language Models</strong> (Cut Cross-Entropy) — Wijmans, Huval, Hertzberg, Koltun, Krähenbühl, ICLR 2025, <a href="https://arxiv.org/abs/2411.09009">arXiv 2411.09009</a>. The vocabulary-tiled scheme of this lesson, implemented as an SRAM-resident kernel. <strong>Liger Kernel: Efficient Triton Kernels for LLM Training</strong> — Hsu et al. 2024, <a href="https://arxiv.org/abs/2410.10989">arXiv 2410.10989</a>. The row-chunked scheme, with gradients computed in the forward pass. Production default: <a href="https://github.com/huggingface/trl/releases/tag/v1.15.0">TRL v1.15.0 release notes</a> (fused LM head producing per-token log-probs and entropy across six trainers). Background: FlashAttention (paper #7, <a href="#/papers/index">paper index</a>) for the online-softmax recurrence reused here.</p></div>

**Documented vs inferred.** *Publicly documented:* the CCE and Liger methods and their reported savings (authors' measurements); Liger's listed framework integrations; TRL v1.15.0's fused LM head, its default status and its reported numbers (maintainer measurements). *Reasonable industry practice:* fp32 accumulation inside these kernels; never materializing logits in long-context or large-vocabulary training. *Inference:* that a given closed lab uses one specific scheme. Labs rarely say, and the schemes give the same numbers.

## Check yourself

<details><summary>Why can the row-chunked scheme compute $\partial\mathcal L/\partial W$ during the forward pass?</summary>

Because $g_{ij} = (p_{ij} - \mathbb 1[j=y_i])/|\mathcal V|$ depends only on that row's logits and the global valid count, both available as soon as the chunk's logits exist. $\partial W = G^\top H$ is a sum over rows, so each chunk's contribution can be added right away. The only assumption is that the loss is not transformed afterwards except by a scalar, which `grad_out` handles.

</details>

<details><summary>The vocabulary-tiled backward recomputes every logit tile. Why is that a good trade?</summary>

The recompute costs one extra $2NCV$ matmul, which is compute-bound and fast on tensor cores. Storing the logits would cost $NV$ floats of memory plus HBM round trips for a memory-bound softmax. Trading cheap FLOPs for scarce bytes is 08.2's roofline argument and FlashAttention's choice (08.4).

</details>

<details><summary>How do you get the target logit without computing all $V$ logits?</summary>

$z_{iy_i} = h_i \cdot w_{y_i}$: gather row $y_i$ of $W$ and take one $C$-dimensional dot product per position, i.e. $O(NC)$ work instead of $O(NCV)$.

</details>

<details><summary>Write the three running quantities needed for per-token entropy and say how each is updated when the max rises.</summary>

$m$ (running max), $\ell = \sum e^{z - m}$ and $s = \sum e^{z-m} z$. When the max rises from $m_{\text{old}}$ to $m_{\text{new}}$, both $\ell$ and $s$ are multiplied by $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ before the new tile's terms are added; $m$ becomes $m_{\text{new}}$. At the end $\operatorname{lse} = m + \log\ell$ and $H = \operatorname{lse} - s/\ell$.

</details>

<details><summary>For $N = 32{,}768$ tokens and $V = 151{,}936$, how big are the fp32 logits, and how big is a 1,024-row chunk?</summary>

$32{,}768 \times 151{,}936 \times 4 \approx 19.9$ GB; $1{,}024 \times 151{,}936 \times 4 \approx 622$ MB, a 32× reduction. Vocabulary tiling keeps $O(N)$ statistics, about 131 KB per statistic.

</details>

<details><summary>Name a situation where you should not use a fused cross-entropy.</summary>

When you want autograd to handle a custom loss on the logits, when all the rows must be in memory at once, or when you are debugging a loss. Also when the logits are small enough to be cheap (a small model, or generation, which needs only the last position), where the plain version is simpler and is the reference implementation. Needing top-$k$ or top-$p$ is not enough of a reason: a row-chunked loop has full rows, so you can take them chunk by chunk. You just write that loop yourself, because the fused loss returns only the loss.

</details>

## Next

You now have both halves of the "never materialize the big intermediate" pattern: FlashAttention for the $T \times T$ scores (08.4) and fused cross-entropy for the $N \times V$ logits (this lesson). The same bytes-versus-FLOPs reasoning now moves from training to serving.

Continue to [08.6 · Inference serving: KV cache, prefill vs decode, batching and paging](lessons/module-08/lesson-06.md).
