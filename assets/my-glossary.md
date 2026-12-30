# My glossary

Basic definitions in my own words.

**Data parallelism** — run the same loop on W GPUs at once, each on a different slice of the data, then reduce the data back.

**Ring-reduce** — a reduce method aimed at saving traffic.

**Fusion** — merging sequential operations (like add bias → GELU → dropout) into one GPU kernel, e.g. with `torch.compile`, so the intermediate results stay in the GPU chip's fast on-chip memory instead of being written to GPU memory (HBM) and read back between every step.

**FlashAttention** — breaking the attention operations (Q·Kᵀ, softmax, × V) into smaller tiles so fusion can be applied to them (they are too big for regular fusion).

**Grouped-query attention** — several query heads share one key/value head, so the KV cache gets much smaller with almost no loss in quality.

**Warmup** — start training with a tiny learning rate and ramp it up over the first steps, so early random updates don't blow the model up.

**Weight decay** — shrink every weight a little toward zero at each step, so weights don't grow huge and the model generalizes better.

**Gradient clipping** — if the whole gradient's norm is above a limit, scale it down to that limit, so one bad batch can't make a giant update.

**Gradient accumulation** — run several micro-batches, adding up their gradients, before one optimizer step, to get a big effective batch on limited memory. Accumulation combines work done over time on each worker. Data parallelism combines work done across workers. In both cases, `optimizer.step()` runs only after the intended combined gradient is ready.

**ZeRO-1** — in data parallelism, split the optimizer state (like Adam's moments) across the W GPUs instead of copying it to each one, so each GPU stores and updates only its own 1/W slice and then shares the updated weights with the others.

**ZeRO-2** — ZeRO-1 plus splitting the gradients too: each GPU keeps only the gradient slice for the 1/W of the weights it updates, using reduce-scatter instead of all-reduce, so gradient memory also drops by W.

**ZeRO-3** — ZeRO-2 plus splitting the weights themselves: each GPU stores only 1/W of the model and gathers each layer's full weights just in time for its forward and backward pass, then frees them, so every kind of model memory drops by W at the cost of more communication.

**Tensor parallelism (the column-then-row split)** — split each big layer's weight matrices across GPUs: the first matrix of an MLP or attention block is split by columns, so each GPU computes its own slice of the hidden activations with no communication, and the second matrix is split by rows, so each GPU produces a partial output and one all-reduce sums them, giving one all-reduce per block in the forward pass instead of one per matrix.

**Context parallelism** — split the whole layer by token. Everything but attention is local; attention passes K/V chunks around a ring and merges partial results with online softmax, overlapping the transfer with compute.

## The last layer: softmax and loss

**The short answer.** Cross-entropy, negative log-probability, and $\operatorname{lse} - z_y$ are three names for the same number: the loss of one position. Average it over the positions and you get *the loss*. Take $e$ to the power of the loss and you get perplexity.

$$
\text{logits } z \;\xrightarrow{\text{softmax}}\; p \;\xrightarrow{\text{pick the correct token } y}\; p_y \;\xrightarrow{-\log}\; \text{loss of one position} \;\xrightarrow{\text{mean}}\; \mathcal{L} \;\xrightarrow{\exp}\; \text{perplexity}
$$

**Letters.** Here $p$ is the model's probabilities, $y$ is the correct token, and $\log$ is the natural log. The lessons are not consistent: [1.3](lessons/module-01/lesson-03.md), [1.4](lessons/module-01/lesson-04.md) and [13.1](lessons/module-13/lesson-01.md) call the model's probabilities $q$. In 1.3, $p$ is the *truth*.

### Which name is which

The example is $z = [2, 1, 0]$ with correct token 0. The last two rows average the four positions of [1.4, section 5.1](lessons/module-01/lesson-04.md), whose losses are 0.4076, 1.0986, 0.4076 and 2.4076.

| Name | Formula | What it is | Example |
|---|---|---|---|
| Logits | $z$ | Raw scores, any numbers | $[2, 1, 0]$ |
| Softmax | $p_i = e^{z_i} / \sum_j e^{z_j}$ | Probabilities, sum to 1 | $[0.6652, 0.2447, 0.0900]$ |
| Log-probability | $\log p_y = z_y - \operatorname{lse}$ | Always 0 or below, closer to 0 is better | $-0.4076$ |
| Negative log-probability (NLL) | $-\log p_y$ | The same number with the sign flipped | $0.4076$ |
| Cross-entropy, one position | $-\sum_i \text{truth}_i \log p_i$ | Equals the NLL, because the truth is 1 for the correct token and 0 for the rest | $0.4076$ |
| Mean cross-entropy = mean NLL = *the loss* | $\mathcal{L} = \frac{1}{N} \sum_i -\log p_{y_i}$ | Average over the $N$ positions that count | $1.0804$ |
| Perplexity | $e^{\mathcal{L}}$ | "As unsure as choosing between this many equal tokens" | $2.946$ |

- **When people just say "cross-entropy"** they nearly always mean the mean. `F.cross_entropy` returns the mean unless you pass `reduction="sum"` or `"none"`.
- **When cross-entropy is not the NLL:** only when the truth is not a single token. In distillation the target is the teacher's whole distribution, so all the terms of the sum stay ([17.4](lessons/module-17/lesson-04.md)).
- **Two anchors:** a perfect model has loss 0 and perplexity 1. A model that knows nothing has loss $\log V$ and perplexity $V$. For GPT-2 that is 10.82 and 50257, which is what you should see at step 0.

### Which one to use when

| Situation | What you compute | Gradient? | Lesson |
|---|---|---|---|
| Pretraining | Mean cross-entropy over all positions | Yes | [7.1](lessons/module-07/lesson-01.md) |
| SFT | Mean cross-entropy over the answer tokens only (prompt labels are $-100$) | Yes | [14.2](lessons/module-14/lesson-02.md) |
| Validation | Same mean cross-entropy, on text the model never trained on | No | [13.1](lessons/module-13/lesson-01.md) |
| Reporting that result | Perplexity, $e^{\mathcal{L}}$ | No | [13.3](lessons/module-13/lesson-03.md) |
| Multiple-choice benchmark | Mean log-probability of each option's tokens, highest wins | No | [13.1](lessons/module-13/lesson-01.md) |
| Generating text | Softmax of the last position only, then sample. There is no correct token, so there is no loss | No | [6.3](lessons/module-06/lesson-03.md) |
| DPO | **Sum** (not mean) of the answer's log-probabilities, inside the DPO loss | Yes | [15.3](lessons/module-15/lesson-03.md) |
| PPO / GRPO | Log-probability of each sampled token, for the ratio $e^{\log p_{\text{new}} - \log p_{\text{old}}}$ | Yes, through $p_{\text{new}}$ only | [16.1](lessons/module-16/lesson-01.md) |
| Distillation | KL between the teacher's and the student's whole distributions | Yes, student only | [17.4](lessons/module-17/lesson-04.md) |

**Training and inference use the same last layer.** The model produces logits in both. Training compares them with the known next token at *every* position. Generation takes only the *last* position and picks a token from it.

### When to merge softmax with the log

**The rule:** if you need $\log p$, use log-softmax. If you need $p$ itself, use softmax.

- **You need $\log p$:** every loss, perplexity, option scoring, DPO, PPO, GRPO, distillation. Use `F.cross_entropy(logits, y)` or `F.log_softmax(logits, -1)`.
- **You need $p$:** sampling a token, top-p, or reading the model's confidence. Use `softmax`.
- **You need neither:** greedy decoding. The largest logit is also the largest probability, so `argmax` on the logits is enough.

**Merged and separate are the same math.** The log cancels the exponential, and the division becomes a subtraction:

$$
\log p_y = \log \frac{e^{z_y}}{\sum_j e^{z_j}} = z_y - \log \sum_j e^{z_j} = z_y - \operatorname{lse}
$$

**What the merge fixes: tiny probabilities.** Take $z = [0, -200]$ with correct token 1.

- Separate: $p_1 = e^{-200}$ is too small for fp32 and becomes exactly 0. Then $\log 0 = -\infty$, and the loss is infinite.
- Merged: $\log p_1 = -200 - 0 = -200$, so the loss is 200. The tiny probability is never built.

**What subtracting the max fixes: huge exponentials.** This is a second, separate trick. $e^{90}$ is already too big for fp32. Subtract the largest logit $m$ from the whole row first, and no exponential is above 1. The probabilities do not change, because softmax only sees the differences between logits:

$$
\operatorname{lse} = m + \log \sum_j e^{z_j - m}
$$

PyTorch does both tricks for you, as long as you give it **logits**.

### The derivatives

**The one to remember:** the gradient of the loss with respect to the logits is prediction minus truth.

$$
\frac{\partial\,(-\log p_y)}{\partial z} = p - \text{onehot}(y)
$$

For $z = [2, 1, 0]$ and correct token 0: $[0.6652 - 1,\ 0.2447,\ 0.0900] = [-0.3348,\ 0.2447,\ 0.0900]$. Gradient descent subtracts it, so the correct logit goes up and the others go down. The entries always sum to 0.

**Two ways to get there, same result:**

- **Separate:** the log gives $-1/p_y$. The softmax gives $p_y(1 - p_y)$ for the correct logit and $-p_y\,p_i$ for any other. Multiply them and $p_y$ cancels, leaving $p_y - 1$ and $p_i$ ([2.3](lessons/module-02/lesson-03.md)).
- **Merged:** differentiate $\operatorname{lse} - z_y$. The derivative of $\operatorname{lse}$ is $p$, and the derivative of $z_y$ is the one-hot ([8.5](lessons/module-08/lesson-05.md)).

On paper $p_y$ cancels. On a computer the separate way still computes $1/p_y$, so if $p_y$ rounded to 0 you get `nan`. The merged way only subtracts, so it is safe. That is the stability reason for the backward pass.

**The gradient of each version:**

| What you differentiate | Gradient for the logits |
|---|---|
| $-\log p_y$, one position | $p - \text{onehot}(y)$ |
| Mean loss over $N$ positions | $(p - \text{onehot}(y)) / N$ in each row |
| Ignored position (label $-100$) | $0$, and it is not counted in $N$ |
| $+\log p_y$ (the log-probability itself) | $\text{onehot}(y) - p$, the sign flips |
| Policy gradient loss, $-A \log p_y$ | $A\,(p - \text{onehot}(y))$, where $A$ is the advantage |
| Distillation, forward KL | $p_{\text{student}} - p_{\text{teacher}}$ |
| Perplexity | Not used. We train on the loss and only report perplexity |

**Then into the weights.** Call the gradient $G$ (one row per position). With logits $z = H W^\top$, the last hidden states get $G W$ and the LM head gets $G^\top H$.

**In inference there is no gradient.** Nothing is compared with a correct answer, so everything in this part is skipped.

### Mistakes that cause the confusion

- **Softmax before `F.cross_entropy`.** It already does softmax inside, so you get softmax twice. For $z = [2, 1, 0]$ the loss comes out 0.7972 instead of 0.4076, with no error message ([1.5](lessons/module-01/lesson-05.md)).
- **Thinking the wrong tokens are ignored.** The loss *value* reads only $p_y$, but the *gradient* touches every logit.
- **Averaging averages.** If batches have different numbers of real tokens, add up the losses and divide once by the total count ([7.2](lessons/module-07/lesson-02.md)). The same goes for perplexity: average the losses first, then take the exponential.
- **Comparing perplexity across tokenizers.** Different tokens, so the numbers do not compare ([13.1](lessons/module-13/lesson-01.md)).
- **Forgetting the temperature.** If tokens were sampled from $\operatorname{softmax}(z / \tau)$, their log-probabilities must also be computed from $z / \tau$ ([16.4](lessons/module-16/lesson-04.md)).

### The derivation in full

**Cross-entropy loss ($-\log p_y$, also written $\operatorname{lse} - z_y$)** — how surprised the model is by the correct token $y$. The two forms are the same loss. Softmax minus one-hot is not the loss, it is the loss's *gradient*.

*Why $-\log p_y$?* We want the model to give the whole training text a high probability.

- **Why only $p_y$:** the correct token is the one that really appeared in the text. The wrong tokens still count, because the probabilities sum to 1: raising $p_y$ means lowering the others.
- **Why the log:** the probability of the whole text is the product of the probabilities of its tokens, each given the tokens before it. Multiplying thousands of numbers below 1 underflows to 0. The log turns the product into a sum, one term per token, and what maximizes the log also maximizes the product.
- **Why the minus:** training minimizes, and we want $\log p_y$ as large as possible, so we flip the sign.

The result behaves as a loss should: $p_y = 1$ costs 0, $p_y = 0.5$ costs 0.69, $p_y = 0.01$ costs 4.6, and it goes to infinity as $p_y$ goes to 0. Being confidently wrong is very expensive.

*From $-\log p_y$ to $\operatorname{lse} - z_y$* ($z_j$ is the logit of token $j$):

1. Put in the softmax: $-\log p_y = -\log \dfrac{e^{z_y}}{\sum_j e^{z_j}}$
2. The log of a division is a subtraction: $-\big(\log e^{z_y} - \log \sum_j e^{z_j}\big)$
3. Log undoes exp, so $\log e^{z_y} = z_y$. Call the other piece $\operatorname{lse} = \log \sum_j e^{z_j}$ (log-sum-exp): $-(z_y - \operatorname{lse}) = \operatorname{lse} - z_y$
4. Average over the valid (not ignored) positions $\mathcal{V}$: $\mathcal{L} = \frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} (\operatorname{lse}_i - z_{i y_i})$

*Where softmax minus one-hot comes from:* differentiate $\operatorname{lse} - z_y$ with respect to each logit. The derivative of $\operatorname{lse}$ is the softmax $p$. The derivative of $z_y$ is the one-hot: 1 for the correct token, 0 for the rest. So the gradient for one position is $p - \text{onehot}(y)$, and averaging the loss divides it by $|\mathcal{V}|$.

*Example:* $z = [0, \log 3]$, correct token 0. The exponentials are $[1, 3]$ with sum 4, so $p = [0.25, 0.75]$. Loss: $-\log 0.25 = \log 4 = 1.386$, and $\operatorname{lse} - z_0 = \log 4 - 0 = 1.386$, the same. Gradient: $[0.25 - 1,\ 0.75 - 0] = [-0.75, +0.75]$, so gradient descent pushes the correct logit up and the wrong one down.

*Why bother with $\operatorname{lse} - z_y$:* it needs only two numbers per position, and $\operatorname{lse}$ can be built up piece by piece over the vocabulary, so the full $N \times V$ logits are never stored. See [lesson 8.5](lessons/module-08/lesson-05.md).
