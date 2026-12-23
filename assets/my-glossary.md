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
