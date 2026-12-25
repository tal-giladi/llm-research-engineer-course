---
id: "03.5"
module: 3
minutes: 25
practice_minutes: 15
prerequisites: ["02.3", "03.1", "03.2"]
objectives:
  - Derive a matrix update from a bound on output change.
  - Trace momentum through a Newton-Schulz update.
  - Compare optimizers at equal token and time budgets.
volatility: implementation
sources:
  - title: Muon design and derivation
    url: https://kellerjordan.github.io/posts/muon/
last_verified: "2026-12-04"
---

# 03.5 · Muon: orthogonalized momentum for weight matrices

<div class="prereq">
<p><strong>Prerequisites:</strong> matrix multiplication, dot products and the gradient of a linear layer from <a href="#/lessons/module-02/lesson-03">02.3</a>; momentum from <a href="#/lessons/module-03/lesson-01">03.1</a>; AdamW from <a href="#/lessons/module-03/lesson-02">03.2</a>. The SVD and spectral norm are built from scratch in section 2.1. The attention-specific MuonClip example can wait until <a href="#/lessons/module-05/lesson-02">05.2</a>.</p>
<p><strong>You will learn:</strong> what one weight step does to a layer's output, and why Muon limits that change for every input direction; the SVD and spectral norm, just enough to state Muon; why the steepest step under that limit is the orthogonal factor $UV^\top$ of the momentum; how Newton-Schulz iterations compute it without an SVD, worked by hand; a from-scratch <code>llmre.optim.muon</code>; its compute and memory cost; and how to compare Muon with AdamW at equal token and time budgets.</p>
<p><strong>Why this matters for ML:</strong> Muon started in the open NanoGPT speedrun, was scaled by Moonshot AI to Moonlight and Kimi K2, and now ships in Megatron Core and as <code>torch.optim.Muon</code>. A research engineer will meet it in training configs and papers and must know the mechanism and the evidence well enough to decide whether to switch.</p>
</div>

<div class="hw">
<p><strong>Hardware track:</strong> CPU-only is enough. The hand calculations need only paper. <code>tests/test_muon.py</code> runs in a few seconds. The optional experiment <code>experiments/muon_vs_adamw.py</code> trains small GPTs and takes about 1.5 minutes on a 4-thread laptop CPU, under 1 GB RAM, 0 GPU-hours.</p>
</div>

> **Muon in one paragraph.** Muon is an optimizer for the weight matrices inside a neural network, introduced by Keller Jordan in late 2024 (the name stands for MomentUm Orthogonalized by Newton-Schulz). Like SGD with momentum, it keeps a running average of the gradient, but before applying that update it "orthogonalizes" the matrix. That means it keeps the directions of the update and sets their strengths (the singular values) to about 1, so a few dominant directions can't take over the step and the rarely used directions also get pushed. Doing this exactly would need an expensive SVD, so Muon uses a cheap approximation called the Newton-Schulz iteration, about 5 rounds of matrix multiplications that run fast on GPUs in bf16. It only applies to 2D hidden-layer matrices, while embeddings, the output layer, biases and norm parameters still use AdamW. It also needs less memory than Adam (one momentum buffer instead of two). It became known for setting records in the NanoGPT speedrun, and later Moonshot AI trained the large Kimi models with it and reported roughly twice the compute efficiency of AdamW.

An optimizer changes a layer one weight at a time in memory. The next input feels all those changes together. Muon uses that observation to choose an update for each hidden weight matrix. We’ll follow one two-input layer from a proposed weight change to a predicted loss reduction, then see what that prediction is worth in an actual training run.

Sections 1–2 build the geometry from scratch. Section 3 explains how to compute the update cheaply enough to try it. Sections 6–7 compare measured gains.

## 1. What changes when a layer takes one step?

Suppose two input features enter a linear layer $y=Wx$. Hold the input fixed and change the weights by $D$. The new output is $(W+D)x=Wx+Dx$. Subtract the old output and you get **$Dx$**. We can reason about the effect of the step without even knowing the old weights.

Imagine the gradient is $G=\begin{pmatrix}2&1\\1&2\end{pmatrix}$. For the moment take a step proportional to the negative gradient, $D=-G/3$. Try two inputs of the same length. One has features that move together, the other has features that oppose each other.

| Input | Multiply by $D$ | What the input experiences |
|---|---|---|
| $(1,1)^\top$ | $-(2+1,1+2)^\top/3=(-1,-1)^\top$ | Output change as long as the input |
| $(1,-1)^\top$ | $-(2-1,1-2)^\top/3=(-1,1)^\top/3$ | Output change one third as long as the input |

Why divide by three? Imagine we allow an output change of at most one unit for **any unit-length input**. The first direction already uses that entire allowance. Tripling the learning rate to give the second direction a full step would make the first direction move three units. A single learning rate scales both directions together.

Muon asks a different question. Could we keep the first direction’s step and use more of the allowance in the second direction? Try $D=-I$. Both inputs now get a full-length change. Even a mixture of the two stays within budget, because multiplying any vector by $-I$ preserves its length. This gives us a candidate. To decide whether it is a *better* step we still have to ask what the loss prefers.

**What is being orthogonalized?** In training, Muon smooths the gradient over batches using momentum and reshapes that proposed update. The learned weight matrix $W$ remains free to stretch or shrink features. A gradient with a few dominant directions motivates this approach. Whether the weaker directions carry a useful signal is an empirical question. [Original Muon writeup](https://kellerjordan.github.io/posts/muon/)

## 2. Mathematics

### 2.1 The SVD and the spectral norm (the prerequisite)

In the example, the straightforward coordinates for understanding the layer were “together” and “opposite.” Divide each of those vectors by $\sqrt{2}$ and they form an orthonormal basis. A general rectangular matrix can take an input direction to a *different* output direction, possibly in a space of a different dimension. The singular value decomposition (SVD) gives a pair of bases for describing that journey.

Read $USV^\top x$ from right to left. $V^\top x$ finds the input’s component along each paired input direction by taking dot products. $S$ scales those components individually. $U$ assembles the output from the scaled components. For example, a unit of the “opposite” direction enters our $G$ with coordinates $(0,1)$ in that basis, keeps coordinates $(0,1)$ after scaling by $(3,1)$, and emerges along the “opposite” output direction. A unit of the “together” direction emerges three times as long.

Any real $m \times n$ matrix $G$ can be written as

$$G = U S V^\top = \sum_{i=1}^{r} \sigma_i\, u_i v_i^\top,$$

- $r = \min(m, n)$, the number of singular values;
- $U \in \mathbb{R}^{m \times r}$ with orthonormal columns $u_i$ (output directions), so $U^\top U = I$;
- $V \in \mathbb{R}^{n \times r}$ with orthonormal columns $v_i$ (input directions), $V^\top V = I$;
- $S = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ with $\sigma_1 \ge \dots \ge \sigma_r \ge 0$, the **singular values**.

Read it as: $G$ takes the input direction $v_i$, stretches it by $\sigma_i$ and points it along $u_i$. Three norms we need:

- **Spectral norm** $\lVert G\rVert_{\mathrm{op}} = \sigma_1$: the largest stretch, $\max_{x \ne 0} \lVert Gx\rVert / \lVert x\rVert$.
- **Frobenius norm** $\lVert G\rVert_F = \sqrt{\sum_{jk} G_{jk}^2} = \sqrt{\sum_i \sigma_i^2}$. Always $\ge \sigma_1$.
- **Nuclear norm** $\lVert G\rVert_* = \sum_i \sigma_i$.

For a full-rank matrix, the **orthogonal (polar) factor** of $G$ is $\operatorname{orth}(G) = U V^\top$: same $u_i, v_i$, every $\sigma_i$ replaced by $1$.

**Tiny example.** Take

$$G = \begin{pmatrix}2&1\\1&2\end{pmatrix}$$

**Step 1. Find an input direction that $G$ only stretches (it does not turn it).** Try $x = (1,1)$:

$$G\begin{pmatrix}1\\1\end{pmatrix} = \begin{pmatrix}2\cdot1 + 1\cdot1\\ 1\cdot1 + 2\cdot1\end{pmatrix} = \begin{pmatrix}3\\3\end{pmatrix} = 3\begin{pmatrix}1\\1\end{pmatrix}$$

The output points the same way as the input, 3 times longer. Only the direction matters, not the exact values: $(2,2)$, $(5,5)$ or $(0.3,0.3)$ point the same way, and $G$ stretches each of them by 3 too, e.g. $G(2,2)^\top = (4+2,\ 2+4)^\top = (6,6)^\top = 3(2,2)^\top$. We pick $(1,1)$ because the arithmetic is easiest.

**Step 2. Step 1 does not always work: in general the output points somewhere else.** Our $G$ is symmetric ($G = G^\top$), and only then is a stretch-without-turning direction guaranteed. Most matrices also turn the input. Take

$$H = \begin{pmatrix}0&2\\0&0\end{pmatrix}, \qquad H\begin{pmatrix}0\\1\end{pmatrix} = \begin{pmatrix}2\\0\end{pmatrix} = 2\begin{pmatrix}1\\0\end{pmatrix}$$

The input points up, the output points right. The only input $H$ does not turn is $(1,0)$, and that one it crushes to zero ($H(1,0)^\top = (0,0)^\top$), so Step 1 finds no useful stretch. That is why the SVD keeps two directions per pair, an input direction $v_i$ and an output direction $u_i$:

$$G v_i = \sigma_i\, u_i$$

For $H$: $v_1 = (0,1)$, $u_1 = (1,0)$, $\sigma_1 = 2$. For our symmetric $G$ the output happens to point along the input, so $u_i = v_i$. You do not find $v_i, u_i$ by guessing in general; `torch.linalg.svd` computes them (they are the eigenvectors of $G^\top G$ and $G G^\top$).

**Step 3. Shrink both vectors to length 1; all the size goes into $\sigma$.** $u_i$ and $v_i$ only say *which way*; $\sigma_i$ says *how much*. The input $(1,1)$ has length $\sqrt{1^2+1^2} = \sqrt2$, so

$$v_1 = \tfrac{1}{\sqrt2}(1,1) \approx (0.707,\ 0.707), \qquad \lVert v_1\rVert = 1$$

Its output is

$$G v_1 = \tfrac{1}{\sqrt2}(3,3) \approx (2.12,\ 2.12), \qquad \lVert G v_1\rVert = \tfrac{3\sqrt2}{\sqrt2} = 3$$

So $\sigma_1 = 3$ (the ratio of output length to input length, which normalizing does not change), and the output direction at length 1 is $u_1 = \tfrac{1}{\sqrt2}(1,1)$, the same as $v_1$ because $G$ is symmetric. For $H$, $(0,1)$ and $(1,0)$ already have length 1, so nothing changes.

**Step 4. Find the direction perpendicular to $v_1$ and apply $G$ to it.** The SVD's directions are perpendicular to each other, so the second input direction must be perpendicular to $v_1$. In 2D that leaves only $y = (1,-1)$; check with the dot product: $x\cdot y = (1,1)\cdot(1,-1) = 1\cdot1 + 1\cdot(-1) = 0$. Apply $G$ to $y$:

$$G\begin{pmatrix}1\\-1\end{pmatrix} = \begin{pmatrix}2\cdot1 + 1\cdot(-1)\\ 1\cdot1 + 2\cdot(-1)\end{pmatrix} = \begin{pmatrix}2-1\\1-2\end{pmatrix} = \begin{pmatrix}1\\-1\end{pmatrix}$$

*Sanity check:* for a symmetric $G$ the output must point along the perpendicular direction, i.e. be a multiple of $(1,-1)$. If it pointed anywhere else, an arithmetic mistake was made. Here the multiple is exactly 1: the output is the input itself, so $G$ leaves this direction untouched and $\sigma_2 = 1$.

**Step 5. Shrink the second pair to length 1.** Same as Step 3. $y = (1,-1)$ has length $\sqrt{1^2 + (-1)^2} = \sqrt2$, so

$$v_2 = \tfrac{1}{\sqrt2}(1,-1) \approx (0.707,\ -0.707), \qquad \lVert v_2\rVert = 1$$

$G v_2 = 1\cdot v_2$, so $u_2 = v_2$ and $\sigma_2 = 1$.

**Name tags**, because the numbers look alike:

| Name | Role | Value |
|---|---|---|
| $x$ | first guess, not normalized | $(1,1)$ |
| $y$ | perpendicular guess, not normalized | $(1,-1)$ |
| $v_1$ | 1st input direction ("together") | $\tfrac{1}{\sqrt2}(1,1)$ |
| $u_1$ | 1st output direction | $\tfrac{1}{\sqrt2}(1,1)$ (equals $v_1$, $G$ symmetric) |
| $\sigma_1$ | 1st stretch | $3$ |
| $v_2$ | 2nd input direction ("opposite") | $\tfrac{1}{\sqrt2}(1,-1)$ |
| $u_2$ | 2nd output direction | $\tfrac{1}{\sqrt2}(1,-1)$ (equals $v_2$, $G$ symmetric) |
| $\sigma_2$ | 2nd stretch | $1$ |

**Step 6. Spectral norm: the bigger of the two stretches.**

$$\lVert G\rVert_{\mathrm{op}} = \max(\sigma_1, \sigma_2) = \max(3, 1) = 3$$

It answers "what is the most $G$ can lengthen a unit input?". Every unit input is a mix of $v_1$ (stretched by 3) and $v_2$ (stretched by 1), so its output length lands between 1 and 3, and only $v_1$ itself reaches 3. Check with an input that is neither: $(1,0)$ has length 1, and $G(1,0)^\top = (2,1)^\top$ has length $\sqrt{2^2+1^2} = \sqrt5 \approx 2.236$, which is between 1 and 3.

**Step 7. Frobenius norm: square every entry, add, take the root.**

$$\lVert G\rVert_F = \sqrt{2^2 + 1^2 + 1^2 + 2^2} = \sqrt{4+1+1+4} = \sqrt{10} \approx 3.162$$

*Sanity check:* the same number must come out of the stretches, $\lVert G\rVert_F = \sqrt{\sigma_1^2 + \sigma_2^2}$, because turning the input and output directions (what $U$ and $V$ do) does not change the total sum of squares; only the stretches are left.

$$\sqrt{\sigma_1^2 + \sigma_2^2} = \sqrt{3^2 + 1^2} = \sqrt{9+1} = \sqrt{10} \;\checkmark$$

If the two routes disagree, a $\sigma$ is wrong. Also $\sqrt{10} \approx 3.162 \ge 3 = \lVert G\rVert_{\mathrm{op}}$, as it must be: Frobenius counts every stretch, spectral only the biggest.

**Step 8. Nuclear norm: add up the stretches.**

$$\lVert G\rVert_* = \sigma_1 + \sigma_2 = 3 + 1 = 4$$

Unlike the Frobenius norm, there is no shortcut from the entries: you need the $\sigma$'s first. This is the number that matters for Muon: in 2.2 it is the largest predicted loss decrease a step of spectral size 1 can buy. *Sanity check:* the three norms always come in this order, and here they do:

$$\lVert G\rVert_{\mathrm{op}} \le \lVert G\rVert_F \le \lVert G\rVert_* \qquad 3 \le 3.162 \le 4 \;\checkmark$$

**Step 9. Orthogonal factor: keep the directions, set every stretch to 1.**

*9a. Write $G$ as a sum of its pairs.* Each pair contributes "stretch × output direction × input direction":

$$G = \sigma_1\, u_1 v_1^\top + \sigma_2\, u_2 v_2^\top$$

*9b. Build each pair's matrix.* $u_i v_i^\top$ is a column times a row (an outer product), which gives a $2\times2$ matrix. The two $\tfrac{1}{\sqrt2}$ factors multiply to $\tfrac12$:

$$u_1 v_1^\top = \tfrac{1}{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix}\tfrac{1}{\sqrt2}\begin{pmatrix}1&1\end{pmatrix} = \tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix}$$

$$u_2 v_2^\top = \tfrac{1}{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix}\tfrac{1}{\sqrt2}\begin{pmatrix}1&-1\end{pmatrix} = \tfrac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$$

*9c. Sanity check: rebuild $G$ with the real stretches.* Use $\sigma_1 = 3$ and $\sigma_2 = 1$:

$$3\cdot\tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix} + 1\cdot\tfrac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix} = \begin{pmatrix}1.5+0.5 & 1.5-0.5\\ 1.5-0.5 & 1.5+0.5\end{pmatrix} = \begin{pmatrix}2&1\\1&2\end{pmatrix} = G \;\checkmark$$

If this does not give back $G$, a direction or a $\sigma$ is wrong.

*9d. Replace both stretches with 1 and add.*

$$\operatorname{orth}(G) = 1\cdot u_1 v_1^\top + 1\cdot u_2 v_2^\top = \tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix} + \tfrac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix} = \begin{pmatrix}1&0\\0&1\end{pmatrix} = I$$

*9e. What it means.* $\operatorname{orth}(G)$ points the same ways as $G$ but stretches every direction by exactly 1, so its spectral norm is 1. $G$ pushed the "together" direction 3 times harder than the "opposite" one; $\operatorname{orth}(G)$ pushes both equally. Here that leaves the identity, because $G$'s directions coincide ($u_i = v_i$); when $u_i \ne v_i$ it is not $I$. This is the matrix Muon steps with (section 2.2).

**Step 10. Update the weights.** Subtract $\operatorname{orth}(G)$, scaled by a small learning rate $\eta$:

$$W_{\text{new}} = W - \eta\, \operatorname{orth}(G)$$

Take $W = I$ and $\eta = 0.01$. Since $\operatorname{orth}(G) = I$:

$$W_{\text{new}} = \begin{pmatrix}1&0\\0&1\end{pmatrix} - 0.01\begin{pmatrix}1&0\\0&1\end{pmatrix} = \begin{pmatrix}0.99&0\\0&0.99\end{pmatrix}$$

Compare plain gradient descent, which subtracts $G$ itself:

$$W - 0.01\,G = \begin{pmatrix}1&0\\0&1\end{pmatrix} - \begin{pmatrix}0.02&0.01\\0.01&0.02\end{pmatrix} = \begin{pmatrix}0.98&-0.01\\-0.01&0.98\end{pmatrix}$$

Gradient descent moves the "together" direction 3 times more than the "opposite" one ($0.03$ vs $0.01$ along $v_1$ and $v_2$); Muon moves both by exactly $0.01$. Then the next batch gives a new $G$, and Steps 1–10 repeat.

### 2.2 Steepest descent depends on how you measure the step

*This section explains why stepping with $\operatorname{orth}(G)$ (Step 10 of 2.1) instead of $G$ is the best step, not just a different one: under a limit on how much a step may change any output, it lowers the loss the most.*

For a small change $\Delta W$, the loss changes by about $\langle G, \Delta W\rangle = \sum_{jk} G_{jk}\,\Delta W_{jk}$, where $G = \nabla_W L$. "Steepest descent" means: among all steps of size at most $\eta$, take the one that lowers this most. The answer depends on how "size" is measured:

| Size measured by | Steepest step | Name |
|---|---|---|
| Frobenius norm $\lVert\Delta W\rVert_F \le \eta$ | $-\eta\, G / \lVert G\rVert_F$ | normalized SGD |
| largest entry $\max_{jk}\lvert\Delta W_{jk}\rvert \le \eta$ | $-\eta\,\operatorname{sign}(G)$ | sign descent (Adam's first step, 03.2) |
| spectral norm $\lVert\Delta W\rVert_{\mathrm{op}} \le \eta$ | $-\eta\, U V^\top$ | Muon (without momentum) |

The third row is the one that fits a linear layer. For any input $x$, the output change is $\lVert \Delta W\, x\rVert \le \lVert\Delta W\rVert_{\mathrm{op}}\lVert x\rVert$, so the spectral norm is exactly "the most this step can change any output, per unit of input". Bernstein and Newhouse ([Old Optimizer, New Norm, arXiv 2409.20325](https://arxiv.org/abs/2409.20325)) work out this view: Adam without its EMAs is sign descent, and different layer types call for different norms.

![Three panels with the same dashed equal-loss line, 3a + b = 4. A circle (Frobenius) first touches it at (1.2, 0.4), a diamond (largest entry) at (1.33, 0), and a square (spectral) at (1, 1). The first two steps go mostly or only in the together direction; the Muon step moves equally in both.](../../assets/img/m03-05-step-size-shapes.svg)

**Where the gain comes from.** Stay in the “together” and “opposite” bases. Suppose a candidate step moves distances $a$ and $b$ downhill along the two respective pairs of directions. The gradient values 3 and 1 tell us the predicted decrease is $3a+b$. The output-change budget of one allows $a$ and $b$ each to reach one. Indeed, an input with coordinates $(c,d)$ and $c^2+d^2=1$ gets a change of length $\sqrt{a^2c^2+b^2d^2}\le 1$ whenever $0\le a,b\le1$. There is no need to give up any of the first move to take the second one.

The step $-G/3$ chooses $(a,b)=(1,1/3)$ and earns $3+1/3$. Exact orthogonalization chooses $(1,1)$ and earns $3+1$. **The extra $2/3$ comes entirely from the second direction.** These are predictions from the local slope. With a budget of $0.01$, the predicted decreases become $0.0333$ and $0.0400$. Curvature determines how closely the actual losses follow them.

**Why the reasoning works in any dimension.** The scalar $u_i^\top\Delta W v_i$ measures one part of the output change: feed the layer the unit input $v_i$, then take the dot product of its change with the output direction $u_i$. Its magnitude can never exceed the length of the whole change.

Step 1. Write the predicted loss change in the SVD directions:

$$\langle G, \Delta W\rangle = \sum_i \sigma_i\, u_i^\top \Delta W\, v_i$$

Step 2. Bound each term by the step size:

$$\lvert u_i^\top \Delta W v_i\rvert \le \lVert\Delta W\rVert_{\mathrm{op}} \le \eta$$

Step 3. So no step can lower the loss by more than $\eta$ times the nuclear norm:

$$\langle G, \Delta W\rangle \ge -\eta \sum_i \sigma_i = -\eta \lVert G\rVert_*$$

Step 4. The Muon step $\Delta W = -\eta UV^\top$ gives

$$u_i^\top \Delta W v_i = -\eta \quad \text{for every } i$$

so every term hits its limit and the step reaches the bound.

**Numbers.** Take $G = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ and allow spectral size $1$:

- Muon step $-UV^\top = -I$: decrease $\langle G, I\rangle = 2 + 2 = 4$ ($= \lVert G\rVert_*$, the maximum).
- Normalized-SGD direction scaled to spectral size 1, $-G/3$: decrease $\lVert G\rVert_F^2/3 = 10/3 \approx 3.33$.
- Sign step $\operatorname{sign}(G) = \begin{pmatrix}1&1\\1&1\end{pmatrix}$ has singular values $2$ and $0$; scaled to spectral size 1 it is $-\tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix}$: decrease $\tfrac12 \cdot 6 = 3$.

The sign step turned a full-rank gradient into a **rank-1** update. It changes no output along $(1,-1)$, the direction the gradient asked to change by $\sigma_2 = 1$. Muon changes it by a full unit.

### 2.3 The Muon update

*This section is 2.1's Steps 9–10 as the real optimizer runs them.* Two things change. First, Muon does not orthogonalize this batch's gradient alone; it orthogonalizes a smoothed average of recent gradients. Second, the step gets a size correction and weight decay. The orthogonalization itself is exactly Step 9.

For each 2-D parameter $W \in \mathbb{R}^{A \times B}$ ($A$ = fan-out, $B$ = fan-in, the `nn.Linear` weight layout) with gradient $G_t$:

$$
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t && \text{momentum EMA, } M_0 = 0\\
\tilde M_t &= (1-\mu)\, G_t + \mu M_t && \text{Nesterov look-ahead (or } \tilde M_t = M_t)\\
O_t &= \mathrm{NS}_5(\tilde M_t) \approx \operatorname{orth}(\tilde M_t) && \text{section 3}\\
W_t &= W_{t-1}(1 - \eta\lambda) - \eta\, s(A,B)\, O_t && \text{decoupled decay, then the step}
\end{aligned}
$$

The symbols:

- $t$ — the step number. $G_t$ is the gradient of batch $t$, the $G$ of 2.1.
- $W_t$ — the weight matrix after step $t$, the $W$ of Step 10.
- $\mu$ — momentum, a number between 0 and 1, $0.95$ by default. It says how much of the past to keep.
- $M_t$ — the momentum buffer: a running average of past gradients, same shape as $W$. It starts at zero.
- $\tilde M_t$ — the matrix that actually gets orthogonalized. It plays the role of $G$ in Step 9.
- $O_t$ — the orthogonalized matrix, the $\operatorname{orth}(G)$ of Step 9. $\mathrm{NS}_5$ is a fast approximation of it (section 3), used because an exact SVD is too slow on a GPU.
- $\eta$ — learning rate, as in Step 10.
- $\lambda$ — weight decay (the same decoupled decay as AdamW).
- $s(A, B)$ — a shape-dependent scale. Keller Jordan's original choice is $\sqrt{\max(1, A/B)}$. Moonlight's choice ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)) is $0.2\sqrt{\max(A, B)}$, explained next.

The four lines, one at a time:

1. **Momentum.** $M_t = \mu M_{t-1} + (1-\mu) G_t$: keep $\mu$ of the old average and mix in $1-\mu$ of the new gradient. With $\mu = 0.9$ and $M_0 = 0$, the first step stores $0.1\,G_1$. This smooths out batch-to-batch noise. 2.1 skipped it by using one $G$.
2. **Nesterov look-ahead.** $\tilde M_t = (1-\mu) G_t + \mu M_t$: lean a bit more toward the newest gradient than $M_t$ does. Some versions skip this and use $\tilde M_t = M_t$.
3. **Orthogonalize.** $O_t = \operatorname{orth}(\tilde M_t)$: Steps 1–9 of 2.1, applied to $\tilde M_t$ instead of $G$. Keep the directions, set every stretch to 1.
4. **Update.** $W_t = W_{t-1}(1-\eta\lambda) - \eta\, s\, O_t$: Step 10 of 2.1, plus two extras. First shrink the weights slightly ($1-\eta\lambda$, weight decay). Then subtract the step, multiplied by $s$ so its size suits the matrix shape. With $\lambda = 0$ and $s = 1$ this is exactly Step 10: $W_t = W_{t-1} - \eta\, O_t$.

**Follow one update into the weights.** Start with $W_0=I$, an empty momentum buffer, and the same $G$ as above. Choose $\mu=0.9$, $\eta=0.01$, no decay and the original square-matrix scale $s=1$. The buffer stores $0.1G$. The Nesterov blend gives $0.1G+0.9(0.1G)=0.19G$. Its stretches are $0.57$ and $0.19$, still in the ratio $3:1$. Exact orthogonalization changes both to one, giving $O=I$. Subtract $0.01I$ and the new weight is $0.99I$. The buffer still holds $0.1G$ for the next batch. Section 3 replaces only the calculation of $O$ with an approximation.

The EMA form $(1-\mu)$ differs from 03.1's $v \leftarrow \mu v + g$ only by the constant factor $1-\mu$. Orthogonalization ignores constant factors ($\operatorname{orth}(cM) = \operatorname{orth}(M)$ for $c > 0$), so the two give the same Muon step.

**Why $0.2\sqrt{\max(A,B)}$.** An orthogonal $A \times B$ matrix has $\min(A,B)$ singular values equal to 1, so $\lVert O\rVert_F^2 = \min(A,B)$ and its RMS entry is $\sqrt{\min(A,B)/(AB)} = 1/\sqrt{\max(A,B)}$. Example: $A = 64$, $B = 256$: RMS $= 1/16 = 0.0625$. Multiplying by $0.2\sqrt{256} = 3.2$ gives RMS $0.2$, about the RMS of a typical AdamW update. With this scale Moonshot reused AdamW's learning rate and weight decay and needed no new tuning **(company claim; Moonlight report)**.

**Which parameters get this update?** For a hidden linear layer, many input features can combine in one output. An embedding lookup instead selects a single row. The course recipe uses Muon for hidden weight matrices and AdamW for embeddings, the output classifier, biases and normalization gains. The embedding and LM head share one parameter in this GPT, so the hybrid assigns it to AdamW once.

## 3. Newton-Schulz: orthogonalize without an SVD

An SVD on a GPU is slow and hard to parallelize. Matrix multiplication is the fastest thing a GPU does (08.1). Newton-Schulz builds $\operatorname{orth}(G)$ from matrix multiplications only.

### 3.1 The trick: odd polynomials act on singular values

Let $X = U S V^\top$. Then $X X^\top X = U S V^\top V S U^\top U S V^\top = U S^3 V^\top$, because $V^\top V = U^\top U = I$. In the same way $(XX^\top)^2 X = U S^5 V^\top$. So for any odd polynomial $p(x) = a x + b x^3 + c x^5$,

$$a X + b\,(XX^\top) X + c\,(XX^\top)^2 X = U\, p(S)\, V^\top.$$

The singular vectors stay the same; **each singular value goes through $p$ separately**. If we repeat a $p$ that pushes every value in $(0, 1]$ towards 1, we converge to $U V^\top$. First divide by $\lVert X\rVert_F$, which is $\ge \sigma_1$, so all singular values start in $[0, 1]$. An exactly zero value stays zero because $p(0)=0$. For rank-deficient momentum the loss model is indifferent to motion in a zero direction. The polynomial leaves it alone, while a full thin-SVD product can choose an arbitrary completion there.

The classical choice is the cubic $p(x) = 1.5x - 0.5x^3$. It has $p(1) = 1$ and $p'(1) = 0$, so it converges fast near 1. Near 0, though, it only multiplies by 1.5 per step.

### 3.2 By hand: two cubic steps

Take $G = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ from section 2.1, with $\sigma = (3, 1)$. Because only singular values change, track them as numbers.

- Normalize: $\lVert G\rVert_F = \sqrt{10} = 3.1623$, so $\sigma^{(0)} = (3, 1)/3.1623 = (0.9487,\ 0.3162)$.
- Step 1: $p(0.9487) = 1.4230 - 0.5\cdot 0.8538 = 0.9961$; $p(0.3162) = 0.4743 - 0.5\cdot 0.0316 = 0.4585$.
- Step 2: $p(0.9961) = 1.4942 - 0.4942 = 1.0000$; $p(0.4585) = 0.6878 - 0.0482 = 0.6396$.

Put the directions back after step 1: $X_1 = 0.9961\,u_1u_1^\top + 0.4585\,u_2u_2^\top = \begin{pmatrix}0.7273&0.2688\\0.2688&0.7273\end{pmatrix}$. The large value is done after two steps. The small one goes $0.32 \to 0.46 \to 0.64 \to 0.83$ and needs about 5 steps. If the ratio were $30{:}1$ instead of $3{:}1$ (start $0.033$), the cubic would need about 10 steps. That is the cost of a slope of only 1.5 at zero.

### 3.3 The tuned quintic: fast and deliberately inexact

Muon uses $p(x) = 3.4445x - 4.7750x^3 + 2.0315x^5$. Its slope at zero is $3.4445$, so small singular values grow more than twice as fast as with the cubic. The price: $p(1) = 3.4445 - 4.7750 + 2.0315 = 0.701$, so 1 is *not* a fixed point. Values do not settle on 1; they bounce around in a band. On the same example:

| step | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $\sigma_1$ | 0.949 | 0.752 | 1.048 | 0.682 | 1.134 | 0.753 |
| $\sigma_2$ | 0.316 | 0.945 | 0.757 | 1.041 | 0.682 | 1.134 |

Follow the two rows before reading the final column. One stretch starts three times the other. After one round the smaller stretch has overtaken the larger one. After five rounds both have comparable size. Their directions are still the original two directions, even when their ordering by size swaps. This is the computational payoff: a matrix multiply updates every stretch in its own direction without explicitly finding either basis.

The final range in this table is specific to this example. A normalized stretch of $10^{-6}$ grows to only about $3.4445^5\times10^{-6}\approx0.000485$ in five rounds. A finite number of rounds can amplify a weak direction while still leaving it small.

Each step costs three matmuls, written as $A = XX^\top$, $B = bA + cA^2$, $X \leftarrow aX + BX$. The iteration works on the wide orientation (rows $\le$ columns, transposing if needed) so that $A$ is the small $r\times r$ Gram matrix.

## 4. Tensor shapes, dtype, device

For one hidden matrix, e.g. the GPT's `mlp.c_fc.weight` with $C = 128$:

- `p`: `(A, B) = (512, 128)` float32, on the model's device. The gradient and the momentum buffer have the same shape, dtype and device.
- Newton-Schulz runs on the transpose `(128, 512)` (wide orientation). The Gram matrix `A` is `(128, 128)`. The iteration runs in **bfloat16** in `torch.optim.Muon` and in our default, then is cast back to float32. bf16 is accurate enough here because the result only has to be *roughly* orthogonal, and it makes the matmuls about twice as fast on tensor cores.
- `lr_scale((512, 128), "original")` $= \sqrt{\max(1, 4)} = 2$; for `mlp.c_proj` `(128, 512)` it is 1.
- Every Muon tensor stays 2-D. 1-D tensors raise an error and must go to AdamW.

## 5. From scratch: `llmre.optim.muon`

The core of [`llmre.optim.muon`](../../code/src/llmre/optim/muon.py):

```python
def newton_schulz(G, steps=5, coeffs=(3.4445, -4.7750, 2.0315), eps=1e-7, dtype=torch.bfloat16):
    a, b, c = coeffs
    X = G if dtype is None else G.to(dtype)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T                                   # work on the wide side: (r, s), r <= s
    X = X / X.norm().clamp(min=eps)               # Frobenius >= spectral: all sigma <= 1
    for _ in range(steps):
        A = X @ X.T                               # (r, r)
        B = torch.addmm(A, A, A, beta=b, alpha=c) # b*A + c*A@A, one rounding
        X = torch.addmm(X, B, X, beta=a)          # a*X + B@X  ->  sigma -> p(sigma)
    if tall:
        X = X.T
    return X.to(G.dtype)

class Muon:
    @torch.no_grad()
    def step(self):
        for p, buf in zip(self.params, self.bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.lerp_(g, 1.0 - self.momentum)            # M <- mu*M + (1-mu)*G
            update = g.lerp(buf, self.momentum) if self.nesterov else buf
            O = self.orthogonalize(update)               # Newton-Schulz (or exact SVD)
            if self.weight_decay != 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(O, alpha=-self.lr * lr_scale(p.shape, self.adjust_lr))
```

`torch.addmm(M, P, Q, beta=s, alpha=t)` computes $sM + t\,PQ$ in one call. It is the same mathematics as the readable two-line form. We use it so the bf16 rounding is identical to `torch.optim.Muon`, which lets the test require agreement to $10^{-6}$ over five steps (in practice the results are bit-identical). The module also has:

- `orthogonalize_svd(G)` — exact $UV^\top$, the reference;
- `CUBIC_COEFFS` — the classical iteration; the test checks it converges to $UV^\top$ to $10^{-10}$;
- `lr_scale`, `newton_schulz_flops`, `split_params_for_muon(model)` and `MuonWithAuxAdamW(model, muon_kwargs, adamw_kwargs)`, the hybrid. The hybrid reuses 03.2's `AdamW` class unchanged.

Tests in `code/tests/test_muon.py`: cubic convergence to the SVD answer; the quintic band and unchanged singular vectors; the hand example of section 3.2; step-for-step equality with `torch.optim.Muon` (Nesterov on/off, two lr scalings); the **reduction test**: for a $1 \times n$ matrix the only singular direction is $m/\lVert m\rVert$, so exact Muon is momentum-SGD with a normalized step; the parameter split on the course GPT (tied `wte`/`lm_head` to AdamW, once); and a hybrid training smoke test.

**What `torch.optim.Muon` does.** The same algorithm: an EMA momentum buffer via `lerp_`, the Nesterov blend, five quintic Newton-Schulz steps in bfloat16 with Keller Jordan's coefficients, decoupled weight decay with the unscaled lr, and an `adjust_lr_fn` of `"original"`, `"match_rms_adamw"` or `"spectral_unclamped"`. It refuses non-2-D parameters, so you build a second AdamW for the rest. It has no fused or multi-tensor path yet. At scale the extra work is distributing Newton-Schulz across GPUs, which is a framework feature (section 6), not part of the optimizer math.

## 6. Cost: compute, memory, and where the time goes

**Memory.** Muon keeps one buffer per matrix, AdamW two. For the parameters Muon handles, fp32 training needs $4P$ (weights) $+ 4P$ (grads) $+ 4P$ (momentum) $= 12P$ bytes instead of AdamW's $16P$ (03.2). That is a 25% saving on the largest part of the model.

**Compute.** One quintic step on an $m \times n$ matrix with $r = \min$, $s = \max$ costs $4r^2s + 2r^3$ FLOPs (`newton_schulz_flops`). For a square $d \times d$ matrix: $6d^3$ per step, $30d^3$ for five steps. The forward and backward pass through that matrix for a batch of $N$ tokens costs $6Nd^2$ FLOPs (2 forward, 4 backward). So

$$\frac{\text{Newton-Schulz FLOPs}}{\text{layer FLOPs}} = \frac{30 d^3}{6 N d^2} = \frac{5d}{N}.$$

- Our toy, $d = 128$, $N = 16 \times 64 = 1024$ tokens: $5 \cdot 128/1024 = 0.63$. Newton-Schulz costs more than half as much as the training itself.
- $d = 4096$ with $N = 10^6$ tokens per optimizer step: $0.02$, i.e. 2%.

Two consequences. First, Muon's overhead **shrinks with batch size** and is large for small models with small batches. Second, under plain data parallelism (09.1) every replica would repeat the same Newton-Schulz on the full matrix while the forward/backward is split, so $N$ in the formula becomes the *per-GPU* batch. NVIDIA's Megatron Core therefore gives each layer's Newton-Schulz to a single data-parallel rank (a "layer-wise distributed optimizer", in the spirit of ZeRO in 09.2). For tensor-parallel shards it offers three modes: duplicate the iteration on each shard, distribute the matmuls, or orthogonalize each block separately (no communication, but only an approximation of full orthogonalization).

**Measured.** NVIDIA reports, on GB300 NVL72 in MXFP8, Kimi K2 at 1,051 TFLOP/s/GPU with AdamW vs 1,080 with Muon (of which 51 are Newton-Schulz), and Qwen3-30B-A3B at 713 vs 721 (35 Newton-Schulz) ([NVIDIA blog, 2026-04-22](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)) **(company claim)**. In other words, at that scale the model math runs about 2–4% slower and Newton-Schulz fills the gap.

### Run it

```bash
cd code && PYTHONPATH=src python experiments/muon_vs_adamw.py
```

It trains the course GPT ($C = 128$, 2 layers, byte vocabulary, $16 \times 64$ tokens per step, 300 steps, 2 seeds) on the text of lessons 03.1–03.4. AdamW gets lr $\in \{3\cdot10^{-4}, 10^{-3}, 3\cdot10^{-3}\}$ and Muon gets lr $\in \{0.01, 0.02, 0.05\}$ with an auxiliary AdamW at $3\cdot10^{-3}$. One run on a 4-thread CPU printed:

| | best lr | val loss after 300 steps | ms / step | share of step time in `optimizer.step()` |
|---|---|---|---|---|
| AdamW | $10^{-3}$ | 2.41 | 17.3 | 8.7% |
| Muon + AdamW | 0.02 | **1.90** | 23.5 | 33% |
| AdamW, **same wall-clock** (407 steps) | $10^{-3}$ | 2.21 | — | — |

**Read the table as two experiments.** Each step processes $16\times64=1{,}024$ tokens. After 300 steps, both runs have seen 307,200 tokens. On that budget the hybrid has a validation loss lower by $2.41-1.90=0.51$. That answers “what did we get from the same data?”

Now price the extra matrix multiplies. The hybrid used about $300\times23.5$ ms, or 7.05 seconds. At 17.3 ms per step AdamW fits about 407 steps into that time. Read the third row: the gap shrinks to $2.21-1.90=0.31$. This run favored the hybrid on both budgets. Another workload can reverse the time result.

For a decision on your hardware, choose a target validation loss both runs reach. If the hybrid costs $23.5/17.3\approx1.36$ times as much per step, it needs fewer than $1/1.36\approx74\%$ as many steps to reach that target sooner. Record when each run crosses the target. An endpoint loss alone cannot tell you the crossing time.

## 7. At scale: what the evidence says

**Adoption (publicly documented).**

- **NanoGPT speedrun** ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)): Muon is one of the techniques behind its training-speed records. The current records combine it with later variants.
- **Moonlight** (Moonshot AI, [arXiv 2502.16982](https://arxiv.org/abs/2502.16982), Feb 2025): two changes were needed to scale Muon, weight decay and the per-matrix update-RMS scale of section 2.3. Their scaling-law runs report about 2× the compute efficiency of AdamW for compute-optimal training, and they trained a 16B-total / 3B-active MoE on 5.7T tokens **(company claim)**.
- **Kimi K2** ([arXiv 2507.20534](https://arxiv.org/abs/2507.20534)): a 1T-total / 32B-active MoE pretrained on 15.5T tokens with **MuonClip**, "with zero loss spike" **(company claim)**.
- **NVIDIA Megatron Core** and **PyTorch** (`torch.optim.Muon`) ship it. NVIDIA's blog also names GLM-5 as Muon-trained; we have not checked that against GLM-5's own report.

**MuonClip (read after 05.2).** Moonshot found that attention logits blow up more often with Muon than with AdamW: in a 9B-active / 53B-total run with plain Muon, the maximum logit quickly passed 1000. Their fix, **QK-Clip**, runs *after* each optimizer step. For each head $h$ it records $S^h_{\max} = \max_{i,j} q_i^h \cdot k_j^h / \sqrt{d}$ over the batch. If $S^h_{\max} > \tau$ (they use $\tau = 100$), it sets $\gamma_h = \tau / S^h_{\max}$ and multiplies that head's $W_q$ and $W_k$ by $\sqrt{\gamma_h}$ each. The logit $q\cdot k$ scales by $\sqrt{\gamma_h}\cdot\sqrt{\gamma_h} = \gamma_h$, so the next forward pass is back near $\tau$. Example: $S_{\max} = 400$ gives $\gamma = 0.25$, so both weights are multiplied by $0.5$ and logits drop to about 100. Only heads over the threshold are touched, and the step's own gradient is unchanged. (K2 uses MLA attention, so its version scales the per-head query/key parts and leaves the shared rotary key alone. The idea is the same.)

**When does Muon actually win? (independent benchmark).** Akhtar, Nounou, Mansouri and Nounou ([arXiv 2610.21555](https://arxiv.org/abs/2610.21555), NeurIPS 2026 OPT workshop) tuned both optimizers with the same 23-configuration budget and then ran 5 matched seeds on 17.7M and 33.6M-parameter causal LMs and a 2.7M-parameter ViT on one A100:

- **At equal data**, Muon had lower test loss in all 20 primary pairs (validation-loss area 3.25–22.44% lower).
- **At equal wall-clock time**, Muon still won on vision (19.68–22.31%), but **AdamW won on language** (3.38–6.96%). The full Muon call took 56.1–69.6% of the training time versus 6.1–9.1% for AdamW. That matches the $5d/N$ estimate for small models with small batches.
- With a restricted tuning budget, Muon showed higher expected regret, i.e. it was less forgiving of a poor configuration.
- The authors state that small models with reference kernels do not settle the ranking for large models or optimized implementations.

Read the two halves together: **Muon achieved lower loss at equal data in these comparisons. Its extra cost per step changed the equal-time ranking on the language benchmark.** At frontier scale with a distributed implementation the overhead is a few percent (NVIDIA's numbers). On a small model with a single-GPU reference implementation it can cancel the gain. Our CPU toy happened to stay ahead at equal time; the paper's language runs did not. Both are honest results for their own setup. That is why you measure on your own workload.

**When to still use plain AdamW.** Small models with small batches, where Newton-Schulz is a large share of the step; fine-tuning a model that was pretrained with AdamW, where its existing recipe is known to work; a tight tuning budget, where AdamW's known defaults are safer; and everything that is not a hidden matrix, in every setup.

**Documented vs inferred.** *Publicly documented:* the Muon algorithm and coefficients (the Muon repository, `torch.optim.Muon`); Moonlight's scaling changes and reported efficiency; Kimi K2's MuonClip and QK-Clip formula; NVIDIA's throughput table; the benchmark paper's numbers and caveats. *Reasonable industry practice:* the Muon/AdamW parameter split; bf16 Newton-Schulz; distributing Newton-Schulz across data-parallel ranks at scale. *Inferred (not proven):* that Muon's data-efficiency advantage persists at every frontier scale for every architecture. Each lab reports its own runs, and no independent large-scale replication exists yet.

## Exercise

Show that Muon's step does not change if the gradient is multiplied by a positive constant: if every $G_t$ becomes $kG_t$ with $k > 0$, the parameters follow exactly the same path. Then name one thing AdamW (03.2) does that has the same property, and one thing in this lesson that breaks it.

<details><summary>Hint</summary>

Follow $k$ through the momentum EMA and the Nesterov blend: both are linear. Then look at the very first operation inside `newton_schulz`.

</details>

<details><summary>Stronger hint</summary>

$\operatorname{orth}(kM)$: the SVD of $kM$ is $U(kS)V^\top$. And `X / X.norm()` divides out any scale before the polynomial runs.

</details>

<details><summary>Solution</summary>

The EMA and the blend are linear, so $\tilde M_t$ becomes $k\tilde M_t$. Newton-Schulz first divides by $\lVert k\tilde M_t\rVert_F = k\lVert\tilde M_t\rVert_F$, so its input, and therefore $O_t$, is unchanged. (Exact orthogonalization agrees: $kM = U(kS)V^\top$ has the same $UV^\top$.) The step $\eta\,s(A,B)\,O_t$ and the decay do not involve $G$, so the path is identical. AdamW has the same property up to $\epsilon$: $\hat m/\sqrt{\hat v}$ is unchanged when $g \to kg$. What breaks it: the `eps` floor (only for near-zero matrices) and, more importantly, **gradient clipping** (03.3), which rescales only when the norm passes a threshold. With Muon, clipping only matters through the momentum mix of steps with different scales, not through the step size.

</details>

## Implementation exercise

Add the **cubic** variant as an option to the experiment script: train with `ns_coeffs=CUBIC_COEFFS` and `ns_steps` $\in \{5, 10\}$, and compare the validation loss and time per step with the quintic at 5 steps. Then use `newton_schulz` with `dtype=None` on a real gradient from the GPT (`model.transformer.h[0].mlp.c_fc.weight.grad` after one `backward()`) and print its singular values before and after: is the gradient really close to low-rank?

<details><summary>Hint</summary>

`torch.linalg.svdvals(g)` gives the singular values in descending order. Compare `s[0]` with `s[10]` and `s[-1]`; the ratio `s[0]**2 / (s**2).sum()` tells you how much of the gradient lives in its top direction.

</details>

<details><summary>Expected observation</summary>

The singular values fall off steeply: the first few hold most of the squared Frobenius norm. Measure how much the spread narrows after five quintic steps. Very small values can remain small. The cubic at 5 steps leaves the small ones well below 1 (section 3.2), so it behaves more like an under-orthogonalized step. The cubic at 10 steps is close to exact but costs twice as many matmuls. Typically the loss is about the same as with the quintic, which is the reason the inexact quintic is used.

</details>

## Debugging exercise

A colleague switches a GPT training run from AdamW to `torch.optim.Muon(model.parameters(), lr=0.02)` and gets a `ValueError` about 1-D parameters. They "fix" it by reshaping every bias and LayerNorm gain to shape `(1, n)` and also pass the tied embedding/LM-head matrix to Muon. Training now runs but the loss is worse than AdamW and the embedding rows of rare tokens drift. What went wrong, in two parts?

<details><summary>Solution</summary>

Reshaping a vector creates a matrix with one singular value. Exact orthogonalization turns a nonzero vector into a unit vector, changing how the bias or gain is trained. The tied matrix serves both token lookup and output classification. Its classifier gradient can reach every vocabulary row, even when the corresponding token never appears as an input. Singular directions can mix many rows, so a drifting row alone cannot diagnose a cause. Restore the recipe with `split_params_for_muon(model)` or `MuonWithAuxAdamW`.

</details>

## Common mistakes

- **Muon on everything.** 1-D tensors, embeddings and the LM head go to AdamW (section 2.3).
- **Forgetting the shape scale.** Without $s(A,B)$, wide and tall matrices get updates of very different RMS sizes, and the AdamW learning rate does not transfer. Decide on `"original"` or `"match_rms_adamw"` and tune lr for it.
- **Orthogonalizing the gradient instead of the momentum.** Momentum comes first. Orthogonalize-then-average gives a different and worse optimizer.
- **Fused QKV matrices.** Our GPT's `c_attn` is one `(3C, C)` matrix, so Muon orthogonalizes Q, K and V *together*. Many implementations split it and orthogonalize Q, K and V separately. Neither is wrong, but they are different optimizers. Say which one you used.
- **Judging by steps alone.** Report loss against tokens *and* against wall-clock time, as the benchmark paper does. Muon can win the first and lose the second.
- **Expecting exact orthogonality.** Five quintic rounds produce an approximation whose accuracy depends on the starting spectrum. Testing `O @ O.T == I` against the default iteration will fail. Use `orthogonalize_svd` or the cubic for exact checks.

## What to read / what to skip

- **Muon repository** ([GitHub](https://github.com/KellerJordan/Muon)): read the README's usage (the parameter split) and follow its link to the original writeup for the motivation and the coefficient tuning. Skip the CIFAR-10 details.
- **Old Optimizer, New Norm** ([arXiv 2409.20325](https://arxiv.org/abs/2409.20325)): read the steepest-descent-under-a-norm view and the Adam-as-sign-descent section. Skim the Shampoo and Prodigy parts.
- **Muon is Scalable for LLM Training** ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)): read the weight-decay and update-RMS sections and the scaling-law comparison. Skip the distributed implementation unless you work on Module 9 systems.
- **Kimi K2** ([arXiv 2507.20534](https://arxiv.org/abs/2507.20534)): read the MuonClip / QK-Clip section and its algorithm box. The rest is a model report.
- **When Does Muon Actually Win?** ([arXiv 2610.21555](https://arxiv.org/abs/2610.21555)): read the protocol (shared tuning budget, matched seeds, frozen test) and the equal-time results. It is a good template for any optimizer comparison you run.
- **NVIDIA Megatron Core blog** ([link](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)): read the layer-wise distributed optimizer and the three tensor-parallel modes; the throughput table is a vendor measurement.

## Code this after reading

Implement **QK-Clip** for the course's `CausalSelfAttention`: during the forward pass record, per head, the maximum pre-softmax logit over the batch; after `optimizer.step()`, for each head over $\tau$, scale the matching rows of the Q and K parts of `c_attn.weight` (and their biases) by $\sqrt{\tau/S_{\max}}$. Test that after clipping, re-running the forward pass on the same batch gives a maximum logit of at most $\tau$ (up to floating-point error). Note that with biases the logit is not exactly bilinear in the weights; set `bias=False` for an exact test.

## Research connection

**Muon: An optimizer for hidden layers in neural networks** — Jordan, Jin, Boza, You, Cesista, Newhouse, Bernstein, 2024 ([repository and writeup](https://github.com/KellerJordan/Muon)). **Old Optimizer, New Norm** — Bernstein & Newhouse, 2024, [arXiv 2409.20325](https://arxiv.org/abs/2409.20325). **Muon is Scalable for LLM Training** — Liu, Su et al. (Moonshot AI), 2025, [arXiv 2502.16982](https://arxiv.org/abs/2502.16982). **Kimi K2: Open Agentic Intelligence** — Kimi Team, 2025, [arXiv 2507.20534](https://arxiv.org/abs/2507.20534) (MuonClip). **When Does Muon Actually Win? A Paired Data-, Time-, and Tuning-Budget Benchmark** — Akhtar, Nounou, Mansouri, Nounou, 2026, [arXiv 2610.21555](https://arxiv.org/abs/2610.21555). Open directions: the optimizer still changes quickly (newer Muon variants appear in the speedrun records, and a 2026 preprint, [Long-Horizon RL Needs Muon](https://arxiv.org/abs/2610.20256), uses it for agentic RL), so treat specific variants as research, not standard practice.

## Next

You now have three optimizers for one job: SGD with momentum (03.1), AdamW with its per-entry scaling (03.2), and Muon, which scales the whole matrix through its singular values (this lesson), together with the schedules and clipping that wrap all of them (03.3). The rest of the course trains with AdamW. Muon is an option you can now evaluate on your own runs, with both token-matched and time-matched comparisons. The next module turns to how text becomes the numbers the model consumes: **tokenization**.

Continue to [04.1 · Characters, bytes, Unicode, the vocab problem](../module-04/lesson-01.md).
