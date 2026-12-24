# 03.4 · Batch-size warmup (batch ramp)

<div class="prereq">
<p><strong>Prerequisites:</strong> the minibatch gradient as an average of per-example gradients from <a href="#/lessons/module-03/lesson-01">03.1</a>; Adam's division by $\sqrt{\hat v}$ from <a href="#/lessons/module-03/lesson-02">03.2</a>; the warmup + cosine schedule <code>cosine_warmup_lr</code>, gradient clipping <code>clip_grad_norm_</code> and the training-loop skeleton from <a href="#/lessons/module-03/lesson-03">03.3</a>.</p>
<p><strong>You will learn:</strong> <strong>batch-size warmup</strong> (batch ramp): why the useful batch size grows during training (the gradient noise scale $B_{\text{simple}} = \operatorname{tr}(\Sigma)/\lVert G\rVert^2$), how to measure it during a run, the schedules large runs publicly document, and how to implement a ramp with gradient accumulation and a token-based learning-rate schedule.</p>
<p><strong>Why this matters for ML:</strong> most of the largest publicly documented pretraining runs (GPT-3, Gopher, Llama 3 405B, DeepSeek-V3, OLMo) grow their batch during training. A ramp done wrong does not crash: it silently shifts the learning-rate schedule, inflates the gradient norm, or resets on resume. You need to know why it works to know when it pays.</p>
</div>

Lesson <a href="#/lessons/module-03/lesson-03">03.3</a> changed the *learning rate* over training with warmup and cosine decay. Many large runs also change the *batch size*: they start with a small global batch and grow it during the first part of training. This is called **batch-size warmup**, **batch ramp-up**, or just a **batch ramp**. It is less universal than learning-rate warmup (plenty of runs keep the batch fixed), but most of the largest publicly documented pretraining runs use some form of it, so you need to know what it is, why it works, and how to build it.

## 1. Intuition: early gradients agree, late gradients argue

Recall from <a href="#/lessons/module-03/lesson-01">03.1</a> that a minibatch gradient is an *average* of per-example gradients. Averaging $B$ examples does one thing: it cancels out the part of the per-example gradients that disagree with each other (the noise). How much averaging you need depends on how much the examples disagree.

- **At the start of training**, the model is terrible at everything in the same way. It has not even learned that "the" is common. Almost every example says the same thing: "raise the probability of common tokens, lower the rare ones." The per-example gradients all point roughly the same way. Averaging 8 of them gives nearly the same direction as averaging 8,000. A big batch spends 1,000× more tokens to buy almost no better a step.
- **Later in training**, the easy patterns are learned. What is left are subtle, example-specific things: this document wants a rare word, that one wants a different one. Per-example gradients now point in many directions and mostly cancel. The true downhill direction is a small signal buried in large noise. Now you *need* a big batch to average the noise away, or each step is mostly a random walk.

So the batch size worth paying for grows as the model learns. A batch ramp follows that: small batch (more, cheaper steps) while the gradients agree, large batch (fewer, cleaner steps) once they disagree.

<div class="callout key"><p>The useful batch size is not a constant. It grows as the loss falls, because per-example gradients disagree more and more. A batch ramp starts small and grows the global batch so tokens are not wasted on oversized batches early in training.</p></div>

## 2. The mathematics: the gradient noise scale

McCandlish et al. (2018) made this precise. Name the pieces:

- $G = \nabla L(\theta)$ — the **true gradient**: the average gradient over the whole data distribution. A vector with one entry per parameter.
- $g_i$ — the gradient from a single example $i$. Its average over all examples is $G$.
- $\operatorname{tr}(\Sigma)$ — the **total gradient noise**: how much the $g_i$ scatter around $G$. Take one parameter, look at its gradient value in every example, and compute the ordinary variance of those values (across examples, not across parameters). Do that for each parameter and add the variances up. With 4 parameters you get 4 variances and $\operatorname{tr}(\Sigma)$ is their sum.

  Why the notation: the full statistic is the covariance matrix $\Sigma$ of the per-example gradients, which also records how pairs of parameters move together. Its diagonal holds exactly the per-parameter variances above, and the trace $\operatorname{tr}$ means "sum of the diagonal". The simple noise scale below never uses the pairs, only this sum. The paper and the papers that cite it write $\operatorname{tr}(\Sigma)$, so you will see it in the literature. Read it as "sum of per-parameter variances".
- $G_B = \frac{1}{B}\sum_{i=1}^{B} g_i$ — the minibatch gradient you actually compute, averaging $B$ random examples.

Averaging $B$ independent samples divides the variance by $B$, so the minibatch gradient's expected squared length is the true signal plus noise shrunk by $B$:

$$
\mathbb{E}\big[\lVert G_B\rVert^2\big] = \lVert G\rVert^2 + \frac{\operatorname{tr}(\Sigma)}{B}.
$$

The batch size at which the noise term ($\operatorname{tr}(\Sigma)/B$) equals the signal term ($\lVert G\rVert^2$) is the **(simple) gradient noise scale**:

$$
B_{\text{simple}} = \frac{\operatorname{tr}(\Sigma)}{\lVert G\rVert^2}.
$$

The paper's main quantity $B_{\text{noise}}$ also weights both terms by the curvature (Hessian); $B_{\text{simple}}$ drops that weighting and is what people measure in practice. Example 1 in §3 calculates both. With the learning rate tuned for each batch size, the paper shows the loss improvement from one step is

$$
\Delta L_{\text{opt}}(B) = \frac{\Delta L_{\max}}{1 + B_{\text{noise}}/B},
$$

where $\Delta L_{\max}$ is the improvement an infinitely large batch (the exact gradient $G$) would give. Read the fraction $\frac{1}{1 + B_{\text{noise}}/B}$ as "how much of a perfect step you get":

- $B \ll B_{\text{noise}}$: the fraction is about $B/B_{\text{noise}}$. Doubling the batch nearly doubles progress per step. Larger batches are efficient.
- $B \gg B_{\text{noise}}$: the fraction is about $1$. Doubling the batch doubles the tokens per step and buys almost nothing. Larger batches are wasted compute.

$B_{\text{noise}}$ is close to the **critical batch size**: the best trade between number of steps (wall-clock time) and number of examples (compute). And because $\lVert G\rVert^2$ shrinks as the model approaches a minimum while $\operatorname{tr}(\Sigma)$ shrinks much more slowly, $B_{\text{simple}}$ **grows during training**. That growth is the whole reason for a batch ramp.

## 3. Worked examples by hand

### Example 1. Calculate the noise scale from four gradients

Each example gives one gradient with two components, one for each model parameter. Treat the four examples as equally likely. We'll calculate the noise scale twice to see how it changes during training.

| Example | Gradient early in training | Gradient late in training |
|---|---|---|
| 1 | $[1.1, 0.9]$ | $[1, -1]$ |
| 2 | $[0.9, 1.1]$ | $[-1, 1]$ |
| 3 | $[1.0, 1.2]$ | $[1.2, -0.8]$ |
| 4 | $[1.0, 0.8]$ | $[-0.8, 1.2]$ |

**Step 1. Find the mean gradient early in training.** Average each component down the early column.

$$
G = \left[\frac{1.1+0.9+1.0+1.0}{4},\ \frac{0.9+1.1+1.2+0.8}{4}\right] = [1, 1].
$$

The denominator of the noise scale is the squared length of this mean gradient, $\lVert G\rVert^2 = 1^2 + 1^2 = 2$.

**Step 2. Find the variance of each component.** Subtract its mean from each value, square the deviations, then average the four squares.

| Component | Deviations from its mean | Variance |
|---|---|---|
| First | $0.1, -0.1, 0, 0$ | $(0.01 + 0.01 + 0 + 0)/4 = 0.005$ |
| Second | $-0.1, 0.1, 0.2, -0.2$ | $(0.01 + 0.01 + 0.04 + 0.04)/4 = 0.025$ |

**Step 3. Calculate the early noise scale.** The numerator, $\operatorname{tr}(\Sigma)$, is simply the sum of the two per-parameter variances from Step 2.

$$
B_{\text{simple}} = \frac{0.005 + 0.025}{2} = 0.015.
$$

This is far below $1$. Even a single example points close to the mean gradient direction.

**Step 4. Find the mean gradient late in training.** Use the late column. The positive and negative components now mostly cancel.

$$
G = \left[\frac{1-1+1.2-0.8}{4},\ \frac{-1+1-0.8+1.2}{4}\right] = [0.1, 0.1].
$$

The squared length is now $\lVert G\rVert^2 = 0.1^2 + 0.1^2 = 0.02$.

**Step 5. Calculate the late variances.** Subtract $0.1$ from each component and average the squared deviations again.

| Component | Deviations from its mean | Variance |
|---|---|---|
| First | $0.9, -1.1, 1.1, -0.9$ | $(0.81 + 1.21 + 1.21 + 0.81)/4 = 1.01$ |
| Second | $-1.1, 0.9, -0.9, 1.1$ | $(1.21 + 0.81 + 0.81 + 1.21)/4 = 1.01$ |

**Step 6. Calculate the late noise scale.** Add the variances and divide by the new squared length.

$$
B_{\text{simple}} = \frac{1.01 + 1.01}{0.02} = 101.
$$

The individual gradients vary more, and their mean is much smaller. It now takes a batch of about $100$ for the noise in the batch average to be comparable to the squared mean gradient.

**What this example shows.** Early in training, any single example already points the right way, so a big batch adds almost nothing. Late in training, a single example is mostly noise, and you need to average about $100$ of them before the real direction shows up. That "about $100$" is a rough guide to where bigger batches stop paying off, not an exact optimum.

The takeaway: the right batch size is not fixed. It is small at the start and large later, which is why training runs ramp the batch up. The arithmetic (mean, variances, divide) is only how you get those two numbers.

#### Add curvature: from $B_{\text{simple}}$ to $B_{\text{noise}}$

$B_{\text{simple}}$ treats every parameter equally. The loss does not. Along some parameters it bends sharply, and a small wrong step there hurts a lot. Along others it is almost flat, and the same wrong step barely matters. $B_{\text{noise}}$ accounts for this by weighting both the noise and the signal by the curvature:

$$
B_{\text{noise}} = \frac{\operatorname{tr}(H\Sigma)}{G^\top H G}.
$$

$H$ is the **Hessian**, the matrix of second derivatives of the loss. Its diagonal entry $h_j$ says how sharply the loss bends along parameter $j$. Its off-diagonal entries say how pairs of parameters interact. To keep the arithmetic short, suppose the off-diagonal entries are zero. The formula then needs only one curvature $h_j$, one variance $\sigma_j^2$ and one mean gradient $G_j$ per parameter:

$$
B_{\text{noise}} = \frac{\sum_j h_j\,\sigma_j^2}{\sum_j h_j\,G_j^2}.
$$

**Step 7. Choose the curvatures.** The four gradients do not tell us the curvature, because it is a separate property of the loss. For this example, suppose $h_1 = 10$ (sharp) and $h_2 = 1$ (flat).

**Step 8. Calculate the early $B_{\text{noise}}$.** Take the means from Step 1 and the variances from Step 2, and multiply each by its curvature.

| Parameter | Curvature $h_j$ | Variance $\sigma_j^2$ | Weighted noise $h_j\sigma_j^2$ | Mean $G_j$ | Weighted signal $h_jG_j^2$ |
|---|---:|---:|---:|---:|---:|
| First | $10$ | $0.005$ | $0.05$ | $1$ | $10$ |
| Second | $1$ | $0.025$ | $0.025$ | $1$ | $1$ |
| **Sum** | | | $0.075$ | | $11$ |

$$
B_{\text{noise}} = \frac{0.075}{11} \approx 0.0068.
$$

This is less than half of $B_{\text{simple}} = 0.015$. The sharp parameter counts ten times as much as the flat one, and it happens to be the less noisy of the two.

**Step 9. Calculate the late $B_{\text{noise}}$.** Now use the means from Step 4 and the variances from Step 5.

$$
B_{\text{noise}} = \frac{10(1.01) + 1(1.01)}{10(0.1^2) + 1(0.1^2)} = \frac{11.11}{0.11} = 101.
$$

This equals $B_{\text{simple}}$. Late in training, both parameters have the same noise-to-signal ratio, $1.01/0.01 = 101$, so changing their weights changes nothing. The two noise scales differ only when the noise-to-signal ratio varies between parameters **and** the curvature does too.

#### How is this done on a real model?

With billions of parameters, $H$ is far too large to build or store. There are three practical options.

**1. Measure $B_{\text{simple}}$ instead.** This is the usual choice during training. It needs only gradient lengths at two batch sizes, which a multi-GPU run can collect almost for free (Example 3 shows how). McCandlish et al. report that the two noise scales typically differ by a small constant factor. $B_{\text{simple}}$ therefore shows how the noise scale grows, even when its exact value is off.

**2. Fit $B_{\text{noise}}$ from measured loss drops.** McCandlish et al. describe this method, and it never touches $H$. Freeze a checkpoint. For each of several batch sizes, compute a gradient, try a range of step sizes along it, and record the largest loss drop. Average over several batches, because one batch is noisy. Suppose the results are:

| Batch size $B$ | Best loss drop $\Delta L$ |
|---:|---:|
| $32$ | $0.01$ |
| $288$ | $0.03$ |

Take the formula from §2, $\Delta L = \Delta L_{\max}/(1 + B_{\text{noise}}/B)$, and turn both sides upside down. It becomes a straight line in $1/B$:

$$
\frac{1}{\Delta L} = \underbrace{\frac{1}{\Delta L_{\max}}}_{\text{intercept}} + \underbrace{\frac{B_{\text{noise}}}{\Delta L_{\max}}}_{\text{slope}}\cdot\frac{1}{B}.
$$

The two measurements give the slope and the intercept, and dividing one by the other cancels $\Delta L_{\max}$:

$$
\text{slope} = \frac{1/0.01 - 1/0.03}{1/32 - 1/288} = 2400,
\qquad
\text{intercept} = \frac{1}{0.01} - \frac{2400}{32} = 25,
\qquad
B_{\text{noise}} = \frac{2400}{25} = 96.
$$

In practice, you measure more than two batch sizes and fit the line through all of them. The many extra loss evaluations make this an occasional check on a checkpoint, not something to run at every step.

**3. Use Hessian-vector products.** Autograd can compute the vector $Hg$ directly, without ever building $H$, by differentiating the number $\nabla L \cdot g$ with $g$ held constant. This costs about as much as a few ordinary backward passes. The signal is then $G\cdot(HG)$, and the noise is the average of $g_i\cdot(Hg_i)$ over the examples, minus that signal.

Check it on the early gradients. With curvatures $10$ and $1$, example 1 gives $10(1.1^2) + 1(0.9^2) = 12.91$. The other three give $9.31$, $11.44$ and $10.64$.

$$
\text{noise} = \frac{12.91 + 9.31 + 11.44 + 10.64}{4} - 11 = 11.075 - 11 = 0.075.
$$

This matches the weighted noise in Step 8. On a real model, this route follows from the formula but is mainly a research diagnostic. It needs an extra Hessian-vector product for every gradient sampled. The true $G$ is also unknown, so it must be estimated from a large batch, and any noise left in that estimate inflates the signal. Finally, the loss of a neural network can curve downward in some directions, so $G^\top H G$ can come out near zero or negative, and the ratio then stops being meaningful.

Whichever way you obtain it, the noise scale is a single number. Example 2 turns that number into a percentage: how much of a perfect step a given batch size buys.

### Example 2. Compare two batch sizes

**Step 1. Choose the batches and the quantity to compare.** Going from $B=32$ to $B=512$ uses $512/32=16$ times as many tokens per step. From §2, the fraction of an ideal full-gradient step's progress is

$$
f(B) = \frac{1}{1+B_{\text{noise}}/B} = \frac{B}{B+B_{\text{noise}}}.
$$

**Step 2. Calculate the early gain.** Suppose $B_{\text{noise}}=10$.

- With $32$ examples, $f(32)=32/42\approx 0.76$.
- With $512$ examples, $f(512)=512/522\approx 0.98$.

Divide the larger batch's progress by the smaller batch's progress. The gain is $(512/522)/(32/42)\approx 1.29$ times as much progress per step.

**Step 3. Calculate the late gain.** Now suppose $B_{\text{noise}}=500$.

- With $32$ examples, $f(32)=32/532\approx 0.06$.
- With $512$ examples, $f(512)=512/1012\approx 0.51$.

The gain is now $(512/1012)/(32/532)\approx 8.4$. The same $16$-fold increase in tokens buys much more progress per step late in training, which explains the incentive to start small and ramp up.

**Step 4. Weigh the gain against its cost.** A gain above $1$ does not by itself make the bigger batch worth it, because the bigger batch costs $16$ times as many tokens per step. Ask instead: how many small steps do the same work as one big step?

- Early ($B_{\text{noise}}=10$): $1.29$ small steps match one big step. That is $1.29 \times 32 \approx 41$ examples against $512$, so the big batch spends about $12$ times more compute for the same progress and saves only a fraction of a step.
- Late ($B_{\text{noise}}=500$): $8.4$ small steps match one big step. That is $8.4 \times 32 \approx 269$ examples against $512$, so the big batch costs only about $2$ times more compute and finishes the work in $8.4$ times fewer steps.

Early, the big batch mostly burns compute. Late, it trades a little extra compute for a large saving in steps, and fewer steps means less wall-clock time. That is a good trade. The early $1.29\times$ is worth paying for only if you have idle GPUs and care only about finishing sooner.

**So is there an optimal batch size?** Only once you say what you are optimizing. Two costs pull in opposite directions: the number of steps (wall-clock time) and the number of examples (compute). A smaller batch always uses fewer examples in total, so if compute were all that mattered, the best batch would be tiny. A bigger batch always needs fewer steps, so if time were all that mattered, the best batch would be huge. McCandlish et al. show the two costs lie on a fixed trade-off curve, and a batch equal to $B_{\text{noise}}$ sits at its balanced point: about $2$ times the minimum possible steps and about $2$ times the minimum possible compute. That is why $B_{\text{noise}}$ is called the **critical batch size** and why runs aim for it. It is the best compromise when time and compute matter equally, not a universal optimum. It is also a moving target, because $B_{\text{noise}}$ grows during training.

### Example 3. Estimate the noise scale during one training run

Choose a starting batch of **64 examples per optimizer update**. With 16 GPUs and an even split, each GPU gets 4 examples. You already know both sizes before training starts. What you learn from the data is how much the 16 local gradients agree.

Imagine the model has just one weight, so each GPU reports a single number, its mean gradient over 4 examples. Consider two possible outcomes for the same batch sizes.

| Gradients reported by the 16 GPUs | Average of the squares | Square of the average |
|---|---:|---:|
| All report $+1$ | $1$ | $1$ |
| Eight report $+1$, eight report $-1$ | $1$ | $0$ |

In the first row, averaging preserves the update. In the second, the local updates cancel. The GPU count tells you how many gradients get averaged. The gap between the last two columns tells you how much they disagree.

**Where do the two readings come from?** Keep the same 64 examples and 16 GPUs. This time imagine the model has two weights. Each GPU now reports a pair of numbers, one mean gradient per weight over its 4 examples. For this worked step, suppose 10 GPUs report $(1,+1)$ and the other 6 report $(1,-1)$. In a real step, the backward pass supplies these pairs. Let's calculate the same two columns as in the table.

1. **Average of the squared lengths.** Every GPU's pair has squared length $1^2+1^2=2$ or $1^2+(-1)^2=2$. The average of those 16 readings is therefore $2$. Call this reading $q_4$. The **4** tells you how many examples went into each gradient **before you squared it**.
2. **Squared length of the average.** Average the same 16 pairs, one weight at a time. For the first weight, every GPU reports $1$, so the mean is $1$. For the second, the mean is $(10-6)/16=1/4$. The optimizer uses the resulting gradient $(1,1/4)$ for its update. Its squared length is $1^2+(1/4)^2=1+1/16=1.0625$. Call this reading $q_{64}$ because all **64** examples went into the gradient **before you squared it**.

So $q$ is just a label for a reading. The batch split gives us the subscripts $4$ and $64$. The gradients give us the values $2$ and $1.0625$. Here the gap comes entirely from the second weight, where the positive and negative gradients partly cancel.

**What do the readings tell us about noise?** Section 2 gives the expected squared length of a batch gradient as $S+V/B$. Here $B$ counts examples, $S=\lVert G\rVert^2$ is the signal (the squared length of the true mean gradient), and $V=\operatorname{tr}(\Sigma)$ is the total per-example variance (the noise summed over the weights). Averaging $B$ independently sampled examples leaves a noise contribution of $V/B$. Both readings come from the same model weights, so they share the same $S$ and $V$. Plug each reading into the formula with its own batch size (McCandlish et al., Appendix A.1). We use $\approx$ because a single step gives measured values for a formula that holds on average.

$$
2.0 \approx S+V/4, \qquad 1.0625 \approx S+V/64.
$$

Subtract the equations to cancel $S$, then substitute the variance estimate into the first equation.

$$
\widehat V=\frac{2.0-1.0625}{1/4-1/64}=\frac{0.9375}{0.234375}=4,
\qquad
\widehat S=2.0-\frac{4}{4}=1.
$$

The estimated noise scale is $\widehat B_{\text{simple}}=\widehat V/\widehat S=4/1=4$ examples. The second reading checks out because $1+4/64=1.0625$. The **4 examples per GPU** came from $64/16$. The **noise scale of 4 examples** came from the gradients. Their equality is a coincidence.

**Use the estimate in an adaptive training loop.**

1. Start at the chosen global batch of 64 and train normally. On each step you measure, use that step's local and global readings to estimate $V$ and $S$ as above.
2. Keep separate running averages of $\widehat V$ and $\widehat S$ over recent steps. A single step is noisy. Divide the smoothed variance by the smoothed signal to estimate the current noise scale.
3. Under a step-doubling rule, compare that ratio with the **current global batch**. An estimate of 4 keeps the batch at 64. If the smoothed estimate later reaches 90, double to 128 for subsequent updates. Each GPU can still handle 4 examples at a time by accumulating two groups before the update ($16\times 4\times 2=128$). Continue measuring with local groups of 4 and a global batch of 128, and compare future estimates with 128.

## 4. The schedule

Real runs use one of two shapes. Both are **publicly documented**:

- **Linear ramp in tokens.** GPT-3 (Brown et al. 2020, Appendix B) increases the batch linearly from 32k tokens to the full batch (3.2M tokens for the 175B model) over the first 4–12 billion tokens, depending on model size.
- **Step doubling.** Gopher (Rae et al. 2021) increases its batch from 3M to 6M tokens partway through training. Llama 3 405B (2024) starts at 4M tokens with 4,096-token sequences, doubles to 8M after 252M tokens (switching to 8,192-token sequences), and doubles again to 16M after 2.87T tokens. DeepSeek-V3 (2024) grows its batch from 3,072 to 15,360 sequences over the first 469B tokens. Merrill et al. (2025, AI2) measure the critical batch size during OLMo training and double the batch each time it has grown past the current one.

Not every run does this: LLaMA 1 and 2, for example, used a fixed 4M-token batch. Whether a run ramps is a design choice, not a requirement like learning-rate warmup.

The linear version, written like the learning-rate formula. Let $n$ be the number of tokens seen so far, $B_0$ the starting batch, $B_{\text{final}}$ the full batch (both in sequences), $R$ the ramp length in tokens, and $k$ the **granularity**:

$$
B(n) = \begin{cases}
\operatorname{clamp}\!\Big(k\Big\lfloor \tfrac{1}{k}\big(B_0 + (B_{\text{final}} - B_0)\,\tfrac{n}{R}\big)\Big\rfloor,\ B_0,\ B_{\text{final}}\Big) & n < R\\[1ex]
B_{\text{final}} & n \ge R
\end{cases}
$$

Why round down to a multiple of $k$? Because a batch is not one tensor. It is built from **micro-batches** of $b$ sequences — the most that fits in one GPU's memory — on each of $W$ GPUs, summed over $G$ accumulation steps (Module 7 builds this): $B = b \cdot G \cdot W$. The micro-batch $b$ is fixed by memory, so the only knob that changes during a ramp is $G$, and $B$ must be a multiple of $k = b\cdot W$.

**Worked table.** Sequences of $1{,}024$ tokens, micro-batch $b = 8$ on one GPU (so $k = 8$), ramp from $B_0 = 8$ to $B_{\text{final}} = 64$ sequences over $R = 1{,}000{,}000$ tokens:

| tokens seen $n$ | raw $B_0 + 56\cdot n/R$ | rounded down to $\times 8$ | accumulation $G = B/8$ | tokens per step |
|---|---|---|---|---|
| $0$ | $8$ | $8$ | $1$ | $8{,}192$ |
| $250{,}000$ | $22$ | $16$ | $2$ | $16{,}384$ |
| $500{,}000$ | $36$ | $32$ | $4$ | $32{,}768$ |
| $750{,}000$ | $50$ | $48$ | $6$ | $49{,}152$ |
| $\ge 1{,}000{,}000$ | — | $64$ | $8$ | $65{,}536$ |

Train on $4{,}194{,}304$ tokens ($= 64$ full batches). Without a ramp that is $64$ steps of $64$ sequences. With the ramp it is $95$ steps: $47$ steps during the ramp (18 at batch 8, 9 at 16, 6 at 24, 4 at 32, 4 at 40, 3 at 48, 3 at 56) consume about $1.06$M tokens, which the fixed batch would have spent in only about $16$ steps. Same tokens, same compute, about $31$ more optimizer updates, all of them in the phase where small batches lose almost nothing (§3). That is the trade: **more steps for the same compute, early, where they are cheap in quality.**

## 5. Tensor shapes, dtype, device

The schedule itself is plain Python `int` arithmetic, like the learning-rate schedule. The tensors it controls:

- Each micro-batch `x, y`: shape `(b, T)` = `(8, 1024)`, dtype `int64` token ids, on the training device. **This never changes during the ramp**, so peak activation memory never changes either.
- What changes is how many micro-batches feed one optimizer step, $G$: $1$ at the start, $8$ at the end in the table above. Gradients are accumulated in each parameter's `.grad` (same shape and dtype as the parameter, e.g. `float32`) across the $G$ backward passes.
- For the noise-scale estimate, the per-example gradients in §3 form a `(B, P)` matrix (examples × parameters). That is exactly what you never materialize for a real model; the two-batch-size estimator only needs two scalars, $\lVert G_{B_{\text{small}}}\rVert^2$ and $\lVert G_{B_{\text{big}}}\rVert^2$.

## 6. The from-scratch implementation

`code/src/llmre/optim/batch_schedule.py`:

```python
def batch_size_at(tokens_seen, start_batch, final_batch, ramp_tokens, granularity=1):
    if start_batch % granularity or final_batch % granularity:
        raise ValueError("start_batch and final_batch must be multiples of granularity")
    if tokens_seen >= ramp_tokens:
        return final_batch
    raw = start_batch + (final_batch - start_batch) * tokens_seen / ramp_tokens
    rounded = int(raw // granularity) * granularity   # whole micro-batches only
    return max(start_batch, min(final_batch, rounded))

def grad_accum_for(batch_size, micro_batch_size, world_size=1):
    per_step = micro_batch_size * world_size          # sequences per accumulation step
    if batch_size % per_step:
        raise ValueError(f"batch_size {batch_size} is not a multiple of {per_step}")
    return batch_size // per_step                     # G

def gradient_noise_scale(g_small_sq, g_big_sq, b_small, b_big):
    g_sq = (b_big * g_big_sq - b_small * g_small_sq) / (b_big - b_small)       # |G|^2
    trace_sigma = (g_small_sq - g_big_sq) / (1.0 / b_small - 1.0 / b_big)     # tr(Sigma)
    return g_sq, trace_sigma, trace_sigma / g_sq                              # B_simple
```

```python
for n in [0, 250_000, 500_000, 750_000, 1_000_000]:
    b = batch_size_at(n, 8, 64, 1_000_000, granularity=8)
    print(n, b, grad_accum_for(b, micro_batch_size=8))
# 0         8  1
# 250000   16  2
# 500000   32  4
# 750000   48  6
# 1000000  64  8

print(gradient_noise_scale(2.0, 1.0625, 4, 64))   # (1.0, 4.0, 4.0)
```

The same file has `plan_batch_ramp(...)`, which simulates the whole run and returns one row per step (step, tokens seen, batch, $G$, tokens). Print it before you launch: it is how the $95$-step count above was produced. The tests `test_batch_ramp_schedule_and_accumulation` and `test_gradient_noise_scale_recovers_known_value` check the worked table, the step count, and that the estimator recovers a known noise scale from synthetic per-example gradients.

Inside the training loop from 03.3 §5, the ramp only changes how many micro-batches you accumulate. `clip_grad_norm_` and `cosine_warmup_lr` are the functions you built in 03.3. Two things must switch from *steps* to *tokens*:

```python
tokens_seen = 0
while tokens_seen < total_tokens:
    B = batch_size_at(tokens_seen, B0, B_final, ramp_tokens, granularity=b * world)
    G = grad_accum_for(B, micro_batch_size=b, world_size=world)
    opt.zero_grad()
    for _ in range(G):
        x, y = get_batch()                        # (b, T) int64 — fixed shape
        loss = compute_loss(model, x, y)
        (loss / G).backward()                     # divide by THIS step's G
    clip_grad_norm_(model.parameters(), 1.0)
    # The lr schedule is now a function of tokens, not steps (W_tok, T_tok in tokens).
    opt.lr = cosine_warmup_lr(tokens_seen, W_tok, T_tok, max_lr, min_lr)
    opt.step()
    tokens_seen += B * seq_len
```

- **Divide by the current $G$.** Each micro-batch loss is a mean over $b$ sequences. Summing $G$ of them and dividing by $G$ gives the mean over all $B$ sequences, so the gradient has the same scale at every batch size.
- **Schedule the learning rate in tokens.** With a fixed batch, "step 100" and "6.5M tokens" mean the same thing. With a ramp they do not: the first 100 steps of the table's run cover about $4.5$M tokens instead of $6.6$M. GPT-3 states its learning-rate warmup (375M tokens) and decay in tokens for this reason. `cosine_warmup_lr` does not care about units, so pass it tokens and token-valued $W$ and $T$.
- **Checkpoint `tokens_seen`.** It is now part of the training state. Resume without it and the run restarts its ramp at the small batch.

<div class="callout pt"><p>Neither <code>torch.optim</code> nor <code>torch.utils.data.DataLoader</code> has a batch ramp: a DataLoader's batch size is fixed when you build it. Production training frameworks implement it the way above, by varying the number of accumulated micro-batches per step; Megatron-LM, for example, has a <code>--rampup-batch-size</code> option. In a hand-written loop it is the few lines shown.</p></div>

## 7. Should the learning rate change when the batch grows?

A larger batch gives a less noisy gradient, which can tolerate a larger step. Two rules of thumb exist: scale $\eta$ linearly with $B$ (common for SGD) or with $\sqrt{B}$ (common for Adam). What is documented:

- **Merrill et al. (2025)** raise the base learning rate by $\sqrt{2}$ each time they double the batch (square-root rule), and report slightly better loss than the original OLMo run with 43% fewer gradient steps.
- **GPT-3** describes its batch ramp and its learning-rate schedule separately and does not say the learning rate was rescaled during the ramp.
- **Smith et al. (2017)** show the link from the other side: for SGD the gradient noise depends on the ratio $\eta/B$, so *increasing the batch size* during training can replace *decaying the learning rate*, reaching the same accuracy in fewer steps.

So: **publicly documented** that both choices have been used; **reasonable practice** to rescale $\eta$ with $\sqrt{B}$ under Adam when the batch jumps by a large factor, and to watch the loss and gradient norm right after each jump.

## 8. Cost

- **Memory.** Each GPU finishes the backward pass for one micro-batch before loading the next. That pass frees its saved activations and adds its gradients to the same parameter buffers. Going from $G=1$ to $G=8$ therefore keeps peak activation memory about the same even though eight times as many tokens contribute to the update.
- **Throughput.** At $G=8$, each GPU processes eight micro-batches per optimizer update. That takes about eight times as long as one micro-batch when forward and backward passes dominate, but it also processes eight times as many tokens. Tokens per second per GPU therefore stay roughly steady. Gradient clipping and the optimizer update happen only once per group, so their cost per token falls as $G$ grows.
- **Minimum starting batch.** With $b$ sequences per micro-batch and $W$ GPUs, one micro-batch on every GPU already consumes $bW$ sequences. For example, with $b=8$ and $W=4$, the smallest global batch is 32 sequences, and each extra accumulation round adds another 32. To start at 16, you would need smaller micro-batches or fewer active GPUs. This limit follows from the loop in §6.
- **Benefit.** In the single-GPU example, 64 sequences buy eight weight updates at $G=1$ or one update at $G=8$. Early in training, when averaging more examples adds little progress per update (§3), those extra chances to adjust the weights can help the model reach a target loss with fewer tokens. Later, a larger batch gives a less noisy gradient and allows fewer updates per token. Merrill et al. report slightly better loss than their fixed-batch OLMo run with 43% fewer optimizer steps. The compute savings depend on how many tokens each step processes.

<div class="callout paper"><p><strong>Read:</strong> McCandlish et al. 2018, <a href="https://arxiv.org/abs/1812.06162">An Empirical Model of Large-Batch Training</a>. Read §2 (the noise scale, eqs. 2.7–2.11) and Appendix A.1 (the two-batch-size estimator); skim the per-task experiments. Then Merrill et al. 2025, <a href="https://arxiv.org/abs/2505.23971">Critical Batch Size Revisited</a>, for a modern LLM measurement and a batch-warmup recipe. Optional: Smith et al. 2017, <a href="https://arxiv.org/abs/1711.00489">Don't Decay the Learning Rate, Increase the Batch Size</a>. Sources for §4: <a href="https://arxiv.org/abs/2005.14165">GPT-3</a> Appendix B, <a href="https://arxiv.org/abs/2112.11446">Gopher</a> §3.2, <a href="https://arxiv.org/abs/2407.21783">Llama 3</a> §3.4.1, <a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3</a> §4.2. Checked 2026-11-14.</p></div>

## 9. Code this after reading

Run `code/experiments/noise_scale_toy.py` (CPU, a few seconds). It trains a linear regression with SGD and measures $B_{\text{simple}}$ with the two-batch-size estimator at several points:

```text
step    0  loss  14.5636  |G|^2   29.2846  tr(Sigma)    431.42  B_simple      14.7
step   25  loss   1.3251  |G|^2    2.3543  tr(Sigma)     46.73  B_simple      19.9
step   50  loss   0.2241  |G|^2    0.2000  tr(Sigma)      7.32  B_simple      36.6
step  100  loss   0.1254  |G|^2    0.0023  tr(Sigma)      4.12  B_simple    1768.9
step  300  loss   0.1248  |G|^2    0.0022  tr(Sigma)      3.85  B_simple    1778.2
```

Both $\lVert G\rVert^2$ and $\operatorname{tr}(\Sigma)$ fall, but the signal falls far faster, so the noise scale grows about 100× as the loss approaches its floor. Then change it: add a batch ramp to the SGD loop (start at 8, grow to 256) and compare the loss after the same number of *examples* against fixed batches of 8 and 256.

## 10. Common mistakes

- **Learning-rate schedule still in steps.** Warmup and cosine decay end at a different point in training than planned. Use tokens.
- **Dividing the loss by a fixed $G$.** Divide by the current step's $G$, or the gradient's scale jumps every time the batch grows.
- **Batch not a multiple of $b\cdot W$.** The last accumulation step is a partial micro-batch or the batch silently differs across GPUs. Round down to the granularity.
- **Not saving `tokens_seen`.** A resumed run drops back to the starting batch.
- **Ramping the micro-batch instead of $G$.** Growing $b$ changes peak memory mid-run and can OOM hours into training. Keep $b$ fixed.

## Exercise

A run uses 4 GPUs with micro-batch $b = 4$ sequences each, and ramps the global batch linearly from $16$ to $128$ sequences over $2{,}000{,}000$ tokens. After $1{,}300{,}000$ tokens, what batch size does `batch_size_at` return, and how many accumulation steps $G$ does each GPU run?

<details><summary>Hint</summary>

The granularity is $b\cdot W$. Compute the raw linear value first, then round it down.

</details>

<details><summary>Stronger hint</summary>

Granularity $k = 4\cdot 4 = 16$. Raw value $= 16 + (128 - 16)\cdot 1.3/2.0$. Round down to a multiple of $16$, then $G = B/(b\cdot W)$.

</details>

<details><summary>Solution</summary>

Raw $= 16 + 112\cdot 0.65 = 88.8$. Rounded down to a multiple of $16$: $80$. Then $G = 80/16 = 5$: each of the 4 GPUs runs 5 micro-batches of 4 sequences ($4\cdot 5\cdot 4 = 80$). Check in code: `batch_size_at(1_300_000, 16, 128, 2_000_000, 16)` → `80`, `grad_accum_for(80, 4, 4)` → `5`.

</details>

## Debugging exercise

You add a batch ramp ($8 \to 64$ sequences, micro-batch $8$) to a working loop. The loss curve looks fine, but the logged pre-clip gradient norm climbs in a staircase: it jumps up each time the batch size changes and stays there, ending about $8\times$ higher than in the old run. Clipping now triggers on every step late in training. The accumulation code is:

```python
G = grad_accum_for(B, micro_batch_size=8)
for _ in range(G):
    x, y = get_batch()
    compute_loss(model, x, y).backward()
```

What is wrong, why does the loss still look fine, and what is the fix?

<details><summary>Hint</summary>

What is the gradient of a *sum* of $G$ mean losses, compared with the gradient of their mean?

</details>

<details><summary>Solution</summary>

The loss is never divided by $G$, so `.grad` holds the *sum* of $G$ micro-batch gradients instead of their mean: $G$ times too large. $G$ grows from $1$ to $8$ during the ramp, which is exactly the staircase. The loss looks fine because Adam divides by $\sqrt{\hat v}$, which cancels a constant gradient scale (03.2), so the update barely changes. But clipping now acts on the inflated norm and fires constantly, and every batch jump mixes old and new scales in $\hat m$ and $\hat v$ for a while. SGD would have taken $8\times$ larger steps and probably diverged. Fix: `(compute_loss(model, x, y) / G).backward()` with the current step's $G$.

</details>

## Check yourself

<details><summary>Why can a run use a small batch early in training without losing much, but not late?</summary>

Early, per-example gradients mostly agree, so the gradient noise scale $B_{\text{simple}} = \operatorname{tr}(\Sigma)/\lVert G\rVert^2$ is small and a small batch already gives nearly the true direction. As the loss falls, $\lVert G\rVert^2$ shrinks much faster than $\operatorname{tr}(\Sigma)$, so the noise scale grows and a larger batch is needed to average the noise away.

</details>

<details><summary>With $B_{\text{noise}} = 100$, what fraction of a perfect step do you get at $B = 100$ and at $B = 1000$?</summary>

$\frac{1}{1 + 100/100} = 0.5$ and $\frac{1}{1 + 100/1000} \approx 0.91$. Ten times the tokens per step for under twice the progress: past $B_{\text{noise}}$, extra batch is mostly wasted.

</details>

<details><summary>During a batch ramp, which part of the batch changes: the micro-batch size, the number of accumulation steps, or the number of GPUs? Why?</summary>

The number of accumulation steps $G$. The micro-batch $b$ is set by GPU memory, and changing it mid-run would change peak memory and could OOM; the number of GPUs is fixed for the job. $B = b\cdot G\cdot W$, so $G$ is the knob.

</details>

<details><summary>Why should the learning-rate schedule be expressed in tokens when the batch ramps?</summary>

With a fixed batch, steps and tokens are proportional, so it does not matter. With a ramp, early steps consume fewer tokens than late ones, so a warmup of $W$ steps covers fewer tokens than planned and the cosine decay ends at a different point in training. Tokens are the unit that stays meaningful.

</details>

## Next

You now have the full optimization toolkit: the update rule and momentum (03.1), adaptive per-parameter scaling and decoupled weight decay in AdamW (03.2), the warmup + cosine schedule with gradient clipping that keep a real run stable (03.3), and the batch ramp that large runs use to spend their early tokens well (this lesson). Every training loop for the rest of the course uses exactly these pieces.

Continue to [03.5 · Muon: orthogonalized momentum for weight matrices](lessons/module-03/lesson-05.md), then on to tokenization in [04.1 · Characters, bytes, Unicode, the vocab problem](lessons/module-04/lesson-01.md).
