# 16.4 · GRPO when the generator and trainer disagree

<div class="prereq">
<p><strong>Prerequisites:</strong> the GRPO ratio $\rho = \pi_\theta / \pi_{\text{old}}$ and its clip from <a href="#/lessons/module-16/lesson-01">16.1 · From PPO to GRPO</a>; the RLVR loop from <a href="#/lessons/module-16/lesson-02">16.2 · RLVR &amp; verifiable rewards</a>; the KL penalty and the log-ratio estimator from <a href="#/lessons/module-15/lesson-02">15.2 · Using the reward model: policy gradient &amp; PPO</a>; floating-point non-associativity and <code>torch.use_deterministic_algorithms</code> from <a href="#/lessons/module-07/lesson-03">07.3 · Checkpointing, resuming, seeds, reproducibility</a>; bf16 from <a href="#/lessons/module-08/lesson-03">08.3 · Profiling &amp; mixed precision</a>; temperature and top-k/top-p sampling from <a href="#/lessons/module-06/lesson-03">06.3 · Generation</a>.</p>
<p><strong>You will learn:</strong> why the inference engine that samples rollouts and the trainer that updates the policy assign <em>different</em> probabilities to the same tokens with the same weights; why a request's numbers can depend on which other requests share its batch (<strong>batch variance</strong>), and how <strong>batch-invariant</strong> kernels remove that; how to <strong>measure</strong> the mismatch (log-ratio statistics, the K3 KL estimator, sequence-level ratios); how to <strong>correct</strong> for it with truncated importance sampling (TIS), sequence-level weights and rejection masks, in the "decoupled" three-policy form of PPO/GRPO; and, on an exactly solvable toy, what goes wrong if you do neither. Code: <code>llmre.rl.mismatch</code>.</p>
<p><strong>Why this matters for ML:</strong> every production RL stack for LLMs (verl, slime, OpenRLHF, TorchTitan's TitanRL, the Qwen team's) separates generation from training, because generation dominates the cost and needs a serving engine. Since 2025 the mismatch between the two has been documented as a cause of unstable or collapsing RL runs. When your rewards differ from a baseline, you need to know whether you changed the algorithm or the numbers.</p>
</div>

<div class="hw">
<p><strong>Hardware track:</strong> CPU-only is enough. <code>tests/test_rl_mismatch.py</code> (16 tests) runs in about a second; <code>experiments/rl_mismatch.py</code> runs in about 3 seconds on a laptop CPU, under 200 MB RAM, 0 GPU-hours. Everything is a toy: a 64×50 "LM head" and a 4-armed bandit. Measuring the real mismatch between vLLM and a training framework needs a GPU, both stacks and a real model (e.g. one 24 GB GPU for a 1.5B model). That is not needed here; the mechanism is the same.</p>
</div>

Go back to “3 + 4” in [16.1](lessons/module-16/lesson-01.md). The model samples several answers. The checker gives “7” a reward of one. If some answers in the group were wrong, “7” earns a positive advantage, so GRPO takes a step that makes it more likely. In [16.2](lessons/module-16/lesson-02.md) you repeated that loop with fresh groups. In [16.3](lessons/module-16/lesson-03.md) you used a verifier to decide which generated answers to keep.

Now suppose the checker works perfectly, but you change how the answers are generated. To collect more answers per second, you move generation into a separate program. It reports that “7” had probability **0.20** when it drew the answer. Before any training step, the training program loads the same weights, sees the same prompt, and assigns “7” probability **0.25**. Which number belongs in the update?

You need both. The first tells you how often “7” gets into your training data. The second tells you where the trainer started, so you can measure how much it learns from that data. In the earlier toy one number did both jobs. Here we will follow one answer from generation to update, measure the gap, and work out how much that answer should count. The experiments run on CPU.

## 1. Intuition: two programs, one set of weights

The **inference engine** runs the model to generate answers, often serving many prompts together in a batch. Each answer sampled from the policy is a **rollout**. The **trainer** receives those answers and their rewards, runs the model over the recorded tokens, and updates the weights. Running the model on a recorded answer means asking “what probability would I give this token after this prefix?” at each position. There is no second draw.

How could these programs get 0.20 and 0.25? One explanation you can check immediately is **temperature**. Before drawing a token, the engine may divide the model’s raw scores (its *logits*) by a temperature and apply softmax. If the trainer applies softmax directly, it answers a different probability question. The same issue arises with **top-k** or **top-p** sampling, where the engine keeps a subset of tokens, sets the other probabilities to zero, and rescales the survivors to sum to one. [Review sampling in 6.3](lessons/module-06/lesson-03.md).

Even with identical sampling settings, there are several places to look.

- **Arithmetic order.** Computing a logit involves summing many products. A kernel (the routine that performs the operation) may break a long sum into chunks and add their partial sums. Floating-point arithmetic rounds each intermediate result, so changing the grouping can change the answer. Section 3 works through three numbers by hand.
- **Who shares the batch.** A serving engine can choose the chunk size from the batch shape. A prompt run alone may then get a slightly different score when run alongside 63 others. This dependence on the batch is called **batch variance**. A **batch-invariant** kernel keeps each request’s result the same across those layouts.
- **Precision and implementation.** A generator using 8-bit floating point (FP8) rounds differently from a trainer using 16-bit bfloat16 (bf16). Two attention kernels can also round differently at the same precision. In a mixture-of-experts model, a small change can even switch which expert processes a token.
- **When the weights were copied.** If generation continues while the trainer updates, some answers come from an earlier checkpoint. This is **policy lag**, or **staleness**. It produces the same bookkeeping problem through a different cause.

There are three distinct checks you can run. Repeat the same batch twice to test **determinism** under fixed conditions. Move one request into a different batch to test **batch invariance**. Finally, score the same recorded tokens in both programs to test **engine–trainer agreement**. Only that last comparison directly answers our question about “7”.

### The whole training loop

- **Start with matching weights.** The inference engine and the trainer each load a copy of the model. If we use the reference penalty from 16.1, we also keep a frozen copy of the starting model for that comparison.
- **Generate answers.** The engine draws several answers per prompt. It saves each token and the probability it gave that token. For “3 + 4”, suppose it draws “7” with probability 20%.
- **Grade the answers.** The verifier gives each answer a reward. GRPO compares rewards within the group. If “7” scores above the group average, it gets a positive advantage.
- **Save the trainer’s starting probabilities.** Before learning, the trainer scores the same recorded tokens. Suppose it gives “7” 25%. That 25% is the baseline for this batch. Comparing it with the engine’s 20% tells us how much to adjust this token’s contribution.
- **Take the first learning step.** The trainer scores “7” again. It still gets 25%, but this time it tracks how that number depends on its weights. It computes the GRPO update from the batch, and the optimizer changes the trainer’s weights.
- **Repeat for the chosen number of passes.** On another pass, the trainer might give “7” 27.5%. It compares 27.5% with the saved 25% to measure how much it has changed. Both starting numbers stay fixed for this batch.
- **Sync and start a fresh batch.** The trainer copies its updated weights to the inference engine. The engine generates fresh answers, and the trainer records a new baseline for them. The optional reference copy stays frozen throughout training.

## 2. Mathematics

### 2.1 Three policies

A **policy** gives probabilities to the possible next tokens. Follow the sampled answer “7” through one batch. Each row answers the same question at a particular moment. *Given this prompt, how likely is “7”?*

| Step | Who answers | Name | Symbol | Probability of “7” | Changes while we train on this batch? |
|---|---|---|---|---|---|
| 1 | Engine, when it draws | **Behavior policy** | $\mu$ | 0.20 | No, saved once |
| 2 | Trainer, before learning | **Proximal policy** | $\pi_{\text{old}}$ | 0.25 | No, saved once |
| 3 | Trainer, while learning | **Current policy** | $\pi_\theta$ | 0.25, then perhaps 0.275 | Can change after each optimizer step |

Row 1 is the engine’s copy. Rows 2 and 3 are the same trainer. Only row 3 carries a gradient, because $\theta$ are the weights being trained. The other two probabilities are saved numbers. The optional frozen reference has a separate role outside this table.

Why keep all three? Because we compare neighbouring rows, and each comparison answers a different question:

| Compare | Question | Ratio for “7” |
|---|---|---|
| Row 2 with row 1 | How much did the two programs disagree before any learning? | $\rho = \pi_{\text{old}}/\mu = 0.25/0.20 = 1.25$ |
| Row 3 with row 2 | How much has the trainer changed the probability of “7” since this batch started? | $r = \pi_\theta/\pi_{\text{old}}$ |

We first compute the GRPO ratio $r$ **before the first weight update**. Row 3 gives 0.25 and row 2 holds the saved 0.25, so $r=1$. The trainer uses row 3 to compute the gradient, then the optimizer changes the weights. If we use this batch again and row 3 now gives 0.275, $r=0.275/0.25=1.10$. The mismatch ratio $\rho$ stays at 1.25 because rows 1 and 2 are both saved.

What does 1.25 tell us to do? In 100 draws the engine produces about 20 sevens on average, while the trainer’s starting policy would produce about 25. Sevens are underrepresented in our data, so we count each one as 1.25 sevens: $20 \times 1.25 = 25$.

When the next batch of answers arrives, all three are measured again. The **reference policy** from 16.1 is something else: a frozen copy of the original model, used only for the optional penalty on drifting away from it across the whole training run.

For a multi-token answer $o$, use the **same row 2 ÷ row 1 ratio**, one token at a time. Suppose the answer consists of two tokens, “Answer” and “7”. At position $t=1$, both programs score “Answer” given the prompt. At $t=2$, both score “7” given the prompt **and “Answer”**. In the formula, $o_t$ is the token being scored and $s_t$ is its **prefix**, everything the model has seen before that token. In log space, the division becomes a subtraction.

$$
\rho_t = \frac{\pi_{\text{old}}(o_t\mid s_t)}{\mu(o_t\mid s_t)}, \qquad
\log\rho_t = \log\pi_{\text{old}}(o_t\mid s_t)-\log\mu(o_t\mid s_t).
$$

The **rollout distribution** is the set of next-token probabilities the engine uses to draw an answer. If, at every prefix the engine can reach, the trainer before its first update gives **every possible next token** the same probability the engine gives it, the batch is **on-policy** at collection. Every sampled token then has $\rho_t=1$. In our “7” example the engine gave it 0.20 and the trainer gave it 0.25. The sample came from a different policy than the trainer’s starting policy. That is what **off-policy** means here.

### 2.2 Why the uncorrected gradient is wrong

**What reward would the trainer’s current policy earn on average?** For “3 + 4”, suppose it gives “7” a 25% chance. The verifier awards one point for “7” and zero for every other answer. The expected reward per attempt is $0.25\times1+0.75\times0=0.25$. For a general reward function, we write that average as

$$
J(\theta)=\mathbb E_{o\sim\pi_\theta}[R(o)].
$$

Read $o\sim\pi_\theta$ as “draw an answer $o$ using the model with weights $\theta$.” The verifier gives that answer reward $R(o)$. The expectation $\mathbb E$ averages those rewards according to how often this model would draw each answer.

**Which change to the weights would raise that average?** From 15.2, the gradient of expected reward is

$$
\nabla_\theta J=\mathbb E_{o\sim\pi_\theta}[R(o)\,\nabla_\theta\log\pi_\theta(o)].
$$

For “7”, $\nabla_\theta\log\pi_\theta(7)$ points in a direction that makes “7” more likely. Its reward is one, so we keep that contribution. For “6”, the reward is zero, so its contribution to this formula is zero. Averaging gives $0.25\,\nabla_\theta\log\pi_\theta(7)$. We have calculated a direction. The optimizer changes the weights afterward.

Now draw the answers with the engine. It gives “7” a 20% chance, so a plain average of its samples would give the useful direction a coefficient of 0.20 in expectation. We want 0.25. Each time the engine draws “7”, multiply its contribution by $0.25/0.20=1.25$. Reweighting samples this way is **importance sampling**.

Write $\mu$ for the engine’s policy, $\pi$ for the policy whose average we want, and $f(o)$ for the contribution of answer $o$. For the gradient above, $f(o)$ is the reward times the gradient of the answer’s log-probability. The same calculation works for any contribution:

$$
\mathbb E_{o\sim\mu}\!\left[\frac{\pi(o)}{\mu(o)}f(o)\right]
=\sum_o \mu(o)\frac{\pi(o)}{\mu(o)}f(o)
=\mathbb E_{o\sim\pi}[f(o)].
$$

Look at the “7” term in the middle sum: $0.20\times(0.25/0.20)\times f(7)=0.25\,f(7)$. The engine’s draw frequency cancels the denominator of the weight. The sum repeats that cancellation for each answer, giving the target average on the right. A finite batch gives an estimate of that average.

**Could the engine draw every answer the trainer gives a chance to?** If so, we have **coverage** (also called the *support condition*). Suppose the trainer gives “7” a 25% chance and the engine gives it just 1%. Some batches will contain no sevens. But whenever a seven appears, its weight is $0.25/0.01=25$. Now suppose the engine’s sampling rule excludes “7” entirely. Its chance is zero. Even a million draws would give us no seven to reweight, and $0.25/0$ is undefined.

Return to the engine that gave “7” a 20% chance. After one optimizer step, suppose the trainer gives it 27.5%. **How many times more likely is the trainer to choose “7” now than the engine was when it generated the batch?** The full ratio answers that question directly. Divide row 3 by row 1 to get $0.275/0.20=1.375$. This is the weight that would make engine-drawn sevens count at their current trainer frequency in an uncapped estimate.

$$
\frac{\pi_\theta}{\mu} =
\underbrace{\frac{\pi_\theta}{\pi_{\text{old}}}}_{\text{change during learning}}\,
\underbrace{\frac{\pi_{\text{old}}}{\mu}}_{\text{mismatch at collection}}.
$$

Row 2 explains where that number came from. Before learning, the trainer already gave “7” a 25% chance, so the mismatch at collection was $0.25/0.20=1.25$. The training step then changed the trainer’s own probability by a factor of $0.275/0.25=1.10$. Multiply the two fractions and the intermediate 0.25 cancels, leaving $1.10\times1.25=1.375$. GRPO keeps the factors separate so it can clip the incentive for further learning and weight the sample for the mismatch already present at collection.

### 2.3 Decoupled objective and truncated importance sampling

How much should one sampled answer contribute to the training objective? Start with the GRPO calculation from 16.1. The advantage $\hat A$ tells us how the answer scored compared with other answers to the same prompt. The ratio $r$ tells us how much the trainer has changed its probability. We now multiply the clipped GRPO contribution by a separate weight $w$ to account for how often the engine sampled the answer. Keeping these two jobs separate gives the **decoupled objective**.

$$
J^{\mathrm{dec}}=\mathbb E_{o\sim\mu}\!\left[
 w\min\!\left(r\hat A,\operatorname{clip}(r,1-\epsilon,1+\epsilon)\hat A\right)\right],
\qquad r=\frac{\pi_\theta}{\pi_{\text{old}}},\quad w=\min(\rho,C).
$$

Read the formula from the inside out. Suppose “7” earned an advantage of $+1$.

1. **Compute the GRPO contribution.** On a later pass, $r=0.275/0.25=1.10$. With $\epsilon=0.20$, this falls inside the clip interval $[0.80,1.20]$. Both terms inside the minimum equal $1.10\times(+1)=1.10$. If $r$ rose to 1.30, the minimum would select 1.20 for this positive-advantage answer.
2. **Apply the sampling correction.** The two probabilities recorded before learning give $\rho=0.25/0.20=1.25$. With cap $C=2$, the weight is $w=\min(1.25,2)=1.25$. On the pass where $r=1.10$, this answer contributes $1.25\times1.10=1.375$ to the objective. It equals the full ratio from 2.2 here because the advantage is $+1$ and both ratios are within their limits.
3. **Average over the engine’s answers.** This is the outer expectation $\mathbb E_{o\sim\mu}$. The trainer averages the contributions in its batch and uses the gradient of that average to update its model weights.

During **backpropagation**, the trainer follows how each contribution depends on its current parameters. The current probability of “7” enters through $r$. The correction $w$ uses the saved 25% and 20%, so it stays at 1.25 on every pass over this answer. It scales the gradient from this answer by 1.25.

Why cap $w$? If the engine gave another token probability 0.001 and the trainer started at 0.02, its raw correction would be 20. A cap of 2 limits how much one rare draw can influence the batch, at the cost of undercounting that token. This trade-off is called **truncated importance sampling (TIS)**.

So far the engine drew one token, “7”, and that was the whole answer. Suppose it now writes two tokens, “Answer” followed by “7”. On the second draw, both programs see “Answer” as part of the prefix.

| Recorded token | Engine probability | Trainer probability before learning | Ratio $\rho_t$ |
|---|---:|---:|---:|
| “Answer” after the prompt | 0.50 | 0.60 | 1.20 |
| “7” after the prompt and “Answer” | 0.20 | 0.25 | 1.25 |

**Token weighting.** Give each token’s contribution its own weight. With a cap of 2, “Answer” gets 1.20 and “7” gets 1.25. The second weight answers a local question. Once the model has reached “Answer”, how much more likely is the trainer to choose “7”? This method tends to give less variable weights on long answers, but it leaves out how often the engine reached each prefix. Under the assumptions in the verl notes, the resulting bias is bounded on the order of $T^2\Delta_{\max}$, where $T$ is the answer length and $\Delta_{\max}$ is the largest per-token discrepancy.

**Sequence weighting.** Give the whole answer one weight. The engine’s probability of writing both tokens in order is $0.50\times0.20=0.10$. The trainer’s is $0.60\times0.25=0.15$. The sequence weight is therefore $0.15/0.10=1.50$. Equivalently, multiply the two token ratios, $1.20\times1.25=1.50$. This includes both reaching “Answer” and choosing “7” afterward. Under coverage, the uncapped product gives the exact importance ratio for that completion. For a long answer the product can vary widely. Capping it limits the weight and introduces bias.

For $T$ tokens, the same two calculations are

$$
w^{\mathrm{tok}}_t=\min(\rho_t,C), \qquad
w^{\mathrm{seq}}=\min\!\left(\exp\!\left(\sum_{t=1}^{T}\log\rho_t\right),C\right).
$$

In the sequence formula, adding log-ratios and then exponentiating computes the product. Apply the cap $C$ after forming that product.

A **rejection mask** answers a yes-or-no question for each response. Should this response contribute to the update? Suppose we keep responses whose **raw** sequence ratio lies between 0.5 and 2. Our answer has ratio 1.50, so we keep it. A response with raw ratio 3 is dropped and contributes zero, even if the verifier marked it correct. The verifier in 16.3 judged the content. This mask checks agreement about the response’s probability.

If we want the decision to reflect discrepancy per token, we can check the **geometric mean** against chosen bounds. For “Answer 7” that mean is $\sqrt{1.20\times1.25}\approx1.225$. Applying a factor of 1.225 twice would give about 1.50 for the whole answer. For $T$ tokens, compute it as $\exp(\sum_t\log\rho_t/T)$. This lets us compare responses of different lengths on a per-token scale.

### 2.4 Measuring the mismatch

In 2.3 we used the ratio for “7” to decide how much that token should count. Now ask whether its ratio of 1.25 was unusual across the batch. Reuse the probabilities already recorded in rows 1 and 2. For “Answer 7”, the two observations are the log-ratios for “Answer” after the prompt and for “7” after the prompt plus “Answer”. The prompt supplies context. Only the generated tokens enter these measurements.

This is not a separate step and not a separate run. It is the monitoring and logging part of the real training loop. Every training step already has both sets of log-probabilities in memory, so the same step also computes the summaries below and writes them to the run's logs, next to the loss and the reward. Logging them never changes the weights. Training continues as usual, and the cap or rejection rule from 2.3 still does the correcting during the update. An ML engineer reads the logged trends while the run is going, when comparing runs, or when the reward changes unexpectedly.

| Question | What the code logs | How an engineer uses it |
|---|---|---|
| How far apart are typical tokens, and how bad is the worst? | Mean and maximum of $\lvert\log\rho_t\rvert$. Absolute values keep opposite signs from cancelling. | If the mean is small but the maximum spikes, inspect the worst token. Check that both programs scored the same token after the same prefix and used the same temperature. |
| How different are the next-token distributions at the prefixes the engine visited? | Mean of $\rho_t-\log\rho_t-1$ over sampled response tokens. With matching support, this estimates KL divergence from engine to trainer. The estimator is called **K3**. | If K3 rises compared with similar batches, check what changed around that point. For example, verify which checkpoint each program used. The metric alone cannot identify the cause. |
| Does disagreement accumulate over a whole answer? | Largest $\lvert\sum_t\log\rho_t\rvert$ across responses. | Inspect the signed sum for the flagged answer. A large positive sum means a large raw sequence weight, which may hit the cap. A large negative sum means the answer would receive very little weight. |

For example, if each of 100 sampled tokens has ratio 1.02, no single token looks unusual. Yet the raw sequence ratio is $1.02^{100}\approx7.24$. With a sequence cap of 2, this answer would hit the cap. The third measurement shows why.

**Why does K3 work?** Fix the prefix at “3 + 4 =” and suppose there are only two possible next tokens. We want to estimate the KL divergence from engine to trainer, $\mathrm{KL}(\mu\|\pi_{\text{old}})$, using whichever tokens the engine draws.

| Next token | Engine probability | Trainer probability | Ratio $\rho$ (trainer / engine) |
|---|---:|---:|---:|
| “7” | 0.20 | 0.25 | 1.25 |
| “6” | 0.80 | 0.75 | 0.9375 |

1. **Start with the average we want.** At this prefix, KL is the expected value of $-\log\rho$ when the engine draws the token. An individual draw can give a negative term. For “7”, $-\log(1.25)\approx-0.223$.
2. **Find a term that averages to zero.** Weight each ratio by how often the engine draws that token. The expected ratio is $0.20\times1.25+0.80\times0.9375=0.25+0.75=1$. Each engine probability cancels the denominator of its ratio, leaving the trainer probabilities, which sum to one. So $\rho-1$ has expected value zero.
3. **Add that term to each draw.** This gives the K3 contribution $-\log\rho+(\rho-1)$. For “7”, it is about $-0.223+0.25=0.027$. Every draw now contributes a nonnegative value because $\rho-1\geq\log\rho$, with equality when $\rho=1$. Adding a term with mean zero preserves the expected KL. The training code estimates that average from a finite batch.

Coverage matters in step 2. Suppose the engine can draw only “6”, while the trainer still gives “6” probability 0.75 and “7” probability 0.25. Every observed ratio would be $0.75/1=0.75$. Now $\rho-1$ averages to $-0.25$, so adding it changes the expectation. Check which tokens each program allows before interpreting K3 as KL.

## 3. Worked examples with tiny numbers

**Non-associativity in bf16.** bf16 keeps 8 significant bits, so the gap between $1$ and the next representable number is $2^{-7} = 0.0078125$. Let $s = 2^{-8}$:

- $(1 + s) + s$: $1 + 2^{-8}$ is exactly halfway between $1$ and $1 + 2^{-7}$; round-to-even gives $1$. Adding $s$ again gives $1$ again. Result: $1$.
- $1 + (s + s) = 1 + 2^{-7} = 1.0078125$, which is representable. Result: $1.0078125$.

Same three numbers, different order, different answer. A kernel that splits a 4096-long sum into 4 chunks instead of 1 performs a different sequence of roundings.

**Token-level weights.** Three sampled tokens, $C = 2$:

| token | $\mu$ (engine) | $\pi_{\text{old}}$ (trainer) | $\rho_t$ | $w_t = \min(\rho_t, 2)$ |
|---|---|---|---|---|
| 1 | 0.5 | 0.6 | 1.2 | 1.2 |
| 2 | 0.001 | 0.02 | 20 | **2** (capped) |
| 3 | 0.3 | 0.3 | 1 | 1 |

Token 2 is the dangerous case: the engine almost never samples it, so when it does, a full importance weight of 20 would let one token dominate the batch's gradient. The cap bounds that.

**K3 by hand.**

| Ratio $\rho$ | $\ln\rho$ (rounded) | K3 contribution $\rho-\ln\rho-1$ |
|---:|---:|---:|
| $1.25$ | $0.2231$ | $1.25-0.2231-1 \approx 0.0269$ |
| $0.50$ | $-0.6931$ | $0.50+0.6931-1 \approx 0.1931$ |

Both tokens make a positive contribution.

**Length makes small noise large.**

Suppose each token’s log-ratio is independent noise centered at zero, with standard deviation $\sigma=0.01$. The sequence log-ratio adds up $T$ such terms, so its standard deviation grows as $\sigma\sqrt{T}$.

| Response length $T$ (tokens) | Standard deviation of the sequence log-ratio |
|---:|---:|
| 100 | $0.01\sqrt{100}=0.10$ |
| 1,000 | $0.01\sqrt{1{,}000}\approx 0.32$ |
| 10,000 | $0.01\sqrt{10{,}000}=1.00$ |

At 10,000 tokens, log-ratios one standard deviation below and above zero give sequence weights of $e^{-1}\approx 0.37$ and $e^1\approx 2.7$. This wider spread shows up in part B of the experiment. The share of responses hitting the cap rose from **0% at 100 tokens** to **24% at 10,000 tokens**.

**One update by hand.**

Return to “7”, with advantage $+1$. The GRPO clip width of $0.20$ gives an interval of $[0.80,1.20]$. The TIS cap is $2$, so the sampling correction stays at $w=\min(1.25,2)=1.25$ throughout the update.

| Training pass | Trainer ratio $r$ | Ratio used for this positive advantage | Contribution to the objective |
|---|---:|---:|---:|
| Before the first update | $1.00$ | $1.00$ | $1.25\times 1.00=1.25$ |
| On a later pass | $1.10$ | $1.10$ | $1.25\times 1.10=1.375$ |
| If the ratio reaches $1.30$ | $1.30$ | $1.20$ | $1.25\times 1.20=1.50$ |

In the last row, the clip holds the contribution at $1.50$ even as the trainer ratio moves above $1.20$.

**From token weights to the final loss.**

Now take the two-token answer “Answer 7” from 2.3. With token weighting, the weights are not combined with each other. Each one multiplies its own token’s GRPO term. Then we average over the tokens and flip the sign, because the optimizer minimizes.

The answer earned advantage $+1$. Both tokens share it, because the reward belongs to the whole answer. Suppose that on this pass the trainer’s probability has moved by $r=1.05$ for “Answer” and $r=1.10$ for “7”. Both are inside the clip interval $[0.80,1.20]$.

| Token | Weight $w_t$ (fixed) | Trainer ratio $r_t$ (has gradient) | $\hat A$ | Contribution $w_t\,r_t\,\hat A$ |
|---|---:|---:|---:|---:|
| “Answer” | $1.20$ | $1.05$ | $+1$ | $1.20\times1.05=1.26$ |
| “7” | $1.25$ | $1.10$ | $+1$ | $1.25\times1.10=1.375$ |

$$
\text{loss}=-\frac{1.26+1.375}{2}=-1.3175
$$

The trainer calls `backward()` on this number. With more answers in the batch, do the same for every token of every answer, using each answer’s own advantage (negative for a below-average answer). Then take one average over all response tokens, skipping padding.

The two ratios do different jobs. The weight $w_t$ comes from $\pi_{\text{old}}/\mu$, the trainer before learning over the engine. It is a constant, so a weight of $1.25$ means “count this token’s gradient 1.25 times”. The ratio $r_t=\pi_\theta/\pi_{\text{old}}$ is the trainer now over the trainer before learning. It changes on every pass, and the gradient flows only through it.

With **sequence weighting**, you do multiply the token ratios: $1.20\times1.25=1.50$. Both tokens then use $1.50$ as their weight. If the rest of the calculation stays the same, the loss is $-(1.50\times1.05+1.50\times1.10)/2=-1.6125$.

## 4. Tensor shapes, dtype, device

| Tensor | Shape | dtype | Device | Note |
|---|---|---|---|---|
| `rollout_logp` ($\log\mu$) | $(B, T)$ | float32 | GPU, from the engine, then sent to the trainer | returned with the sampled tokens; store in fp32 |
| `train_logp` ($\log\pi_{\text{old}}$) | $(B, T)$ | float32 | trainer GPU | one extra forward pass, no grad |
| `logprobs` ($\log\pi_\theta$) | $(B, T)$ | float32 (from bf16 logits) | trainer GPU | requires grad |
| `mask` | $(B, T)$ | bool | trainer GPU | True on response tokens, False on prompt and padding |
| weights $w$ | $(B, T)$ | float32 | trainer GPU | detached; sequence-level is $(B, 1)$ broadcast |
| keep mask | $(B,)$ | bool | trainer GPU | from `ratio_rejection_mask` |

Here $B$ counts completions and $T$ is the padded response length when working with response-only tensors, or the padded input length when prompts are included. Read down the table in execution order. First save the engine’s numbers, then freeze a trainer snapshot of the scores, then compute fresh scores with gradients on each update pass.

 16.1's `grpo_objective` works with one log-probability per completion (shape $(B,)$, the sum over tokens). `decoupled_grpo_objective` keeps that convention, so its weight is the sequence-level one. `truncated_is_weights` and `mismatch_metrics` take per-token $(B, T)$ tensors.

Two things to get right on real systems: compute the softmax and the log-probabilities in **fp32** even when the logits come from a bf16 matmul; and make sure `rollout_logp` and `train_logp` are aligned token for token (same tokenizer, same response mask, and the engine's log-prob of the token it sampled, *after* its sampling transforms).

## 5. From scratch: `llmre.rl.mismatch`

The code is in `code/src/llmre/rl/mismatch.py`, tested in `code/tests/test_rl_mismatch.py`; the experiment is `code/experiments/rl_mismatch.py` (`cd code && PYTHONPATH=src python experiments/rl_mismatch.py`). `llmre.rl.grpo` is unchanged and is imported.

### 5.1 A toy engine with batch variance

`split_k_matvec(x, W, num_splits)` computes `x @ W` for `x` of shape $(B, d)$ and `W` of shape $(d, V)$ with an explicit loop: the $d$ hidden indices are cut into `num_splits` contiguous chunks, each chunk is accumulated one multiply-add at a time, and the chunk sums are added left to right. Because every row goes through the same element-wise operations, the order is exactly known.

```python
def engine_num_splits(batch_size):   # toy kernel heuristic
    if batch_size <= 4:
        return 4                     # little parallel work -> split the reduction more
    if batch_size <= 16:
        return 2
    return 1

def toy_logprobs(x, W, tokens, batch_invariant=False, fixed_splits=1, acc_dtype=torch.float32):
    splits = fixed_splits if batch_invariant else engine_num_splits(x.shape[0])
    logits = split_k_matvec(x, W, splits, acc_dtype=acc_dtype)
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(-1, tokens.long().unsqueeze(-1)).squeeze(-1)
```

Score the same 4 requests alone and inside a batch of 64 (experiment part A):

```text
fp32 accumulate  batch_invariant=False  1.431e-06
fp32 accumulate  batch_invariant=True   0.000e+00
bf16 accumulate  batch_invariant=False  7.741e-02
bf16 accumulate  batch_invariant=True   0.000e+00
```

With fp32 accumulation one matmul moves a log-probability by about $10^{-6}$. That looks harmless, but a real model stacks hundreds of matmuls, norms and attention reductions, low-precision activations round those differences up, and section 3 showed how sums over long responses grow. With bf16 accumulation the difference is already $0.08$ in a single layer. Fixing the split makes the result independent of the batch: the bits are identical.

<div class="callout pt"><p><strong>What the production systems do.</strong> <em>Publicly documented:</em> vLLM has a beta batch-invariance mode (<code>VLLM_BATCH_INVARIANT=1</code>) that uses deterministic kernels for attention and other operations, disables some non-deterministic optimizations and pins the all-reduce reduction order under tensor parallelism; its documentation lists RL among the use cases and warns that it may cost performance (<a href="https://docs.vllm.ai/en/stable/features/batch_invariance/">vLLM docs</a>). The approach was popularized by Horace He's Thinking Machines post "Defeating Nondeterminism in LLM Inference" (September 2025), which argues that the cause of nondeterminism in served LLMs is mainly batch-size-dependent kernels, not GPU concurrency, and builds batch-invariant RMSNorm, matmul and attention. TorchTitan's TitanRL keeps <em>one</em> model definition for pretraining, post-training and inside vLLM, and states that with its batch-invariant mode "in supported on-policy configurations, the trainer and generator produce bitwise identical log probabilities" (<a href="https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/">PyTorch blog, October 2026</a>, <strong>(company claim)</strong>). Batch invariance in the engine alone does not make the engine agree with the trainer; TitanRL's agreement comes from both sides running the same model code and kernels.</p></div>

### 5.2 Measuring and correcting

```python
def truncated_is_weights(train_logp, rollout_logp, cap=2.0, level="token", mask=None):
    m = mask.bool() if mask is not None else torch.ones_like(train_logp, dtype=torch.bool)
    delta = (train_logp - rollout_logp).detach().masked_fill(~m, 0.0)    # log rho_t, (B, T)
    if level == "token":
        w = torch.exp(delta).clamp(max=cap)
    else:  # "sequence": one weight per sequence, broadcast to its tokens
        w = torch.exp(delta.sum(dim=-1, keepdim=True)).clamp(max=cap).expand_as(delta)
    return w.masked_fill(~m, 0.0)

def decoupled_grpo_objective(logprobs, old_logprobs, rollout_logprobs, advantages,
                             clip_eps=0.2, cap=2.0, reduction="mean"):
    w = torch.exp((old_logprobs - rollout_logprobs).detach()).clamp(max=cap)
    obj = w * grpo_objective(logprobs, old_logprobs, advantages, clip_eps=clip_eps, reduction="none")
    ...  # reduction
```

(The file's version also validates its arguments.) The `.detach()` is the "constant" in section 2.3. When `rollout_logprobs == old_logprobs`, $w = 1$ and the function returns exactly `grpo_objective`; `test_decoupled_reduces_to_grpo` checks that. `mismatch_metrics` returns the four statistics of section 2.4, and `ratio_rejection_mask` returns which sequences to keep.

### 5.3 Optional classroom demo: the consequence, computed exactly

> [!NOTE]
> **You can skip this section.** It is a classroom demo, not part of production training. Engineers do not run anything like it before a real training run. In real training you turn on the correction from 2.3 and watch the measurements from 2.4. This demo uses a brand-new four-button toy model, unrelated to the model in the earlier sections, to show what goes wrong over many updates if the correction is left out. Nothing later in the course depends on it. Skip to section 6 if you are already convinced the correction matters.

In section 2.2 we asked how much one sampled answer should count in **one update**. This demo checks whether that decision matters **after many updates**. We take a new toy model and train it from scratch twice. One run treats the engine’s answers as if the trainer had drawn them. The other corrects for how often the engine draws each answer. To judge which run learned the intended probabilities, we need a task where we can calculate those probabilities in advance.

**What are we training?** Imagine four buttons labeled A, B, C, and D. The model picks one button and immediately gets a reward. That one-choice task is called a *bandit*. A pays 1 point. The other buttons pay 0. The trainer starts with a 25% chance of choosing each button. We keep a frozen copy of those starting probabilities as the reference.

**What counts as success?** If we cared only about points, the best policy would always pick A. In this experiment we also charge a penalty for moving away from the reference, just as in lesson 15.2. The score we want to maximize is

$$
J(\theta)=\underbrace{\pi(A)}_{\text{expected points per choice}}
-\underbrace{\beta\,\mathrm{KL}(\pi\|\pi_{\rm ref})}_{\text{penalty for moving away from the reference}}.
$$

Here $\pi$ is the trainer’s policy. It comes from applying softmax to its four adjustable scores $\theta$. The expected reward is particularly simple. If A is chosen 40% of the time, the model earns 0.40 points per choice on average. At the starting policy the penalty is zero. Increasing A’s probability earns more points but also increases the penalty.

**Calculate the answer key once, before training.** For this objective, the optimal policy $\pi^*$ gives each button a weight proportional to $\pi_{\rm ref}(a)e^{r(a)/\beta}$. Here $r(a)$ is the button’s reward and we set $\beta=0.5$. Since all four reference probabilities are equal, their common factor cancels. The arithmetic is:

| Button | Reward | Relative weight | Optimal selection probability |
|---|---:|---:|---:|
| A | 1 | $e^{1/0.5}=e^2\approx7.389$ | $7.389/10.389\approx71.12\%$ |
| B, C, D (each) | 0 | $e^{0/0.5}=1$ | $1/10.389\approx9.63\%$ |

The denominator is the sum of the four weights, $7.389+1+1+1$. **71.12% is the target probability for A.** We keep it aside to grade the runs. The training code learns from the rewards and never needs that target as input.

**Run the comparison.** To make the mismatch visible, the experiment lowers A’s score by 1 and raises B’s by 1 in the engine. This gives the engine distribution $\mu=\operatorname{softmax}(\theta+[-1,1,0,0])$. At the very first step the trainer would pick A 25% of the time, but the engine would pick it only 7.23% of the time. The full correction weight for A is then $0.25/0.0723\approx3.46$. The engine probabilities and the correction are recalculated as the trainer learns.

There are only four choices, so at each step we can add their contributions in proportion to their engine probabilities. This computes the average update exactly, without luck from random draws. After 2,000 updates, read the A column first and compare it with the 71.12% target:

| How each engine draw counts | A | B | C | D |
|---|---:|---:|---:|---:|
| No correction | 48.55% | 20.86% | 15.29% | 15.29% |
| Correction capped at 1 | 54.08% | 15.31% | 15.31% | 15.31% |
| Correction capped at 1.5 | 63.84% | 12.05% | 12.05% | 12.05% |
| Correction capped at 2 | 71.12% | 9.63% | 9.63% | 9.63% |
| Full correction | 71.12% | 9.63% | 9.63% | 9.63% |

The uncorrected run settles about **22.57 percentage points below target** on A. Full correction reaches the target to the precision shown. A cap of 2 also reaches it here. That cap cuts A’s weight on the first step, when it is about 3.46, but at the optimum the largest required weight is only about 1.95. The smaller caps still cut A’s contribution there.

**If A earns a point, won't it become more likely anyway?** Yes. Both runs increase A’s probability from its starting 25%. In ordinary pretraining, drawing examples from the intended training distribution already gives them the intended frequency in the average gradient. Here the engine supplies fewer A draws than the trainer’s policy calls for. At the first step, A accounts for only 7.23% of draws. Counting each of those draws 3.46 times gives A its intended 25% share of the average update. As training proceeds, the reward favors A and the penalty for moving away from the starting policy grows. With uncorrected sampling frequencies, the average gradient balances at 48.55% A. With the full correction, it balances at 71.12% A.

**How the experiment computes one update.** This is the policy gradient from section 2.2 with the reference penalty included. For button $a$, call its reward after the penalty adjustment $\tilde R(a)$. The function `softmax_bandit_gradient` computes

$$
\tilde R(a)=r(a)-\beta\log\frac{\pi(a)}{\pi_{\rm ref}(a)},\qquad
g=\sum_{a\in\{A,B,C,D\}}\mu(a)\,w(a)\,\tilde R(a)\,(e_a-\pi).
$$

Read one term from left to right. The engine supplies the draw frequency $\mu(a)$. We choose its weight $w(a)$. The adjusted reward scales the direction $e_a-\pi$, where $e_a$ is one at the chosen button and zero elsewhere. This direction is the gradient of that button’s log-probability with respect to the four scores. With full correction, $\mu(a)w(a)=\mu(a)\pi(a)/\mu(a)=\pi(a)$, so the sum gives the trainer’s intended gradient. Setting $w(a)=1$ leaves the engine’s frequencies in the sum. That is the only change between the two main runs.

**What if the engine can never choose a button?** Part C finishes with a separate test of coverage. D now pays half a point, and the engine is forbidden to draw it. With the same reference and penalty, D’s relative weight is $e^{0.5/0.5}=e$. Its target probability is $e/(e^2+1+1+e)\approx22.45\%$.

| Comparison | Trainer probability for D |
|---|---:|
| Target from the objective | 22.45% |
| No correction | 0.17% |
| Full correction on the buttons the engine can draw | 0.18% |

D can still have a small probability in the trainer, but the engine supplies zero examples of its reward. To learn the original four-button task, allow the engine to sample D. If excluding D is intentional, apply that restriction and renormalize the trainer’s probabilities too. That defines a different, three-button task.

The fixed engine bias makes the effect easy to see. The 22.57-point gap belongs to this toy experiment. Section 7 describes experiments that measure the effect in language models.

## 6. What the frameworks do, and what it costs

**Recomputing $\pi_{\text{old}}$.** The trainer runs one extra forward pass, without gradients, over every rollout. With the 07.4 accounting (forward $\approx 2PN$ FLOPs, forward plus backward $\approx 6PN$), that adds about a third of a training step's compute, plus a full pass over the rollouts' activations in memory (no saved activations, since there is no backward). Many stacks pay this anyway, because PPO with several updates per batch needs a fixed $\pi_{\text{old}}$.

**Engine log-probabilities.** The engine already has the logits when it samples, so returning $\log\mu$ of the sampled token is nearly free: $4$ bytes per generated token in fp32. For $B = 512$ completions of $T = 8192$ tokens that is $512 \cdot 8192 \cdot 4 = 16.8$ MB.

**The weights and the metrics.** Element-wise operations on $(B, T)$ tensors: negligible next to the forward pass.

**Batch-invariant or bitwise-aligned kernels.** They give up some of the shape-dependent tuning that makes kernels fast. vLLM documents a performance cost without a single number, because it depends on the model and hardware. You pay it on every rollout token, so it is the expensive option; its value is that it removes the mismatch instead of correcting it, which is what you want when you are debugging.

**Choosing what to measure on a run.** Start by recording the token-level metrics alongside reward. If they spike, check token alignment, sampling settings and checkpoint versions. Then replay a fixed request under different batch shapes. A reproducible change with batch shape gives you a specific kernel behaviour to investigate.

**Framework examples.** verl calls the three-policy implementation *decoupled*. Its *bypass* mode anchors PPO directly at the engine distribution. It also supports token and sequence weights and several rejection rules. These are different ways of using the two sets of recorded probabilities. [verl rollout-correction notes](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr_math.md).

**When you can drop the clip.** The Qwen team asked which of these pieces a stable run needs, using a 30B mixture-of-experts model. The answer depended on how many times each batch of answers was used.

Start with the **on-policy** case. The engine samples answers with the current weights, the trainer makes one update, and the answers are thrown away. Here the most stable setup was also the simplest. It was a plain policy gradient with importance correction, where each token’s loss is $-w_t\,\hat A\,\log\pi_\theta$. There is no clip, because the clip limits how far the trainer has moved since it first scored the batch. With one update per batch it has not moved yet, so $r=1$ and there is nothing to clip. The engine and trainer can still disagree about the same weights, so $w_t$ still has work to do. For our “7”, with advantage $+1$, it scales the gradient by $1.25$ as before.

Now make several updates from the same batch, which is **off-policy** training. After the first update, $r$ drifts away from 1, and the clip is needed again. In this setting the team found that stable training needed both clipping and **routing replay**. Routing replay records which experts processed a token and makes the trainer use those same experts when it scores that token, which targets the routing difference described in section 1. In the on-policy runs, replaying the engine’s routing brought no performance gain. These results describe one model and setup, so treat them as a starting point for your own runs. [Qwen RL stability study](https://arxiv.org/abs/2512.01374).

## 7. Research connection

Three research questions follow directly from the experiment.

- **How do we separate a sampling discrepancy from the optimizer’s update?** Hilton, Cobbe and Schulman introduced the split between the behavior policy and the proximal policy. Feng Yao, Liyuan Liu and colleagues later studied the rollout–training mismatch in LLM systems and used truncated importance weights with FP8 rollouts in FlashRL. [Batch size-invariance for policy optimization](https://arxiv.org/abs/2110.00641).
- **How can we isolate the effect of arithmetic?** Zhong et al. built a generator aligned bit for bit with the trainer. Switching between aligned and ordinary generation gave them a controlled comparison. They report that token-level discrepancies could collapse training in their experiments. [Diagnosing Training Inference Mismatch](https://arxiv.org/abs/2605.14220).
- **What if cheaper generation is a deliberate choice?** Jackpot studies rejecting samples from a cheaper model. AIS blends corrected and uncorrected gradients for quantized rollouts. Trust Region Masking studies dropping entire responses whose probabilities move outside an allowed range. Each approach changes which observations contribute to learning or how much they count. [Jackpot](https://arxiv.org/abs/2602.06107), [AIS](https://arxiv.org/abs/2605.13907), [Trust Region Masking](https://arxiv.org/abs/2512.23075).

For long reasoning traces the practical question is how much reliable learning you get per GPU-hour. Matching the two programs can slow generation, while capping or rejecting extreme weights can discard learning signal. The CPU experiment isolates those mechanisms. Measuring the trade-off requires the model, response lengths and hardware of the actual run.

## Exercise

A response has three tokens. The engine reports $\log\mu = (-0.5, -2.0, -0.1)$; the trainer recomputes $\log\pi_{\text{old}} = (-0.4, -1.0, -0.1)$. With $C = 2$, compute (a) the token-level weights, (b) the sequence-level weight, (c) $\hat k_3$, and (d) whether `ratio_rejection_mask` with $[0.5, 2]$ keeps the sequence.

<details><summary>Hint</summary>

Start with $\log\rho_t = \log\pi_{\text{old}} - \log\mu$ for each token. Everything else is an exponential, a cap or a sum.

</details>

<details><summary>Stronger hint</summary>

$\log\rho = (0.1, 1.0, 0)$, so $\rho = (e^{0.1}, e^{1}, 1) = (1.105, 2.718, 1)$. The sequence ratio is $e^{1.1}$.

</details>

<details><summary>Solution</summary>

**(a) Token-level weights.** Each token gets its own weight. Work across each row: subtract to get $\log\rho_t$, exponentiate to get $\rho_t$, then cap at $C = 2$.

| Token | $\log\mu$ | $\log\pi_{\text{old}}$ | $\log\rho_t = \log\pi_{\text{old}} - \log\mu$ | $\rho_t = e^{\log\rho_t}$ | $w_t = \min(\rho_t, 2)$ |
|---:|---:|---:|---:|---:|---:|
| 1 | $-0.5$ | $-0.4$ | $-0.4 - (-0.5) = 0.1$ | $e^{0.1} = 1.105$ | $1.105$ |
| 2 | $-2.0$ | $-1.0$ | $-1.0 - (-2.0) = 1.0$ | $e^{1.0} = 2.718$ | $2$ (capped) |
| 3 | $-0.1$ | $-0.1$ | $-0.1 - (-0.1) = 0$ | $e^{0} = 1$ | $1$ |

The three token-level weights are $w_1 = 1.105$, $w_2 = 2$, $w_3 = 1$.

**(b) Sequence-level weight.** The whole response gets one weight, shared by all three tokens.

1. Add the token log-ratios: $0.1 + 1.0 + 0 = 1.1$.
2. Exponentiate: $e^{1.1} = 3.004$. This is the same as multiplying the token ratios, $1.105 \times 2.718 \times 1 = 3.004$.
3. Cap: $\min(3.004, 2) = 2$.

Every token gets weight $2$: $(2, 2, 2)$.

**(c) $\hat k_3$.** Compute $\rho_t - \log\rho_t - 1$ for each token, then average.

| Token | $\rho_t$ | $\log\rho_t$ | $\rho_t - \log\rho_t - 1$ |
|---:|---:|---:|---:|
| 1 | $1.1052$ | $0.1$ | $1.1052 - 0.1 - 1 = 0.0052$ |
| 2 | $2.7183$ | $1.0$ | $2.7183 - 1.0 - 1 = 0.7183$ |
| 3 | $1$ | $0$ | $1 - 0 - 1 = 0$ |

Sum: $0.0052 + 0.7183 + 0 = 0.7235$. Mean over 3 tokens: $0.7235 / 3 = 0.241$.

**(d)** $3.004 > 2$, so the sequence is rejected. The geometric mean $e^{1.1/3} = 1.443$ would pass $[0.5, 2]$ but fail a tight band such as $[0.999, 1.001]$.
Check: `truncated_is_weights`, `mismatch_metrics` and `ratio_rejection_mask` on these tensors.

</details>

## Implementation exercise

**The situation.** Engines usually sample with a *temperature* $\tau$. At $\tau = 0.8$ the engine divides the logits $z$ by $0.8$ before the softmax, so it draws from $\operatorname{softmax}(z/0.8)$, a sharper distribution than the model's raw $\operatorname{softmax}(z)$. The engine reports each sampled token's log-probability under that sharper distribution. Suppose the trainer forgets the temperature and computes plain `log_softmax(z)`. Both programs use identical weights and identical fp32 arithmetic, yet the measurements from 2.4 will show a large mismatch. You will measure that mismatch, then fix the trainer so it disappears.

**What you need.** `llmre.rl.mismatch.mismatch_metrics`, CPU only, under a minute.

**Steps.**

1. **Make fake model outputs.** Call `torch.manual_seed(0)`, then `logits = torch.randn(64, 32, 1000)`. That is $B = 64$ responses, $T = 32$ tokens each, and a vocabulary of $V = 1000$, in float32 on CPU.
2. **Play the engine.** Compute `engine_logp = torch.log_softmax(logits / 0.8, dim=-1)`, shape $(64, 32, 1000)$. Sample one token per position with `torch.distributions.Categorical(logits=engine_logp).sample()`, giving `tokens` of shape $(64, 32)$, int64. Then pick out the engine's log-probability of each sampled token with `gather`. This gives `rollout_logp` ($\log\mu$), shape $(64, 32)$.
3. **Play a trainer that forgets the temperature.** Compute `torch.log_softmax(logits, dim=-1)` (no division) and `gather` the same `tokens`. This gives `train_logp` ($\log\pi_{\text{old}}$), shape $(64, 32)$.
4. **Measure.** Run `mismatch_metrics(train_logp, rollout_logp)` and write down `mean_abs_diff` and `k3_kl`.
5. **Fix the trainer.** Write `tempered_logprobs(logits, tokens, temperature)`. It returns the log-probability of each token in `tokens` under $\operatorname{softmax}(\text{logits}/\text{temperature})$, computed in fp32, shape $(B, T)$. Recompute `train_logp = tempered_logprobs(logits, tokens, 0.8)` and run `mismatch_metrics` again.

**How you know it worked.** Step 4 reports a mean $\lvert\log\rho\rvert$ of about $0.20$ and a K3 of about $0.03$. That is roughly 100,000 times larger than the $10^{-6}$ rounding effect from section 5.1. Step 5 reports exactly $0$ for every metric.

<details><summary>Hint</summary>

This mismatch has nothing to do with rounding. It is a different distribution. Which distribution did the sampled tokens come from?

</details>

<details><summary>Stronger hint</summary>

Divide the logits by $\tau$ *before* `log_softmax`, in fp32. Temperature is a property of $\mu$, so it must be applied wherever $\log\mu$ or $\log\pi_{\text{old}}$ is computed.

</details>

<details><summary>Solution</summary>

```python
def tempered_logprobs(logits, tokens, temperature):
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
```

With $\tau = 0.8$ on random logits of unit scale, the untempered trainer gives a mean $|\log\rho|$ of about $0.2$ (it grows with the logit scale): five orders of magnitude above the fp32 rounding effect of section 5.1. `tempered_logprobs` gives $0$ difference against an engine that uses the same formula. If the engine also applies top-k or top-p, the trainer must apply the same truncation and renormalize, otherwise you are back to the coverage problem described at the end of section 2.4.

</details>

## Debugging exercise

A colleague's RL loop logs a mean token weight of exactly $1.000$ and zero K3 every step, yet rewards plateau below the baseline. This is their code:

```python
out = engine.generate(prompts, temperature=0.8, return_logprobs=True)
old_logprobs = out.logprobs                  # from the engine
rollout_logprobs = out.logprobs
obj = decoupled_grpo_objective(policy_logprobs, old_logprobs, rollout_logprobs, adv)
```

What is wrong, and what should they log?

<details><summary>Solution</summary>

They anchor the clip at the engine's numbers and compute the weight from two copies of the same tensor, so $w \equiv 1$ by construction. The metric cannot see the mismatch they are trying to measure. $\pi_{\text{old}}$ must be the **trainer's** recomputation (one no-grad forward pass with the current weights, at the same temperature 0.8). This is what verl's "bypass" mode does deliberately, using $\mu$ as the anchor and computing the weight against $\pi_\theta$ instead. Then `mismatch_metrics(train_logp, rollout_logp)` reports the real disagreement. Separately, check that `policy_logprobs` are also computed at temperature 0.8.

</details>

## Common mistakes

- **Computing the weight from engine numbers on both sides**, as in the debugging exercise: the metric is always perfect.
- **Letting gradients flow through the weight.** $w$ corrects which data you have; it is not something to optimize. Forgetting `.detach()` adds a spurious gradient term.
- **Ignoring sampling transforms.** Temperature, top-k and top-p change $\mu$. Score with the same transforms or the "mismatch" is a different distribution.
- **Uncapped sequence weights on long responses.** Section 3: at $T = 10{,}000$ even tiny per-token noise gives weights spread over a factor of 7. Cap them, use token-level weights, or reject.
- **Treating `torch.use_deterministic_algorithms` as the fix.** It makes a run repeatable; it does not make the engine agree with the trainer.
- **Comparing log-probabilities computed in bf16.** Do the log-softmax in fp32, or rounding in the comparison itself will dominate what you measure.

## What to read / what to skip

- **vLLM batch-invariance page**: read all of it; it is short and lists exactly which kernels change.
- **TorchTitan update post**: read the TitanRL "Correctness and debugging" section; the rest is about pretraining performance.
- **verl rollout-correction math page**: read the three policies, the decoupled objective and the TIS formulas; skim the long list of rejection variants.
- **Qwen 2512.01374**: read the formulation section (why the token-level surrogate needs small discrepancy and staleness) and the Routing Replay discussion; skip the hyperparameter tables.
- **Hilton et al. 2110.00641**: read the decoupled-objective section; skip the Atari experiments.

## Code this after reading

Add mismatch logging to 16.2's toy RLVR loop: compute $\log\pi_{\text{old}}$ twice, once with the batch as sampled and once one sequence at a time with the bf16 path of `split_k_matvec`, and log `mismatch_metrics` per step. Then switch to `decoupled_grpo_objective` and compare the reward curves with and without the weight.

## Check yourself

<details><summary>The engine and the trainer load the same weights after every update. Name three reasons they can still assign different probabilities to the same token.</summary>

Different reduction orders (kernels split sums by shape; floating-point addition is not associative); batch composition (the engine's kernels choose splits from the batch, so neighbours change your numbers); different kernels or precisions (fused attention, FP8 rollouts, bf16 vs fp32 LM head); sampling transforms (temperature/top-k/top-p); MoE routing flips. Staleness is an additional possibility when the weights differ.

</details>

<details><summary>What does batch invariance guarantee, and what does it not?</summary>

It guarantees that one request's output does not depend on which other requests share its batch, so the engine is reproducible under changing load. It does not make the engine agree with the trainer, which runs different code. TitanRL's bitwise agreement comes from the same model code and kernels on both sides (in supported configurations, company claim).

</details>

<details><summary>Why is the importance weight a constant in the objective?</summary>

It converts an expectation under $\mu$ into one under $\pi_{\text{old}}$. Both are fixed when the batch was produced, so the weight is a property of the data, not of the parameters being optimized. Only $\pi_\theta$, through the ratio $r$, carries the gradient.

</details>

<details><summary>Token-level or sequence-level weights for 30,000-token agent trajectories? Why?</summary>

The sequence weight is a product of 30,000 ratios; even $\sigma = 0.01$ per token gives a log-weight spread of $0.01\sqrt{30000} \approx 1.7$, so most weights are far from 1 and the cap fires constantly. Token-level weights (biased, low variance), geometric-mean rejection, or removing the mismatch at the source are the practical choices.

</details>

<details><summary>(Optional, from the section 5.3 demo) In the toy bandit, why did the uncorrected update converge to the wrong policy instead of diverging?</summary>

Its expected gradient is a smooth vector field with its own fixed point, where $\sum_a \mu(a)\tilde R(a)(e_a - \pi) = 0$, which is not where $\nabla J = 0$. It converges confidently to that point. That is what makes the bug dangerous: no instability, just a worse answer.

</details>

<details><summary>Can importance sampling correct for top-p truncation in the engine? What should you do instead?</summary>

No. Tokens with $\mu(a) = 0$ are never sampled, so no weight can reintroduce their contribution (see the coverage example at the end of section 2.4). Apply the same truncation and renormalization when computing $\log\pi_{\text{old}}$ and $\log\pi_\theta$, or sample without truncation during RL.

</details>

## Going further: score centering

Capping a weight leaves part of the mismatch in the update, and what remains is largely a steady pull toward the engine that ignores the rewards. The follow-up course isolates that pull and removes it in [Frontier LLM Research Engineering 14.5 · Score centering](https://github.com/tal-giladi/frontier-llm-research-course/blob/main/lessons/module-14/lesson-05.md).

## Next

In the arithmetic loop, the verifier tells you whether “7” deserves a reward. The engine’s probability tells you how often that answer enters the batch, and the trainer’s before-and-after probabilities tell you what the optimizer changed. Once you can account for all three, there is another reason a batch might teach you very little. If every answer to a prompt gets the same reward, GRPO has no within-group difference to learn from. Lesson 16.5 uses that observation to choose prompts.

Continue to [16.5 · Where RL prompts come from, and how to build a verifiable set](lessons/module-16/lesson-05.md).
