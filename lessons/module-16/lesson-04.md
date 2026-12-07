# 16.4 · Training–inference mismatch

<div class="prereq">
<p><strong>Prerequisites:</strong> the GRPO ratio $\rho = \pi_\theta / \pi_{\text{old}}$ and its clip from <a href="#/lessons/module-16/lesson-01">16.1 · From PPO to GRPO</a>; the RLVR loop from <a href="#/lessons/module-16/lesson-02">16.2 · RLVR &amp; verifiable rewards</a>; the KL penalty and the log-ratio estimator from <a href="#/lessons/module-15/lesson-02">15.2 · Using the reward model: policy gradient &amp; PPO</a>; floating-point non-associativity and <code>torch.use_deterministic_algorithms</code> from <a href="#/lessons/module-07/lesson-03">07.3 · Checkpointing, resuming, seeds, reproducibility</a>; bf16 from <a href="#/lessons/module-08/lesson-03">08.3 · Profiling &amp; mixed precision</a>; temperature and top-k/top-p sampling from <a href="#/lessons/module-06/lesson-03">06.3 · Generation</a>.</p>
<p><strong>You will learn:</strong> why the inference engine that samples rollouts and the trainer that updates the policy assign <em>different</em> probabilities to the same tokens with the same weights; why a request's numbers can depend on which other requests share its batch (<strong>batch variance</strong>), and how <strong>batch-invariant</strong> kernels remove that; how to <strong>measure</strong> the mismatch (log-ratio statistics, the K3 KL estimator, sequence-level ratios); how to <strong>correct</strong> for it with truncated importance sampling (TIS), sequence-level weights and rejection masks, in the "decoupled" three-policy form of PPO/GRPO; and, on an exactly solvable toy, what goes wrong if you do neither. An advanced extension adds <strong>score centering</strong>. Code: <code>llmre.rl.mismatch</code>, <code>llmre.rl.score_centering</code>.</p>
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

## 2. Mathematics

### 2.1 Three policies

A **policy** gives probabilities to the possible next tokens. Follow one answer, “7”, through one training batch. We ask the same question three times: *what is the probability of “7” after this prompt?*

1. **The engine draws “7”.** At that moment the engine gave it probability 0.20. We save 0.20 next to the answer.
2. **The trainer receives “7”, before any learning.** It runs its own copy of the same weights on the same prompt and gets 0.25. We save that number too.
3. **The trainer learns from the batch.** “7” was correct, so each optimizer step raises its probability. We ask again after every step: 0.25 at first, then, say, 0.275.

Each of these probabilities has a name and a symbol:

| Step | Who answers | Name | Symbol | Probability of “7” | Changes while we train on this batch? |
|---|---|---|---|---|---|
| 1 | Engine, when it draws | **Behavior policy** | $\mu$ | 0.20 | No, saved once |
| 2 | Trainer, before learning | **Proximal policy** | $\pi_{\text{old}}$ | 0.25 | No, saved once |
| 3 | Trainer, while learning | **Current policy** | $\pi_\theta$ | 0.25, then 0.275 | Yes, after every optimizer step |

There is only one model here. The engine and the trainer start with the same weights, and rows 2 and 3 are the same trainer at different times. Only row 3 carries a gradient, because $\theta$ are the weights being trained. The other two are plain recorded numbers.

Why keep all three? Because we compare neighbouring rows, and each comparison answers a different question:

| Compare | Question | Ratio for “7” |
|---|---|---|
| Row 2 with row 1 | How much did the two programs disagree before any learning? | $\rho = \pi_{\text{old}}/\mu = 0.25/0.20 = 1.25$ |
| Row 3 with row 2 | How much has the trainer learned from this batch? | $r = \pi_\theta/\pi_{\text{old}} = 0.25/0.25 = 1$ at first, then $0.275/0.25 = 1.10$ |

The second ratio, $r$, is the GRPO ratio you already know from 16.1. The first, $\rho$, is new, and it stays at 1.25 for the whole batch because both of its numbers are saved.

What does 1.25 tell us to do? In 100 draws the engine produces about 20 sevens on average, while the trainer’s starting policy would produce about 25. Sevens are underrepresented in our data, so we count each one as 1.25 sevens: $20 \times 1.25 = 25$.

When the next batch of answers arrives, all three are measured again. The **reference policy** from 16.1 is something else: a frozen copy of the original model, used only for the optional penalty on drifting away from it across the whole training run.

For a multi-token answer $o$, repeat the comparison at each position $t$. Both programs see the same **prefix** $s_t$, meaning the prompt and the answer tokens preceding $o_t$. In code we store log-probabilities, so division becomes subtraction:

$$
\rho_t = \frac{\pi_{\text{old}}(o_t\mid s_t)}{\mu(o_t\mid s_t)}, \qquad
\log\rho_t = \log\pi_{\text{old}}(o_t\mid s_t)-\log\mu(o_t\mid s_t).
$$

If the rollout distribution equals the trainer’s starting policy, the batch is **on-policy** at collection and the mismatch ratios equal one. When they differ, we are using samples from one policy to improve another. That is the **off-policy** part of this update.

### 2.2 Why the uncorrected gradient is wrong

The arithmetic example counted sevens. Now consider every possible answer. We want to increase the current policy’s expected reward $J(\theta)=\mathbb E_{o\sim\pi_\theta}[R(o)]$. From 15.2 its gradient is

$$
\nabla_\theta J=\mathbb E_{o\sim\pi_\theta}[R(o)\,\nabla_\theta\log\pi_\theta(o)].
$$

The expectation tells us how often each answer should contribute its reward times its gradient. An average over engine draws gives each answer frequency $\mu(o)$. To represent a target policy $\pi$, multiply each contribution by $\pi(o)/\mu(o)$. This is **importance sampling**. For any contribution $f(o)$ the cancellation is explicit:

$$
\mathbb E_{o\sim\mu}\!\left[\frac{\pi(o)}{\mu(o)}f(o)\right]
=\sum_o \mu(o)\frac{\pi(o)}{\mu(o)}f(o)
=\mathbb E_{o\sim\pi}[f(o)].
$$

This argument requires **coverage** (also called the *support condition*). Every answer with positive target probability must have a chance of appearing in the engine’s draws. If top-k sampling excludes “7” entirely, there will be zero sevens in every batch. Multiplying their contribution by a larger weight cannot recover them.

For an answer that can be sampled, the full ratio factors into two pieces:

$$
\frac{\pi_\theta}{\mu} =
\underbrace{\frac{\pi_\theta}{\pi_{\text{old}}}}_{\text{change during learning}}\,
\underbrace{\frac{\pi_{\text{old}}}{\mu}}_{\text{mismatch at collection}}.
$$

For “7” on the later pass this reads $1.10\times1.25=1.375$. Keeping the pieces separate lets us apply GRPO’s clip to the part the optimizer controls.

### 2.3 Decoupled objective and truncated importance sampling

In 16.1 the group-relative advantage $\hat A$ told us whether this answer scored above or below its peers. GRPO multiplied that advantage by the update ratio $r$, then clipped the incentive to keep moving $r$ in the same direction. We can keep that calculation and weight its result by how well represented this answer was at collection. Separating these roles is called a **decoupled objective**:

$$
J^{\mathrm{dec}}=\mathbb E_{o\sim\mu}\!\left[
 w\min\!\left(r\hat A,\operatorname{clip}(r,1-\epsilon,1+\epsilon)\hat A\right)\right],
\qquad r=\frac{\pi_\theta}{\pi_{\text{old}}},\quad w=\min(\rho,C).
$$

There are two limits in this expression. The GRPO clip, with width $\epsilon$, limits the benefit of further changing the current policy on this sample. The cap $C$ limits the influence of a sample that was rare under the engine. For “7”, a cap of 2 keeps the full correction of 1.25. If the engine gave another token probability 0.001 and the trainer gave it 0.02, its raw weight would be 20. Capping it at 2 makes the estimate less sensitive to one lucky draw, at the cost of undercounting that token. This trade-off is **truncated importance sampling (TIS)**. During backpropagation $w$ is a constant because both numbers used to compute it were recorded for this batch.

So far “7” was one draw. A reasoning trace takes many draws, and each token determines the prefix for the next. There are two common ways to weight it:

$$
w^{\mathrm{tok}}_t=\min(\rho_t,C), \qquad
w^{\mathrm{seq}}=\min\!\left(\exp\!\left(\sum_{t=1}^{T}\log\rho_t\right),C\right).
$$

- A **token weight** corrects the choice at the observed prefix. It leaves untouched how often the engine reached that prefix. That makes it a lower-variance approximation for a long answer. The analysis in the verl notes bounds the resulting bias on the order of $T^2\Delta_{\max}$ under its assumptions, where $\Delta_{\max}$ measures the largest per-token discrepancy.
- A **sequence weight** accounts for the path to the prefix as well. The probability of a whole answer is the product of its conditional token probabilities, so its exact ratio is the product of the token ratios. Adding log-ratios computes that product in log space. Under coverage the uncapped ratio exactly reweights functions of a single completion. Long products can vary widely, and a cap introduces bias.

A **rejection mask** gives a third option. Keep a response only if its raw sequence ratio is inside chosen bounds. To judge the typical discrepancy per token, use the geometric mean $\exp(\sum_t\log\rho_t/T)$ in that check. In 16.3 we rejected answers based on what the verifier thought of their content. Here even a correct answer can be dropped because the two programs disagree too much about its probability.

### 2.4 Measuring the mismatch

Before choosing a correction, score the recorded tokens once in each program. Compare only response positions. Three readings of the same log-ratios answer different questions:

| Question | Calculation | Interpretation |
|---|---|---|
| How far apart are typical tokens, and how bad is the worst? | Mean and maximum of $\lvert\log\rho_t\rvert$ | Absolute values keep disagreements in opposite directions from cancelling. |
| How different are the next-token distributions on visited prefixes? | Mean of $\rho_t-\log\rho_t-1$ over sampled response tokens | This is the **K3 estimator** of KL divergence from engine to trainer under matching support. Zero means agreement on the observed tokens. |
| Does disagreement accumulate over an answer? | Largest $\lvert\sum_t\log\rho_t\rvert$ across responses | A large value flags a sequence whose raw weight is far from one, even if individual tokens look ordinary. |

Why does K3 work? At a fixed prefix, $\mathrm{KL}(\mu\|\pi_{\text{old}})$ is the engine’s average of $-\log\rho_t$. With matching support, its average of $\rho_t$ is one, so adding $\rho_t-1$ preserves that expectation. The resulting contribution is nonnegative for each draw because $x-1\geq\log x$. If sampling removed tokens to which the trainer assigns mass, $\mathbb E_\mu[\rho_t]$ can be less than one. Check coverage before interpreting this statistic as KL.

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

**K3 by hand.** For $\rho = 1.25$: $1.25 - \ln 1.25 - 1 = 1.25 - 0.2231 - 1 = 0.0269$. For $\rho = 0.5$: $0.5 + 0.6931 - 1 = 0.1931$. Both positive, as promised.

**Length makes small noise large.** Suppose every token's $\log \rho_t$ is independent noise with standard deviation $\sigma = 0.01$. The sequence log-ratio is a sum of $T$ such terms, so its standard deviation is $\sigma\sqrt{T}$: $0.1$ at $T = 100$, $0.32$ at $T = 1000$, $1.0$ at $T = 10{,}000$. At $T = 10{,}000$ a typical sequence weight is $e^{\pm 1}$, i.e. between $0.37$ and $2.7$. That is why long reasoning traces make sequence-level weights noisy, and why the cap fires more often on long responses (part B of the experiment: 0% capped at $T = 100$, 24% at $T = 10{,}000$).

**One update by hand.** Return to “7”. Suppose its advantage is $+1$, the GRPO clip width is $0.2$, and the TIS cap is 2. At the start $r=1$, so its contribution to the objective is $1.25\times1=1.25$. On the later pass $r=1.10$, which is inside the clip interval, and its contribution becomes $1.25\times1.10=1.375$. If $r$ reaches $1.30$, the positive-advantage term levels off at $1.25\times1.20=1.50$. The correction stayed fixed while the trainer learned.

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

### 5.3 The consequence, computed exactly

Can a run look stable while learning the wrong answer probabilities? We can check if we choose a task small enough to calculate the optimum in advance. A **bandit** here means that the model makes one choice and immediately receives its reward. Use $K = 4$ actions, policy $\pi = \operatorname{softmax}(\theta)$, rewards $r = (1, 0, 0, 0)$, uniform reference policy and the KL-regularized objective of 15.2:

$$
J(\theta) = \mathbb{E}_{a\sim\pi}[r(a)] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}), \qquad \pi^*(a) \propto \pi_{\text{ref}}(a)\,e^{r(a)/\beta}.
$$

With $\beta = 0.5$ the optimum is $\pi^* = (0.711, 0.096, 0.096, 0.096)$: $e^{2} = 7.39$ against $1, 1, 1$, divided by $10.39$. The "engine" samples from $\mu = \operatorname{softmax}(\theta + \delta)$ with a fixed bias $\delta = (-1, +1, 0, 0)$: it under-samples the good action. `softmax_bandit_gradient` sums over all four actions instead of sampling, so there is no noise:

$$
g = \sum_a \mu(a)\, w(a)\, \tilde R(a)\, (e_a - \pi), \qquad \tilde R(a) = r(a) - \beta\big(\log\pi(a) - \log\pi_{\text{ref}}(a)\big),
$$

where $e_a$ is the vector with a one at the selected action and zeros elsewhere, $\tilde R$ is the reward adjusted for the reference penalty, and $e_a - \pi$ is $\nabla_\theta \log\pi(a)$ for a softmax. With $w = \pi/\mu$ this is exactly $\nabla_\theta J$ (`test_is_gradient_equals_true_gradient` checks it against autograd). After 2000 exact ascent steps (experiment part C):

```text
optimum pi* = [0.711 0.096 0.096 0.096]
no correction  pi = [0.486 0.209 0.153 0.153]  KL = 1.18e-01
TIS cap 1.0    pi = [0.541 0.153 0.153 0.153]  KL = 6.49e-02
TIS cap 1.5    pi = [0.638 0.121 0.121 0.121]  KL = 1.23e-02
TIS cap 2.0    pi = [0.711 0.096 0.096 0.096]  KL = 1.03e-07
full IS        pi = [0.711 0.096 0.096 0.096]  KL = 1.03e-07
```

Without correction the update converges, smoothly and confidently, to the **wrong** policy: it puts too much mass on the action the engine over-samples. Nothing diverges, and no loss curve would warn you. Full importance weights reach $\pi^*$. TIS sits in between: at $\pi^*$ the largest ratio is $\pi^*(0)/\mu(0) = 1.95$, so a cap of 2 leaves the gradient uncapped at the optimum; caps of 1.5 or 1 fire on the good action and leave a bias.

For a final test, give the fourth action reward 0.5 and forbid the engine from choosing it. The optimum now assigns it probability 0.225. If the engine can never produce an action ($\mu(a) = 0$, as with top-k or top-p truncation), no weight can bring its term back:

```text
support mismatch, optimum pi* = [0.61  0.083 0.083 0.225]
no correction  pi = [0.786 0.106 0.106 0.002]  KL = 2.44e-01
full IS        pi = [0.786 0.106 0.106 0.002]  KL = 2.44e-01
```

The fix there is not a weight. Either score the tokens under the same truncated distribution in the trainer, or sample without truncation during RL.

<div class="callout warn"><p>The toy uses a fixed, systematic engine bias so that the effect is exact and visible. Real numerical mismatch is mostly small and noisy, with occasional large outliers on low-probability tokens. Its effect on a real run is not a clean fixed point but extra bias and variance that compound over many updates. The 2026 study cited in section 7 reports that this alone can collapse training. The toy shows the direction of the error, not its size in practice.</p></div>

## 6. What the frameworks do, and what it costs

**Recomputing $\pi_{\text{old}}$.** The trainer runs one extra forward pass, without gradients, over every rollout. With the 07.4 accounting (forward $\approx 2PN$ FLOPs, forward plus backward $\approx 6PN$), that adds about a third of a training step's compute, plus a full pass over the rollouts' activations in memory (no saved activations, since there is no backward). Many stacks pay this anyway, because PPO with several updates per batch needs a fixed $\pi_{\text{old}}$.

**Engine log-probabilities.** The engine already has the logits when it samples, so returning $\log\mu$ of the sampled token is nearly free: $4$ bytes per generated token in fp32. For $B = 512$ completions of $T = 8192$ tokens that is $512 \cdot 8192 \cdot 4 = 16.8$ MB.

**The weights and the metrics.** Element-wise operations on $(B, T)$ tensors: negligible next to the forward pass.

**Batch-invariant or bitwise-aligned kernels.** They give up some of the shape-dependent tuning that makes kernels fast. vLLM documents a performance cost without a single number, because it depends on the model and hardware. You pay it on every rollout token, so it is the expensive option; its value is that it removes the mismatch instead of correcting it, which is what you want when you are debugging.

**Choosing what to measure on a run.** Start by recording the token-level metrics alongside reward. If they spike, check token alignment, sampling settings and checkpoint versions. Then replay a fixed request under different batch shapes. A reproducible change with batch shape gives you a specific kernel behaviour to investigate.

**Framework examples.** verl calls the three-policy implementation *decoupled*. Its *bypass* mode anchors PPO directly at the engine distribution. It also supports token and sequence weights and several rejection rules. These are different ways of using the two sets of recorded probabilities. [verl rollout-correction notes](https://github.com/volcengine/verl/blob/main/docs/algo/rollout_corr_math.md).

On a 30B mixture-of-experts model, the Qwen team reported that a plain policy gradient with importance correction was its most stable on-policy configuration. The team also used **routing replay**, recording which experts processed a rollout token and using those same experts when the trainer scored it. This targets the routing difference described in section 1. The result describes their setup. [Qwen RL stability study](https://arxiv.org/abs/2512.01374).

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

(a) $w^{\text{tok}} = (1.105,\ \min(2.718, 2) = 2,\ 1)$.
(b) $\prod\rho = e^{1.1} = 3.004$, so $w^{\text{seq}} = \min(3.004, 2) = 2$ for all three tokens.
(c) $\rho - \log\rho - 1$: $1.105 - 0.1 - 1 = 0.0052$; $2.718 - 1 - 1 = 0.718$; $0$. Mean $= 0.723/3 = 0.241$.
(d) $3.004 > 2$, so the sequence is rejected. The geometric mean $e^{1.1/3} = 1.443$ would pass $[0.5, 2]$ but fail a tight band such as $[0.999, 1.001]$.
Check: `truncated_is_weights`, `mismatch_metrics` and `ratio_rejection_mask` on these tensors.

</details>

## Implementation exercise

The engine samples at temperature $\tau = 0.8$: it draws from $\operatorname{softmax}(z/\tau)$. The trainer computes `log_softmax(z)`. Using `toy_logprobs`-style code, (1) measure the mismatch this alone causes on random logits with `mismatch_metrics`, and (2) write `tempered_logprobs(logits, tokens, temperature)` so that the trainer scores the distribution the engine actually sampled from. Then show the mismatch is gone.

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

With $\tau = 0.8$ on random logits of unit scale, the untempered trainer gives a mean $|\log\rho|$ of about $0.2$ (it grows with the logit scale): five orders of magnitude above the fp32 rounding effect of section 5.1. `tempered_logprobs` gives $0$ difference against an engine that uses the same formula. If the engine also applies top-k or top-p, the trainer must apply the same truncation and renormalize, otherwise you are back to the support mismatch of section 5.3.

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

<details><summary>In the toy bandit, why did the uncorrected update converge to the wrong policy instead of diverging?</summary>

Its expected gradient is a smooth vector field with its own fixed point, where $\sum_a \mu(a)\tilde R(a)(e_a - \pi) = 0$, which is not where $\nabla J = 0$. It converges confidently to that point. That is what makes the bug dangerous: no instability, just a worse answer.

</details>

<details><summary>Can importance sampling correct for top-p truncation in the engine? What should you do instead?</summary>

No. Tokens with $\mu(a) = 0$ are never sampled, so no weight can reintroduce their contribution (section 5.3). Apply the same truncation and renormalization when computing $\log\pi_{\text{old}}$ and $\log\pi_\theta$, or sample without truncation during RL.

</details>

## Advanced extension: score centering (added 2026-11-09)

Capping a weight leaves some mismatch in the update. How can we tell whether the remaining gradient actually learned anything from the reward? Try a case where the reward carries no information at all. The CPU experiment in §E.5 runs that test, then returns to the four-action problem from §5.3.

### E.1 Intuition: a push that ignores the rewards

Use the plain policy-gradient rule from 15.2 and give every sampled answer reward $+1$. The expected reward is exactly one for every policy, so its true gradient is zero. Yet each individual update still makes the sampled token more likely. If the engine draws “7” more often than the trainer would, the trainer gets too many pushes toward “7”. Across many draws it starts to imitate the engine. This is the same learning signal as training a student model to reproduce a teacher’s distribution.

For GRPO, identical rewards across an entire group give zero advantages. The problem reappears *within an answer*. Suppose a first token determines whether the answer will succeed. A later choice of punctuation has no effect on the reward, but it inherits the successful answer’s positive advantage. At that prefix, a sampling mismatch can push the trainer toward the engine’s punctuation preferences. **Score centering** removes the average push at each prefix. To see what is being subtracted, we need to identify the gradient contributed by a single token.

### E.2 Mathematics

At one prefix, let $p_v$ be the trainer's probability of next token $v$ and $q_v$ the sampler's (the $\mu$ of section 2.1). Let $s_v = \nabla_\theta \log p_v$ be the **score**, a vector with one entry per parameter, and $y$ the sampled token. $R$ is the reward or advantage, and $\mathbb{E}_q$ averages over the sampler's choices. Define the sampler's **expected score**:

$$
\bar s = \sum_v q_v\, s_v .
$$

Using $\mathbb{E}[AB] = \mathbb{E}[A]\,\mathbb{E}[B] + \mathrm{Cov}(A,B)$, the uncorrected update splits into two parts:

$$
\mathbb{E}_q[R\, s_y] = \underbrace{\mathbb{E}_q[R]\,\bar s}_{\text{drift}} + \underbrace{\mathrm{Cov}_q(R, s_y)}_{\text{signal}} .
$$

- **Drift** depends on the rewards only through their mean. On-policy, $q = p$, and $\bar s = \sum_v p_v \nabla \log p_v = \nabla \sum_v p_v = \nabla 1 = 0$, so it vanishes.
- **Signal** is the part that compares tokens by their rewards.

Score centering replaces $s_y$ by the **centered score** $\tilde s_y = s_y - \bar s$. Since $\mathbb{E}_q[\tilde s_y] = 0$:

$$
\mathbb{E}_q[R\,\tilde s_y] = \mathrm{Cov}_q(R, s_y).
$$

To implement the subtraction, maximize the following scalar. The notation $\mathrm{sg}$ means **stop-gradient**: use the recorded probability as a fixed coefficient while differentiating the trainer’s log-probabilities.

$$
R\Big(\log p_y - \sum_v \mathrm{sg}[q_v]\, \log p_v\Big),
$$

whose gradient is exactly $R\,\tilde s_y$. On-policy this gradient is identical to the plain one, for every sample and not just on average.

**Group centering does not do this.** GRPO's advantage makes the mean reward zero over the whole group, but drift is computed at each prefix, using $\mathbb{E}_q[R \mid \text{prefix}]$. After a good first token, the expected advantage of the remaining tokens is positive, so drift remains there.

**How do we compute the average without sending the whole vocabulary?** Here *top-k* describes what we **record**. The engine may still sample a token outside those k entries. Logging $q_v$ for the whole vocabulary at each token is too expensive, so the engine logs its $k$ most likely tokens $H$ (the head). The unknown tail is modelled as the trainer's tail, rescaled to the right mass:

$$
\hat q_v = \begin{cases} q_v & v \in H \\ \rho\, p_v & v \notin H \end{cases}, \qquad \rho = \frac{1 - \sum_{v\in H} q_v}{1 - \sum_{v\in H} p_v}.
$$

Because $\sum_v p_v s_v = 0$ over the full vocabulary, the tail sum equals minus a head sum, so only head tokens appear:

$$
\sum_v \hat q_v s_v = \sum_{v\in H} (q_v - \rho\, p_v)\, s_v .
$$

This is an approximation: the real tail need not have the trainer's shape.

**With importance weights.** Weight first, then center. With $w_v = f(p_v/q_v)$, for example $f(r) = \min(r, C)$, the per-token update is

$$
R\Big(w_y s_y - \sum_v q_v w_v s_v\Big),
$$

and with top-k the coefficient becomes $q_v w_v - \alpha p_v$, with $\alpha = \rho f(1/\rho)$. With exact importance sampling, $f(r) = r$, the expected score $\sum_v p_v s_v$ is zero, so centering does nothing: there is no drift left to remove. Centering earns its place when weights are truncated, masked or absent.

### E.3 Worked examples

**Drift and signal.** Work directly with three logits so we can draw the gradient as three numbers. For softmax the score is $s_v=e_v-p$, where $e_v$ is one at the chosen token and zero elsewhere. Take $p = (0.5, 0.3, 0.2)$, $q = (0.6, 0.2, 0.2)$, $R = (1, 0, 0)$.

- $\bar s = q - p = (0.1, -0.1, 0)$ and $\mathbb{E}_q[R] = 0.6$.
- Drift: $0.6\,\bar s = (0.06, -0.06, 0)$.
- Signal, $q_v(R_v - 0.6)$ per entry: $(0.24, -0.12, -0.12)$.
- Sum: $(0.30, -0.18, -0.12)$, which equals $0.6\, s_0 = 0.6\,(0.5, -0.3, -0.2)$, the uncorrected update.

**Constant reward.** With $R = 1$ the centered scores are $\tilde s_0 = (0.4, -0.2, -0.2)$, $\tilde s_1 = (-0.6, 0.8, -0.2)$, $\tilde s_2 = (-0.6, -0.2, 0.8)$. Their $q$-weighted average is $0.6\tilde s_0 + 0.2\tilde s_1 + 0.2\tilde s_2 = (0, 0, 0)$.

**Why group centering misses it.** Two tokens. The first decides the reward: advantage $+1$ after token 0, $-1$ after token 1, each with probability $0.5$, so the group mean is 0. The second token cannot change the reward, so its true gradient is 0. After first token 0, take $p = (0.5, 0.5)$ and $q = (0.8, 0.2)$ at the second token. The uncorrected update there is $+1 \cdot (q - p) = (0.3, -0.3)$, pure drift. Centered, it is $(0, 0)$.

**Top-k.** $p = (0.5, 0.3, 0.15, 0.05)$, $q = (0.6, 0.25, 0.1, 0.05)$, $H = \{0, 1\}$. Then $\rho = 0.15 / 0.2 = 0.75$, and the head coefficients are $0.6 - 0.375 = 0.225$ and $0.25 - 0.225 = 0.025$. The estimate is $\hat s = (0.1, -0.05, -0.0375, -0.0125)$, against the true $\bar s = q - p = (0.1, -0.05, -0.05, 0)$. The head entries match; the tail entries carry the approximation error.

### E.4 Tensor shapes, dtype, device

| Tensor | Shape | dtype | Device | Note |
|---|---|---|---|---|
| `train_logp` | $(B, T, V)$ | float32 | trainer GPU | requires grad; the only input that carries gradient |
| `head_ids` | $(B, T, k)$ | int32/int64 | engine, then trainer | logged at rollout |
| `head_sampler_logp` | $(B, T, k)$ | float32 | engine, then trainer | after sampling transforms |
| `sampled_sampler_logp` | $(B, T)$ | float32 | engine, then trainer | needed even if the sampled token is outside the head |
| `advantages` | $(B,)$ | float32 | trainer GPU | detached |
| coefficients $q_v w_v - \alpha p_v$ | $(B, T, k)$ | float32 | trainer GPU | detached |

### E.5 From scratch: `llmre.rl.score_centering`

Read `top_k_score_centered_objective` in `code/src/llmre/rl/score_centering.py` in three passes. First `gather` looks up the trainer’s scores at the token IDs saved by the engine. Then the two tail masses determine how much to subtract at this prefix. Finally the function subtracts that correction from the weighted log-probability of the sampled token and multiplies by the answer’s advantage. Only the trainer log-probabilities in those final terms need gradients.

```python
def top_k_score_centered_objective(train_logp, head_ids, head_sampler_logp, tokens,
                                   sampled_sampler_logp, advantages, mask=None,
                                   weight_fn=None, reduction="mean", eps=1e-6):
    f = weight_fn or _unit_weight
    m, R = _mask_and_rewards(tokens, advantages, mask)
    train_head = train_logp.gather(-1, head_ids)
    q_head = head_sampler_logp.detach().exp()
    p_head = train_head.detach().exp()
    q_tail = (1.0 - q_head.sum(dim=-1, keepdim=True)).clamp_min(eps)
    p_tail = (1.0 - p_head.sum(dim=-1, keepdim=True)).clamp_min(eps)
    rho = q_tail / p_tail
    alpha = rho * f(1.0 / rho)
    w_head = f((train_head.detach() - head_sampler_logp.detach()).exp())
    coef = (q_head * w_head - alpha * p_head).detach()
    correction = (coef * train_head).sum(dim=-1)
    sampled = train_logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    w_y = f((sampled.detach() - sampled_sampler_logp.detach()).exp())
    return _reduce(R * (w_y.detach() * sampled - correction), m, reduction)
```

The estimator is defined on the policy-gradient form $R \log p_y$. Apply it to the plain policy-gradient objective derived above. The clipped GRPO objective has a different gradient once the clip activates. The tests check that on-policy gradients match GRPO's first step, that the hand examples above come out, and that a head covering the whole vocabulary reproduces the exact version.

Run it with `cd code && PYTHONPATH=src python experiments/rl_score_centering.py`. Part A uses a constant reward:

```text
plain PG         pi = [0.072 0.534 0.197 0.197]  KL(pi||sampler) = 4.28e-17
score centering  pi = [0.25 0.25 0.25 0.25]  KL(pi||sampler) = 2.40e-01
```

Plain policy gradient turned into the sampler, learning nothing about the task. Score centering did not move. Part B reuses the bandit of section 5.3:

```text
optimum pi* = [0.711 0.096 0.096 0.096]
no correction    pi = [0.486 0.209 0.153 0.153]  KL = 1.18e-01
TIS cap 1.0      pi = [0.541 0.153 0.153 0.153]  KL = 6.49e-02
SC               pi = [0.711 0.096 0.096 0.096]  KL = 9.53e-17
SC + TIS cap 1.0 pi = [0.711 0.096 0.096 0.096]  KL = 1.94e-16
```

In this one-step bandit the centered update is $q_a(R_a - \mathbb{E}_q[R])$, which is zero exactly when all $R_a$ are equal, and that is the condition for the optimum. Part C is the counterweight. It reports the cosine between each expected update and the true gradient at one point, as the mismatch grows:

```text
bias x1  PG +0.861  TIS2 +0.981  SC +0.869  SC+TIS2 +0.979
bias x3  PG +0.620  TIS2 +0.636  SC +0.470  SC+TIS2 +0.292
bias x5  PG +0.614  TIS2 +0.614  SC +0.378  SC+TIS2 +0.121
```

A cosine of one means the proposed step points in exactly the true gradient direction. At the largest bias shown, centering alone gives 0.378 even though it reached the optimum in part B. Centering measures the covariance **under the sampler**, so tokens the sampler rarely picks get little signal. This is one point on a toy, so read it as a warning about the mechanism, not a ranking of the methods; the real experiments below rank them differently.

### E.6 Cost and what the systems do

**Compute.** No extra forward pass: the head log-probabilities are a `gather` on tensors the trainer already has. The paper reports top-k overhead within 1% of baseline training wall-clock time on 0.6B and 30B models.

**Rollout storage.** Each token now needs $k$ log-probabilities and $k$ ids, 8 bytes per head entry. For $B = 512$, $T = 8192$ (about 4.19M tokens), $k = 128$ costs about 4.3 GB per batch and $k = 8$ about 268 MB, against the 16.8 MB of section 6.

**Publicly documented:**

- Marek and Ryabinin ([arXiv 2609.20807](https://arxiv.org/abs/2609.20807), September 2026; **author results**) use REINFORCE with group-centered rewards, $k = 128$, and find $k = 32$ matches full centering in their settings. On Qwen3-30B-A3B-Base with an INT8 sampler and INT4 KV cache they report training accuracy of 30% for centering, 12% for TIS and under 5% for the other methods. With mild FP8 quantization, uncorrected policy gradient was already stable at 58%, so the correction is not always needed. Under staleness (engine synced every 64 steps) centering composed with importance sampling beat centering alone. The authors state that their headline results use deliberately severe mismatch on short sequences, as a proxy for long training under milder mismatch.
- [Nathan Lambert's RLHF book](https://rlhfbook.com/c/06-policy-gradients) presents the same estimator and recommends it alongside TIS rather than instead of it. It derives from the paper and is not independent evidence.
- [TRL v1.17.0](https://github.com/huggingface/trl/releases/tag/v1.17.0) (October 2026) makes centering with masked importance sampling the default (`score_centering=True`, ratio bounds 0.5 and 5.0), using the engine's top 8 tokens. It reports an FP8 sampler matching bf16 at 0.72 **(maintainer claim, no error bars seen)**. Its release notes give a 15–20% generation-throughput cost; later comments on [the PR](https://github.com/huggingface/trl/pull/7760) report 2–59% depending on vLLM version and server count. $k = 8$ is smaller than anything the paper tests.

**Reasonable industry practice:** log the sampler's head mass each step; when it falls, the tail approximation is doing more of the work. **Inference:** that centering is enough on long agentic rollouts under mild mismatch is not established; the published experiments do not test that regime directly.

### E.7 Which correction when

| Situation | Reasonable first choice | Why |
|---|---|---|
| Engine and trainer can be made to agree | Remove the mismatch (section 5.1) | no estimator needed |
| Small numerical mismatch | Measure first; plain PG or TIS may be enough | the 58% FP8 result |
| Heavy quantization | Score centering, optionally with TIS or masking | removes drift, no large weights |
| Stale rollouts | Centering composed with importance weights | the sampler is far from the trainer, so covariance under it is a poorer signal |
| Top-k or top-p sampling | Score under the same truncation first (section 5.3) | centering's expectation must be over the distribution actually sampled |

### Exercise: drift by hand

$p = (0.4, 0.4, 0.2)$, $q = (0.5, 0.3, 0.2)$, $R = (2, 0, 0)$, softmax logits. Compute (a) $\bar s$, (b) drift, (c) signal, (d) the centered update when $y = 0$.

<details><summary>Hint</summary>

For softmax logits, $\bar s = q - p$. The signal entry for token $v$ is $q_v(R_v - \mathbb{E}_q[R])$.

</details>

<details><summary>Stronger hint</summary>

$\mathbb{E}_q[R] = 0.5 \cdot 2 = 1$. For (d), $s_0 = e_0 - p = (0.6, -0.4, -0.2)$.

</details>

<details><summary>Solution</summary>

(a) $\bar s = (0.1, -0.1, 0)$. (b) Drift $= 1 \cdot \bar s = (0.1, -0.1, 0)$. (c) Signal $= (0.5 \cdot 1, 0.3 \cdot (-1), 0.2 \cdot (-1)) = (0.5, -0.3, -0.2)$. (d) $\tilde s_0 = s_0 - \bar s = (0.5, -0.3, -0.2)$, and $R\,\tilde s_0 = (1, -0.6, -0.4)$.

</details>

### Implementation exercise: how large must k be?

On random $(B, T, V)$ logits, build a sampler by adding Gaussian noise to the trainer's logits. For $k \in \{1, 2, 8, 32, V\}$, compute the error of the reconstruction, $\sum_v |\hat q_v - q_v|$, averaged over tokens. Repeat with noise on a sharply peaked distribution (multiply the logits by 5). Then log the head mass next to the error.

<details><summary>Hint</summary>

Use `topk` on the sampler's logits for the head, then build $\hat q$ from $\rho$ and the trainer's tail.

</details>

<details><summary>Stronger hint</summary>

Set the head entries of a tail mask to zero with `scatter`, so that `q_hat = q_head_filled + rho * p * tail_mask`.

</details>

<details><summary>Solution</summary>

```python
def tail_model_error(train_logits, sampler_logits, k):
    p, q = train_logits.softmax(-1), sampler_logits.softmax(-1)
    ids = q.topk(k, dim=-1).indices
    head = torch.zeros_like(q, dtype=torch.bool).scatter(-1, ids, True)
    q_tail = (q * ~head).sum(-1, keepdim=True).clamp_min(1e-6)
    p_tail = (p * ~head).sum(-1, keepdim=True).clamp_min(1e-6)
    q_hat = torch.where(head, q, (q_tail / p_tail) * p)
    return (q_hat - q).abs().sum(-1).mean()
```

The error falls as $k$ grows and is about 0 at $k = V$. Peaked distributions need a smaller $k$ for the same head mass, which is what makes small heads workable on real language models.

</details>

### Debugging exercise

Training diverges after adding centering. The code is:

```python
coef = q_head - rho * train_head.exp()
correction = (coef * train_head).sum(-1)
loss = -(adv * (sampled_logp - correction)).mean()
```

What is wrong?

<details><summary>Solution</summary>

`coef` still depends on the trainer through `train_head.exp()`, and possibly through `rho`. Backpropagation then differentiates the coefficient too, adding a term that is not in the estimator. Compute `p_head` and `rho` from detached values, or detach `coef`. Then check that a full-vocabulary head reproduces the exact version, as `test_full_head_matches_full_centering` does.

</details>

### Common mistakes

- **Using the trainer's probabilities as $q$.** Then $\bar s = 0$ and centering does nothing.
- **Logging head probabilities before temperature or truncation.** $q$ must be the distribution actually sampled.
- **Assuming the group-relative advantage already handles this.** It handles the group mean, not the mean at each prefix.
- **Multiplying the correction into a clipped surrogate without deriving it.** The derivation above is for the policy-gradient form.
- **Treating top-k centering as exact.** Watch the head mass.

### What to read / what to skip

- **Marek and Ryabinin, 2609.20807:** read sections 3–4 and appendix A (estimator, top-k, composition with IS); skim the method-by-method figures.
- **RLHF book, score-centering section:** a short restatement if you want a second presentation.
- **Cameron Wolfe, [Score Centering](https://cameronrwolfe.substack.com/p/score-centering):** a long survey of the mismatch methods around it (CISPO, IcePop, TOPR, DPPO).
- **TRL PR #7760:** read for what a production default looks like and how much the cost estimates moved during review.

### Check yourself: score centering

<details><summary>All rewards are +1 and the engine differs from the trainer. What does the uncorrected policy gradient do, and what does score centering do?</summary>

The uncorrected update pulls the trainer toward the engine (distillation), since its expected value is $\bar s$. Centering has expected update zero.

</details>

<details><summary>GRPO's advantages sum to zero in each group. Why can drift still appear?</summary>

Drift uses the mean advantage at each prefix. Prefixes that follow good early tokens have positive mean advantage, even though the group mean is zero.

</details>

<details><summary>Why does exact importance sampling make centering unnecessary?</summary>

With $w_v = p_v / q_v$ the expected weighted score is $\sum_v p_v s_v = 0$, so the subtracted vector is zero. Truncated or masked weights leave a nonzero remainder.

</details>

<details><summary>Why is centering alone a weaker choice when rollouts are very stale?</summary>

It removes drift but leaves $\mathrm{Cov}_q(R, s_y)$, measured under the sampler. When the sampler is far from the trainer, that covariance can be a poor estimate of the on-policy direction, so composing with importance weights helps.

</details>

<details><summary>A new engine run shows head mass dropping from 99.9% to 95% with k = 8. What does that tell you?</summary>

More of $\bar s$ now depends on the assumption that the sampler's tail has the trainer's shape. Increase $k$ or investigate why the sampler's distribution flattened, for example heavier quantization.

</details>

## Next

In the arithmetic loop, the verifier tells you whether “7” deserves a reward. The engine’s probability tells you how often that answer enters the batch, and the trainer’s before-and-after probabilities tell you what the optimizer changed. Once you can account for all three, there is another reason a batch might teach you very little. If every answer to a prompt gets the same reward, GRPO has no within-group difference to learn from. Lesson 16.5 uses that observation to choose prompts.

Continue to [16.5 · Where RL prompts come from, and how to build a verifiable set](lessons/module-16/lesson-05.md).
