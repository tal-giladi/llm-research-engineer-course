---
id: "16.1"
module: 16
minutes: 12
practice_minutes: 10
prerequisites: ["15.1", "15.2"]
objectives:
  - Trace sampled answers through a verifier and compute their group-relative advantages.
  - Identify which policy probabilities to cache and which to recompute during training.
  - Inspect a clipped GRPO update and diagnose a missing gradient.
volatility: concept
sources:
  - title: "DeepSeekMath, section 4.1 (v2)"
    url: https://arxiv.org/html/2402.03300v2
  - title: "PyTorch 2.15 torch.std"
    url: https://docs.pytorch.org/docs/2.15/generated/torch.std.html
last_verified: "2026-11-27"
---

# 16.1 · From PPO to GRPO

<div class="prereq">
<p><strong>Prerequisites:</strong> <a href="#/lessons/module-15/lesson-01">15.1 · Bradley-Terry &amp; the reward model</a> (where a reward score comes from) and <a href="#/lessons/module-15/lesson-02">15.2 · Using the reward model: policy gradient &amp; PPO</a> (policy, advantage, critic, the probability ratio and the clipped objective).</p>
<p><strong>You will learn:</strong> who decides what earns a reward and how a verifier applies that rule; how GRPO replaces PPO's learned critic with the mean and spread of rewards in a group of answers to the same prompt; which policy probabilities are cached at sampling time and which are recomputed during training; and how to trace one clipped GRPO update on CPU, including spotting a missing gradient.</p>
<p><strong>Why this matters for ML:</strong> GRPO is the update rule behind DeepSeekMath and DeepSeek-R1 and the default starting point for RL on reasoning. Dropping the critic removes a whole second transformer's weights, gradients and optimizer state, which is a large part of why RL on large models became affordable.</p>
</div>

Imagine training a model to answer “3 + 4”. You choose what earns a reward. The model tries several answers, a checker scores each one, and you use those scores to make successful answers more likely. This example uses both **reinforcement learning with verifiable rewards (RLVR)** and **Group Relative Policy Optimization (GRPO)**. RLVR describes where the scores come from (the arithmetic checker). GRPO describes how the policy uses those scores (compare attempts at the same prompt and update their probabilities). Follow one group through the loop and you can account for every number the optimizer uses.

## 1. GRPO: the overall process

Before any math, here is the whole loop in plain language. The rest of the lesson zooms in on each step.

1. **Set up three things.** A **policy** model, the one you are training. A frozen **reference** model, usually a copy of the policy's starting checkpoint (often the SFT model), which never changes. A **reward mechanism** that turns an answer into a score: either a trained reward model or an automatic verifier, such as a function that checks a math answer.
2. **Take a batch of prompts** from your prompt dataset.
3. **Generate a group per prompt.** For each prompt, let the policy write several answers, for example 8. Those answers to the same prompt form one **group**. While generating, save the probability the policy gave each generated token. These are the **“old policy” probabilities**: a fixed record of how likely each answer was when it was written.
4. **Score every answer** with the reward mechanism. Each answer gets one number.
5. **Compute advantages inside each group.** Compare each answer's score with the other answers to the *same* prompt. Better than the group average gives a positive advantage. Worse gives a negative one. No separate critic network is needed.
6. **Compute the loss and update the policy.** The loss combines three ingredients: the advantages, the ratio of the *current* policy's token probabilities to the saved *old* ones, and a penalty for drifting too far from the reference model. Backpropagate and step the optimizer. You may split the batch into several minibatches, or make a few update passes over the same answers, before moving on. The old probabilities stay fixed during those passes. Only the current ones are recomputed.
7. **Repeat with fresh samples.** Take the next batch of prompts and generate *new* answers with the *updated* policy. Old answers are not reused once you move on. The same prompt may come up again in a later batch, and then it gets a brand-new group.

**Reward-model training is a separate preparation step.** If you use a reward model, you train it beforehand on human preference data ([15.1](lessons/module-15/lesson-01.md)) and then freeze it. During GRPO it only scores answers. It is not updated. The arithmetic verifier simply executes the rule you wrote. In both cases the policy learns from the scores. Given the same sampled answers, scores, and starting policy, the GRPO update is identical whichever scorer supplied them.

The toy below uses 4 answers per group instead of 8, and it leaves out the reference penalty, so you can follow every number by hand.

## 2. Who decides what earns a reward?

As the engineer setting up the run, you choose the task and its **reward function**. For arithmetic, suppose your rule is “award one point if the final answer equals the correct result, zero otherwise.” You can implement that rule as a **verifier**. The course verifier computes the correct result from the problem and compares it with the submitted answer. A human decides the rule once. The verifier applies it automatically to every sample.

The **policy** is the model’s probability distribution over its possible choices. A language model chooses one token at a time given the prompt and the tokens so far. To make the bookkeeping easy, our arithmetic toy chooses a whole numeric answer in one draw. Suppose it samples four times for the same prompt, “3 + 4”.

| Draw | Sampled answer | Verifier’s comparison | Reward |
| --- | --- | --- | --- |
| 1 | 7 | 7 equals 7 | 1 |
| 2 | 9 | 9 differs from 7 | 0 |
| 3 | 7 | 7 equals 7 | 1 |
| 4 | 6 | 6 differs from 7 | 0 |

Even if all four draws had been 9, each would earn zero. Agreement among samples has no say in arithmetic. The **group** matters in the next step, when we ask how well each answer did *relative to the other attempts*. Also notice what the rule measures. A lucky guess of 7 earns the same point as a carefully worked answer. A final-answer verifier alone cannot certify the reasoning that produced it.

For a task such as writing a helpful explanation, the team might collect human rankings and train a **reward model** to predict those preferences. That scorer can supply one number per completion through the same interface. GRPO needs scores from a source you specify. The choice of scorer determines what behavior earns them. [15.1 · Training a reward model](lessons/module-15/lesson-01.md)

## 3. From a reward to an advantage

A reward measures the outcome. An **advantage** measures how much better or worse that outcome was than expected. In the simple PPO example, the **critic** estimates the return from the state before an action. If the observed return is 1 and the critic predicted 0.6, the advantage estimate is $1 - 0.6 = +0.4$. Training a separate transformer critic takes memory for its weights, gradients and optimizer state, as well as compute to fit its predictions. [15.2 · Policy gradient and PPO](lessons/module-15/lesson-02.md)

GRPO already has several attempts at *this very prompt*. It uses their mean reward as the baseline and their spread to set the scale. Let $G$ be the group size, $i$ the draw index, and $r_i$ its reward. The group mean $\mu$, population standard deviation $\sigma$, and advantage $\hat A_i$ are

$$
\mu=\frac{1}{G}\sum_{i=1}^{G}r_i,\qquad
\sigma=\sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_i-\mu)^2},\qquad
\hat A_i=\frac{r_i-\mu}{\sigma+\varepsilon}.
$$

For our four draws the mean is $2/4=0.5$. Each reward is half a point from that mean, so the mean squared deviation is $0.25$ and its square root is $0.5$. The first 7 earns an advantage of approximately $(1-0.5)/0.5=+1$. The 9 gets $(0-0.5)/0.5=-1$. In draw order the advantages are **[+1, −1, +1, −1]**. Positive advantage favors increasing the sampled answer’s probability. Negative advantage favors decreasing it.

Two edge cases help when inspecting training logs. With partial-credit rewards of [2, 0, 1, 1], the mean is 1 and the standard deviation is $\sqrt{0.5}$, giving advantages of roughly [1.414, −1.414, 0, 0]. With four identical rewards, every deviation is zero. The small constant $\varepsilon$ (here $10^{-8}$) makes the division well-defined, so every advantage is zero. That group supplies no reward gradient. A separately enabled regularizer can still supply a gradient.

## 4. One trainable policy, seen at two times

A **rollout** is the sampling phase that produced our four answers. “Old” means *at rollout time for this group*. “Current” means *at the moment we calculate the training loss*. The two labels let you ask a concrete question about the first 7. How likely was this exact answer when we drew it, and how likely is it under the weights we have now?

| When | What the trainer does | What it keeps |
| --- | --- | --- |
| Collect the group | Sample answers. For every sampled choice, save two things together: the answer itself **and** the log-probability the model gave it at the moment it was sampled. The answers alone are not enough, because step 3 needs these log-probabilities as the fixed “old” values. No gradients are kept here. | Prompt, sampled choices, and their fixed rollout log-probabilities, stored side by side. |
| Prepare the update | Score the answers and compute the group advantages. | One fixed advantage per answer. |
| Take an optimizer step | Run the current policy again on the **same prompts from step 1, together with the same answers it gave in step 1**. Nothing new is sampled: we feed prompt + saved answer into the model and read off how likely each saved choice is *now*. This time the forward pass keeps its computation graph, so backpropagation can trace each new log-probability back to the weights and the optimizer gets a gradient for them. Compare these fresh log-probabilities with the saved ones, compute the loss and backpropagate. | Updated policy weights. |
| Reuse or refresh | For another step on this group, recompute only the current policy values. For a fresh group, sample again with the updated policy. | Each group keeps its own rollout values. |

**How many models do you need?** In the course toy, one trainable policy and an arithmetic function are enough. Saved numbers represent the old policy for these particular choices. A separate rollout worker can hold a snapshot of the policy to generate text at scale. Either implementation leaves just one policy for the optimizer to train.

There is one more name in the original GRPO objective. The **reference policy** is a frozen checkpoint, often the supervised fine-tuned starting model. It anchors a KL divergence penalty that discourages drift. The rollout policy refreshes with each new group of samples. The reference can stay fixed across many groups. The course toy omits the KL term, so it needs no reference forward pass.

## 5. What the optimizer computes

Write $q$ for the prompt, $o_i$ for a sampled answer, $\pi_{\rm old}$ for its sampling policy and $\pi_\theta$ for the policy with trainable weights $\theta$. The **probability ratio** compares the very same choice under both versions. Log-probabilities let us compute it by subtraction followed by exponentiation.

$$
\rho_i=\frac{\pi_\theta(o_i\mid q)}{\pi_{\rm old}(o_i\mid q)}
=\exp\big(\log\pi_\theta(o_i\mid q)-\log\pi_{\rm old}(o_i\mid q)\big).
$$

Suppose the rollout probability of 7 was 0.20. Before any update, the current probability is also 0.20, giving a ratio of 1. If a later pass on the same group assigns 7 probability 0.30, its ratio is $0.30/0.20=1.5$. The original reward for 7 is still 1.

GRPO uses PPO’s **clipped surrogate objective**. For each choice we maximize the smaller of two advantage-weighted ratios. The clip half-width $\epsilon$ controls the interval. It serves a different purpose from the tiny division guard $\varepsilon$ above.

$$
J_i=\min\big(\rho_i\hat A_i,\ \operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)\hat A_i\big).
$$

For our 7, use $\hat A_i=+1$ and $\epsilon=0.2$. At ratio 1.5 the two terms are 1.5 and 1.2, so the objective is 1.2. Increasing that ratio further earns no additional benefit on this sample. For the 9 with advantage −1, a ratio of 1.5 gives terms −1.5 and −1.2. The minimum is −1.5, so the objective still penalizes making the unsuccessful answer more likely. Clipping changes the incentive. The actual ratios can lie outside the interval.

On the first pass, $J_i$ has the **value** $\hat A_i$ because the ratio equals 1. Its **gradient** can be nonzero because the current log-probability depends on the trainable weights and the saved denominator is constant. Even when the mean objective prints as zero, successful and unsuccessful choices can produce different gradients. Detaching both sides loses the signal. Differentiating through the same log-probability on both sides makes their derivatives cancel.

With reference regularization, subtract $\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\rm ref})$ from the policy objective. $D_{\mathrm{KL}}$ measures distributional drift and $\beta$ sets its cost. A mean clipped objective of 0.12, KL of 0.04 and weight of 0.1 give $0.12-0.1(0.04)=0.116$. Negate the resulting objective to obtain a loss an optimizer can minimize.

### 5.1 Moving from one answer to many tokens

So far, our toy model made **one choice per answer**: it picked the whole number “7” in a single draw. That kept the arithmetic simple.

A real language model doesn't work that way. It writes an answer **one token at a time**. An answer like “The answer is 7.” might be five or six tokens, and each token is a separate choice the model made.

So how does GRPO handle an answer made of many choices? The DeepSeekMath paper (where GRPO comes from) does it like this:

**1. Compute a ratio for every token, not for the whole answer.**
For each token in the answer, ask two questions:

- When we sampled this answer, how likely was the old policy to pick this token here?
- How likely is the current policy to pick the same token here now?

Both policies see exactly the same context when you ask: the same prompt, plus the same tokens that came before this one in the answer. The ratio of those two probabilities is the token's ratio. It works exactly like the single ratio in the toy.

**2. Every token in an answer gets the same advantage.**
The verifier scores the whole answer, not individual tokens. If the answer was right and earned advantage $+1$, every one of its tokens gets $+1$. If it was wrong with $-1$, every token gets $-1$. (This is called **outcome supervision**: the reward comes only from the final outcome. [17.2 · Process reward](lessons/module-17/lesson-02.md) covers rewarding individual steps instead.)

**3. Clip each token separately, then average.**
Apply the clipped objective from above to each token on its own. Then average over the tokens of each answer, and finally average over all the answers.

Why per token? You could instead multiply all the token ratios together into one ratio for the whole answer and clip that. That gives a different update. A long answer's product of ratios can jump far from 1 even when each token changed only a little, so clipping would cut in at very different places.

**The tensor shapes.**
Say a batch has $B$ prompts, $G$ answers per prompt, and the longest answer has $T$ tokens.

- The log-probabilities (old and current) have shape $(B, G, T)$: one number per token.
- The advantages have shape $(B, G, 1)$: one number per answer, stored in float32. The trailing 1 lets PyTorch copy (broadcast) each answer's advantage across all $T$ of its tokens.
- Answers have different lengths, so shorter ones are padded up to $T$. A boolean **mask** of shape $(B, G, T)$ marks which positions are real generated tokens. Prompt tokens and padding are masked out, so they don't count in the average.

Keep the mask, the log-probabilities, and the advantages on the same device as the model (usually the GPU). [DeepSeekMath v2, §4.1.2](https://arxiv.org/html/2402.03300v2#S4.SS1.SSS2)

GRPO saves the critic’s training cost. Generation still costs time and memory as $G$ and answer length grow, and a learned scorer or KL reference adds forward passes when used. In practice, log both the fraction of correct samples and the fraction of groups with mixed rewards. A run where every answer is wrong and one where every answer is correct both produce zero group advantages, but they call for different decisions about prompt difficulty.

## 6. Interactive lab · Play with one GRPO group

The lab below uses the same four answers to “3 + 4” (7, 9, 7, 6 with rewards 1, 0, 1, 0), now split into tokens. Click through its seven chapters: change the rewards and watch the advantages move, inspect each token's old, current and reference probabilities, drag the ratio across the clip band, take one gradient step, and compare loss reductions. Symbols match this lesson: $\epsilon$ is the clip half-width, $\varepsilon$ the tiny division guard, $\beta$ the KL weight.

<iframe src="assets/interactive/grpo-lab.html" title="Interactive GRPO lab" loading="lazy" style="width:100%;height:1400px;border:0;border-radius:14px" onload="try{var f=this,w=f.contentWindow,d=f.contentDocument,s=function(){f.style.height=(d.getElementById('grpo-lab').offsetHeight+40)+'px'};s();w.addEventListener('resize',s);['click','input','change','toggle'].forEach(function(e){d.addEventListener(e,function(){setTimeout(s,50)},true)})}catch(e){}"></iframe>

## 7. Practice · Trace an update on CPU

Allow ten minutes with the course Python environment and PyTorch installed. This exercise uses a handful of CPU tensors, takes seconds to run and requires zero GPU-hours. Run the block in Python. It recreates our four recorded draws and performs one real optimizer step. Before running it, predict the initial ratio for 7 and the direction its probability will move.

```python
import torch
from llmre.reasoning.verifiers import arithmetic_verifier

# Answer columns are 6, 7, 9. Sampled column indices encode 7, 9, 7, 6.
logits = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
draws = torch.tensor([[1, 2, 1, 0]])  # (1, 4), int64
answers = [6, 7, 9]
rewards = torch.tensor([[
    arithmetic_verifier("3 + 4", answers[index]) for index in draws[0].tolist()
]])
mean = rewards.mean(dim=1, keepdim=True)
std = rewards.std(dim=1, correction=0, keepdim=True)
advantages = (rewards - mean) / (std + 1e-8)

def chosen_logprobs():
    return logits.log_softmax(dim=-1).gather(1, draws)

with torch.no_grad():
    old = chosen_logprobs()
current = chosen_logprobs()
ratio = (current - old).exp()
objective = torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)
optimizer = torch.optim.SGD([logits], lr=0.1)
optimizer.zero_grad()
(-objective.mean()).backward()
optimizer.step()

print(rewards.tolist(), advantages.tolist())
print(ratio.detach().tolist())
print((chosen_logprobs() - old).exp().detach().tolist())
```

Each row holds one prompt. Logits are float32 with shape (1, 3). Rewards, advantages, saved log-probabilities and ratios are float32 with shape (1, 4), all on CPU. The mean and standard deviation each have shape (1, 1). PyTorch broadcasts them across the four draws. The example starts all three answers equally likely, so the probability of 7 starts at one third here.

**Verify the update.** The first line should show rewards [1, 0, 1, 0] and advantages [+1, −1, +1, −1]. The second should show four ones. On the third, both entries for 7 should exceed one and both wrong-answer entries should fall below one. If every ratio still reads one after the step, check whether you accidentally refreshed the saved values along with the current ones.

**Try a unanimous group.** Change the draws to four copies of index 2 and rerun the entire block. Predict the final ratios before you run it.

<details><summary>Hint</summary>

All four draws now submit 9. Work out the group mean before taking the differences from it.

</details>

<details><summary>Stronger hint and reference result</summary>

The verifier returns four zeros. Each advantage is zero, so this reward-only step leaves every ratio at one. Four copies of index 1 also give zero advantages, although the raw rewards are now all ones.

</details>

Compare your reductions with the two functions in the [course GRPO implementation](code/src/llmre/rl/grpo.py). The [arithmetic training loop](code/src/llmre/reasoning/rlvr.py) samples fresh answers for every update. It can therefore use the current log-probabilities detached from autograd as its rollout values on that single step. With multiple steps per group, save the rollout values once before the first update. The population-standard-deviation API used above was checked against [PyTorch 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.std.html) on November 27, 2026.

## Next

Keep the same verifier and GRPO update, train the arithmetic policy over many fresh groups and track whether verifier-accepted answers become more frequent. [16.2 · RLVR and verifiable rewards](lessons/module-16/lesson-02.md)
