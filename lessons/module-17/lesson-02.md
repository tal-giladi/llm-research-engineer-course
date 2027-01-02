# 17.2 · Process reward & DeepSeekMath

<div class="prereq">
<p><strong>Prerequisites:</strong> chain-of-thought and self-consistency from <a href="#/lessons/module-17/lesson-01">17.1 · CoT, self-consistency, STaR</a>; GRPO from <a href="#/lessons/module-16/lesson-01">16.1 · From PPO to GRPO</a>; checking final answers with a program from <a href="#/lessons/module-16/lesson-02">16.2 · RLVR</a>.</p>
<p><strong>You will learn:</strong> the difference between scoring only the final answer (ORM) and scoring every reasoning step (PRM); what human step labels buy and what they cost; how a PRM picks the best of $N$ solutions; how to label steps <em>without humans</em>; and how DeepSeekMath trains with GRPO when every step has its own score.</p>
<p><strong>Why this matters for ML:</strong> module 16 rewarded only the final answer. That gives every step of a long solution the same credit, good or bad. Step scores fix this, but someone has to produce them. This lesson is about how.</p>
</div>

## 1. Intuition: grade the answer, or grade the working?

In 17.1 the only signal was "is the final answer correct?" — a single bit for the whole chain. That bit is a blunt instrument for a 30-step derivation. Consider two failure modes it cannot tell apart:

- A chain reasons perfectly for 29 steps and makes one arithmetic slip at the end. Final answer wrong → reward 0. The 29 good steps get no credit.
- A chain makes an error in step 3, then a second error that *cancels* it, and stumbles onto the right final number. Final answer right → reward 1. The model is rewarded for broken reasoning.

This is the tension between two kinds of reward model:

- **Outcome Reward Model (ORM)** — scores only the *final answer*. One number per solution. Cheap to label (you just need the gold answer) and to compute, but blind to *where* a chain went right or wrong.
- **Process Reward Model (PRM)** — scores *each step* of the chain. A vector of per-step correctness signals. It knows the chain broke at step 3, or that step 29 was the only slip. Far more informative, but it has to learn from examples where every step is labeled.

<div class="callout key"><p>ORM grades the destination; PRM grades every turn of the journey. ORM is cheap and scalable but noisy on long chains; PRM is precise but needs step-level labels. The rest of the lesson is about getting those step labels, first from humans and then without them, and about using the step scores to pick answers and to train.</p></div>

## 2. "Let's Verify Step by Step": process supervision wins on hard math

Lightman et al. (2023) ran the ORM-vs-PRM comparison head to head on the hard MATH dataset. They trained a PRM on **PRM800K** — about 800K *human* step labels across 75K solutions, each step marked good/neutral/bad, stopping at the first wrong step — and an ORM on final-answer correctness, then used each as a **verifier** to rerank many sampled solutions (best-of-$N$, section 3).

Their headline result: as you sample more candidate solutions per problem, the PRM-selected answer beats the ORM-selected answer by a widening margin. Two reasons:

- **Better credit assignment.** The PRM can reject a solution the moment a step is wrong, even if the final answer happens to look plausible; the ORM cannot see inside.
- **Robust to lucky guesses.** On hard problems, the fraction of sampled chains that reach the right answer by *flawed* reasoning is non-trivial. The ORM rewards them; the PRM catches the broken step and down-weights them.

The trade-offs, stated honestly:

- PRM needs step-level labels. PRM800K is a large, expensive **human** annotation effort — the main cost of the approach.
- ORM needs only the gold final answer, which for math/code you often already have — essentially free.
- The gap between them grows with problem difficulty and with $N$: for easy problems or small $N$, ORM is often good enough.

Humans are needed only to label the PRM's training data. Once trained, the PRM scores the steps of new solutions by itself, most reliably on problems similar to the ones it was trained on. But that one-time labeling is slow and expensive, and a new domain needs new labels. Section 4 removes the humans.

## 3. Using a verifier: best-of-$N$ reranking, worked by hand

This section does not train the model that writes the solutions. It only chooses between answers that model already wrote.

Both ORM and PRM are most simply used at **inference** as a *verifier* that reranks samples. Sample $N$ solutions, score each with the verifier, keep the top-scoring one. This is **best-of-$N$** (also called verifier-guided or rejection sampling).

The interesting part is how a PRM turns a *vector* of per-step scores into one number to rank by. Two standard aggregations:

- **Product** of per-step correctness probabilities — the model's estimate that *every* step is correct, assuming (roughly) independence: $\prod_t s_t$.
- **Minimum** per-step score — the solution is only as strong as its weakest step: $\min_t s_t$.

### 3.1 A worked example

Two candidate solutions to the same problem, each three steps, with PRM per-step correctness probabilities:

$$
\text{Solution A: } [\,0.90,\ 0.80,\ 0.95\,], \qquad
\text{Solution B: } [\,0.99,\ 0.40,\ 0.90\,].
$$

Both, say, produce the *same final answer*, so an **ORM would score them identically** and pick arbitrarily. The PRM sees more. Aggregate by **product**:

$$
\text{A: } 0.90 \times 0.80 \times 0.95 = 0.684, \qquad
\text{B: } 0.99 \times 0.40 \times 0.90 = 0.3564.
$$

Aggregate by **minimum**:

$$
\text{A: } \min(0.90, 0.80, 0.95) = 0.80, \qquad
\text{B: } \min(0.99, 0.40, 0.90) = 0.40.
$$

Both aggregations rank **A above B**, and for the same reason: B's step 2 is shaky ($0.40$) — the PRM suspects B took a wrong turn in the middle and merely recovered the right-looking answer. The ORM, seeing only the final answer, is blind to that. This is the "lucky guess / cancelling errors" case from section 1, caught.

<div class="callout pt"><p>Verified in Python: the four products/minima above are exactly <code>0.684</code>, <code>0.3564</code>, <code>0.80</code>, <code>0.40</code>. Product punishes many small doubts multiplicatively; minimum keys on the single weakest step. Let's Verify Step by Step uses the product; Math-Shepherd (section 4) uses the minimum.</p></div>

### 3.2 Relation to self-consistency

Self-consistency (17.1) is best-of-$N$ with a *free* verifier: "how many other samples agree with you." A trained PRM/ORM is a *learned* verifier. They compose — you can majority-vote **and** weight each vote by its verifier score ("weighted self-consistency"). All three are test-time scaling: spend more inference compute to pick a better answer.

## 4. Labeling the steps without humans

The idea, from **Math-Shepherd** (Wang et al. 2023): a step is good if the right answer can still be reached from it. Nobody has to read the step. You let a model continue from it many times and count how often it ends at the right answer.

### 4.1 The eight steps

1. Take a problem whose final answer is already known, say 42.
2. The SFT model writes a full solution, split into steps. It was trained to write one step per line (or "Step 1:", "Step 2:"), so a simple program can cut the text there.
3. Keep step 1 as written, cut everything after it, and let a model finish the solution from there 10 times.
4. A program compares each of the 10 final answers to 42. If 8 match, step 1 gets the label 0.8.
5. Keep steps 1 and 2, finish 10 times again, and count again. Repeat for every step.
6. Now every step has a label, for example 0.8, 0.8, 0.1. Step 3 is where the solution probably went wrong.
7. Do this for many thousands of solutions, and train the PRM to predict the label of a step from the problem and the steps so far.
8. From then on, the PRM scores the steps of a new solution directly. It needs no continuations and no known answer.

The human is replaced by steps 3 and 4.

**What if step 1 is already wrong?** Then almost none of the 10 continuations reach 42, and step 1 gets a low label, say 0.1. We don't fix it or retry it. The steps after it usually get low labels too, and that is fine, because the PRM needs examples of bad steps as well as good ones. Good first steps come from other solutions, since many are sampled for each problem.

**Does a good step need a majority?** No. The fraction itself is the label. On a hard problem even a good step may reach the answer only 3 times out of 10. What gives away a bad step is a sharp drop from the step before it.

**Isn't this just checking the final answer again?** The only thing ever checked is a final answer, yes. But an ORM turns that into one score for the whole solution: "wrong". Here the same check, repeated from each step, gives a separate score for every step, so you learn *where* it went wrong. The result is a PRM.

### 4.2 Code: label the steps of two solutions

The problem is $3+4+5+6+7=25$, solved as a running sum. `finish` stands in for the model: it continues from the steps it is given and slips by 1 in 10% of its additions.

```python
import random

def finish(steps, numbers, rng, p_slip=0.1):
    """Stand-in for the model: continue a running sum from the steps so far."""
    total = steps[-1]
    for n in numbers[len(steps) + 1:]:
        total += n
        if rng.random() < p_slip:      # the model sometimes slips
            total += 1
    return total

def label_steps(steps, numbers, gold, n_tries=1000, seed=0):
    rng = random.Random(seed)
    labels = []
    for k in range(1, len(steps) + 1):
        kept = steps[:k]               # keep the first k steps as written
        hits = sum(finish(kept, numbers, rng) == gold for _ in range(n_tries))
        labels.append(hits / n_tries)
    return labels

numbers, gold = [3, 4, 5, 6, 7], 25
print(label_steps([7, 12, 18, 25], numbers, gold))   # all steps right
print(label_steps([7, 13, 19, 26], numbers, gold))   # step 2 is wrong (7 + 5 = 12)
# [0.716, 0.814, 0.897, 1.0]
# [0.716, 0.0, 0.0, 0.0]
```

In the good solution the labels rise, because fewer additions are left to slip on. In the bad one the label drops at step 2, exactly where the mistake is. Both solutions share step 1, so it gets the same label in both. It runs on a CPU in well under a second. Try `n_tries=10` to see how noisy the labels get.

### 4.3 What the paper did, and what it costs

- **Continuations:** 8 per step, written by a separate model (LLemma-7B), not 10 as in our example.
- **Labels:** the paper defines the fraction we used (*soft* label) and a simpler *hard* label, which is 1 if at least one continuation is right and 0 otherwise. It trained with the hard label for convenience and saw no big difference between the two.
- **Scale:** about 170K solutions for GSM8K and 270K for MATH.
- **Cost:** compute instead of people. A solution with 10 steps and 8 continuations per step needs 80 extra generations.
- **Noise:** a model can recover from a wrong step, or reach the right answer by luck, so some bad steps get good labels.

## 5. Training with a score per step: DeepSeekMath

Until now the PRM only picked between finished answers. Now we use it to train the model itself.

DeepSeekMath (Shao et al. 2024) is the paper that introduced GRPO. The GRPO loop is the one from [16.1](lessons/module-16/lesson-01.md): sample a group of solutions, score them, compare each score to the group, update. In 16.2 a program checking the final answer gave the score. In DeepSeekMath a **trained reward model** gives it, and the paper tries two versions:

- **One score per solution** (the paper's GRPO+OS, outcome supervision). Every token in the solution gets the same advantage. This is ORM.
- **One score per step** (GRPO+PS, process supervision). Tokens in different steps get different advantages. This is PRM.

In the paper's comparison, run on a 1.3B model, the version with a score per step did better.

### 5.1 From step scores to advantages

1. Collect all the step scores (given by the PRM we trained on the section 4 labels) of all the solutions in the group.
2. Normalize each one: subtract the mean of all those scores and divide by their standard deviation.
3. The advantage of a token is the sum of the normalized scores of its own step and every step after it.

$$
\tilde r_{i,j} = \frac{r_{i,j} - \operatorname{mean}(R)}{\operatorname{std}(R)}, \qquad
\hat A_{i,j} = \sum_{k \ge j} \tilde r_{i,k}
$$

Here $r_{i,j}$ is the PRM's score for step $j$ of solution $i$, $R$ is the set of all step scores in the group, $\tilde r_{i,j}$ is the normalized score, and $\hat A_{i,j}$ is the advantage given to every token in step $j$ of solution $i$.

### 5.2 A worked group where both answers are wrong

Two solutions, three steps each. Both end with a wrong answer. A goes wrong at step 3, B already at step 2:

| | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| A, PRM scores | 0.8 | 0.8 | 0.2 |
| B, PRM scores | 0.8 | 0.2 | 0.2 |

The mean of the six scores is $0.5$ and the standard deviation is $0.3$, so $0.8$ becomes $+1$ and $0.2$ becomes $-1$. Summing each step with the ones after it:

| | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| A, advantage | $1+1-1=+1$ | $1-1=0$ | $-1$ |
| B, advantage | $1-1-1=-1$ | $-1-1=-2$ | $-1$ |

Checking only the final answer, both solutions get reward 0, the same as the group mean, so both advantages are 0 and nothing is learned. With step scores, A's first step is pushed up, and B's wrong step 2 is pushed down hardest.

B's step 1 is pushed down even though it was fine, because its advantage includes what came after it. Across many samples this evens out: a good first step is also followed by good steps.

**Shapes:** for $G$ solutions padded to $T$ tokens, the advantages are a float32 tensor of shape `(G, T)` on the same device as the log-probs. With one score per solution it would be `(G,)`, repeated over the tokens. The rest of the GRPO update does not change. The extra cost is running the PRM, a second large model, over every sampled solution.

## 6. So why does the next lesson go back to the final answer?

DeepSeek-R1 (17.3) checks only the final answer with a program, as in 16.2. Its authors report trying PRMs and dropping them, for three reasons: it is hard to define what one "step" is in general reasoning, it is hard to tell whether an intermediate step is correct, and a PRM is a trained model, so the policy learns to fool it.

**The thinking is still trained. It just isn't graded step by step.** The model writes its full chain of thought, a program checks only the final answer, and the resulting advantage applies to every token, including the thinking. When the answer is right, the whole chain that led to it is reinforced. With enough samples, good steps show up more often in right answers, so they are reinforced more, just less precisely than with a score per step. R1 also does SFT on example chains of thought before its main RL stage.

So R1's training uses no PRM, and most published recipes for large reasoning models since then also reward only the final result. PRMs are still useful for picking the best of several answers (section 3).

<div class="callout paper"><p><strong>Research connection.</strong> <em>Let's Verify Step by Step</em> (Lightman et al. 2023): human step labels, ORM against PRM. <a href="https://arxiv.org/abs/2312.08935"><em>Math-Shepherd</em></a> (Wang et al. 2023): read section 3 for the automatic labels and for RL with a reward per step. <em>DeepSeekMath</em> (Shao et al. 2024): read section 4.1 for GRPO with one score and with a score per step; skip the data-collection sections. The first and third are entries 24 and 25 in <a href="#/papers/index">the paper curriculum</a>.</p></div>

## Common mistakes

- **Thinking PRM is strictly better than ORM.** PRM wins on *hard* problems with *many* samples, but it needs step labels, paid for in people or in compute; on easy tasks or small $N$, cheap ORM is often as good. Reward granularity is a cost/accuracy trade, not a free lunch.
- **Thinking a PRM makes the reward verifiable.** A verifiable reward checks the answer against the truth. A PRM, even one trained on automatic labels, *predicts* whether a step is good, so the policy can learn to fool it.
- **Reading a label of 0.3 as "bad step".** On a hard problem 0.3 can be a good step. Look for the drop from the step before it.
- **Thinking DeepSeekMath is one fixed reward.** GRPO is the update rule. The score it uses can come from a program or a trained model, per solution or per step.
- **Assuming a correct final answer means correct reasoning.** It does not — cancelling errors and lucky guesses exist. That gap is the entire motivation for process supervision.

## Exercise

You are reranking two solutions with the *same* final answer using a PRM. Solution C has per-step scores `[0.95, 0.95, 0.30]`; solution D has `[0.7, 0.7, 0.7]`. Which does **product** aggregation prefer, which does **minimum** prefer, and what makes D win?

<details><summary>Hint</summary>

Compute $\prod_t s_t$ and $\min_t s_t$ for each.

</details>

<details><summary>Solution</summary>

Product: C $= 0.95 \times 0.95 \times 0.30 = 0.27075$; D $= 0.7^3 = 0.343$. Product prefers **D** ($0.343 > 0.271$). Minimum: C $= 0.30$, D $= 0.70$. Minimum also prefers **D**. Here they agree, both punishing C's weak final step ($0.30$). The interesting lesson is *why* the aggregations can disagree in general: product rewards being *consistently* good and multiplies in every doubt, so a solution with one very bad step but many near-perfect steps can still beat a uniformly mediocre one; minimum ignores everything except the single worst step. Pick product when you care about overall chain reliability, minimum when a single broken step should be disqualifying.

</details>

## Check yourself

<details><summary>Give a concrete case where an ORM gives the wrong reward but a PRM would catch it.</summary>

A chain makes an error in step 3 and a second error later that cancels the first, arriving at the correct final number. The ORM sees only the correct final answer and rewards it (reward 1), reinforcing broken reasoning. A PRM scores step 3 as low, so its aggregated score (product or minimum) is small and the solution is correctly down-weighted despite the right answer. The ORM cannot see inside the chain; the PRM can.

</details>

<details><summary>No human reads the steps in section 4. What takes the human's place?</summary>

Continuations plus a checker. The solution is cut after a step, a model finishes it many times from there, and a program counts how many of the final answers match the known answer. That fraction is the step's label.

</details>

<details><summary>The labels of a four-step solution are 0.4, 0.4, 0.05, 0.0. Where is the mistake, and is step 1 bad because fewer than half its continuations succeeded?</summary>

The mistake is probably step 3, where the label drops from 0.4 to 0.05. Step 1 is not bad: the problem is just hard, and 0.4 is as good as the solution gets. The drop matters, not whether it passes half.

</details>

<details><summary>All the solutions in a group have a wrong final answer. What does GRPO learn with one right/wrong reward per solution, and what with a score per step?</summary>

With one reward per solution, all rewards are 0, equal to the group mean, so every advantage is 0 and nothing is learned. With a score per step, the steps still differ from each other, so steps that lead to good steps are pushed up and bad ones are pushed down.

</details>

<details><summary>How does DeepSeekMath differ from the RLVR loop in 16.2?</summary>

The GRPO loop is the same. What differs is who gives the score: a program checking the final answer in 16.2, a trained reward model in DeepSeekMath, which also tries a score for every step instead of one for the whole solution.

</details>

## Next

You have seen how to score the thinking itself, with humans and without them, and how to train on those scores. The final lesson of the R1 story goes the other way: check only the final answer, at very large scale, and let the reasoning grow on its own.

Continue to [17.3 · DeepSeek-R1 case study](lessons/module-17/lesson-03.md).
