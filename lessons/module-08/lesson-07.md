# 08.7 · Speculative decoding: draft, verify, and why it is lossless

<div class="callout key"><p><strong>Split out of 08.6 on 2026-11-30.</strong> This material was added to Module 8 on 2026-11-01 by the weekly curriculum review (<a href="#/research/CHANGELOG">changelog</a>) as part of <a href="#/lessons/module-08/lesson-06">08.6</a>. It now has its own lesson because it is a separate idea that sits on top of the KV cache; nothing in it was removed. The quantization lesson that used to be 08.7 is now <a href="#/lessons/module-08/lesson-08">08.8</a>.</p></div>

<div class="prereq">
<p><strong>Prerequisites:</strong> the KV cache, the chunked cached forward with its shifted causal mask, and why decode is memory-bound, all from <a href="#/lessons/module-08/lesson-06">08.6 · Inference serving</a>; sampling with temperature from <a href="#/lessons/module-06/lesson-03">06.3</a>; total-variation distance is defined here, nothing else from probability beyond a discrete distribution is needed.</p>
<p><strong>You will learn:</strong> how speculative decoding uses the compute that a memory-bound decode step leaves idle; <strong>how it is built on the KV cache</strong> (the verify step is a chunked cached forward, and rejection is a cache rollback); the draft-and-verify algorithm with the $\min(1, p/q)$ acceptance rule and residual resampling; the proof, worked by hand, that the output distribution is exactly the target's; the acceptance rate and the expected speedup; and when it stops paying.</p>
<p><strong>Why this matters for ML:</strong> every major serving engine ships speculative decoding, and RL rollout engines use it to cut generation time. Papers keep proposing "faster decoding" rules. A research engineer must be able to tell whether a rule leaves the model's outputs unchanged (lossless) or produces a different model that has to be evaluated again.</p>
</div>

<div class="hw">
<p><strong>Hardware track:</strong> CPU-only is enough. The 7 speculative tests in <code>tests/test_serving.py</code> run in about 2 seconds. Part C of <code>experiments/serving_costs.py</code> trains two tiny models and runs in about 20 seconds on a laptop CPU, under 1 GB RAM, 0 GPU-hours.</p>
</div>

**Notation.** As in 08.6: $B$ batch, $V$ vocabulary size, $T_{\text{cache}}$ positions already cached, $T_{\text{new}}$ positions in a chunk, $N$ parameters. New here: $p$ is the **target** model's next-token distribution and $q$ the **draft** model's, both vectors of length $V$. (Here $q$ is a distribution, not a query vector: queries do not appear in this lesson's math.) $\gamma$ is the number of tokens the draft proposes per round, as in Leviathan et al.; the code calls it `k`. $\alpha$ is the acceptance rate and $c$ the cost of one draft forward as a fraction of one target forward.

## 1. Intuition: a decode step has room for more tokens

08.6 showed that a cached decode step at small batch is memory-bound: it streams all the weights and the cache from HBM to produce one token per sequence, and the arithmetic units sit idle more than 99% of the time. Feeding the step 5 tokens instead of 1 adds almost nothing to its time, because the weights are read once either way.

Batching fills that room with more sequences. Speculative decoding fills it with **guesses** for the same sequence. A small, cheap **draft** model guesses the next $\gamma$ tokens. The big **target** model then checks all $\gamma$ guesses in **one** forward. It keeps the longest prefix it agrees with and adds one token of its own. When the draft is usually right, one target forward produces several tokens instead of one.

The surprising part is that this can be made **lossless**: with the right acceptance rule, the text has exactly the distribution the target alone would produce. A bad draft makes it slower, never different.

### 1.1 What "the target checks the drafts" actually means

Five points that are easy to get wrong:

1. **The target does not re-generate the drafts.** It does not run its own decode loop over them. It takes the confirmed text plus all $\gamma$ draft tokens as one input and runs **one parallel forward pass**, exactly like processing a prompt. Out come next-token distributions at every one of those positions, all at once.
2. **Causal masking keeps each check honest.** The distribution at each position sees only the tokens before it. The check of draft 1 uses only the confirmed text. The check of draft 2 uses the confirmed text plus draft 1, and so on. No prediction can peek at a later draft.
3. **The forward pass does not stop at a wrong draft.** It computes every position regardless. Only **afterwards** does the decoding loop (the controller, plain code outside the model) walk the drafts left to right. At the first rejection it keeps the accepted prefix, adds one replacement token, and throws away every later draft together with its KV-cache entries, **even drafts that would have passed on their own**.
4. **One pass is not free.** Checking $\gamma+1$ positions does $\gamma+1$ times the arithmetic of a 1-token step, and the work on rejected positions is wasted. It still wins because the weights are read from memory **once** for all positions instead of once per sequential step, and the arithmetic units were idle anyway (section 2). The KV cache of the confirmed text is reused, not recomputed.
5. **"Close enough" is never the rule.** With greedy decoding, a draft is accepted only if it **is** the target's top choice, so the output is token-for-token the target's greedy output. With sampling, the acceptance rule plus the corrected replacement sampling (section 3) make the output **distribution** exactly the target's. That does not mean two sampled runs give identical text; it means the text is statistically indistinguishable from sampling the target alone.

**Example: the first draft is rejected.** Confirmed text: "The cat sat on the". The draft proposes $\gamma = 3$ tokens: "mat", "and", "slept".

| Position in the one target pass | Input it sees | What the target's distribution there is used for |
|---|---|---|
| 1 | "The cat sat on the" | check "mat" |
| 2 | "... on the **mat**" | check "and" |
| 3 | "... on the mat **and**" | check "slept" |
| 4 | "... the mat and **slept**" | bonus token if all 3 pass |

At position 1 the target strongly prefers "sofa", and "mat" is rejected. The controller emits a replacement from the target (with greedy, the target's top token "sofa"; with sampling, a token drawn from the corrected distribution). Now positions 2, 3 and 4 are useless: each was computed on text that contains "mat", and "mat" is not in the text any more. Even if the target liked "and" at position 2, that judgment was about "the mat and", not "the sofa and". So "and" and "slept" are discarded, and the cache entries for "mat", "and", "slept" are truncated away.

This round produced 1 token ("sofa") for one target pass, the same as plain decoding plus the wasted draft work. The next round starts from "The cat sat on the sofa": the draft proposes fresh tokens from there.

The point of standard speculative decoding is to run the **target model's** behavior faster. It does not trade output quality for speed: a poor draft only costs time.

## 2. How speculative decoding is built on the KV cache

Speculative decoding is not a separate system next to the cache. It is a different way of calling the same cached forward of 08.6, and it only pays because of what the cache does to the cost of a step. Four connections:

1. **The cache creates the idle compute.** Without the cache, every step of the 06.3 loop is a forward over the whole prefix, and its matmuls are already large. With the cache, a decode step does a small amount of work per weight read (AI ≈ $B$, 08.6 section 2.3). That gap between the bytes a step must read and the arithmetic it does is what speculation spends.
2. **The verify step is a chunked cached forward.** 08.6 section 2.1 defined a chunk: $T_{\text{new}}$ new tokens on top of $T_{\text{cache}}$ cached ones, with the causal mask shifted right by $T_{\text{cache}}$. Verification is exactly that call with $T_{\text{new}} = \gamma + 1$ (the last committed token, not yet in the cache, plus the $\gamma$ drafts). The shifted mask lets draft $i$ see the committed text and drafts $1..i-1$ but nothing after it. So the logits row for each position is what the target would have computed if those drafts had been generated one at a time.
3. **Rejection is a cache rollback.** The verify forward writes keys and values for all $\gamma + 1$ positions into the target's cache. If draft $i$ is rejected, the entries for drafts $i..\gamma$ belong to tokens that will not be in the text, so the cache is **truncated** back to the committed length (`KVCache.truncate`). The entries for accepted drafts are kept as they are. Because the model is causal, they are identical to what ordinary decode would have stored.
4. **Two models, two caches.** The draft model runs its own cached decode steps, so it has its own cache, rolled back in the same way. Its weights and cache take memory that 08.6 showed already caps the batch size.

There is also a tension between the two uses of idle compute. Batching and speculation both spend the same spare arithmetic. As the batch grows, decode moves toward the ridge point, there is less to spare, and speculation pays less (section 6).

## 3. Mathematics

### 3.1 Draft, verify, accept

**Symbols in this section.**

| Symbol | Read it as | Example |
|---|---|---|
| $\gamma$ | how many tokens the draft proposes per round | $3$ |
| $x_i$ | the $i$-th draft token, for $i = 1, \dots, \gamma$ | $x_1 =$ "mat" |
| $q_i(\cdot)$ | the draft model's probability for every vocabulary token at the position of $x_i$ (a vector of length $V$); $q_i(x)$ is one entry of it | $q_1 = [0.2,\ 0.6,\ 0.2]$ |
| $p_i(\cdot)$ | the target model's probabilities at that same position, from the verify pass | $p_1 = [0.5,\ 0.3,\ 0.2]$ |
| $p_{\gamma+1}(\cdot)$ | the target's probabilities at the position after the last draft (used for the bonus token) | |
| $x_i \sim q_i(\cdot)$ | "$x_i$ is sampled from the distribution $q_i$" | |
| $r \sim \mathcal{U}(0, 1)$ | $r$ is a random number drawn uniformly between 0 and 1 (a fair "dice roll") | $r = 0.42$ |
| $\min(a, b)$, $\max(0,\ a - b)$ | the smaller of two numbers; the positive part of a difference | |
| $\operatorname{res}_i(\cdot)$ | the **residual** distribution: where the replacement token is drawn from after a rejection | |

One round, at a point where the committed text has some length and the target's cache holds all of it except the last token:

**Step 1: draft.** The draft model proposes $\gamma$ tokens one at a time (cheap, because the draft is small), sampling each from its own distribution:

$$
x_1 \sim q_1(\cdot), \qquad x_2 \sim q_2(\cdot), \qquad \dots, \qquad x_\gamma \sim q_\gamma(\cdot)
$$

It also keeps the numbers $q_i(x_i)$: how likely the draft thought each of its own tokens was.

**Step 2: verify.** The target scores all drafts in **one** chunked forward over $\gamma + 1$ positions (section 1.1). That gives

$$
p_1(\cdot), \qquad p_2(\cdot), \qquad \dots, \qquad p_\gamma(\cdot), \qquad p_{\gamma+1}(\cdot)
$$

where $p_i$ is the target's distribution at the position of $x_i$, and $p_{\gamma+1}$ is the position after all drafts.

**Step 3: accept or reject, left to right.** For each draft $i = 1, \dots, \gamma$, draw a fresh $r \sim \mathcal{U}(0, 1)$ and

$$
\text{accept } x_i \quad \text{if} \quad r \;<\; \min\!\Big(1,\ \frac{p_i(x_i)}{q_i(x_i)}\Big)
$$

The fraction compares the two models on the token the draft actually picked:

- **Target likes it at least as much** ($p_i(x_i) \ge q_i(x_i)$): the fraction is $\ge 1$, the min is $1$, and since $r < 1$ always, the token is **always accepted**.
- **Draft over-proposed it** ($p_i(x_i) < q_i(x_i)$): the token is accepted only with probability $p_i(x_i)/q_i(x_i)$.

Example with $p_1 = [0.5,\ 0.3,\ 0.2]$ and $q_1 = [0.2,\ 0.6,\ 0.2]$:

- Draft picked token 0: $\;\min(1,\ 0.5/0.2) = \min(1,\ 2.5) = 1$. Always accepted.
- Draft picked token 1: $\;\min(1,\ 0.3/0.6) = 0.5$. Accepted if $r < 0.5$, so half the time. With $r = 0.42$ it is accepted; with $r = 0.81$ it is rejected.

**Step 4: on the first rejection, replace and stop.** Sample one replacement token from the residual distribution, then discard all later drafts (section 1.1):

$$
\operatorname{res}_i(x)
\;\;=\;\;
\frac{\max\big(0,\ p_i(x) - q_i(x)\big)}{\displaystyle\sum_y \max\big(0,\ p_i(y) - q_i(y)\big)}
$$

Read it in two parts:

- **Numerator:** for each token $x$, how much **more** probability the target gives it than the draft did. Tokens the draft over-proposed get $0$.
- **Denominator:** the numerator added over every token $y$ in the vocabulary, so the result sums to 1 and is a proper distribution.

Example: $\;p_1 - q_1 = [0.3,\ -0.3,\ 0]$, so the numerator is $[0.3,\ 0,\ 0]$, the denominator is $0.3$, and $\operatorname{res}_1 = [1,\ 0,\ 0]$. The replacement is always token 0, the one the draft under-proposed. It can never be token 1, the one just rejected for being over-proposed.

**Step 5: if nothing was rejected, take a bonus.** If all $\gamma$ drafts are accepted, sample one extra token from $p_{\gamma+1}$. It comes from the same verify pass, so it costs nothing extra.

Each round therefore emits between $1$ and $\gamma + 1$ tokens for one target forward: the accepted prefix plus either one replacement or one bonus. In words: a draft token the target likes at least as much as the draft did is always kept, a token the draft over-proposed is kept only with probability $p_i(x)/q_i(x)$, and the residual puts the missing probability back on the tokens the draft under-proposed. Section 3.2 shows this makes the output exactly $p$.

### 3.1.1 Why not just "choose as always"?

**With greedy decoding, you do.** The target's top token is the answer. Keep the draft if it equals the target's argmax, otherwise emit the target's argmax. No random number, no residual. All the machinery above exists only for **sampling**, where the target itself chooses randomly and the goal is text that comes out **as if the target alone had sampled it**.

Use the example numbers, with names for the three tokens:

| Token | Target $p$ | Draft $q$ |
|---|---|---|
| 0 "sofa" | 0.5 | 0.2 |
| 1 "mat" | 0.3 | 0.6 |
| 2 "bed" | 0.2 | 0.2 |

**Why a random $r$?** The draft proposes "mat" 60% of the time, but the target would say "mat" only 30% of the time. If every proposed "mat" were kept, the text would contain "mat" twice as often as the target wants. So "mat" is kept only **half** the time:

$$
\underbrace{0.6}_{\text{draft proposes "mat"}} \;\times\; \underbrace{0.5}_{\text{kept}} \;\;=\;\; 0.3 \;\;=\;\; p(\text{"mat"})
$$

A fixed yes/no rule cannot keep "half of" a token, so the decision needs a random number. "Sofa" and "bed" are never over-proposed ($p \ge q$), so they are always kept.

**Why the residual, and not "the big model's token"?** Count what the accepted drafts already deliver:

| Token | Target wants | Delivered by accepted drafts | Still missing |
|---|---|---|---|
| "sofa" | 0.5 | $0.2 \times 1 = 0.2$ | **0.3** |
| "mat" | 0.3 | $0.6 \times 0.5 = 0.3$ | 0 |
| "bed" | 0.2 | $0.2 \times 1 = 0.2$ | 0 |

Rejections happen with probability $0.3$, exactly the missing amount, and all of it belongs to "sofa". So every rejection must become "sofa". That is all the residual is: the probability each token is **still missing**, rescaled to sum to 1 ($[0.3, 0, 0] \to [1, 0, 0]$).

If a rejection were replaced by a fresh sample from the target $p$ instead, "mat" could win again:

$$
\Pr[\text{"mat"}] \;=\; 0.3 \;+\; \underbrace{0.3}_{\text{reject}} \times \underbrace{0.3}_{p(\text{"mat"})} \;=\; 0.39 \;\ne\; 0.3,
\qquad
\Pr[\text{"sofa"}] \;=\; 0.2 \;+\; 0.3 \times 0.5 \;=\; 0.35 \;\ne\; 0.5
$$

The text would no longer match the target.

**Why not sample from the target and keep the draft only if they match?** That rule is also lossless, but it wastes most drafts. Draft and target land on the same token with probability

$$
\sum_x p(x)\, q(x) \;=\; 0.5 \cdot 0.2 \;+\; 0.3 \cdot 0.6 \;+\; 0.2 \cdot 0.2 \;=\; 0.32,
$$

while the $\min(1, p/q)$ rule accepts with probability $\sum_x \min(p(x), q(x)) = 0.7$. The math is there to keep **as many draft tokens as possible** while still matching the target exactly.

### 3.2 Why the output distribution is exactly $p$

**The claim.** Look at one position. Whatever token finally comes out of it, its probability of being token $x$ is exactly $p(x)$, the number the target alone would give. The draft changes how fast we get there, never what comes out.

**Symbols in this section.** We look at one position $i$ only, so the index is dropped: $p$ means $p_i$ and $q$ means $q_i$.

| Symbol | Read it as | Example (section 4 numbers) |
|---|---|---|
| $x$ | one particular token we ask about | token 1 |
| $y$ | a placeholder that runs over **every** token when we add things up | $y = 0, 1, 2$ |
| $\sum_y (\dots)$ | "compute $(\dots)$ for every token $y$ and add the results" | 3 terms when $V = 3$ |
| $p(x)$ | target's probability for token $x$ | $p = [0.5,\ 0.3,\ 0.2]$ |
| $q(x)$ | draft's probability for token $x$ | $q = [0.2,\ 0.6,\ 0.2]$ |
| $\min(a, b)$ | the smaller of $a$ and $b$ | $\min(0.3,\ 0.6) = 0.3$ |
| $\max(0,\ a - b)$ | $a - b$ if it is positive, else $0$ | $\max(0,\ 0.3 - 0.6) = 0$ |
| $\operatorname{res}(x)$ | residual distribution from 3.1: where the replacement token is drawn from after a rejection | $[1,\ 0,\ 0]$ |
| $\Pr[\text{emit } x]$ | probability that the token this position outputs is $x$ | what we want to show equals $p(x)$ |

**Step 1: there are two ways to output $x$.**

- **Path A:** the draft proposes $x$ (probability $q(x)$) and the target accepts it (probability $\min(1,\ p(x)/q(x))$).
- **Path B:** the draft proposes some token, the target rejects it, and the residual then draws $x$.

Adding the two paths:

$$
\Pr[\text{emit } x]
\;\;=\;\;
\underbrace{\;q(x) \;\cdot\; \min\!\Big(1,\ \frac{p(x)}{q(x)}\Big)\;}_{\text{path A: proposed and accepted}}
\;\;+\;\;
\underbrace{\;\Pr[\text{reject}]\;}_{\text{path B: a rejection happened}}
\;\cdot\;
\underbrace{\;\operatorname{res}(x)\;}_{\text{residual draws } x}
$$

**Step 2: path A is just $\min(p(x),\ q(x))$.** Check both cases:

- If $p(x) \ge q(x)$, the ratio is at least 1, so the min is 1, and path A $= q(x) \cdot 1 = q(x)$, which is the smaller one.
- If $p(x) < q(x)$, the min is $p(x)/q(x)$, and path A $= q(x) \cdot \dfrac{p(x)}{q(x)} = p(x)$, which is again the smaller one.

$$
q(x) \;\cdot\; \min\!\Big(1,\ \frac{p(x)}{q(x)}\Big) \;\;=\;\; \min\big(p(x),\ q(x)\big)
$$

Example, token 1: $\;0.6 \cdot \min(1,\ 0.5) = 0.3 = \min(0.3,\ 0.6)$.

**Step 3: the probability of a rejection.** The total probability of an acceptance is path A added over every token, so a rejection has probability one minus that:

$$
\Pr[\text{reject}] \;\;=\;\; 1 \;-\; \sum_y \min\big(p(y),\ q(y)\big)
$$

Example: $\;1 - (0.2 + 0.3 + 0.2) = 0.3$.

**Step 4: that is exactly the residual's denominator.** Replace the $1$ with $\sum_y p(y)$ (the target's probabilities add up to 1), then combine the two sums into one:

$$
\begin{aligned}
\Pr[\text{reject}]
\;&=\; \sum_y p(y) \;-\; \sum_y \min\big(p(y),\ q(y)\big) \\[8pt]
\;&=\; \sum_y \Big(\, p(y) \;-\; \min\big(p(y),\ q(y)\big) \Big) \\[8pt]
\;&=\; \sum_y \max\big(0,\ p(y) - q(y)\big)
\end{aligned}
$$

The last line holds token by token: when $p(y) \le q(y)$ the bracket is $p - p = 0$, and when $p(y) > q(y)$ it is $p - q$. That is the definition of $\max(0,\ p - q)$. Example: $\max(0,\ p - q) = [0.3,\ 0,\ 0]$, which sums to $0.3$, the same rejection probability as in step 3.

The residual from 3.1 divides by this same sum, so in path B the two cancel:

$$
\Pr[\text{reject}] \;\cdot\; \operatorname{res}(x)
\;\;=\;\;
\cancel{\sum_y \max\big(0,\ p(y) - q(y)\big)}
\;\cdot\;
\frac{\max\big(0,\ p(x) - q(x)\big)}{\cancel{\sum_y \max\big(0,\ p(y) - q(y)\big)}}
\;\;=\;\;
\max\big(0,\ p(x) - q(x)\big)
$$

**Step 5: add the two paths.**

$$
\Pr[\text{emit } x]
\;\;=\;\;
\underbrace{\min\big(p(x),\ q(x)\big)}_{\text{path A}}
\;\;+\;\;
\underbrace{\max\big(0,\ p(x) - q(x)\big)}_{\text{path B}}
\;\;=\;\;
p(x)
$$

The last equality again by cases: if $p(x) \ge q(x)$ the sum is $q(x) + (p(x) - q(x)) = p(x)$; if $p(x) < q(x)$ it is $p(x) + 0 = p(x)$.

With the section 4 numbers:

| Token $x$ | $p(x)$ | $q(x)$ | Path A $= \min(p, q)$ | Path B $= \max(0,\ p - q)$ | Total |
|---|---|---|---|---|---|
| 0 | 0.5 | 0.2 | 0.2 | 0.3 | **0.5** |
| 1 | 0.3 | 0.6 | 0.3 | 0 | **0.3** |
| 2 | 0.2 | 0.2 | 0.2 | 0 | **0.2** |

The totals column is $p$. The draft over-proposed token 1 (0.6 instead of 0.3), the acceptance rule threw away the extra half, and the residual handed that 0.3 to token 0, the token the draft under-proposed.

The procedure is **lossless**: whatever the draft, the tokens come from the target's distribution. The same argument applies position by position, because after an acceptance the next position is conditioned on a token that was itself distributed as $p$.

### 3.3 Speed

**Symbols in this section.**

| Symbol | Read it as | Example |
|---|---|---|
| $\alpha$ | acceptance rate: probability that one draft token is accepted | $0.7$ |
| $\operatorname{TV}(p, q)$ | total-variation distance: how far apart two distributions are, from 0 (identical) to 1 (no overlap) | $0.3$ |
| $\lvert a \rvert$ | absolute value: $a$ without its sign | $\lvert -0.3 \rvert = 0.3$ |
| $\gamma$ | number of draft tokens per round | $4$ |
| $\alpha^i$ | $\alpha$ multiplied by itself $i$ times ($\alpha^0 = 1$) | $0.7^2 = 0.49$ |
| $\sum_{i=0}^{\gamma}$ | add the terms for $i = 0, 1, \dots, \gamma$ | 5 terms when $\gamma = 4$ |
| $\mathbb{E}[\dots]$ | expected value: the average over many rounds | |
| $c$ | cost of one draft forward, as a fraction of one target forward | $0.1$ |

**Step 1: the acceptance rate.** It is the acceptance probability from 3.2 step 3:

$$
\alpha \;\;=\;\; \sum_x \min\big(p(x),\ q(x)\big) \;\;=\;\; 1 \;-\; \operatorname{TV}(p, q),
\qquad\quad
\operatorname{TV}(p, q) \;\;=\;\; \frac{1}{2} \sum_x \big\lvert\, p(x) - q(x) \,\big\rvert
$$

Why the two forms agree: for any two numbers, $\min(a, b) = \tfrac12\big(a + b - \lvert a - b \rvert\big)$. Add that over all tokens, and use $\sum p = \sum q = 1$:

$$
\sum_x \min\big(p(x),\ q(x)\big)
\;\;=\;\;
\frac{1}{2}\Big(\, 1 \;+\; 1 \;-\; \sum_x \big\lvert\, p(x) - q(x) \,\big\rvert \Big)
\;\;=\;\;
1 \;-\; \operatorname{TV}(p, q)
$$

Example: $\lvert p - q \rvert = [0.3,\ 0.3,\ 0]$, so $\operatorname{TV} = \tfrac12 \cdot 0.6 = 0.3$ and $\alpha = 0.7$. In words: the closer the draft is to the target, the more of its guesses survive.

**Step 2: expected tokens per round.** Assume each draft is accepted independently with probability $\alpha$ (a simplification; real acceptance varies by position). Count the tokens one round emits:

- The 1st token always comes out (a correction, or the bonus if everything was accepted). Probability $1 = \alpha^0$.
- A 2nd token comes out only if draft 1 was accepted. Probability $\alpha$.
- A 3rd only if drafts 1 **and** 2 were accepted. Probability $\alpha \cdot \alpha = \alpha^2$.
- ... and the $(\gamma+1)$-th only if all $\gamma$ drafts were accepted. Probability $\alpha^\gamma$.

The expected count is the sum of these probabilities. The closed form on the right is the standard geometric-series formula:

$$
\mathbb{E}[\text{tokens per round}]
\;\;=\;\;
1 \;+\; \alpha \;+\; \alpha^2 \;+\; \cdots \;+\; \alpha^\gamma
\;\;=\;\;
\sum_{i=0}^{\gamma} \alpha^i
\;\;=\;\;
\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

Example, $\alpha = 0.7$, $\gamma = 4$: $\;1 + 0.7 + 0.49 + 0.343 + 0.2401 = 2.77$, and $\;(1 - 0.7^5)/(1 - 0.7) = 0.83193 / 0.3 = 2.77$.

**Step 3: cost per round**, measured in target forwards. The draft runs $\gamma$ forwards of cost $c$ each, and the target runs one verify forward:

$$
\text{cost per round} \;\;=\;\; \underbrace{\gamma \cdot c}_{\text{draft}} \;\;+\;\; \underbrace{1}_{\text{target verify}}
$$

Example: $\;4 \cdot 0.1 + 1 = 1.4$.

**Step 4: speedup.** Plain decoding gets 1 token per target forward. Speculative decoding gets step 2's tokens for step 3's cost:

$$
\text{speedup}
\;\;=\;\;
\frac{\text{tokens per round}}{\text{cost per round}}
\;\;=\;\;
\frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)\,(\gamma c + 1)}
$$

Example: $\;2.77 / 1.4 \approx 1.98\times$. This is the analysis in Leviathan et al., section 3. It assumes the $(\gamma+1)$-token verify costs the same as a 1-token decode step, which holds only while decode is memory-bound (sections 2 and 6).

**Greedy decoding** is the special case where $p$ and $q$ are one-hot at their argmax. Accept $x_i$ if it equals the target's argmax. Otherwise emit the target's argmax. The output is token-for-token the target's greedy output, and `test_speculative_greedy_is_lossless_vs_target_greedy` checks it.

## 4. Worked examples with tiny numbers

**Acceptance, by hand.** Target $p = [0.5, 0.3, 0.2]$, draft $q = [0.2, 0.6, 0.2]$ over a 3-token vocabulary ($V = 3$).

- Acceptance probabilities $\min(1, p/q)$: token 0: $\min(1, 2.5) = 1$. Token 1: $0.3/0.6 = 0.5$. Token 2: $1$.
- $\alpha = \sum \min(p, q) = 0.2 + 0.3 + 0.2 = 0.7$. Reject mass $= 0.3$.
- Residual: $\max(p - q, 0) = [0.3, 0, 0]$, normalized $[1, 0, 0]$.
- Emitted: $\Pr[0] = 0.2 \cdot 1 + 0.3 \cdot 1 = 0.5$. $\Pr[1] = 0.6 \cdot 0.5 = 0.3$. $\Pr[2] = 0.2 \cdot 1 = 0.2$. Exactly $p$.
  - <details>
    <summary>Optional: the same line, step by step (skip it if the line above is clear)</summary>

    "Emitted" is the token that finally comes out of this step. $\Pr[x]$ is the chance that it is token $x$. Every token can come out in two ways, and the two chances are added:

    $\Pr[x]$ = (draft picks $x$) · ($x$ is accepted) + (draft's pick is rejected) · (the replacement is $x$)

    Only token 1 can be rejected. The draft picks it with chance 0.6 and it is rejected half of those times, so the chance of a rejection is $0.6 \cdot 0.5 = 0.3$. The replacement is drawn from the residual $[1, 0, 0]$, so it is always token 0.

    - $\Pr[0]$ = 0.2 (draft picks token 0) · 1 (always accepted) + 0.3 (draft's pick is rejected) · 1 (the replacement is always token 0) = 0.2 + 0.3 = **0.5**
    - $\Pr[1]$ = 0.6 (draft picks token 1) · 0.5 (accepted half the time) + 0.3 (draft's pick is rejected) · 0 (the replacement is never token 1) = 0.3 + 0 = **0.3**
    - $\Pr[2]$ = 0.2 (draft picks token 2) · 1 (always accepted) + 0.3 (draft's pick is rejected) · 0 (the replacement is never token 2) = 0.2 + 0 = **0.2**

    The original "Emitted" line leaves out the two "+ 0.3 · 0" parts because they are zero. The result $[0.5, 0.3, 0.2]$ is the target's $p$, even though the draft proposed the token from its own $q$.

    </details>

**Speedup.** With $\alpha = 0.7$ and $\gamma = 4$: $(1 - 0.7^5)/0.3 = (1 - 0.16807)/0.3 \approx 2.77$ tokens per target forward. If the draft costs $c = 0.1$ of the target, a round costs $4 \cdot 0.1 + 1 = 1.4$, and the speedup is $2.77 / 1.4 \approx 1.98\times$.

**The cache through one round.** The committed text has 10 tokens. The target's cache holds 9 of them ($T_{\text{cache}} = 9$): the 10th was just sampled and has not been fed yet. The draft proposes $\gamma = 3$ tokens.

- Verify: one chunk with $T_{\text{new}} = 4$ (token 10 and drafts 1–3) at positions 10–13. Afterwards the cache holds 13 positions. The chunk returns 4 logits rows: row 1 (at token 10) is $p_1$, the target's distribution for draft 1, and row 4 is $p_4$, the bonus position.
- Draft 1 is accepted, draft 2 is rejected, so a correction token is sampled from $\operatorname{res}_2$. The text now has $10 + 1 + 1 = 12$ tokens.
- Rollback: truncate the cache to 11 positions (the 10 committed tokens plus accepted draft 1). The entries for drafts 2 and 3 are dropped. The correction token, token 12, is fed at the start of the next round, exactly like the last sampled token in plain decode.

## 5. Tensor shapes, dtype, device

These are the tensors one round of `speculative_generate` (section 6) creates. To keep it concrete, use the round from section 1.1: the confirmed text is "The cat sat on the", the draft proposes $\gamma = 3$ tokens ("mat", "and", "slept"), and $V$ is the vocabulary size.

**Column meanings.** *Shape* lists the size of each dimension. *dtype* is the number type: `int64` for token ids, and the **activation dtype** for model outputs, meaning whatever precision the model computes in (bf16 or fp16 on a production GPU, float32 in our CPU code). *Device* is where the tensor lives; "model's" means the same device as the model's weights (CPU in our code, GPU in production).

| Name in this lesson | Variable in the code | What it holds | Shape | dtype | Device |
|---|---|---|---|---|---|
| draft tokens | `drafts` | the $\gamma$ token ids the draft proposed | $(\gamma,)$ | int64 | model's |
| draft probabilities | `q_rows`, stacked | one row per draft token: the draft's probability for every vocabulary token at that position. Row $i$ is $q_i$ | $(\gamma,\ V)$ | float | model's |
| verify input | `new` | the token ids fed to the target in its one verify pass: the committed tokens not yet in its cache, then the drafts | $(1,\ \gamma+1)$ usually | int64 | model's |
| verify logits | `t_logits` | the target's raw scores (before softmax) for every vocabulary token, at every input position | $(1,\ \gamma+1,\ V)$ | activation dtype | model's |
| target probabilities | `p` | softmax of the verify logits. Row $i$ is $p_i$; the last row is $p_{\gamma+1}$, used for the bonus token | $(\gamma+1,\ V)$ | float | model's |
| KV caches | `t_cache`, `d_cache` | the stored keys and values of every committed position, one key tensor and one value tensor per layer. The target and the draft each have their own | $(1,\ n_h,\ T,\ d_h)$ per tensor | activation dtype | GPU in production |

**Reading each shape with the example ($\gamma = 3$):**

- **`drafts`** $(3,)$: three ids, for "mat", "and", "slept".
- **`q_rows`** $(3,\ V)$: 3 rows, each a length-$V$ probability vector that sums to 1. Row 1 is what the draft believed after "the", the distribution it sampled "mat" from.
- **verify input** $(1,\ 4)$: the leading $1$ is the batch (one sequence). The $4$ is $\gamma + 1$: the last confirmed token "the" (sampled last round, so not in the cache yet) plus the 3 drafts. "Usually" because in the very first round nothing is cached, so the whole prompt is fed here and the length is the prompt length plus $\gamma$.
- **`t_logits`** $(1,\ 4,\ V)$: for each of the 4 input positions, one score per vocabulary token. Position 1 (at "the") scores what comes after "the", which checks "mat"; position 4 (at "slept") scores the bonus token.
- **`p`** $(4,\ V)$: the same 4 rows after softmax, with the batch dimension dropped. It has one row more than `q_rows` because only the target produces the bonus distribution $p_{\gamma+1}$.
- **KV caches** $(1,\ n_h,\ T,\ d_h)$: batch $1$, $n_h$ attention heads, $T$ cached positions, $d_h$ numbers per head. $T$ is the dimension that grows during the verify pass and is **truncated** back after a rejection (section 2). The two caches have different $n_h$, $d_h$ and number of layers, because the draft is a smaller model.

Our code runs batch 1 to keep the bookkeeping readable. In a batched engine each sequence accepts a different number of drafts per round, so the caches end up at different lengths; paging (08.6) handles that naturally.

## 6. From scratch: speculative decoding in `llmre.model.serving`

The code sits in the same module as 08.6's cache, `code/src/llmre/model/serving.py`, because it calls `forward_with_cache` and `KVCache.truncate` directly.

### 6.1 The acceptance rule

```python
def speculative_accept(p, q, draft, generator=None, greedy=False):
    k = draft.numel()                       # k = gamma; p: (k+1, V), q: (k, V), draft: (k,)
    for i in range(k):
        x = int(draft[i])
        if greedy:
            if x == int(p[i].argmax()):
                continue
            return i, int(p[i].argmax())
        r = torch.rand((), generator=generator)
        if float(r) < min(1.0, float(p[i, x]) / max(float(q[i, x]), 1e-30)):
            continue                        # accept draft i
        resid = residual_distribution(p[i], q[i])
        return i, int(torch.multinomial(resid, 1, generator=generator))
    if greedy:
        return k, int(p[k].argmax())
    return k, int(torch.multinomial(p[k], 1, generator=generator))   # bonus token
```

It returns how many drafts were accepted and the one extra token (correction or bonus).

**The inputs** (section 5 explains each one):

- `p`: the target's probabilities, shape $(k+1,\ V)$. Row `p[i]` is $p_{i+1}$ from section 3.1 (Python counts from 0, the math from 1). The last row `p[k]` is the bonus position.
- `q`: the draft's probabilities, shape $(k,\ V)$. Row `q[i]` is the distribution draft `i` was sampled from.
- `draft`: the proposed token ids, shape $(k,)$.
- `generator`: an optional `torch.Generator`, a seeded random-number source. Passing the same seeded generator makes every random draw repeat exactly, which is what lets the tests check the results.
- `greedy`: `True` for greedy decoding, `False` for sampling.

**Line by line:**

- **`k = draft.numel()`**. `numel()` means "number of elements": it multiplies all the dimensions of a tensor together. `draft` has shape $(k,)$, a single dimension, so `numel()` is just its length: how many tokens the draft proposed, $\gamma$ in the math. For example, a `draft` of `tensor([0, 1, 2])` gives `k = 3`. Here it is the same as `len(draft)` or `draft.shape[0]`. The function reads `k` from the input rather than taking it as a parameter, so it cannot disagree with the number of drafts actually passed in.
- **`for i in range(k):`** walks the drafts left to right, $i = 0, 1, \dots, k-1$.
- **`x = int(draft[i])`** takes draft `i` as a plain Python integer, the token id, so it can index a row: `p[i, x]` is $p_{i+1}(x_{i+1})$, the target's probability for exactly the token the draft picked.
- **Greedy branch.** `p[i].argmax()` is the target's top token at this position. If the draft matches it, `continue` (accept, move to the next draft). Otherwise `return i, <target's top token>`: keep the first `i` drafts and emit the target's choice as the correction. `return` ends the loop, which is how all later drafts are discarded.
- **`r = torch.rand((), generator=generator)`** draws one random number between 0 and 1. The `()` is the shape: an empty shape means a single number (a 0-dimensional tensor), not a vector. This is $r \sim \mathcal{U}(0,1)$.
- **`if float(r) < min(1.0, float(p[i, x]) / max(float(q[i, x]), 1e-30)):`** is the acceptance test $r < \min\big(1,\ p(x)/q(x)\big)$ from section 3.1. The `max(..., 1e-30)` only prevents a division by zero; a sampled token always has $q(x) > 0$, so it never changes the result. `continue` means "accepted, check the next draft".
- **`resid = residual_distribution(p[i], q[i])`**: the draft was rejected, so build the residual $\max(0,\ p - q)$ normalized to sum to 1 (section 3.1, step 4). Its code is two lines: `torch.clamp(p - q, min=0.0)` sets negative entries to 0, then it divides by the sum.
- **`return i, int(torch.multinomial(resid, 1, generator=generator))`**. `torch.multinomial(probs, 1)` samples **one** index, picking index $x$ with probability `probs[x]`. So this keeps the first `i` drafts and returns one replacement drawn from the residual.
- **After the loop**, every draft was accepted. `return k, ...` keeps all `k` drafts and samples the bonus token from the last row `p[k]` (or takes its argmax when greedy).

**Traced by hand.** Use the section 3.1 numbers for both positions, $V = 3$ (tokens 0, 1, 2), and two drafts:

```python
p = torch.tensor([[0.5, 0.3, 0.2],   # target at draft 0's position
                  [0.5, 0.3, 0.2],   # target at draft 1's position
                  [0.1, 0.1, 0.8]])  # bonus position
q = torch.tensor([[0.2, 0.6, 0.2],
                  [0.2, 0.6, 0.2]])
draft = torch.tensor([0, 1])
```

1. `k = draft.numel()` is `2`.
2. `i = 0`, `x = 0`. Threshold $\min(1,\ 0.5/0.2) = 1$. Every `r` is below 1, so draft 0 is accepted.
3. `i = 1`, `x = 1`. Threshold $\min(1,\ 0.3/0.6) = 0.5$. Say `r = 0.81`: not below 0.5, so draft 1 is rejected.
4. `resid` $= \max(0,\ [0.5, 0.3, 0.2] - [0.2, 0.6, 0.2]) = [0.3, 0, 0]$, normalized to $[1, 0, 0]$. `multinomial` can only return `0`.
5. The function returns `(1, 0)`: keep 1 draft (token 0), then append token 0. The bonus row `p[2]` is never used.

If `r` had been `0.42` in step 3, draft 1 would also be accepted, the loop would finish, and the function would return `(2, b)`, with the bonus token `b` sampled from `[0.1, 0.1, 0.8]` (token 2 most of the time).

### 6.2 The generation loop, and where the cache comes in

`speculative_generate(target, draft_model, idx, max_new_tokens, k)` runs rounds:

1. The draft proposes $\gamma$ tokens with $\gamma$ cached decode steps on its own cache.
2. The target runs **one** `forward_with_cache` over the committed tokens it has not cached yet plus the $\gamma$ drafts. That is section 2's chunked forward.
3. `speculative_accept` keeps a prefix and appends one token.
4. Both caches are **truncated** to the committed length, which throws away the rejected drafts' keys and values.

The invariant that keeps this simple: each cache always holds a prefix of the committed tokens, and before any forward you feed it the committed tokens it is missing.

The tests check four things. The term-by-term formula of section 3.2 equals $p$ for random $p, q$. A 40,000-sample Monte Carlo of `speculative_accept` reproduces $p = [0.5, 0.3, 0.2]$ within 0.01. Greedy speculative output equals the target's greedy output token for token. A draft identical to the target accepts every draft.

### 6.3 Run it

```bash
cd code && PYTHONPATH=src python experiments/serving_costs.py
```

Part C is this lesson's (numbers from one laptop CPU):

```text
C. Speculative decoding (target 4 layers, draft 1 layer)
   k=4: accepted 48/52 drafts (92%), 4.62 tokens per target forward, identical to target greedy: True
```

The corpus is repetitive, so the 1-layer draft is usually right and each target forward yields several tokens. The output is still exactly the target's. On real text, acceptance is much lower, and the gain depends on how well the draft matches the target.

## 7. What production engines do, and when it stops paying

<div class="callout pt"><p><strong>PUBLICLY DOCUMENTED.</strong> Speculative decoding is built into vLLM with several drafters: a separate draft model, n-gram lookup in the prompt, EAGLE heads, and the model's own multi-token-prediction (MTP) heads. vLLM's documentation states that the standard rejection sampler is lossless up to hardware numerics, and marks relaxed-verification variants as not distribution-preserving.</p></div>

**Cost.**

| | compute | memory traffic per round | memory held |
|---|---|---|---|
| plain cached decode (08.6) | 1 target forward per token | weights + cache, once per token | target weights + target cache |
| speculative decoding | $\gamma c + 1$ target-forward units per round, extra FLOPs for rejected drafts | target weights read once per round for up to $\gamma+1$ tokens | + draft weights + draft cache |

**When it stops paying.** Speculative decoding converts spare compute into fewer weight reads. At large batch sizes decode moves toward the ridge point, there is less spare compute, and the extra FLOPs on rejected drafts start to cost real time. Gains are largest at small batch and low latency targets, which is REASONABLE INDUSTRY PRACTICE and also follows from 08.6 section 2.4. Relaxed acceptance rules that accept more drafts change the output distribution. One October 2026 paper reports that they also make completions longer, which cancels much of the speed gain (single paper, tracked in the course's research records, not taught here).

**Side by side.**

| | KV-cached decode (08.6) | + speculative decoding |
|---|---|---|
| output | reference distribution | same distribution (lossless rule) |
| work per new token | one position + cache read | $\gamma c + 1$ forwards per $1..\gamma+1$ tokens |
| extra memory | the cache | the draft model and its cache |
| code complexity | positions, masks, cache management | rollback, two caches, acceptance rule |
| use it when | always for real generation | latency-sensitive, small-batch decoding with a good draft |

## Exercise: choosing $\gamma$

A draft model has acceptance rate $\alpha = 0.5$ and costs $c = 0.05$ of the target. Compute the expected speedup for $\gamma = 1, 2, 3, 4, 8$. Which $\gamma$ is best, and why does a longer draft not help?

<details><summary>Hint</summary>

Use section 3.3: speedup $= \dfrac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$. With $\alpha = 0.5$ the numerator over $1 - \alpha$ is $2(1 - 0.5^{\gamma+1})$.

</details>

<details><summary>Stronger hint</summary>

Tokens per round: $\gamma = 1$: 1.5. $\gamma = 2$: 1.75. $\gamma = 3$: 1.875. $\gamma = 4$: 1.9375. $\gamma = 8$: about 2.0. Divide each by $\gamma \cdot 0.05 + 1$.

</details>

<details><summary>Solution</summary>

Speedups: $\gamma = 1$: $1.5/1.05 \approx 1.43$. $\gamma = 2$: $1.75/1.10 \approx 1.59$. $\gamma = 3$: $1.875/1.15 \approx 1.63$. $\gamma = 4$: $1.9375/1.20 \approx 1.61$. $\gamma = 8$: $2.0/1.40 \approx 1.43$. The best is $\gamma = 3$. Draft $i$ is used only if drafts $1..i-1$ were all accepted, which happens with probability $\alpha^{i-1}$, so with a low acceptance rate the later drafts are almost always thrown away while their cost $c$ is paid every round.

</details>

## Debugging exercise

A colleague's speculative loop passes the test with a draft identical to the target, but with a weaker draft its greedy output differs from the target's greedy output after the first rejection:

```python
        n_acc, nxt = speculative_accept(p, torch.stack(q_rows), torch.tensor(drafts), greedy=True)
        seq = seq + drafts[:n_acc] + [nxt]
        # caches are kept as they are: the next round only feeds seq[cache.length:]
```

What is wrong, and why does the identical-draft test still pass?

<details><summary>Answer</summary>

The caches are never truncated. After a rejection the target's cache still holds keys and values for the rejected drafts, so the cache is longer than the committed prefix and no longer matches it. The next round feeds `seq[cache.length:]`, which skips the correction token, and every later query attends to tokens that are not in the text. With an identical draft nothing is ever rejected, every cached entry belongs to a committed token, and the bug never shows. Fix: after each round, `t_cache.truncate(committed + n_acc)` and the same for the draft's cache. This is section 2's third connection: rejection is a cache rollback.

</details>

## Common mistakes

- **Not rolling back rejected drafts** (above). If the target cache keeps the keys of rejected draft tokens, every later step attends to tokens that are not in the text.
- **Taking the wrong logits rows.** The target's distribution for draft $i$ comes from the row of the token *before* it. The verify chunk's last $\gamma+1$ rows are $p_1..p_{\gamma+1}$; an off-by-one shifts every acceptance test.
- **Calling a relaxed acceptance rule "speculative decoding" without saying so.** Only the $\min(1, p/q)$ rule with residual resampling is lossless. Anything that accepts more changes the outputs and must be evaluated as a different model.
- **Sampling the draft and the target with different settings.** The rule compares $p$ and $q$ as the distributions actually sampled from. If the target uses temperature 0.7, $p$ must be the temperature-0.7 distribution, and so must the draft's $q$ that produced the drafts.
- **Measuring speedup at the wrong batch size.** Speculative decoding's gain at batch 1 says little about batch 256. Report the batch size, context length and acceptance rate.

## What to read / what to skip

- **Fast Inference from Transformers via Speculative Decoding** ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192)): read the algorithm, the correctness proof and the expected-speedup analysis (sections 2–3); skim the T5 experiments.
- **Accelerating LLM Decoding with Speculative Sampling** ([arXiv 2302.01318](https://arxiv.org/abs/2302.01318)): the same idea found independently at DeepMind; read its short algorithm box.
- **vLLM speculative decoding docs** ([docs.vllm.ai](https://docs.vllm.ai/en/latest/features/speculative_decoding/)): read the list of drafter types and the losslessness section, including its caveats about numerics and batch size.

## Code this after reading

Add **top-$p$** to `speculative_generate`'s sampling path. The draft and the target must both sample from their *truncated, renormalized* distributions, and the acceptance rule uses those truncated $p$ and $q$. Write a Monte Carlo test like `test_speculative_accept_monte_carlo_matches_target`, but against the target's top-$p$ distribution. Then explain why an RL trainer that scores these tokens under the *untruncated* distribution gets biased importance ratios (16.4, section on sampling transforms).

## Research connection

<div class="callout paper"><p><strong>Fast Inference from Transformers via Speculative Decoding</strong> — Leviathan, Kalman, Matias, ICML 2023, <a href="https://arxiv.org/abs/2211.17192">arXiv 2211.17192</a>. <strong>Accelerating Large Language Model Decoding with Speculative Sampling</strong> — Chen et al. 2023, <a href="https://arxiv.org/abs/2302.01318">arXiv 2302.01318</a>.</p></div>

**Documented vs inferred.** *Publicly documented:* the algorithm, its losslessness proof and the speedup analysis in both papers; vLLM's list of drafters and its losslessness statement. *Reasonable industry practice:* using speculative decoding mainly for latency-bound, small-batch serving. *Inference:* the claim that gains shrink with batch size follows from the 08.6 roofline, not from a measurement in this lesson.

## Check yourself

<details><summary>Show in one line that the speculative acceptance rule emits token $x$ with probability $p(x)$.</summary>

$\Pr[x] = \min(p(x), q(x)) + \big(1 - \sum_y \min(p(y), q(y))\big)\cdot\frac{\max(0, p(x)-q(x))}{\sum_y \max(0, p(y)-q(y))} = \min(p(x),q(x)) + \max(0,p(x)-q(x)) = p(x)$, because $1 - \sum_y \min(p,q) = \sum_y \max(0, p - q)$.

</details>

<details><summary>Why does checking $\gamma$ drafts cost about the same as generating one token, and what in 08.6 makes that true?</summary>

A cached decode step at small batch is memory-bound: its time is set by reading the weights and the cache, not by arithmetic. The verify step is a chunked cached forward with $\gamma + 1$ new positions instead of 1. It reads the same weights once, so as long as $(\gamma + 1) \cdot B$ stays well below the ridge point, its time barely changes.

</details>

<details><summary>After a round, which cache entries are kept and which are dropped, and why is it safe to keep the accepted ones?</summary>

Entries for the committed tokens and the accepted drafts are kept; entries for the rejected draft and every draft after it are dropped by truncation. Keeping the accepted ones is safe because the model is causal: each accepted draft's key and value depend only on the tokens before it, all of which are committed, so they equal what plain decode would have stored.

</details>

<details><summary>A draft model has acceptance rate 0.5 and costs 5% of the target. Is $\gamma = 8$ a good choice?</summary>

No. Compare it with a short draft, $\gamma = 3$, using the three formulas of section 3.3 with $\alpha = 0.5$ and $c = 0.05$:

| | $\gamma = 8$ | $\gamma = 3$ |
|---|---|---|
| Tokens per round $\;\dfrac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ | $\dfrac{1 - 0.5^9}{0.5} \approx 2.0$ | $\dfrac{1 - 0.5^4}{0.5} = 1.875$ |
| Cost per round $\;\gamma c + 1$ | $8 \times 0.05 + 1 = 1.4$ | $3 \times 0.05 + 1 = 1.15$ |
| Speedup $\;=\;$ tokens $/$ cost | $2.0 / 1.4 \approx \mathbf{1.43\times}$ | $1.875 / 1.15 \approx \mathbf{1.63\times}$ |

The 5 extra drafts add almost no tokens (2.0 instead of 1.875) but add 25% to the cost. With a low acceptance rate, long drafts are mostly rejected and their cost is wasted, so $\gamma = 8$ is worse than a short draft.

</details>

<details><summary>Why does speculative decoding help less at batch 256 than at batch 1?</summary>

Both batching and speculation spend the compute a memory-bound decode step leaves idle. At batch 256 decode is already near the ridge point, so verifying $\gamma + 1$ tokens per sequence adds real compute time, and the FLOPs spent on rejected drafts are no longer free.

</details>

## Next

You can now use the idle compute of a decode step two ways: more sequences (08.6) or more guessed tokens per sequence, checked by one chunked forward and undone by a cache rollback when wrong. The next lesson attacks the other side of the roofline: instead of doing more per byte read, it reads fewer bytes, by storing the weights in 8 or 4 bits.

Continue to [08.8 · Post-training quantization: int8/int4, GPTQ, AWQ](lessons/module-08/lesson-08.md).
