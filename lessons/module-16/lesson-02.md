# 16.2 · RLVR & verifiable rewards

<div class="prereq">
<p><strong>Prerequisites:</strong> <a href="#/lessons/module-16/lesson-01">16.1 · From PPO to GRPO</a> (the group-relative advantage and the clipped objective), the <a href="#/lessons/module-15/lesson-01">15.1 · reward model</a> (the scorer trained on human preferences), and <code>softmax</code> / <code>log_softmax</code> / <code>torch.multinomial</code> from the earlier PyTorch lessons.</p>
<p><strong>You will learn:</strong> what <strong>RLVR</strong> (RL with Verifiable Rewards) is and why an <em>automatic checker</em> beats a learned reward model for reasoning; how a verifier is just a function <code>(problem, answer) -&gt; {0.0, 1.0}</code>; the exact-match and arithmetic verifiers in <code>llmre/reasoning/verifiers.py</code>; and the complete RLVR training loop in <code>llmre/reasoning/rlvr.py</code> — sample a group, verify, compute GRPO advantages, take a clipped step — watching a toy policy's correct-rate climb from chance to 1.0.</p>
<p><strong>Why this matters for ML:</strong> lesson 16.1 already used RLVR when it scored answers to “3 + 4” with an arithmetic checker. Here you open up that checker and run the same GRPO update over many fresh groups. The policy learns throughout the run. The checker stays fixed.</p>
</div>

## 1. The problem with a learned reward

In RLHF (Module 15) the reward came from a **reward model**: a network trained on human preference pairs to output a scalar "how good is this completion." It works for open-ended helpfulness, where there is no ground truth to check against. But it has a structural weakness the policy will find and exploit: it is a **proxy**.

The reward model only approximates "what a human would prefer." The policy, optimized hard against it, learns to maximize the *proxy's score* — including in ways that diverge from what the proxy was meant to measure. It produces text that scores high with the reward model but is actually worse: over-long answers, confident-sounding nonsense, formatting tricks the RM happened to like. This is **reward hacking**, and it is the central failure mode of optimizing against a learned reward.

For **reasoning**, we have something RLHF does not: many problems have a **checkable ground-truth answer**. `3 + 4` is `7`. A function either passes its unit tests or it does not. A proof either type-checks or it does not. When the truth is checkable, there is no reason to *guess* the reward with a network — just *check the answer*.

<div class="callout key"><p><strong>RLVR = RL with Verifiable Rewards.</strong> In module 15, a trained model predicted which answer a human would prefer. In the arithmetic examples in <em>both</em> 16.1 and 16.2, a function computes the correct result and checks each answer. GRPO can use scores from either source. If both scorers give the same scores for the same samples, switching between them leaves the policy update identical, all else held equal.</p></div>

## 2. A verifier is a tiny function

In this codebase a verifier is any function

$$
\text{verifier} : (\text{problem},\ \text{answer}) \longrightarrow \{0.0,\ 1.0\},
$$

returning `1.0` when the answer is correct and `0.0` when it is wrong. That's it. No network, no parameters, no training. The reward is a Python `float`, and the training loop assembles many of them into a tensor.

`code/src/llmre/reasoning/verifiers.py` gives two.

### 2.1 `exact_match` — the outcome check

Most math RLVR rewards are, at bottom, "extract the final answer, compare it to the gold answer." That is `exact_match(pred, gold)`. It compares two ways and either match counts:

```python
def exact_match(pred: str, gold: str) -> float:
    pred, gold = str(pred), str(gold)
    p_num, g_num = _as_number(pred), _as_number(gold)
    if p_num is not None and g_num is not None:
        return 1.0 if p_num == g_num else 0.0        # numeric path: "3" == "3.0" == "+3"
    return 1.0 if _normalize(pred) == _normalize(gold) else 0.0   # string path: trimmed, lowercased
```

- **Numeric path:** if both sides parse as numbers, compare their float *values*, so `"3"`, `"3.0"`, and `"+3"` all match `3`. This matters because a model emits *strings*; you do not want to mark `"7.0"` wrong against gold `"7"`.
- **String path:** otherwise compare normalized strings (`_normalize` trims whitespace, lowercases, drops a leading `+`), so `" Cat "` matches `"cat"`.
- **Return:** a Python `float` in `{0.0, 1.0}`, not a tensor — rewards are cheap scalars the caller stacks into a tensor.

```python
from llmre.reasoning.verifiers import exact_match
print(exact_match("3", "3.0"))   # 1.0  (numeric)
print(exact_match("+7", "7"))    # 1.0  (leading plus)
print(exact_match(" Cat ", "cat"))  # 1.0  (string path, normalized)
print(exact_match("8", "9"))     # 0.0
```

### 2.2 `arithmetic_verifier` — a self-contained verifiable reward

For the toy loop we need a verifier that recomputes the ground truth *from the problem itself*, so there are no labels at all. `arithmetic_verifier(problem, answer)` parses a two-operand integer expression, computes the true result, and defers to `exact_match`:

```python
_ARITH_RE = re.compile(r"^\s*(-?\d+)\s*([+\-*x])\s*(-?\d+)\s*=?\s*$")

def arithmetic_verifier(problem: str, answer) -> float:
    m = _ARITH_RE.match(str(problem))
    if m is None:
        raise ValueError(f"cannot parse arithmetic problem: {problem!r}")
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    truth = _OPS[op](a, b)                 # + - * ; "x" is also multiply
    return exact_match(str(answer), str(truth))
```

- It accepts `+ - * x` (with `x` as multiply), optional whitespace, and an optional trailing `=`, so `"3+4"`, `" 12 * 11 "`, and `"5 - 2 ="` all parse.
- Given *only* the problem string and the model's answer, it regenerates the correct answer and grades it. **No labels, no learned reward model** — this is the essence of a verifiable reward.
- It raises `ValueError` on anything it cannot parse, which the unit test checks (a verifier that silently returns 0 for malformed input would hide bugs).

This "generate the problem, so you already know the answer" trick is not only a toy. It is one of the three ways real RLVR gets its truth without humans; section 4 below covers all three, with the real datasets.

```python
from llmre.reasoning.verifiers import arithmetic_verifier
print(arithmetic_verifier("3 + 4", 7))    # 1.0
print(arithmetic_verifier("3 + 4", 8))    # 0.0
print(arithmetic_verifier("12*11", 132))  # 1.0
print(arithmetic_verifier("6 x 7", "42")) # 1.0  (string answer, x = multiply)
```

<div class="callout warn"><p>A real math verifier is far hairier than this: it normalizes LaTeX, parses fractions and surds, handles $\pm$, units, and multiple equivalent forms, and often calls a computer-algebra system for symbolic equality. The <em>shape</em> of the signal is identical — <code>(problem, answer) -&gt; 0/1</code> — but the parsing is where the engineering (and the false-positive bugs of lesson <a href="#/lessons/module-16/lesson-03">16.3</a>) live.</p></div>

## 3. The RLVR loop, end to end

In [16.1](lessons/module-16/lesson-01.md) you traced one group through verification and a GRPO update. Now sample a fresh group from the updated policy and repeat, tracking the fraction of correct answers as training progresses. `code/src/llmre/reasoning/rlvr.py` does this on a deliberately tiny problem so it runs on a CPU in under a second and you can *watch the correct-rate rise*.

### 3.1 A toy policy so the algorithm is unobscured

Wiring GRPO to a full GPT that emits answer *tokens* is engineering, not new algorithm. To keep the mechanism visible, the toy "policy" is a **table of logits**, one row per prompt, over a small discrete answer space — a categorical distribution $\pi(\text{answer} \mid \text{prompt})$:

```python
logits = torch.zeros(num_prompts, num_answers, requires_grad=True)  # (P, A) float32, CPU
opt = torch.optim.Adam([logits], lr=lr)
```

- **Shape / dtype / device:** `logits` is `(num_prompts, num_answers)` float32 on CPU; `logits[p]` is the distribution over the answer space for problem $p$. Everything stays on CPU.
- Initialized to all zeros, so `softmax` is uniform — the policy starts at *chance*, $\approx 1/\text{num\_answers}$. With the default 10-answer space, chance is $\approx 0.1$. (Real model: RLVR never starts from chance. It starts from a pretrained or SFT model that already solves some of the problems, and RL raises that rate.)

A real LLM doesn't give the answer in one draw. It writes it one token at a time, for example `1`, `3`, `2` for 132. So the two steps that touch the policy change:

- **Sampling becomes generating.** You run the GPT autoregressively: sample a token, append it, sample the next, until it stops.
- **Scoring becomes a sum of log-probs.** The probability of the whole answer is the product of each token's probability given everything before it. Taking the log turns that product into a sum:

$$\log \pi(\text{"132"} \mid \text{prompt}) = \log p(\text{"1"} \mid \text{prompt}) + \log p(\text{"3"} \mid \text{prompt}, \text{"1"}) + \log p(\text{"2"} \mid \text{prompt}, \text{"13"})$$

  That single summed number takes the place of the one number you read from the table.

Everything else stays exactly the same. You still sample a group of answers per prompt, score each one with the verifier, normalize rewards within the group to get advantages, compute loss $= -\text{advantage} \times \log\pi$, and take an optimizer step. The algorithm never cares how the log-prob was produced. It only needs one log-prob per answer, and the table and the GPT can both supply one. The table is a stand-in that keeps the GRPO mechanics easy to see, and moving to a real model only changes how an answer is produced and how its log-prob is computed.

### 3.2 The four steps, each mapped to 16.1

For every step, for every prompt, the loop does exactly the GRPO recipe:

```python
for _ in range(steps):
    # 1) SAMPLE a group of G answers per prompt from softmax(logits[p])
    sampled = torch.stack([_sample_group(logits[p], group_size) for p in range(num_prompts)])
    #   sampled: (num_prompts, group_size) long, indices into the answer space

    # 2) VERIFY: reward 1.0 if the sampled answer is correct, else 0.0
    rewards = torch.zeros(num_prompts, group_size)
    for p in range(num_prompts):
        for g in range(group_size):
            rewards[p, g] = verifier(problems[p], answers[sampled[p, g].item()])
    history.append(rewards.mean().item())        # fraction correct this step

    # 3) ADVANTAGE: group-relative, no critic  (lesson 16.1)
    advantages = grpo_advantages(rewards)        # (num_prompts, group_size)

    # 4) UPDATE: ascend the clipped objective (on-policy -> ratio 1)
    logp_all = F.log_softmax(logits, dim=-1)     # (num_prompts, num_answers)
    logp     = torch.gather(logp_all, 1, sampled)   # (num_prompts, group_size)
    obj  = grpo_objective(logp, logp.detach(), advantages, clip_eps=clip_eps)
    loss = -obj                                  # optimizer minimizes; we maximize the objective
    opt.zero_grad(); loss.backward(); opt.step()
```

Read the shapes as data flowing:

1. **Sample.** `_sample_group` softmaxes one prompt's logits and draws $G$ answers with `torch.multinomial(..., replacement=True)` (real model: generate $G$ answers token by token). These $G$ draws *are* the $G$ generated answers; nothing is generated first and then filtered. Result `(num_prompts, group_size)` of `long` indices into the answer list.
2. **Verify.** Loop the group, call the verifier on each sampled answer's *value* (`answers[idx]`) (real model: parse the final answer out of each generated text), fill a `(num_prompts, group_size)` reward tensor of 0.0/1.0. Its mean over everything is the step's correct-rate, logged to `history`.
3. **Advantage.** Straight into `grpo_advantages` from 16.1 — standardize each prompt's group. Same shape (real model: identical).
4. **Update.** `log_softmax` gives log-probs over all *possible* answers, the whole 10-answer space (real model: impossible, since there are endlessly many possible texts). `gather` picks the log-prob of each of the $G$ *generated* answers (real model: run the $G$ generated texts through the model and sum their token log-probs), shape `(num_prompts, group_size)` — aligned with the advantages. `grpo_objective` with `old_logprobs = logp.detach()` makes the ratio exactly 1 (on-policy), so this is the group-baselined policy gradient (real model: the old log-probs are saved when the answers are generated, and the same group is reused for several optimizer steps, so after the first step the ratio is no longer 1 and the clipping matters). `loss = -obj`, then Adam step (real model: the loss usually also has a KL penalty that keeps the policy close to a frozen reference model; the toy has none).

<div class="callout pt"><p><code>torch.gather(logp_all, 1, sampled)</code> is the key line: it selects, for each prompt, the log-probabilities of the $G$ answers that were generated, out of the 10 possible answers in the answer space. Possible answers that were never generated get no reward and no advantage, so they stay out of the loss. (Real model: there is no list of all possible answers, so you only ever compute log-probs for the $G$ generated texts, by summing the log-prob of each token they contain. Inside each step that is the same gather, over the vocabulary instead of the answer list.)</p></div>

### 3.3 Watch the correct-rate climb

Run the default configuration (four single-digit additions, 10-answer space, $G = 8$, 150 steps, seed 0):

```python
from llmre.reasoning.rlvr import run_rlvr
res = run_rlvr(seed=0)
print(res.initial_correct_rate, res.final_correct_rate)   # 0.15625  1.0
h = res.history
print(h[0], h[10], h[30], h[149])   # 0.156  0.750  1.000  1.000
```

It starts at `0.156` — a hair above the $1/10$ chance you'd expect from a uniform policy over ten answers — and by around step 30 it is sampling the verifier-accepted answer essentially every time. The reward taught the policy *which answer is right* purely by rewarding correct samples more; no answer key was ever handed to the optimizer, only a checker that says yes/no. (Real model: the toy only memorizes one answer per prompt, since each table row is independent and learning `3 + 4` teaches nothing about `5 + 2`. A real model shares its weights across all prompts, so RL on some problems improves how it reasons on problems it never trained on. That generalization is the point of RLVR, and the toy cannot show it.)

This is exactly what the unit test in `code/tests/test_reasoning_rl.py` asserts: `initial_correct_rate < 0.4`, `final_correct_rate > 0.9`, and the improvement `> 0.5` — a clear margin, reproducible from a fixed seed, and holding across seeds too.

<div class="hw">
<p><strong>Hardware track.</strong></p>
<p><strong>This toy:</strong> CPU-only, no GPU. Runtime &lt; 1 second, memory a few MB. Reproducible from <code>seed</code>. Run it in a REPL and re-run with different seeds; it always converges.</p>
<p><strong>Real reasoning RLVR (context, not a task here):</strong> the same algorithm on a real policy needs <em>many</em> GPUs. You sample a group of $G$ long completions per prompt (generation-bound), run policy forward/backward plus a frozen reference forward for the KL term, and repeat over large batches. Published reasoning-RL runs (DeepSeekMath, DeepSeek-R1) use large multi-GPU clusters and long wall-clock; the exact compute is lab-scale. The point of the toy is that the <em>algorithm</em> is identical — only the policy and the scale change.</p>
</div>

## 4. Where real RLVR data comes from

The toy needed no labels because the problem string *is* the answer key. Real RLVR keeps the same promise, **no human grades any rollout**, but gets the truth in one of three ways. In all three the checker is a program, so it can grade millions of answers for the cost of CPU time.

| Pattern | Where the truth comes from | What the checker does | Typical domains |
|---|---|---|---|
| **A. Stored answer key** | Written once, by the person who set the problem (a competition, a textbook, an exam) | Pull the final answer out of the model's text and compare it to the key | Math word problems, competition math, science Q&A |
| **B. Run the output** | No answer stored at all; the tests or the proof checker define "correct" | Execute the code against tests, or ask Lean whether the proof is valid | Code, software-engineering agents, formal proofs |
| **C. Generate the problem** | The program that wrote the problem also computed its answer | Recompute (or check a constraint) and compare | Puzzles, logic, arithmetic, graph and search tasks |

### 4.1 Pattern A: a stored answer key (math)

A math RLVR dataset is a table with (at least) two columns, `problem` and `answer`. The answer was produced *once*, by whoever set the problem. For a competition problem that is the official answer sheet; for GSM8K it was the person who wrote the problem. Nobody looks at the model's outputs during training.

A row looks like this (shape of the data, not a quote from any one dataset):

```text
problem: "Let x and y be positive reals with x + y = 10 and xy = 21. Find x^2 + y^2."
answer:  "58"
```

The model is prompted to put its final answer in a fixed place, usually `\boxed{...}`. The checker extracts what is in the box, normalizes it, and compares to `answer`. For this problem $x^2 + y^2 = (x+y)^2 - 2xy = 100 - 42 = 58$, so a rollout ending in `\boxed{58}` gets 1.0 and anything else gets 0.0. That compare step is our `exact_match`; production versions also accept `\frac{1}{2}` vs `0.5` vs `1/2` by parsing both sides into a symbolic form (the open-source [Math-Verify](https://github.com/huggingface/Math-Verify) library does this with SymPy).

Real datasets you can download and open:

- **GSM8K** ([paper](https://arxiv.org/abs/2110.14168), [data](https://huggingface.co/datasets/openai/gsm8k)): about 8.5K grade-school word problems written by human problem writers. Each solution ends with `#### <number>`, so the key is trivial to extract. Small and easy; mostly used for small models and debugging an RL pipeline.
- **MATH** ([paper](https://arxiv.org/abs/2103.03874), [data](https://huggingface.co/datasets/EleutherAI/hendrycks_math)): 12.5K competition problems (AMC, AIME and similar) with step-by-step solutions whose final answer is in `\boxed{}`. The standard medium-difficulty source.
- **NuminaMath-1.5** ([data](https://huggingface.co/datasets/project-numina/NuminaMath-1.5)): hundreds of thousands of competition-style problems collected from many sources, with solutions and answers. A large pool you filter down from.
- **Big-Math** ([paper](https://arxiv.org/abs/2502.17387), [data](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)): built *specifically for RL*. The authors started from many sources and threw out every problem whose answer a program cannot check: proofs, multiple choice, yes/no, multi-part answers. Read it to see what "RL-ready" means for math data.
- **DeepScaleR dataset** ([data](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)): about 40K problem–answer pairs from AIME (1984–2023), AMC, Omni-MATH and STILL. Used to RL-train a small (1.5B) reasoning model.
- **DAPO-Math-17k** ([paper](https://arxiv.org/abs/2503.14476), [data](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)): 17K problems where the authors *rewrote each problem so the answer is an integer*. Integer answers make the checker almost impossible to fool: no LaTeX, no fractions, no "equivalent forms".

<div class="callout key"><p><strong>Where the human work actually went.</strong> Humans wrote the problems and the answer keys, years ago, for competitions and textbooks. Dataset builders then spent their effort on <em>filtering</em>: deduplicating, removing problems with no checkable answer, removing problems that also appear in test benchmarks. That is one-off work per dataset. The RL run itself grades every rollout automatically.</p></div>

### 4.2 Pattern B: run the output (code, agents, proofs)

Here no answer is stored. "Correct" is defined by something you can run.

**Code.** Each problem comes with test cases: inputs and expected outputs. The checker runs the model's program on each input in a sandbox (an isolated container with a time and memory limit, because the code is untrusted) and returns 1.0 only if every test passes. Datasets:

- **APPS** ([paper](https://arxiv.org/abs/2105.09938), [data](https://huggingface.co/datasets/codeparrot/apps)): 10K programming problems from open competitive-programming sites, with test cases.
- **CodeContests** ([AlphaCode paper](https://arxiv.org/abs/2203.07814), [data](https://huggingface.co/datasets/deepmind/code_contests)): competition problems with the original tests plus extra generated tests, added because the original few tests let wrong programs pass.
- **TACO** ([paper](https://arxiv.org/abs/2312.14852), [data](https://huggingface.co/datasets/BAAI/TACO)): about 25K algorithmic problems with tests, tagged by topic and difficulty.
- **DeepCoder dataset** ([data](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset)): 24K problems with test cases, collected from TACO and other sources and filtered so every problem has enough tests to be trusted as a reward.
- **LiveCodeBench** ([paper](https://arxiv.org/abs/2403.07974)): collects *new* contest problems over time, so you can evaluate on problems published after the model's training data was collected.

**Software-engineering agents.** The same idea at repository scale. A task is a real GitHub issue plus the repository at that commit; the check is "after the model's patch, do the repository's tests that the real fix made pass now pass, without breaking the others?" See **SWE-bench** ([paper](https://arxiv.org/abs/2310.06770), [data](https://huggingface.co/datasets/princeton-nlp/SWE-bench)) for evaluation and **SWE-Gym** ([paper](https://arxiv.org/abs/2412.21139), [data](https://huggingface.co/datasets/SWE-Gym/SWE-Gym)), which packages real Python repositories with runnable environments so agents can be trained against them.

**Formal proofs.** The model writes a proof in Lean, a language in which a program (the Lean kernel) checks every step. If Lean accepts the proof, the theorem is proved: reward 1.0. The checker cannot be argued with and needs no answer key. **Lean Workbook** ([paper](https://arxiv.org/abs/2406.03847), [data](https://huggingface.co/datasets/internlm/Lean-Workbook)) supplies about 57K competition problems translated into Lean statements; **miniF2F** ([paper](https://arxiv.org/abs/2109.00110)) is the standard test set; **DeepSeek-Prover-V1.5** ([paper](https://arxiv.org/abs/2408.08152)) is a worked example of RL from the proof checker's verdict.

**Checkable instructions.** A smaller but useful case: prompts with constraints a program can test, like "answer in under 100 words", "use no commas", "include the word *river* three times". **IFEval** ([paper](https://arxiv.org/abs/2311.07911)) defined such constraints for evaluation, and **Tülu 3** ([paper](https://arxiv.org/abs/2411.15124), [data](https://huggingface.co/datasets/allenai/RLVR-GSM-MATH-IF-Mixed-Constraints)) trained with RLVR on a mix of GSM8K, MATH and these constraint prompts. This is how verifiable rewards reach beyond math and code.

### 4.3 Pattern C: generate the problem, so you know the answer

This is `arithmetic_verifier` grown up. You write a **generator**: a program that builds a random problem and, while building it, also knows the answer (or can check any proposed answer). Each generator has a difficulty knob. You never run out of data, you never pay for labels, and, since every problem is brand new, the model cannot have memorized it.

Worked example, the "Countdown" game used by **TinyZero** ([repo](https://github.com/Jiayi-Pan/TinyZero)), a small reproduction of DeepSeek-R1-Zero's pure-RL training:

1. The generator picks numbers, e.g. `[3, 7, 25, 50]`, and a target, e.g. `75`.
2. The prompt says: "Using each number at most once with + − × ÷, make 75."
3. The model answers, e.g. `50 + 25`.
4. The checker does *not* need a stored answer. It checks two things: the expression uses only the given numbers (each at most once), and it evaluates to 75. Here $50 + 25 = 75$, so the reward is 1.0. `3 * 25` also scores 1.0: any valid answer counts, which is exactly why a checker is better than an answer key here.

Generator suites you can use:

- **Reasoning Gym** ([paper](https://arxiv.org/abs/2505.24760), [repo](https://github.com/open-thought/reasoning-gym)): 100+ generators (algebra, arithmetic, logic, graph problems, games, ciphers, ...), each with its own verifier and difficulty settings. The simplest place to start.
- **Logic-RL** ([paper](https://arxiv.org/abs/2502.14768), [repo](https://github.com/Unakar/Logic-RL)): RL on "Knights and Knaves" puzzles (knights always tell the truth, knaves always lie; find who is which). The generator creates the puzzle from a hidden assignment, so it knows the answer. The paper reports that the reasoning learned on these puzzles carried over to math benchmarks.
- **SynLogic** ([paper](https://arxiv.org/abs/2505.19641)) and **Enigmata** ([paper](https://arxiv.org/abs/2505.19914)): dozens of puzzle types (Sudoku-like grids, cryptarithms, mazes, ...) each paired with a generator and a verifier, built to scale synthetic RLVR data.
- **Absolute Zero** ([paper](https://arxiv.org/abs/2505.03335)): the model itself *proposes* coding tasks and then solves them, and a Python interpreter checks both. The generator is the model, the checker is still a program.

### 4.4 What else you need to know

**The data is filtered by difficulty, using the model itself.** Recall from 16.1: if all $G$ answers in a group are right, or all are wrong, every advantage is 0 and the group teaches nothing. So before (and during) training, teams sample each problem several times with the current model and keep the problems it solves *sometimes*. DAPO does this during training and calls it "dynamic sampling": it drops groups whose rewards are all 1 or all 0 and samples more problems to fill the batch (PUBLICLY DOCUMENTED in the DAPO paper). Pattern C makes this easy: turn the difficulty knob until the pass rate is in the useful middle.

**The answer format is part of the task.** The prompt tells the model where the final answer goes (`\boxed{}`, `<answer>...</answer>`, a code block). Many recipes also give a small reward for following the format, as DeepSeek-R1 did. If the model writes the right answer in the wrong place, the checker scores it 0, so format errors look like reasoning errors in your curves.

**Checkers can be fooled, and the policy will find out how.** Weak tests let a program that only handles the tested inputs pass; a loose parser can accept `"58 or 59"`. A checker that is too strict throws away correct answers. Lesson [16.3](lessons/module-16/lesson-03.md) is about these false positives and false negatives; the short version is: test the checker before you trust its rewards.

**Keep the test sets out of the training data.** Because the math and code pools are scraped from public sources, they often contain the same problems as the benchmarks you will report on (AIME, MATH test split). Datasets like Big-Math and DeepScaleR remove those overlaps; if you build your own mix, you must do the same, or your evaluation measures memorization.

**What labs do beyond this (REASONABLE INDUSTRY PRACTICE / INFERENCE).** Mixing all three patterns in one run; using a small model to judge whether two answers mean the same thing when a rule-based compare is too brittle; writing new generators and environments for each skill they want to teach. The exact mixtures and checker code of frontier labs are not public.

## 5. The full production algorithm, step by step

The toy loop in section 3.2 has four steps. A real RLVR run has the same core, plus a few extra details at certain steps. Here is the whole thing in order, for one training iteration on a real language model. Each step lists the sections that explain it.

**Step 1 · Pick a batch of prompts.**
Take $B$ problems from the training data, for example 512. The data was built ahead of time so a program can check every answer, and it was filtered so the current model solves each problem *sometimes*, not always and not never.
*Covered in:* section 4.1–4.3 (where the problems and their truth come from) and section 4.4 (difficulty filtering, keeping test sets out).

**Step 2 · Generate $G$ answers per prompt.**
For each prompt, the current model writes $G$ full answers (for example $G = 16$), token by token, including its reasoning, and puts the final answer inside the marker the prompt asked for (`\boxed{}`, `<answer>...</answer>`). While generating, **save the log-probability of every generated token**: these are the "old" log-probs, needed in step 6. Generation stops at the end token or at a maximum length. In practice this step runs on a fast inference engine (such as vLLM), separate from the training code.
*Covered in:* section 3.1 (sampling becomes generating), section 3.2 step 1, and [16.1](lessons/module-16/lesson-01.md) section 4 (the old policy that sampled the group).

**Step 3 · Score each answer with the checker.**
Turn each generated text into a string, pull out what is inside the marker, and compare it to the truth: reward 1.0 if right, 0.0 if wrong. No marker, or the answer was cut off at the maximum length, means reward 0.0. Some recipes add a small extra reward just for using the right format. The checker reads only the final answer, never the reasoning.
*Covered in:* section 2 (a verifier is a tiny function), section 2.1 (`exact_match`), section 2.2 (`arithmetic_verifier`), section 4.1–4.3 (the three kinds of real checkers), section 4.4 (answer format), and [16.3](lessons/module-16/lesson-03.md) (checkers that make mistakes).

**Step 4 · Turn rewards into advantages, within each group.**
For each prompt, compare each of its $G$ rewards to the group's mean, and divide by the group's standard deviation: answers better than their group get a positive advantage, worse ones a negative advantage. Each answer gets **one** advantage number.
*Covered in:* [16.1](lessons/module-16/lesson-01.md) section 3 (from a reward to an advantage) and section 3.2 step 3 here.

**Step 5 · Drop the groups that teach nothing.**
If all $G$ answers to a prompt got the same reward (all right or all wrong), every advantage in that group is 0, so the group contributes no gradient. Drop it, and optionally generate more prompts to fill the batch (DAPO's "dynamic sampling").
*Covered in:* section 4.4 (difficulty filtering, dynamic sampling) and the last paragraph of [16.1](lessons/module-16/lesson-01.md) section 5.1.

**Step 6 · Update the model.**
For every generated token of every remaining answer (reasoning, marker and final answer, but not the prompt or padding):

1. Compute the token's log-prob under the current model, on the same text.
2. Compute the ratio of current to old probability, using the old log-prob saved in step 2.
3. Multiply the ratio by the answer's advantage from step 4, clipped so the ratio cannot move the token too far (the clipped objective).

Average over each answer's tokens, then over all answers. Subtract a small KL penalty that keeps the model close to a frozen reference copy. Negate the result to get the loss, and take an optimizer step. Usually the same batch is reused for a few optimizer steps; the old log-probs stay fixed, so after the first step the ratios move away from 1 and clipping starts to matter. The effect: every token of an answer that beat its group becomes more likely, and every token of an answer that fell below becomes less likely, reasoning included.
*Covered in:* [16.1](lessons/module-16/lesson-01.md) section 5 (ratio, clipped objective, KL penalty) and section 5.1 (per token, same advantage for every token, the mask), and section 3.1 and section 3.2 step 4 here (sum of token log-probs, `gather`, the toy has no KL).

**Step 7 · Repeat.**
Take the next batch and go back to step 1. The updated model now does the generating, so it becomes the new "old" policy. The reference copy for the KL penalty stays frozen for the whole run.
*Covered in:* section 3.3 (watching the correct rate climb over many iterations) and [16.1](lessons/module-16/lesson-01.md) section 4 (old vs reference policy).

| Step | Toy in this lesson | Production |
|---|---|---|
| 1. Prompts | 4 fixed additions | Large filtered dataset, batches of hundreds |
| 2. Generate | One draw from a table row | Token-by-token generation, old log-probs saved, length limit |
| 3. Score | `arithmetic_verifier` | Answer extracted from marker, real checker, 0 if no marker |
| 4. Advantage | `grpo_advantages` | Same |
| 5. Drop useless groups | Not done | Done (dynamic sampling or prefiltering) |
| 6. Update | One step, ratio exactly 1, no KL | Per-token clipped ratio, averaged, KL penalty, a few steps per batch |
| 7. Repeat | 150 iterations on CPU | Many iterations on many GPUs |

## 6. Why verifiable domains, and the honest caveats

Math and code led reasoning RL for one reason: **correctness is checkable by a program**, cheaply and exactly. That gives a reward with no proxy to hack and no human in the loop per sample. Where you *cannot* automatically verify — essay quality, open-ended helpfulness — RLVR does not directly apply, and you are back to a learned reward model or preference methods (Module 15).

Distinguishing the honesty levels the brief asks for:

- **Publicly documented:** DeepSeek-R1 uses rule-based / verifiable rewards (answer correctness plus format rules) instead of a learned reward model for the reasoning RL stage. DeepSeekMath, which introduced GRPO, used a trained reward model whose training labels came from rule-based checks ([17.2](lessons/module-17/lesson-02.md)). Both are stated in the papers.
- **Reasonable industry practice:** pairing a verifiable reward with GRPO; using unit tests as the verifier for code; combining an outcome-correctness reward with light format rewards.
- **Inference / speculation:** the precise verifier internals, reward shaping, and filtering any given lab uses are mostly not public — do not assume a specific recipe beyond "the reward is rule-based and checks correctness."

<div class="callout paper"><p><strong>Read:</strong> DeepSeekMath (Shao et al. 2024, paper #25) for GRPO (note that its scores come from a trained reward model), and DeepSeek-R1 (paper #26) for pure-RL-from-base with rule-based rewards — both in the <a href="#/papers/index">paper curriculum</a>. Note in R1 how the reward is answer-correctness plus format, no learned RM.</p></div>

## Exercise

Change `run_rlvr` to use a harder problem set — say two-digit sums like `"12 + 7"`, `"34 + 5"` — but keep the default 10-answer space `range(10)`. Predict what happens to the final correct-rate, then run it.

<details><summary>Hint</summary>

The policy can only output answers in `answer_space`. What are the true answers to `"12 + 7"` and `"34 + 5"`, and are they *in* `range(10)`?

</details>

<details><summary>Stronger hint</summary>

`12 + 7 = 19` and `34 + 5 = 39` are not in `range(10)`. No answer the policy can *sample* is ever verified correct, so every reward is 0.0 — and a unanimous all-zero group has advantage 0 (lesson 16.1). There is no gradient signal.

</details>

<details><summary>Solution</summary>

```python
from llmre.reasoning.rlvr import run_rlvr
res = run_rlvr(problems=("12 + 7", "34 + 5"), seed=0)
print(res.initial_correct_rate, res.final_correct_rate)   # 0.0 0.0
```

The correct-rate stays at 0.0: the right answers (19, 39) are outside the answer space, so no sampled answer is ever accepted, every group is unanimously wrong, `grpo_advantages` returns all zeros, and the policy never moves. The lesson: **RLVR can only teach answers the policy is capable of producing.** If the reward is never 1 for any reachable output, there is nothing to learn from — you must widen the answer space (e.g. `answer_space=range(100)`) so a correct answer is sampleable (real model: there is no answer space to widen; you start from a stronger model, do SFT first, or train on easier problems first so some of the $G$ answers come out right). This is the toy version of a very real failure: if a task is so hard the policy *never* stumbles onto a correct chain, verifiable RL has no signal to bootstrap from.

</details>

## Common mistakes

- **Answer unreachable by the policy.** If the correct answer is outside `answer_space` (or the model can never generate it), every reward is 0, every group is unanimous, and learning stalls — see the exercise.
- **Treating the verifier's output as a tensor.** It returns a Python `float`; the loop assembles floats into the `rewards` tensor. Don't call `.item()` on it.
- **Forgetting `replacement=True` semantics.** The group samples *with* replacement, so the same answer can appear several times in a group — that is fine and expected. Each of the $G$ answers is drawn independently from the model's current probabilities, so an answer the model likes a lot shows up often, and that is how the group reflects what the model tends to say. Drawing without replacement would force $G$ *different* answers and distort that picture. (Real model: the same holds. The $G$ generations are independent, so two of them can end with the same final answer, and often do once the model gets good.)
- **Passing a problem the verifier can't parse.** `arithmetic_verifier` raises `ValueError` on malformed input rather than returning 0 — catch it or fix the problem string; don't mask it.

## Check yourself

<details><summary>Why is a verifiable reward less hackable than a learned reward model?</summary>

A learned reward model is a *proxy* for correctness; the policy can find inputs that score high on the proxy without being genuinely better (reward hacking). A verifier checks the *actual* ground truth (the answer is right or it isn't), so there is no proxy gap to exploit — the only way to score is to be correct.

</details>

<details><summary>In the RLVR loop, what does <code>torch.gather(logp_all, 1, sampled)</code> produce, and why that op?</summary>

For each prompt it selects the log-probabilities of the $G$ generated answers, giving a `(num_prompts, group_size)` tensor aligned with the advantages. We need the log-prob of each of the $G$ generated answers (to form $\hat A \cdot \log\pi$), not the log-probs of all 10 *possible* answers in the answer space — `gather` picks exactly those entries by index. (Real model: there is no list of possible answers, so you compute log-probs only for the $G$ generated texts, summing their token log-probs.)

</details>

<details><summary>The default run starts near 0.156. Where does that number come from?</summary>

The policy starts uniform over 10 answers, so a sampled answer is correct with probability $\approx 1/10 = 0.1$. `0.156` is the measured fraction correct in the first step's groups — chance, plus sampling noise from the finite group. (Real model: the starting rate is whatever the pretrained or SFT model already gets right, not chance.)

</details>

<details><summary>You set the answer space to <code>range(5)</code> but ask it to solve <code>"6 + 3"</code>. What happens?</summary>

`6 + 3 = 9` is not in `range(5)`, so no reachable answer is ever verified correct. Every reward is 0, every group is unanimous (advantage 0), and the correct-rate stays flat. RLVR can only reinforce answers the policy can actually produce. (Real model: the same stall happens when a problem is so hard that none of the $G$ generated answers is ever correct.)

</details>

## Next

You've seen RL *directly* optimize a policy against a verifier. There is a simpler, often-cheaper cousin that uses the same verifier without a policy-gradient loop at all: generate many candidates, **keep only the ones the verifier accepts, and fine-tune on those** — rejection sampling and STaR-style bootstrapping. It also raises the question of *what* you reward: only the final answer (outcome), or each step of the chain (process)?

Continue to [16.3 · Rejection sampling & verifiers](lessons/module-16/lesson-03.md).
