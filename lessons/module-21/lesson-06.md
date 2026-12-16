---
id: "21.6"
module: 21
minutes: 25
practice_minutes: 45
prerequisites: ["19.2", "21.2", "21.3", "21.4", "21.5"]
objectives:
  - Put an error bar on a benchmark score, with one attempt per task or several.
  - Decide whether one model beats another on the same tasks.
  - List the settings that must be printed next to every score.
  - Produce a one-page scorecard for your own model.
volatility: concept
sources:
  - title: "Adding Error Bars to Evals (arXiv 2411.00640)"
    url: https://arxiv.org/abs/2411.00640
  - title: "Artificial Analysis Intelligence Index methodology"
    url: https://artificialanalysis.ai/methodology/intelligence-benchmarking
  - title: "Introducing Claude Opus 5.5 (effort and error footnotes)"
    url: https://www.anthropic.com/news/claude-opus-5-5
  - title: "ARC Prize: GPT-6 Astra results (cost per run)"
    url: https://arcprize.org/results/openai-gpt-6-astra
last_verified: "2026-12-16"
---

# 21.6 · Your model's release scorecard

The last step before a release is one page that states what your model scored, how sure you are, and how every number was made. This lesson builds that page from the runs you did in this module.

## Why it matters

A score without an error bar invites false conclusions. On a 66-task benchmark, a few lucky attempts can look like a better model.

A score without its settings can't be repeated, not even by you three months later.

## How it works

### Error bar for one attempt per task

If each of $n$ tasks was tried once and $k$ passed, use the **Wilson interval**. With $\hat p = k/n$ and $z = 1.96$ for 95%:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

The simpler $\hat p \pm z\sqrt{\hat p(1-\hat p)/n}$ fails at the edges. For 0 out of 10 it says the error is zero. Wilson says the true rate could be as high as 28%.

### Error bar for several attempts per task

Agent benchmarks run each task 3 to 5 times. Attempts at the same task are related, so 66 tasks × 5 attempts is **not** 330 independent questions. Two different error bars answer two different questions:

- **Would a similar set of new tasks give this score?** Average inside each task, then use the spread *between tasks*.
- **Would the same tasks give this score again?** Use only the spread *inside* each task.

With $p_i$ the mean of task $i$, over $n$ tasks with $m$ attempts each:

$$SE_{\text{new tasks}} = \frac{\text{std}(p_1, \dots, p_n)}{\sqrt n} \qquad SE_{\text{rerun}} = \frac{1}{n}\sqrt{\sum_{i=1}^{n} \frac{p_i(1-p_i)}{m-1}}$$

The second one is usually smaller. More attempts shrink it, but they never replace more tasks. Say which one you print.

### Comparing two models

Run both on the **same tasks** and subtract task by task. Both models find the hard tasks hard, so task difficulty cancels, and you can detect smaller gaps. If the mean difference is more than about 2 standard errors from zero, it is probably real.

### What must be printed with the score

| Setting | Why |
|---|---|
| Benchmark version and subset | 2.1 and 4.0 are different exams |
| Tasks run, and tasks in total | A subset isn't a leaderboard score |
| Attempts per task | Best of 5 isn't the same as the mean of 5 |
| Harness and its version | It can move a score by tens of points |
| Effort, temperature, token and turn limits | Less thinking, lower score |
| Grader, and the judge's name | Judges make mistakes (21.3) |
| Chance level | 26% sounds better than "guessing" |
| Cost | Others need to know what the score costs |

Cost is not a detail. ARC Prize lists 26,098 dollars for the standard-harness run of GPT-6 Astra on ARC-AGI-3. Plan the subset and the number of attempts before you start.

### Decide before you look

Choose the benchmarks, the subset and the settings **before** the first run. If you try five prompts and report the best one, you have tuned on the test. Write down everything you ran, including what looked bad.

## Worked example

**One attempt.** Your model answers 12 of 40 questions. Then $\hat p = 0.30$, and the Wilson interval is **18.1% to 45.4%**. If guessing scores 25%, you have not shown that the model beats guessing.

**Five attempts on four tasks.** The passes are 5/5, 3/5, 0/5 and 2/5.

- Task means: 1.0, 0.6, 0.0, 0.4. Score: $2.0 / 4 = 0.50$.
- New tasks: the standard deviation of the four means is 0.416, so $SE = 0.416 / \sqrt 4 = 0.208$.
- Rerun: $p_i(1-p_i)/4$ is 0, 0.06, 0 and 0.06, which add up to 0.12, so $SE = \sqrt{0.12}/4 = 0.087$.

The wrong way treats this as 20 independent questions: $\sqrt{0.5 \cdot 0.5 / 20} = 0.112$. That is about half of the honest 0.208.

**Two models.** Model A passes 2 of 4 tasks: 0, 0, 1, 1. Model B passes the same two and one more: 1, 0, 1, 1. The differences are 1, 0, 0, 0, with mean 0.25 and standard error 0.25. That is 1 standard error, so there is no evidence yet that B is better.

## Lab

**Build the scorecard.** This is the practical piece that closes the module.

> [!NOTE]
> You need the results from 21.2 to 21.5. The scorecard command itself takes seconds.

### 1. Check the statistics yourself

```python
from llmre.evaluation.scorecard import wilson_interval, repeated_score, rerun_error

wilson_interval(12, 40)                     # (0.181, 0.454)
trials = [[1]*5, [1,1,1,0,0], [0]*5, [1,1,0,0,0]]
repeated_score(trials)                      # (0.5, 0.208)
rerun_error(trials)                         # 0.087
```

### 2. Make the two scorecards

```bash
python scripts/scorecard.py --model capstone --base
python scripts/scorecard.py --model qwen3.5-2b --office \
  --gpqa logs/<your-run>.eval --harbor jobs/<your-job>
```

Leave out any flag whose run you skipped. Each command writes `code/reports/scorecard_<model>.md`.

<details><summary>Our chat-model scorecard</summary>

| Benchmark | Score | 95% interval | Tasks run | Attempts | Chance | Verdict |
|---|---|---|---|---|---|---|
| GPQA Diamond | 21.7% | 16.5% to 28.0% | 198 of 198 | 1 | 25.0% | not distinguishable from chance |
| Office task course | 0.0% | 0.0% to 27.8% | 1 of 1 | 10 | none | full run |

**How each number was produced**

| Benchmark | Harness | Settings | Grader | Note |
|---|---|---|---|---|
| GPQA | Inspect 0.3.297 | letter only, temperature 0.0, max 50 tokens | letter match | 52 answers cut off at the token limit |
| Office task | llmre office_task | temperature 0.6, 15 turns | final state | partial credit 0.60; one task, so this covers only luck between attempts |
</details>

### 3. Write the summary

Under the table, write three sentences: what the model can do, what it can't do, and what you didn't measure. Every claim must point to a row.

<details><summary>Example</summary>

Qwen3.5-2B (4-bit, thinking off) can't be told apart from guessing on GPQA Diamond when it must answer at once, and 52 of its 198 answers gave no letter in time. It handled most steps of a simple support task (partial credit 0.60) but never finished it correctly in 10 attempts. We didn't measure coding agents, instruction following, or the model with thinking turned on, which would probably score higher.
</details>

### 4. Try to break your own claim

Give the page to someone, or read it again tomorrow, and ask of each number: could it be chance, a subset effect, a harness effect or a judge error? Add a note wherever the answer is "maybe".

You are done when a stranger could rerun every row from the page alone.

## Common mistakes

- **Counting attempts as tasks.** It makes the error bar too small.
- **Reporting the best attempt.** "Passed at least once in 5" is pass@5. Call it that.
- **Comparing overlapping intervals by eye.** When the tasks are the same, use the paired difference.
- **Hiding failed runs.** A timeout or a crash counts as a fail, unless the harness was at fault, and then you say so.
- **Averaging different benchmarks into one number.** The weights decide the result. If you must, print the weights.

## Summary

- Use Wilson for one attempt per task, and the spread between tasks for several.
- Compare two models on the same tasks, with paired differences.
- Version, harness, effort, grader and chance level are part of the score.
- Fix the plan before the first run, and report everything you ran.

## Next

Take the [module 21 quiz](../../assessments/module-21-quiz.md). Then, for hands-on practice with large clusters, continue to [22.1 · Practice: collectives](../module-22/lesson-01.md).
