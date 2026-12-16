---
id: "21.3"
module: 21
minutes: 25
practice_minutes: 50
prerequisites: ["13.2", "21.1", "21.2"]
objectives:
  - Describe GPQA Diamond, HLE, HLE-Diamond, IFBench and AA-Omniscience, and when each is useful.
  - Run GPQA Diamond on your own model.
  - Measure the error rates of an AI judge and correct a score for them.
  - Read a hallucination rate correctly.
volatility: implementation
sources:
  - title: "GPQA: A Graduate-Level Google-Proof Q&A Benchmark (arXiv 2311.12022)"
    url: https://arxiv.org/abs/2311.12022
  - title: "HLE-Diamond (CAIS and Scale AI, September 2026)"
    url: https://lastexam.ai/blog/hle-diamond
  - title: "HLE-Diamond dataset card"
    url: https://huggingface.co/datasets/cais/hle-diamond
  - title: "Generalizing Verifiable Instruction Following, IFBench (arXiv 2507.02833)"
    url: https://arxiv.org/abs/2507.02833
  - title: "AA-Omniscience"
    url: https://artificialanalysis.ai/evaluations/omniscience
  - title: "LiveCodeBench"
    url: https://livecodebench.github.io/
  - title: "Inspect Evals"
    url: https://ukgovernmentbeis.github.io/inspect_evals/
last_verified: "2026-12-16"
---

# 21.3 · Knowledge, reasoning and the AI judge

This lesson covers the question-and-answer benchmarks that are still reported: what each one asks, and how its answers are graded. You will run one on your chat model and then test the grader itself.

## Why it matters

These are the cheapest strong tests you can run. They need no tools and no containers, and one run gives a first picture of what a model knows.

The weak point is often the grading. When answers are free text, another model decides what is correct, and that model makes mistakes too. If you don't know its error rate, you don't know your score.

## How it works

### The benchmarks

| Benchmark | What it asks | Size | Graded by | Chance |
|---|---|---|---|---|
| **GPQA Diamond** | Graduate physics, chemistry and biology, 4 options | 198 | Letter match | 25% |
| **HLE** | Expert questions in many fields, some with images | 2,500 | AI judge | near 0 |
| **HLE-Diamond** | A cleaned subset of HLE | 1,000: 500 reasoning, 500 knowledge | AI judge | near 0 |
| **AA-Omniscience** | Facts, with credit for saying "I don't know" | 3,000 (v1.1) | AI judge | near 0 |
| **IFBench** | Follow exact instructions, such as word counts | 58 kinds of constraint | Program | near 0 |
| **LiveCodeBench** | Programming-contest problems, by release date | grows over time | Hidden tests | near 0 |

**GPQA Diamond** is close to its ceiling for frontier models. For a small model it is still the best first test: short, cheap and graded without a judge. In the paper, PhD-level experts scored 65% in their own field, and skilled non-experts with web access scored 34%. Those numbers come from the larger GPQA set, not from Diamond.

**HLE** was built because other exams had become too easy. In September 2026 its authors released **HLE-Diamond** after a year of cleaning the questions. Scores on the two can't be compared. Claude Opus 5.5 has 67.7% on HLE with tools in its launch table, and 54.6% without tools and 73.9% with tools on HLE-Diamond.

**IFBench** matters for small models, because a model that can't follow a format fails every later benchmark for the wrong reason. A program checks each constraint, so there is no judge.

**LiveCodeBench** labels each problem with its release date. Test only on problems published *after* your model's training data ends, and contamination is ruled out by the calendar.

> [!CAUTION]
> The GPQA and HLE authors ask you not to post their questions online, because posted questions end up in training data. Keep your logs private, and write your own examples in reports.

### Knowing versus guessing

AA-Omniscience separates two kinds of failure. It defines:

$$\text{hallucination rate} = \frac{\text{incorrect}}{\text{incorrect} + \text{partial} + \text{not attempted}}$$

This is **not** the share of all answers that are wrong. It asks: when the model did not know, how often did it answer anyway? Its main score rewards right answers, subtracts for wrong ones, and gives zero for refusing.

### When the grader is a model

An AI judge gets the question, the reference answer and the response, and says "correct" or "wrong". Two numbers describe it:

- **Sensitivity**: the share of right answers that it accepts.
- **Specificity**: the share of wrong answers that it rejects.

If the true score is $p$, the judge reports

$$\text{observed} = \text{sens} \cdot p + (1 - \text{spec})(1 - p)$$

Solve for $p$ to correct a score:

$$p = \frac{\text{observed} + \text{spec} - 1}{\text{sens} + \text{spec} - 1}$$

To measure both, you need some answers with a known truth: grade 50 to 100 by hand, or use a benchmark where the truth is a letter. The lab does the second.

The judge is also part of the version. If the judge model changes, the scores change. HLE's original judge was a fixed OpenAI model, while Artificial Analysis uses another one for HLE-Diamond, so those two runs are not the same test.

## Worked example

**Judge.** A judge has sensitivity 0.95 and specificity 0.80. It reports a score of 34%. What is the true score?

$$p = \frac{0.34 + 0.80 - 1}{0.95 + 0.80 - 1} = \frac{0.14}{0.75} \approx 0.19$$

The model is right 19% of the time, not 34%. A weak model gives many wrong answers, so even a judge that rarely accepts one adds a lot of false credit.

**Hallucination.** Two models answer 100 questions.

| | Correct | Incorrect | Not attempted | Hallucination rate | Correct − incorrect |
|---|---|---|---|---|---|
| Model A | 40 | 50 | 10 | 50 / 60 = 83% | −10 |
| Model B | 35 | 15 | 50 | 15 / 65 = 23% | +20 |

A has the higher accuracy. B is the one you would trust with facts.

## Lab

> [!NOTE]
> Needs the server from [21.2](lesson-02.md). We used Inspect 0.3.297 and Inspect Evals 0.30.0, checked on 2026-12-16. Run everything from the `code` folder on the same machine. The results shown come from a CPU run of the same 4-bit model, where step 2 took 50 minutes. A GPU is many times faster.

### 1. Run GPQA Diamond, letters only

Inspect is an open evaluation tool from the UK AI Security Institute. It downloads the questions by itself.

```bash
export LOCAL_BASE_URL=http://localhost:8080/v1 LOCAL_API_KEY=none
inspect eval inspect_evals/gpqa_diamond -T cot=false --model openai-api/local/qwen3.5-2b \
  --epochs 1 --temperature 0 --max-tokens 50 --max-connections 4
```

To test another model, change the part after `openai-api/local/`, and serve that model as in 21.2.

Write down your guess before you look.

<details><summary>Our result</summary>

**43 of 198 = 21.7%**, with a 95% interval of 16.5% to 28.0%. Guessing gives 25%, so this run doesn't show any knowledge.

But look inside the log with `inspect view`. In 52 answers the model ignored "answer with a letter only", started explaining, and hit the 50-token limit before it gave a letter. Each of those counts as wrong. Part of this score measures instruction following, not science.
</details>

### 2. Let the model reason first

```bash
inspect eval inspect_evals/gpqa_diamond --model openai-api/local/qwen3.5-2b \
  --limit 40 --epochs 1 --temperature 0 --max-tokens 1500 --max-connections 4
```

<details><summary>Our result</summary>

**7 of 40 = 17.5%**, which is even lower. 28 of the 40 answers were cut off at 1,500 tokens, before the final letter. Of the 12 that finished, 7 were right.

You can't report 7 of 12 either. The questions it finished first are probably the easier ones. The honest conclusion is that the token limit is too low for this setup, so the run doesn't measure the model. Raise the limit and run it again.
</details>

### 3. Test the judge

Now pretend the letters don't exist. The script gives each question, the reference answer and your model's response to a judge, and compares its verdicts with the truth:

```bash
python scripts/lab_judge.py logs/<your-step-2-run>.eval
```

The judge is the same 2B model, so expect it to be poor.

<details><summary>Our result</summary>

```text
answers graded: 40 (judge gave no verdict on 0)
  true_score   0.175
  judge_score  0.825
  agreement    0.350
  sensitivity  1.000
  specificity  0.212
  corrected    0.175
```

The judge turned 17.5% into **82.5%**. It accepted every right answer and also 26 of the 33 wrong ones, many of which never reached a final answer.

The corrected score matches the truth exactly only because we measured the judge on these same 40 answers. In real use you measure it on one set and correct another, and the result has its own error.
</details>

### 4. Decide

Write two sentences: would you publish a score graded by this judge, and what would you need first?

You are done when you have a GPQA score with its interval, and the sensitivity and specificity of your judge.

### 5. Extra: check instruction following

IFBench has its own small program. Create the responses with your server, one JSON line per prompt, and grade them without a judge. We didn't run this step:

```bash
git clone https://github.com/allenai/IFBench && cd IFBench && uv sync
uv run python -m run_eval --input_data=IFBench_test.jsonl \
  --input_response_data=<your-responses>.jsonl --output_dir=eval
```

## Common mistakes

- **Counting a cut-off answer as a wrong belief.** If the model hits the token limit, it never answered. Report how many did.
- **Letting a model grade itself without a check.** Measure the judge first, always.
- **Correcting a score with error rates from another task.** Sensitivity and specificity change with the questions and with the model being graded.
- **Reading hallucination rate as "share of wrong answers".** The right answers are not in its denominator.

## Summary

- GPQA Diamond is saturated at the top and still useful for small models.
- HLE-Diamond has replaced HLE in the main independent index. The two scores don't mix.
- A judge has a sensitivity and a specificity. Measure both before you trust its score.
- A model that says "I don't know" can be better than one with higher accuracy.

## Next

[21.4 · Coding agents](lesson-04.md)
