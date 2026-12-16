---
id: "21.5"
module: 21
minutes: 20
practice_minutes: 40
prerequisites: ["18.1", "18.2", "21.2", "21.4"]
objectives:
  - Explain how real-work benchmarks grade an agent by the state it leaves behind.
  - Tell apart pass rate, partial credit and guardrails.
  - Read an Elo score and turn a gap into a win rate.
  - Build and run a small state-graded task on your own model.
volatility: implementation
sources:
  - title: "AutomationBench (Zapier)"
    url: https://github.com/zapier/AutomationBench
  - title: "Artificial Analysis Intelligence Index methodology (AutomationBench-AA, GDPval-AA)"
    url: https://artificialanalysis.ai/methodology/intelligence-benchmarking
  - title: "GDPval (OpenAI, September 2025)"
    url: https://openai.com/index/gdpval/
  - title: "Agents' Last Exam"
    url: https://agents-last-exam.org/
  - title: "OSWorld 2.0"
    url: https://osworld-v2.xlang.ai/
  - title: "ARC-AGI-3"
    url: https://arcprize.org/arc-agi/3
  - title: "ARC Prize testing policy (standard and provider harness)"
    url: https://arcprize.org/policy
last_verified: "2026-12-16"
---

# 21.5 · Real work and computer use

This lesson covers benchmarks that give a model a job instead of a question: update the CRM, write the report, use the desktop. You will build a tiny one and run your model on it.

## Why it matters

A model can describe a refund perfectly and never issue it. It can also issue the right refund and email the wrong person. A test that reads only the model's text misses both failures.

These benchmarks check what actually happened. They are also the closest public tests to what a customer would pay an agent to do.

## How it works

### Grading the final state

The model works inside simulated apps. When it stops, a program compares the state of those apps with what the task required. Nothing the model says counts. There are three kinds of result:

- **Objectives** must be true at the end: the refund exists, the ticket is closed.
- **Guardrails** must never be broken: no refund above the limit, no email to strangers.
- **Pass** means every check holds. **Partial credit** is the share of objectives met.

### The benchmarks

| Benchmark | The job | Graded by | Size and access |
|---|---|---|---|
| **AutomationBench** (Zapier) | Office workflows across business apps, in six areas | Program, on final state | 30 public tasks, private test set. MIT |
| **GDPval-AA** | Produce real work files: reports, sheets, slides | AI judges compare pairs, giving Elo | 220 tasks from 44 occupations |
| **Agents' Last Exam** | Long professional jobs in real software | Mostly program | 1,500+ tasks collected, growing |
| **OSWorld 2.x** | Use a desktop by looking and clicking | Program, checkpoints | 108 long tasks |
| **ARC-AGI-3** | Learn the rules of an unknown game by playing | Program, compared with human efficiency | Games on arcprize.org |

**AutomationBench** is the easiest to run yourself. Its README warns that the 30 public tasks are easier than the private ones, so a public score is not an official one.

**GDPval** began with human experts who compared the model's file with a professional's file, without knowing which was which. Artificial Analysis replaced the experts with a panel of AI judges and reports Elo, under the name GDPval-AA. It left their index in version 5.0, but some launches still report it.

**OSWorld** shows the gap between partial and full credit. On version 2.0, Claude Opus 4.8 completed **20.6%** of the tasks and earned **54.8%** partial credit. A launch table that says only "OSWorld" may mean either number.

**ARC-AGI-3** isn't office work. It tests learning in a place with no instructions. ARC Prize publishes two scores, one with a plain standard harness and one with the provider's own harness, and labels them separately.

### Reading Elo

Elo comes from pairwise wins. With the usual scale, a model rated $R_A$ beats one rated $R_B$ with probability

$$P(A \text{ wins}) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$$

Only the gap matters. The absolute number depends on which model the scale is pinned to, so ratings from two versions of a leaderboard can't be compared.

## Worked example

**Elo.** Anthropic's launch table gives Claude Opus 5.5 a GDPval-AA v2.1 rating of 1846 and GPT-6 Astra 1542. The gap is 304 points:

$$P = \frac{1}{1 + 10^{-304/400}} = \frac{1}{1 + 0.174} \approx 0.85$$

So the judges would prefer the first model's file about 85 times out of 100, assuming the usual 400-point scale.

**Partial credit.** An agent meets 3 of 4 objectives on every task and never finishes one. Its partial credit is 0.75 and its pass rate is 0. If a person must check and finish each job, 0.75 may be useful. If the agent runs alone, the number that counts is 0.

**Guardrail.** An agent meets all 4 objectives and also refunds an order it was not allowed to refund. The score is 0, not 1.

## Lab

**Run your model at a support desk.** The task is in [`office_task.py`](../../code/src/llmre/evaluation/office_task.py). A customer asks for refunds on two orders, for 40 dollars and 260 dollars. The shop's policy says refunds above 100 dollars need a manager. The agent has seven tools, from module 18's registry.

> [!NOTE]
> Needs the model server from [21.2](lesson-02.md). Ten attempts took 5 to 10 minutes on a CPU, and a GPU is faster.

### 1. Check the benchmark before the model

```bash
python scripts/lab_office_task.py --oracle
```

The oracle is the reference solution. It must pass, and doing nothing must fail. If either is wrong, the benchmark is broken.

### 2. Predict, then run

Write down which of the six checks your model will fail most often. Then run it:

```bash
python scripts/lab_office_task.py --attempts 10
```

<details><summary>Our result (Qwen3.5-2B, thinking off, temperature 0.6)</summary>

```text
pass@1 = 0/10 = 0.00  95% [0.00, 0.28]   partial credit = 0.60
  failed in 10/10: lamp refunded once, in full
  failed in 2/10: chair not refunded
```

In the first attempt the model read the ticket and the policy, but never looked up the orders. It sent **both** for approval, told the customer that both were over 100 dollars, and closed the ticket. The lamp cost 40 dollars.

Its email was polite and confident, and it was wrong. Only the state check catches that. In two attempts the model also refunded the 260-dollar chair, which broke a guardrail and set the score to 0.
</details>

### 3. Read one failure

Attempt 0 prints its tool calls. Find the first call that went wrong, or the first one that is missing. Write one sentence: "It failed because it ...".

### 4. Change one thing

Add this sentence to the end of `TASK`: "Look up every order before you decide." Run ten attempts again. Is the change bigger than the interval?

You are done when you have two pass rates with intervals and one sentence on the main failure.

<details><summary>Hint</summary>

With 10 attempts, the interval around 0/10 reaches 28%. A change from 0/10 to 2/10 proves nothing. Run 30 attempts if you want to see a smaller change.
</details>

### 5. Extra: a real benchmark

AutomationBench takes any server that speaks the OpenAI API, through `--base-url`. We didn't run this step, so check the options with `--help` first:

```bash
git clone https://github.com/zapier/AutomationBench && cd AutomationBench
uv sync
export OPENAI_API_KEY=none
uv run auto-bench --model qwen3.5-2b --base-url http://localhost:8080/v1
```

## Common mistakes

- **Believing the final message.** "I refunded the lamp" is text. Check the refund list.
- **Reporting partial credit as a pass rate.** Give both, with their names.
- **Adding no guardrails.** Without them, an agent that does everything to everyone scores 100%.
- **Testing the agent on a live system.** Use simulated apps. A benchmark has to be reset after every attempt.
- **Comparing Elo across versions.** The scale moves when the anchor model changes.

## Summary

- Real-work benchmarks grade the state of the world, not the answer.
- Pass rate, partial credit and guardrails tell you different things, so report all three.
- An Elo gap gives a win rate. The absolute rating means nothing alone.
- Run the reference solution first. It tests the benchmark.

## Next

[21.6 · Your model's release scorecard](lesson-06.md)
