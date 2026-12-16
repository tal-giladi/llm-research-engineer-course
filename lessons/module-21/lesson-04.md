---
id: "21.4"
module: 21
minutes: 20
practice_minutes: 45
prerequisites: ["19.1", "21.2", "21.3"]
objectives:
  - Describe Terminal-Bench, DeepSWE and FrontierCode, and how each one grades a solution.
  - Explain why SWE-bench Verified and the first SWE-bench Pro lost trust.
  - Check a benchmark task with its reference solution before testing a model.
  - Run your own model on one real Terminal-Bench task.
volatility: implementation
sources:
  - title: "Terminal-Bench repository"
    url: https://github.com/harbor-framework/terminal-bench
  - title: "Harbor documentation: quick start"
    url: https://docs.harborframework.com/getting-started/quick-start
  - title: "DeepSWE (Datacurve)"
    url: https://github.com/datacurve-ai/deep-swe
  - title: "Introducing FrontierCode (Cognition, June 2026)"
    url: https://cognition.com/blog/frontier-code
  - title: "Why we no longer evaluate SWE-bench Verified (OpenAI)"
    url: https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
  - title: "Separating signal from noise in coding evaluations (OpenAI)"
    url: https://openai.com/index/separating-signal-from-noise-coding-evaluations/
  - title: "SWE-bench Pro review (Epoch AI)"
    url: https://epoch.ai/benchmarks/swe-bench-pro/review
last_verified: "2026-12-16"
---

# 21.4 · Coding agents

Coding benchmarks give the model a computer, a repository or a terminal, and hours to work. This lesson covers the ones labs report today and the two that lost trust, and then you run a real task.

## Why it matters

Coding is the most reported skill in current launches, and the one where benchmarks have failed most often. You need to know both how to run these tests and how to doubt them.

Even a bad result is useful. Reading one failed attempt tells you more about your model than a hundred multiple-choice answers.

## How it works

### The shape of every agent benchmark

You built the loop in [19.1](../module-19/lesson-01.md). A benchmark wraps it in four parts:

1. **Environment**: a container with files, programs and a clean start for every attempt.
2. **Instruction**: what to achieve, in plain words.
3. **Agent**: the harness that turns model replies into commands.
4. **Verifier**: tests the agent can't see, run after it stops.

The result is 1 only if all the tests pass. Fixing four bugs out of five scores 0.

### The benchmarks

| Benchmark | Task | Size | What passes | Licence |
|---|---|---|---|---|
| **Terminal-Bench 4.x** | Long technical jobs: debug, build, recover, optimise | 66 | All of the task's tests | Apache 2.0 |
| **DeepSWE v1.1** | Code changes in five languages | 113 | Hidden tests, in a clean container | Apache 2.0 |
| **FrontierCode** | Pull requests to known open-source projects | 150 in version 1 | Tests plus a reviewer's rubric | Private |

**Terminal-Bench** is the one to start with: public, versioned and runnable with one tool, Harbor. Its tasks are hard. The agent may work for 8 hours on each. Version 4.1 kept the tasks of 4.0 and changed the verifiers, to make them harder to trick.

**DeepSWE** uses the same task format as Terminal-Bench. The official scores all come from one simple harness, mini-swe-agent, so they compare models instead of harnesses. DeepSeek ran its V4.1-Flash model in eight harnesses, and the score moved between **65.5 and 74.2**.

**FrontierCode** asks a different question: would the maintainer merge this? Its rubric has *blockers*. Break one, and the score is 0 even when the tests pass.

### Two warnings from SWE-bench

**SWE-bench Verified was contaminated.** Its tasks are real GitHub issues with public fixes, and models had read those fixes in training. OpenAI stopped reporting it in February 2026.

**SWE-bench Pro was partly broken.** In July 2026 OpenAI reviewed its 731 public tasks and estimated that about 30% were faulty:

- tests that reject correct solutions because they demand one exact form;
- instructions that leave out something the tests require;
- tests so loose that wrong solutions pass;
- instructions that point in the wrong direction.

A second version of Pro came out in September 2026, so always check which one a score uses.

### Reward hacking

An agent with a terminal can pass tests without doing the job: by editing the tests, reading a leaked answer, or hard-coding the expected output. That is why current benchmarks run the verifier in a separate container, and why you should read the log of every *pass*, not only the failures.

## Worked example

How many tasks do you need to see a difference? Two models score 50% and 58% on 66 tasks, with one attempt each. The standard error of one score is about

$$\sqrt{0.5 \cdot 0.5 / 66} \approx 0.062$$

For the difference of two separate runs it is $\sqrt 2 \cdot 0.062 \approx 0.087$. The gap of 0.08 is smaller than one standard error, so it proves nothing. That is why official boards run 3 to 5 attempts per task, and why both models must run the same tasks (21.6).

Cost works against you. One outside estimate puts a full pass over the 66 tasks at about **865 dollars** for a frontier model, so five attempts cost over 4,000 dollars. Your own model costs only the GPU rent. Run a few tasks and call the result a *subset*.

## Lab

> [!NOTE]
> Needs Docker, about 10 GB of free disk and the model server from [21.2](lesson-02.md). Checked on 2026-12-16 with Harbor 0.28.0.

### 1. Install Harbor and check one task with its reference solution

```bash
uv tool install harbor==0.28.0
harbor run -d terminal-bench/terminal-bench -i '*session-window-debug' -a oracle -y
```

`-i` picks one task. The `oracle` agent runs the reference solution instead of a model. If the oracle fails, fix the machine first. No model score from it would mean anything.

<details><summary>Our output</summary>

The job took 1 minute 17 seconds, with the download included. Result: 1 trial, 0 exceptions, mean **1.000**.
</details>

### 2. Run your model on the same task

```bash
export OPENAI_API_KEY=none
harbor run -d terminal-bench/terminal-bench -i '*session-window-debug' \
  -a terminus-2 -m openai/qwen3.5-2b \
  --ak api_base=http://localhost:8080/v1 --ak max_turns=15 \
  --ak 'model_info={"max_input_tokens":16000,"max_output_tokens":2048,"input_cost_per_token":0,"output_cost_per_token":0}' \
  -y
```

`terminus-2` is a simple agent that types into a terminal. `max_turns=15` stops a small model from looping for hours. It's a limit the official board doesn't have, so it goes into your report.

Write down your prediction first. Then look at the result and the log:

```bash
harbor view jobs
```

<details><summary>Our result</summary>

With `max_turns=5`, on a rented CPU machine, the attempt took about 4 minutes. Result: 1 trial, 0 exceptions, mean **0.000**.

A 0 is the expected result for a 2B model, because these tasks defeat most large models too. "0 exceptions" matters: the agent ran and failed the tests, and the setup didn't crash. Now the log is the interesting part.
</details>

### 3. Name the failure

Read the attempt from the top and stop at the first bad decision. Put it in one of these groups:

- it misunderstood the task;
- it didn't look at the files it needed;
- it knew what to do and wrote a wrong command or wrong code;
- it repeated itself;
- it stopped too early, or ran out of turns.

You are done when you have an oracle score of 1.0, a model score, and one named failure with the step where it happened.

<details><summary>Hint</summary>

The folder `jobs/<date>/<task>/agent` holds every step. `verifier` holds the output of the hidden tests.
</details>

## Common mistakes

- **Skipping the oracle.** A broken container looks exactly like a weak model.
- **Comparing scores from different agents.** 65.5 and 74.2 were the same model.
- **Reporting three easy tasks as "Terminal-Bench".** Write "3 of 66 tasks", and which ones.
- **Reading only the failures.** A pass may be a trick. Read those too.
- **Letting an agent run outside a container.** It executes commands. Give it nothing you care about.

## Summary

- An agent benchmark is an environment, an instruction, an agent and a hidden verifier.
- Terminal-Bench 4.x is public and runs on one rented machine. DeepSWE uses the same format.
- SWE-bench Verified leaked into training data, and about 30% of the first SWE-bench Pro was broken.
- Run the reference solution first, then the model, then read the log.

## Next

[21.5 · Real work and computer use](lesson-05.md)
