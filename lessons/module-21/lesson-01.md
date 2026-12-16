---
id: "21.1"
module: 21
minutes: 20
practice_minutes: 30
prerequisites: ["13.2", "13.3"]
objectives:
  - Name the benchmarks that current model launches report, and what each one tests.
  - Tell a live benchmark from a saturated, contaminated or broken one.
  - Read the footnotes of a launch table and decide whether two scores can be compared.
  - Choose a benchmark set that fits your own model.
volatility: implementation
sources:
  - title: "Introducing Claude Opus 5.5 (Anthropic, 22 September 2026)"
    url: https://www.anthropic.com/news/claude-opus-5-5
  - title: "GPT-6 Astra (OpenAI, September 2026)"
    url: https://openai.com/index/gpt-6-astra/
  - title: "Gemini 4 Argon (Google, 30 September 2026)"
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-argon/
  - title: "Qwen3.8-27B model card"
    url: https://huggingface.co/Qwen/Qwen3.8-27B
  - title: "DeepSeek-V4.1-Flash model card"
    url: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
  - title: "Artificial Analysis Intelligence Index methodology"
    url: https://artificialanalysis.ai/methodology/intelligence-benchmarking
  - title: "Why we no longer evaluate SWE-bench Verified (OpenAI, February 2026)"
    url: https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
  - title: "Separating signal from noise in coding evaluations (OpenAI, July 2026)"
    url: https://openai.com/index/separating-signal-from-noise-coding-evaluations/
  - title: "ARC Prize: GPT-6 Astra results"
    url: https://arcprize.org/results/openai-gpt-6-astra
last_verified: "2026-12-16"
---

# 21.1 · What labs report at launch

Your model is finished. This module is about the exam it sits before release: which public benchmarks labs still report, what those scores mean, and how to run them on your own model.

Nothing here trains the model. The basics of scoring (perplexity, log-likelihood, contamination, pass@k) were covered in [module 13](../module-13/lesson-01.md), and this module uses them without repeating them.

## Why it matters

A launch table is a claim: "our model is better at this." To make such a claim about your model, or to check someone else's, you need to know three things about every number: what the test asks, whether the test still works, and how it was run.

Tests wear out. MMLU was the headline number of 2023, and none of the five launches below put it in their main results. A score on a worn-out test is easy to produce and tells the reader almost nothing.

## How it works

### What five recent launches reported

This table compares Claude Opus 5.5, GPT-6 Astra, Gemini 4 Argon, Qwen3.8-27B and DeepSeek-V4.1-Flash. The last column says whether the benchmark is in version 5.0.2 of the Artificial Analysis Intelligence Index, an independent index that runs the tests itself.

| Benchmark | What the model must do | Launches | In the index |
|---|---|---|---|
| Terminal-Bench 4.x | Finish long technical jobs in a command line | 3 of 5 | yes (4.1) |
| DeepSWE v1.1 | Change real code so that hidden tests pass | 4 of 5 | no |
| AutomationBench | Complete office workflows across business apps | 4 of 5 | yes |
| Humanity's Last Exam (HLE) | Answer expert questions from many fields | 4 of 5 | replaced by HLE-Diamond |
| Agents' Last Exam | Finish professional computer work | 3 of 5 | no |
| OSWorld | Operate a desktop through the screen | 3 of 5, three versions | no |
| GPQA Diamond | Answer graduate science questions | 3 of 5 | removed in v4.2 |
| FrontierCode | Write a change a maintainer would merge | 2 of 5 | yes |
| Terminal-Bench-Science | Run scientific work in a command line | 2 of 5 | yes |
| SWE-bench Pro | Fix a real GitHub issue | 1 of 5 | no |

Gemini's table was published as an image, so only the benchmarks named in its text are counted.

Two things stand out. Most of the list is **agent work**: the model gets tools, a computer and hours, and is graded on what it leaves behind. And the few question-and-answer exams that survive are the hardest ones.

### Four states a benchmark can be in

| State | Meaning | Examples |
|---|---|---|
| **Live** | Good models still fail many tasks, and the tasks are sound | Terminal-Bench 4.x, AutomationBench, HLE-Diamond |
| **Saturated** | Top models score near the ceiling, so it no longer separates them | GPQA Diamond (93% to 96% in OpenAI's table), MMLU |
| **Contaminated** | The answers are in the training data | SWE-bench Verified |
| **Broken** | Many tasks reject right answers or accept wrong ones | SWE-bench Pro, first version |

Saturated is relative to your model. GPQA Diamond says little about a frontier model, but for a small model that scores 35% it is still a good test.

The SWE-bench story shows why the state matters. In February 2026 OpenAI stopped reporting SWE-bench Verified, because models had seen its fixes in training, and recommended SWE-bench Pro. In July it audited Pro, estimated that about 30% of the tasks were broken, and withdrew the recommendation. Qwen's card still reports Pro, with a footnote saying the faulty tasks were corrected first.

### The footnotes decide what the score means

The same model on the same benchmark can get very different scores. Four settings cause most of the difference.

**Harness.** The harness is the program around the model: it supplies the tools, manages the context and decides when to stop. On ARC-AGI-3, GPT-6 Astra scored **99.9%** with OpenAI's own harness and **62.7%** with the standard one. The weights were the same.

**Effort.** Reasoning models have a setting for how long they may think. OpenAI's page says its scores are the maximum at any effort. Anthropic's table uses maximum effort unless a footnote says otherwise.

**Version and subset.** Three launches report "OSWorld". One ran 2.1, one ran 2.0 on the offline subset, and one ran OSWorld-Verified. Those are three different exams.

**Tools.** HLE with web search is a different test from HLE without it. DeepSeek reports both: 36.8% without tools and 63.9% with them.

> [!IMPORTANT]
> Compare two scores only when the benchmark version, subset, harness, tools and effort all match, or when the same independent party ran both.

### Which benchmarks fit your model

Start from what the model can do, not from what is famous.

| Your model | Run | Skip |
|---|---|---|
| A base model that only continues text | HellaSwag, ARC, MMLU-Pro, GSM8K (21.2) | Everything that needs instructions or tools |
| A small chat model | GPQA Diamond, IFBench, LiveCodeBench (21.3) | HLE: a score near zero separates nothing |
| A model that calls tools | AutomationBench, Terminal-Bench (21.4, 21.5) | Computer-use tests, unless it can see a screen |

Images, safety and cyber security have their own benchmarks, such as MMMU-Pro, Gray Swan's prompt-injection test and CyberGym. This module leaves them out because your model reads only text.

## Worked example

Suppose you read: "Model A scores 66.4% on Terminal-Bench 4.0, and model B scores 57.9%, so A is better at terminal work." These are the real numbers for Claude Opus 5.5 and GPT-6 Astra in Anthropic's table. Check them one setting at a time.

| Setting | A (Opus 5.5) | B (GPT-6 Astra) | Same? |
|---|---|---|---|
| Version | 4.0 | 4.0 | yes |
| Effort | xhigh | high | no |
| Who ran it | Anthropic | OpenAI, as reported | no |
| Error | ±2.6 points (standard error) | not given in the table | unknown |

The gap is $66.4 - 57.9 = 8.5$ points. If B has a similar standard error, the error of the difference is $\sqrt{2.6^2 + 2.6^2} \approx 3.7$ points, and the gap is $8.5 / 3.7 \approx 2.3$ of those. That is more than luck would usually give.

So the gap is probably real, but it belongs to *model plus harness plus effort*, not to the model alone. A careful sentence is: "In the vendors' own setups, Opus 5.5 scored 8.5 points higher."

## Lab

**Audit a launch table.** About 30 minutes, with a browser and no model.

1. Open the [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B) and find the results table and its footnotes.
2. Pick three benchmarks from it. For each, write down the version, harness, effort or temperature, number of attempts, and who graded it.
3. Give each benchmark one of the four states above, with a reason.
4. Choose one score that you could *not* compare with another lab's score, and name the setting that differs.
5. Write down three benchmarks you would run on your own model and one you would skip.

You are done when every row has a source or the words "not stated". Expect several "not stated": noticing them is the point.

<details><summary>Hint</summary>

Look at the SWE-bench Pro and HLE footnotes first. One changes the tasks, and the other names the model that did the grading.
</details>

<details><summary>Example answer for one row</summary>

SWE-bench Pro, 61.7. Harness: Claude Code, temperature 1.0, 256K context. Tasks: the faulty ones were corrected by Qwen. State: the original is broken, and this is a private repair of it. Not comparable with any score on the original 731 public tasks.
</details>

## Common mistakes

- **Copying the numbers without the footnotes.** The footnote is part of the score.
- **Mixing versions.** Terminal-Bench 2.1 and 4.0 share a name. DeepSeek-V4.1-Flash scores 90.6 on the first and 31.2 on the second.
- **Reading "state of the art" as "better for me".** If no benchmark resembles your use, the table doesn't answer your question.
- **Trusting a benchmark because everyone reports it.** Everyone reported SWE-bench Verified.

## Summary

- Launches now report mostly agent benchmarks, plus a few very hard exams.
- A benchmark is live, saturated, contaminated or broken, and the state changes over time.
- Harness, effort, version and tools can move a score more than a new model does.
- Pick tests your model can partly pass. Scores near 0% or 100% separate nothing.

## Next

[21.2 · Plug your model into the standard tools](lesson-02.md)
