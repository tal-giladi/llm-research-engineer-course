# Plan: new module 21, "Final evaluation: the benchmarks that still matter"

Status: **waiting for Tal's OK**. Nothing has been moved or written yet. Researched 2026-12-16.

## The result

- 20 · Capstone (stays)
- **21 · Final evaluation: the benchmarks that still matter (new, 6 lessons and a module quiz)**
- 22 · Parallelism at scale: simulations (today's module 21, same content, renumbered)

The module starts from a finished model. It has no training, fine-tuning or RL. Perplexity,
log-likelihood scoring, contamination and pass@k were taught in module 13, so lessons link there
instead of repeating them.

## Decision for you: which model gets evaluated

The capstone model has 126,080 parameters and reads 32 tokens at a time. Most benchmark questions
don't fit in it, and it can't hold a conversation or use tools, so its scores would be at or near chance.

**Recommended: use both.**
- **Your capstone model** goes through the real tools in 21.2, so you learn to connect your own
  model to a standard benchmark and recognise a chance-level score.
- **A small open chat model** runs the same code in 21.3 to 21.6, where a model must answer, code
  or use tools. Any later model of yours replaces it by changing one setting.

The alternative is the capstone model only. Then 21.3 to 21.6 become mostly reading.

## Lessons

| # | Lesson | What you do |
|---|---|---|
| 21.1 | **What labs report at launch**: which benchmarks are alive, saturated or broken, and how to read a launch table and its footnotes | Audit a real launch table and pick the benchmarks that suit your model |
| 21.2 | **Plug your model into the standard tools**: the lm-eval adapter, a local API server, and the base-model set (HellaSwag, MMLU-Pro, GSM8K) | Run your capstone model on a real benchmark and compare it with chance |
| 21.3 | **Knowledge and reasoning**: GPQA Diamond, HLE and HLE-Diamond, IFBench, AA-Omniscience; exact match versus an AI judge | Run a GPQA subset, then grade the same answers two ways and compare |
| 21.4 | **Coding agents**: Terminal-Bench, DeepSWE, FrontierCode; why SWE-bench Verified and Pro lost trust | Check one task with its reference solution, then run your model on it |
| 21.5 | **Real work and computer use**: AutomationBench, GDPval-AA, Agents' Last Exam, OSWorld, ARC-AGI-3 | Build and grade a tiny office task by its final state, as AutomationBench does |
| 21.6 | **Your model's release scorecard**: repeats, error bars, harness, effort, cost, and fair comparison | Produce a one-page scorecard for your model with one command |

Each benchmark gets the same short card: what it tests, one example written by us, how it is graded,
size and current version, who reports it, known problems, cost to run, and the command.
Each lesson has a 3-5 question quiz. The module quiz has 8-10 questions.

## Which benchmarks, and why

I compared the launch results of Claude Opus 5.5, Gemini 4 Argon, GPT-6 Astra, Qwen3.8-27B and
DeepSeek-V4.1-Flash, plus the Artificial Analysis Intelligence Index v5.0.2.

| Benchmark | Launches reporting it (of 5) | In the index | Treatment |
|---|---|---|---|
| Humanity's Last Exam | 4 | replaced by HLE-Diamond | full |
| DeepSWE v1.1 | 4 | no | full |
| Terminal-Bench 4.x | 3, and 2.1 in 2 | yes (4.1) | full, run it |
| AutomationBench | 3 | yes | full |
| Agents' Last Exam | 3 | no | full |
| OSWorld | 3, each on a different version | no | full, as a lesson in version mismatch |
| GPQA Diamond | 3 | removed | full, run it; near its ceiling |
| FrontierCode | 2, different variants | yes | short |
| Terminal-Bench-Science | 2 | yes | short |
| GDPval-AA | 1 | removed | short |
| ARC-AGI-3 | 1 | no | short: 99.9% or 62.7% depending on the harness |
| IFBench, LiveCodeBench | 1 (Qwen) | removed | short; still practical for small models |
| MMLU-Pro, HellaSwag, GSM8K | base-model table only (DeepSeek) | removed or never in | 21.2 only |
| SWE-bench Verified and Pro | Pro in 1 | no | warning: contamination, and about 30% broken tasks |
| MMLU, HumanEval, AIME | none, except HumanEval for base models | removed or never in | one line each: why they retired |

Vision, safety and cyber benchmarks get a pointer in 21.1 only, because your model is text-only.

## Code added

- `code/src/llmre/evaluation/lm_eval_adapter.py`: connects the course GPT to lm-evaluation-harness.
- `code/src/llmre/evaluation/scorecard.py` and `code/scripts/scorecard.py`: repeats, error bars, report.
- `capstone.py --save`: the capstone currently throws its weights away, so there is nothing to evaluate.
- Tests for all three. Benchmark tools are an optional install, so the base setup stays light.

I found no NVIDIA GPU on this PC, so labs use small subsets that run on CPU. Full runs are described
with their cost: one outside estimate puts a Terminal-Bench 4.0 pass at about $865 for a frontier model.

## Order of work

1. **Move 21 to 22**: rename the 9 lessons and quizzes, then fix ids, titles, prerequisites, links
   (including lesson 09.3), simulation labels, sidebar, outline, `CLAUDE.md` and the progress page.
   You have not started any module 21 lesson, so no recorded progress is affected. Commit.
2. **Code and tests.** Commit.
3. **Lessons 21.1 to 21.6**, each with its quiz, run for real before its numbers go in. Commit after each.
4. **Module quiz, glossary, README, changelog**, and the capstone's "Next" link pointing to 21.1. Commit.
5. **Checks**: full test suite, every link, the simulations, and the Academy dry-run import.

The Academy rules say never to renumber a published lesson. You asked for this one, so I will do it.
If the Academy already has this course, anyone's saved module 21 progress there will point at the new lessons.

## To confirm while writing

- The GPT-6 numbers come from a third-party page. Get them from OpenAI's own page or drop them.
- OpenAI's July 2026 SWE-bench Pro audit was read through Epoch AI's review, not directly.
- Gemini's launch table is an image. Only the benchmarks named in its text are counted above.
- How Terminal-Bench connects to a local model, and whether one task runs alone on Windows with Docker.
- HLE and HLE-Diamond need a Hugging Face login and accepted terms. You would do that step yourself.

## Sources

- [Claude Opus 5.5 launch](https://www.anthropic.com/news/claude-opus-5-5)
- [Gemini 4 Argon launch](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-argon/)
- [GPT-6 Astra benchmarks (third party)](https://thejayant.in/blog/gpt-6-astra-benchmarks)
- [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)
- [DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [Artificial Analysis index methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking)
- [OpenAI on dropping SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- [Epoch AI review of SWE-bench Pro](https://epoch.ai/benchmarks/swe-bench-pro/review)
- [Benchmark status and cost audit, Nov 2026](https://github.com/Exgentic/eval-containers/issues/733)
- [lm-evaluation-harness model guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md)
- [Terminal-Bench](https://github.com/harbor-framework/terminal-bench)
- [HLE-Diamond](https://huggingface.co/datasets/cais/hle-diamond)
