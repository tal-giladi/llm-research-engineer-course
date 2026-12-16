# Evaluation scorecard: qwen3.5-2b

Date: 2026-12-16

| Benchmark | Score | 95% interval | Tasks run | Attempts | Chance | Verdict |
|---|---|---|---|---|---|---|
| GPQA Diamond | 21.7% | 16.5% to 28.0% | 198 of 198 | 1 | 25.0% | not distinguishable from chance |
| Office task course | 0.0% | 0.0% to 27.8% | 1 of 1 | 10 | none | full run |

## How each number was produced

| Benchmark | Harness | Settings | Grader | Note |
|---|---|---|---|---|
| GPQA | Inspect 0.3.297 | letter only, temperature 0.0, max 50 tokens | letter match | 52 answers cut off at the token limit |
| Office task | llmre office_task | temperature 0.6, 15 turns | final state | partial credit 0.60; one task, so this covers only luck between attempts |
