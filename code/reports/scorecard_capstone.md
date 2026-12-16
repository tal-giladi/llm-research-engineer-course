# Evaluation scorecard: capstone

Date: 2026-12-16

| Benchmark | Score | 95% interval | Tasks run | Attempts | Chance | Verdict |
|---|---|---|---|---|---|---|
| hellaswag acc_norm | 26.0% | 20.4% to 32.5% | 200 of 10042 | 1 | 25.0% | not distinguishable from chance |
| arc_easy acc_norm | 22.5% | 17.3% to 28.8% | 200 of 2376 | 1 | 25.0% | not distinguishable from chance |

## How each number was produced

| Benchmark | Harness | Settings | Grader | Note |
|---|---|---|---|---|
| hellaswag | lm-eval 0.4.13 | 0-shot, log-likelihood | exact match | 99.9% of prompts truncated |
| arc_easy | lm-eval 0.4.13 | 0-shot, log-likelihood | exact match | 99.9% of prompts truncated |
