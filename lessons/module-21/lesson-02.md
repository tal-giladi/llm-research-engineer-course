---
id: "21.2"
module: 21
minutes: 25
practice_minutes: 45
prerequisites: ["13.1", "13.3", "20.1", "21.1"]
objectives:
  - Explain the three questions an evaluation harness asks a model.
  - Connect the course GPT to lm-evaluation-harness with a small adapter.
  - Run HellaSwag and ARC on your own model and recognise a chance-level score.
  - Serve a chat model behind a local API that every later benchmark can call.
volatility: implementation
sources:
  - title: "lm-evaluation-harness: model guide"
    url: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md
  - title: "lm-eval 0.4.13 on PyPI"
    url: https://pypi.org/project/lm-eval/
  - title: "HellaSwag: Can a Machine Really Finish Your Sentence? (arXiv 1905.07830)"
    url: https://arxiv.org/abs/1905.07830
  - title: "MMLU-Pro (arXiv 2406.01574)"
    url: https://arxiv.org/abs/2406.01574
  - title: "Training Verifiers to Solve Math Word Problems, GSM8K (arXiv 2110.14168)"
    url: https://arxiv.org/abs/2110.14168
  - title: "Qwen3.5-2B model card"
    url: https://huggingface.co/Qwen/Qwen3.5-2B
last_verified: "2026-12-16"
---

# 21.2 · Plug your model into the standard tools

Benchmarks come with public programs that run them. This lesson connects your capstone model to the most used one, lm-evaluation-harness, and then starts a small chat model that the rest of the module evaluates.

## Why it matters

In 13.3 you wrote your own harness to learn how scoring works. For a score that others can compare with theirs, use the shared tool: the same prompts, the same answer options and the same metric. Small differences in any of these move scores by several points.

Connecting a new model to it takes about 100 lines. After that, every task in the tool works on your model.

## How it works

### A harness asks three questions

lm-evaluation-harness (`lm-eval`) never looks inside a model. A model is any object that answers these:

| Method | Question | Used by |
|---|---|---|
| `loglikelihood(context, continuation)` | How probable is this continuation, and is it your first choice? | HellaSwag, ARC |
| `loglikelihood_rolling(text)` | How probable is this whole text? | Perplexity tasks |
| `generate_until(context, stop)` | What do you write next, up to a stop string? | GSM8K, MMLU-Pro |

The answers are plain Python numbers and strings. The tensors stay inside your adapter.

### The base-model benchmarks

Labs still run these on base models, before any chat training. DeepSeek's V4.1 card has a separate base-model table with HellaSwag, MMLU-Pro and GSM8K in it.

| Benchmark | What it asks | Questions | Chance |
|---|---|---|---|
| HellaSwag | Pick the sensible ending of a short scene | 10,042 (validation) | 25% |
| ARC-Easy | Answer a grade-school science question | 2,376 (test) | about 25% |
| MMLU-Pro | Answer exam questions with up to 10 options | about 12,000 | about 10% |
| GSM8K | Solve a school maths word problem in text | 1,319 (test) | about 0% |

HellaSwag and GSM8K are saturated for large models. For a small base model they still work.

### The adapter

The core of [`lm_eval_adapter.py`](../../code/src/llmre/evaluation/lm_eval_adapter.py) scores part of a token sequence:

```python
def _score(self, ids, start):
    """Sum of log p(ids[i] | everything before it) for i >= start."""
    total, greedy, pos = 0.0, True, start
    while pos < len(ids):
        end = min(len(ids), pos + self.block_size)   # tokens scored in this window
        left = max(0, end - 1 - self.block_size)     # as much left context as fits
        x = torch.tensor([ids[left : end - 1]])      # (1, T'), int64, T' <= block_size
        rows = self.model(x)[0][0][pos - 1 - left :] # (end - pos, V): predictions
        target = torch.tensor(ids[pos:end])          # (end - pos,)
        logp = log_softmax(rows)                     # (end - pos, V), float32
        total += float(logp[torch.arange(len(target)), target].sum())
        greedy = greedy and bool((rows.argmax(-1) == target).all())
        pos = end
    return total, greedy
```

Three details matter.

- **Positions.** The logits at position $t$ predict token $t+1$, so the first useful row is `start - 1`, not `start`.
- **The space.** `"Answer:"` + `" yes"` and `"Answer: "` + `"yes"` give different tokens. The adapter moves a trailing space from the context to the continuation, because that is how the text looked in training.
- **The context limit.** Your capstone reads 32 tokens. A longer prompt loses its beginning, and the adapter counts every prompt this happens to.

The cost is one forward pass per answer option. HellaSwag has 4 options, so 200 questions need 800 passes. No gradients are stored, so memory is just the weights and one batch of activations.

### One server for every other benchmark

The benchmarks in the next lessons need a model that follows instructions. Their tools all speak the same protocol, the OpenAI chat API, so you start one local server and point everything at it.

We use **Qwen3.5-2B**, an open chat model from February 2026 with an Apache 2.0 licence, served by llama.cpp. If you train a larger model later, serve it the same way and change the model name. Nothing else changes.

## Worked example

`lm-eval` reports two accuracies for multiple choice. `acc` picks the option with the highest total log-probability. `acc_norm` first divides by the option's length **in characters**. (13.1 divided by tokens. Characters don't depend on the tokenizer, so models can be compared.)

| Option | $\log p$ (nats) | Characters | $\log p$ per character |
|---|---|---|---|
| A | −12.0 | 20 | −0.60 |
| B (right) | −18.0 | 45 | **−0.40** |

`acc` picks A and scores 0. `acc_norm` picks B and scores 1. The model is the same and the question is the same, so always say which metric you report.

Now the context limit. A HellaSwag prompt has 90 tokens and the option has 12. The model takes 32 input tokens, so it scores the option after seeing only the last 21 tokens of the prompt: $32 - (12 - 1) = 21$. The other 69 are gone.

## Lab

> [!NOTE]
> Use a rented Linux machine with one NVIDIA GPU (16 GB of GPU memory is plenty for a 2B model), Docker, and 50 GB of disk. Steps 1 and 2 also run on any CPU in a few minutes. Versions were checked on 2026-12-16: Python 3.12, lm-eval 0.4.13.

### 0. Prepare the machine

Rent a **virtual machine**, not a container. Some cheap GPU services put you inside a container, where Docker doesn't run, and lesson 21.4 needs Docker. Choose an image with the NVIDIA driver and Docker already installed, then check both:

```bash
nvidia-smi
docker run --rm --gpus all ubuntu nvidia-smi
```

Both must print your GPU. Then get the course code:

```bash
git clone https://github.com/tal-giladi/llm-research-engineer-course
cd llm-research-engineer-course/code
python3 -m venv ~/eval && source ~/eval/bin/activate
pip install -e ".[eval,dev]" uv
```

Work inside `tmux`, so a lost connection doesn't stop a run. Turn the machine off when you finish, because you pay by the hour.

### 1. Save and evaluate your capstone model

```bash
python scripts/capstone.py --save
python scripts/lab_base_benchmarks.py
```

Before you look at the output, write down the score you expect.

<details><summary>Our output</summary>

```text
capstone: 200 questions per benchmark, 0-shot
  hellaswag  acc_norm = 0.260   95% [0.204, 0.325]   chance 0.25
  arc_easy   acc_norm = 0.225   95% [0.173, 0.288]   chance 0.25
  prompts that did not fit in 32 tokens: 99.9%
```

Both intervals contain 25%, so the model can't be told apart from guessing. That is the right result for 126,080 parameters trained on twelve sentences. The pipeline works, and the model doesn't know anything yet.
</details>

### 2. Run the same questions on a model that learned something

```bash
python scripts/lab_base_benchmarks.py --hf HuggingFaceTB/SmolLM2-135M
```

<details><summary>Our output</summary>

```text
HuggingFaceTB/SmolLM2-135M: 200 questions per benchmark, 0-shot
  hellaswag  acc_norm = 0.470   95% [0.402, 0.539]   chance 0.25
  arc_easy   acc_norm = 0.565   95% [0.496, 0.632]   chance 0.25
```

About a thousand times more parameters and a real training set move both scores far above chance. This run also proves that the benchmark setup is sound. If a known model had scored 25% too, you would suspect the setup.
</details>

### 3. Start the chat model

```bash
bash scripts/serve_model.sh
```

The script starts llama.cpp in Docker, on the GPU if there is one. It waits until the model answers and prints the address. These are the settings that affect your scores:

- `-hf unsloth/Qwen3.5-2B-GGUF:Q4_K_M` is the model, compressed to 4 bits. A 4-bit model can score lower than the original, so put it in your report.
- `-np 4 -c 65536` answers four requests at once. They share the context, so each gets 16,384 tokens.
- `--reasoning-budget 0` turns thinking off to save time. It also lowers scores, so it belongs in your report too.
- `127.0.0.1` keeps the server private to the machine. Never open this port to the internet, because it has no password.

Check it:

```bash
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three primes."}], "max_tokens": 50}'
```

**To test another open model**, give its GGUF repository and a short name:

```bash
docker rm -f llm
bash scripts/serve_model.sh <repo>:<quant> <short-name>
```

**To test your own model**, it must be in the Hugging Face format. vLLM serves that format directly, with full-precision weights. This command follows the Qwen3.5 model card, and we didn't run it ourselves:

```bash
pip install vllm
vllm serve <folder-or-hf-name> --served-model-name my-model --host 127.0.0.1 --port 8080 \
  --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

The tool-call parser depends on the model family, so look it up on the model's card. In every later command, replace `qwen3.5-2b` with your short name. The capstone GPT can't be served this way. It has no chat training, so step 1 is its whole evaluation.

You are done when both base-model runs are saved in `code/reports/base_benchmarks.json` and the server answers.

### 4. Extra: break the adapter

In `_score`, replace `rows = logits[pos - 1 - left :]` with `rows = logits[pos - 2 - left : -1]`, so every prediction is read one position too early. Run `pytest tests/test_benchmarks.py`.

<details><summary>What happens</summary>

The tests fail, because each token is now scored with the prediction for the token before it. Without tests you might only see a chance-level score on every model, which looks like "my model is bad". That is why step 2 runs a known model too. Undo the change afterwards.
</details>

## Common mistakes

- **Reporting a chance-level score as a small success.** 26% on a four-option test means nothing was measured.
- **Ignoring truncated prompts.** A cut question is a different question. Report how many were cut.
- **Changing the tool's version between two models.** Version 0.4.13 fixed test questions leaking into their own few-shot prompts, so older scores may not match.
- **Scoring a chat model without its chat template.** For instruction-tuned models, pass `--apply_chat_template` to `lm-eval`.

## Summary

- A harness needs three answers from a model: two kinds of likelihood, and generation.
- Run a known model next to yours. It tests the setup, and yours tests the model.
- `acc` and `acc_norm` are different metrics, so name the one you use.
- One local server with the OpenAI chat API is enough for the rest of the module.

## Next

[21.3 · Knowledge, reasoning and the AI judge](lesson-03.md)
