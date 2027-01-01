---
id: "22.10"
module: 22
minutes: 8
practice_minutes: 45
prerequisites: ["14.3", "15.1", "15.2", "15.3", "16.1", "22.2"]
objectives:
  - List the models that SFT, DPO, GRPO and PPO keep in memory, and which of them are trained.
  - Estimate post-training memory by hand from bytes per parameter, then check it phase by phase.
  - Choose between FSDP, offloading, LoRA, a shared value head and a separate generation engine to make a run fit.
volatility: implementation
sources:
  - title: "Training language models to follow instructions with human feedback (InstructGPT, arXiv 2203.02155), appendix C"
    url: https://arxiv.org/abs/2203.02155
  - title: "QLoRA: Efficient Finetuning of Quantized LLMs (arXiv 2305.14314)"
    url: https://arxiv.org/abs/2305.14314
  - title: "TRL GRPO trainer documentation"
    url: https://huggingface.co/docs/trl/main/en/grpo_trainer
  - title: "TRL DPO trainer documentation"
    url: https://huggingface.co/docs/trl/main/en/dpo_trainer
  - title: "vLLM documentation: sleep mode"
    url: https://docs.vllm.ai/en/latest/features/sleep_mode.html
  - title: "verl documentation: configuration"
    url: https://verl.readthedocs.io/en/latest/examples/config.html
last_verified: "2027-01-01"
---

# 22.10 · Practice: post-training memory

Pretraining keeps one model in memory. Post-training often keeps several: the policy, a frozen reference, a reward model and a value model. These drills show what each method holds, which phase of the loop needs the most memory, and how to make it fit.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-14/lesson-03">14.3 · LoRA & QLoRA</a>, <a href="#/lessons/module-15/lesson-01">15.1 · the reward model</a>, <a href="#/lessons/module-15/lesson-02">15.2 · PPO</a>, <a href="#/lessons/module-15/lesson-03">15.3 · DPO</a>, <a href="#/lessons/module-16/lesson-01">16.1 · GRPO</a>, and <a href="#/lessons/module-22/lesson-02">22.2 · ZeRO and FSDP</a>.</p>
<p><strong>You will practice:</strong> sizing a fine-tuning, preference or RL run before you rent the GPUs.</p>
</div>

[Simulation: Post-training memory](../../simulations/post-training-memory/index.html)

## What each method keeps

A **trained** model costs weights, gradients and optimizer state. With BF16 weights, FP32 gradients and FP32 AdamW (master weights, m and v) that is 2 + 4 + 12 = **18 bytes per parameter**. A **frozen** model only runs forward, so in BF16 it costs **2 bytes per parameter**, nine times less.

| Method | Trained | Frozen | Generates answers |
|---|---|---|---|
| SFT | policy | none | no |
| Reward-model training | reward model | none | no |
| DPO | policy | reference (or its log-probs, computed once) | no |
| GRPO | policy | optional reference, optional reward model | yes |
| PPO | policy, value model | reference, reward model | yes |

**By hand, for PPO with four 8B models:** the two trained models need 2 × 8 × 18 = 288 GB, and the two frozen ones 2 × 8 × 2 = 32 GB. The total is about **320 GB** before activations. The value model matters most here, because it is trained.

Methods that generate also need a KV cache, and they run in **phases**: generate answers, score them, update the policy, update the value model. The phases run one after another, so the GPU has to fit the largest phase. That is what makes offloading useful.

Three simplifications. The simulation shards with FSDP only, it counts LoRA activations the same as full fine-tuning, and it leaves out the time that offloading and weight syncing cost.

## Drills

All drills use 80 GB H100s, 512 prompt tokens and 512 answer tokens unless the link says otherwise.

### 1. Five methods, one model

[Open: PPO, all models Llama 3.1 8B, one GPU](../../simulations/post-training-memory/index.html?method=ppo&model=llama3-8b)

Before you look at "Same settings, every method", rank the five methods by peak memory.

<details><summary>Answer</summary>

PPO needs about **318 GB**, DPO **167 GB**, GRPO **152 GB**, SFT **150 GB** and reward-model training **141 GB**. DPO adds one frozen copy (16 GB) to SFT. GRPO with a verifier adds only the KV cache. PPO adds a second *trained* model, so it costs about twice as much as SFT. The reward model comes out a little below SFT because its one-number output replaces the LM head.
</details>

### 2. Make PPO fit on four GPUs

[Open: the same PPO run on 4 GPUs with FSDP](../../simulations/post-training-memory/index.html?method=ppo&model=llama3-8b&gpus=4&sharding=fsdp)

It misses by a few GB. Find two different fixes, without adding GPUs or changing the model.

<details><summary>Answer</summary>

It needs about **86 GB** per GPU. **Offloading** brings the peak down to about **43 GB**, because the policy and the value model are never updated in the same phase. It needs about **311 GB** of CPU RAM, and every phase change moves tens of GB over PCIe. A **value head on the policy** removes the second trained model and brings the peak to about **52 GB** with no transfers, but now one network has to serve two losses. In verl these switches are `param_offload` and `optimizer_offload`, and its documentation recommends offloading the reference for models above 7B.
</details>

### 3. Three ways to remove the DPO reference

[Open: DPO on Llama 3.1 8B](../../simulations/post-training-memory/index.html?method=dpo&model=llama3-8b)

Set "Reference log-probs" to computed once. Then set it back, and change "What is trained" to LoRA adapters.

<details><summary>Answer</summary>

Computing the reference log-probs once saves 16 GB (167 → **150 GB**). This works because DPO's answers are fixed before training starts. TRL calls it `precompute_ref_log_probs`. PPO cannot do it in advance, since its answers are new in every iteration.

With LoRA the reference costs **0 GB**: the frozen base with the adapters switched off *is* the model you started from. The whole run drops to about **23 GB**, mostly because gradients and optimizer state now exist only for the adapters.
</details>

### 4. QLoRA: 70B on one GPU

[Open: SFT on Llama 3.1 70B with QLoRA](../../simulations/post-training-memory/index.html?method=sft&model=llama3-70b&tuning=qlora)

Compare it with LoRA and with training every weight.

<details><summary>Answer</summary>

Training every weight needs about **1,277 GB**, which means 32 GPUs under FSDP when only powers of two are allowed. LoRA needs about **151 GB**, nearly all of it frozen BF16 weights. QLoRA stores those in 4 bits and needs about **51 GB**, so it fits on one H100. This is close to the QLoRA paper's claim of fine-tuning a 65B model on a single 48 GB GPU.
</details>

### 5. Long answers: the KV cache takes over

[Open: GRPO, 4 GPUs, 64 answers of 4,096 tokens per GPU](../../simulations/post-training-memory/index.html?method=grpo&model=llama3-8b&gpus=4&sharding=fsdp&genBatch=64&answerTok=4096)

Which phase fails? Try 32 answers at once. Then go back to 64 and move generation to an inference engine on separate GPUs, and find how many it needs.

<details><summary>Answer</summary>

Generation is now the peak: the KV cache alone is about **39 GB** and the phase needs about **81 GB**, while the policy update needs only about 44 GB. With 32 answers at once it drops to about **62 GB** and fits, but generation takes more rounds.

With a separate engine the training GPUs peak at about 44 GB. The engine now serves all four training GPUs, so it holds 4 × 39 = 155 GB of KV cache plus 16 GB of weights. Two engine GPUs need about **90 GB** each, which is too much. **Four** need about **48 GB** each. The price is four more GPUs, and the new weights have to be sent to them after every update.
</details>

### 6. A smaller reward model

[Open: PPO on a 70B policy with 70B reward and value models](../../simulations/post-training-memory/index.html?method=ppo&model=llama3-70b)

Set the reward and value model size to Llama 3.1 8B.

<details><summary>Answer</summary>

The peak falls from about **2,811 GB** to about **1,572 GB**, and the smallest FSDP group from 64 to **32 GPUs**. Almost all of the saving is the value model, at 18 bytes per parameter. InstructGPT did the same: a 6B reward model and a 6B value function were used for every policy size, up to 175B. The reference cannot shrink, because it has to be the model you started from.
</details>

### 7. Plan your own run

You have eight 80 GB GPUs and want GRPO on Llama 3.1 70B, scored by an 8B reward model, with 16 answers of 2,048 tokens per GPU. Find settings that fit, and write one line on what each choice costs you.

<details><summary>Hint</summary>

Training every weight of a 70B model is 1,270 GB. Divide that by eight before you try anything else.
</details>

<details><summary>One solution</summary>

Full training needs 1,270 / 8 = 159 GB per GPU before any cache, so no offloading trick saves it. LoRA with FSDP over the 8 GPUs fits at about **42 GB**: [open it](../../simulations/post-training-memory/index.html?method=grpo&model=llama3-70b&tuning=lora&gpus=8&sharding=fsdp&grpoScorer=rm&rmModel=llama3-8b&answerTok=2048). The cost is a low-rank update, which may learn less than full training on a hard task. Generating in-process with sharded weights would also be slow, so a real run would add an inference engine.
</details>

## What production decides here

- **Which method.** PPO's second trained model is a real cost. GRPO removes it, and DPO also removes generation.
- **Whether the reference is needed.** In TRL's GRPO the KL coefficient `beta` is 0.0 by default, and then no reference model is loaded.
- **Where generation runs.** TRL offers `vllm_mode="colocate"` (same GPUs) or `"server"` (separate process, usually separate GPUs). On shared GPUs, vLLM's sleep mode frees the engine's memory during the update: level 1 moves the weights to CPU RAM, level 2 drops them, and both drop the KV cache.
- **What to offload.** Frozen models first, since they have no optimizer state to move back.

These options were checked against the TRL, vLLM and verl documentation on 2027-01-01.

## Next

You have finished the simulations. Back to the [course outline](../../curriculum/course-outline.md), or open the [cluster planner](lesson-09.md) again to lay out the policy's training step in detail.
