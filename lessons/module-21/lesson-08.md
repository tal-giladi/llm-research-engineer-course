---
id: "21.8"
module: 21
minutes: 5
practice_minutes: 25
prerequisites: ["07.3", "09.2"]
objectives:
  - Estimate a cluster's mean time between failures from its size and a measured failure rate.
  - Choose a checkpoint interval with the Young/Daly rule, and see the cost of choosing badly.
  - Weigh async checkpointing, faster restarts and hot spares by the goodput they recover.
volatility: concept
sources:
  - title: "The Llama 3 Herd of Models (arXiv 2407.21783), section 3.3.4: 466 interruptions in 54 days, 419 unexpected"
    url: https://arxiv.org/abs/2407.21783
  - title: "Young, A first order approximation to the optimum checkpoint interval (CACM 1974)"
    url: https://doi.org/10.1145/361147.361115
  - title: "PyTorch Distributed Checkpoint (async save)"
    url: https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
last_verified: "2026-12-06"
---

# 21.8 · Practice: failures and checkpointing

These drills cover the part of a production run that no parallelism layout fixes: hardware fails, and the run loses everything since the last checkpoint.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-07/lesson-03">07.3 · Checkpointing, resuming, seeds, reproducibility</a>, <a href="#/lessons/module-09/lesson-02">09.2 · ZeRO & FSDP</a> (sharded optimizer state).</p>
<p><strong>You will practice:</strong> the "fault tolerance across thousands of GPUs" item from the 09.3 frameworks box, as numbers.</p>
</div>

[Simulation: Failures and checkpointing](../../simulations/fault-tolerance/index.html)

The failure rate comes from Llama 3: 419 unexpected interruptions in 54 days on 16,384 H100s. About 78% of those were hardware problems, mostly GPUs and HBM. The simulation scales that rate linearly with GPU count. Each run also includes a random 54-day Monte Carlo.

## Drills

### 1. MTBF shrinks with scale

[Open: 405B checkpoint, 1,024 GPUs](../../simulations/fault-tolerance/index.html?gpus=1024)

Read the MTBF, then change to 16,384 and 100,000 GPUs.

<details><summary>Answer</summary>

At 1,024 GPUs the cluster fails about once every **2 days**, and goodput is about **99%**. At 16,384 GPUs that becomes about **3 hours**, matching Llama 3's experience, with goodput near **89%** under these defaults. At 100,000 GPUs it is about **30 minutes**, and goodput collapses to well under two-thirds. A failure takes about 15 minutes to restart from, plus the work lost since the last checkpoint. At that scale, recovery speed matters as much as the parallelism layout.
</details>

### 2. The interval

At 16,384 GPUs, set "Checkpoint every" to 1 minute, then 120 minutes, then back to 0 (optimal).

<details><summary>Answer</summary>

Checkpointing every minute spends about 9% of the time blocked writing about 5.7 TB (405B × 14 bytes per parameter), and goodput is about **82%**. Checkpointing every 2 hours loses about an hour of work per failure, with a failure every 3 hours, and goodput is about **60%**. The optimum $\sqrt{2\,\delta\,\text{MTBF}}$ is about **6 minutes** here, at the peak of the goodput curve (about **89%**). The curve is flat near the optimum and steep far from it.
</details>

### 3. Async checkpoints

Switch "Checkpoint write" to async.

<details><summary>Answer</summary>

The blocking part drops from seconds (writing to storage) to milliseconds (copying to host RAM, about 20 GB/s per GPU across all GPUs at once). The optimal interval shrinks with it. The upload still has to finish before the next checkpoint, and the page warns when it does not. Goodput rises from about 89% to about **92%**, and what remains is almost all restart time. That is why the next lever is restart speed.
</details>

### 4. Spares and restart time

Turn hot spares off, then set restart time to 5 minutes with spares on.

<details><summary>Answer</summary>

Without spares, every failure also waits for a node to be drained and replaced, an extra 30 minutes in this model. Goodput falls from about 89% to about **73%**. A 5-minute restart with spares raises it to about **94%**. That needs fast failure detection, pre-pulled images, and in-memory or peer checkpoints as well as spare nodes. Production teams invest here: the restart time is spent on every one of the hundreds of failures in a run.
</details>

## What production decides here

- Checkpoint interval, sync or async, and where checkpoints go (local NVMe, peer memory, object store).
- What a checkpoint contains: sharded optimizer state (ZeRO/FSDP distributed checkpoint) lets every rank write in parallel.
- Hot spares, health checks, and automatic restart.
- Detecting silent data corruption. Llama 3 saw 6 cases in 54 days, and a checkpoint does not protect against bad numbers you never noticed.

## Next

[21.9 · Practice: the cluster planner](lesson-09.md)
