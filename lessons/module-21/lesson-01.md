---
id: "21.1"
module: 21
minutes: 5
practice_minutes: 30
prerequisites: ["09.1", "09.2", "09.3"]
objectives:
  - Predict how long an all-reduce, all-gather, reduce-scatter or all-to-all takes from group size, message size and link.
  - Tell when a collective is latency-bound and when it is bandwidth-bound.
  - Explain from the numbers why hierarchical all-reduce beats a flat ring once a group leaves the NVLink domain.
volatility: implementation
sources:
  - title: "nccl-tests: performance numbers (algbw and busbw)"
    url: https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
  - title: "NVIDIA H100 product page (NVLink 900 GB/s bidirectional)"
    url: https://www.nvidia.com/en-us/data-center/h100/
last_verified: "2026-12-06"
---

# 21.1 · Practice: collectives

This page only gives you hands-on drills for material you already learned. It does not teach the material again. Each drill sets up a scenario in the simulation and asks you to predict the result before you look, then shows the answer.

<div class="prereq">
<p><strong>Assumes you finished:</strong> <a href="#/lessons/module-09/lesson-01">09.1 · Data parallelism, all-reduce, DDP</a> (ring all-reduce), <a href="#/lessons/module-09/lesson-02">09.2 · ZeRO & FSDP</a> (all-gather, reduce-scatter), <a href="#/lessons/module-09/lesson-03">09.3 · Tensor / pipeline / expert parallelism</a> §5 (all-to-all).</p>
<p><strong>You will practice:</strong> estimating collective time from the α–β model and the NCCL bus-bandwidth factors, and deciding which link a group runs over.</p>
<p><strong>About module 21:</strong> every simulation is an <em>educational model</em>: first-order formulas with editable inputs (GPU specs, link efficiency, latency). Hardware presets were checked against vendor pages on 2026-12-06; replace them with your cluster's measured numbers when you have them.</p>
</div>

[Simulation: Collectives — ring, tree and hierarchical cost](../../simulations/collectives/index.html)

## The model the simulation uses

The simulation uses the same terms as `nccl-tests`. `S` is the message size per GPU and `n` is the number of GPUs in the group. A ring collective takes $t = k\,\alpha + f(n)\,S/B$: $k$ latency steps of $\alpha$ each, and a bus-bandwidth factor $f(n)$ of $2(n-1)/n$ for all-reduce and $(n-1)/n$ for all-gather, reduce-scatter and all-to-all. $B$ is the achieved bandwidth of the slowest link the group uses. If the whole group sits in one NVLink domain, that link is NVLink. Otherwise it is the GPU's own network card.

## Drills

### 1. One node versus two nodes

[Open: 1 GB all-reduce on 8 GPUs](../../simulations/collectives/index.html?op=all-reduce&n=8&sizeMB=1024&hier=0)

The scenario is a 1 GB all-reduce on 8 H100s in one server. Predict the time, then switch to 16 GPUs with "Hierarchical" turned off.

<details><summary>Answer</summary>

On 8 GPUs it takes about **5 ms**: $2 \cdot 7/8 \cdot 1\,\text{GB} / 360\,\text{GB/s}$, with NVLink at 80% of 450 GB/s per direction. On 16 GPUs the flat ring crosses the 50 GB/s network card at 85%, so the time is about **48 ms**, roughly 9× slower. The extra GPUs barely change the factor $2(n-1)/n$. The time changes because $B$ drops from NVLink speed to network speed.
</details>

### 2. Hierarchical all-reduce

Keep 1024 GPUs and 256 MB, then toggle "Hierarchical" on and off.

<details><summary>Answer</summary>

The flat ring takes about **17 ms** and the hierarchical version about **3.4 ms**. The hierarchical version runs three steps. First, a reduce-scatter inside each node over NVLink leaves every GPU with 1/8 of the summed buffer. Then an all-reduce across nodes runs on only that 1/8, so each GPU's network card carries 8× less data. Last, an all-gather inside the node over NVLink. NCCL does this automatically on rail-optimized clusters. The drill shows why the size of the NVLink domain (8 for HGX, 72 for NVL72) appears in every layout decision.
</details>

### 3. Latency-bound messages

[Open: 64 KB on 1024 GPUs](../../simulations/collectives/index.html?op=all-reduce&n=1024&sizeMB=0.0625&hier=0)

Read the "latency share" stat, then pick "All-reduce (tree)".

<details><summary>Answer</summary>

The ring needs $2(n-1) = 2046$ latency steps, so its time is almost all $\alpha$: about **4 ms** for 64 KB. A tree needs only $2\log_2 n = 20$ steps, which brings it down to about **0.05 ms**. The log–log chart shows the crossover: tree wins for small messages and ring wins for large ones. NCCL picks between them per message size. This is also why very small DDP buckets are slow (see drill 4 in [21.7](lesson-07.md)).
</details>

### 4. All-to-all has no shortcut

[Open: 256 MB all-to-all on 64 GPUs](../../simulations/collectives/index.html?op=all-to-all&n=64&sizeMB=256)

Compare the time with the same collective on 8 GPUs.

<details><summary>Answer</summary>

On 64 GPUs it takes about **6.3 ms**, against about **0.7 ms** on 8 GPUs. Every GPU must send a distinct piece to every other GPU, so there is no reduce step that shrinks the data inside a node before it crosses the network. This is why expert-parallel groups are kept inside the NVLink domain, or tokens are limited to a few nodes ([21.6](lesson-06.md)).
</details>

### 5. Step through the ring

In the "Ring all-reduce on 4 GPUs" panel, click **step ▶** three times.

<details><summary>Answer</summary>

After the 3 reduce-scatter steps, every GPU holds exactly one chunk summed over all 4 GPUs: GPU 0 has chunk 1, GPU 1 has chunk 2, and so on. The other chunks are still partial. The next 3 all-gather steps copy each finished chunk around the ring. That makes $2(n-1)$ steps in total, and each GPU sends $1/n$ of the buffer per step.
</details>

## What production decides here

- Which collective each axis uses: DP all-reduce or reduce-scatter, TP all-reduce or reduce-scatter/all-gather, EP all-to-all, PP point-to-point sends.
- Whether each group fits inside the NVLink domain. This is the main reason for the rank order in [21.9](lesson-09.md).
- Bucket and message sizes that stay out of the latency-bound region.

## Next

[21.2 · Practice: data parallelism and ZeRO](lesson-02.md)
