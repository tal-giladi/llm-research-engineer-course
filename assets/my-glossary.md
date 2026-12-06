# My glossary

Basic definitions in my own words.

**Data parallelism** — run the same loop on W GPUs at once, each on a different slice of the data, then reduce the data back.

**Ring-reduce** — a reduce method aimed at saving traffic.

**Fusion** — merging sequential operations (like add bias → GELU → dropout) into one GPU kernel, e.g. with `torch.compile`, so the intermediate results stay in the GPU chip's fast on-chip memory instead of being written to GPU memory (HBM) and read back between every step.

**FlashAttention** — breaking the attention operations (Q·Kᵀ, softmax, × V) into smaller tiles so fusion can be applied to them (they are too big for regular fusion).

**Grouped-query attention** — several query heads share one key/value head, so the KV cache gets much smaller with almost no loss in quality.

**Warmup** — start training with a tiny learning rate and ramp it up over the first steps, so early random updates don't blow the model up.

**Weight decay** — shrink every weight a little toward zero at each step, so weights don't grow huge and the model generalizes better.

**Gradient clipping** — if the whole gradient's norm is above a limit, scale it down to that limit, so one bad batch can't make a giant update.

**Gradient accumulation** — run several micro-batches, adding up their gradients, before one optimizer step, to get a big effective batch on limited memory. Accumulation combines work done over time on each worker. Data parallelism combines work done across workers. In both cases, `optimizer.step()` runs only after the intended combined gradient is ready.

**ZeRO-1** — in data parallelism, split the optimizer state (like Adam's moments) across the W GPUs instead of copying it to each one, so each GPU stores and updates only its own 1/W slice and then shares the updated weights with the others.

**ZeRO-2** — ZeRO-1 plus splitting the gradients too: each GPU keeps only the gradient slice for the 1/W of the weights it updates, using reduce-scatter instead of all-reduce, so gradient memory also drops by W.

**ZeRO-3** — ZeRO-2 plus splitting the weights themselves: each GPU stores only 1/W of the model and gathers each layer's full weights just in time for its forward and backward pass, then frees them, so every kind of model memory drops by W at the cost of more communication.

**Tensor parallelism (the column-then-row split)** — split each big layer's weight matrices across GPUs: the first matrix of an MLP or attention block is split by columns, so each GPU computes its own slice of the hidden activations with no communication, and the second matrix is split by rows, so each GPU produces a partial output and one all-reduce sums them, giving one all-reduce per block in the forward pass instead of one per matrix.

**Context parallelism** — split the whole layer by token. Everything but attention is local; attention passes K/V chunks around a ring and merges partial results with online softmax, overlapping the transfer with compute.
