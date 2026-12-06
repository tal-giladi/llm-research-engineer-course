// Cost model for the module-21 simulations (educational model).
// Pure functions, no DOM. Units: bytes, seconds, FLOPs. Tested by engine.test.mjs.
//
// What it is: first-order analytic formulas from the papers each lesson links to
// (Megatron-LM, ZeRO, Korthikanti et al. 2022, Narayanan et al. 2021, NCCL docs, Young/Daly).
// What it is not: a profiler. Kernel efficiency, network efficiency and overlap are inputs.

export const GB = 1e9;
export const TB = 1e12;

// ---------- model ----------

export function attnParams(m) {
  const h = m.hidden;
  if (m.mla) {
    const { qLoraRank: q, kvLoraRank: kv, ropeDim: r, nopeDim: n, vDim: v } = m.mla;
    return h * q + q * m.heads * (n + r) + h * (kv + r) + kv * m.heads * (n + v) + m.heads * v * h;
  }
  const d = m.headDim;
  return 2 * h * m.heads * d + 2 * h * m.kvHeads * d;
}

export function mlpParams(h, f, swiglu) {
  return (swiglu ? 3 : 2) * h * f;
}

export function modelStats(m) {
  const L = m.layers, h = m.hidden;
  const attn = attnParams(m);
  const norms = 2 * h;
  const dense = mlpParams(h, m.ffn, m.swiglu);
  const moe = m.moe || null;
  const nMoe = moe ? L - moe.firstDense : 0;
  const nDense = L - nMoe;
  const expert = moe ? mlpParams(h, moe.expertFfn, m.swiglu) : 0;
  const router = moe ? h * moe.experts : 0;
  const embed = m.vocab * h;
  const head = m.tied ? 0 : m.vocab * h;
  const routedPerLayer = moe ? moe.experts * expert : 0;
  const sharedPerLayer = moe ? moe.shared * expert : 0;
  const total = L * (attn + norms) + nDense * dense + nMoe * (routedPerLayer + sharedPerLayer + router) + embed + head + h;
  const active = L * (attn + norms) + nDense * dense + nMoe * ((moe ? moe.topK : 0) * expert + sharedPerLayer + router) + embed + head + h;
  // matmul params touched per token, excluding the embedding lookup (no FLOPs) but including the LM head
  const activeMatmul = active - embed - h + (m.tied ? embed : 0) - L * norms;
  return { attn, dense, expert, router, embed, head, nMoe, nDense, routedPerLayer, sharedPerLayer, total, active, activeMatmul };
}

// Elements of K and V cached per token per layer.
export function kvElemsPerTokenLayer(m) {
  if (m.mla) return m.mla.kvLoraRank + m.mla.ropeDim;
  return 2 * m.kvHeads * m.headDim;
}

// Widths used by attention activations (elements per token).
function attnWidths(m) {
  if (m.mla) {
    const qk = m.heads * (m.mla.nopeDim + m.mla.ropeDim);
    const v = m.heads * m.mla.vDim;
    return { q: qk, k: qk, v, o: v };
  }
  return { q: m.heads * m.headDim, k: m.kvHeads * m.headDim, v: m.kvHeads * m.headDim, o: m.heads * m.headDim };
}

// Attention score FLOPs per token per layer, forward, causal (half the square).
export function attnFlopsPerTokenFwd(m, seq) {
  const w = attnWidths(m);
  return 2 * seq * (w.q + w.o) / 2; // QK^T and AV, causal halves both
}

// ---------- collectives (NCCL ring model: alpha-beta) ----------
// time = steps * alpha + factor * bytes / bw. factor is the NCCL busBw factor.
export function collectiveTime(kind, bytes, n, bwBytesPerS, alphaS = 0) {
  if (n <= 1 || bytes <= 0) return 0;
  switch (kind) {
    case 'all-reduce': return 2 * (n - 1) * alphaS + (2 * (n - 1) / n) * bytes / bwBytesPerS;
    case 'all-gather':
    case 'reduce-scatter': return (n - 1) * alphaS + ((n - 1) / n) * bytes / bwBytesPerS;
    case 'all-to-all': return (n - 1) * alphaS + ((n - 1) / n) * bytes / bwBytesPerS;
    case 'tree-all-reduce': return 2 * Math.ceil(Math.log2(n)) * alphaS + 2 * bytes / bwBytesPerS;
    case 'p2p': return alphaS + bytes / bwBytesPerS;
    default: throw new Error('unknown collective ' + kind);
  }
}

// ---------- rank layout ----------
// Megatron order, innermost first: TP, CP, EP(within DP*CP), DP, PP.
// A group lives on the fast scale-up link if all its ranks sit in one scale-up domain.
export function groupLink(stride, degree, gpu, net) {
  const span = stride * degree;
  const intra = span <= gpu.domain;
  const bw = intra ? gpu.scaleUpGBs * GB * net.scaleUpEff : gpu.nicGBs * GB * net.scaleOutEff;
  // per-hop latency: a ring through `degree` GPUs on `nodes` nodes has `nodes` network hops, the rest on NVLink
  const nodes = intra ? 1 : Math.min(degree, Math.ceil(span / gpu.domain));
  const alpha = intra ? net.alphaUpUs * 1e-6 : ((degree - nodes) * net.alphaUpUs + nodes * net.alphaOutUs) * 1e-6 / degree;
  return { intra, bw, alpha, span, nodes };
}

export const DEFAULT_NET = { scaleUpEff: 0.8, scaleOutEff: 0.85, alphaUpUs: 1.5, alphaOutUs: 5 };

// ---------- training ----------

export const DEFAULT_TRAIN = {
  gpus: 1024, tp: 8, pp: 4, cp: 1, ep: 1, etp: 1, vpp: 1,
  seq: 8192, microBatch: 1, globalBatch: 1024,
  precision: 'bf16', // bf16 | fp8 (fp8 = linear layers in FP8, attention in BF16)
  zero: 1, // 0 DDP, 1 optimizer states, 2 + gradients, 3 + parameters (FSDP)
  recompute: 'none', // none | selective | full
  schedule: '1f1b', // gpipe | 1f1b | interleaved | zb
  sp: true, // sequence parallelism with TP
  gradBytes: 4, optBytes: 12, // fp32 grad accumulation, AdamW: fp32 master + m + v
  fusedCE: true, // fused linear cross-entropy: no full logits tensor
  kernelEff: 0.7, // fraction of peak the matmuls reach
  otherOverhead: 0.08, // norms, activations, RoPE, softmax, loss: memory-bound extras on top of matmul time
  tpOverlap: 0.0, epOverlap: 0.0, dpOverlap: true, cpOverlap: true,
  moeImbalance: 1.2, capacityFactor: 1.0,
  reserveGB: 5,
};

function stageLayers(L, pp, vpp) {
  // worst stage: ceil(L / (pp·vpp)) layers per virtual chunk, vpp chunks per GPU
  return Math.ceil(L / (pp * vpp)) * vpp;
}

export function activationBytesPerLayer(m, c, isMoe) {
  // bytes stored for backward per layer, per micro-batch, per GPU (BF16 = 2 bytes)
  const t = c.tp, sl = c.seq / c.cp, b = c.microBatch, h = m.hidden;
  const tok = sl * b;
  const w = attnWidths(m);
  const kvDiv = m.mla ? t : Math.min(t, m.kvHeads); // KV heads replicate when TP > KV heads
  const sel = c.recompute === 'selective';
  // h-wide tensors: two norm inputs (residual) + two norm outputs (projection inputs).
  // Selective recompute (Megatron-Core recompute-modules: layernorm, mlp activation) drops the norm outputs.
  const hTerms = 2 * tok * (sel ? 2 : 4) * h / (c.sp ? t : 1);
  // Q, K, V, attention output, plus FlashAttention's fp32 log-sum-exp per head; no T×T score matrix
  const attn = 2 * tok * (w.q / t + w.k / kvDiv + w.v / kvDiv + w.o / t) + 4 * tok * m.heads / t;
  const fTerms = m.swiglu ? (sel ? 2 : 3) : (sel ? 1 : 2); // gate, up, act(gate)*up  |  fc1, gelu
  let mlp;
  if (isMoe) {
    const moe = m.moe;
    const tokLocal = tok / t; // with SP each TP rank dispatches its own token shard
    const pairs = tokLocal * moe.topK * c.capacityFactor * c.moeImbalance;
    const routed = 2 * pairs * fTerms * moe.expertFfn / c.etp;
    const shared = 2 * tokLocal * moe.shared * fTerms * moe.expertFfn;
    const dispatch = 2 * 2 * pairs * h; // permuted input + combine buffer
    mlp = routed + shared + dispatch + 4 * tokLocal * moe.experts; // + router probabilities
  } else {
    mlp = 2 * tok * fTerms * m.ffn / t;
  }
  return hTerms + attn + mlp;
}

export function trainMemory(m, c, gpu) {
  const s = modelStats(m);
  const L = m.layers, t = c.tp, p = c.pp, cp = c.cp, ep = c.ep, etp = c.etp;
  const dp = c.gpus / (t * p * cp);
  const edp = (t * cp * dp) / (ep * etp);
  const lps = stageLayers(L, p, c.schedule === 'interleaved' ? c.vpp : 1);
  const moeFrac = s.nMoe / L;
  const moeLayers = Math.min(lps, Math.ceil(lps * moeFrac));
  const denseLayers = lps - moeLayers;
  // dense parameters on this GPU (attention + dense MLP + shared experts + router), worst stage = first
  const denseParams = (lps * (s.attn + 2 * m.hidden) + denseLayers * s.dense + moeLayers * (s.sharedPerLayer + s.router)) / t;
  const expertParams = moeLayers * s.routedPerLayer / (ep * etp);
  const embedFirst = s.embed / t;
  const headLast = (m.tied ? s.embed : s.head) / t;
  const edgeParams = p === 1 ? embedFirst + (m.tied ? 0 : headLast) : Math.max(embedFirst, headLast);
  const dParams = denseParams + edgeParams;
  const zDense = dp * cp, zExp = edp;
  const shard = (n, z, stage) => (c.zero >= stage ? n / z : n);
  const weights = 2 * (shard(dParams, zDense, 3) + shard(expertParams, zExp, 3));
  const grads = c.gradBytes * (shard(dParams, zDense, 2) + shard(expertParams, zExp, 2));
  const optim = c.optBytes * (shard(dParams, zDense, 1) + shard(expertParams, zExp, 1));
  const gatherBuf = c.zero >= 3 ? 2 * 2 * ((dParams + expertParams) / lps) : 0; // two layers prefetched unsharded
  // activations
  const m_ = c.globalBatch / (dp * c.microBatch);
  let inflight;
  if (p === 1) inflight = 1;
  else if (c.schedule === 'gpipe') inflight = m_;
  else if (c.schedule === 'interleaved') inflight = Math.min(m_, p) * (1 + (p - 1) / (p * c.vpp));
  else inflight = Math.min(m_, p);
  const aDense = activationBytesPerLayer(m, c, false);
  const aMoe = m.moe ? activationBytesPerLayer(m, c, true) : 0;
  const perMb = denseLayers * aDense + moeLayers * aMoe;
  let acts;
  if (c.recompute === 'full') {
    const ckpt = 2 * (c.seq / cp) * c.microBatch * m.hidden / (c.sp ? t : 1);
    acts = lps * ckpt * inflight + Math.max(aDense, aMoe);
  } else {
    acts = perMb * inflight;
  }
  const logits = c.fusedCE ? 0 : (c.seq / cp) * c.microBatch * m.vocab / t * 4 * 2;
  const reserve = c.reserveGB * GB;
  const total = weights + grads + optim + gatherBuf + acts + logits + reserve;
  return { weights, grads, optim, gatherBuf, acts, logits, reserve, total, dp, edp, m: m_, lps, inflight, dParams, expertParams };
}

export function trainFlopsPerToken(m, c) {
  const s = modelStats(m);
  const attn = m.layers * attnFlopsPerTokenFwd(m, c.seq);
  const linearFwd = 2 * s.activeMatmul;
  const model = 3 * (linearFwd + attn); // fwd + 2x bwd
  let recompute = 0;
  if (c.recompute === 'full') recompute = linearFwd + attn;
  // selective recompute only re-runs norms and activation functions: elementwise, no matmul FLOPs
  return { model, hardware: model + recompute, linearFwd, attnFwd: attn, recompute };
}

export function trainStep(m, c, gpu, net = DEFAULT_NET) {
  const t = c.tp, p = c.pp, cp = c.cp, ep = c.ep;
  const mem = trainMemory(m, c, gpu);
  const dp = mem.dp, mb = mem.m;
  const s = modelStats(m);
  const tokens = c.globalBatch * c.seq;
  const f = trainFlopsPerToken(m, c);
  const peak16 = gpu.tflops.bf16 * TB * c.kernelEff;
  const peakLin = (c.precision === 'fp8' && gpu.tflops.fp8 ? gpu.tflops.fp8 : gpu.tflops.bf16) * TB * c.kernelEff;
  const recLin = c.recompute === 'full' ? 1 : 0;
  const linFlops = tokens * f.linearFwd * (3 + recLin);
  const attnFlops = tokens * f.attnFwd * (3 + recLin);
  // MoE imbalance: the busiest GPU sets the pace for the expert share of the FLOPs
  let imbalanceMult = 1;
  if (m.moe && ep > 1) {
    const expShare = (s.nMoe * m.moe.topK * s.expert) / s.activeMatmul;
    imbalanceMult = 1 + expShare * (c.moeImbalance - 1);
  }
  const selPenalty = c.recompute === 'selective' ? 1.02 : 1; // re-running elementwise ops costs memory bandwidth
  // the stage with the most layers sets the pace: 80 layers on 32 stages runs at ceil(80/32)=3 layers per stage
  const v = c.schedule === 'interleaved' ? c.vpp : 1;
  const stageImbalance = p > 1 ? Math.ceil(m.layers / (p * v)) * p * v / m.layers : 1;
  const compute = ((linFlops / peakLin + attnFlops / peak16) / c.gpus) * imbalanceMult * selPenalty * stageImbalance * (1 + (c.otherOverhead ?? 0.08));
  const perMb = compute / mb;
  // bubble
  let bubble = 0;
  if (p > 1) {
    let x = (p - 1) / v * perMb;
    if (c.schedule === 'zb') x /= 3;
    bubble = x;
  }
  // links per axis (Megatron order TP, CP, DP, PP; EP folded inside DP*CP)
  const tpL = groupLink(1, t, gpu, net);
  const cpL = groupLink(t, cp, gpu, net);
  const epL = groupLink(t, ep, gpu, net);
  const dpL = groupLink(t * cp, dp, gpu, net);
  const ppL = groupLink(t * cp * dp, p, gpu, net);
  const sl = c.seq / cp, h = m.hidden;
  const lps = mem.lps;
  const moeLayers = Math.min(lps, Math.ceil(lps * s.nMoe / m.layers));
  // TP: 2 all-reduces fwd + 2 bwd per layer per micro-batch (+2 with full recompute)
  const nTp = 4 + (c.recompute === 'full' ? 2 : 0);
  const tpBytes = sl * c.microBatch * h * 2;
  const tpComm = lps * mb * nTp * collectiveTime('all-reduce', tpBytes, t, tpL.bw, tpL.alpha);
  const tpExposed = tpComm * (1 - c.tpOverlap);
  // CP ring: K,V chunks fwd; K,V + dK,dV bwd
  let cpExposed = 0, cpComm = 0;
  if (cp > 1) {
    const kvBytes = 2 * sl * c.microBatch * kvElemsPerTokenLayer(m) / Math.max(1, Math.min(t, m.kvHeads)) * (m.mla ? 1 : 1);
    const perLayer = (cp - 1) * kvBytes / cpL.bw * 3 + (cp - 1) * cpL.alpha * 3;
    cpComm = lps * mb * perLayer;
    const attnPerLayer = (attnFlops / c.gpus) / (peak16 / 1) / mb / lps;
    cpExposed = c.cpOverlap ? lps * mb * Math.max(0, perLayer - attnPerLayer) : cpComm;
  }
  // EP all-to-all: dispatch + combine, fwd and bwd
  let epComm = 0;
  if (m.moe && ep > 1) {
    const bytes = (sl * c.microBatch / t) * m.moe.topK * h * 2 * c.moeImbalance;
    epComm = moeLayers * mb * 4 * collectiveTime('all-to-all', bytes, ep, epL.bw, epL.alpha);
  }
  const epExposed = epComm * (1 - c.epOverlap);
  // PP: activation fwd + grad bwd per micro-batch at each boundary on the critical path
  let ppComm = 0;
  if (p > 1) {
    const bytes = sl * c.microBatch * h * 2 / (c.sp ? t : 1);
    ppComm = 2 * (mb + p - 1) * collectiveTime('p2p', bytes, 2, ppL.bw, ppL.alpha);
  }
  // DP / ZeRO
  const gBytes = c.gradBytes === 4 ? 4 : 2;
  const dLocal = mem.dParams, eLocal = mem.expertParams;
  const zD = dp * cp, zE = mem.edp;
  const eL = groupLink(t * cp * 1, Math.max(1, zE), gpu, net); // conservative: expert-DP spans like DP
  let dpComm = 0, dpExposed = 0;
  const lastBwd = perMb * 2 / 3;
  if (c.zero <= 1) {
    dpComm = collectiveTime('all-reduce', dLocal * gBytes, zD, dpL.bw, dpL.alpha)
      + collectiveTime('all-reduce', eLocal * gBytes, zE, eL.bw, eL.alpha);
    dpExposed = c.dpOverlap ? Math.max(0, dpComm - lastBwd) : dpComm;
  } else {
    // ZeRO-2: reduce-scatter grads every micro-batch; ZeRO-3 also all-gathers params fwd + bwd
    const rs = collectiveTime('reduce-scatter', dLocal * gBytes, zD, dpL.bw, dpL.alpha)
      + collectiveTime('reduce-scatter', eLocal * gBytes, zE, eL.bw, eL.alpha);
    const ag = collectiveTime('all-gather', dLocal * 2, zD, dpL.bw, dpL.alpha)
      + collectiveTime('all-gather', eLocal * 2, zE, eL.bw, eL.alpha);
    const perMbComm = rs + (c.zero >= 3 ? 2 * ag : 0);
    const stepEnd = c.zero >= 3 ? 0 : ag; // ZeRO-2 gathers updated params once per step
    dpComm = mb * perMbComm + stepEnd;
    dpExposed = c.dpOverlap ? mb * Math.max(0, perMbComm - perMb) + stepEnd * 0.5 : dpComm;
  }
  // optimizer step: memory-bound read/write of local params, grads and states
  const optBytesTouched = mem.weights + mem.grads + 2 * mem.optim;
  const optimizer = optBytesTouched / (gpu.hbmTBs * TB * 0.8);
  const exposed = tpExposed + cpExposed + epExposed + ppComm + dpExposed;
  const step = compute + bubble + exposed + optimizer;
  const tokensPerS = tokens / step;
  const mfu = tokens * f.model / (step * c.gpus * gpu.tflops.bf16 * TB);
  return {
    mem, step, compute, bubble, optimizer, tokensPerS, mfu,
    comm: { tp: tpComm, tpExposed, cp: cpComm, cpExposed, ep: epComm, epExposed, pp: ppComm, dp: dpComm, dpExposed },
    links: { tp: tpL, cp: cpL, ep: epL, dp: dpL, pp: ppL },
    flops: f, tokens, dp, mb,
  };
}

export function validateTrain(m, c, gpu) {
  const errors = [], warns = [];
  const t = c.tp, p = c.pp, cp = c.cp, ep = c.ep;
  const denom = t * p * cp;
  if (c.gpus % denom !== 0) errors.push(`GPU count ${c.gpus} is not divisible by TP×PP×CP = ${denom}.`);
  const dp = c.gpus / denom;
  if (Number.isInteger(dp)) {
    if (c.globalBatch % (dp * c.microBatch) !== 0) errors.push(`Global batch ${c.globalBatch} is not divisible by DP×micro-batch = ${dp * c.microBatch}.`);
    if (m.moe && (t * cp * dp) % (ep * c.etp) !== 0) errors.push(`EP×ETP = ${ep * c.etp} must divide TP×CP×DP = ${t * cp * dp}.`);
  }
  if (m.heads % t !== 0) errors.push(`${m.heads} attention heads are not divisible by TP = ${t}.`);
  if (!m.mla && t > m.kvHeads) warns.push(`TP ${t} > ${m.kvHeads} KV heads: each KV head is replicated on ${t / m.kvHeads} GPUs.`);
  if (m.moe && m.moe.experts % ep !== 0) errors.push(`${m.moe.experts} experts are not divisible by EP = ${ep}.`);
  if (!m.moe && ep > 1) errors.push('EP > 1 needs an MoE model.');
  if (c.schedule === 'interleaved' && m.layers % (p * c.vpp) !== 0) warns.push(`${m.layers} layers do not split evenly into PP×VPP = ${p * c.vpp} chunks; the worst stage sets the pace.`);
  else if (m.layers % p !== 0) warns.push(`${m.layers} layers do not split evenly over ${p} stages.`);
  if (cp > 1 && c.seq % (2 * cp) !== 0) errors.push(`Sequence ${c.seq} must be divisible by 2×CP = ${2 * cp} for load-balanced (zigzag) chunks.`);
  if (t > gpu.domain) warns.push(`TP ${t} spans more than one ${gpu.domain}-GPU NVLink domain: its all-reduces run over the network.`);
  if (Number.isInteger(dp) && p > 1) {
    const mb = c.globalBatch / (dp * c.microBatch);
    if (mb < p) warns.push(`Only ${mb} micro-batches for ${p} stages: the pipeline is mostly bubble.`);
    else if (mb < 4 * p && c.schedule !== 'zb') warns.push(`${mb} micro-batches for ${p} stages: bubble is large (rule of thumb m ≥ 4·PP).`);
  }
  if (c.precision === 'fp8' && !gpu.tflops.fp8) errors.push(`${gpu.name} has no FP8 tensor cores.`);
  if (c.zero >= 2 && p > 1) warns.push('ZeRO-2/3 with pipeline parallelism re-syncs gradients or weights every micro-batch; frameworks usually pair PP with ZeRO-1.');
  return { errors, warns };
}

// Enumerate layouts for a fixed cluster and model. Returns fitting configs sorted by tokens/s.
export function searchTrain(m, base, gpu, net = DEFAULT_NET, limit = 15) {
  const pow2 = (max) => { const a = []; for (let x = 1; x <= max; x *= 2) a.push(x); return a; };
  const tps = pow2(Math.min(64, gpu.domain >= 72 ? 64 : 16)).filter((t) => m.heads % t === 0);
  const pps = [1, 2, 3, 4, 6, 8, 12, 16, 32].filter((p) => p <= m.layers);
  const cps = pow2(16).filter((x) => base.seq % (2 * x) === 0 || x === 1);
  const eps = m.moe ? pow2(m.moe.experts).filter((e) => m.moe.experts % e === 0 && e <= 256) : [1];
  const zeros = [1, 3];
  const recs = ['none', 'selective', 'full'];
  const mbs = [1, 2, 4];
  const scheds = [['1f1b', 1], ['interleaved', 2], ['interleaved', 4]];
  const out = [];
  for (const tp of tps) for (const pp of pps) for (const cp of cps) {
    if (base.gpus % (tp * pp * cp)) continue;
    const dp = base.gpus / (tp * pp * cp);
    for (const ep of eps) {
      if ((tp * cp * dp) % ep) continue;
      for (const zero of zeros) for (const recompute of recs) for (const microBatch of mbs) for (const [schedule, vpp] of scheds) {
        if (pp === 1 && schedule !== '1f1b') continue;
        if (pp > 1 && zero >= 3) continue;
        const c = { ...base, tp, pp, cp, ep, zero, recompute, microBatch, schedule, vpp };
        const v = validateTrain(m, c, gpu);
        if (v.errors.length) continue;
        const r = trainStep(m, c, gpu, net);
        if (r.mem.total > gpu.hbmGB * GB) continue;
        out.push({ c, r });
      }
    }
  }
  out.sort((a, b) => b.r.tokensPerS - a.r.tokensPerS);
  return out.slice(0, limit);
}

// ---------- reliability ----------
// Llama 3: 419 unexpected interruptions in 54 days on 16,384 H100s (arXiv 2407.21783, section 3.3.4).
export const LLAMA3_FAILURES_PER_GPU_HOUR = 419 / (16384 * 54 * 24);

export function reliability({ gpus, failPerGpuHour = LLAMA3_FAILURES_PER_GPU_HOUR, ckptWriteS, restartS, intervalS }) {
  const mtbf = 1 / (failPerGpuHour * gpus) * 3600; // seconds
  const young = Math.sqrt(2 * ckptWriteS * mtbf);
  const tau = intervalS || young;
  // fraction of wall time doing useful work (first-order Young/Daly model)
  const waste = ckptWriteS / tau + (tau / 2 + restartS) / mtbf;
  const goodput = Math.max(0, 1 - waste);
  return { mtbf, young, tau, goodput, waste };
}

// ---------- inference ----------

export const DEFAULT_INFER = {
  tp: 8, pp: 1, ep: false, attnDp: 1, replicas: 1,
  weightBits: 16, kvBits: 16,
  prompt: 2000, output: 500, batch: 64,
  memUtil: 0.9, kernelEff: 0.6, bwEff: 0.8,
  specK: 0, specAccept: 0.7, // speculative decoding draft length and per-token acceptance
};

export function inferMemory(m, c, gpu) {
  const s = modelStats(m);
  const t = c.tp, p = c.pp;
  const group = t * c.attnDp; // GPUs that share the experts
  const wb = c.weightBits / 8 * (c.weightBits < 16 ? 1.0625 : 1); // + group scales for 4/8-bit
  const denseParams = s.total - s.nMoe * s.routedPerLayer;
  const expertParams = s.nMoe * s.routedPerLayer;
  // attention + dense parts: split by TP and PP, replicated over attention-DP
  const weights = wb * (denseParams / (t * p) + expertParams / (group * p));
  const kvTokLayer = kvElemsPerTokenLayer(m) * c.kvBits / 8;
  const kvShard = m.mla ? 1 : Math.min(t, m.kvHeads); // MLA latent is not split by heads
  const kvPerToken = kvTokLayer * Math.ceil(m.layers / p) / kvShard;
  const workspace = 2 * GB + c.batch * m.vocab * 4 / t / c.attnDp; // logits + scratch
  const budget = gpu.hbmGB * GB * c.memUtil;
  const kvBudget = budget - weights - workspace;
  const maxTokens = Math.max(0, kvBudget / kvPerToken);
  const seqTokens = c.prompt + c.output;
  const maxBatch = Math.floor(maxTokens / seqTokens) * c.attnDp;
  return { weights, kvPerToken, workspace, budget, kvBudget, maxTokens, maxBatch, kvShard };
}

export function inferStep(m, c, gpu, net = DEFAULT_NET) {
  const s = modelStats(m);
  const mem = inferMemory(m, c, gpu);
  const t = c.tp, p = c.pp, B = c.batch;
  const bw = gpu.hbmTBs * TB * c.bwEff;
  const peak = gpu.tflops.bf16 * TB * c.kernelEff;
  const peakW = (c.weightBits <= 8 && gpu.tflops.fp8 ? gpu.tflops.fp8 : gpu.tflops.bf16) * TB * c.kernelEff;
  const wb = c.weightBits / 8;
  const group = t * c.attnDp;
  const tpL = groupLink(1, t, gpu, net);
  const epL = groupLink(1, group, gpu, net);
  // decode: one token for each of B sequences (B spread over attnDp groups)
  const avgCtx = c.prompt + c.output / 2;
  const tokensPerStep = c.specK > 0 ? c.specK + 1 : 1;
  const Bg = B / c.attnDp; // sequences per attention group
  // experts touched in a step: expected distinct experts among E given B*k draws
  let expertBytes = 0;
  if (m.moe) {
    const draws = B * tokensPerStep * m.moe.topK;
    const touched = m.moe.experts * (1 - Math.pow(1 - 1 / m.moe.experts, draws));
    expertBytes = s.nMoe * touched * s.expert * wb / (group * p);
  }
  const denseBytes = (s.total - s.nMoe * s.routedPerLayer - s.embed) * wb / (t * p);
  const kvBytes = Bg * avgCtx * mem.kvPerToken * (tokensPerStep > 1 ? 1 : 1);
  const bytes = denseBytes + expertBytes + kvBytes;
  const flops = 2 * s.activeMatmul * Bg * tokensPerStep / (t * p) + 2 * Bg * tokensPerStep * m.layers / p * attnFlopsPerTokenFwd(m, avgCtx) / t;
  const memTime = bytes / bw;
  const computeTime = flops / peakW;
  const perStage = Math.max(memTime, computeTime);
  // TP: 2 all-reduces per layer of the step's hidden states
  const arBytes = Bg * tokensPerStep * m.hidden * 2;
  const tpComm = (m.layers / p) * 2 * collectiveTime('all-reduce', arBytes, t, tpL.bw, tpL.alpha);
  let epComm = 0;
  if (m.moe && c.ep && group > 1) epComm = (s.nMoe / p) * 2 * collectiveTime('all-to-all', Bg * tokensPerStep * m.moe.topK * m.hidden * 2, group, epL.bw, epL.alpha);
  const stage = perStage + tpComm + epComm;
  const stepTime = stage * p; // a token passes every stage in turn
  const accepted = c.specK > 0 ? (1 - Math.pow(c.specAccept, c.specK + 1)) / (1 - c.specAccept) : 1;
  const tpot = stepTime / accepted;
  // prefill for one prompt (compute-bound), spread over the TP group, stages run in sequence
  const pf = 2 * s.activeMatmul * c.prompt + 2 * m.layers * c.prompt * attnFlopsPerTokenFwd(m, c.prompt);
  const ttft = pf / (peakW * t) + (m.layers) * 2 * collectiveTime('all-reduce', c.prompt * m.hidden * 2, t, tpL.bw, tpL.alpha);
  const instanceGpus = t * p * c.attnDp;
  // with p stages, p batches are in flight, so throughput = B per stage time
  const decodeTokS = (p > 1 ? B * accepted / stage : B * accepted / stepTime);
  const bound = memTime >= computeTime ? 'memory' : 'compute';
  return { mem, memTime, computeTime, tpComm, epComm, stepTime, tpot, ttft, decodeTokS, instanceGpus, bound, accepted, bytes, flops };
}

// Requests per second one instance can sustain: GPU time per request = prefill share + decode share.
export function inferCapacity(m, c, gpu, net = DEFAULT_NET) {
  const r = inferStep(m, c, gpu, net);
  const decodePerReq = c.output / r.decodeTokS; // instance-seconds of decode per request at batch B
  const prefillPerReq = r.ttft; // prefill runs on the whole instance
  const rps = 1 / (decodePerReq + prefillPerReq);
  return { ...r, rps };
}
