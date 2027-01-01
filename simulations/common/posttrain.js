// Memory model for post-training: SFT, reward-model training, DPO, PPO and GRPO (educational model).
// Pure functions, no DOM. Units: bytes. Tested by posttrain.test.mjs.
//
// Each method keeps a different set of models on the GPU. A trained model costs weights + gradients +
// optimizer state; a frozen one costs weights only. One iteration runs in phases (generate, score,
// update), and the peak is the largest phase.

import { modelStats, activationBytesPerLayer, kvElemsPerTokenLayer, GB } from './engine.js';

export const METHODS = {
  sft: 'SFT', rm: 'Reward-model training', dpo: 'DPO', grpo: 'GRPO', ppo: 'PPO',
};

// Order fixes the colours in the page.
export const PARTS = ['policy weights', 'policy gradients + optimizer', 'reference model', 'reward model', 'value model weights',
  'value gradients + optimizer', 'generator copy', 'working memory', 'reserve'];

// bytes per trainable parameter: [weights used in the forward, gradients, optimizer]
export const TRAIN_DTYPES = {
  fp32: [4, 4, 8], // FP32 weights under autocast, AdamW m and v
  mixed: [2, 4, 12], // BF16 copy + FP32 master, m, v; FP32 gradient buffer (22.2 and 22.9)
  bf16: [2, 2, 4], // everything in BF16
};

export const DEFAULT_POST = {
  method: 'ppo',
  tuning: 'full', // full | lora | qlora
  loraRank: 16,
  trainDtype: 'mixed',
  frozenBits: 16, // reference and reward model
  dpoRef: 'resident', // resident | precomputed
  grpoRef: false, // GRPO with a KL term against a reference model
  grpoScorer: 'verifier', // verifier | rm
  valueMode: 'separate', // separate | shared (a value head on the policy)
  generator: 'shared', // shared | copy | separate
  genGpus: 1,
  offload: false, // move models a phase does not use to CPU RAM
  gpus: 1, sharding: 'none', // none | fsdp
  promptTok: 512, answerTok: 512,
  microBatch: 1, // sequences per backward (pairs for DPO and reward-model training)
  genBatch: 16, // answers generated at once per GPU
  recompute: 'full',
  fusedCE: true,
  reserveGB: 5,
};

// Trainable parameters of LoRA on every attention and MLP projection: r·(in + out) each.
export function loraParams(m, r) {
  const h = m.hidden;
  let attn;
  if (m.mla) {
    const { qLoraRank: q, kvLoraRank: kv, ropeDim: rd, nopeDim: n, vDim: v } = m.mla;
    attn = (h + q) + (q + m.heads * (n + rd)) + (h + kv + rd) + (kv + m.heads * (n + v)) + (m.heads * v + h);
  } else {
    attn = 2 * (h + m.heads * m.headDim) + 2 * (h + m.kvHeads * m.headDim);
  }
  const mats = m.swiglu ? 3 : 2;
  const nMoe = m.moe ? m.layers - m.moe.firstDense : 0;
  const mlp = (m.layers - nMoe) * mats * (h + m.ffn)
    + (m.moe ? nMoe * (m.moe.experts + m.moe.shared) * mats * (h + m.moe.expertFfn) : 0);
  return r * (m.layers * attn + mlp);
}

// A reward or value model replaces the LM head with one scalar output.
function paramCount(m, scalarHead) {
  const s = modelStats(m);
  return scalarHead ? s.total - s.head : s.total;
}

// Frozen weights. 4- and 8-bit formats quantize the linear layers; embeddings and LM head stay in BF16.
export function frozenBytes(m, bits, scalarHead = false) {
  const n = paramCount(m, scalarHead);
  if (bits >= 16) return n * bits / 8;
  const s = modelStats(m);
  const keep = s.embed + (scalarHead ? 0 : s.head);
  return (n - keep) * bits / 8 * 1.0625 + keep * 2; // + scales per group, as in the 22.9 model
}

export function trainedBytes(m, c, scalarHead = false) {
  const [w, g, o] = TRAIN_DTYPES[c.trainDtype];
  if (c.tuning === 'full') {
    const n = paramCount(m, scalarHead);
    return { trainable: n, weights: n * w, state: n * (g + o) };
  }
  const n = loraParams(m, c.loraRank);
  const base = frozenBytes(m, c.tuning === 'qlora' ? 4 : 16, scalarHead);
  return { trainable: n, weights: base + n * 4, state: n * 12 }; // adapters in FP32: 4 + (4 + 8)
}

// Activations kept for one backward over `seqs` sequences.
export function backwardBytes(m, c, seqs, withLogits) {
  const a = { tp: 1, cp: 1, etp: 1, sp: false, capacityFactor: 1, moeImbalance: 1, seq: c.promptTok + c.answerTok, microBatch: seqs, recompute: c.recompute };
  const dense = activationBytesPerLayer(m, a, false);
  const moe = m.moe ? activationBytesPerLayer(m, a, true) : 0;
  const nMoe = m.moe ? m.layers - m.moe.firstDense : 0;
  const acts = c.recompute === 'full'
    ? m.layers * 2 * a.seq * seqs * m.hidden + Math.max(nMoe < m.layers ? dense : 0, moe)
    : (m.layers - nMoe) * dense + nMoe * moe;
  return acts + (withLogits && !c.fusedCE ? 2 * 4 * a.seq * seqs * m.vocab : 0);
}

// A forward without gradients keeps about one layer alive.
function forwardBytes(m, c, seqs) {
  return backwardBytes({ ...m, layers: 1, moe: m.moe ? { ...m.moe, firstDense: 0 } : undefined }, { ...c, recompute: 'none', fusedCE: true }, seqs, false);
}

export function kvCacheBytes(m, c) {
  return c.genBatch * (c.promptTok + c.answerTok) * kvElemsPerTokenLayer(m) * 2 * m.layers;
}

// policy: the model being trained. rm: architecture of the reward model and of the value model.
export function postTrainMemory(policy, rm, cfg) {
  const c = { ...DEFAULT_POST, ...cfg };
  const fsdp = c.sharding === 'fsdp' && c.gpus > 1;
  const div = fsdp ? c.gpus : 1;
  const adapters = c.tuning !== 'full';
  const isRL = c.method === 'ppo' || c.method === 'grpo';
  const main = c.method === 'rm' ? rm : policy;
  const scalar = c.method === 'rm';
  const pol = trainedBytes(main, c, scalar);

  // which extra models exist
  const wantsRef = c.method === 'ppo' || (c.method === 'dpo' && c.dpoRef === 'resident') || (c.method === 'grpo' && c.grpoRef);
  const refIsBase = wantsRef && adapters; // switch the adapters off and the frozen base is the reference
  const hasRef = wantsRef && !refIsBase;
  const hasRM = c.method === 'ppo' || (c.method === 'grpo' && c.grpoScorer === 'rm');
  const hasValue = c.method === 'ppo' && c.valueMode === 'separate';
  const val = hasValue ? trainedBytes(rm, c, true) : { trainable: 0, weights: 0, state: 0 };
  const genCopy = isRL && c.generator !== 'shared' ? frozenBytes(policy, 16) : 0;

  const held = {
    'policy weights': pol.weights / div,
    'policy gradients + optimizer': pol.state / div,
    'reference model': hasRef ? frozenBytes(policy, c.frozenBits) / div : 0,
    'reward model': hasRM ? frozenBytes(rm, c.frozenBits, true) / div : 0,
    'value model weights': val.weights / div,
    'value gradients + optimizer': val.state / div,
    'generator copy': c.generator === 'copy' ? genCopy / div : 0,
  };

  // FSDP gathers whole layers before using them: two in flight, in BF16
  const gather = (m) => (fsdp ? 2 * 2 * modelStats(m).total / m.layers : 0);
  const seqsPerStep = c.microBatch * (c.method === 'dpo' || c.method === 'rm' ? 2 : 1); // chosen + rejected
  const phases = [];
  const phase = (name, uses, work) => {
    const segs = PARTS.map((p) => {
      if (p === 'working memory') return [p, work];
      if (p === 'reserve') return [p, c.reserveGB * GB];
      return [p, !c.offload || uses.includes(p) ? held[p] : 0];
    });
    phases.push({ name, segs, total: segs.reduce((a, [, v]) => a + v, 0) });
  };

  const P = 'policy weights', PS = 'policy gradients + optimizer', REF = 'reference model', RM = 'reward model';
  const V = 'value model weights', VS = 'value gradients + optimizer', GEN = 'generator copy';
  const kv = isRL ? kvCacheBytes(policy, c) : 0;
  if (isRL) {
    if (c.generator !== 'separate') phase('1. Generate answers', c.generator === 'copy' ? [GEN] : [P], kv + (c.generator === 'copy' ? 0 : gather(policy)));
    const scorers = [[policy, true], [rm, hasRM || hasValue]].filter(([, on]) => on).map(([m]) => forwardBytes(m, c, c.microBatch) + gather(m));
    phase('2. Score answers', [P, REF, RM, V], Math.max(...scorers));
    phase('3. Update the policy', [P, PS], backwardBytes(policy, c, seqsPerStep, true) + gather(policy));
    if (hasValue) phase('4. Update the value model', [V, VS], backwardBytes(rm, c, seqsPerStep, false) + gather(rm));
  } else {
    phase('Training step', [P, PS, REF], backwardBytes(main, c, seqsPerStep, !scalar) + (hasRef ? forwardBytes(policy, c, seqsPerStep) : 0) + gather(main));
  }

  const peak = phases.reduce((a, b) => (b.total > a.total ? b : a));
  const heldTotal = Object.values(held).reduce((a, b) => a + b, 0);
  const genKv = kv * c.gpus; // the engine writes the answers for every training GPU
  const generatorGpu = isRL && c.generator === 'separate'
    ? { weights: genCopy / c.genGpus, kv: genKv / c.genGpus, reserve: c.reserveGB * GB, total: (genCopy + genKv) / c.genGpus + c.reserveGB * GB } : null;
  const models = [
    { name: scalar ? 'Reward model (trained)' : 'Policy', role: 'trained', bytes: pol.weights + pol.state, trainable: pol.trainable },
    wantsRef && { name: 'Reference', role: refIsBase ? 'the policy with adapters off' : 'frozen', bytes: hasRef ? frozenBytes(policy, c.frozenBits) : 0, trainable: 0 },
    hasRM && { name: 'Reward model', role: 'frozen', bytes: frozenBytes(rm, c.frozenBits, true), trainable: 0 },
    hasValue && { name: 'Value model', role: 'trained', bytes: val.weights + val.state, trainable: val.trainable },
    genCopy > 0 && { name: 'Generator copy', role: c.generator === 'copy' ? 'frozen, same GPUs' : 'frozen, separate GPUs', bytes: genCopy, trainable: 0 },
  ].filter(Boolean);
  return { phases, peak, held, heldTotal, hostBytes: c.offload ? heldTotal * c.gpus : 0, kv, generatorGpu, models, cfg: c };
}

// Smallest power-of-two FSDP group whose peak phase fits. null if none up to `max` does.
export function smallestGroup(policy, rm, cfg, hbmGB, max = 1024) {
  for (let n = 1; n <= max; n *= 2) {
    const r = postTrainMemory(policy, rm, { ...cfg, gpus: n, sharding: n > 1 ? 'fsdp' : 'none' });
    if (r.peak.total <= hbmGB * GB) return n;
  }
  return null;
}
