// 21.9 Cluster planner: every axis at once, for a training run or an inference deployment.
import { el, fmt, controls, stats, table, messages, stackBar, lineChart, section, shell, paramString } from '../common/ui.js';
import { MODEL_DEFAULTS, GPU_DEFAULTS, NET_DEFAULTS, modelFields, gpuFields, netFields, modelFromState, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { trainStep, validateTrain, searchTrain, reliability, modelStats, inferCapacity, inferMemory, LLAMA3_FAILURES_PER_GPU_HOUR, GB, DEFAULT_TRAIN, DEFAULT_INFER } from '../common/engine.js';

const OPTIMIZERS = { adamw: 12, adamw_bf16: 8, adam8bit: 6, muon: 8, sgdm: 8 };

const D = {
  mode: 'train',
  ...MODEL_DEFAULTS, ...GPU_DEFAULTS, ...NET_DEFAULTS,
  // training
  gpus: 1024, tp: 8, pp: 4, vpp: 2, schedule: 'interleaved', cp: 1, ep: 1, etp: 1, sp: true,
  seq: 8192, microBatch: 1, globalBatch: 1024, totalTokensB: 15000,
  precision: 'bf16', zero: 1, recompute: 'selective', gradBytes: 4, optimizer: 'adamw', fusedCE: true, reserveGB: 5,
  kernelEff: 0.7, tpOverlap: 0, epOverlap: 0, dpOverlap: true, cpOverlap: true, moeImbalance: 1.2, capacityFactor: 1.0,
  ckptStorageGBs: 500, asyncCkpt: true, restartMin: 10, failMult: 1,
  // inference
  itp: 8, ipp: 1, attnDp: 1, iep: false, weightBits: 16, kvBits: 16, prompt: 2000, output: 500, batch: 64,
  memUtil: 0.9, ikernelEff: 0.6, bwEff: 0.8, specK: 0, specAccept: 0.7, targetRps: 20,
};

const s = initState(D);
const { ctl, out } = shell({
  title: 'Cluster planner — all parallelism axes together',
  refs: '07.4, 08.6–08.8, 09.1–09.4, 12.3, 12.4 (planner practice page: 21.9)',
});

const pow2 = (a, b) => { const o = []; for (let x = a; x <= b; x *= 2) o.push([x, String(x)]); return o; };

function fields() {
  const mode = [{ key: 'mode', label: 'What are you planning?', type: 'select', group: 'Mode', options: [['train', 'Training run'], ['infer', 'Inference deployment']] }];
  const common = [...modelFields(), ...gpuFields()];
  if (s.mode === 'infer') return [...mode,
    { key: 'itp', label: 'Tensor parallel (TP)', type: 'select', group: 'Instance layout', options: pow2(1, 64) },
    { key: 'ipp', label: 'Pipeline parallel (PP)', type: 'select', group: 'Instance layout', options: pow2(1, 16) },
    { key: 'attnDp', label: 'Attention data-parallel groups', type: 'select', group: 'Instance layout', options: pow2(1, 64), help: 'Wide-EP serving: attention replicated, experts spread over TP × this.' },
    { key: 'iep', label: 'Experts placed whole on GPUs (EP)', type: 'check', group: 'Instance layout', help: 'Off = each expert split by TP (all-reduce). On = all-to-all.' },
    { key: 'weightBits', label: 'Weight precision', type: 'select', group: 'Precision', options: [[16, 'BF16'], [8, 'FP8 / INT8'], [4, 'INT4 / FP4']] },
    { key: 'kvBits', label: 'KV-cache precision', type: 'select', group: 'Precision', options: [[16, 'BF16'], [8, 'FP8']] },
    { key: 'prompt', label: 'Prompt tokens', type: 'number', min: 1, group: 'Workload' },
    { key: 'output', label: 'Output tokens', type: 'number', min: 1, group: 'Workload' },
    { key: 'batch', label: 'Concurrent sequences per instance', type: 'number', min: 1, group: 'Workload' },
    { key: 'targetRps', label: 'Target requests / second', type: 'number', min: 0, step: 0.5, group: 'Workload' },
    { key: 'specK', label: 'Speculative draft tokens (0 = off)', type: 'range', min: 0, max: 8, group: 'Workload' },
    { key: 'specAccept', label: 'Draft acceptance rate', type: 'range', min: 0.3, max: 0.95, step: 0.05, group: 'Workload' },
    { key: 'memUtil', label: 'GPU memory the server may use', type: 'range', min: 0.5, max: 0.98, step: 0.01, group: 'Efficiency', show: fmt.pct },
    { key: 'ikernelEff', label: 'Matmul efficiency', type: 'range', min: 0.2, max: 0.9, step: 0.05, group: 'Efficiency', show: fmt.pct },
    { key: 'bwEff', label: 'HBM achieved / peak', type: 'range', min: 0.4, max: 0.95, step: 0.05, group: 'Efficiency', show: fmt.pct },
    ...common, ...netFields()];
  return [...mode,
    { key: 'gpus', label: 'GPUs in the job', type: 'number', min: 1, group: 'Cluster' },
    { key: 'seq', label: 'Sequence length', type: 'number', min: 128, group: 'Batch' },
    { key: 'globalBatch', label: 'Global batch (sequences)', type: 'number', min: 1, group: 'Batch' },
    { key: 'microBatch', label: 'Micro-batch per GPU', type: 'select', group: 'Batch', options: pow2(1, 16) },
    { key: 'totalTokensB', label: 'Total training tokens (billions)', type: 'number', min: 1, group: 'Batch' },
    { key: 'tp', label: 'Tensor parallel (TP)', type: 'select', group: 'Parallelism', options: pow2(1, 64) },
    { key: 'sp', label: 'Sequence parallel with TP', type: 'check', group: 'Parallelism' },
    { key: 'cp', label: 'Context parallel (CP)', type: 'select', group: 'Parallelism', options: pow2(1, 32) },
    { key: 'pp', label: 'Pipeline parallel (PP)', type: 'select', group: 'Parallelism', options: [1, 2, 3, 4, 6, 8, 12, 16, 32, 64].map((x) => [x, String(x)]) },
    { key: 'schedule', label: 'Pipeline schedule', type: 'select', group: 'Parallelism', options: [['gpipe', 'GPipe'], ['1f1b', '1F1B'], ['interleaved', 'Interleaved 1F1B'], ['zb', 'Zero-bubble (ZB-H1)']] },
    { key: 'vpp', label: 'Virtual stages per GPU (interleaved)', type: 'select', group: 'Parallelism', options: pow2(1, 8) },
    { key: 'ep', label: 'Expert parallel (EP)', type: 'select', group: 'Parallelism', options: pow2(1, 256) },
    { key: 'etp', label: 'Expert tensor parallel (ETP)', type: 'select', group: 'Parallelism', options: pow2(1, 8) },
    { key: 'precision', label: 'Matmul precision', type: 'select', group: 'Memory & precision', options: [['bf16', 'BF16'], ['fp8', 'FP8 (linear layers)']] },
    { key: 'zero', label: 'ZeRO / FSDP stage', type: 'select', group: 'Memory & precision', options: [[0, '0 — plain DDP'], [1, '1 — shard optimizer'], [2, '2 — + gradients'], [3, '3 — + parameters (FSDP)']] },
    { key: 'recompute', label: 'Activation recompute', type: 'select', group: 'Memory & precision', options: [['none', 'None'], ['selective', 'Selective (norms, activations)'], ['full', 'Full (every layer)']] },
    { key: 'optimizer', label: 'Optimizer state', type: 'select', group: 'Memory & precision', options: [['adamw', 'AdamW, FP32 master + m + v (12 B)'], ['adamw_bf16', 'AdamW, BF16 m and v (8 B)'], ['adam8bit', '8-bit Adam (6 B)'], ['muon', 'Muon, FP32 master + momentum (8 B)'], ['sgdm', 'SGD momentum (8 B)']] },
    { key: 'gradBytes', label: 'Gradient buffer', type: 'select', group: 'Memory & precision', options: [[4, 'FP32 (4 B)'], [2, 'BF16 (2 B)']] },
    { key: 'fusedCE', label: 'Fused linear cross-entropy', type: 'check', group: 'Memory & precision' },
    { key: 'reserveGB', label: 'CUDA context + NCCL + fragmentation (GB)', type: 'number', min: 0, group: 'Memory & precision' },
    { key: 'kernelEff', label: 'Matmul efficiency', type: 'range', min: 0.3, max: 0.9, step: 0.05, group: 'Efficiency', show: fmt.pct },
    { key: 'dpOverlap', label: 'Overlap DP gradient sync with backward', type: 'check', group: 'Efficiency' },
    { key: 'cpOverlap', label: 'Overlap CP ring with attention', type: 'check', group: 'Efficiency' },
    { key: 'tpOverlap', label: 'TP communication hidden', type: 'range', min: 0, max: 1, step: 0.1, group: 'Efficiency', show: fmt.pct },
    { key: 'epOverlap', label: 'EP all-to-all hidden', type: 'range', min: 0, max: 1, step: 0.1, group: 'Efficiency', show: fmt.pct },
    { key: 'moeImbalance', label: 'Busiest expert GPU / average', type: 'range', min: 1, max: 3, step: 0.05, group: 'Efficiency' },
    { key: 'capacityFactor', label: 'Expert capacity factor', type: 'range', min: 1, max: 2, step: 0.05, group: 'Efficiency' },
    { key: 'ckptStorageGBs', label: 'Checkpoint storage write GB/s', type: 'number', min: 1, group: 'Reliability' },
    { key: 'asyncCkpt', label: 'Asynchronous checkpointing', type: 'check', group: 'Reliability' },
    { key: 'restartMin', label: 'Detect + restart + reload (min)', type: 'number', min: 0, group: 'Reliability' },
    { key: 'failMult', label: 'Failure rate × Llama 3 rate', type: 'range', min: 0.25, max: 4, step: 0.25, group: 'Reliability' },
    ...common, ...netFields()];
}

function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(key) { if (presetAware(s, key, rebuild)) { render(); return; } if (key === 'mode') rebuild(); render(); }

function trainCfg() {
  return { ...DEFAULT_TRAIN, gpus: s.gpus, tp: s.tp, pp: s.pp, vpp: s.vpp, schedule: s.schedule, cp: s.cp, ep: s.ep, etp: s.etp, sp: s.sp,
    seq: s.seq, microBatch: s.microBatch, globalBatch: s.globalBatch, precision: s.precision, zero: s.zero, recompute: s.recompute,
    gradBytes: s.gradBytes, optBytes: OPTIMIZERS[s.optimizer], fusedCE: s.fusedCE, reserveGB: s.reserveGB, kernelEff: s.kernelEff,
    tpOverlap: s.tpOverlap, epOverlap: s.epOverlap, dpOverlap: s.dpOverlap, cpOverlap: s.cpOverlap, moeImbalance: s.moeImbalance, capacityFactor: s.capacityFactor };
}

function layoutTable(r, c, gpu) {
  const L = r.links;
  const row = (axis, deg, link, what) => [axis, String(deg), deg > 1 ? (link.intra ? `NVLink (${link.span} GPUs ≤ ${gpu.domain})` : `network (spans ${link.span} GPUs)`) : '—', deg > 1 ? fmt.bytes(link.bw) + '/s' : '—', what];
  return table(['Axis', 'Degree', 'Group runs over', 'Bandwidth / GPU', 'Communication'], [
    row('Tensor (TP)', c.tp, L.tp, c.sp ? '2 all-gather + 2 reduce-scatter per layer, fwd and bwd' : '2 all-reduce per layer, fwd and bwd'),
    row('Context (CP)', c.cp, L.cp, 'K/V ring per layer'),
    row('Expert (EP)', c.ep, L.ep, '4 all-to-all per MoE layer'),
    row('Data (DP)', r.dp, L.dp, ['all-reduce grads once per step', 'all-reduce grads once per step', 'reduce-scatter grads per micro-batch', 'all-gather params + reduce-scatter grads per micro-batch'][c.zero]),
    row('Pipeline (PP)', c.pp, L.pp, 'send activations / gradients between stages'),
  ]);
}

function renderTrain() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s), c = trainCfg();
  const v = validateTrain(m, c, gpu);
  const ms = modelStats(m);
  const head = section('Model', el('dl', { class: 'kv' },
    el('dt', { text: 'Parameters' }), el('dd', { text: `${fmt.num(ms.total)} total, ${fmt.num(ms.active)} active per token` }),
    el('dt', { text: 'Tokens per step' }), el('dd', { text: fmt.num(c.globalBatch * c.seq) }),
  ));
  if (v.errors.length) { out.replaceChildren(messages(v.errors, v.warns), head); return; }
  const r = trainStep(m, c, gpu, net);
  const fits = r.mem.total <= gpu.hbmGB * GB;
  if (r.mem.total > gpu.hbmGB * GB) v.errors.push(`Needs ${fmt.bytes(r.mem.total)} per GPU on the worst pipeline stage; the GPU has ${gpu.hbmGB} GB.`);
  // reliability
  const ckptBytes = ms.total * (2 + c.optBytes);
  const ckptS = s.asyncCkpt ? ckptBytes / (s.gpus * 20 * GB) : ckptBytes / (s.ckptStorageGBs * GB);
  const rel = reliability({ gpus: s.gpus, failPerGpuHour: LLAMA3_FAILURES_PER_GPU_HOUR * s.failMult, ckptWriteS: ckptS, restartS: s.restartMin * 60 });
  const totalTok = s.totalTokensB * 1e9;
  const wall = totalTok / r.tokensPerS / rel.goodput;
  const gpuH = wall / 3600 * s.gpus;
  const mem = r.mem;
  const memBar = stackBar([
    ['weights', mem.weights], ['gradients', mem.grads], ['optimizer', mem.optim], ['ZeRO-3 gather buffers', mem.gatherBuf],
    ['activations', mem.acts], ['logits', mem.logits], ['reserve', mem.reserve]], gpu.hbmGB * GB);
  const cm = r.comm;
  const timeBar = stackBar([
    ['compute', r.compute], ['pipeline bubble', r.bubble], ['TP comm', cm.tpExposed], ['CP comm', cm.cpExposed], ['EP all-to-all', cm.epExposed],
    ['PP send/recv', cm.pp], ['DP sync', cm.dpExposed], ['optimizer step', r.optimizer]], 0, fmt.time);
  const share = el('p', { class: 'note' }, 'Scenario link parameters: ', el('code', { text: '?' + paramString(s, ['mode', 'model', 'gpu', 'gpus', 'tp', 'pp', 'vpp', 'schedule', 'cp', 'ep', 'seq', 'globalBatch', 'microBatch', 'zero', 'recompute', 'precision']) }));
  const results = el('div');
  const searchBtn = el('button', { text: 'Find the fastest layouts that fit', onclick: () => {
    const res = searchTrain(m, c, gpu, net, 15);
    const rows = res.map(({ c: x, r: y }, i) => [
      `${x.tp}/${x.cp}/${x.ep}/${y.dp}/${x.pp}`, x.schedule === 'interleaved' ? `int. v=${x.vpp}` : x.schedule, `ZeRO-${x.zero}`, x.recompute, String(x.microBatch),
      fmt.bytes(y.mem.total), fmt.time(y.step), fmt.pct(y.mfu), fmt.num(y.tokensPerS),
      el('button', { class: 'ghost', text: 'load', onclick: () => { Object.assign(s, { tp: x.tp, cp: x.cp, ep: x.ep, pp: x.pp, schedule: x.schedule, vpp: x.vpp, zero: x.zero, recompute: x.recompute, microBatch: x.microBatch }); rebuild(); render(); } }),
    ]);
    results.replaceChildren(res.length ? table(['TP/CP/EP/DP/PP', 'Schedule', 'Sharding', 'Recompute', 'Micro-batch', 'Memory/GPU', 'Step', 'MFU', 'Tokens/s', ''], rows)
      : el('p', { class: 'msg err', text: 'No layout fits. Add GPUs, shorten the sequence, or use a GPU with more memory.' }));
  } });
  out.replaceChildren(
    messages(v.errors, v.warns),
    section('Verdict', stats([
      ['fits in memory', fits ? 'yes' : 'no', fits ? 'good' : 'bad'],
      ['memory / GPU (worst stage)', fmt.bytes(mem.total), fits ? '' : 'bad'],
      ['step time', fmt.time(r.step)],
      ['tokens / s (cluster)', fmt.num(r.tokensPerS)],
      ['MFU (vs BF16 peak)', fmt.pct(r.mfu), r.mfu < 0.25 ? 'warn' : ''],
      ['micro-batches / step', String(r.mb)],
      ['cluster MTBF', fmt.time(rel.mtbf)],
      ['goodput after failures', fmt.pct(rel.goodput), rel.goodput < 0.85 ? 'warn' : ''],
      ['wall time for the run', fmt.time(wall)],
      ['GPU-hours', fmt.num(gpuH)],
      ['cost at your price', fmt.money(gpuH * s.price)],
    ])),
    section('Memory per GPU (first pipeline stage)', memBar),
    section('Where one step goes (exposed time on the critical path)', timeBar,
      el('p', { class: 'note', text: `Total communication before overlap: TP ${fmt.time(cm.tp)}, CP ${fmt.time(cm.cp)}, EP ${fmt.time(cm.ep)}, DP ${fmt.time(cm.dp)}.` })),
    section('Rank layout (Megatron order: TP innermost, then CP, DP, PP)', layoutTable(r, c, gpu)),
    section('Checkpointing', el('dl', { class: 'kv' },
      el('dt', { text: 'Full checkpoint (weights + optimizer)' }), el('dd', { text: fmt.bytes(ckptBytes) }),
      el('dt', { text: 'Training blocked per checkpoint' }), el('dd', { text: fmt.time(ckptS) + (s.asyncCkpt ? ' (copy to host memory; upload runs in the background)' : '') }),
      el('dt', { text: 'Optimal interval (Young/Daly)' }), el('dd', { text: fmt.time(rel.young) }),
      el('dt', { text: 'Expected failures during the run' }), el('dd', { text: (wall / rel.mtbf).toFixed(0) }))),
    section('Search', el('p', { class: 'note', text: 'Tries TP, PP, CP, EP, ZeRO 1/3, recompute, micro-batch and schedule for this GPU count and batch; keeps what fits; ranks by tokens/s.' }), searchBtn, results),
    head, share,
  );
}

function inferCfg() {
  return { ...DEFAULT_INFER, tp: s.itp, pp: s.ipp, attnDp: s.attnDp, ep: s.iep, weightBits: s.weightBits, kvBits: s.kvBits, prompt: s.prompt, output: s.output,
    batch: s.batch, memUtil: s.memUtil, kernelEff: s.ikernelEff, bwEff: s.bwEff, specK: s.specK, specAccept: s.specAccept };
}

function renderInfer() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s), c = inferCfg();
  const errs = [], warns = [];
  if (m.heads % c.tp) errs.push(`${m.heads} heads are not divisible by TP ${c.tp}.`);
  if (c.tp * c.attnDp > gpu.domain) warns.push(`TP × attention-DP = ${c.tp * c.attnDp} is larger than the ${gpu.domain}-GPU NVLink domain: collectives cross the network every layer.`);
  if (!m.moe && c.attnDp > 1) warns.push('Attention data-parallel only helps MoE models (it spreads the experts). For a dense model use more replicas instead.');
  if (c.kvBits === 8 && !gpu.tflops.fp8) warns.push('This GPU has no FP8 support; FP8 KV cache would be emulated.');
  const mem = inferMemory(m, c, gpu);
  if (mem.kvBudget <= 0) errs.push(`Weights alone need ${fmt.bytes(mem.weights)} per GPU; the usable budget is ${fmt.bytes(mem.budget)}. Raise TP/PP or quantize.`);
  if (errs.length) { out.replaceChildren(messages(errs, warns)); return; }
  if (c.batch > mem.maxBatch) warns.push(`Batch ${c.batch} needs more KV cache than fits: at most ${mem.maxBatch} sequences of ${c.prompt + c.output} tokens. The server would queue or preempt.`);
  const r = inferCapacity(m, c, gpu, net);
  const instances = s.targetRps > 0 ? Math.ceil(s.targetRps / r.rps) : 1;
  const gpusTotal = instances * r.instanceGpus;
  const costPerM = (r.instanceGpus * s.price / 3600) / r.decodeTokS * 1e6;
  const kvUsed = Math.min(c.batch, mem.maxBatch) / c.attnDp * (c.prompt + c.output) * mem.kvPerToken;
  const sweep = [];
  for (let b = 1; b <= Math.max(2, mem.maxBatch); b = b < 8 ? b + 1 : Math.ceil(b * 1.4)) {
    const x = inferCapacity(m, { ...c, batch: b }, gpu, net);
    sweep.push([b, x.decodeTokS, x.tpot]);
  }
  out.replaceChildren(
    messages([], warns),
    section('Verdict', stats([
      ['GPUs per instance', String(r.instanceGpus)],
      ['max sequences that fit', String(mem.maxBatch), c.batch > mem.maxBatch ? 'bad' : ''],
      ['time to first token', fmt.time(r.ttft)],
      ['time per output token', fmt.time(r.tpot)],
      ['tokens / s per user', (1 / r.tpot).toFixed(1)],
      ['decode tokens / s per instance', fmt.num(r.decodeTokS)],
      ['decode step is', r.bound + '-bound'],
      ['requests / s per instance', r.rps.toFixed(2)],
      ['instances for target', String(instances)],
      ['GPUs for target', String(gpusTotal)],
      ['$ per 1M output tokens', fmt.money(costPerM)],
    ])),
    section('Memory per GPU', stackBar([['weights', mem.weights], ['KV cache at this batch', kvUsed], ['workspace', mem.workspace], ['free for more KV', Math.max(0, mem.kvBudget - kvUsed)]], gpu.hbmGB * GB)),
    section('Batch size trade-off: throughput against per-user speed',
      lineChart([{ name: 'instance tokens/s', pts: sweep.map(([b, t]) => [b, t]) }], { xlabel: 'concurrent sequences', ylabel: 'tokens/s', yfmt: (y) => fmt.num(y), marks: [{ x: Math.min(c.batch, sweep[sweep.length - 1][0]) }] }),
      lineChart([{ name: 'time per output token (ms)', pts: sweep.map(([b, , t]) => [b, t * 1e3]), color: '#e8833a' }], { xlabel: 'concurrent sequences', ylabel: 'ms / token', yfmt: (y) => y.toFixed(0), marks: [{ x: Math.min(c.batch, sweep[sweep.length - 1][0]) }] })),
    section('Decode step breakdown (per pipeline stage)', el('dl', { class: 'kv' },
      el('dt', { text: 'HBM read time' }), el('dd', { text: fmt.time(r.memTime) + ` (${fmt.bytes(r.bytes)} per GPU)` }),
      el('dt', { text: 'Compute time' }), el('dd', { text: fmt.time(r.computeTime) }),
      el('dt', { text: 'TP all-reduces' }), el('dd', { text: fmt.time(r.tpComm) }),
      el('dt', { text: 'EP all-to-all' }), el('dd', { text: fmt.time(r.epComm) }),
      el('dt', { text: 'Tokens accepted per step' }), el('dd', { text: r.accepted.toFixed(2) }))),
  );
}

function render() { if (s.mode === 'infer') renderInfer(); else renderTrain(); }
rebuild();
render();
