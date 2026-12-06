// 21.3 Tensor + sequence parallelism: per-layer compute vs all-reduce, memory per GPU, and the NVLink cliff.
import { el, fmt, controls, stats, table, lineChart, stackBar, section, shell, messages } from '../common/ui.js';
import { MODEL_DEFAULTS, GPU_DEFAULTS, NET_DEFAULTS, modelFields, gpuFields, netFields, modelFromState, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { modelStats, activationBytesPerLayer, attnFlopsPerTokenFwd, collectiveTime, groupLink, DEFAULT_TRAIN, GB, TB, inferStep, DEFAULT_INFER } from '../common/engine.js';

const D = { ...MODEL_DEFAULTS, ...GPU_DEFAULTS, ...NET_DEFAULTS, tp: 8, sp: true, seq: 8192, microBatch: 1, tpOverlap: 0, kernelEff: 0.7, smallMatmulPenalty: true, decodeBatch: 32 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Tensor and sequence parallelism — one layer, split', refs: '09.3 §2 (column-then-row split, attention by heads, sequence parallelism, TP in inference), 12.3 (GQA)' });

function fields() {
  return [
    { key: 'tp', label: 'Tensor parallel degree', type: 'select', group: 'Tensor parallel', options: [1, 2, 4, 8, 16, 32, 64].map((x) => [x, String(x)]) },
    { key: 'sp', label: 'Sequence parallelism (shard norms / dropout by token)', type: 'check', group: 'Tensor parallel' },
    { key: 'tpOverlap', label: 'Communication hidden behind GEMMs', type: 'range', min: 0, max: 1, step: 0.1, group: 'Tensor parallel', show: fmt.pct, help: 'Megatron tp-comm-overlap splits GEMMs into chunks so all-gather/reduce-scatter run under them.' },
    { key: 'smallMatmulPenalty', label: 'Thin matmuls run slower', type: 'check', group: 'Tensor parallel', help: 'Splitting shrinks each GEMM; below ~1k columns tensor cores lose efficiency.' },
    { key: 'seq', label: 'Sequence length (training)', type: 'number', min: 128, group: 'Workload' },
    { key: 'microBatch', label: 'Micro-batch', type: 'select', group: 'Workload', options: [1, 2, 4, 8].map((x) => [x, String(x)]) },
    { key: 'decodeBatch', label: 'Decode batch (inference)', type: 'number', min: 1, group: 'Workload' },
    { key: 'kernelEff', label: 'Matmul efficiency', type: 'range', min: 0.3, max: 0.9, step: 0.05, group: 'Workload', show: fmt.pct },
    ...modelFields({ moe: false }), ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); render(); }

function layer(m, gpu, net, t) {
  const st = modelStats(m);
  const tok = s.seq * s.microBatch;
  const linFlops = 2 * (st.attn + st.dense) * tok * 3 / t; // fwd + bwd
  const attnFlops = attnFlopsPerTokenFwd(m, s.seq) * tok * 3 / t;
  const narrow = Math.min(m.ffn / t, m.heads * m.headDim / t);
  const eff = s.kernelEff * (s.smallMatmulPenalty ? Math.min(1, 0.55 + 0.45 * Math.min(1, narrow / 2048)) : 1);
  const compute = (linFlops + attnFlops) / (gpu.tflops.bf16 * TB * eff);
  const link = groupLink(1, t, gpu, net);
  const bytes = tok * m.hidden * 2;
  const comm = 4 * collectiveTime('all-reduce', bytes, t, link.bw, link.alpha);
  const exposed = comm * (1 - s.tpOverlap);
  const weights = 2 * (st.attn + st.dense) / t;
  const acts = activationBytesPerLayer(m, { ...DEFAULT_TRAIN, tp: t, cp: 1, seq: s.seq, microBatch: s.microBatch, sp: s.sp, recompute: 'none' }, false);
  return { compute, comm, exposed, eff: compute / (compute + exposed), weights, acts, link, bytes };
}

function render() {
  const m = modelFromState(s), gpu = gpuFromState(s), net = netFromState(s);
  const errs = [], warns = [];
  if (m.heads % s.tp) errs.push(`${m.heads} query heads cannot be split evenly over TP ${s.tp}.`);
  if (m.ffn % s.tp) errs.push(`FFN size ${m.ffn} is not divisible by TP ${s.tp}.`);
  if (s.tp > m.kvHeads) warns.push(`TP ${s.tp} > ${m.kvHeads} KV heads: each KV head is copied to ${s.tp / m.kvHeads} GPUs (KV projection weights and KV cache are replicated).`);
  if (s.tp > gpu.domain) warns.push(`TP ${s.tp} leaves the ${gpu.domain}-GPU NVLink domain: 4 all-reduces per layer now cross the network.`);
  if (errs.length) { out.replaceChildren(messages(errs, warns)); return; }
  const r = layer(m, gpu, net, s.tp);
  const tps = [1, 2, 4, 8, 16, 32, 64].filter((t) => m.heads % t === 0);
  const rows = tps.map((t) => { const x = layer(m, gpu, net, t); return [String(t), x.link.intra || t === 1 ? 'NVLink' : 'network', fmt.bytes(x.weights * m.layers), fmt.bytes(x.acts), fmt.time(x.compute), fmt.time(x.exposed), fmt.pct(x.eff)]; });
  const curve = [{ name: 'compute per layer (ms)', pts: tps.map((t) => [t, layer(m, gpu, net, t).compute * 1e3]) },
    { name: 'exposed TP comm per layer (ms)', pts: tps.map((t) => [t, layer(m, gpu, net, t).exposed * 1e3]), color: '#e8833a' }];
  const dec = tps.map((t) => { const x = inferStep(m, { ...DEFAULT_INFER, tp: t, batch: s.decodeBatch, prompt: 1000, output: 200 }, gpu, net); return [t, x]; });
  out.replaceChildren(
    messages([], warns),
    section('One transformer layer at this TP (training, forward + backward)', stats([
      ['compute', fmt.time(r.compute)], ['TP all-reduce traffic', `4 × ${fmt.bytes(r.bytes)}`], ['comm time', fmt.time(r.comm)], ['exposed', fmt.time(r.exposed)],
      ['compute share', fmt.pct(r.eff), r.eff < 0.75 ? 'warn' : 'good'], ['weights / GPU (all layers)', fmt.bytes(r.weights * m.layers)], ['activations / layer', fmt.bytes(r.acts)],
    ]), stackBar([['compute', r.compute], ['exposed comm', r.exposed]], 0, fmt.time)),
    section('Compute vs communication as TP grows', lineChart(curve, { xlabel: 'TP degree', ylabel: 'ms per layer', logx: true, yfmt: (y) => y.toFixed(1), marks: [{ x: gpu.domain }] }),
      el('p', { class: 'note', text: 'Compute shrinks as 1/TP; the all-reduce volume per GPU stays ≈ constant. Dashed line: NVLink domain edge.' })),
    section('Every TP degree', table(['TP', 'Link', 'Weights / GPU', 'Activations / layer', 'Compute', 'Exposed comm', 'Compute share'], rows, { highlight: tps.indexOf(s.tp) })),
    section(`Inference decode at batch ${s.decodeBatch}: TP lowers latency until the all-reduces dominate`,
      lineChart([{ name: 'time per output token (ms)', pts: dec.map(([t, x]) => [t, x.tpot * 1e3]) }, { name: 'of which all-reduce (ms)', pts: dec.map(([t, x]) => [t, x.tpComm * 1e3]), color: '#e8833a' }],
        { xlabel: 'TP degree', ylabel: 'ms', logx: true, yfmt: (y) => y.toFixed(1), marks: [{ x: gpu.domain }] })),
  );
}
rebuild(); render();
