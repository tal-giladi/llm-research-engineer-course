// Shared control definitions: model, GPU and network, all editable after picking a preset.
import { GPUS, MODELS } from './presets.js';
import { DEFAULT_NET } from './engine.js';

export const MODEL_DEFAULTS = {
  model: 'llama3-70b', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, ffn: 28672, vocab: 128256,
  swiglu: true, tied: false, experts: 0, topK: 0, shared: 0, expertFfn: 0, firstDense: 0, mla: false,
};
export const GPU_DEFAULTS = { gpu: 'H100-SXM', hbmGB: 80, hbmTBs: 3.35, bf16: 989, fp8: 1979, scaleUpGBs: 450, domain: 8, nicGBs: 50, price: 2.5 };
export const NET_DEFAULTS = { ...DEFAULT_NET };

export function applyModelPreset(s, key) {
  const m = MODELS[key]; if (!m) return;
  Object.assign(s, {
    model: key, layers: m.layers, hidden: m.hidden, heads: m.heads, kvHeads: m.kvHeads, headDim: m.headDim, ffn: m.ffn,
    vocab: m.vocab, swiglu: m.swiglu, tied: m.tied, experts: m.moe ? m.moe.experts : 0, topK: m.moe ? m.moe.topK : 0,
    shared: m.moe ? m.moe.shared : 0, expertFfn: m.moe ? m.moe.expertFfn : 0, firstDense: m.moe ? m.moe.firstDense : 0, mla: !!m.mla,
  });
}

export function applyGpuPreset(s, key) {
  const g = GPUS[key]; if (!g) return;
  Object.assign(s, { gpu: key, hbmGB: g.hbmGB, hbmTBs: g.hbmTBs, bf16: g.tflops.bf16, fp8: g.tflops.fp8 || 0, scaleUpGBs: g.scaleUpGBs, domain: g.domain, nicGBs: g.nicGBs, price: g.defaultPriceHr });
}

export function modelFromState(s) {
  const m = {
    name: MODELS[s.model] ? MODELS[s.model].name : 'custom', layers: s.layers, hidden: s.hidden, heads: s.heads, kvHeads: s.kvHeads,
    headDim: s.headDim, ffn: s.ffn, vocab: s.vocab, swiglu: s.swiglu, tied: s.tied,
  };
  if (s.experts > 0 && s.topK > 0) m.moe = { experts: s.experts, topK: s.topK, shared: s.shared, expertFfn: s.expertFfn, firstDense: s.firstDense };
  if (s.mla && MODELS[s.model] && MODELS[s.model].mla) m.mla = MODELS[s.model].mla;
  return m;
}

export function gpuFromState(s) {
  return {
    name: GPUS[s.gpu] ? GPUS[s.gpu].name : 'custom GPU', hbmGB: s.hbmGB, hbmTBs: s.hbmTBs,
    tflops: { bf16: s.bf16, fp8: s.fp8 || null }, scaleUpGBs: s.scaleUpGBs, domain: s.domain, nicGBs: s.nicGBs,
  };
}

export function netFromState(s) {
  return { scaleUpEff: s.scaleUpEff, scaleOutEff: s.scaleOutEff, alphaUpUs: s.alphaUpUs, alphaOutUs: s.alphaOutUs };
}

export function modelFields({ moe = true } = {}) {
  const g = 'Model';
  const f = [
    { key: 'model', label: 'Preset', type: 'select', group: g, options: Object.entries(MODELS).map(([k, m]) => [k, m.name]) },
    { key: 'layers', label: 'Layers', type: 'number', min: 1, group: g },
    { key: 'hidden', label: 'Hidden size', type: 'number', min: 64, group: g },
    { key: 'heads', label: 'Query heads', type: 'number', min: 1, group: g },
    { key: 'kvHeads', label: 'KV heads (GQA)', type: 'number', min: 1, group: g },
    { key: 'headDim', label: 'Head dim', type: 'number', min: 16, group: g },
    { key: 'ffn', label: 'Dense FFN size', type: 'number', min: 64, group: g },
    { key: 'vocab', label: 'Vocabulary', type: 'number', min: 256, group: g },
    { key: 'swiglu', label: 'SwiGLU MLP (3 matrices)', type: 'check', group: g },
    { key: 'tied', label: 'Tied embeddings', type: 'check', group: g },
  ];
  if (moe) f.push(
    { key: 'experts', label: 'Routed experts (0 = dense)', type: 'number', min: 0, group: 'MoE' },
    { key: 'topK', label: 'Experts per token (top-k)', type: 'number', min: 0, group: 'MoE' },
    { key: 'shared', label: 'Shared experts', type: 'number', min: 0, group: 'MoE' },
    { key: 'expertFfn', label: 'Expert FFN size', type: 'number', min: 0, group: 'MoE' },
    { key: 'firstDense', label: 'Leading dense layers', type: 'number', min: 0, group: 'MoE' },
  );
  return f;
}

export function gpuFields() {
  const g = 'Hardware';
  return [
    { key: 'gpu', label: 'GPU preset', type: 'select', group: g, options: Object.entries(GPUS).map(([k, x]) => [k, x.name]) },
    { key: 'hbmGB', label: 'HBM per GPU (GB)', type: 'number', min: 1, group: g },
    { key: 'hbmTBs', label: 'HBM bandwidth (TB/s)', type: 'number', min: 0.1, group: g },
    { key: 'bf16', label: 'Dense BF16 TFLOPS', type: 'number', min: 1, group: g },
    { key: 'fp8', label: 'Dense FP8 TFLOPS (0 = none)', type: 'number', min: 0, group: g },
    { key: 'scaleUpGBs', label: 'NVLink / scale-up GB/s per direction', type: 'number', min: 1, group: g },
    { key: 'domain', label: 'GPUs per NVLink domain', type: 'number', min: 1, group: g, help: '8 for HGX/DGX servers, 72 for NVL72 racks.' },
    { key: 'nicGBs', label: 'Network GB/s per GPU', type: 'number', min: 1, group: g, help: '400 Gb/s NIC = 50 GB/s; 800 Gb/s = 100 GB/s.' },
    { key: 'price', label: 'Price per GPU-hour ($)', type: 'number', min: 0, step: 0.1, group: g, help: 'Your own contract price; the preset is a placeholder.' },
  ];
}

export function netFields() {
  const g = 'Network efficiency';
  return [
    { key: 'scaleUpEff', label: 'NVLink achieved / peak', type: 'range', min: 0.3, max: 1, step: 0.05, group: g },
    { key: 'scaleOutEff', label: 'Network achieved / peak', type: 'range', min: 0.3, max: 1, step: 0.05, group: g },
    { key: 'alphaUpUs', label: 'NVLink latency per hop (µs)', type: 'number', min: 0, step: 0.5, group: g },
    { key: 'alphaOutUs', label: 'Network latency per hop (µs)', type: 'number', min: 0, step: 0.5, group: g },
  ];
}

// Wire preset selects: picking a preset overwrites the editable fields, then rebuilds controls.
export function presetAware(state, key, rebuild) {
  if (key === 'model') { applyModelPreset(state, state.model); rebuild(); return true; }
  if (key === 'gpu') { applyGpuPreset(state, state.gpu); rebuild(); return true; }
  return false;
}

// Defaults, then presets named in the URL, then any other URL values on top.
import { readParams, urlParams } from './ui.js';
const anyCase = (table, key) => Object.keys(table).find((k) => k.toLowerCase() === String(key).toLowerCase()) || key;
export function initState(defaults) {
  const s = { ...defaults };
  const url = readParams(defaults);
  if ('model' in defaults) url.model = anyCase(MODELS, url.model);
  if ('gpu' in defaults) url.gpu = anyCase(GPUS, url.gpu);
  if ('model' in defaults) applyModelPreset(s, url.model);
  if ('gpu' in defaults) applyGpuPreset(s, url.gpu);
  const q = urlParams(defaults);
  for (const k of Object.keys(defaults)) if (q.has(k) && k !== 'model' && k !== 'gpu') s[k] = url[k];
  if (q.has('model')) s.model = url.model;
  if (q.has('gpu')) s.gpu = url.gpu;
  return s;
}
