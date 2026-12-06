// Run: node --test simulations/common/engine.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { MODELS, GPUS } from './presets.js';
import {
  modelStats, collectiveTime, kvElemsPerTokenLayer, trainStep, trainMemory, validateTrain,
  reliability, inferStep, inferMemory, searchTrain, DEFAULT_TRAIN, DEFAULT_INFER, GB,
} from './engine.js';

const near = (x, want, rel) => assert.ok(Math.abs(x - want) / want < rel, `${x} not within ${rel} of ${want}`);

test('parameter counts match published sizes', () => {
  near(modelStats(MODELS['llama3-8b']).total, 8.03e9, 0.01);
  near(modelStats(MODELS['llama3-70b']).total, 70.6e9, 0.01);
  near(modelStats(MODELS['llama3-405b']).total, 405.8e9, 0.01);
  near(modelStats(MODELS['gpt3-175b']).total, 175e9, 0.02);
  const ds = modelStats(MODELS['deepseek-v3']);
  near(ds.total, 671e9, 0.01);
  near(ds.active, 37e9, 0.03);
  const q = modelStats(MODELS['qwen3-235b-a22b']);
  near(q.total, 235e9, 0.01);
  near(q.active, 22e9, 0.03);
  const q3 = modelStats(MODELS['qwen3-30b-a3b']);
  near(q3.total, 30.5e9, 0.01);
  near(q3.active, 3.3e9, 0.04);
});

test('NCCL bus-bandwidth factors', () => {
  // 1 GB all-reduce over 8 ranks at 100 GB/s, no latency: 2*7/8 * 1e9 / 1e11
  near(collectiveTime('all-reduce', 1e9, 8, 1e11), 0.0175, 1e-9);
  near(collectiveTime('all-gather', 1e9, 8, 1e11), 0.00875, 1e-9);
  assert.equal(collectiveTime('all-reduce', 1e9, 1, 1e11), 0);
});

test('KV cache per token', () => {
  const m = MODELS['llama3-70b'];
  assert.equal(kvElemsPerTokenLayer(m) * 2 * m.layers, 327680); // 320 KiB in BF16
  const d = MODELS['deepseek-v3'];
  assert.equal(kvElemsPerTokenLayer(d) * 2 * d.layers, 70272); // MLA latent
});

test('Llama 3 405B production layout fits and lands near the reported MFU', () => {
  // arXiv 2407.21783 Table 4: 16,384 H100, TP8 CP1 PP16 DP128, seq 8192, 16M-token batch, 38-43% BF16 MFU
  const c = { ...DEFAULT_TRAIN, gpus: 16384, tp: 8, pp: 16, cp: 1, seq: 8192, globalBatch: 2048, microBatch: 1, schedule: 'interleaved', vpp: 2, zero: 1 };
  const m = MODELS['llama3-405b'], g = GPUS['H100-SXM'];
  assert.deepEqual(validateTrain(m, c, g).errors, []);
  const r = trainStep(m, c, g);
  assert.ok(r.mfu > 0.33 && r.mfu < 0.5, `MFU ${r.mfu}`);
  // interleaved 1F1B keeps ~1.5·PP micro-batches of activations on stage 0: without recompute it does not fit
  assert.ok(r.mem.total > 80 * GB);
  const f = trainStep(m, { ...c, recompute: 'full' }, g);
  assert.ok(f.mem.total < 80 * GB, `needs ${(f.mem.total / GB).toFixed(1)} GB`);
});

test('ZeRO stages shrink memory in order', () => {
  const m = MODELS['llama3-8b'], g = GPUS['H100-SXM'];
  const base = { ...DEFAULT_TRAIN, gpus: 64, tp: 1, pp: 1, cp: 1, globalBatch: 64 };
  const t = [0, 1, 2, 3].map((zero) => trainMemory(m, { ...base, zero }, g).total);
  assert.ok(t[0] > t[1] && t[1] > t[2] && t[2] > t[3]);
});

test('full recompute cuts activations and adds compute', () => {
  const m = MODELS['llama3-70b'], g = GPUS['H100-SXM'];
  const base = { ...DEFAULT_TRAIN, gpus: 512, tp: 8, pp: 4, globalBatch: 512 };
  const a = trainStep(m, { ...base, recompute: 'none' }, g);
  const b = trainStep(m, { ...base, recompute: 'full' }, g);
  assert.ok(b.mem.acts < a.mem.acts / 4);
  assert.ok(b.compute > a.compute * 1.2);
});

test('Llama 3 failure rate gives about a 3-hour MTBF on 16K GPUs', () => {
  const r = reliability({ gpus: 16384, ckptWriteS: 60, restartS: 600 });
  near(r.mtbf / 3600, 3.09, 0.01);
  assert.ok(r.goodput > 0.8 && r.goodput < 0.98);
});

test('decode is memory-bound at small batch and the 70B fits on 8 H100s', () => {
  const m = MODELS['llama3-70b'], g = GPUS['H100-SXM'];
  const c = { ...DEFAULT_INFER, tp: 8, batch: 8 };
  const r = inferStep(m, c, g);
  assert.equal(r.bound, 'memory');
  assert.ok(inferMemory(m, c, g).maxBatch > 8);
  assert.ok(r.tpot > 0.005 && r.tpot < 0.05, `tpot ${r.tpot}`);
});

test('search returns fitting layouts sorted by throughput', () => {
  const m = MODELS['llama3-70b'], g = GPUS['H100-SXM'];
  const res = searchTrain(m, { ...DEFAULT_TRAIN, gpus: 256, seq: 8192, globalBatch: 512 }, g);
  assert.ok(res.length > 0);
  for (let i = 1; i < res.length; i++) assert.ok(res[i - 1].r.tokensPerS >= res[i].r.tokensPerS);
});
