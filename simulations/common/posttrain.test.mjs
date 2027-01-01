// Run: node --test simulations/common/posttrain.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { MODELS } from './presets.js';
import { modelStats, GB } from './engine.js';
import { postTrainMemory, smallestGroup, loraParams, frozenBytes, kvCacheBytes, DEFAULT_POST } from './posttrain.js';

const near = (x, want, rel) => assert.ok(Math.abs(x - want) / want < rel, `${x} not within ${rel} of ${want}`);
const m8 = MODELS['llama3-8b'], m70 = MODELS['llama3-70b'];
const run = (c, p = m8, r = m8) => postTrainMemory(p, r, c);

test('PPO in FP32 matches the 40 bytes per parameter of lesson 15.2', () => {
  // policy 16 + value 16 + reference 4 + reward 4; slightly less here because scalar heads drop the LM head
  const r = run({ method: 'ppo', trainDtype: 'fp32', frozenBits: 32 });
  const { total, head } = modelStats(m8);
  near(r.heldTotal, 40 * total - 20 * head, 1e-9);
});

test('each method holds the right models', () => {
  const names = (c) => run(c).models.map((m) => m.name);
  assert.deepEqual(names({ method: 'sft' }), ['Policy']);
  assert.deepEqual(names({ method: 'dpo' }), ['Policy', 'Reference']);
  assert.deepEqual(names({ method: 'dpo', dpoRef: 'precomputed' }), ['Policy']);
  assert.deepEqual(names({ method: 'grpo' }), ['Policy']);
  assert.deepEqual(names({ method: 'grpo', grpoRef: true, grpoScorer: 'rm' }), ['Policy', 'Reference', 'Reward model']);
  assert.deepEqual(names({ method: 'ppo' }), ['Policy', 'Reference', 'Reward model', 'Value model']);
  assert.deepEqual(names({ method: 'ppo', valueMode: 'shared' }), ['Policy', 'Reference', 'Reward model']);
});

test('LoRA parameter count matches a hand computation', () => {
  // Llama 8B, r=16: per layer q,o (4096+4096), k,v (4096+1024), 3 MLP matrices (4096+14336)
  assert.equal(loraParams(m8, 16), 16 * 32 * (2 * 8192 + 2 * 5120 + 3 * 18432));
});

test('with LoRA the reference costs nothing', () => {
  const r = run({ method: 'dpo', tuning: 'lora' });
  assert.equal(r.held['reference model'], 0);
  assert.equal(r.models.find((m) => m.name === 'Reference').bytes, 0);
});

test('4-bit weights keep embeddings and head in BF16', () => {
  const s = modelStats(m8);
  assert.ok(frozenBytes(m8, 4) > 0.5 * s.total && frozenBytes(m8, 4) < frozenBytes(m8, 8));
  assert.equal(frozenBytes(m8, 16), 2 * s.total);
});

test('KV cache: 16 answers of 1,024 tokens on Llama 8B', () => {
  assert.equal(kvCacheBytes(m8, DEFAULT_POST), 16 * 1024 * 2 * 8 * 128 * 2 * 32);
});

test('offload lowers the peak to the largest single phase and moves the rest to the host', () => {
  const a = run({ method: 'ppo' }), b = run({ method: 'ppo', offload: true });
  assert.ok(b.peak.total < a.peak.total * 0.55);
  assert.ok(b.hostBytes > 0 && a.hostBytes === 0);
});

test('FSDP shrinks memory and the smallest group fits', () => {
  const c = { method: 'ppo' };
  const n = smallestGroup(m8, m8, c, 80);
  assert.ok(n > 1);
  assert.ok(run({ ...c, gpus: n, sharding: 'fsdp' }).peak.total <= 80 * GB);
  assert.ok(run({ ...c, gpus: n / 2, sharding: n > 2 ? 'fsdp' : 'none' }).peak.total > 80 * GB);
  assert.ok(smallestGroup(m70, m70, c, 80) > n);
});

test('a separate engine holds the KV cache of every training GPU', () => {
  const r = run({ method: 'grpo', generator: 'separate', gpus: 4, sharding: 'fsdp', genGpus: 2 });
  near(r.generatorGpu.kv, 2 * r.kv, 1e-9);
  assert.ok(r.phases.every((p) => !p.name.includes('Generate')));
});

test('DPO backpropagates two sequences per pair', () => {
  const work = (r) => r.peak.segs.find(([p]) => p === 'working memory')[1];
  const c = { dpoRef: 'precomputed', recompute: 'none' };
  near(work(run({ ...c, method: 'dpo' })), 2 * work(run({ ...c, method: 'sft' })), 1e-9);
});
