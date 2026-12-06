// 21.6 Expert parallelism: simulated routing, load imbalance, capacity drops, node-limited routing, all-to-all cost.
import { el, fmt, controls, stats, lineChart, section, shell, messages, PALETTE } from '../common/ui.js';
import { GPU_DEFAULTS, NET_DEFAULTS, gpuFields, netFields, gpuFromState, netFromState, presetAware, initState } from '../common/fields.js';
import { TB } from '../common/engine.js';

const D = { ...GPU_DEFAULTS, ...NET_DEFAULTS, experts: 256, topK: 8, ep: 64, hidden: 7168, expertFfn: 2048, tokensPerGpu: 4096,
  skew: 0.4, balanceSteps: 0, gamma: 0.02, capacityFactor: 0, nodeLimit: 0, dispatchFp8: true, seed: 7 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Expert parallelism — routing, imbalance and all-to-all', refs: '12.4 (MoE, router, top-k, load balancing), 09.3 §5 (expert parallelism, all-to-all)' });

function fields() {
  return [
    { key: 'experts', label: 'Routed experts', type: 'select', group: 'MoE layer', options: [8, 16, 32, 64, 128, 256].map((x) => [x, String(x)]) },
    { key: 'topK', label: 'Experts per token', type: 'select', group: 'MoE layer', options: [1, 2, 4, 6, 8].map((x) => [x, String(x)]) },
    { key: 'hidden', label: 'Hidden size', type: 'number', min: 256, group: 'MoE layer' },
    { key: 'expertFfn', label: 'Expert FFN size', type: 'number', min: 64, group: 'MoE layer' },
    { key: 'ep', label: 'Expert parallel degree (GPUs)', type: 'select', group: 'Placement', options: [1, 2, 4, 8, 16, 32, 64, 128, 256].map((x) => [x, String(x)]) },
    { key: 'tokensPerGpu', label: 'Tokens per GPU per micro-batch', type: 'number', min: 1, group: 'Placement' },
    { key: 'nodeLimit', label: 'Max nodes a token may use (0 = no limit)', type: 'select', group: 'Placement', options: [0, 1, 2, 3, 4, 8].map((x) => [x, String(x)]), help: 'DeepSeek-V3 sends each token to at most 4 nodes.' },
    { key: 'dispatchFp8', label: 'Send tokens in FP8 (combine in BF16)', type: 'check', group: 'Placement' },
    { key: 'skew', label: 'Router preference skew', type: 'range', min: 0, max: 2, step: 0.05, group: 'Router', help: '0 = every expert equally popular. Higher = a few experts attract most tokens.' },
    { key: 'balanceSteps', label: 'Aux-loss-free bias updates', type: 'range', min: 0, max: 200, step: 5, group: 'Router', help: 'DeepSeek-V3: after each step, lower the bias of overloaded experts, raise underloaded ones.' },
    { key: 'gamma', label: 'Bias update speed γ', type: 'select', group: 'Router', options: [[0.005, '0.005'], [0.02, '0.02'], [0.05, '0.05'], [0.1, '0.1']], help: 'In this model, router scores are log-popularity plus noise, so γ is in those units.' },
    { key: 'capacityFactor', label: 'Capacity factor (0 = no dropping)', type: 'select', group: 'Router', options: [[0, 'no limit'], [1, '1.0'], [1.25, '1.25'], [1.5, '1.5'], [2, '2.0']] },
    { key: 'seed', label: 'Random seed', type: 'number', min: 1, group: 'Router' },
    ...gpuFields(), ...netFields(),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); render(); }

function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

function route(E, k, nTok, logp, bias, rand, perNode, nodeLimit) {
  const load = new Float64Array(E);
  const nodesUsed = new Float64Array(1);
  const sc = new Float64Array(E);
  const pairs = [];
  for (let t = 0; t < nTok; t++) {
    for (let e = 0; e < E; e++) sc[e] = logp[e] - Math.log(-Math.log(rand() + 1e-12) + 1e-12); // Gumbel: sample by popularity
    let allowed = null;
    if (nodeLimit > 0 && E / perNode > nodeLimit) {
      const nodes = E / perNode, best = [];
      for (let n = 0; n < nodes; n++) { let mx = -Infinity; for (let e = n * perNode; e < (n + 1) * perNode; e++) mx = Math.max(mx, sc[e] + bias[e]); best.push([mx, n]); }
      best.sort((a, b) => b[0] - a[0]); allowed = new Set(best.slice(0, nodeLimit).map((x) => x[1]));
    }
    const used = new Set(), taken = new Set();
    for (let got = 0; got < k; got++) { // top-k by selection: O(E·k)
      let best = -1, bv = -Infinity;
      for (let e = 0; e < E; e++) { if (taken.has(e) || (allowed && !allowed.has(Math.floor(e / perNode)))) continue; const v = sc[e] + bias[e]; if (v > bv) { bv = v; best = e; } }
      if (best < 0) break;
      taken.add(best); load[best]++; pairs.push([t, best]); used.add(Math.floor(best / perNode));
    }
    nodesUsed[0] += used.size;
  }
  return { load, pairs, nodesPerToken: nodesUsed[0] / nTok };
}

function render() {
  const gpu = gpuFromState(s), net = netFromState(s);
  const E = s.experts, k = Math.min(s.topK, E), ep = s.ep;
  const errs = [], warns = [];
  if (E % ep) errs.push(`${E} experts cannot be spread evenly over ${ep} GPUs.`);
  if (errs.length) { out.replaceChildren(messages(errs, warns)); return; }
  const rand = rng(s.seed);
  const pop = Array.from({ length: E }, (_, i) => 1 / Math.pow(i + 1, s.skew));
  for (let i = E - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [pop[i], pop[j]] = [pop[j], pop[i]]; }
  const Z = pop.reduce((a, b) => a + b, 0);
  const logp = pop.map((x) => Math.log(x / Z));
  const bias = new Float64Array(E);
  const expPerGpu = E / ep, gpusPerNode = Math.min(gpu.domain, ep), perNode = expPerGpu * gpusPerNode;
  const simTok = Math.min(s.tokensPerGpu * ep, 2048);
  const scale = s.tokensPerGpu * ep / simTok;
  // bias updates on small batches (DeepSeek-V3: b_i ← b_i − γ·sign(load_i − mean))
  const hist = [];
  for (let it = 0; it < s.balanceSteps; it++) {
    const r = route(E, k, 128, logp, bias, rand, perNode, s.nodeLimit);
    const mean = 128 * k / E;
    let mx = 0; for (let e = 0; e < E; e++) { bias[e] -= s.gamma * Math.sign(r.load[e] - mean); mx = Math.max(mx, r.load[e]); }
    if (it % 5 === 0) hist.push([it, mx / mean]);
  }
  const r = route(E, k, simTok, logp, bias, rand, perNode, s.nodeLimit);
  const load = Array.from(r.load, (x) => x * scale);
  const meanE = s.tokensPerGpu * ep * k / E;
  let dropped = 0, capLoad = load;
  if (s.capacityFactor > 0) { const cap = s.capacityFactor * meanE; capLoad = load.map((x) => Math.min(x, cap)); dropped = load.reduce((a, x) => a + Math.max(0, x - cap), 0) / (meanE * E); }
  const gpuLoad = Array.from({ length: ep }, (_, g) => capLoad.slice(g * expPerGpu, (g + 1) * expPerGpu).reduce((a, b) => a + b, 0));
  const meanG = gpuLoad.reduce((a, b) => a + b, 0) / ep, maxG = Math.max(...gpuLoad);
  // traffic: a pair leaves the GPU unless the expert is local; leaves the node unless the expert's node matches
  // DeepSeek-style dispatch: a token crosses the network once per remote node, then fans out over NVLink inside it
  let local = 0, intra = 0, inter = 0, netSends = 0;
  const remoteNodes = new Map();
  for (const [t, e] of r.pairs) {
    const srcGpu = Math.floor(t / (simTok / ep)) % ep, dstGpu = Math.floor(e / expPerGpu);
    const sn = Math.floor(srcGpu / gpusPerNode), dn = Math.floor(dstGpu / gpusPerNode);
    if (srcGpu === dstGpu) local++; else if (sn === dn) intra++; else { inter++; if (!remoteNodes.has(t)) remoteNodes.set(t, new Set()); remoteNodes.get(t).add(dn); }
  }
  for (const set of remoteNodes.values()) netSends += set.size;
  const P = r.pairs.length;
  const sendBytes = (s.dispatchFp8 ? 1 : 2) * s.hidden + 2 * s.hidden; // dispatch + combine
  const tok = s.tokensPerGpu;
  const netPerTok = netSends / simTok, nvPerTok = (intra + inter) / simTok; // remote pairs also hop NVLink inside their node
  const intraT = tok * nvPerTok * sendBytes / (gpu.scaleUpGBs * 1e9 * net.scaleUpEff);
  const interT = tok * netPerTok * sendBytes / (gpu.nicGBs * 1e9 * net.scaleOutEff);
  const a2a = Math.max(intraT, interT) * (maxG / meanG); // the busiest GPU receives the most
  const expertFlops = 2 * 3 * s.hidden * s.expertFfn; // SwiGLU, forward, per token-expert pair
  const computeT = maxG * expertFlops / (gpu.tflops.bf16 * TB * 0.6);
  const idealT = meanG * expertFlops / (gpu.tflops.bf16 * TB * 0.6);
  if (ep > gpu.domain && !s.nodeLimit) warns.push(`EP ${ep} spans ${Math.ceil(ep / gpu.domain)} nodes with no node limit: most token traffic goes over the network.`);
  if (dropped > 0.01) warns.push(`${fmt.pct(dropped)} of token-expert assignments are dropped (they skip the expert and only keep the residual).`);
  const sorted = load.slice().sort((a, b) => b - a);
  const bars = el('div', { style: 'display:flex;align-items:flex-end;height:120px;gap:1px', role: 'img', 'aria-label': 'tokens per expert, sorted' },
    sorted.map((x) => el('div', { title: fmt.num(x), style: `flex:1;height:${(100 * x / sorted[0]).toFixed(1)}%;background:${x > meanE * (s.capacityFactor || Infinity) ? '#b42318' : PALETTE[0]}` })));
  const gbars = el('div', { style: 'display:flex;align-items:flex-end;height:90px;gap:2px', role: 'img', 'aria-label': 'tokens per GPU' },
    gpuLoad.map((x) => el('div', { title: fmt.num(x), style: `flex:1;height:${(100 * x / maxG).toFixed(1)}%;background:${PALETTE[1]}` })));
  out.replaceChildren(
    messages([], warns),
    section('Result for one MoE layer, one micro-batch, forward', stats([
      ['busiest expert / average', (sorted[0] / meanE).toFixed(2) + '×', sorted[0] / meanE > 2 ? 'warn' : ''], ['busiest GPU / average', (maxG / meanG).toFixed(2) + '×', maxG / meanG > 1.3 ? 'warn' : 'good'],
      ['dropped assignments', fmt.pct(dropped), dropped > 0.01 ? 'bad' : ''], ['nodes per token', r.nodesPerToken.toFixed(2)],
      ['pairs staying on the GPU', fmt.pct(local / P)], ['over NVLink', fmt.pct(intra / P)], ['pairs on other nodes', fmt.pct(inter / P)], ['network sends per token', netPerTok.toFixed(2), netPerTok > 4 ? 'warn' : ''],
      ['dispatch + combine time', fmt.time(a2a)], ['expert compute (busiest GPU)', fmt.time(computeT)], ['compute if perfectly balanced', fmt.time(idealT)],
    ])),
    section('Tokens per expert (sorted; red = over capacity)', bars),
    section('Tokens per GPU', gbars),
    hist.length ? section('Bias balancing: busiest expert / average over updates', lineChart([{ name: 'max / mean load', pts: hist }], { xlabel: 'bias update step', ylabel: 'max / mean', yfmt: (y) => y.toFixed(2) })) : el('div'),
    el('p', { class: 'note', text: `Simulated ${simTok} tokens and scaled to ${fmt.num(s.tokensPerGpu * ep)}. Popularity follows a shuffled power law; each token samples its top-k by popularity plus Gumbel noise, plus the balancing bias.` }),
  );
}
rebuild(); render();
