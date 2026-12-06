// 21.8 Failures and checkpointing: MTBF at scale, Young/Daly interval, and a Monte Carlo run.
import { el, fmt, controls, stats, lineChart, gantt, section, shell, messages } from '../common/ui.js';
import { MODEL_DEFAULTS, modelFields, modelFromState, presetAware, initState } from '../common/fields.js';
import { reliability, modelStats, LLAMA3_FAILURES_PER_GPU_HOUR, GB } from '../common/engine.js';

const D = { ...MODEL_DEFAULTS, model: 'llama3-405b', gpus: 16384, failMult: 1, optBytes: 12, storageGBs: 1000, ckptMode: 'sync', hostCopyGBs: 20,
  restartMin: 15, spares: true, intervalMin: 0, runDays: 54, seed: 3 };
const s = initState(D);
const { ctl, out } = shell({ title: 'Failures and checkpointing at scale', refs: '07.3 (checkpointing and resuming), 09.2 (sharded optimizer state)' });

function fields() {
  return [
    { key: 'gpus', label: 'GPUs in the job', type: 'select', group: 'Cluster', options: [64, 512, 1024, 4096, 8192, 16384, 32768, 100000].map((x) => [x, fmt.num(x)]) },
    { key: 'failMult', label: 'Failure rate × Llama 3 measured rate', type: 'range', min: 0.25, max: 4, step: 0.25, group: 'Cluster', help: 'Llama 3: 419 unexpected interruptions in 54 days on 16,384 H100s.' },
    { key: 'restartMin', label: 'Detect + reschedule + reload (min)', type: 'number', min: 0, group: 'Recovery' },
    { key: 'spares', label: 'Hot spare nodes (skip waiting for a repair)', type: 'check', group: 'Recovery', help: 'Without spares, add the time to drain and replace a node (+30 min here).' },
    { key: 'ckptMode', label: 'Checkpoint write', type: 'select', group: 'Checkpoint', options: [['sync', 'Synchronous to storage'], ['async', 'Async: copy to host RAM, upload in background']] },
    { key: 'storageGBs', label: 'Storage aggregate write GB/s', type: 'number', min: 1, group: 'Checkpoint' },
    { key: 'hostCopyGBs', label: 'GPU→host copy GB/s per GPU', type: 'number', min: 1, group: 'Checkpoint' },
    { key: 'optBytes', label: 'Optimizer bytes / param in the checkpoint', type: 'select', group: 'Checkpoint', options: [[12, 'AdamW FP32 (12)'], [8, '8'], [0, 'weights only']] },
    { key: 'intervalMin', label: 'Checkpoint every (min, 0 = optimal)', type: 'number', min: 0, group: 'Checkpoint' },
    { key: 'runDays', label: 'Simulated run length (days)', type: 'number', min: 1, group: 'Monte Carlo' },
    { key: 'seed', label: 'Random seed', type: 'number', min: 1, group: 'Monte Carlo' },
    ...modelFields({ moe: true }),
  ];
}
function rebuild() { controls(ctl, fields(), s, onChange); }
function onChange(k) { if (presetAware(s, k, rebuild)) return render(); render(); }

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

function monteCarlo(mtbf, tau, delta, restart, days, seed) {
  const R = rng(seed), end = days * 86400;
  let t = 0, useful = 0, lostT = 0, ckT = 0, rsT = 0, fails = 0;
  const blocks = [];
  let nextFail = -Math.log(1 - R()) * mtbf;
  while (t < end) {
    // run one interval of work, then checkpoint
    const segEnd = t + tau;
    if (nextFail < segEnd + delta) {
      const lost = Math.max(0, nextFail - t);
      blocks.push({ start: t, end: t + lost, kind: 'lost' }); lostT += lost;
      blocks.push({ start: nextFail, end: nextFail + restart, kind: 'restart' }); rsT += restart; fails++;
      t = nextFail + restart; nextFail = t - Math.log(1 - R()) * mtbf;
      continue;
    }
    blocks.push({ start: t, end: segEnd, kind: 'work' }); useful += tau;
    blocks.push({ start: segEnd, end: segEnd + delta, kind: 'ckpt' }); ckT += delta;
    t = segEnd + delta;
  }
  return { goodput: useful / t, fails, lostT, ckT, rsT, blocks: blocks.filter((b) => b.start < end), total: t };
}

function render() {
  const m = modelFromState(s);
  const P = modelStats(m).total;
  const bytes = P * (2 + s.optBytes);
  const delta = s.ckptMode === 'async' ? bytes / (s.gpus * s.hostCopyGBs * GB) : bytes / (s.storageGBs * GB);
  const upload = bytes / (s.storageGBs * GB);
  const restart = (s.restartMin + (s.spares ? 0 : 30)) * 60;
  const rate = LLAMA3_FAILURES_PER_GPU_HOUR * s.failMult;
  const young = reliability({ gpus: s.gpus, failPerGpuHour: rate, ckptWriteS: delta, restartS: restart }).young;
  // async: the next checkpoint cannot start before the previous upload finished
  const auto = s.ckptMode === 'async' ? Math.max(young, upload) : young;
  const rel = reliability({ gpus: s.gpus, failPerGpuHour: rate, ckptWriteS: delta, restartS: restart, intervalS: s.intervalMin > 0 ? s.intervalMin * 60 : auto });
  const warns = [];
  if (s.ckptMode === 'async' && upload > rel.tau) warns.push(`The background upload (${fmt.time(upload)}) is slower than the checkpoint interval (${fmt.time(rel.tau)}): uploads pile up. Checkpoint less often or get faster storage.`);
  if (rel.tau > rel.mtbf) warns.push('The checkpoint interval is longer than the time between failures: most intervals never finish.');
  const mc = monteCarlo(rel.mtbf, rel.tau, delta, restart, s.runDays, s.seed);
  const taus = [];
  for (let x = Math.max(60, rel.young / 20); x <= rel.young * 20; x *= 1.4) taus.push(x);
  const curve = taus.map((x) => [x / 60, 100 * reliability({ gpus: s.gpus, failPerGpuHour: rate, ckptWriteS: delta, restartS: restart, intervalS: x }).goodput]);
  const showDays = Math.min(s.runDays, 3);
  const vis = mc.blocks.filter((b) => b.start < showDays * 86400).map((b) => ({ ...b, end: Math.min(b.end, showDays * 86400) }));
  out.replaceChildren(
    messages([], warns),
    section('Analytic (first-order Young/Daly)', stats([
      ['cluster MTBF', fmt.time(rel.mtbf), rel.mtbf < 7200 ? 'warn' : ''], ['checkpoint size', fmt.bytes(bytes)], ['training blocked per checkpoint', fmt.time(delta)],
      ['optimal interval √(2·δ·MTBF)', fmt.time(rel.young)], ['interval used', fmt.time(rel.tau) + (s.intervalMin > 0 ? '' : s.ckptMode === 'async' && upload > young ? ' (upload-limited)' : ' (optimal)')], ['goodput', fmt.pct(rel.goodput), rel.goodput < 0.9 ? 'warn' : 'good'],
    ])),
    section(`Monte Carlo over ${s.runDays} days`, stats([
      ['failures', String(mc.fails)], ['goodput', fmt.pct(mc.goodput)], ['work lost (rolled back)', fmt.time(mc.lostT)], ['restarting', fmt.time(mc.rsT)], ['checkpointing', fmt.time(mc.ckT)],
      ['GPU-hours wasted', fmt.num((mc.lostT + mc.rsT + mc.ckT) / 3600 * s.gpus)],
    ]), gantt([{ label: `first ${showDays} d`, blocks: vis }], { kinds: { work: { label: 'useful work', color: '#2e9e6b' }, ckpt: { label: 'checkpoint (blocking)', color: '#2a6fdb' }, lost: { label: 'work lost to a failure', color: '#b42318' }, restart: { label: 'restart', color: '#e8833a' } }, total: showDays * 86400, unitLabel: `${showDays} days`, rowH: 30 })),
    section('Goodput against checkpoint interval', lineChart([{ name: 'goodput %', pts: curve }], { xlabel: 'interval (minutes, log)', ylabel: 'goodput %', logx: true, xfmt: (x) => x.toFixed(0), yfmt: (y) => y.toFixed(1), marks: [{ x: rel.young / 60 }] }),
      el('p', { class: 'note', text: 'Dashed line: the Young/Daly optimum. Too often wastes time writing; too rarely loses more work per failure.' })),
  );
}
rebuild(); render();
