import * as ort from '../vendor/ort.wasm.min.mjs';
import { toTensor, SIZE } from './prep.js';
ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
const sessions = {};

async function load(id, name, url) {
  if (sessions[name]) return;
  const r = await fetch(url); if (!r.ok) throw new Error('model-missing');
  const total = +r.headers.get('content-length') || 0, parts = []; let got = 0;
  for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; postMessage({ id, progress: total ? Math.min(1, got / total) : null, got }); }
  const all = new Uint8Array(got); let p = 0; for (const q of parts) { all.set(q, p); p += q.length; }
  sessions[name] = await ort.InferenceSession.create(all, { executionProviders: ['wasm'] });
}
async function run(name, images, stats, useBatch, want) {
  const n = images.length, f = { image: new ort.Tensor('float32', toTensor(images), [n, 1, SIZE, SIZE]), stat_mean: new ort.Tensor('float32', stats.mean, [stats.mean.length]), stat_var: new ort.Tensor('float32', stats.var, [stats.var.length]), use_batch: new ort.Tensor('float32', new Float32Array([useBatch ? 1 : 0]), []) };
  return sessions[name].run(f, want);
}
onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'load') { await load(m.id, m.name, m.url); postMessage({ id: m.id, ok: true }); return; }
    if (m.type === 'measure') {
      const B = 64, mean = new Float64Array(m.stats.mean.length), vari = new Float64Array(m.stats.mean.length), groups = [];
      for (let i = 0; i < m.images.length; i += B) groups.push(m.images.slice(i, i + B));
      if (groups.length > 1 && groups.at(-1).length < B / 2) { const last = groups.pop(); groups[groups.length - 1] = groups.at(-1).concat(last); }
      for (const g of groups) { const r = await run(m.name, g, m.stats, true, ['batch_mean', 'batch_var']); r.batch_mean.data.forEach((v, i) => { mean[i] += v / groups.length; }); r.batch_var.data.forEach((v, i) => { vari[i] += v / groups.length; }); }
      postMessage({ id: m.id, ok: true, stats: { mean: Float32Array.from(mean), var: Float32Array.from(vari) } }); return;
    }
    if (m.type === 'predict') {
      const out = [];
      for (let i = 0; i < m.images.length; i += 16) { const r = await run(m.name, m.images.slice(i, i + 16), m.stats, false, ['prob']), d = r.prob.data; for (let k = 0; k < d.length; k += 3) out.push([d[k], d[k + 1], d[k + 2]]); postMessage({ id: m.id, progress: out.length / m.images.length }); }
      postMessage({ id: m.id, ok: true, prob: out });
    }
  } catch (e) { postMessage({ id: m.id, error: e.message || String(e) }); }
};
