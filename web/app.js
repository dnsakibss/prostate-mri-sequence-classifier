import { SIZE, toSmall, normalise, cropBox, cropCentre } from './lib/prep.js';
import { readFile, FileProblem } from './lib/readers.js';

const $ = id => document.getElementById(id), el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const CLS = ['ADC', 'DWI', 'T2'], SHOW = [2, 1, 0], LONG = { T2: 'T2-weighted image', DWI: 'Diffusion-weighted image', ADC: 'Apparent diffusion coefficient map' };
const MIN_OWN = 16, MAX_SLICES = 600, pct = v => (v >= .995 && v < 1 ? '>99' : v > 0 && v < .005 ? '<1' : Math.round(v * 100)) + '%';
const S = { meta: null, examples: [], items: [], own: false, at: 0, setting: 'on', compare: false, ready: false, busy: false, stamp: 0, problems: [] };

/* Model worker */
const worker = new Worker(new URL('./lib/worker.js', import.meta.url), { type: 'module' }), waiting = new Map(); let nextId = 1;
worker.onmessage = ({ data: m }) => { const w = waiting.get(m.id); if (!w) return; if (m.progress !== undefined || m.got !== undefined) return w.progress?.(m); waiting.delete(m.id); m.error ? w.reject(new Error(m.error)) : w.resolve(m); };
worker.onerror = () => { for (const w of waiting.values()) w.reject(new Error('worker')); waiting.clear(); };
const ask = (msg, progress) => new Promise((resolve, reject) => { const id = nextId++; waiting.set(id, { resolve, reject, progress }); worker.postMessage({ ...msg, id }); });
const decode = b => new Float32Array(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer);
const loaded = new Set();

async function answers(name, items, setting, onStep) {
  const M = S.meta.models[name], input = it => M.view === 'crop' ? cropCentre(it.small, it.widthMm, S.meta.crop_mm) : it.small;
  if (!loaded.has(name)) { await ask({ type: 'load', name, url: new URL('./model/' + M.file, import.meta.url).href }, m => onStep('Loading the model', m.progress)); loaded.add(name); }
  const images = items.map(input), out = new Array(items.length), groups = {};
  items.forEach((it, i) => { const k = setting === 'on' ? (it.dataset === 'PI-CAI' ? 'picai' : 'prostatex') : setting; (groups[k] ||= []).push(i); });
  for (const [k, ix] of Object.entries(groups)) {
    let stats = M.stats[k === 'mine' ? 'none' : k]; stats = { mean: decode(stats.mean), var: decode(stats.var) };
    if (k === 'mine') { onStep('Adjusting to your images', null); const n = ix.length, use = n <= 256 ? ix : Array.from({ length: 256 }, (_, i) => ix[Math.floor(i * n / 256)]), mix = use.map((v, i) => [(i * 7919) % 10007, v]).sort((a, b) => a[0] - b[0]).map(a => a[1]); stats = (await ask({ type: 'measure', name, images: mix.map(i => images[i]), stats })).stats; }
    const r = await ask({ type: 'predict', name, images: ix.map(i => images[i]), stats }, m => onStep('Reading the images', m.progress)); ix.forEach((i, j) => { out[i] = r.prob[j]; });
  }
  return out;
}

/* Images */
function paint(canvas, item, box) {
  const dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.round((canvas.clientWidth || 82) * dpr), g = canvas.getContext('2d');
  canvas.width = W; canvas.height = W; g.fillStyle = '#000'; g.fillRect(0, 0, W, W); if (!item) return;
  const v = item.view, k = Math.min(1, 1 / item.ratio), w = W * k, h = w * item.ratio, x = (W - w) / 2, y = (W - h) / 2;
  if (!item.bitmap) { const c = document.createElement('canvas'); c.width = v.w; c.height = v.h; const d = new ImageData(v.w, v.h); for (let i = 0; i < v.px.length; i++) { d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = v.px[i]; d.data[4 * i + 3] = 255; } c.getContext('2d').putImageData(d, 0, 0); item.bitmap = c; }
  g.imageSmoothingQuality = 'high'; g.drawImage(item.bitmap, x, y, w, h);
  if (!box) return;
  const b = cropBox(item.widthMm), bx = x + b.x0 / SIZE * w, by = y + b.x0 / SIZE * h, bw = b.w / SIZE * w, bh = b.w / SIZE * h, t = 2.5 * dpr;
  g.strokeStyle = '#f4c430'; g.lineWidth = t; g.strokeRect(Math.max(bx, t), Math.max(by, t), Math.min(bw, W - 2 * t), Math.min(bh, W - 2 * t));
  g.font = `600 ${15.5 * dpr}px Assistant, sans-serif`; g.fillStyle = '#f4c430'; g.textAlign = 'center'; g.shadowColor = '#000'; g.shadowBlur = 4 * dpr;
  g.fillText('100 mm wide area used by the model', W / 2, Math.min(by + bh + 19 * dpr, W - 12 * dpr)); g.shadowBlur = 0;
}

/* Page */
const cur = () => S.items[S.at], done = () => S.items.length > 0 && S.items.every(i => i.improved);
const best = p => p.indexOf(Math.max(...p));

function film() {
  const it = cur(), c = $('film'); paint(c, it, true);
  $('m-tl').textContent = it ? it.title : ''; $('m-tr').textContent = it && S.items.length > 1 ? `Slice ${S.at + 1} of ${S.items.length}` : ''; $('m-bl').textContent = it ? `${it.widthKnown ? '' : 'about '}${Math.round(it.widthMm)} mm wide` : '';
  c.setAttribute('aria-label', it ? `MRI slice: ${it.title}. A yellow frame marks the central area that the model uses, 100 mm wide.` : 'No image yet');
}

function strip() {
  const box = $('strip'), groups = new Map(), sets = el('div', { className: 'sets' }); S.items.forEach((it, i) => { if (!groups.has(it.group)) groups.set(it.group, []); groups.get(it.group).push(i); });
  box.replaceChildren(); if (!S.items.length) return;
  for (const [name, ix] of groups) {
    const h = el('h3', {}, name), ul = el('ul');
    if (S.own && ix.length > 1 && ix.every(i => S.items[i].improved)) { const n = [0, 0, 0]; ix.forEach(i => n[best(S.items[i].improved)]++); const b = best(n); h.append(': ', el('b', {}, `${CLS[b]} in ${n[b]} of ${ix.length} slices`)); }
    for (const i of ix) {
      const it = S.items[i], c = el('canvas'), t = el('span'), b = el('button', { type: 'button', className: 'thumb', onclick: () => pick(i) }, c, t); b.dataset.i = i; b.setAttribute('aria-current', i === S.at);
      const a = it.improved && CLS[best(it.improved)], ok = it.truth && a ? a === it.truth : null; t.textContent = a ? a + (ok === null ? '' : ok ? ' ✓' : ' ✗') : it.truth || ''; if (ok === false) t.className = 'no';
      b.setAttribute('aria-label', `${it.title}, slice ${i + 1}${a ? `, model says ${a}` : ''}${ok === null ? '' : ok ? ', correct' : `, wrong, it is ${it.truth}`}`); ul.append(el('li', {}, b)); it.thumb = c;
    }
    sets.append(el('div', { className: 'group' }, h, ul));
  }
  box.append(sets); requestAnimationFrame(() => S.items.forEach(it => it.thumb && paint(it.thumb, it, false)));
}

function panel() {
  const it = cur(), A = $('answer'), p = it?.improved, notes = []; const say = (t, c = '') => notes.push(el('p', { className: c }, t));
  $('bar').hidden = !S.busy; if (S.busy) return;
  A.classList.toggle('done', !!p); $('scores').hidden = !p; $('run').hidden = !!p || !it;
  if (p) {
    const k = best(p), name = CLS[k]; A.style.setProperty('--c', `var(--${name})`); $('lead').textContent = name; $('sub').textContent = `${LONG[name]}, ${pct(p[k])} confident`;
    $('scores').replaceChildren(...SHOW.map(j => { const i = el('i'); i.style.cssText = `width:${p[j] * 100}%;--c:var(--${CLS[j]})`; return el('div', {}, el('dt', {}, CLS[j]), el('span', { className: 'track', ariaHidden: 'true' }, i), el('dd', {}, pct(p[j]))); }));
    if (it.truth) say(it.truth === name ? `Correct. The dataset says ${it.truth}.` : `Wrong. The dataset says ${it.truth}.`, it.truth === name ? 'good' : 'bad');
    if (S.compare && it.baseline) { const b = best(it.baseline); say(`The baseline model says ${CLS[b]} (${pct(it.baseline[b])})${it.truth ? CLS[b] === it.truth ? ', which is correct.' : ', which is wrong.' : '.'}`); }
    const right = tests(it).map(d => { const m = matrix(d), n = m[0][k] + m[1][k] + m[2][k], v = m[k][k] / n; return { d, v, text: `${v >= .995 ? 'over 99' : Math.round(100 * v)} of 100 times on ${NAME[d]}` }; }), worst = right.reduce((a, b) => (b.v < a.v ? b : a)), miss = CLS.filter(c => c !== name).sort((a, b) => matrix(worst.d)[CLS.indexOf(b)][k] - matrix(worst.d)[CLS.indexOf(a)][k])[0];
    say(`When it says ${name}, it is right ${right.map((r, n) => n ? r.text.replace(' times', '') : r.text).join(', ')}.${worst.v < .75 && right.length === 1 ? ` The rest are mostly ${miss}.` : ''}`, worst.v < .75 ? 'warn' : '');
  } else if (!S.ready) { $('lead').textContent = 'The trained model is not on this site yet'; $('sub').textContent = 'You can already open images and see the area the model will use. Answers will appear here when the model files are added.'; $('run').hidden = true; }
  else if (!it) { $('lead').textContent = 'Choose a prostate MRI file'; $('sub').textContent = 'Use one slice or a whole scan.'; }
  else { $('lead').textContent = S.items.length > 1 ? `${S.items.length} slices ready` : 'One slice ready'; $('sub').textContent = loaded.has('improved') ? '' : `The first check downloads the model once (about ${S.size} MB).`; $('run').textContent = S.items.length > 1 ? 'Check these images' : 'Check this image'; $('run').disabled = false; }
  for (const t of S.problems) say(t, 'bad'); $('notes').replaceChildren(...notes);
}

const NAME = { picai: 'PI-CAI', prostatex: 'ProstateX' }, matrix = d => S.meta.models.improved.results[d][S.setting === 'none' ? 'none' : 'adapted'].matrix;
const tests = it => it?.dataset ? [it.dataset === 'PI-CAI' ? 'picai' : 'prostatex'] : { picai: ['picai'], prostatex: ['prostatex'] }[S.setting] || ['picai', 'prostatex'];
function rates() {
  const t = $('rates'), it = cur(); t.hidden = !S.ready || !it; if (t.hidden) return; const k = it.improved ? best(it.improved) : -1;
  const line = d => { const m = matrix(d), n = m.flat().reduce((a, b) => a + b, 0); return el('tr', {}, el('th', { scope: 'row' }, NAME[d], el('small', {}, ` ${n.toLocaleString('en')} slices`)), ...SHOW.map(j => { const v = m[j][j] / (m[j][0] + m[j][1] + m[j][2]); return el('td', { className: v < .6 ? 'low' : '' }, pct(v)); })); };
  t.replaceChildren(el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'Found in all test slices'), ...SHOW.map(j => el('th', { scope: 'col', className: j === k ? 'now' : '' }, CLS[j])))), el('tbody', {}, ...tests(it).map(line)));
}
function settings() {
  rates();
  const sel = $('setting'), opts = S.own ? [['none', 'Off'], ['mine', 'On, measured on my images'], ['picai', 'On, for PI-CAI scanners'], ['prostatex', 'On, for ProstateX scanners']] : [['on', 'On, for each dataset'], ['none', 'Off']];
  sel.replaceChildren(...opts.map(([value, t]) => el('option', { value, disabled: value === 'mine' && S.items.length < MIN_OWN }, value === 'mine' && S.items.length < MIN_OWN ? `${t} (needs ${MIN_OWN} slices)` : t))); sel.value = S.setting; sel.disabled = !S.ready || !S.items.length;
  $('setting-help').textContent = { on: 'Uses statistics measured on that whole dataset, without labels.', none: 'The model as it was trained on NCI.', mine: 'Use this only if your files are a mix of T2, DWI and ADC. With one type alone, it gets worse.', picai: 'Statistics measured on 150 PI-CAI patients, without labels.', prostatex: 'Statistics measured on 100 ProstateX patients, without labels.' }[S.setting];
  $('compare').checked = S.compare; $('compare').disabled = !S.ready;
  const it = cur(); $('width-row').hidden = !S.own || !it; if (it) { $('width').value = $('width-n').value = Math.round(it.widthMm); $('width-help').textContent = it.widthKnown ? 'Read from the file.' : 'Not in this file. Set it so that the yellow frame covers the prostate and the area around it.'; }
  $('examples').hidden = !S.own || !S.examples.length;
}
const draw = () => { settings(); film(); strip(); panel(); };
function pick(i) { S.at = i; document.querySelectorAll('.thumb').forEach(b => b.setAttribute('aria-current', +b.dataset.i === i)); settings(); film(); panel(); }

async function run() {
  if (!S.ready || !S.items.length) return; const stamp = ++S.stamp, items = S.items; S.busy = true; $('answer').classList.remove('done'); $('scores').hidden = true; $('run').hidden = true; $('notes').replaceChildren(); panel();
  const step = (t, v) => { if (stamp !== S.stamp) return; $('lead').textContent = t; $('sub').textContent = ''; const b = $('bar'); if (v == null) b.removeAttribute('value'); else b.value = v; }; step('Loading the model', null);
  try {
    const a = await answers('improved', items, S.setting, step), b = S.compare ? await answers('baseline', items, 'none', step) : null;
    if (stamp !== S.stamp) return; items.forEach((it, i) => { it.improved = a[i]; it.baseline = b ? b[i] : null; }); S.busy = false; draw();
  } catch (e) {
    if (stamp !== S.stamp) return; console.error(e); S.busy = false; draw(); $('notes').append(el('p', { className: 'bad' }, e.message === 'model-missing' ? 'The model file could not be downloaded. Check your connection and try again.' : 'The model could not run in this browser. Try the newest version of Chrome, Edge, Firefox or Safari.'));
  }
}
const stale = () => { const again = done() || S.busy; S.items.forEach(i => { i.improved = i.baseline = null; }); if (again) run(); };

function show(items, own) { S.stamp++; S.busy = false; S.items = items; S.own = own; S.at = 0; S.setting = own ? 'none' : 'on'; if (!own) S.problems = []; draw(); }

async function open(files) {
  files = [...files].filter(f => f.size && !f.name.startsWith('.')); if (!files.length) return;
  S.stamp++; S.busy = true; $('answer').classList.remove('done'); $('scores').hidden = true; $('run').hidden = true; $('notes').replaceChildren(); $('lead').textContent = 'Opening your files'; $('sub').textContent = ''; $('bar').hidden = false; $('bar').removeAttribute('value');
  const items = [], bad = new Map(); let empty = 0, over = 0;
  for (const f of files) {
    await new Promise(r => setTimeout(r)); let slices;
    try { slices = await readFile(f); } catch (e) { const t = e instanceof FileProblem ? e.message : 'This file could not be opened.'; bad.set(t, [...(bad.get(t) || []), f.name]); continue; }
    slices.forEach((s, z) => {
      if (items.length >= MAX_SLICES) { over++; return; } const small = toSmall(s.px, s.w, s.h); if (!small) { empty++; return; }
      const n = normalise(s.px), px = new Uint8Array(n.length); for (let i = 0; i < n.length; i++) px[i] = n[i] * 255; const series = s.series && files.length > 1;
      items.push({ small, view: { px, w: s.w, h: s.h }, ratio: s.h / s.w, widthMm: s.widthMm || 200, widthKnown: !!s.widthMm, group: series ? s.note || 'DICOM series' : f.name, key: s.series || f.name, order: s.order ?? z, title: s.note ? `${f.name}, the file says "${s.note}"` : f.name });
    });
  }
  const keys = [...new Set(items.map(i => i.key))], names = new Map(); for (const i of items) { if (!names.has(i.group)) names.set(i.group, new Set()); names.get(i.group).add(i.key); }
  for (const i of items) { const k = [...names.get(i.group)]; if (k.length > 1) i.group += ` (${k.indexOf(i.key) + 1})`; } items.sort((a, b) => keys.indexOf(a.key) - keys.indexOf(b.key) || a.order - b.order);
  S.problems = [...bad].map(([t, n]) => `${n.length > 3 ? `${n.slice(0, 3).join(', ')} and ${n.length - 3} more` : n.join(', ')}: ${t}`); if (empty) S.problems.push(`${empty} empty ${empty === 1 ? 'slice was' : 'slices were'} skipped.`); if (over) S.problems.push(`Only the first ${MAX_SLICES} slices were opened.`);
  S.busy = false; if (items.length) { show(items, true); if (loaded.has('improved')) run(); } else draw();
}

function example(s) { const px = Uint8Array.from(atob(s.pixels), c => c.charCodeAt(0)); return { small: px, view: { px, w: SIZE, h: SIZE }, ratio: s.height_mm / s.width_mm, widthMm: s.width_mm, widthKnown: true, group: `${s.dataset}, patient ${s.patient}`, title: `${s.dataset} example, patient ${s.patient}`, truth: s.truth, dataset: s.dataset, expected: s.expected }; }

async function selfCheck() {
  let worst = 0, same = 0, n = 0; const E = S.examples;
  for (const name of ['improved', 'baseline']) for (const [set, key] of [['on', 'adapted'], ['none', 'none']]) (await answers(name, E, set, () => {})).forEach((p, i) => { const e = E[i].expected[name][key]; worst = Math.max(worst, ...p.map((v, j) => Math.abs(v - e[j]))); same += best(p) === best(e); n++; });
  const t = `Self-check ${worst < .03 ? 'passed' : 'FAILED'}: this website and PyTorch give the same answer in ${same} of ${n} tests. The largest difference in confidence is ${(100 * worst).toFixed(1)} percentage points.`; $('notes').replaceChildren(el('p', { className: worst < .03 ? 'good' : 'bad', id: 'selfcheck' }, t));
}

async function start() {
  try { const r = await fetch('model/model.json'); if (r.ok) { S.meta = await r.json(); S.ready = true; S.size = S.meta.download_mb || 27; } } catch {}
  try { const r = S.ready && await fetch('model/samples.json'); if (r && r.ok) S.examples = (await r.json()).map(example); } catch {}
  show(S.examples, false); if (S.ready && S.examples.length && new URLSearchParams(location.search).has('check')) selfCheck();
}

$('pick').onclick = () => $('file').click(); $('file').onchange = e => { const f = [...e.target.files]; e.target.value = ''; open(f); };
$('examples').onclick = () => { show(S.examples, false); if (S.examples.some(i => !i.improved) && loaded.has('improved')) run(); }; $('run').onclick = run; $('settings').onsubmit = e => e.preventDefault();
$('setting').onchange = e => { S.setting = e.target.value; settings(); stale(); }; $('compare').onchange = e => { S.compare = e.target.checked; if (S.compare && done()) run(); else panel(); };
const width = e => { const v = Math.min(500, Math.max(60, +e.target.value || 200)), key = cur().key; if (e.target.type === 'range') $('width-n').value = v; else $('width').value = v; S.items.forEach(i => { if (i.key === key) i.widthMm = v; }); film(); };
for (const id of ['width', 'width-n']) { $(id).oninput = width; $(id).onchange = e => { width(e); $('width-n').value = Math.round(cur().widthMm); stale(); }; }
const tool = $('tool'); let depth = 0;
addEventListener('dragover', e => e.preventDefault()); addEventListener('dragenter', e => { e.preventDefault(); depth++; tool.classList.add('drop'); }); addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; tool.classList.remove('drop'); } });
addEventListener('drop', e => { e.preventDefault(); depth = 0; tool.classList.remove('drop'); open(e.dataTransfer.files); });
addEventListener('keydown', e => { if (e.target.matches('input, select') || !S.items.length || !e.target.closest?.('.strip')) return; const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); pick((S.at + d + S.items.length) % S.items.length); document.querySelector(`.thumb[data-i="${S.at}"]`)?.focus(); } });
let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(film, 80); }); document.fonts?.ready.then(film);
let drawn = 0; new ResizeObserver(() => { const w = $('film').clientWidth; if (w !== drawn) { drawn = w; film(); } }).observe($('film'));
start();
