export const SIZE = 128;

// np.percentile, linear interpolation
function percentile(sorted, q) {
  const pos = (sorted.length - 1) * q / 100, i = Math.floor(pos), f = pos - i;
  return i + 1 < sorted.length ? sorted[i] + (sorted[i + 1] - sorted[i]) * f : sorted[i];
}

export function normalise(px) {
  const s = Float32Array.from(px).sort();
  if (s[s.length - 1] - s[0] < 1e-6) return null;
  const lo = Math.fround(percentile(s, 1)), hi = Math.fround(percentile(s, 99)), d = Math.fround(Math.fround(hi - lo) + 1e-6);
  const out = new Float32Array(px.length);
  for (let i = 0; i < px.length; i++) out[i] = Math.fround(Math.min(Math.max(px[i], lo), hi) - lo) / d;
  return out;
}

// cv2.INTER_AREA weights along one axis
function areaWeights(n, m) {
  const scale = n / m, w = [];
  for (let d = 0; d < m; d++) {
    const a = d * scale, b = a + scale, cell = Math.min(scale, n - a), row = [];
    const s1 = Math.min(Math.ceil(a), n - 1), s2 = Math.min(Math.floor(b), n - 1);
    if (s1 - a > 1e-3) row.push([s1 - 1, (s1 - a) / cell]);
    for (let s = s1; s < Math.max(s2, s1); s++) row.push([s, 1 / cell]);
    if (b - s2 > 1e-3 && s2 >= s1) row.push([s2, Math.min(Math.min(b - s2, 1), cell) / cell]);
    w.push(row);
  }
  return w;
}
// cv2.INTER_AREA when a side is enlarged
function areaUpWeights(n, m) {
  const scale = n / m, inv = m / n, w = [];
  for (let d = 0; d < m; d++) {
    let s = Math.floor(d * scale), f = (d + 1) - (s + 1) * inv;
    f = f <= 0 ? 0 : f - Math.floor(f);
    if (s < 0) { s = 0; f = 0; }
    if (s >= n - 1) { s = n - 1; f = 0; }
    w.push([[s, 1 - f], [Math.min(s + 1, n - 1), f]]);
  }
  return w;
}
export function resizeArea(src, w, h, dw = SIZE, dh = SIZE) {
  const up = w < dw || h < dh, wx = (up ? areaUpWeights : areaWeights)(w, dw), wy = (up ? areaUpWeights : areaWeights)(h, dh);
  const tmp = new Float64Array(dw * h), out = new Float32Array(dw * dh);
  for (let y = 0; y < h; y++) for (let x = 0; x < dw; x++) { let v = 0; for (const [s, k] of wx[x]) v += src[y * w + s] * k; tmp[y * dw + x] = v; }
  for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) { let v = 0; for (const [s, k] of wy[y]) v += tmp[s * dw + x] * k; out[y * dw + x] = v; }
  return out;
}

export function toSmall(px, w, h) {
  const n = normalise(px);
  if (!n) return null;
  const r = resizeArea(n, w, h), out = new Uint8Array(SIZE * SIZE);
  for (let i = 0; i < out.length; i++) out[i] = Math.min(255, Math.max(0, Math.trunc(Math.fround(r[i]) * 255)));
  return out;
}

const halfEven = v => { const f = Math.floor(v), d = v - f; return d > .5 ? f + 1 : d < .5 ? f : (f % 2 === 0 ? f : f + 1); };

// cv2.INTER_LINEAR for 8-bit images
export function resizeLinear8(src, n, m = SIZE) {
  const scale = n / m, idx = new Int32Array(m), a0 = new Int32Array(m), a1 = new Int32Array(m);
  for (let d = 0; d < m; d++) {
    let f = Math.fround((d + .5) * scale - .5), s = Math.floor(f); f = Math.fround(f - s);
    if (s < 0) { s = 0; f = 0; }
    if (s >= n - 1) { s = n - 1; f = 0; }
    idx[d] = s; a0[d] = halfEven((1 - f) * 2048); a1[d] = halfEven(f * 2048);
  }
  const row = new Int32Array(m * n), out = new Uint8Array(m * m);
  for (let y = 0; y < n; y++) for (let x = 0; x < m; x++) { const s = idx[x]; row[y * m + x] = src[y * n + s] * a0[x] + src[y * n + Math.min(s + 1, n - 1)] * a1[x]; }
  for (let y = 0; y < m; y++) {
    const p = idx[y] * m, q = Math.min(idx[y] + 1, n - 1) * m;
    for (let x = 0; x < m; x++) out[y * m + x] = Math.min(255, Math.max(0, (((a0[y] * (row[p + x] >> 4)) >> 16) + ((a1[y] * (row[q + x] >> 4)) >> 16) + 2) >> 2));
  }
  return out;
}

export function cropBox(widthMm, mm = 100) {
  const w = Math.max(halfEven(mm / widthMm * SIZE), 1);
  return { w, x0: halfEven(SIZE / 2 - w / 2) };
}
export function cropCentre(small, widthMm, mm = 100) {
  const { w, x0 } = cropBox(widthMm, mm), o = new Uint8Array(w * w);
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) {
    const sx = x + x0, sy = y + x0;
    if (sx >= 0 && sy >= 0 && sx < SIZE && sy < SIZE) o[y * w + x] = small[sy * SIZE + sx];
  }
  return w === SIZE ? o : resizeLinear8(o, w);
}

export function toTensor(images) {
  const n = SIZE * SIZE, t = new Float32Array(images.length * n);
  images.forEach((im, k) => { for (let i = 0; i < n; i++) t[k * n + i] = (im[i] / 255 - .45) / .225; });
  return t;
}
