// Each reader returns slices: { px, w, h, widthMm, note }
class FileProblem extends Error {}
export { FileProblem };

const TYPES = { MET_CHAR: Int8Array, MET_UCHAR: Uint8Array, MET_SHORT: Int16Array, MET_USHORT: Uint16Array, MET_INT: Int32Array, MET_UINT: Uint32Array, MET_FLOAT: Float32Array, MET_DOUBLE: Float64Array };

function typed(bytes, T, count, bigEndian) {
  const need = count * T.BYTES_PER_ELEMENT;
  if (bytes.length < need) throw new FileProblem('The file is incomplete: some of its image data is missing.');
  const b = bytes.slice(0, need);
  if (bigEndian && T.BYTES_PER_ELEMENT > 1) for (let i = 0; i < need; i += T.BYTES_PER_ELEMENT) b.subarray(i, i + T.BYTES_PER_ELEMENT).reverse();
  return new T(b.buffer);
}

async function inflate(bytes) {
  try { return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()); }
  catch { throw new FileProblem('The compressed image data in this file could not be opened.'); }
}

export async function readMha(buf) {
  const bytes = new Uint8Array(buf), head = {};
  let p = 0;
  for (;;) {
    const e = bytes.indexOf(10, p);
    if (e < 0 || p > 100000) throw new FileProblem('This does not look like an MHA file.');
    const line = new TextDecoder('latin1').decode(bytes.subarray(p, e)); p = e + 1;
    const i = line.indexOf('='); if (i > 0) head[line.slice(0, i).trim()] = line.slice(i + 1).trim();
    if (head.ElementDataFile !== undefined) break;
  }
  if (head.ElementDataFile.toUpperCase() !== 'LOCAL') throw new FileProblem('The image data is in a separate file (.raw). Please use an .mha file that holds everything.');
  const T = TYPES[head.ElementType], [w, h, n = 1] = (head.DimSize || '').split(/\s+/).map(Number);
  if (!T || !(w > 0 && h > 0) || +(head.ElementNumberOfChannels || 1) !== 1) throw new FileProblem('This kind of MHA image is not supported.');
  let data = bytes.subarray(p); if (/true/i.test(head.CompressedData || '')) data = await inflate(data);
  const all = typed(data, T, w * h * n, /true/i.test(head.BinaryDataByteOrderMSB || head.ElementByteOrderMSB || '')), sp = (head.ElementSpacing || '').split(/\s+/).map(Number);
  return Array.from({ length: n }, (_, z) => ({ px: all.subarray(z * w * h, (z + 1) * w * h), w, h, widthMm: sp[0] > 0 && head.ElementSpacing ? sp[0] * w : null, note: '' }));
}

export function readDicom(buf) {
  const dp = window.dicomParser; let ds;
  try { ds = dp.parseDicom(new Uint8Array(buf)); } catch { throw new FileProblem('This does not look like a complete DICOM file.'); }
  const ts = ds.string('x00020010') || '1.2.840.10008.1.2';
  if (!['1.2.840.10008.1.2', '1.2.840.10008.1.2.1', '1.2.840.10008.1.2.2'].includes(ts)) throw new FileProblem('This DICOM file is compressed. Please save it without compression, or as PNG, and try again.');
  const el = ds.elements.x7fe00010, h = ds.uint16('x00280010'), w = ds.uint16('x00280011'), bits = ds.uint16('x00280100'), spp = ds.uint16('x00280002') || 1;
  if (!el || !w || !h) throw new FileProblem('This DICOM file holds no image.');
  if (spp !== 1 || ![8, 16].includes(bits)) throw new FileProblem('This kind of DICOM image is not supported. It must be a grey-scale slice.');
  const signed = ds.uint16('x00280103') === 1, T = bits === 8 ? (signed ? Int8Array : Uint8Array) : (signed ? Int16Array : Uint16Array);
  const n = Math.max(1, parseInt(ds.string('x00280008') || '1', 10) || 1), all = typed(ds.byteArray.subarray(el.dataOffset, el.dataOffset + el.length), T, w * h * n, ts.endsWith('.2.2'));
  const sp = (ds.string('x00280030') || '').split('\\').map(Number), mm = sp[1] || sp[0], loc = parseFloat(ds.string('x00201041')), ins = parseInt(ds.string('x00200013'), 10);
  return Array.from({ length: n }, (_, z) => ({ px: all.subarray(z * w * h, (z + 1) * w * h), w, h, widthMm: mm > 0 ? mm * w : null, note: (ds.string('x0008103e') || '').trim(), series: ds.string('x0020000e') || '', order: Number.isFinite(loc) ? loc : ins || 0 }));
}

export async function readPicture(blob) {
  let bmp; try { bmp = await createImageBitmap(blob); } catch { throw new FileProblem('This picture could not be opened.'); }
  const k = Math.min(1, 2048 / Math.max(bmp.width, bmp.height)), w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
  const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000'; g.fillRect(0, 0, w, h); g.drawImage(bmp, 0, 0, w, h); const d = g.getImageData(0, 0, w, h).data, px = new Float32Array(w * h);
  for (let i = 0; i < px.length; i++) px[i] = .299 * d[4 * i] + .587 * d[4 * i + 1] + .114 * d[4 * i + 2];
  return [{ px, w, h, widthMm: null, note: '' }];
}

export async function readFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith('.mha')) return readMha(await file.arrayBuffer());
  if (/\.(png|jpe?g|webp|bmp)$/.test(name)) return readPicture(file);
  if (/\.(nii|nii\.gz|zip|rar|7z|nrrd|mhd|raw|pdf|gz)$/.test(name)) throw new FileProblem('This file type is not supported. Please use DICOM, MHA, PNG or JPG.');
  const buf = await file.arrayBuffer(), b = new Uint8Array(buf, 0, Math.min(132, buf.byteLength));
  if (b.length === 132 && String.fromCharCode(...b.subarray(128, 132)) === 'DICM') return readDicom(buf);
  throw new FileProblem('This file type is not supported. Please use DICOM, MHA, PNG or JPG.');
}
