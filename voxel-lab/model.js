// Pixel Nets, copyright 2026 Kornél Lajos Varga. All rights reserved. https://kornellvarga.github.io/pixel-nets-demos/
// Real 3D models for the voxel lab: reads a .glb file, turns its surface into voxels, and writes a net for each.
// No libraries. Needs a browser for decoding textures; everything else also runs in Node.
(function (root) {
'use strict';
const V = root.VoxelNets, {unit, dot, clamp} = V, len = Math.hypot;

// ---------- reading .glb ----------
const COMP = {5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array};
const SIZE = {SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16};
const UNSUPPORTED = {KHR_draco_mesh_compression: 'Draco compression', EXT_meshopt_compression: 'meshopt compression', KHR_texture_basisu: 'KTX2 textures'};
const I4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const mul4 = (a, b) => { const r = new Array(16).fill(0); for (let c = 0; c < 4; c++) for (let k = 0; k < 4; k++) for (let i = 0; i < 4; i++) r[c * 4 + k] += a[i * 4 + k] * b[c * 4 + i]; return r; };
function local(n) {
  if (n.matrix) return n.matrix;
  const [x, y, z, w] = n.rotation || [0, 0, 0, 1], s = n.scale || [1, 1, 1], t = n.translation || [0, 0, 0];
  return [(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0,
    2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0,
    2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0, ...t, 1];
}
async function picture(blob) {
  const b = await createImageBitmap(blob, {premultiplyAlpha: 'none', colorSpaceConversion: 'none'});
  const k = Math.min(1, 2048 / Math.max(b.width, b.height)), w = Math.max(1, Math.round(b.width * k)), h = Math.max(1, Math.round(b.height * k));
  const c = new OffscreenCanvas(w, h), g = c.getContext('2d', {willReadFrequently: true}); g.drawImage(b, 0, 0, w, h);
  return {w, h, px: g.getImageData(0, 0, w, h).data};
}
// Returns {parts: [{pos, nor, uv, idx, mat}], mats, name}; positions are in the model's own units, y up.
async function readGlb(buffer, skip = () => false) {
  const d = new DataView(buffer);
  if (buffer.byteLength < 20 || d.getUint32(0, true) !== 0x46546c67) throw new Error('This is not a .glb file. Export the model as "glTF Binary (.glb)".');
  let at = 12, g = null, bin = null;
  while (at + 8 <= buffer.byteLength) {
    const n = d.getUint32(at, true), type = d.getUint32(at + 4, true);
    if (type === 0x4e4f534a) g = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, at + 8, n)));
    if (type === 0x004e4942 && bin === null) bin = at + 8;
    at += 8 + n;
  }
  if (!g) throw new Error('This .glb file has no scene in it.');
  for (const e of g.extensionsRequired || []) if (UNSUPPORTED[e]) throw new Error(`This model uses ${UNSUPPORTED[e]}, which this page can't read. Export it again without that.`);
  if ((g.buffers || []).some(b => b.uri)) throw new Error('This model keeps its data in other files. Export it as one .glb.');
  const view = i => { const v = g.bufferViews[i]; return {start: bin + (v.byteOffset || 0), bytes: v.byteLength, stride: v.byteStride}; };
  function accessor(i) {
    const a = g.accessors[i], T = COMP[a.componentType], k = SIZE[a.type], out = new (a.normalized ? Float32Array : T)(a.count * k);
    const read = {5120: 'getInt8', 5121: 'getUint8', 5122: 'getInt16', 5123: 'getUint16', 5125: 'getUint32', 5126: 'getFloat32'}, top = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535};
    const f = a.normalized ? 1 / top[a.componentType] : 1, b = T.BYTES_PER_ELEMENT;
    if (a.bufferView !== undefined) {
      const v = view(a.bufferView), s = v.stride || k * b, o = v.start + (a.byteOffset || 0), get = read[a.componentType];
      for (let n = 0; n < a.count; n++) for (let c = 0; c < k; c++) out[n * k + c] = d[get](o + n * s + c * b, true) * f;
    }
    if (a.sparse) {
      const iv = view(a.sparse.indices.bufferView), vv = view(a.sparse.values.bufferView), it = a.sparse.indices, ib = COMP[it.componentType].BYTES_PER_ELEMENT;
      for (let n = 0; n < a.sparse.count; n++) { const q = d[read[it.componentType]](iv.start + (it.byteOffset || 0) + n * ib, true); for (let c = 0; c < k; c++) out[q * k + c] = d[read[a.componentType]](vv.start + (a.sparse.values.byteOffset || 0) + (n * k + c) * b, true) * f; }
    }
    return out;
  }
  const pics = new Map(); let lost = false;
  const image = t => {
    if (!t) return null;
    const T = g.textures[t.index], src = T.source ?? T.extensions?.EXT_texture_webp?.source ?? T.extensions?.EXT_texture_avif?.source; if (src === undefined) return null;
    if (!pics.has(src)) { const im = g.images[src], v = im.bufferView !== undefined && view(im.bufferView); pics.set(src, v ? picture(new Blob([new Uint8Array(buffer, v.start, v.bytes)], {type: im.mimeType})) : /^data:/.test(im.uri || '') ? fetch(im.uri).then(r => r.blob()).then(picture) : null); }      // never reaches for files on the web
    if (!pics.get(src)) { lost = true; return null; } return pics.get(src).then(p => ({...p, move: t.extensions?.KHR_texture_transform, set: t.extensions?.KHR_texture_transform?.texCoord ?? t.texCoord ?? 0}));
  };
  const mats = [];
  for (const m of [...g.materials || [], {}]) {
    const p = m.pbrMetallicRoughness || {}, x = m.extensions || {}, coat = x.KHR_materials_clearcoat, glass = x.KHR_materials_transmission;
    mats.push({
      name: m.name, color: p.baseColorFactor || [1, 1, 1, 1], colorT: await image(p.baseColorTexture), rough: p.roughnessFactor ?? 1, metal: p.metallicFactor ?? 1, mrT: await image(p.metallicRoughnessTexture),
      norT: await image(m.normalTexture), norS: m.normalTexture?.scale ?? 1, glow: (m.emissiveFactor || [0, 0, 0]).map(v => v * (x.KHR_materials_emissive_strength?.emissiveStrength ?? 1)), glowT: await image(m.emissiveTexture),
      coat: coat?.clearcoatFactor || 0, coatT: await image(coat?.clearcoatTexture), glass: glass?.transmissionFactor || 0, cut: m.alphaMode === 'MASK' ? m.alphaCutoff ?? .5 : m.alphaMode === 'BLEND' ? .1 : 0,
    });
  }
  const parts = [];
  const visit = (i, M, seen) => {
    const n = g.nodes[i], W = mul4(M, local(n)); if (seen > 64 || skip(n.name || '')) return;
    if (n.mesh !== undefined) for (const p of g.meshes[n.mesh].primitives) {
      if ((p.mode ?? 4) !== 4 || p.attributes.POSITION === undefined) continue;
      if (p.extensions?.KHR_draco_mesh_compression) throw new Error("This model uses Draco compression, which this page can't read. Export it again without that.");
      const P = accessor(p.attributes.POSITION), N = p.attributes.NORMAL !== undefined ? accessor(p.attributes.NORMAL) : null, c = P.length / 3;
      const pos = new Float32Array(c * 3), nor = N && new Float32Array(c * 3), idx = p.indices !== undefined ? accessor(p.indices) : Uint32Array.from({length: c}, (_, q) => q);
      // Normals turn with the cofactors of the matrix, so stretched and mirrored parts stay right.
      const C = [W[5]*W[10]-W[6]*W[9], W[6]*W[8]-W[4]*W[10], W[4]*W[9]-W[5]*W[8], W[2]*W[9]-W[1]*W[10], W[0]*W[10]-W[2]*W[8], W[1]*W[8]-W[0]*W[9], W[1]*W[6]-W[2]*W[5], W[2]*W[4]-W[0]*W[6], W[0]*W[5]-W[1]*W[4]];
      const side = W[0] * C[0] + W[1] * C[1] + W[2] * C[2] < 0 ? -1 : 1;
      for (let q = 0; q < c; q++) for (let k = 0; k < 3; k++) {
        pos[q * 3 + k] = W[k] * P[q * 3] + W[4 + k] * P[q * 3 + 1] + W[8 + k] * P[q * 3 + 2] + W[12 + k];
        if (N) nor[q * 3 + k] = side * (C[k] * N[q * 3] + C[3 + k] * N[q * 3 + 1] + C[6 + k] * N[q * 3 + 2]);
      }
      parts.push({pos, nor, idx, uv: [0, 1].map(s => p.attributes['TEXCOORD_' + s] !== undefined ? accessor(p.attributes['TEXCOORD_' + s]) : null), paint: p.attributes.COLOR_0 !== undefined ? {data: accessor(p.attributes.COLOR_0), k: SIZE[g.accessors[p.attributes.COLOR_0].type]} : null, mat: mats[p.material ?? mats.length - 1]});
    }
    for (const q of n.children || []) visit(q, W, seen + 1);
  };
  const kids = new Set((g.nodes || []).flatMap(n => n.children || []));
  for (const r of g.scenes?.[g.scene || 0]?.nodes || (g.nodes || []).map((_, i) => i).filter(i => !kids.has(i))) visit(r, I4, 0);
  if (!parts.some(p => p.idx.length)) throw new Error('There are no triangles in this model.');
  return {parts, lost};
}

// ---------- triangles → surface voxels ----------
const LIN = Float32Array.from({length: 256}, (_, i) => { const c = i / 255; return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; });
const wrap = (v, n) => { v = Math.floor((v - Math.floor(v)) * n); return v < n ? v : n - 1; };
const UV = new Float64Array(4);                       // the current point's place in the model's two texture layouts
function place(part, i, j, k, A, B, C) {
  for (let s = 0; s < 2; s++) { const u = part.uv[s] || part.uv[0]; if (u) { UV[s * 2] = u[i * 2] * A + u[j * 2] * B + u[k * 2] * C; UV[s * 2 + 1] = u[i * 2 + 1] * A + u[j * 2 + 1] * B + u[k * 2 + 1] * C; } }
}
function texel(t, part) {                             // index of the picture's pixel under that point, or -1
  if (!t || !part.uv[0]) return -1;
  let u = UV[t.set * 2], v = UV[t.set * 2 + 1]; const m = t.move;
  if (m) { const s = m.scale || [1, 1], o = m.offset || [0, 0], r = m.rotation || 0, a = u * s[0], b = v * s[1]; u = Math.cos(r) * a + Math.sin(r) * b + o[0]; v = -Math.sin(r) * a + Math.cos(r) * b + o[1]; }
  return (wrap(v, t.h) * t.w + wrap(u, t.w)) * 4;
}
// Visits points spread evenly over every triangle, closer together than a voxel.
function scatter(model, toGrid, step, fn) {
  const a = [0, 0, 0], b = [0, 0, 0], c = [0, 0, 0], p = [0, 0, 0];
  for (const part of model.parts) {
    const {pos, idx} = part;
    for (let t = 0; t + 2 < idx.length; t += 3) {
      const i = idx[t], j = idx[t + 1], k = idx[t + 2];
      for (let q = 0; q < 3; q++) { a[q] = toGrid(pos[i * 3 + q], q); b[q] = toGrid(pos[j * 3 + q], q); c[q] = toGrid(pos[k * 3 + q], q); }
      const e = Math.max(len(a[0]-b[0], a[1]-b[1], a[2]-b[2]), len(b[0]-c[0], b[1]-c[1], b[2]-c[2]), len(c[0]-a[0], c[1]-a[1], c[2]-a[2]));
      const gx = (b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]), gy = (b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]), gz = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
      const area = len(gx, gy, gz) / 2; if (!(area > 0)) continue;
      const n = Math.max(1, Math.ceil(e / step)), w = area / (n * n), face = [gx / area / 2, gy / area / 2, gz / area / 2];
      for (let u = 0; u < n; u++) for (let v = 0; v < n - u; v++) for (let up = 0; up < (v < n - u - 1 ? 2 : 1); up++) {
        const B = (u + (up ? 2 : 1) / 3) / n, C = (v + (up ? 2 : 1) / 3) / n, A = 1 - B - C;
        for (let q = 0; q < 3; q++) p[q] = a[q] * A + b[q] * B + c[q] * C;
        fn(p, part, i, j, k, A, B, C, w, face);
      }
    }
  }
}
// One entry per surface voxel: place, facing direction, color, roughness, metal, clear coat, glass, glow.
function voxelize(model, longest = 176) {
  const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30];
  for (const {pos, idx} of model.parts) for (const i of idx) for (let q = 0; q < 3; q++) { const v = pos[i * 3 + q]; if (v < lo[q]) lo[q] = v; if (v > hi[q]) hi[q] = v; }
  const size = hi.map((h, q) => h - lo[q]), scale = (longest - 2.04) / Math.max(...size);      // a hair under, so flat sides never sit right between two voxels
  if (!isFinite(scale)) throw new Error('This model has no size.');
  const dim = size.map(s => Math.max(3, Math.ceil(s * scale) + 2)), [X, Y, Z] = dim, XY = X * Y, N = XY * Z;
  const shift = size.map((s, q) => (dim[q] - s * scale) / 2), toGrid = (v, q) => (v - lo[q]) * scale + shift[q];
  const cell = p => Math.floor(p[0]) + X * (Math.floor(p[1]) + Y * Math.floor(p[2]));
  const opaque = (part, i, j, k, A, B, C) => { const m = part.mat; if (!m.cut) return true; place(part, i, j, k, A, B, C); const t = texel(m.colorT, part); return m.color[3] * (t < 0 ? 1 : m.colorT.px[t + 3] / 255) >= m.cut; };
  const full = new Uint8Array(N);
  scatter(model, toGrid, .3, (p, part, i, j, k, A, B, C) => { if (opaque(part, i, j, k, A, B, C)) full[cell(p)] = 1; });
  const out = outside(dim, full), id = new Int32Array(N).fill(-1), cells = [];
  for (let i = 0; i < N; i++) if (full[i] && shows(dim, out, i)) { id[i] = cells.length; cells.push(i); }
  // Which way is out, from a small neighbourhood, and how sure that is (not at all for a thin sheet open on both sides).
  const n = cells.length, away = new Float32Array(n * 3), sure = new Float32Array(n), acc = new Float32Array(n * 14);
  cells.forEach((i, q) => {
    const x = i % X, y = ((i / X) | 0) % Y, z = (i / XY) | 0; let ax = 0, ay = 0, az = 0;
    for (let c = -2; c <= 2; c++) for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) {
      const u = x + a, v = y + b, w = z + c;
      if (u < 0 || v < 0 || w < 0 || u >= X || v >= Y || w >= Z || out[u + X * (v + Y * w)]) { ax += a; ay += b; az += c; }
    }
    const l = len(ax, ay, az) || 1; away[q * 3] = ax / l; away[q * 3 + 1] = ay / l; away[q * 3 + 2] = az / l; sure[q] = Math.min(1, l / 55);
  });
  let wasP = null, wasI = -1, wasJ = -1, wasK = -1, T = null;
  scatter(model, toGrid, .4, (p, part, i, j, k, A, B, C, w, face) => {
    const q = id[cell(p)]; if (q < 0 || !opaque(part, i, j, k, A, B, C)) return;
    const m = part.mat, N0 = part.nor; let nx = face[0], ny = face[1], nz = face[2]; place(part, i, j, k, A, B, C);
    if (N0) { nx = N0[i*3]*A+N0[j*3]*B+N0[k*3]*C; ny = N0[i*3+1]*A+N0[j*3+1]*B+N0[k*3+1]*C; nz = N0[i*3+2]*A+N0[j*3+2]*B+N0[k*3+2]*C; const l = len(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l; }
    const t = texel(m.norT, part);
    if (t >= 0) {                                     // bend the direction by the normal map
      if (part !== wasP || i !== wasI || j !== wasJ || k !== wasK) {
        const u = part.uv[m.norT.set] || part.uv[0], P = part.pos, u1 = u[j*2]-u[i*2], v1 = u[j*2+1]-u[i*2+1], u2 = u[k*2]-u[i*2], v2 = u[k*2+1]-u[i*2+1], det = u1 * v2 - u2 * v1;
        T = Math.abs(det) > 1e-14 ? [0, 1, 2].map(s => ((P[j*3+s]-P[i*3+s]) * v2 - (P[k*3+s]-P[i*3+s]) * v1) / det).concat(det < 0 ? -1 : 1) : null; wasP = part; wasI = i; wasJ = j; wasK = k;
      }
      if (T) {
        const nt = nx * T[0] + ny * T[1] + nz * T[2]; let a = T[0] - nx * nt, b = T[1] - ny * nt, c = T[2] - nz * nt; const tl = len(a, b, c) || 1; a /= tl; b /= tl; c /= tl;
        const bx = (ny * c - nz * b) * T[3], by = (nz * a - nx * c) * T[3], bz = (nx * b - ny * a) * T[3], px = m.norT.px;
        // glTF pictures run downward, so "up" in the map is against v
        const mx = (px[t] / 127.5 - 1) * m.norS, my = (px[t + 1] / 127.5 - 1) * m.norS, mz = Math.max(px[t + 2] / 127.5 - 1, .05);
        const rx = a * mx - bx * my + nx * mz, ry = b * mx - by * my + ny * mz, rz = c * mx - bz * my + nz * mz, l = len(rx, ry, rz) || 1; nx = rx / l; ny = ry / l; nz = rz / l;
      }
    }
    const f = nx * away[q * 3] + ny * away[q * 3 + 1] + nz * away[q * 3 + 2]; w *= Math.max(1 - sure[q] + sure[q] * (f + .25), .002);
    const o = q * 14, tc = texel(m.colorT, part), tr = texel(m.mrT, part), tg = texel(m.glowT, part), tk = texel(m.coatT, part), pt = part.paint;
    acc[o] += nx * w; acc[o + 1] += ny * w; acc[o + 2] += nz * w;
    for (let c = 0; c < 3; c++) {
      acc[o + 3 + c] += w * m.color[c] * (tc < 0 ? 1 : LIN[m.colorT.px[tc + c]]) * (pt ? pt.data[i*pt.k+c]*A + pt.data[j*pt.k+c]*B + pt.data[k*pt.k+c]*C : 1);
      acc[o + 10 + c] += w * m.glow[c] * (tg < 0 ? 1 : LIN[m.glowT.px[tg + c]]);
    }
    acc[o + 6] += w * m.rough * (tr < 0 ? 1 : m.mrT.px[tr + 1] / 255); acc[o + 7] += w * m.metal * (tr < 0 ? 1 : m.mrT.px[tr + 2] / 255);
    acc[o + 8] += w * m.coat * (tk < 0 ? 1 : m.coatT.px[tk] / 255); acc[o + 9] += w * m.glass; acc[o + 13] += w;
  });
  // A voxel that a triangle only grazed may have caught no point: it borrows from a neighbour.
  cells.forEach((i, q) => {
    if (acc[q * 14 + 13]) return;
    for (let c = -1; c <= 1; c++) for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
      const e = id[i + a + X * b + XY * c]; if (e >= 0 && acc[e * 14 + 13] > acc[q * 14 + 13]) acc.copyWithin(q * 14, e * 14, e * 14 + 14);
    }
  });
  const dirs = cells.map((i, q) => {
    const o = q * 14, v = away.subarray(q * 3, q * 3 + 3), d = unit([acc[o], acc[o + 1], acc[o + 2]]);
    return !acc[o + 13] || sure[q] > .5 && dot(d, v) < -.2 ? [...v] : d;
  });
  // A sheet that can be seen from behind gets a second layer there, so each side has nets of its own.
  const all = cells.map((i, q) => [i, q, 1]);
  cells.forEach((i, q) => {
    const d = dirs[q], a = d.map(Math.abs), ax = a[0] > a[1] ? (a[0] > a[2] ? 0 : 2) : (a[1] > a[2] ? 1 : 2), p = [i % X, ((i / X) | 0) % Y, (i / XY) | 0];
    p[ax] -= Math.sign(d[ax]); if (p[ax] < 0 || p[ax] >= dim[ax]) return;
    const b = p[0] + X * (p[1] + Y * p[2]); if (out[b] && !full[b]) { full[b] = 1; all.push([b, q, -1]); }
  });
  const out2 = outside(dim, full), keep = all.filter(([i]) => shows(dim, out2, i)), c = keep.length;
  const S = {dim, count: c, scale, shift, lo, at: new Uint8Array(c * 3), n: new Float32Array(c * 3), color: new Float32Array(c * 3), rough: new Float32Array(c), metal: new Float32Array(c), coat: new Float32Array(c), glass: new Float32Array(c), glow: new Float32Array(c * 3)};
  keep.forEach(([i, q, side], e) => {
    const o = q * 14, w = acc[o + 13] || 1;
    for (let k = 0; k < 3; k++) { S.n[e * 3 + k] = dirs[q][k] * side; S.color[e * 3 + k] = acc[o + 3 + k] / w; S.glow[e * 3 + k] = acc[o + 10 + k] / w; }
    S.at[e * 3] = i % X; S.at[e * 3 + 1] = ((i / X) | 0) % Y; S.at[e * 3 + 2] = (i / XY) | 0;
    S.rough[e] = acc[o + 6] / w; S.metal[e] = acc[o + 7] / w; S.coat[e] = acc[o + 8] / w; S.glass[e] = acc[o + 9] / w;
  });
  return S;
}
// Empty cells that can be reached from the edge of the box.
function outside([X, Y, Z], full) {
  const N = full.length, out = new Uint8Array(N), todo = new Int32Array(N); let top = 0;
  const add = i => { if (!full[i] && !out[i]) { out[i] = 1; todo[top++] = i; } };
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) if (!x || !y || !z || x === X - 1 || y === Y - 1 || z === Z - 1) add(i);
  while (top) {
    const i = todo[--top], x = i % X, y = ((i / X) | 0) % Y, z = (i / (X * Y)) | 0;
    if (x) add(i - 1); if (x < X - 1) add(i + 1); if (y) add(i - X); if (y < Y - 1) add(i + X); if (z) add(i - X * Y); if (z < Z - 1) add(i + X * Y);
  }
  return out;
}
function shows([X, Y, Z], out, i) {
  const x = i % X, y = ((i / X) | 0) % Y, z = (i / (X * Y)) | 0;
  return !x || !y || !z || x === X - 1 || y === Y - 1 || z === Z - 1 || out[i - 1] || out[i + 1] || out[i - X] || out[i + X] || out[i - X * Y] || out[i + X * Y];
}

// ---------- surface voxels → volume and nets ----------
// Behaviours learned from Blender renders of test spheres (behaviours.js): how paint, shine, metal and clear coat of
// each roughness answer to light, as lobe widths and strengths for the same four neurons.
function look(list, r) { const x = clamp(r, 0, 1) * (list.length - 1), i = Math.min(Math.floor(x), list.length - 2), f = x - i; return list[i].map((v, k) => k && k % 2 ? Math.exp(Math.log(v) * (1 - f) + Math.log(list[i + 1][k]) * f) : v * (1 - f) + list[i + 1][k] * f); }
function behave(B, color, rough, metal, coat, glass) {
  // entries are [matte, k1, soft, k2, sharp]; odd places are lobe widths, blended as ratios
  const d = look(B.paint, rough), m = look(B.metal, rough), w = metal > .5 ? m : d, c = new Float32Array(12), part = 1 - coat * B.coat[2];
  let k1 = w[1], k2 = w[3];
  for (let q = 0; q < 3; q++) {
    c[q * 4] = part * ((1 - metal) * d[0] * B.diffuse * color[q] * (1 - glass) + metal * m[0] * color[q]);
    c[q * 4 + 1] = part * ((1 - metal) * d[2] + metal * m[2] * color[q]); c[q * 4 + 2] = part * ((1 - metal) * d[4] + metal * m[4] * color[q]);
  }
  if (coat > .02) {                                   // the coat needs the Sharp neuron; the base below keeps its light in Soft
    // Nets on pixels give the two base highlights one width between theirs, by how much light each holds.
    if (B.merge) { let a = 0, b = 0; for (let q = 0; q < 3; q++) { a += c[q * 4 + 1] / k1; b += c[q * 4 + 2] / k2; } const k = a + b > 0 ? Math.exp((a * Math.log(k1) + b * Math.log(k2)) / (a + b)) : k1; for (let q = 0; q < 3; q++) c[q * 4 + 1] *= k / k1; k1 = k; }
    const keep = k1 / k2; for (let q = 0; q < 3; q++) { c[q * 4 + 1] += c[q * 4 + 2] * keep; c[q * 4 + 2] = coat * B.coat[1]; } k2 = B.coat[0];
  }
  // The fourth column says how much of the surroundings it mirrors, for live bounced light.
  const at = (l, x) => { const i = Math.min(Math.floor(x * 10), 9); return l[i] + (l[i + 1] - l[i]) * (x * 10 - i); }, r = clamp(rough, 0, 1);
  for (let q = 0; q < 3; q++) c[q * 4 + 3] = part * ((1 - metal) * at(B.paintMirror, r) + metal * at(B.metalMirror, r) * color[q]) + coat * B.coat[2];
  return {s: B.wrap, k1, k2, c, blur: coat > .5 ? .03 : r};
}
function writeLearned(W, o, n, net, noLamp) {
  const a = 4 * net.k1, b = 4 * net.k2;
  for (let i = 0; i < 3; i++) { W[o + i] = (1 - net.s) * n[i]; W[o + 4 + i] = a * n[i]; W[o + 8 + i] = b * n[i]; W[o + 12 + i] = 0; W[o + 28 + i] = noLamp[i]; }
  W[o + 3] = net.s; W[o + 7] = 1 - a; W[o + 11] = 1 - b; W[o + 15] = -net.blur; W.set(net.c, o + 16); W[o + 31] = V.MAT.LEARNED;
}
function ruleFor(rough, metal, coat, glow) { return glow > .3 ? V.MAT.GLOW : metal > .5 ? V.MAT.METAL : rough < .35 || coat > .5 ? V.MAT.SHINY : V.MAT.MATTE; }
// how: 'rules', 'learned' (from the spheres), or 'taught' (needs S.taught, trained on renders of this very model)
function build(S, name, how, B) {
  const {dim, count} = S, [X, Y, Z] = dim, XY = X * Y, full = new Uint8Array(XY * Z), own = new Int32Array(XY * Z).fill(-1);
  for (let q = 0; q < count; q++) { const i = S.at[q * 3] + X * (S.at[q * 3 + 1] + Y * S.at[q * 3 + 2]); full[i] = 1; own[i] = q; }
  const out = S.out || (S.out = outside(dim, full)), vol = new Uint32Array(full.length), solid = full;
  for (let i = 0; i < solid.length; i++) if (!out[i]) solid[i] = 1;
  const dist = S.dist || (S.dist = V.skips(dim, solid)), nets = new Float32Array(count * V.FLOATS), SIDES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const empty = (x, y, z) => x < 0 || y < 0 || z < 0 || x >= X || y >= Y || z >= Z || out[x + X * (y + Y * z)];
  for (let i = 0; i < vol.length; i++) vol[i] = !solid[i] ? dist[i] : own[i] < 0 ? (V.SOLID | V.INSIDE) >>> 0 : (V.SOLID | own[i]) >>> 0;
  for (let q = 0; q < count; q++) {
    const [x, y, z] = S.at.subarray(q * 3, q * 3 + 3), n = S.n.subarray(q * 3, q * 3 + 3), col = S.color.subarray(q * 3, q * 3 + 3), glow = S.glow.subarray(q * 3, q * 3 + 3), o = q * V.FLOATS;
    let best = -9, go = SIDES[0]; for (const s of SIDES) if (empty(x + s[0], y + s[1], z + s[2]) && dot(s, n) > best) { best = dot(s, n); go = s; }
    let open = 0; for (let k = 1; k <= 4; k++) open += empty(Math.round(x + go[0] + n[0] * k * 2), Math.round(y + go[1] + n[1] * k * 2), Math.round(z + go[2] + n[2] * k * 2)) ? .25 : 0;
    if (how === 'rules') {
      const m = ruleFor(S.rough[q], S.metal[q], S.coat[q], glow[0] + glow[1] + glow[2]);
      V.writeNet(nets, o, n, m === V.MAT.GLOW ? glow : col, m, .3 + .7 * open, 0);
    } else {
      const net = behave(B, col, S.rough[q], S.metal[q], S.coat[q], S.glass[q]); let dark = [0, 1, 2].map(k => .03 * (.3 + .7 * open) * col[k] + glow[k]);
      let face = n;
      if (how === 'taught') {                         // facing, wrap, two widths, 9 strengths, and its look under an even sky
        const t = S.taught.subarray(q * 18, q * 18 + 18); face = t; net.s = t[3]; net.k1 = t[4]; net.k2 = t[5];
        for (let k = 0; k < 9; k++) net.c[(k / 3 | 0) * 4 + k % 3] = t[6 + k];
        dark = [0, 1, 2].map(k => .03 * t[15 + k] + glow[k]);
      }
      writeLearned(nets, o, face, net, dark);
    }
    nets[o + 32] = x + .5 + go[0]; nets[o + 33] = y + .5 + go[1]; nets[o + 34] = z + .5 + go[2]; nets[o + 35] = V.pack(open, 0);
  }
  return {name, dim, vol, nets, count};
}

// The toy car's file: its voxels and what each one learned, packed by tools/render-lab/pack_voxels.py.
async function unpack(gz, J) {
  const b = await new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(), S = {...J.grid, count: J.count}, T = {u1: Uint8Array, i2: Int16Array, f2: Uint16Array};
  const half = h => { const e = h >> 10 & 31, m = h & 1023; return (h >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -24 * m); };
  for (const [name, type, k, at, top] of J.parts) {
    const raw = new T[type](b, at, J.count * k);
    S[name] = name === 'at' ? raw : type === 'f2' ? Float32Array.from(raw, half) : Float32Array.from(raw, v => v * top);
  }
  for (const key of ['n', 'face']) for (let q = 0; q < J.count; q++) S[key].set(unit(S[key].subarray(q * 3, q * 3 + 3)), q * 3);
  S.color = S.color.map(v => v * v); S.taught = new Float32Array(J.count * 18);
  for (let q = 0; q < J.count; q++) { const o = q * 18; S.taught.set(S.face.subarray(q * 3, q * 3 + 3), o); S.taught[o + 3] = S.wrap[q]; S.taught.set(S.width.subarray(q * 2, q * 2 + 2), o + 4); S.taught.set(S.strength.subarray(q * 9, q * 9 + 9), o + 6); S.taught.set(S.sky.subarray(q * 3, q * 3 + 3), o + 15); }
  return S;
}

root.VoxelModel = {unpack, readGlb, voxelize, outside, behave, build, writeLearned, ruleFor};
})(typeof globalThis !== 'undefined' ? globalThis : this);
