// Pixel Nets, copyright 2026 Kornél Lajos Varga. All rights reserved. https://kornellvarga.github.io/pixel-nets-demos/
// Voxel nets: the math behind the voxel lab. Runs in the browser and in Node (tests/voxel-lab.test.mjs).
//
// Same idea as the 2D demos, one step up: every surface VOXEL holds its own tiny net, and rules write its weights.
// The 2D nets had the viewer baked in (always straight above). Here the viewer moves, so it becomes an input:
//   Matte and Back read the lamp direction L.  Soft and Sharp read H, halfway between lamp and viewer.
// The weights then never change, whatever the lamp, the camera or the object does.
(function (root) {
'use strict';

const MAT = {MATTE: 0, SHINY: 1, METAL: 2, JADE: 3, GLOW: 4, LEARNED: 5};
const MAT_NAMES = ['Matte', 'Shiny', 'Metal', 'Translucent', 'Glow', 'Learned from Blender'];
const SOLID = 0x80000000, INSIDE = 0xffffff;     // volume cell: SOLID | net id, or the distance to the nearest solid
const LAYERS = 9;                                // texels of 4 floats per net: 4 neurons, 3 color rows, no-lamp, place
const FLOATS = LAYERS * 4;

const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const mix = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const len = Math.hypot;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const l = len(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const hash = (x, y = 0, z = 0) => {
  let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(z | 0, 2147483647 - 1234567);
  h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
};
function noise(x, y, z) {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const s = t => t * t * (3 - 2 * t), u = s(x - i), v = s(y - j), w = s(z - k);
  const f = (a, b, c) => hash(i + a, j + b, k + c);
  return mix(mix(mix(f(0,0,0), f(1,0,0), u), mix(f(0,1,0), f(1,1,0), u), v),
             mix(mix(f(0,0,1), f(1,0,1), u), mix(f(0,1,1), f(1,1,1), u), v), w);
}

// ---------- the rules: one voxel's facing direction, color and material in, 31 weights out ----------
// A lobe k·(R·L) − (k−1) in the 2D rules has the same width as 4k·(N·H) − (4k−1): H swings half as far as L.
const RULES = [
  // wrap, matte, [soft k, gain], [sharp k, gain], back, ambient, highlight takes the surface color
  {b: .4,  m: 1,   soft: [4, .05],  sharp: [1, 0],    back: 0,   amb: .03,  tint: 0},
  {b: .25, m: .85, soft: [8, .12],  sharp: [60, 1.4], back: 0,   amb: .025, tint: 0},
  {b: .2,  m: .06, soft: [5, .8],   sharp: [30, 1.6], back: 0,   amb: .03,  tint: 1},
  {b: .5,  m: .5,  soft: [6, .1],   sharp: [80, 1.2], back: 1.6, amb: .04,  tint: 0},
  {b: .4,  m: .3,  soft: [1, 0],    sharp: [1, 0],    back: 0,   amb: 1.15, tint: 0},
];
// How open and how thin a spot is, packed into one number below 1. It sits behind the object's number in slot 35.
const pack = (open, thin) => (Math.round(clamp(open, 0, 1) * 63) + clamp(thin, 0, 1) * .98) / 64;
function writeNet(W, o, n, color, mat, open, thin) {
  const r = RULES[mat], kf = 4 * r.soft[0], ks = 4 * r.sharp[0];
  for (let i = 0; i < 3; i++) {
    W[o + i] = (1 - r.b) * n[i];
    W[o + 4 + i] = r.soft[1] ? kf * n[i] : 0;
    W[o + 8 + i] = r.sharp[1] ? ks * n[i] : 0;
    W[o + 12 + i] = r.back ? -n[i] : 0;
    const a = color[i], hi = r.tint ? a : 1;
    W[o + 16 + i * 4] = r.m * a;
    W[o + 17 + i * 4] = r.soft[1] * hi;
    W[o + 18 + i * 4] = r.sharp[1] * hi;
    W[o + 19 + i * 4] = r.back * thin * a;
    W[o + 28 + i] = r.amb * a * (mat === MAT.GLOW ? 1 : open);
  }
  W[o + 3] = r.b; W[o + 7] = r.soft[1] ? 1 - kf : 0; W[o + 11] = r.sharp[1] ? 1 - ks : 0; W[o + 15] = 0;
  W[o + 31] = mat;
}
// Run one net on the CPU, exactly like the shader: L and H are unit vectors in the object's own space.
function runNet(W, o, L, H) {
  const a = [0, 1, 2, 3].map(k => {
    const d = k === 0 || k === 3 ? L : H, p = o + k * 4;
    return Math.max(W[p] * d[0] + W[p + 1] * d[1] + W[p + 2] * d[2] + W[p + 3], 0) ** 2;
  });
  return {act: a, rgb: [0, 1, 2].map(c => a.reduce((s, v, k) => s + v * W[o + 16 + c * 4 + k], 0))};
}

// ---------- shapes: distance (negative inside) plus a paint rule ----------
const box = (x, y, z, a, b, c) => {
  const p = Math.abs(x) - a, q = Math.abs(y) - b, r = Math.abs(z) - c;
  return len(Math.max(p, 0), Math.max(q, 0), Math.max(r, 0)) + Math.min(Math.max(p, q, r), 0);
};
const ball = (x, y, z, r) => len(x, y, z) - r;
const egg = (x, y, z, a, b, c) => { const k = len(x / a, y / b, z / c); return (k - 1) * Math.min(a, b, c); };
const drum = (a, b, h, r, half) => { const p = len(a, b) - r, q = Math.abs(h) - half; return len(Math.max(p, 0), Math.max(q, 0)) + Math.min(Math.max(p, q), 0); };
const blend = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * .25; };
const limb = (x, y, z, a, b, r0, r1) => {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], p = [x - a[0], y - a[1], z - a[2]];
  const t = clamp(dot(p, d) / dot(d, d), 0, 1);
  return len(p[0] - d[0] * t, p[1] - d[1] * t, p[2] - d[2] * t) - mix(r0, r1, t);
};

const FLOOR = 9, POOL = [40, 120, 19];
const COLUMNS = [[30, 30, 58], [130, 30, 58], [134, 138, 24]];
const brick = (u, v) => {                          // distance to the nearest joint, and which brick this is
  const row = Math.floor(v / 8), s = u / 16 + (row & 1) * .5, col = Math.floor(s);
  const fu = (s - col) * 16, fv = v - row * 8;
  return [Math.min(fu, 16 - fu, fv, 8 - fv), hash(col, row, 7)];
};
// Walls break off column by column, and never leave a thin slice of a brick standing on a joint.
const ledge = top => { const over = (top - 1) % 8; return over < 2.2 ? top - over - .4 : top; };
// The ruin, with or without plinths on its floor.
const ruin = PLINTHS => ({
  name: 'Ruin', dim: [160, 72, 160], scale: 1,
  sdf(x, y, z) {
    // floor: tiles with bevelled joints, sunk where the lava is
    const tx = x / 20, tz = z / 20, ix = Math.floor(tx), iz = Math.floor(tz);
    const fx = (tx - ix) * 20, fz = (tz - iz) * 20, joint = Math.min(fx, 20 - fx, fz, 20 - fz);
    let h = FLOOR + (hash(ix, iz, 3) - .5) * 1.1 - 1.6 * (1 - smooth(.3, 1.5, joint));
    const pr = len(x - POOL[0], z - POOL[1]);
    if (pr < POOL[2] + 2.5) h = 5.5 + .9 * noise(x * .16, 0, z * .16);
    let d = Math.max((y - h) * .8, box(x - 80, 0, z - 80, 78, 99, 78));
    if (pr < 40) d = Math.min(d, Math.max(y - FLOOR - 2.4 - (hash(Math.floor(Math.atan2(z - POOL[1], x - POOL[0]) * 2.86), 5) - .5) * 1.2, Math.abs(pr - POOL[2] - 2.5) - 2.5));      // a ring of stones around the lava
    // back wall with an arched doorway, and a lower side wall
    const topB = ledge(59 - 9 * hash(Math.floor(x / 16), 11) - 12 * smooth(120, 158, Math.floor(x / 16) * 16 + 8));
    const jb = brick(x, y - 1), bev = 1.1 * (1 - smooth(.2, 1.3, jb[0])) - (jb[1] - .5) * .9;
    let w = box(x - 80, y - topB / 2, z - 8, 78, topB / 2, 5) + bev;
    const ax = x - 80, gate = y < 34 ? Math.abs(ax) - 14 : len(ax, y - 34) - 14;
    w = Math.max(w, -gate);
    const arch = Math.max(Math.abs(gate - 1.7) - 2, Math.abs(z - 8) - 7, 6 - y);
    d = Math.min(d, w, arch);
    const topS = ledge(46 - 10 * hash(Math.floor(z / 16), 12) - 22 * smooth(80, 150, Math.floor(z / 16) * 16 + 8)), js = brick(z, y - 1);
    d = Math.min(d, box(x - 8, y - topS / 2, z - 78, 5, topS / 2, 74) + 1.1 * (1 - smooth(.2, 1.3, js[0])) - (js[1] - .5) * .9);
    for (const [cx, cz, top] of COLUMNS) {
      const u = x - cx, v = z - cz, rr = len(u, v);
      if (rr > 13) continue;
      const flute = .7 * Math.abs(Math.sin(Math.atan2(v, u) * 6)), broken = top < 40 ? 4 * noise(x * .25, 3, z * .25) : 0;
      d = Math.min(d, Math.max(rr - 6.2 + .8 - flute, y - top + broken), box(u, y - FLOOR - 2, v, 9, 2.6, 9));
      if (top > 40) d = Math.min(d, box(u, y - top, v, 9, 2.4, 9), drum(u, v, y - top + 4, 8, 1.5));
    }
    for (const [cx, cz] of PLINTHS) d = Math.min(d, drum(x - cx, z - cz, y - FLOOR, 13, 3) - .4, drum(x - cx, z - cz, y - FLOOR, 10.5, 5) - .4);
    return d;
  },
  paint(x, y, z) {
    const g = .82 + .3 * noise(x * .35, y * .35, z * .35), s = (a, m = MAT.MATTE) => [a.map(v => v * g), m];
    const pr = len(x - POOL[0], z - POOL[1]);
    if (pr < POOL[2] && y < 8.2) {
      const c = noise(x * .16, 0, z * .16) * .7 + noise(x * .4, 4, z * .4) * .3;
      return c > .62 ? [[.09, .05, .045], MAT.MATTE] : [[2.6 * (1 - c * .5), .62 * (1 - c), .07], MAT.GLOW];
    }
    const ax = x - 80, gate = y < 34 ? Math.abs(ax) - 14 : len(ax, y - 34) - 14;
    if (z < 17 && y > 8 && gate > -1 && gate < 4) return s([.62, .55, .42]);
    if (x < 15 && y > FLOOR + 1.5 && z > 4) return s(brick(z, y - 1)[0] < .8 ? [.22, .12, .1] : [.66, .17, .11]);
    if (z < 14.5 && y > FLOOR + 1.5) {
      // glowing runes cut into a row of bricks
      const [j, id] = brick(x, y - 1), u = ((x / 16 + (Math.floor((y - 1) / 8) & 1) * .5) % 1) * 16, v = (y - 1) % 8;
      if (Math.floor((y - 1) / 8) === 3 && z > 11.5 && Math.abs(ax) > 20 && j > 1.2) {
        const k = Math.floor(id * 4), q = Math.abs(u - 8);
        const on = k === 0 ? q < 1 || (Math.abs(v - 4) < .8 && q < 4) : k === 1 ? Math.abs(q - v * .6) < .8 : k === 2 ? Math.abs(len(u - 8, v - 4) - 2.4) < .7 : Math.abs(q - 2.5) < .8;
        if (on) return [[.25, 1.0, 1.5], MAT.GLOW];
      }
      return s(j < .8 ? [.14, .14, .17] : [.34 + .08 * id, .35 + .06 * id, .42]);
    }
    for (const [cx, cz] of COLUMNS) if (len(x - cx, z - cz) < 13 && y > FLOOR + .8) return s([.64, .6, .52]);
    for (const [cx, cz] of PLINTHS) if (len(x - cx, z - cz) < 14.5 && y > FLOOR + 1) return s([.5, .47, .46]);
    const t = hash(Math.floor(x / 20), Math.floor(z / 20), 9);
    if (noise(x * .07, 8, z * .07) > .66 && y > FLOOR - 1) return s([.2, .36, .12]);
    return s([.4 + .12 * t, .38 + .09 * t, .37 + .04 * t]);
  },
});
const stage = ruin([[46, 66], [122, 96], [88, 128]]), courtyard = ruin([]);

const KNOT = Array.from({length: 180}, (_, i) => {
  const t = i / 180 * Math.PI * 2, r = 15.5 + 6.5 * Math.cos(3 * t);
  return [r * Math.cos(2 * t), r * Math.sin(2 * t), 8.5 * Math.sin(3 * t)];
});
const nearKnot = (x, y, z) => {
  let best = 1e9, at = 0;
  for (let i = 0; i < KNOT.length; i++) { const p = KNOT[i], a = x - p[0], b = y - p[1], c = z - p[2], d = a * a + b * b + c * c; if (d < best) { best = d; at = i; } }
  return [Math.sqrt(best), at];
};
const D = [64, 64, 64];
const HOLES = [];
for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
  const m = Math.abs(a) + Math.abs(b) + Math.abs(c); if (m === 1 || m === 3) HOLES.push(unit([a, b, c]));
}
const things = [
  {name: 'Medallion', dim: D, scale: .5, at: [122, 32, 96], spin: [.25, .9, .1],
    sdf(x, y, z) {
      const r = len(x, y), ring = Math.abs(r - 11.5) - 1.8;
      let d = drum(x, y, z, 27, 2.2);
      d = Math.min(d, len(r - 26, z) - 3.6, Math.max(ring, Math.abs(z) - 3.7), egg(x, y, z, 6.5, 6.5, 6.5));
      for (let k = 0; k < 8; k++) { const t = (k + .5) * Math.PI / 4; d = Math.max(d, -(len(x - 18.8 * Math.cos(t), y - 18.8 * Math.sin(t)) - 3.1)); }
      return d;
    },
    paint(x, y, z) { return len(x, y) < 6.3 && Math.abs(z) > 3.4 ? [[.75, .03, .06], MAT.SHINY] : [[1, .68, .26], MAT.METAL]; }},
  {name: 'Glazed knot', dim: D, scale: .5, at: [88, 33, 128], spin: [.5, .35, .4],
    sdf(x, y, z) { return nearKnot(x, y, z)[0] - 5.2; },
    paint(x, y, z) { const i = nearKnot(x, y, z)[1] % 30; return [i < 5 ? [.9, .86, .74] : [.03, .33, .42], MAT.SHINY]; }},
  {name: 'Jade cat', dim: D, scale: .5, at: [46, 31, 66], spin: [0, .6, 0],
    sdf(x, y, z) {
      const ex = Math.abs(x);
      let d = egg(x, y + 11, z + 2, 12, 15, 12);
      d = blend(d, egg(x, y - 2, z - 2, 8.5, 12, 8), 7);
      d = blend(d, egg(x, y - 14, z - 5, 10.5, 9, 9), 3);
      d = blend(d, limb(ex, y, z, [6.5, 18, 4], [8.6, 28, 3], 4, .7), 2);
      d = blend(d, limb(ex, y, z, [4.6, -4, 8], [4.6, -24, 11], 3.4, 3.6), 3);
      d = blend(d, egg(x, y - 11, z - 13, 4.2, 3, 3), 2);
      d = blend(d, limb(x, y, z, [6, -22, -11], [17, -21, 0], 3.2, 3), 2);
      d = blend(d, limb(x, y, z, [17, -21, 0], [14, -22, 13], 3, 2.2), 2);
      return Math.max(d, -(y + 27));
    },
    paint(x, y, z) {
      if (z > 9 && len(Math.abs(x) - 4.6, (y - 15.5) * 1.2) < 2) return [[1.5, .95, .2], MAT.GLOW];
      const v = noise(x * .12 + 9, y * .12, z * .12); return [[.16 + .25 * v, .62 + .16 * v, .34 + .14 * v], MAT.JADE];
    }},
  {name: 'Ember cage', dim: D, scale: .5, at: [84, 41, 78], spin: [.35, .5, .2],
    sdf(x, y, z) {
      const r = len(x, y, z), n = [x / (r || 1), y / (r || 1), z / (r || 1)];
      let near = -1; for (const h of HOLES) near = Math.max(near, dot(n, h));
      const hole = (Math.acos(clamp(near, -1, 1)) - .39) * Math.max(r, 8);
      return Math.min(Math.max(Math.abs(r - 25) - 1.7, -hole), r - 6);
    },
    paint(x, y, z) { return len(x, y, z) < 10 ? [[3.2, 1.35, .35], MAT.GLOW] : [[.95, .5, .32], MAT.METAL]; }},
];

// Distance to the nearest solid counted in king's moves: rays may leap that far without looking.
function skips([X, Y, Z], solid) {
  const N = solid.length, XY = X * Y, dist = new Uint8Array(N).fill(255);
  for (let i = 0; i < N; i++) if (solid[i]) dist[i] = 0;
  for (const s of [1, -1]) {
    const nb = [];
    for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let a = -1; a <= 1; a++) if ((k * 9 + j * 3 + a) * s < 0) nb.push([a, j, k, a + j * X + k * XY]);
    for (let q = 0; q < N; q++) {
      const i = s > 0 ? q : N - 1 - q; let d = dist[i]; if (!d) continue;
      const x = i % X, y = ((i / X) | 0) % Y, z = (i / XY) | 0;
      for (const [a, j, k, o] of nb) {
        if (x + a < 0 || x + a >= X || y + j < 0 || y + j >= Y || z + k < 0 || z + k >= Z) continue;
        const v = dist[i + o] + 1; if (v < d) d = v;
      }
      dist[i] = d;
    }
  }
  return dist;
}

// ---------- baking: shape → volume with skip distances + one net per surface voxel ----------
function bake(shape) {
  const [X, Y, Z] = shape.dim, N = X * Y * Z, XY = X * Y, solid = new Uint8Array(N), vol = new Uint32Array(N);
  const c = shape.scale === 1 ? [0, 0, 0] : [X / 2, Y / 2, Z / 2];
  const f = (x, y, z) => shape.sdf(x + .5 - c[0], y + .5 - c[1], z + .5 - c[2]);
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) solid[i] = f(x, y, z) < 0 ? 1 : 0;
  const dist = skips(shape.dim, solid);
  const at = (x, y, z) => x < 0 || y < 0 || z < 0 || x >= X || y >= Y || z >= Z ? 0 : solid[x + y * X + z * XY];
  const SIDES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], w = [], at6 = [];
  let count = 0;
  const net = new Float32Array(FLOATS);
  for (let z = 0, i = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, i++) {
    if (!solid[i]) { vol[i] = dist[i]; continue; }
    const open = SIDES.filter(s => !at(x + s[0], y + s[1], z + s[2]));
    if (!open.length) { vol[i] = (SOLID | INSIDE) >>> 0; continue; }
    const e = .8;
    let n = [f(x + e, y, z) - f(x - e, y, z), f(x, y + e, z) - f(x, y - e, z), f(x, y, z + e) - f(x, y, z - e)];
    if (len(...n) < 1e-4) n = open[0];
    n = unit(n);
    // Rays leave from the open neighbour cell that the voxel faces most.
    const out = open.reduce((a, b) => dot(b, n) > dot(a, n) ? b : a);
    if (dot(out, n) <= 0) n = out;
    let occ = 0, deep = 1;
    for (let k = 1; k <= 5; k++) occ += Math.max(0, k * 1.6 - f(x + n[0] * k * 1.6, y + n[1] * k * 1.6, z + n[2] * k * 1.6)) / (k * 1.6) / 5;
    while (deep < 24 && at(Math.round(x - n[0] * deep), Math.round(y - n[1] * deep), Math.round(z - n[2] * deep))) deep++;
    const [color, mat] = shape.paint(x + .5 - c[0], y + .5 - c[1], z + .5 - c[2]);
    writeNet(net, 0, n, color, mat, clamp(1 - occ, .1, 1), Math.exp(-deep / 14));
    net[32] = x + .5 + out[0]; net[33] = y + .5 + out[1]; net[34] = z + .5 + out[2]; net[35] = pack(clamp(1 - occ, .1, 1), Math.exp(-deep / 14));
    for (let k = 0; k < FLOATS; k++) w.push(net[k]);
    vol[i] = (SOLID | count++) >>> 0;
  }
  return {name: shape.name, dim: shape.dim, scale: shape.scale, vol, nets: Float32Array.from(w), count};
}

// ---------- walking a ray through one volume (the shader does the same) ----------
// ro, rd are in voxels. Returns {t, id, cell} or null. Hits before tmin are walked through.
function trace(v, ro, rd, tmin = 0, tmax = 1e9, leap = true) {
  const d = rd.map(a => Math.abs(a) < 1e-6 ? (a < 0 ? -1e-6 : 1e-6) : a), inv = d.map(a => 1 / a);
  let t = 0, far = tmax;
  for (let k = 0; k < 3; k++) { const a = -ro[k] * inv[k], b = (v.dim[k] - ro[k]) * inv[k]; t = Math.max(t, Math.min(a, b)); far = Math.min(far, Math.max(a, b)); }
  if (t >= far) return null;
  const cell = [0, 1, 2].map(k => clamp(Math.floor(ro[k] + d[k] * t), 0, v.dim[k] - 1));
  for (let i = 0; i < 1200; i++) {
    const c = v.vol[cell[0] + v.dim[0] * (cell[1] + v.dim[1] * cell[2])];
    let r = 1;
    if (c >= SOLID) { if (t >= tmin) return {t, id: c & INSIDE, cell}; } else if (leap) r = c;
    const edge = cell.map((q, k) => d[k] > 0 ? q + r : q + 1 - r), ts = edge.map((q, k) => (q - ro[k]) * inv[k]);
    const ax = ts[0] < ts[1] ? (ts[0] < ts[2] ? 0 : 2) : (ts[1] < ts[2] ? 1 : 2);
    t = Math.max(t, ts[ax]);
    if (t >= far) return null;
    for (let k = 0; k < 3; k++) cell[k] = k === ax ? (d[k] > 0 ? edge[k] : edge[k] - 1) : clamp(Math.floor(ro[k] + d[k] * t), cell[k] - r + 1, cell[k] + r - 1);
    if (cell.some((q, k) => q < 0 || q >= v.dim[k])) return null;
  }
  return null;
}

root.VoxelNets = {MAT, MAT_NAMES, RULES, SOLID, INSIDE, LAYERS, FLOATS, WEIGHTS: 31, stage, courtyard, things, bake, skips, trace, writeNet, pack, runNet, unit, dot, clamp};
})(typeof globalThis !== 'undefined' ? globalThis : this);
