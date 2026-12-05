// Volumetric Sculpting Texture / Alpha Brush Library (Zero DOM Dependencies in Core!)
// Provides:
//  - 8 crisp built-in procedural 128x128 height alphas (Smooth, Scales, Bark, Cracks, Bricks, Rivets, Fur, Weave)
//  - Fast bilinear sampling with pre-baked soft radial fade (zero hard square edges!)
//  - 1-tap browser image upload (PNG/JPG/WebP) with auto-contrast normalization, alpha-channel support & radial fade
//  - Persistent custom brush storage in localStorage (~5 KB per custom alpha, up to 12 brushes)

import { clamp } from './math.js';

export const ALPHA_SIZE = 128;
const CUSTOM_ALPHA_KEY = 'loam3d_custom_alphas_v1';
const MAX_CUSTOM_ALPHAS = 12;

const _alphaRegistry = new Map();

// Fast deterministic 2D hash & value noise for crisp procedural textures (no external assets!)
function hash2(ix, iy) {
  let n = (ix * 374761393 + iy * 668265263) | 0;
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function smoothNoise2D(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

function fbm2D(x, y, octaves = 3) {
  let sum = 0, amp = 0.5, freq = 1.0, norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += smoothNoise2D(x * freq, y * freq) * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return sum / (norm || 1);
}

// Smooth circular edge falloff so square texture grids NEVER stamp sharp square boxes on clay!
export function radialEdgeFade(u, v, inner = 0.72, outer = 0.99) {
  const r = Math.hypot(u, v);
  if (r >= outer) return 0.0;
  if (r <= inner) return 1.0;
  const t = (r - inner) / (outer - inner);
  return 1.0 - t * t * (3.0 - 2.0 * t);
}

function makeProceduralAlpha(id, name, evalFn, fadeInner = 0.70) {
  const N = ALPHA_SIZE;
  const data = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const v = (y / (N - 1)) * 2.0 - 1.0;
    const row = y * N;
    for (let x = 0; x < N; x++) {
      const u = (x / (N - 1)) * 2.0 - 1.0;
      const fade = radialEdgeFade(u, v, fadeInner, 0.99);
      if (fade <= 0) {
        data[row + x] = 0;
        continue;
      }
      data[row + x] = clamp(evalFn(u, v), 0, 1) * fade;
    }
  }
  return { id, name, size: N, data, builtin: true, previewUrl: null };
}

export const BUILTIN_ALPHA_SPECS = [
  { id: 'none', name: 'Smooth' },
  { id: 'scales', name: 'Scales' },
  { id: 'bark', name: 'Bark' },
  { id: 'cracks', name: 'Cracks' },
  { id: 'bricks', name: 'Bricks' },
  { id: 'rivets', name: 'Rivets' },
  { id: 'fur', name: 'Fur' },
  { id: 'weave', name: 'Weave' }
];

function buildBuiltinAlpha(id) {
  if (id === 'none') return null;

  if (id === 'scales') {
    // Overlapping dragon/fish scale arcs with raised beveled lower lips
    return makeProceduralAlpha('scales', 'Scales', (u, v) => {
      const sx = (u + 1) * 2.5;
      const sy = (v + 1) * 3.0;
      let best = 0;
      const baseRow = Math.floor(sy);
      for (let dr = -1; dr <= 1; dr++) {
        const r = baseRow + dr;
        const shift = (r & 1) ? 0.5 : 0.0;
        const col = Math.floor(sx - shift);
        for (let dc = -1; dc <= 1; dc++) {
          const cx = col + dc + shift + 0.5;
          const cy = r + 0.35;
          const dx = sx - cx;
          const dy = (sy - cy) * 0.92;
          const d = Math.hypot(dx, dy);
          if (d < 0.62) {
            // Sloped dome highest toward lower lip (dy > 0), crisp trough at border
            const dome = Math.cos((d / 0.62) * Math.PI * 0.5);
            const lip = clamp(0.65 + dy * 0.55, 0.25, 1.0);
            const h = Math.pow(dome, 0.72) * lip;
            if (h > best) best = h;
          }
        }
      }
      return best;
    }, 0.68);
  }

  if (id === 'bark') {
    // Deep sinuous wood/tree bark ridges
    return makeProceduralAlpha('bark', 'Bark', (u, v) => {
      const warp = (fbm2D((u + 2) * 2.8, (v + 2) * 1.4, 3) - 0.5) * 0.55;
      const ridgeWave = Math.sin((u + warp) * Math.PI * 6.5) * 0.5 + 0.5;
      const sub = fbm2D((u + 3) * 8.0, (v + 3) * 2.2, 3);
      const sharp = Math.pow(clamp(ridgeWave * 0.72 + sub * 0.38, 0, 1), 1.45);
      return sharp;
    }, 0.68);
  }

  if (id === 'cracks') {
    // Crisp Voronoi fracture lines (high on crack ridge so Carve/Invert digs sharp rock fissures!)
    return makeProceduralAlpha('cracks', 'Cracks', (u, v) => {
      const gx = (u + 1.5) * 2.4;
      const gy = (v + 1.5) * 2.4;
      const ix = Math.floor(gx), iy = Math.floor(gy);
      let d1 = 9, d2 = 9;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const cx = ix + ox + 0.15 + hash2(ix + ox, iy + oy) * 0.70;
          const cy = iy + oy + 0.15 + hash2(ix + ox + 37, iy + oy + 91) * 0.70;
          const d = Math.hypot(gx - cx, gy - cy);
          if (d < d1) { d2 = d1; d1 = d; }
          else if (d < d2) { d2 = d; }
        }
      }
      const edge = d2 - d1;
      // Clean beveled Voronoi fissure (2-3 voxels wide on 96^3 so zero raymarch aliasing!)
      const crack = clamp(1.0 - edge / 0.23, 0, 1);
      return crack * crack * (3 - 2 * crack);
    }, 0.64);
  }

  if (id === 'bricks') {
    // Clean staggered stone bricks with beveled mortar grooves
    return makeProceduralAlpha('bricks', 'Bricks', (u, v) => {
      const rows = 4.2;
      const cols = 2.4;
      const y = (v + 1.0) * rows * 0.5;
      const rowIdx = Math.floor(y);
      const x = (u + 1.0) * cols * 0.5 + ((rowIdx & 1) ? 0.5 : 0.0);
      const fx = x - Math.floor(x);
      const fy = y - Math.floor(y);
      const ex = Math.min(fx, 1.0 - fx);
      const ey = Math.min(fy, 1.0 - fy);
      const bx = clamp((ex - 0.055) / 0.09, 0, 1);
      const by = clamp((ey - 0.085) / 0.11, 0, 1);
      const bevel = (bx * bx * (3 - 2 * bx)) * (by * by * (3 - 2 * by));
      const grit = 0.88 + 0.12 * fbm2D((u + 4) * 5.0, (v + 4) * 5.0, 2);
      return bevel * grit;
    }, 0.68);
  }

  if (id === 'rivets') {
    // Crisp circular ring of 8 raised mechanical armor studs + center boss
    return makeProceduralAlpha('rivets', 'Rivets', (u, v) => {
      let h = 0;
      const count = 8;
      const ringR = 0.56;
      const studR = 0.165;
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2;
        const d = Math.hypot(u - Math.cos(a) * ringR, v - Math.sin(a) * ringR);
        if (d < studR) {
          const t = 1.0 - (d / studR) * (d / studR);
          const dome = Math.sqrt(t);
          if (dome > h) h = dome;
        }
      }
      // Subtle center hub stud
      const dc = Math.hypot(u, v);
      if (dc < 0.20) {
        const dome = Math.sqrt(1.0 - (dc / 0.20) * (dc / 0.20)) * 0.85;
        if (dome > h) h = dome;
      }
      return h;
    }, 0.82);
  }

  if (id === 'fur') {
    // Directional tapered fur/hair tuft ridges aligned along V (follows stroke direction!)
    return makeProceduralAlpha('fur', 'Fur', (u, v) => {
      const tuft = Math.sin(u * Math.PI * 7.5 + smoothNoise2D(u * 3 + 1, v * 2 + 1) * 1.6) * 0.5 + 0.5;
      const taper = clamp(1.0 - Math.abs(v) * 0.85, 0, 1);
      const tip = clamp((1.0 - v) * 0.65, 0.15, 1.0);
      const fine = smoothNoise2D((u + 5) * 14.0, (v + 5) * 3.0);
      return Math.pow(clamp(tuft * 0.72 + fine * 0.28, 0, 1), 1.35) * taper * tip;
    }, 0.66);
  }

  if (id === 'weave') {
    // Interlaced over-under basket / fabric / chainmail weave
    return makeProceduralAlpha('weave', 'Weave', (u, v) => {
      const freq = 3.2;
      const gx = (u + 1.0) * freq;
      const gy = (v + 1.0) * freq;
      const ix = Math.floor(gx), iy = Math.floor(gy);
      const fx = (gx - ix) * 2.0 - 1.0;
      const fy = (gy - iy) * 2.0 - 1.0;
      const horizOver = ((ix + iy) & 1) === 0;
      const hStrand = clamp(1.0 - Math.abs(fy) / 0.74, 0, 1) * (0.65 + 0.35 * Math.cos(fx * Math.PI * 0.5));
      const vStrand = clamp(1.0 - Math.abs(fx) / 0.74, 0, 1) * (0.65 + 0.35 * Math.cos(fy * Math.PI * 0.5));
      const over = horizOver ? hStrand : vStrand;
      const under = (horizOver ? vStrand : hStrand) * 0.55;
      return Math.pow(Math.max(over, under), 0.75);
    }, 0.68);
  }

  return null;
}

export function getSculptAlpha(id) {
  if (!id || id === 'none') return null;
  if (_alphaRegistry.has(id)) return _alphaRegistry.get(id);
  const built = buildBuiltinAlpha(id);
  if (built) _alphaRegistry.set(id, built);
  return built;
}

export function registerCustomAlpha(alpha) {
  if (!alpha || !alpha.id || !(alpha.data instanceof Float32Array)) return null;
  _alphaRegistry.set(alpha.id, alpha);
  return alpha;
}

export function deleteCustomAlpha(id) {
  const a = _alphaRegistry.get(id);
  if (a && !a.builtin) _alphaRegistry.delete(id);
  persistCustomAlphas();
}

export function listAllSculptAlphas() {
  const list = [];
  for (const spec of BUILTIN_ALPHA_SPECS) {
    if (spec.id === 'none') {
      list.push({ id: 'none', name: 'Smooth', builtin: true, alpha: null });
    } else {
      const a = getSculptAlpha(spec.id);
      if (a) list.push({ id: a.id, name: a.name, builtin: true, alpha: a });
    }
  }
  for (const a of _alphaRegistry.values()) {
    if (!a.builtin) list.push({ id: a.id, name: a.name, builtin: false, alpha: a });
  }
  return list;
}

// Fast bilinear sample of an Alpha heightmap at normalized UV in [0..1] (zero allocations!)
export function sampleAlphaBilinear(alpha, u, v) {
  if (!alpha || !alpha.data) return 1.0;
  const N = alpha.size;
  if (u <= 0 || u >= 1 || v <= 0 || v >= 1) return 0.0;
  const fx = u * (N - 1);
  const fy = v * (N - 1);
  const ix = fx | 0, iy = fy | 0;
  const tx = fx - ix, ty = fy - iy;
  const i00 = iy * N + ix;
  const i10 = i00 + N;
  const d = alpha.data;
  const c0 = d[i00] + (d[i00 + 1] - d[i00]) * tx;
  const c1 = d[i10] + (d[i10 + 1] - d[i10]) * tx;
  return c0 + (c1 - c0) * ty;
}

// Convert any RGBA pixel buffer (width x height Uint8ClampedArray) -> normalized 128x128 AlphaBrush with soft radial fade!
// Works in both browser (Canvas ImageData) and Node tests (synthetic RGBA buffers).
export function buildAlphaFromRGBA(rgba, width, height, id, name, applyRadialFade = true) {
  const N = ALPHA_SIZE;
  const raw = new Float32Array(N * N);
  const minDim = Math.min(width, height);
  const offX = (width - minDim) * 0.5;
  const offY = (height - minDim) * 0.5;

  let lo = Infinity, hi = -Infinity;
  for (let y = 0; y < N; y++) {
    const sy = clamp(Math.floor(offY + (y / (N - 1)) * (minDim - 1)), 0, height - 1);
    const row = y * N;
    for (let x = 0; x < N; x++) {
      const sx = clamp(Math.floor(offX + (x / (N - 1)) * (minDim - 1)), 0, width - 1);
      const pi = (sy * width + sx) * 4;
      const a = rgba[pi + 3] / 255.0;
      const lum = (0.299 * rgba[pi] + 0.587 * rgba[pi + 1] + 0.114 * rgba[pi + 2]) / 255.0;
      const val = lum * a;
      raw[row + x] = val;
      if (val < lo) lo = val;
      if (val > hi) hi = val;
    }
  }

  // Auto-contrast stretch so dim/low-contrast photos still stamp crisp relief
  const span = hi - lo > 0.04 ? (hi - lo) : 1.0;
  const data = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const v = (y / (N - 1)) * 2.0 - 1.0;
    const row = y * N;
    for (let x = 0; x < N; x++) {
      const u = (x / (N - 1)) * 2.0 - 1.0;
      const fade = applyRadialFade ? radialEdgeFade(u, v, 0.72, 0.99) : 1.0;
      const norm = clamp((raw[row + x] - lo) / span, 0, 1);
      data[row + x] = norm * fade;
    }
  }
  return {
    id: id || `custom_${Date.now().toString(36)}`,
    name: (name || 'Texture').slice(0, 14),
    size: N,
    data,
    builtin: false,
    previewUrl: null
  };
}

// Render a crisp 64x64 grayscale thumbnail data URL for the browser Alpha picker
export function getAlphaPreviewUrl(alpha) {
  if (!alpha || typeof document === 'undefined') return '';
  if (alpha.previewUrl) return alpha.previewUrl;
  const thumb = 64;
  const c = document.createElement('canvas');
  c.width = thumb;
  c.height = thumb;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(thumb, thumb);
  const N = alpha.size;
  const d = alpha.data;
  for (let y = 0; y < thumb; y++) {
    const sy = Math.floor((y / (thumb - 1)) * (N - 1));
    for (let x = 0; x < thumb; x++) {
      const sx = Math.floor((x / (thumb - 1)) * (N - 1));
      const h = clamp(d[sy * N + sx], 0, 1);
      // Warm clay-lit grayscale thumbnail so relief pops cleanly on dark UI
      const pi = (y * thumb + x) * 4;
      img.data[pi] = Math.round(28 + h * 224);
      img.data[pi + 1] = Math.round(24 + h * 172);
      img.data[pi + 2] = Math.round(22 + h * 124);
      img.data[pi + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  alpha.previewUrl = c.toDataURL('image/png');
  return alpha.previewUrl;
}

// Browser-only 1-tap File -> Custom Alpha Brush import (PNG / JPG / WebP)
export function importAlphaFromFile(file) {
  return new Promise((resolve, reject) => {
    if (!file || typeof document === 'undefined') {
      reject(new Error('No image selected.'));
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const N = ALPHA_SIZE;
        const c = document.createElement('canvas');
        c.width = N;
        c.height = N;
        const ctx = c.getContext('2d');
        const minDim = Math.min(img.naturalWidth || img.width, img.naturalHeight || img.height);
        const sx = ((img.naturalWidth || img.width) - minDim) * 0.5;
        const sy = ((img.naturalHeight || img.height) - minDim) * 0.5;
        ctx.clearRect(0, 0, N, N);
        ctx.drawImage(img, sx, sy, minDim, minDim, 0, 0, N, N);
        const pix = ctx.getImageData(0, 0, N, N).data;
        const cleanName = (file.name || 'Texture').replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim().slice(0, 14) || 'Custom';
        const alpha = buildAlphaFromRGBA(pix, N, N, `custom_${Date.now().toString(36)}`, cleanName, true);
        // Save a tiny 64x64 grayscale PNG so localStorage stays super lightweight (~4-6 KB/brush)
        alpha.previewUrl = getAlphaPreviewUrl(alpha);
        registerCustomAlpha(alpha);
        persistCustomAlphas();
        resolve(alpha);
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode image file.'));
    };
    img.src = url;
  });
}

function encodeAlphaThumbB64(alpha) {
  if (typeof document === 'undefined') return '';
  const sz = 64;
  const c = document.createElement('canvas');
  c.width = sz;
  c.height = sz;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(sz, sz);
  const N = alpha.size;
  const d = alpha.data;
  for (let y = 0; y < sz; y++) {
    const sy = Math.floor((y / (sz - 1)) * (N - 1));
    for (let x = 0; x < sz; x++) {
      const sx = Math.floor((x / (sz - 1)) * (N - 1));
      const v = Math.round(clamp(d[sy * N + sx], 0, 1) * 255);
      const pi = (y * sz + x) * 4;
      img.data[pi] = v;
      img.data[pi + 1] = v;
      img.data[pi + 2] = v;
      img.data[pi + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}

export function persistCustomAlphas() {
  if (typeof localStorage === 'undefined' || typeof document === 'undefined') return;
  try {
    const customs = [..._alphaRegistry.values()].filter(a => !a.builtin).slice(-MAX_CUSTOM_ALPHAS);
    const payload = customs.map(a => ({
      id: a.id,
      name: a.name,
      png: a._grayPng || (a._grayPng = encodeAlphaThumbB64(a))
    }));
    localStorage.setItem(CUSTOM_ALPHA_KEY, JSON.stringify(payload));
  } catch {}
}

export function loadCustomAlphas(onLoaded = null) {
  if (typeof localStorage === 'undefined' || typeof document === 'undefined') return;
  try {
    const raw = localStorage.getItem(CUSTOM_ALPHA_KEY);
    if (!raw) return;
    const arr = JSON.parse(raw);
    if (!Array.isArray(arr) || arr.length === 0) return;
    let remaining = arr.length;
    const doneOne = () => { if (--remaining <= 0 && onLoaded) onLoaded(); };
    for (const item of arr) {
      if (!item || !item.id || !item.png) { doneOne(); continue; }
      const img = new Image();
      img.onload = () => {
        try {
          const N = ALPHA_SIZE;
          const c = document.createElement('canvas');
          c.width = N;
          c.height = N;
          const ctx = c.getContext('2d');
          ctx.drawImage(img, 0, 0, N, N);
          const pix = ctx.getImageData(0, 0, N, N).data;
          const alpha = buildAlphaFromRGBA(pix, N, N, item.id, item.name, false);
          alpha._grayPng = item.png;
          registerCustomAlpha(alpha);
        } catch {}
        doneOne();
      };
      img.onerror = doneOne;
      img.src = item.png;
    }
  } catch {}
}
