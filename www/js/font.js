// Built-in Geometric Bold Sans-Serif 3D Font Engine (Zero External Dependencies)
// Works identically in Browser, Web Workers, Portable Offline Bundle, and Node tests.
// Produces crisp, rounded-stroke, 3D-printable embossed & engraved lettering with per-glyph AABB culling.

// Each glyph defines { w: advanceWidth (cap height = 1.0), s: array of polylines [[x, y], ...] }
// Coordinates: x in [0..w], y in [0..1] (0 = baseline, 1 = cap top).

function arcPts(cx, cy, rx, ry, a0Deg, a1Deg, steps = 8) {
  const n = Math.max(10, Math.round(steps * 2));
  const pts = [];
  const a0 = a0Deg * Math.PI / 180;
  const a1 = a1Deg * Math.PI / 180;
  for (let i = 0; i <= n; i++) {
    const t = a0 + (a1 - a0) * (i / n);
    pts.push([cx + Math.cos(t) * rx, cy + Math.sin(t) * ry]);
  }
  return pts;
}

const GLYPHS = {
  A: { w: 0.72, s: [[[0.04, 0], [0.36, 1], [0.68, 0]], [[0.16, 0.34], [0.56, 0.34]]] },
  B: { w: 0.66, s: [
    [[0.06, 0], [0.06, 1], [0.38, 1]],
    arcPts(0.38, 0.76, 0.24, 0.24, 90, -90, 7),
    [[0.38, 0.52], [0.06, 0.52]],
    [[0.38, 0.52], [0.40, 0.52]],
    arcPts(0.40, 0.26, 0.26, 0.26, 90, -90, 7),
    [[0.40, 0], [0.06, 0]]
  ]},
  C: { w: 0.68, s: [arcPts(0.38, 0.50, 0.32, 0.50, 42, 318, 12)] },
  D: { w: 0.68, s: [
    [[0.06, 0], [0.06, 1], [0.30, 1]],
    arcPts(0.30, 0.50, 0.34, 0.50, 90, -90, 10),
    [[0.30, 0], [0.06, 0]]
  ]},
  E: { w: 0.60, s: [[[0.56, 1], [0.06, 1], [0.06, 0], [0.56, 0]], [[0.06, 0.52], [0.48, 0.52]]] },
  F: { w: 0.58, s: [[[0.54, 1], [0.06, 1], [0.06, 0]], [[0.06, 0.52], [0.46, 0.52]]] },
  G: { w: 0.72, s: [
    arcPts(0.38, 0.50, 0.32, 0.50, 38, 355, 13),
    [[0.70, 0.46], [0.70, 0.02]],
    [[0.42, 0.46], [0.70, 0.46]]
  ]},
  H: { w: 0.68, s: [[[0.06, 0], [0.06, 1]], [[0.62, 0], [0.62, 1]], [[0.06, 0.52], [0.62, 0.52]]] },
  I: { w: 0.34, s: [[[0.17, 0], [0.17, 1]], [[0.04, 1], [0.30, 1]], [[0.04, 0], [0.30, 0]]] },
  J: { w: 0.58, s: [
    [[0.48, 1], [0.48, 0.28]],
    arcPts(0.26, 0.28, 0.22, 0.28, 0, -175, 8)
  ]},
  K: { w: 0.66, s: [[[0.06, 0], [0.06, 1]], [[0.60, 1], [0.08, 0.46]], [[0.24, 0.62], [0.62, 0]]] },
  L: { w: 0.56, s: [[[0.06, 1], [0.06, 0], [0.54, 0]]] },
  M: { w: 0.82, s: [[[0.06, 0], [0.06, 1], [0.41, 0.26], [0.76, 1], [0.76, 0]]] },
  N: { w: 0.68, s: [[[0.06, 0], [0.06, 1], [0.62, 0], [0.62, 1]]] },
  O: { w: 0.74, s: [arcPts(0.37, 0.50, 0.31, 0.50, 0, 360, 14)] },
  P: { w: 0.64, s: [
    [[0.06, 0], [0.06, 1], [0.36, 1]],
    arcPts(0.36, 0.72, 0.24, 0.28, 90, -90, 8),
    [[0.36, 0.44], [0.06, 0.44]]
  ]},
  Q: { w: 0.74, s: [
    arcPts(0.37, 0.50, 0.31, 0.50, 0, 360, 14),
    [[0.46, 0.26], [0.72, -0.02]]
  ]},
  R: { w: 0.66, s: [
    [[0.06, 0], [0.06, 1], [0.36, 1]],
    arcPts(0.36, 0.74, 0.24, 0.26, 90, -90, 8),
    [[0.36, 0.48], [0.06, 0.48]],
    [[0.36, 0.48], [0.62, 0]]
  ]},
  S: { w: 0.64, s: [
    arcPts(0.32, 0.74, 0.25, 0.26, 22, 265, 9),
    arcPts(0.32, 0.26, 0.26, 0.26, 85, -158, 9)
  ]},
  T: { w: 0.64, s: [[[0.04, 1], [0.60, 1]], [[0.32, 1], [0.32, 0]]] },
  U: { w: 0.68, s: [
    [[0.06, 1], [0.06, 0.32]],
    arcPts(0.34, 0.32, 0.28, 0.32, 180, 360, 8),
    [[0.62, 0.32], [0.62, 1]]
  ]},
  V: { w: 0.70, s: [[[0.04, 1], [0.35, 0], [0.66, 1]]] },
  W: { w: 0.88, s: [[[0.04, 1], [0.24, 0], [0.44, 0.66], [0.64, 0], [0.84, 1]]] },
  X: { w: 0.66, s: [[[0.06, 1], [0.60, 0]], [[0.60, 1], [0.06, 0]]] },
  Y: { w: 0.66, s: [[[0.05, 1], [0.33, 0.50], [0.61, 1]], [[0.33, 0.50], [0.33, 0]]] },
  Z: { w: 0.62, s: [[[0.05, 1], [0.57, 1], [0.05, 0], [0.57, 0]]] },

  '0': { w: 0.66, s: [arcPts(0.33, 0.50, 0.27, 0.50, 0, 360, 14), [[0.18, 0.22], [0.48, 0.78]]] },
  '1': { w: 0.44, s: [[[0.10, 0.78], [0.26, 1], [0.26, 0]], [[0.08, 0], [0.40, 0]]] },
  '2': { w: 0.62, s: [
    arcPts(0.31, 0.74, 0.25, 0.26, 165, -25, 8),
    [[0.54, 0.63], [0.06, 0], [0.58, 0]]
  ]},
  '3': { w: 0.62, s: [
    arcPts(0.30, 0.75, 0.24, 0.25, 155, -90, 8),
    arcPts(0.31, 0.25, 0.26, 0.25, 90, -155, 8)
  ]},
  '4': { w: 0.66, s: [[[0.48, 0], [0.48, 1], [0.05, 0.34], [0.62, 0.34]]] },
  '5': { w: 0.62, s: [
    [[0.54, 1], [0.10, 1], [0.08, 0.56], [0.32, 0.58]],
    arcPts(0.31, 0.29, 0.26, 0.29, 85, -155, 9)
  ]},
  '6': { w: 0.64, s: [
    arcPts(0.34, 0.50, 0.26, 0.50, 40, 210, 8),
    arcPts(0.32, 0.28, 0.26, 0.28, 0, 360, 12)
  ]},
  '7': { w: 0.60, s: [[[0.05, 1], [0.56, 1], [0.20, 0]]] },
  '8': { w: 0.64, s: [
    arcPts(0.32, 0.76, 0.23, 0.24, 0, 360, 11),
    arcPts(0.32, 0.26, 0.26, 0.26, 0, 360, 12)
  ]},
  '9': { w: 0.64, s: [
    arcPts(0.32, 0.72, 0.26, 0.28, 0, 360, 12),
    arcPts(0.30, 0.50, 0.27, 0.50, 20, -135, 8)
  ]},

  '-': { w: 0.44, s: [[[0.08, 0.50], [0.36, 0.50]]] },
  '_': { w: 0.56, s: [[[0.04, 0.02], [0.52, 0.02]]] },
  '+': { w: 0.56, s: [[[0.06, 0.50], [0.50, 0.50]], [[0.28, 0.22], [0.28, 0.78]]] },
  '.': { w: 0.22, s: [[[0.11, 0.06], [0.11, 0.07]]] },
  ':': { w: 0.22, s: [[[0.11, 0.14], [0.11, 0.15]], [[0.11, 0.68], [0.11, 0.69]]] },
  '!': { w: 0.24, s: [[[0.12, 1], [0.12, 0.34]], [[0.12, 0.06], [0.12, 0.07]]] },
  '?': { w: 0.58, s: [
    arcPts(0.29, 0.74, 0.23, 0.26, 170, -75, 8),
    [[0.30, 0.48], [0.29, 0.34]],
    [[0.29, 0.06], [0.29, 0.07]]
  ]},
  '/': { w: 0.46, s: [[[0.06, 0], [0.40, 1]]] },
  '&': { w: 0.72, s: [
    arcPts(0.30, 0.76, 0.18, 0.22, 0, 360, 10),
    arcPts(0.30, 0.26, 0.24, 0.26, 90, 340, 10),
    [[0.18, 0.60], [0.64, 0.02]],
    [[0.48, 0.08], [0.64, 0.42]]
  ]},
  '(': { w: 0.34, s: [arcPts(0.34, 0.50, 0.24, 0.52, 115, 245, 8)] },
  ')': { w: 0.34, s: [arcPts(0.00, 0.50, 0.24, 0.52, -65, 65, 8)] },
  "'": { w: 0.22, s: [[[0.11, 1.0], [0.11, 0.72]]] },
  '*': { w: 0.76, s: [
    [[0.38, 0.98], [0.50, 0.62], [0.74, 0.62], [0.54, 0.38], [0.64, 0.04],
     [0.38, 0.24], [0.12, 0.04], [0.22, 0.38], [0.02, 0.62], [0.26, 0.62], [0.38, 0.98]]
  ]},
  '♥': { w: 0.78, s: [
    [[0.39, 0.04], [0.08, 0.44]],
    arcPts(0.22, 0.68, 0.17, 0.22, 210, 10, 7),
    arcPts(0.56, 0.68, 0.17, 0.22, 170, -30, 7),
    [[0.70, 0.44], [0.39, 0.04]]
  ]},
  ' ': { w: 0.42, s: [] }
};

export function sanitizeTextString(raw) {
  const str = String(raw || 'LOAM')
    .replace(/<3/g, '♥')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 18);
  return str.length > 0 ? str : 'LOAM';
}

// Compute natural aspect ratio (totalWidth / capHeight) for a text string
export function measureTextAspect(rawText, spacing = 0.22) {
  const text = sanitizeTextString(rawText).toUpperCase();
  const gap = Math.max(0.08, Math.min(0.6, spacing));
  let x = 0;
  let count = 0;
  for (const ch of text) {
    const g = GLYPHS[ch] || GLYPHS[' '];
    if (count > 0) x += gap;
    x += g.w;
    count++;
  }
  // Include stroke radius overhang (~0.18 total)
  return Math.max(0.65, x + 0.18);
}

// Compile text into compact, worker-transferable per-glyph Float32Array segments in local [-sx..sx] x [-sy..sy]
export function compileText3D(rawText, sx, sy, weight = 0.11, spacing = 0.22) {
  const text = sanitizeTextString(rawText).toUpperCase();
  const gap = Math.max(0.08, Math.min(0.6, spacing));
  const rawGlyphs = [];
  let cursor = 0;
  let count = 0;
  for (const ch of text) {
    const g = GLYPHS[ch] || GLYPHS[' '];
    if (count > 0) cursor += gap;
    if (g.s.length > 0) {
      rawGlyphs.push({ ox: cursor, w: g.w, strokes: g.s });
    }
    cursor += g.w;
    count++;
  }

  const totalRawW = Math.max(0.35, cursor);
  // Stroke half-width in normalized cap-height units (1.0 = full cap height)
  const strokeNorm = Math.max(0.055, Math.min(0.18, weight));
  const rawSpanW = totalRawW + strokeNorm * 2;
  const rawSpanH = 1.0 + strokeNorm * 2;

  const scaleX = (sx * 2) / rawSpanW;
  const scaleY = (sy * 2) / rawSpanH;
  const strokeR = strokeNorm * Math.min(scaleX, scaleY);
  const halfRawW = totalRawW * 0.5;

  const glyphs = [];
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;

  for (const rg of rawGlyphs) {
    const segList = [];
    let gMinX = Infinity, gMaxX = -Infinity, gMinY = Infinity, gMaxY = -Infinity;
    for (const poly of rg.strokes) {
      for (let i = 0; i < poly.length - 1; i++) {
        const ax = (rg.ox + poly[i][0] - halfRawW) * scaleX;
        const ay = (poly[i][1] - 0.5) * scaleY;
        const bx = (rg.ox + poly[i + 1][0] - halfRawW) * scaleX;
        const by = (poly[i + 1][1] - 0.5) * scaleY;
        const bax = bx - ax, bay = by - ay;
        const lenSq = bax * bax + bay * bay;
        segList.push(ax, ay, bax, bay, lenSq > 1e-10 ? 1.0 / lenSq : 0);
        if (ax < gMinX) gMinX = ax; if (ax > gMaxX) gMaxX = ax;
        if (bx < gMinX) gMinX = bx; if (bx > gMaxX) gMaxX = bx;
        if (ay < gMinY) gMinY = ay; if (ay > gMaxY) gMaxY = ay;
        if (by < gMinY) gMinY = by; if (by > gMaxY) gMaxY = by;
      }
    }
    if (segList.length === 0) continue;
    const padMinX = gMinX - strokeR, padMaxX = gMaxX + strokeR;
    const padMinY = gMinY - strokeR, padMaxY = gMaxY + strokeR;
    if (padMinX < minX) minX = padMinX; if (padMaxX > maxX) maxX = padMaxX;
    if (padMinY < minY) minY = padMinY; if (padMaxY > maxY) maxY = padMaxY;
    glyphs.push({
      minX: padMinX, maxX: padMaxX, minY: padMinY, maxY: padMaxY,
      segs: new Float32Array(segList)
    });
  }

  if (glyphs.length === 0) {
    return { glyphs: [], strokeR: 0.04, maxX: sx, maxY: sy };
  }
  return {
    glyphs,
    strokeR,
    maxX: Math.max(Math.abs(minX), Math.abs(maxX)),
    maxY: Math.max(Math.abs(minY), Math.abs(maxY))
  };
}

// Fast analytical 2D signed distance to compiled text (with O(1) per-glyph bounding-box culling!)
export function distanceToText2D(textData, x, y) {
  const glyphs = textData.glyphs;
  const n = glyphs.length;
  if (n === 0) return 1e5;
  const strokeR = textData.strokeR;
  let best = 1e5;

  for (let g = 0; g < n; g++) {
    const gl = glyphs[g];
    // Fast AABB lower-bound skip: if closest corner of glyph box is farther than current best, skip all segments!
    const bx = x < gl.minX ? gl.minX - x : (x > gl.maxX ? x - gl.maxX : 0);
    const by = y < gl.minY ? gl.minY - y : (y > gl.maxY ? y - gl.maxY : 0);
    if (bx * bx + by * by >= best * best && best > 0) continue;

    const segs = gl.segs;
    let minSq = 1e10;
    for (let i = 0; i < segs.length; i += 5) {
      const pax = x - segs[i];
      const pay = y - segs[i + 1];
      const bax = segs[i + 2];
      const bay = segs[i + 3];
      const invLenSq = segs[i + 4];
      let h = (pax * bax + pay * bay) * invLenSq;
      if (h < 0) h = 0; else if (h > 1) h = 1;
      const dx = pax - bax * h;
      const dy = pay - bay * h;
      const d2 = dx * dx + dy * dy;
      if (d2 < minSq) minSq = d2;
    }
    const gd = Math.sqrt(minSq) - strokeR;
    if (gd < best) best = gd;
  }
  return best;
}
