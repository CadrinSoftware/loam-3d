// 2D Profile Geometry for Outline (Extrude with Curves & Holes) and Spin (Lathe Revolve).
// Closed outlines live in local X/Z; Spin profiles live in local Radius/Y. Drawing pad uses mm.

const MM_PER_UNIT = 50;

function turn(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function crossOrTouch(a, b, c, d) {
  if (Math.max(a[0], b[0]) < Math.min(c[0], d[0]) || Math.max(c[0], d[0]) < Math.min(a[0], b[0]) ||
      Math.max(a[1], b[1]) < Math.min(c[1], d[1]) || Math.max(c[1], d[1]) < Math.min(a[1], b[1])) return false;
  return turn(a, b, c) * turn(a, b, d) <= 0 && turn(c, d, a) * turn(c, d, b) <= 0;
}

function pointInLoop(pt, loop) {
  const [x, y] = pt;
  let inside = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const xi = loop[i][0], yi = loop[i][1];
    const xj = loop[j][0], yj = loop[j][1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function loopsIntersect(aLoop, bLoop) {
  for (let i = 0; i < aLoop.length; i++) {
    const a1 = aLoop[i], a2 = aLoop[(i + 1) % aLoop.length];
    for (let j = 0; j < bLoop.length; j++) {
      const b1 = bLoop[j], b2 = bLoop[(j + 1) % bLoop.length];
      if (crossOrTouch(a1, a2, b1, b2)) return true;
    }
  }
  return false;
}

function validCorner(p) {
  if (!Array.isArray(p) || (p.length !== 2 && p.length !== 3)) return false;
  if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) return false;
  if (p.length === 3 && (!Number.isFinite(p[2]) || p[2] < 0)) return false;
  return true;
}

export function loopProblem(points, label = 'outline') {
  if (!Array.isArray(points) || points.length < 3) return `Tap at least three corners for the ${label}.`;
  if (!points.every(validCorner)) return 'Each corner needs finite coordinates.';
  const n = points.length;
  let twiceArea = 0;
  for (let i = 0; i < n; i++) {
    const a = points[i], b = points[(i + 1) % n], c = points[(i + 2) % n];
    if (a[0] === b[0] && a[1] === b[1]) return 'Move overlapping corners apart.';
    if (turn(a, b, c) === 0 && (a[0] - b[0]) * (c[0] - b[0]) + (a[1] - b[1]) * (c[1] - b[1]) > 0) {
      return 'Edges cannot double back.';
    }
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      if (crossOrTouch(a, b, points[j], points[(j + 1) % n])) return 'Move a corner so the edges do not cross.';
    }
    twiceArea += a[0] * b[1] - b[0] * a[1];
  }
  return Math.abs(twiceArea) > 1e-10 ? '' : 'Spread the corners out to enclose an area.';
}

export function outlineProblem(points, holes = []) {
  const outerErr = loopProblem(points, 'outline');
  if (outerErr) return outerErr;
  if (!Array.isArray(holes)) return 'Holes must be a list of closed loops.';
  for (let hi = 0; hi < holes.length; hi++) {
    const hole = holes[hi];
    const hErr = loopProblem(hole, `hole ${hi + 1}`);
    if (hErr) return hErr;
    if (loopsIntersect(points, hole)) return 'Keep each hole strictly inside the outer outline.';
    if (!pointInLoop(hole[0], points)) return 'Keep each hole inside the outer outline.';
    for (let hj = 0; hj < hi; hj++) {
      if (loopsIntersect(hole, holes[hj]) || pointInLoop(hole[0], holes[hj]) || pointInLoop(holes[hj][0], hole)) {
        return 'Holes cannot overlap or cross each other.';
      }
    }
  }
  return '';
}

export function latheProblem(points, closed = false) {
  if (!Array.isArray(points) || points.length < (closed ? 3 : 2)) {
    return closed ? 'Tap at least 3 corners for a ring profile.' : 'Tap at least 2 points along the right side of the axis.';
  }
  if (!points.every(validCorner)) return 'Each profile point needs finite coordinates.';
  let maxR = 0, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p[0] < -1e-6) return 'Keep Spin points on or to the right of the center axis.';
    if (p[0] > maxR) maxR = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  if (maxR < 1e-4) return 'Pull at least one point away from the center axis.';
  if (maxY - minY < 1e-4) return 'Give the profile some height.';

  if (closed) {
    return loopProblem(points, 'ring profile');
  }
  // Open solid half-profile: check consecutive points aren't identical and segments don't self-cross
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i], b = points[i + 1];
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6) return 'Move overlapping points apart.';
    for (let j = i + 2; j < points.length - 1; j++) {
      if (crossOrTouch(a, b, points[j], points[j + 1])) return 'Keep profile edges from crossing.';
    }
  }
  return '';
}

export function outlineBounds(points) {
  let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;
  for (const p of points) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minZ) minZ = p[1];
    if (p[1] > maxZ) maxZ = p[1];
  }
  return { width: maxX - minX, depth: maxZ - minZ, cx: (minX + maxX) / 2, cz: (minZ + maxZ) / 2 };
}

export function latheBounds(points) {
  let maxR = 0, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p[0] > maxR) maxR = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  return { radius: maxR, height: maxY - minY, cy: (minY + maxY) / 2 };
}

function encodePoint(x, z, rMm, cx, cz, halfW, halfD, minHalf) {
  const nx = (x - cx) / halfW;
  const nz = (z - cz) / halfD;
  if (rMm > 0) return [nx, nz, rMm / minHalf];
  return [nx, nz];
}

export function profileFromMillimetres(points, thickness, holes = []) {
  const { width, depth, cx, cz } = outlineBounds(points);
  const halfW = width * 0.5, halfD = depth * 0.5;
  const minHalf = Math.min(halfW, halfD);
  const outline = points.map(p => encodePoint(p[0], p[1], p[2] || 0, cx, cz, halfW, halfD, minHalf));
  const normHoles = holes.map(h => h.map(p => encodePoint(p[0], p[1], p[2] || 0, cx, cz, halfW, halfD, minHalf)));
  return {
    outline,
    ...(normHoles.length > 0 && { holes: normHoles }),
    scale: [width, thickness, depth].map(mm => mm / (2 * MM_PER_UNIT)),
    center: [cx / MM_PER_UNIT, cz / MM_PER_UNIT]
  };
}

export function profileInMillimetres(shape) {
  const sxMm = shape.scale[0] * MM_PER_UNIT;
  const szMm = shape.scale[2] * MM_PER_UNIT;
  const minMm = Math.min(sxMm, szMm);
  const decode = p => (p.length >= 3 && p[2] > 0)
    ? [p[0] * sxMm, p[1] * szMm, p[2] * minMm]
    : [p[0] * sxMm, p[1] * szMm];
  return {
    points: shape.outline.map(decode),
    holes: (shape.holes || []).map(h => h.map(decode)),
    thickness: shape.scale[1] * 2 * MM_PER_UNIT
  };
}

export function latheFromMillimetres(points, sides = 0, closed = false) {
  const { radius, height, cy } = latheBounds(points);
  const halfH = height * 0.5;
  const minRef = Math.min(radius, halfH);
  const profile = points.map(p => {
    const r = Math.max(0, p[0]) / radius;
    const y = (p[1] - cy) / halfH;
    return (p[2] > 0) ? [r, y, p[2] / minRef] : [r, y];
  });
  const rUnits = radius / MM_PER_UNIT;
  const syUnits = halfH / MM_PER_UNIT;
  return {
    profile,
    sides: sides >= 3 ? Math.round(sides) : 0,
    latheClosed: !!closed,
    scale: [rUnits, syUnits, rUnits],
    centerY: cy / MM_PER_UNIT
  };
}

export function latheInMillimetres(shape) {
  const rMm = ((shape.scale[0] + shape.scale[2]) * 0.5) * MM_PER_UNIT;
  const halfHMm = shape.scale[1] * MM_PER_UNIT;
  const minRef = Math.min(rMm, halfHMm);
  return {
    points: shape.profile.map(p => (p.length >= 3 && p[2] > 0)
      ? [p[0] * rMm, p[1] * halfHMm, p[2] * minRef]
      : [p[0] * rMm, p[1] * halfHMm]),
    sides: shape.sides || 0,
    closed: !!shape.latheClosed
  };
}

// Expand any per-corner curve radii into crisp circular arcs (safe against neighbor overlap)
export function expandRoundedLoop(points, sx, sz, closed = true, arcSteps = 7) {
  const minS = Math.min(sx, sz);
  const pts = points.map(p => [p[0] * sx, p[1] * sz, (p[2] > 0 ? p[2] * minS : 0)]);
  const n = pts.length;
  if (n < 2) return pts.map(p => [p[0], p[1]]);

  const out = [];
  for (let i = 0; i < n; i++) {
    const curr = pts[i];
    const r = curr[2];
    const isEndpoint = !closed && (i === 0 || i === n - 1);
    if (isEndpoint || r <= 1e-4) {
      out.push([curr[0], curr[1]]);
      continue;
    }

    const prev = pts[(i - 1 + n) % n];
    const next = pts[(i + 1) % n];
    const v1x = prev[0] - curr[0], v1y = prev[1] - curr[1];
    const v2x = next[0] - curr[0], v2y = next[1] - curr[1];
    const len1 = Math.hypot(v1x, v1y);
    const len2 = Math.hypot(v2x, v2y);
    if (len1 < 1e-5 || len2 < 1e-5) {
      out.push([curr[0], curr[1]]);
      continue;
    }
    const u1x = v1x / len1, u1y = v1y / len1;
    const u2x = v2x / len2, u2y = v2y / len2;
    const dot = Math.max(-0.9999, Math.min(0.9999, u1x * u2x + u1y * u2y));
    const halfAngle = Math.acos(dot) * 0.5;
    if (halfAngle < 0.04 || Math.PI * 0.5 - halfAngle < 0.02) {
      out.push([curr[0], curr[1]]);
      continue;
    }

    const tanHalf = Math.tan(halfAngle);
    const maxTan = Math.min(len1, len2) * 0.46;
    const tanDist = Math.min(r / tanHalf, maxTan);
    const effR = tanDist * tanHalf;
    if (effR < 1e-4) {
      out.push([curr[0], curr[1]]);
      continue;
    }

    const t1x = curr[0] + u1x * tanDist, t1y = curr[1] + u1y * tanDist;
    const t2x = curr[0] + u2x * tanDist, t2y = curr[1] + u2y * tanDist;

    let bx = u1x + u2x, by = u1y + u2y;
    const bl = Math.hypot(bx, by) || 1;
    bx /= bl; by /= bl;
    const centerDist = effR / Math.sin(halfAngle);
    const cx = curr[0] + bx * centerDist;
    const cy = curr[1] + by * centerDist;

    const a1 = Math.atan2(t1y - cy, t1x - cx);
    const a2 = Math.atan2(t2y - cy, t2x - cx);
    let da = a2 - a1;
    while (da > Math.PI) da -= Math.PI * 2;
    while (da < -Math.PI) da += Math.PI * 2;

    for (let s = 0; s <= arcSteps; s++) {
      const ang = a1 + (da * s) / arcSteps;
      out.push([cx + Math.cos(ang) * effR, cy + Math.sin(ang) * effR]);
    }
  }
  return out;
}

function compileLoopEdges(expandedPoints) {
  const edges = [];
  const n = expandedPoints.length;
  for (let i = 0; i < n; i++) {
    const a = expandedPoints[i];
    const b = expandedPoints[(i + 1) % n];
    const dx = b[0] - a[0], dz = b[1] - a[1];
    const lenSq = dx * dx + dz * dz;
    if (lenSq < 1e-12) continue;
    edges.push({
      ax: a[0], az: a[1], bz: b[1],
      dx, dz,
      invLengthSq: 1 / lenSq,
      slope: dz ? dx / dz : 0
    });
  }
  return edges;
}

function distanceToLoopEdges(edges, x, z) {
  let closestSq = Infinity, inside = false;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i], px = x - e.ax, pz = z - e.az;
    const t = Math.max(0, Math.min(1, (px * e.dx + pz * e.dz) * e.invLengthSq));
    const dx = px - t * e.dx, dz = pz - t * e.dz;
    const sq = dx * dx + dz * dz;
    if (sq < closestSq) closestSq = sq;
    if ((e.az > z) !== (e.bz > z) && px < pz * e.slope) inside = !inside;
  }
  return (inside ? -1 : 1) * Math.sqrt(closestSq);
}

export function compileOutline(points, sx, sz, holes = []) {
  const outerExpanded = expandRoundedLoop(points, sx, sz, true, 7);
  const outer = compileLoopEdges(outerExpanded);
  const compiledHoles = (holes || []).map(h => compileLoopEdges(expandRoundedLoop(h, sx, sz, true, 7)));
  let maxX = 0, maxZ = 0;
  for (const p of outerExpanded) {
    const ax = Math.abs(p[0]), az = Math.abs(p[1]);
    if (ax > maxX) maxX = ax;
    if (az > maxZ) maxZ = az;
  }
  return { outer, holes: compiledHoles, maxX, maxZ };
}

export function distanceToOutline(compiled, x, z) {
  // Support both new { outer, holes } object and legacy flat edge array
  if (Array.isArray(compiled)) return distanceToLoopEdges(compiled, x, z);
  let d = distanceToLoopEdges(compiled.outer, x, z);
  const holes = compiled.holes;
  for (let i = 0; i < holes.length; i++) {
    const hd = -distanceToLoopEdges(holes[i], x, z);
    if (hd > d) d = hd;
  }
  return d;
}

// Compile Spin (Lathe) 2D cross-section:
// - Closed ring mode: direct closed loop in (r, y) space.
// - Solid mode: mirrors the right-half silhouette across r = 0 so there is NO fake boundary along
//   the center spin axis (eliminates center pinholes & works cleanly with Hollow Shell + Round Edge!).
export function compileLathe(profile, rScale, sy, closed = false, extraRound = 0) {
  const minS = Math.min(rScale, sy);
  const padR = Math.max(0, extraRound);
  const scaled = profile.map(p => {
    const cr = Math.max(p[2] > 0 ? p[2] * minS : 0, padR);
    return [p[0] * rScale, p[1] * sy, cr];
  });

  if (closed) {
    const expanded = expandRoundedLoop(scaled, 1, 1, true, 7);
    let maxR = 0, maxY = 0;
    for (const p of expanded) {
      if (Math.abs(p[0]) > maxR) maxR = Math.abs(p[0]);
      if (Math.abs(p[1]) > maxY) maxY = Math.abs(p[1]);
    }
    return { edges: compileLoopEdges(expanded), maxR, maxY };
  }

  // Open half-profile: mirror across r = 0 first, then round every corner (including top/bottom rims!)
  const full = [];
  for (let i = 0; i < scaled.length; i++) full.push(scaled[i]);
  for (let i = scaled.length - 1; i >= 0; i--) {
    const [r, y, cr] = scaled[i];
    if (Math.abs(r) < 1e-4 && (i === 0 || i === scaled.length - 1)) continue;
    full.push([-r, y, cr]);
  }
  const expanded = expandRoundedLoop(full, 1, 1, true, 7);
  let maxR = 0, maxY = 0;
  for (const p of expanded) {
    if (Math.abs(p[0]) > maxR) maxR = Math.abs(p[0]);
    if (Math.abs(p[1]) > maxY) maxY = Math.abs(p[1]);
  }
  return { edges: compileLoopEdges(expanded), maxR, maxY };
}

export function distanceToLathe(compiled, r, y) {
  return distanceToLoopEdges(compiled.edges, r, y);
}
