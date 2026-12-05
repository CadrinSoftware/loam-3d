// Clean 3D Alignment Engine for LOAM 3D
// Makes concentric carving (e.g. hollowing a mug evenly), flush rim matching,
// stacking, and world-grid centering 1-tap effortless.

import { compileShape } from './sdf.js';

// Exact world AABB of a shape (excluding SDF brick padding)
export function shapeExactBounds(shape) {
  const cs = compileShape(shape);
  const pad = Math.max(0.04, (shape.blend || 0) * 1.15 + 0.06);
  const minX = cs.minX + pad;
  const maxX = cs.maxX - pad;
  const minY = cs.minY + pad;
  const maxY = cs.maxY - pad;
  const minZ = cs.minZ + pad;
  const maxZ = cs.maxZ - pad;
  return {
    minX, maxX, minY, maxY, minZ, maxZ,
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    cz: (minZ + maxZ) * 0.5
  };
}

// Find the best anchor body when aligning a single selected part (e.g. a Carve cylinder -> nearest solid Mug!)
export function findNearestSolidTarget(shape, allShapes) {
  let best = null;
  let bestDist = Infinity;
  for (const s of allShapes) {
    if (s.id === shape.id || !s.visible || s.op !== 'add') continue;
    const d = Math.hypot(s.pos[0] - shape.pos[0], s.pos[1] - shape.pos[1], s.pos[2] - shape.pos[2]);
    if (d < bestDist) {
      bestDist = d;
      best = s;
    }
  }
  return best;
}

// Align `targets` (1+ shapes) relative to `anchor` (a shape or null for world origin [0, *, 0]).
// action: 'centerXZ' | 'centerX' | 'centerY' | 'centerZ' | 'centerAll' | 'flushBottom' | 'flushTop' | 'stackTop'
// Returns array of mutated shape IDs.
export function alignShapes(targets, action, anchorShape = null) {
  if (!targets || targets.length === 0) return [];

  // Choose anchor bounds:
  // - If explicit anchorShape is given (1-part align to nearest body), lock to anchorShape (don't move anchorShape!)
  // - If 2+ targets and some are 'add' and some are 'cut'/'intersect', lock to the first 'add' body so cutters snap into solids!
  // - If 2+ targets of same kind, lock to first target (or world origin for single-part grid align).
  let ref = anchorShape;
  let movables = targets;

  if (!ref && targets.length >= 2) {
    const solid = targets.find(s => s.op === 'add');
    ref = solid || targets[0];
    movables = targets.filter(s => s.id !== ref.id);
  }

  const refB = ref
    ? shapeExactBounds(ref)
    : { minX: 0, maxX: 0, minY: 0, maxY: 0, minZ: 0, maxZ: 0, cx: 0, cy: 0, cz: 0 };

  const dirtyIds = [];
  for (const s of movables) {
    const b = shapeExactBounds(s);
    let dx = 0, dy = 0, dz = 0;

    if (action === 'centerX') {
      dx = refB.cx - b.cx;
    } else if (action === 'centerY') {
      dy = refB.cy - b.cy;
    } else if (action === 'centerZ') {
      dz = refB.cz - b.cz;
    } else if (action === 'centerXZ') {
      dx = refB.cx - b.cx;
      dz = refB.cz - b.cz;
    } else if (action === 'centerAll') {
      dx = refB.cx - b.cx;
      dy = refB.cy - b.cy;
      dz = refB.cz - b.cz;
    } else if (action === 'flushBottom') {
      dy = refB.minY - b.minY;
    } else if (action === 'flushTop') {
      dy = refB.maxY - b.maxY;
    } else if (action === 'stackTop') {
      dx = refB.cx - b.cx;
      dz = refB.cz - b.cz;
      dy = refB.maxY - b.minY;
    }

    if (Math.abs(dx) > 1e-6 || Math.abs(dy) > 1e-6 || Math.abs(dz) > 1e-6) {
      s.pos = [s.pos[0] + dx, s.pos[1] + dy, s.pos[2] + dz];
      dirtyIds.push(s.id);
    }
  }
  return dirtyIds;
}

// Precompute static bounds of all non-selected visible shapes once at drag start (zero per-frame compile cost!)
export function prepareSmartGuideContext(selList, allShapes) {
  const selIds = new Set(selList.map(s => s.id));
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const s of selList) {
    const b = shapeExactBounds(s);
    if (b.minX < minX) minX = b.minX; if (b.maxX > maxX) maxX = b.maxX;
    if (b.minY < minY) minY = b.minY; if (b.maxY > maxY) maxY = b.maxY;
    if (b.minZ < minZ) minZ = b.minZ; if (b.maxZ > maxZ) maxZ = b.maxZ;
  }
  const startBounds = {
    minX, maxX, minY, maxY, minZ, maxZ,
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    cz: (minZ + maxZ) * 0.5,
    hx: (maxX - minX) * 0.5,
    hy: (maxY - minY) * 0.5,
    hz: (maxZ - minZ) * 0.5
  };

  const targets = [];
  for (const s of allShapes) {
    if (selIds.has(s.id) || !s.visible) continue;
    const b = shapeExactBounds(s);
    targets.push({
      id: s.id,
      name: s.name,
      isSolid: s.op === 'add',
      ...b,
      rXZ: Math.max(0.18, Math.hypot(b.maxX - b.cx, b.maxZ - b.cz))
    });
  }
  return { startBounds, targets };
}

// Compute live magnetic smart-guide snap delta (dx, dy, dz) + 3D visual guide beams while dragging!
// Supports axis: 'free' | 'x' | 'y' | 'z' | 'xz', plus sticky 1.65x hysteresis via opts.prevLocks
// and optional 1mm clean-coordinate rounding (opts.roundToMm) for unlocked axes.
export function computeSmartMoveSnap(ctx, rawDelta, axis = 'free', thresh = 0.06, opts = null) {
  if (!ctx || !ctx.startBounds) return { delta: rawDelta, guides: [], badges: [], locks: {} };
  const sb = ctx.startBounds;
  let [dx, dy, dz] = rawDelta;
  const cx = sb.cx + dx, cy = sb.cy + dy, cz = sb.cz + dz;
  const minY = sb.minY + dy, maxY = sb.maxY + dy;

  const allowX = axis === 'free' || axis === 'x' || axis === 'xz';
  const allowY = axis === 'free' || axis === 'y';
  const allowZ = axis === 'free' || axis === 'z' || axis === 'xz';

  const prev = opts?.prevLocks || {};
  const stickyThresh = thresh * 1.65;
  const roundToMm = !!opts?.roundToMm;

  let bestX = null; // { val, err, target, label, key }
  let bestZ = null;
  let bestY = null;

  // World origin & floor candidates (slight priority discount when a real solid body is equally close)
  if (allowX) {
    const key = 'world:x';
    const lim = prev.x === key ? stickyThresh : thresh;
    const ex = Math.abs(cx);
    if (ex < lim) {
      bestX = { val: 0, err: ex + 0.004 - (prev.x === key ? 0.008 : 0), target: null, label: 'Center X', key };
    }
  }
  if (allowZ) {
    const key = 'world:z';
    const lim = prev.z === key ? stickyThresh : thresh;
    const ez = Math.abs(cz);
    if (ez < lim) {
      bestZ = { val: 0, err: ez + 0.004 - (prev.z === key ? 0.008 : 0), target: null, label: 'Center Z', key };
    }
  }
  if (allowY) {
    const key = 'world:floor';
    const lim = prev.y === key ? stickyThresh : thresh;
    const ey = Math.abs(minY);
    if (ey < lim) {
      bestY = { dy: -minY, yPlane: 0, err: ey - (prev.y === key ? 0.008 : 0), target: null, label: 'On Floor', key };
    }
  }

  for (const t of ctx.targets) {
    const prioBias = t.isSolid ? 0 : 0.008;
    if (allowX) {
      const key = `${t.id}:x`;
      const lim = prev.x === key ? stickyThresh : thresh;
      const ex = Math.abs(cx - t.cx);
      const score = ex + prioBias - (prev.x === key ? 0.01 : 0);
      if (ex < lim && (!bestX || score < bestX.err)) {
        bestX = { val: t.cx, err: score, target: t, label: 'Center X', key };
      }
    }
    if (allowZ) {
      const key = `${t.id}:z`;
      const lim = prev.z === key ? stickyThresh : thresh;
      const ez = Math.abs(cz - t.cz);
      const score = ez + prioBias - (prev.z === key ? 0.01 : 0);
      if (ez < lim && (!bestZ || score < bestZ.err)) {
        bestZ = { val: t.cz, err: score, target: t, label: 'Center Z', key };
      }
    }
    if (allowY) {
      const yCandidates = [
        { shift: t.maxY - minY, yPlane: t.maxY, label: 'On Top' },
        { shift: t.maxY - maxY, yPlane: t.maxY, label: 'Top Rim' },
        { shift: t.minY - minY, yPlane: t.minY, label: 'Base' },
        { shift: t.cy - cy,     yPlane: t.cy,   label: 'Middle Y' },
        { shift: t.minY - maxY, yPlane: t.minY, label: 'Under' }
      ];
      for (const c of yCandidates) {
        const key = `${t.id}:${c.label}`;
        const lim = prev.y === key ? stickyThresh : thresh;
        const ey = Math.abs(c.shift);
        const score = ey + prioBias - (prev.y === key ? 0.01 : 0);
        if (ey < lim && (!bestY || score < bestY.err)) {
          bestY = { dy: c.shift, yPlane: c.yPlane, err: score, target: t, label: c.label, key };
        }
      }
    }
  }

  if (bestX) dx += (bestX.val - cx);
  else if (roundToMm && allowX) dx = (Math.round((sb.cx + dx) * 50) / 50) - sb.cx;

  if (bestZ) dz += (bestZ.val - cz);
  else if (roundToMm && allowZ) dz = (Math.round((sb.cz + dz) * 50) / 50) - sb.cz;

  if (bestY) dy += bestY.dy;
  else if (roundToMm && allowY) dy = (Math.round((sb.cy + dy) * 50) / 50) - sb.cy;

  const finalCx = sb.cx + dx, finalCy = sb.cy + dy, finalCz = sb.cz + dz;
  const finalMinY = sb.minY + dy, finalMaxY = sb.maxY + dy;

  const guides = [];
  const badges = [];
  const locks = {
    x: bestX ? bestX.key : null,
    z: bestZ ? bestZ.key : null,
    y: bestY ? bestY.key : null
  };

  // Bullseye when BOTH X & Z snap onto the exact same body (or world center!) — e.g. hollowing a mug!
  const sameXZTarget = bestX && bestZ && ((bestX.target && bestZ.target && bestX.target.id === bestZ.target.id) || (!bestX.target && !bestZ.target));
  if (sameXZTarget) {
    const t = bestX.target;
    const y0 = t ? Math.min(t.minY, finalMinY) - 0.14 : Math.min(0, finalMinY) - 0.10;
    const y1 = t ? Math.max(t.maxY, finalMaxY) + 0.22 : finalMaxY + 0.22;
    const ringR = t ? Math.max(t.rXZ * 0.92, Math.hypot(sb.hx, sb.hz) * 1.05) : Math.max(0.25, Math.hypot(sb.hx, sb.hz) * 1.05);
    guides.push({ kind: 'bullseye', x: finalCx, z: finalCz, y0, y1, ringY: finalCy, r: ringR });
    badges.push(t ? 'Centered' : 'Grid Center');
  } else {
    if (bestX) {
      const t = bestX.target;
      const z0 = t ? Math.min(t.minZ, finalCz - sb.hz) - 0.22 : finalCz - 0.85;
      const z1 = t ? Math.max(t.maxZ, finalCz + sb.hz) + 0.22 : finalCz + 0.85;
      const yLine = t ? (t.cy + finalCy) * 0.5 : finalCy;
      guides.push({ kind: 'line', a: [finalCx, yLine, z0], b: [finalCx, yLine, z1], color: [0.95, 0.38, 0.34, 0.9] });
      badges.push(bestX.label);
    }
    if (bestZ) {
      const t = bestZ.target;
      const x0 = t ? Math.min(t.minX, finalCx - sb.hx) - 0.22 : finalCx - 0.85;
      const x1 = t ? Math.max(t.maxX, finalCx + sb.hx) + 0.22 : finalCx + 0.85;
      const yLine = t ? (t.cy + finalCy) * 0.5 : finalCy;
      guides.push({ kind: 'line', a: [x0, yLine, finalCz], b: [x1, yLine, finalCz], color: [0.34, 0.65, 0.98, 0.9] });
      badges.push(bestZ.label);
    }
  }

  if (bestY) {
    const t = bestY.target;
    const r = t ? Math.max(t.rXZ, Math.hypot(sb.hx, sb.hz)) + 0.16 : Math.hypot(sb.hx, sb.hz) + 0.25;
    guides.push({ kind: 'yplane', x: finalCx, y: bestY.yPlane, z: finalCz, r });
    badges.push(bestY.label);
  }

  return { delta: [dx, dy, dz], guides, badges, locks };
}
