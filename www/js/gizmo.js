// Direct 3D Move / Size / Turn Gizmos + 3D Tube Path Point Editor
// + Lift-Off Drift Protection for mobile touch screens (kills finger-peel jitter on release!)

import { eulerToMat3 } from './math.js';

export function moveGizmoLength(cameraDist) {
  return Math.max(0.035, Math.min(4.5, (cameraDist || 3.5) * 0.23));
}

export function buildMoveGizmo(center, cameraDist) {
  const [cx, cy, cz] = center;
  const len = moveGizmoLength(cameraDist);
  const pad = len * 0.44;
  return {
    center: [cx, cy, cz],
    len,
    pad,
    axes: [
      { id: 'x', dir: [1, 0, 0], tip: [cx + len, cy, cz] },
      { id: 'y', dir: [0, 1, 0], tip: [cx, cy + len, cz] },
      { id: 'z', dir: [0, 0, 1], tip: [cx, cy, cz + len] }
    ],
    xzCorners: [
      [cx + pad * 0.20, cy, cz + pad * 0.20],
      [cx + pad,        cy, cz + pad * 0.20],
      [cx + pad,        cy, cz + pad],
      [cx + pad * 0.20, cy, cz + pad]
    ]
  };
}

function pointToSegDist2D(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay;
  const l2 = vx * vx + vy * vy;
  if (l2 < 1e-6) return { dist: Math.hypot(px - ax, py - ay), t: 0 };
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / l2));
  return { dist: Math.hypot(px - (ax + vx * t), py - (ay + vy * t)), t };
}

function pointInQuad2D(px, py, q) {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) & 3];
    const cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
    if (Math.abs(cross) < 1e-5) continue;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return sign !== 0;
}

// Hit-test 2D touch/pointer coordinates against the 3D Move Gizmo handles.
// Returns 'x' | 'y' | 'z' | 'xz' | null.
export function hitTestMoveGizmo(px, py, center, cameraDist, worldToScreenFn, touchRadius = 22) {
  const g = buildMoveGizmo(center, cameraDist);
  const o = worldToScreenFn(g.center[0], g.center[1], g.center[2]);
  if (!o) return null;

  // 1. Check outer arrowhead tips first (far from the XZ pad, 100% unambiguous!)
  let bestTipAxis = null;
  let bestTipDist = touchRadius;
  const projectedAxes = [];
  for (const ax of g.axes) {
    const tip = worldToScreenFn(ax.tip[0], ax.tip[1], ax.tip[2]);
    if (!tip) continue;
    const segLen = Math.hypot(tip.x - o.x, tip.y - o.y);
    if (segLen < 10) continue; // Foreshortened straight into camera
    projectedAxes.push({ id: ax.id, tip, segLen });
    const tipDist = Math.hypot(px - tip.x, py - tip.y);
    if (tipDist < bestTipDist) {
      bestTipDist = tipDist;
      bestTipAxis = ax.id;
    }
  }
  if (bestTipAxis) return bestTipAxis;

  // 2. Check strictly inside the Amber XZ horizontal floor-slide square before axis shafts
  const q = g.xzCorners.map(pt => worldToScreenFn(pt[0], pt[1], pt[2]));
  if (q.every(Boolean) && pointInQuad2D(px, py, q)) return 'xz';

  // 3. Check axis shafts with generous thumb radius
  let bestShaftAxis = null;
  let bestShaftDist = touchRadius;
  for (const ax of projectedAxes) {
    const { dist, t } = pointToSegDist2D(px, py, o.x, o.y, ax.tip.x, ax.tip.y);
    if (t < 0.16 && dist > 10) continue;
    if (dist < bestShaftDist) {
      bestShaftDist = dist;
      bestShaftAxis = ax.id;
    }
  }
  if (bestShaftAxis) return bestShaftAxis;

  // 4. Small outer cushion around the XZ pad center for thumbs
  if (q.every(Boolean)) {
    const mcx = (q[0].x + q[1].x + q[2].x + q[3].x) * 0.25;
    const mcy = (q[0].y + q[1].y + q[2].y + q[3].y) * 0.25;
    if (Math.hypot(px - mcx, py - mcy) <= 16) return 'xz';
  }

  return null;
}

// Singularity-safe exact 1:1 screen-to-world delta along a single 3D world axis (e.g. X, Y, or Z).
// Dragging N pixels along the arrow moves the arrow tip exactly N pixels right under your thumb!
export function projectAxisDragDelta(axisDir, startOrigin, dx, dy, worldToScreenFn, fallbackScale = 0.008) {
  const p0 = worldToScreenFn(startOrigin[0], startOrigin[1], startOrigin[2]);
  const p1 = worldToScreenFn(
    startOrigin[0] + axisDir[0],
    startOrigin[1] + axisDir[1],
    startOrigin[2] + axisDir[2]
  );
  if (!p0 || !p1) return (dx - dy) * fallbackScale;

  const vx = p1.x - p0.x;
  const vy = p1.y - p0.y;
  const pxPerUnit = Math.hypot(vx, vy);
  if (pxPerUnit < 12) {
    // Axis nearly parallel to viewing ray: gracefully use horizontal/vertical fallback without blow-up
    return (axisDir[1] !== 0 ? -dy : dx) * fallbackScale;
  }
  const denom = Math.max(pxPerUnit, 22);
  const projPx = (dx * vx + dy * vy) / pxPerUnit;
  return projPx / denom;
}

// Exact 1:1 horizontal floor-plane (Y = startOrigin[1]) drag delta from screen rays.
// Keeps height rock-solid while sliding freely across X and Z!
export function projectFloorPlaneDelta(startOrigin, startRay, curRay, fallbackBasis, dx, cameraDist) {
  const planeY = startOrigin[1];
  const sOk = startRay && Math.abs(startRay.dir[1]) > 0.14;
  const cOk = curRay && Math.abs(curRay.dir[1]) > 0.14;
  if (sOk && cOk) {
    const ts = (planeY - startRay.origin[1]) / startRay.dir[1];
    const tc = (planeY - curRay.origin[1]) / curRay.dir[1];
    if (ts > 0.05 && tc > 0.05 && ts < 40 && tc < 40) {
      const sx = startRay.origin[0] + startRay.dir[0] * ts;
      const sz = startRay.origin[2] + startRay.dir[2] * ts;
      const cx = curRay.origin[0] + curRay.dir[0] * tc;
      const cz = curRay.origin[2] + curRay.dir[2] * tc;
      // Clamp extreme grazing horizon jumps cleanly
      const maxJump = Math.max(4.0, (cameraDist || 3.5) * 2.2);
      if (Math.hypot(cx - sx, cz - sz) < maxJump) {
        return [cx - sx, 0, cz - sz];
      }
    }
  }
  // Grazing horizontal view fallback: glide smoothly along camera-right XZ
  const speed = (cameraDist || 3.5) * 0.0026;
  return [
    (fallbackBasis?.right?.[0] ?? 1) * dx * speed,
    0,
    (fallbackBasis?.right?.[2] ?? 0) * dx * speed
  ];
}

// Lift-Off Drift Protection:
// When a thumb peels off a glass screen, the last 40-110ms often emit 1-3 tiny unintended pointermove
// events (2-14px). If the user was magnetically snapped (or stably settled) just before releasing,
// restore that clean pre-lift delta instead of accepting finger-peel drift!
export function resolveLiftOffPose(samples, nowMs) {
  if (!samples || samples.length < 2) return null;
  const latest = samples[samples.length - 1];

  // Priority 1: If a Smart Guide was locked within the last 120ms and the finger barely peeled (< 20px),
  // restore the exact snapped coordinate so lifting your finger NEVER pulls you off Centered / On Top!
  if (!latest.snapped) {
    for (let i = samples.length - 2; i >= 0; i--) {
      const s = samples[i];
      const dt = nowMs - s.t;
      if (dt > 125) break;
      const peelPx = Math.hypot(latest.x - s.x, latest.y - s.y);
      if (s.snapped && peelPx <= 20) {
        return { delta: s.delta, reason: 'snap-hold', badges: s.badges || [] };
      }
    }
  }

  // Priority 2: Even without a smart guide, if the finger was held steady and then jolted slightly
  // (< 11px) in the final 65ms right as contact broke, keep the steady settled pose!
  for (let i = samples.length - 2; i >= 1; i--) {
    const s = samples[i];
    const prev = samples[i - 1];
    const dtFromEnd = nowMs - s.t;
    if (dtFromEnd < 18) continue;
    if (dtFromEnd > 75) break;
    const prevSpan = Math.max(1, s.t - prev.t);
    const prevSpeed = Math.hypot(s.x - prev.x, s.y - prev.y) / prevSpan; // px/ms
    const endPeel = Math.hypot(latest.x - s.x, latest.y - s.y);
    if (prevSpeed < 0.06 && endPeel > 0.5 && endPeel <= 11) {
      return { delta: s.delta, reason: 'settle-hold', badges: s.badges || [] };
    }
  }

  return null;
}

// Smart Camera Axis-Lock helper for both Orbit (horizontal spin vs vertical tilt) and Pan (XZ floor vs Y height).
// Keeps straight swipes rock-steady on a single axis while smoothly releasing to free motion on diagonal drags!
export function updateSoftAxisLock(currentLock, dx, dy, { engagePx = 10, ratio = 0.30, breakawayPx = 28 } = {}) {
  const ax = Math.abs(dx), ay = Math.abs(dy);
  if (currentLock === 'free') return 'free';
  if (currentLock === 'h') {
    return ay > breakawayPx ? 'free' : 'h';
  }
  if (currentLock === 'v') {
    return ax > breakawayPx ? 'free' : 'v';
  }
  // Undecided ('none'): wait until drag passes engagePx, then commit
  if (Math.hypot(dx, dy) < engagePx) return 'none';
  if (ax >= engagePx && ay <= ax * ratio) return 'h';
  if (ay >= engagePx && ax <= ay * ratio) return 'v';
  return 'free';
}

// ---------- Direct 3D Size Gizmo (Red X, Green Y, Blue Z Cube Handles) ----------
export function hitTestSizeGizmo(px, py, center, cameraDist, worldToScreenFn, touchRadius = 24) {
  const g = buildMoveGizmo(center, cameraDist);
  const o = worldToScreenFn(g.center[0], g.center[1], g.center[2]);
  if (!o) return null;

  let bestAxis = null;
  let bestScore = touchRadius;
  for (const ax of g.axes) {
    const tip = worldToScreenFn(ax.tip[0], ax.tip[1], ax.tip[2]);
    if (!tip) continue;
    const segLen = Math.hypot(tip.x - o.x, tip.y - o.y);
    if (segLen < 10) continue;
    const { dist, t } = pointToSegDist2D(px, py, o.x, o.y, tip.x, tip.y);
    if (t < 0.20 && dist > 10) continue;
    const tipDist = Math.hypot(px - tip.x, py - tip.y);
    const score = Math.min(dist, tipDist * 0.78);
    if (score < bestScore) {
      bestScore = score;
      bestAxis = ax.id;
    }
  }
  return bestAxis;
}

// ---------- Direct 3D Turn Gizmo (Red X, Green Y, Blue Z Rotation Rings) ----------
const RING_SPEC = [
  { id: 'x', n: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1] },
  { id: 'y', n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, 1] },
  { id: 'z', n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] }
];

export function buildRotateGizmo(center, cameraDist) {
  return {
    center: [center[0], center[1], center[2]],
    radius: moveGizmoLength(cameraDist) * 0.88
  };
}

export function hitTestRotateGizmo(px, py, center, cameraDist, worldToScreenFn, touchRadius = 20) {
  const { radius } = buildRotateGizmo(center, cameraDist);
  const [cx, cy, cz] = center;
  const segs = 24;
  let bestAxis = null;
  let bestDist = touchRadius;

  for (const ring of RING_SPEC) {
    let prev = null;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const ca = Math.cos(a) * radius, sa = Math.sin(a) * radius;
      const cur = worldToScreenFn(
        cx + ring.u[0] * ca + ring.v[0] * sa,
        cy + ring.u[1] * ca + ring.v[1] * sa,
        cz + ring.u[2] * ca + ring.v[2] * sa
      );
      if (prev && cur) {
        const { dist } = pointToSegDist2D(px, py, prev.x, prev.y, cur.x, cur.y);
        if (dist < bestDist) {
          bestDist = dist;
          bestAxis = ring.id;
        }
      }
      prev = cur;
    }
  }
  return bestAxis;
}

// Compute exact signed rotation degrees around a 3D ring axis matching the user's thumb sweep!
export function projectRingDragDegrees(axisId, center, startX, startY, curX, curY, worldToScreenFn, cameraEye) {
  const axis = axisId === 'x' ? [1, 0, 0] : (axisId === 'y' ? [0, 1, 0] : [0, 0, 1]);
  const vx = cameraEye[0] - center[0];
  const vy = cameraEye[1] - center[1];
  const vz = cameraEye[2] - center[2];
  const vl = Math.hypot(vx, vy, vz) || 1;
  const viewDot = (vx * axis[0] + vy * axis[1] + vz * axis[2]) / vl;

  const o = worldToScreenFn(center[0], center[1], center[2]);
  if (!o || Math.abs(viewDot) < 0.22) {
    // Ring is viewed nearly edge-on: smoothly spin from linear drag
    const dx = curX - startX, dy = curY - startY;
    return axisId === 'x' ? dy * 0.65 : (axisId === 'y' ? dx * 0.65 : -dx * 0.65);
  }

  const a0 = Math.atan2(startY - o.y, startX - o.x);
  const a1 = Math.atan2(curY - o.y, curX - o.x);
  let delta = a1 - a0;
  while (delta > Math.PI) delta -= Math.PI * 2;
  while (delta < -Math.PI) delta += Math.PI * 2;
  // Screen Y points downward, so clockwise screen angle corresponds to negative right-hand rotation when facing +axis
  const sign = viewDot >= 0 ? -1 : 1;
  return sign * delta * (180 / Math.PI);
}

// ---------- Direct 3D Tube Path Control-Point Helpers ----------
export function tubeControlPointsWorld(shape) {
  if (!shape || shape.type !== 'tube' || !Array.isArray(shape.points)) return [];
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const [px, py, pz] = shape.pos;
  const [sx, sy, sz] = shape.scale;
  const radScale = (Math.abs(sx) + Math.abs(sy) + Math.abs(sz)) / 3;
  return shape.points.map(pt => {
    const lx = pt[0] * sx, ly = pt[1] * sy, lz = pt[2] * sz;
    return [
      px + m[0] * lx + m[1] * ly + m[2] * lz,
      py + m[3] * lx + m[4] * ly + m[5] * lz,
      pz + m[6] * lx + m[7] * ly + m[8] * lz,
      Math.max(0.02, (pt[3] ?? 0.1) * radScale)
    ];
  });
}

export function worldPointToTubeLocal(shape, worldPt) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const tx = worldPt[0] - shape.pos[0];
  const ty = worldPt[1] - shape.pos[1];
  const tz = worldPt[2] - shape.pos[2];
  // Inverse of orthonormal rotation matrix = transpose
  const lx = m[0] * tx + m[3] * ty + m[6] * tz;
  const ly = m[1] * tx + m[4] * ty + m[7] * tz;
  const lz = m[2] * tx + m[5] * ty + m[8] * tz;
  const sx = Math.abs(shape.scale[0]) > 1e-4 ? shape.scale[0] : 1;
  const sy = Math.abs(shape.scale[1]) > 1e-4 ? shape.scale[1] : 1;
  const sz = Math.abs(shape.scale[2]) > 1e-4 ? shape.scale[2] : 1;
  return [lx / sx, ly / sy, lz / sz];
}

export function hitTestPathPoint(px, py, worldPts, worldToScreenFn, touchRadius = 26) {
  let bestIdx = -1;
  let bestDist = touchRadius;
  for (let i = 0; i < worldPts.length; i++) {
    const sc = worldToScreenFn(worldPts[i][0], worldPts[i][1], worldPts[i][2]);
    if (!sc) continue;
    const d = Math.hypot(px - sc.x, py - sc.y);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}
