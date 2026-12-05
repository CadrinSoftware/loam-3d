// Clean Flat-Plane 3D Drawing Projection & Stroke Smoothing
// Ensures drawn handles, straps, arches, and flat sketches lie 100% flat on a chosen plane
// with smooth, even curvature and uniform thickness.

// Choose a flat drawing plane passing through `anchor` (selected part center or camera target).
// mode: 'view' (flat perpendicular to ANY camera angle!) | 'front' (Z) | 'side' (X) | 'top' (Y) | 'auto'
export function pickDrawPlane(mode, anchor, camForward, camRight = null, camUp = null) {
  const ox = anchor[0], oy = anchor[1], oz = anchor[2];

  if (mode === 'view') {
    const fl = Math.hypot(camForward[0], camForward[1], camForward[2]) || 1;
    const nx = camForward[0] / fl, ny = camForward[1] / fl, nz = camForward[2] / fl;
    let ux, uy, uz, vx, vy, vz;
    if (camRight && camUp) {
      ux = camRight[0]; uy = camRight[1]; uz = camRight[2];
      vx = camUp[0]; vy = camUp[1]; vz = camUp[2];
    } else {
      // Build orthonormal (u, v) spanning the view plane
      let rx = -nz, ry = 0, rz = nx;
      let rl = Math.hypot(rx, ry, rz);
      if (rl < 1e-5) { rx = 1; ry = 0; rz = 0; rl = 1; }
      ux = rx / rl; uy = 0; uz = rz / rl;
      vx = uy * nz - uz * ny;
      vy = uz * nx - ux * nz;
      vz = ux * ny - uy * nx;
    }
    return {
      axis: 'view',
      label: 'View',
      origin: [ox, oy, oz],
      normal: [nx, ny, nz],
      u: [ux, uy, uz],
      v: [vx, vy, vz]
    };
  }

  let chosen = mode;
  if (chosen === 'auto' || !chosen) {
    const ax = Math.abs(camForward[0]);
    const ay = Math.abs(camForward[1]);
    const az = Math.abs(camForward[2]);
    if (ay >= ax && ay >= az) chosen = 'top';
    else if (ax >= az) chosen = 'side';
    else chosen = 'front';
  }

  if (chosen === 'side') {
    return {
      axis: 'side',
      label: 'Side',
      origin: [ox, oy, oz],
      normal: [1, 0, 0],
      u: [0, 0, 1],
      v: [0, 1, 0]
    };
  }
  if (chosen === 'top') {
    return {
      axis: 'top',
      label: 'Top',
      origin: [ox, oy, oz],
      normal: [0, 1, 0],
      u: [1, 0, 0],
      v: [0, 0, 1]
    };
  }
  return {
    axis: 'front',
    label: 'Front',
    origin: [ox, oy, oz],
    normal: [0, 0, 1],
    u: [1, 0, 0],
    v: [0, 1, 0]
  };
}

// Intersect a camera ray with an exact mathematical flat plane (zero depth jumps, zero sphere curve!).
export function projectRayToPlane(rayOrigin, rayDir, plane, maxDist = 28) {
  const n = plane.normal;
  const denom = rayDir[0] * n[0] + rayDir[1] * n[1] + rayDir[2] * n[2];
  if (Math.abs(denom) < 0.08) return null;
  const o = plane.origin;
  const num = (o[0] - rayOrigin[0]) * n[0] + (o[1] - rayOrigin[1]) * n[1] + (o[2] - rayOrigin[2]) * n[2];
  const t = num / denom;
  if (!Number.isFinite(t) || t < 0.1 || t > maxDist) return null;
  return [
    rayOrigin[0] + rayDir[0] * t,
    rayOrigin[1] + rayDir[1] * t,
    rayOrigin[2] + rayDir[2] * t
  ];
}

// Smooth hand jitter while pinning endpoints and resampling into even, uniform segments.
export function smoothAndResampleTube(rawPts, radius, { passes = 3, spacing = 0.055, maxPoints = 48 } = {}) {
  if (!Array.isArray(rawPts) || rawPts.length < 2) return [];

  // Copy xyz
  let pts = rawPts.map(p => [p[0], p[1], p[2]]);

  // Check if user drew a nearly closed loop (start & end close together with enough stroke length)
  const first = pts[0], last = pts[pts.length - 1];
  const endDist = Math.hypot(last[0] - first[0], last[1] - first[1], last[2] - first[2]);
  let totalLen = 0;
  for (let i = 1; i < pts.length; i++) {
    totalLen += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]);
  }
  const closed = pts.length >= 6 && totalLen > radius * 5 && endDist < Math.max(radius * 1.45, 0.12);
  if (closed) {
    const mid = [(first[0] + last[0]) * 0.5, (first[1] + last[1]) * 0.5, (first[2] + last[2]) * 0.5];
    pts[0] = mid;
    pts[pts.length - 1] = [...mid];
  }

  // Endpoint-pinned Laplacian smoothing removes finger tremor without shrinking the curve away from attachment points!
  for (let pass = 0; pass < passes; pass++) {
    if (pts.length < 3) break;
    const next = pts.map(p => [...p]);
    for (let i = 1; i < pts.length - 1; i++) {
      const a = pts[i - 1], b = pts[i], c = pts[i + 1];
      next[i][0] = a[0] * 0.25 + b[0] * 0.5 + c[0] * 0.25;
      next[i][1] = a[1] * 0.25 + b[1] * 0.5 + c[1] * 0.25;
      next[i][2] = a[2] * 0.25 + b[2] * 0.5 + c[2] * 0.25;
    }
    if (closed) {
      const prev = pts[pts.length - 2], cur = pts[0], nxt = pts[1];
      const sm = [
        prev[0] * 0.25 + cur[0] * 0.5 + nxt[0] * 0.25,
        prev[1] * 0.25 + cur[1] * 0.5 + nxt[1] * 0.25,
        prev[2] * 0.25 + cur[2] * 0.5 + nxt[2] * 0.25
      ];
      next[0] = sm;
      next[next.length - 1] = [...sm];
    }
    pts = next;
  }

  // Uniform arc-length resampling for silky, even geometry and predictable SDF cost
  const cum = [0];
  for (let i = 1; i < pts.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]));
  }
  const len = cum[cum.length - 1];
  if (len < 1e-4) return [[pts[0][0], pts[0][1], pts[0][2], radius], [pts[pts.length - 1][0], pts[pts.length - 1][1], pts[pts.length - 1][2], radius]];

  const segCount = Math.min(maxPoints - 1, Math.max(2, Math.round(len / Math.max(0.025, spacing))));
  const out = [];
  let segIdx = 0;
  for (let k = 0; k <= segCount; k++) {
    const targetD = (len * k) / segCount;
    while (segIdx < cum.length - 2 && cum[segIdx + 1] < targetD) segIdx++;
    const d0 = cum[segIdx], d1 = cum[segIdx + 1];
    const t = d1 > d0 + 1e-8 ? (targetD - d0) / (d1 - d0) : 0;
    const a = pts[segIdx], b = pts[segIdx + 1];
    out.push([
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
      radius
    ]);
  }
  return out;
}

// Simplify a smoothed drawn stroke into 4..9 clean editable Catmull-Rom control points
// (keeps endpoints pinned so mug handles stay firmly attached while remaining easy to tweak by thumb!)
export function extractEditableControlPoints(pts, minPts = 4, maxPts = 9) {
  if (!Array.isArray(pts) || pts.length <= minPts) return pts.map(p => [...p]);
  const cum = [0];
  for (let i = 1; i < pts.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]));
  }
  const len = cum[cum.length - 1];
  const targetCount = Math.max(minPts, Math.min(maxPts, Math.round(len / 0.24) + 2));
  if (pts.length <= targetCount) return pts.map(p => [...p]);

  const out = [];
  let seg = 0;
  for (let k = 0; k < targetCount; k++) {
    const td = (len * k) / (targetCount - 1);
    while (seg < cum.length - 2 && cum[seg + 1] < td) seg++;
    const d0 = cum[seg], d1 = cum[seg + 1];
    const t = d1 > d0 + 1e-8 ? (td - d0) / (d1 - d0) : 0;
    const a = pts[seg], b = pts[seg + 1];
    out.push([
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
      a[3] + ((b[3] ?? a[3]) - a[3]) * t
    ]);
  }
  return out;
}

// Evaluate a smooth centripetal-clamped Catmull-Rom 3D curve through control points [x, y, z, r]
export function evaluateTubeSpline(ctrlPts, subSteps = 4) {
  if (!Array.isArray(ctrlPts) || ctrlPts.length < 3 || subSteps <= 1) {
    return (ctrlPts || []).map(p => [...p]);
  }
  const n = ctrlPts.length;
  const out = [];
  for (let i = 0; i < n - 1; i++) {
    const p0 = ctrlPts[Math.max(0, i - 1)];
    const p1 = ctrlPts[i];
    const p2 = ctrlPts[i + 1];
    const p3 = ctrlPts[Math.min(n - 1, i + 2)];
    const steps = (i === n - 2) ? subSteps : subSteps - 1;
    for (let s = 0; s <= steps; s++) {
      const t = s / subSteps;
      const t2 = t * t, t3 = t2 * t;
      const pt = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        const v0 = p0[k] ?? 0.1, v1 = p1[k] ?? 0.1, v2 = p2[k] ?? 0.1, v3 = p3[k] ?? 0.1;
        pt[k] = 0.5 * (
          (2 * v1) +
          (-v0 + v2) * t +
          (2 * v0 - 5 * v1 + 4 * v2 - v3) * t2 +
          (-v0 + 3 * v1 - 3 * v2 + v3) * t3
        );
      }
      pt[3] = Math.max(0.02, pt[3]);
      out.push(pt);
    }
  }
  return out;
}

// Build a clean orthonormal flat drawing plane flush onto ANY angled 3D surface normal!
export function makeSurfaceTangentPlane(hitPoint, normal, camRight = [1, 0, 0]) {
  const nl = Math.hypot(normal[0], normal[1], normal[2]) || 1;
  const nx = normal[0] / nl, ny = normal[1] / nl, nz = normal[2] / nl;
  // Project camRight onto tangent plane for stable horizontal orientation
  const dot = camRight[0] * nx + camRight[1] * ny + camRight[2] * nz;
  let ux = camRight[0] - nx * dot;
  let uy = camRight[1] - ny * dot;
  let uz = camRight[2] - nz * dot;
  let ul = Math.hypot(ux, uy, uz);
  if (ul < 1e-4) {
    // Fallback axis perpendicular to normal
    const ref = Math.abs(ny) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    ux = ref[1] * nz - ref[2] * ny;
    uy = ref[2] * nx - ref[0] * nz;
    uz = ref[0] * ny - ref[1] * nx;
    ul = Math.hypot(ux, uy, uz) || 1;
  }
  ux /= ul; uy /= ul; uz /= ul;
  const vx = ny * uz - nz * uy;
  const vy = nz * ux - nx * uz;
  const vz = nx * uy - ny * ux;
  return {
    axis: 'face',
    label: 'On Face',
    origin: [hitPoint[0], hitPoint[1], hitPoint[2]],
    normal: [nx, ny, nz],
    u: [ux, uy, uz],
    v: [vx, vy, vz]
  };
}

// Smoothly taper drawn stroke ends for organic sculpting (eyebrows, horns, whiskers, hair, ridges!)
export function taperTubePoints(pts, minFactor = 0.24) {
  if (!Array.isArray(pts) || pts.length < 3) return (pts || []).map(p => [...p]);
  const n = pts.length;
  return pts.map((p, i) => {
    const t = i / (n - 1);
    // Smooth sin-bell profile: plump through center, softly pointed at both ends!
    const w = minFactor + (1 - minFactor) * Math.pow(Math.sin(t * Math.PI), 0.58);
    return [p[0], p[1], p[2], Math.max(0.022, (p[3] ?? 0.1) * w)];
  });
}
