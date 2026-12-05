// Analytic Signed Distance Field (SDF) Engine
// Fixes & capabilities:
//  - Collision-proof unique shape IDs that survive reload / .loam reopen
//  - True inward Hollow Shell thickness (outer size preserved, wall thickness == hollow)
//  - Exact Tube scaling (scales both control points and radius cleanly)
//  - Zero-offset Radial Repeat (1x-8x centered exactly on source angle)
//  - Smooth organic clay blends, crisp hard-surface bevels, Mirror X, booleans

import { clamp, eulerToMat3, hexToRgb } from './math.js';
import { compileLathe, compileOutline, distanceToLathe, distanceToOutline } from './outline.js';
import { compileText3D, distanceToText2D, sanitizeTextString } from './font.js';
import { evaluateTubeSpline } from './tube.js';
import { ensureClayFromPayload, getClayVolume, sampleClayLocal } from './sculpt.js';
import { clonePolyMesh, computePolyBounds } from './polymesh.js';
import { buildPolySdfCache, evalPolySdfLocal } from './subdiv.js';

let _idSeq = 1;

export function generateUniqueShapeId(existingIds = null) {
  let id;
  do {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      id = `s_${crypto.randomUUID().slice(0, 8)}_${_idSeq++}`;
    } else {
      id = `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}_${_idSeq++}`;
    }
  } while (existingIds && existingIds.has(id));
  return id;
}

export function ensureUniqueShapeIds(shapes) {
  const seen = new Set();
  for (const s of shapes) {
    if (!s.id || seen.has(s.id)) {
      s.id = generateUniqueShapeId(seen);
    }
    seen.add(s.id);
  }
  return shapes;
}

export function createShape(overrides = {}, existingIds = null) {
  const requestedId = overrides.id;
  const id = (requestedId && (!existingIds || !existingIds.has(requestedId)))
    ? requestedId
    : generateUniqueShapeId(existingIds);

  return {
    id,
    name: overrides.name || 'Shape',
    type: overrides.type || 'roundbox', // sphere | roundbox | cylinder | capsule | torus | cone | tube | outline | lathe | text
    op: overrides.op || 'add',          // add | cut | intersect
    pos: overrides.pos ? [...overrides.pos] : [0, 0.5, 0],
    rot: overrides.rot ? [...overrides.rot] : [0, 0, 0],
    scale: overrides.scale ? [...overrides.scale] : [0.55, 0.55, 0.55],
    round: overrides.round ?? 0.08,
    blend: overrides.blend ?? 0.06,
    hollow: overrides.hollow ?? 0.0,    // Wall thickness in studio units (1 unit = 50mm on STL export)
    repeat: overrides.repeat ?? 1,      // 1..12 Ring or Line pattern count
    repeatMode: overrides.repeatMode === 'line' ? 'line' : 'ring',
    repeatGap: overrides.repeatGap ?? 0.36, // Line spacing in studio units (0.36 = 18mm)
    taper: overrides.taper ?? 0,        // -0.80 .. +0.80 non-destructive taper
    bend: overrides.bend ?? 0,          // -180 .. +180 deg circular arc bend
    bendAngle: overrides.bendAngle ?? 0,// -180 .. +180 deg local XZ bend direction (0 = +X, 90 = +Z)
    twist: overrides.twist ?? 0,        // -360 .. +360 deg vertical twist
    polish: overrides.polish ?? 0,      // 0..1 post-carve Taubin surface smoothing (melts carved seams smooth!)
    mirrorX: overrides.mirrorX ?? false,
    flat: overrides.flat ?? false,      // Per-part faceted flat shading (low-poly / hard-surface style)
    locked: overrides.locked ?? false,  // Prevent accidental 3D picking/moving while editing details on top
    visible: overrides.visible ?? true,
    color: overrides.color || '#D87344',
    roughness: overrides.roughness ?? 0.42,
    metallic: overrides.metallic ?? 0.05,
    points: overrides.points ? overrides.points.map(p => [...p]) : null,
    ...(overrides.spline && { spline: true }),
    ...(overrides.type === 'text' && {
      text: sanitizeTextString(overrides.text || 'LOAM'),
      textWeight: overrides.textWeight ?? 0.11,
      textSpacing: overrides.textSpacing ?? 0.22
    }),
    ...(overrides.type === 'outline' && {
      outline: overrides.outline.map(p => [...p]),
      ...(Array.isArray(overrides.holes) && overrides.holes.length > 0 && {
        holes: overrides.holes.map(h => h.map(p => [...p]))
      })
    }),
    ...(overrides.type === 'lathe' && {
      profile: overrides.profile.map(p => [...p]),
      sides: overrides.sides ?? 0,
      latheClosed: !!overrides.latheClosed
    }),
    ...(overrides.type === 'clay' && {
      clay: overrides.clay
        ? { id: overrides.clay.id, res: overrides.clay.res || 96, half: [...overrides.clay.half] }
        : null,
      ...(overrides._clayPayload && { _clayPayload: overrides._clayPayload })
    }),
    ...(overrides.type === 'mesh' && {
      mesh: clonePolyMesh(overrides.mesh)
    })
  };
}

// Compute the optimal local XZ bend direction (in degrees, -180..+180) so dragging
// Bend positive bends tips RIGHT across the user's current camera view.
// Snaps within 36 deg of local cardinals (0/90/180/-90) so standard 3/4 views stay
// square & Mirror-X friendly, and snaps to clean 45 deg diagonals on deliberate corners.
export function computeCameraBendAngle(shape, eye, target) {
  if (!shape || shape.type === 'text') return 0;
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  // Screen-right in world space matching mat4LookAt(eye, target, [0, 1, 0])
  let rx = -fz, ry = 0, rz = fx;
  let rl = Math.hypot(rx, ry, rz);
  if (rl < 1e-4) { rx = 1; ry = 0; rz = 0; rl = 1; }
  rx /= rl; rz /= rl;

  // Screen-up in world space = right x fwd
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  // Inverse rotation matrix m^T maps world vectors into shape local space
  const rot = shape.rot || [0, 0, 0];
  const m = eulerToMat3(rot[0], rot[1], rot[2]);
  let lx = m[0] * rx + m[3] * ry + m[6] * rz;
  let lz = m[2] * rx + m[5] * ry + m[8] * rz;

  // If shape lies on its side (screen-right runs along local Y), align bend to screen-up
  if (Math.hypot(lx, lz) < 0.25) {
    lx = m[0] * ux + m[3] * uy + m[6] * uz;
    lz = m[2] * ux + m[5] * uy + m[8] * uz;
  }
  if (Math.hypot(lx, lz) < 1e-4) return 0;

  const raw = Math.atan2(lz, lx) * (180 / Math.PI);
  const nearestCard = Math.round(raw / 90) * 90;
  let snapped = Math.abs(raw - nearestCard) <= 36 ? nearestCard : Math.round(raw / 45) * 45;
  snapped = (((snapped % 360) + 540) % 360) - 180;
  if (snapped === -180) snapped = 180;
  return snapped === 0 ? 0 : snapped;
}

export function compileShape(shape) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const rgb = hexToRgb(shape.color);
  const sx = Math.max(0.02, Math.abs(shape.scale[0]));
  const sy = Math.max(0.02, Math.abs(shape.scale[1]));
  const sz = Math.max(0.02, Math.abs(shape.scale[2]));
  const hollow = clamp(shape.hollow || 0, 0, 0.25);
  const repeat = clamp(Math.round(shape.repeat || 1), 1, 12);
  const repeatMode = shape.repeatMode === 'line' ? 'line' : 'ring';
  const repeatGap = clamp(shape.repeatGap ?? 0.36, 0.08, 2.0);
  const taper = clamp(shape.taper || 0, -0.80, 0.80);
  const bendDeg = clamp(shape.bend || 0, -180, 180);
  const bendAngleDeg = Number.isFinite(shape.bendAngle) ? (((shape.bendAngle % 360) + 540) % 360) - 180 : 0;
  const twistDeg = clamp(shape.twist || 0, -360, 360);
  const bendRad = bendDeg * Math.PI / 180;
  const bendDirRad = bendAngleDeg * Math.PI / 180;
  const bendCos = Math.cos(bendDirRad);
  const bendSin = Math.sin(bendDirRad);
  const twistRad = twistDeg * Math.PI / 180;
  const hasDeform = Math.abs(taper) > 1e-3 || Math.abs(bendDeg) > 0.4 || Math.abs(twistDeg) > 0.4;

  let lx = sx, ly = sy, lz = sz;
  let tubeBounds = null;
  let segs = null;
  let edges = null;
  let latheData = null;
  let latheSides = 0;
  let latheSector = 0;
  let textData = null;
  let clayVol = null;
  let polyMesh = null;

  if (shape.type === 'mesh' && shape.mesh) {
    polyMesh = shape.mesh;
    const b = computePolyBounds(shape.mesh);
    lx = Math.max(Math.abs(b.min[0]), Math.abs(b.max[0]), 0.05) * sx;
    ly = Math.max(Math.abs(b.min[1]), Math.abs(b.max[1]), 0.05) * sy;
    lz = Math.max(Math.abs(b.min[2]), Math.abs(b.max[2]), 0.05) * sz;
  } else if (shape.type === 'clay') {
    clayVol = shape._clayPayload
      ? ensureClayFromPayload(shape.clay, shape._clayPayload)
      : getClayVolume(shape.clay?.id);
    const ch = clayVol ? clayVol.half : (shape.clay?.half || [0.75, 0.75, 0.75]);
    const occ = clayVol ? Math.min(ch[0], clayVol.occHalf || ch[0]) : ch[0];
    lx = occ * sx;
    ly = occ * sy;
    lz = occ * sz;
  } else if (shape.type === 'text') {
    textData = compileText3D(shape.text || 'LOAM', sx, sy, shape.textWeight ?? 0.11, shape.textSpacing ?? 0.22);
    lx = Math.max(sx, textData.maxX);
    ly = Math.max(sy, textData.maxY);
    lz = sz;
  } else if (shape.type === 'outline') {
    edges = compileOutline(shape.outline, sx, sz, shape.holes || []);
    lx = edges.maxX;
    lz = edges.maxZ;
  } else if (shape.type === 'lathe' && Array.isArray(shape.profile) && shape.profile.length >= 2) {
    const rScale = (sx + sz) * 0.5;
    const extraRound = clamp(shape.round || 0, 0, Math.min(rScale, sy) * 0.45);
    latheData = compileLathe(shape.profile, rScale, sy, !!shape.latheClosed, extraRound);
    latheSides = (shape.sides >= 3 && shape.sides <= 24) ? Math.round(shape.sides) : 0;
    latheSector = latheSides >= 3 ? (Math.PI * 2) / latheSides : 0;
    // Circumradius inflation for polygonal N-sided revolutions so corners never clip brick bounds!
    const cornerBoost = latheSides >= 3 ? (1.0 / Math.cos(Math.PI / latheSides)) : 1.0;
    lx = latheData.maxR * cornerBoost;
    ly = latheData.maxY;
    lz = lx;
  } else if (shape.type === 'tube' && shape.points && shape.points.length >= 2) {
    // Apply shape.scale to tube geometry (points & radius) so Size actually scales drawn tubes!
    const rawPts = shape.spline && shape.points.length >= 3
      ? evaluateTubeSpline(shape.points, 12)
      : shape.points;
    const radScale = (sx + sy + sz) / 3;
    const scaledPts = rawPts.map(pt => [
      pt[0] * sx,
      pt[1] * sy,
      pt[2] * sz,
      Math.max(0.02, (pt[3] ?? 0.12) * radScale)
    ]);

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const pt of scaledPts) {
      const r = pt[3];
      if (pt[0] - r < minX) minX = pt[0] - r;
      if (pt[1] - r < minY) minY = pt[1] - r;
      if (pt[2] - r < minZ) minZ = pt[2] - r;
      if (pt[0] + r > maxX) maxX = pt[0] + r;
      if (pt[1] + r > maxY) maxY = pt[1] + r;
      if (pt[2] + r > maxZ) maxZ = pt[2] + r;
    }
    tubeBounds = [minX, minY, minZ, maxX, maxY, maxZ];
    lx = Math.max(Math.abs(minX), Math.abs(maxX));
    ly = Math.max(Math.abs(minY), Math.abs(maxY));
    lz = Math.max(Math.abs(minZ), Math.abs(maxZ));

    segs = [];
    for (let i = 0; i < scaledPts.length - 1; i++) {
      const a = scaledPts[i], b = scaledPts[i + 1];
      const bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
      const lenSq = bax * bax + bay * bay + baz * baz;
      segs.push({
        ax: a[0], ay: a[1], az: a[2],
        bax, bay, baz,
        invLenSq: lenSq > 1e-8 ? 1.0 / lenSq : 0,
        ra: a[3],
        rb: b[3]
      });
    }
  } else if (shape.type === 'torus') {
    const rTube = Math.min(sx * 0.45, Math.max(0.03, shape.round || 0.16));
    lx = sx + rTube;
    ly = rTube + 0.02;
    lz = sx + rTube;
  } else if (shape.type === 'capsule') {
    const r = (sx + sz) * 0.5;
    lx = r; ly = Math.max(sy, r); lz = r;
  }

  // Remember un-deformed spans for exact Taper / Bend / Twist parameterization
  const baseLx = Math.max(0.05, lx);
  const baseLy = Math.max(0.05, ly);
  const baseLz = Math.max(0.05, lz);
  const deformScale = hasDeform
    ? 1.0 / (1.0 + Math.abs(taper) * 0.85 + Math.abs(twistRad) * 0.25 + Math.abs(bendRad) * 0.22)
    : 1.0;

  // Tight conservative local AABB expansion so deformed bricks NEVER clip bent arches or flared horns!
  if (Math.abs(taper) > 1e-3) {
    const flare = 1.0 + Math.abs(taper) * 1.15;
    lx *= flare;
    lz *= flare;
  }
  if (Math.abs(twistDeg) > 0.4) {
    const rH = Math.hypot(lx, lz);
    lx = Math.max(lx, rH);
    lz = Math.max(lz, rH);
  }
  if (Math.abs(bendDeg) > 0.4) {
    if (shape.type === 'text') {
      // Text wraps horizontally around Y into -Z (wraps cleanly around curved mugs!)
      lz += lx * 1.25;
      lx *= 1.12;
    } else {
      // Shapes curve vertically into the local XZ bendAngle direction (horns, arches, leaves, handles!)
      const bendReach = ly * 1.25;
      lx += bendReach * Math.abs(bendCos);
      lz += bendReach * Math.abs(bendSin);
      ly *= 1.12;
    }
  }

  // Linear pattern expands local X cleanly BEFORE world rotation!
  if (repeat > 1 && repeatMode === 'line') {
    lx += (repeat - 1) * 0.5 * repeatGap;
  }

  const hx = Math.abs(m[0]) * lx + Math.abs(m[1]) * ly + Math.abs(m[2]) * lz;
  const hy = Math.abs(m[3]) * lx + Math.abs(m[4]) * ly + Math.abs(m[5]) * lz;
  const hz = Math.abs(m[6]) * lx + Math.abs(m[7]) * ly + Math.abs(m[8]) * lz;

  const pad = Math.max(0.04, Math.max(shape.blend || 0, (shape.polish || 0) * 0.12) * 1.15 + 0.06);
  const px = shape.pos[0], py = shape.pos[1], pz = shape.pos[2];

  let minX = px - hx - pad;
  let maxX = px + hx + pad;
  const minY = py - hy - pad;
  const maxY = py + hy + pad;
  let minZ = pz - hz - pad;
  let maxZ = pz + hz + pad;

  if (shape.mirrorX) {
    const mMinX = -px - hx - pad;
    const mMaxX = -px + hx + pad;
    if (mMinX < minX) minX = mMinX;
    if (mMaxX > maxX) maxX = mMaxX;
  }

  if (repeat > 1 && repeatMode === 'ring') {
    const rad = Math.hypot(Math.abs(px) + hx, Math.abs(pz) + hz) + pad;
    minX = Math.min(minX, -rad);
    maxX = Math.max(maxX, rad);
    minZ = Math.min(minZ, -rad);
    maxZ = Math.max(maxZ, rad);
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const br = Math.hypot(maxX - cx, maxY - cy, maxZ - cz);

  return {
    id: shape.id,
    type: shape.type,
    op: shape.op,
    px, py, pz,
    sx, sy, sz,
    baseLx, baseLy, baseLz,
    round: shape.round,
    blend: Math.max(0, shape.blend),
    hollow,
    repeat,
    repeatMode,
    repeatGap,
    sectorAngle: (repeat > 1 && repeatMode === 'ring') ? (Math.PI * 2) / repeat : 0,
    baseAng: (repeat > 1 && repeatMode === 'ring') ? Math.atan2(pz, px) : 0,
    taper,
    bendRad,
    bendCos,
    bendSin,
    twistRad,
    polish: clamp(shape.polish || 0, 0, 1),
    hasDeform,
    deformScale,
    mirrorX: !!shape.mirrorX,
    flat: !!shape.flat,
    locked: !!shape.locked,
    visible: shape.visible !== false,
    r: rgb[0], g: rgb[1], b: rgb[2],
    roughness: clamp(shape.roughness, 0.04, 1.0),
    metallic: clamp(shape.metallic, 0.0, 1.0),
    im0: m[0], im1: m[3], im2: m[6],
    im3: m[1], im4: m[4], im5: m[7],
    im6: m[2], im7: m[5], im8: m[8],
    minX, minY, minZ, maxX, maxY, maxZ,
    topY: py + hy,
    cx, cy, cz, br,
    edges,
    latheData,
    latheSides,
    latheSector,
    textData,
    segs,
    tubeBounds,
    clayVol,
    polyMesh,
    polySdf: null
  };
}

function evalPrimitiveLocal(s, lx, ly, lz) {
  let dScale = 1.0;
  if (s.hasDeform) {
    // 1. Isometric circular-arc Bend (Text wraps around curved mugs into -Z; other shapes bend vertically into +/-X!)
    if (Math.abs(s.bendRad) > 0.005) {
      if (s.type === 'text') {
        const k = s.bendRad / (2.0 * s.baseLx);
        const sign = k >= 0 ? 1 : -1;
        const R = 1.0 / Math.abs(k);
        const rx = lx;
        const rz = R + sign * lz;
        const ang = Math.atan2(rx, rz);
        const dist = Math.sqrt(rx * rx + rz * rz);
        lx = R * ang;
        lz = sign * (dist - R);
      } else {
        const bc = s.bendCos, bs = s.bendSin;
        const u = lx * bc + lz * bs;
        const v = -lx * bs + lz * bc;
        const k = s.bendRad / (2.0 * s.baseLy);
        const sign = k >= 0 ? 1 : -1;
        const R = 1.0 / Math.abs(k);
        const rx = R - sign * u;
        const ry = ly;
        const ang = Math.atan2(ry, rx);
        const dist = Math.sqrt(rx * rx + ry * ry);
        ly = R * ang;
        const u2 = sign * (R - dist);
        lx = u2 * bc - v * bs;
        lz = u2 * bs + v * bc;
      }
    }

    // 2. Smooth Twist around Y axis
    if (Math.abs(s.twistRad) > 0.005) {
      const ang = (ly / (2.0 * s.baseLy)) * s.twistRad;
      const c = Math.cos(ang), sn = Math.sin(ang);
      const nx = c * lx - sn * lz;
      const nz = sn * lx + c * lz;
      lx = nx; lz = nz;
    }

    // 3. Smooth Taper along Y (positive narrows top like a horn; negative flares top like a cup!)
    if (Math.abs(s.taper) > 1e-3) {
      const u = clamp(ly / s.baseLy, -1.25, 1.25);
      const f = Math.max(0.18, 1.0 - s.taper * u);
      lx /= f;
      lz /= f;
      dScale *= Math.min(f, 1.0);
    }

    dScale = Math.min(dScale, s.deformScale);
  }

  const polRound = s.polish > 0.005 ? s.polish * 0.045 : 0;
  let d;
  switch (s.type) {
    case 'text': {
      if (!s.textData) { d = 1e5; break; }
      const rim = clamp(s.round + polRound * 0.4, 0, Math.min(s.sz * 0.85, s.textData.strokeR * 0.85));
      const side = distanceToText2D(s.textData, lx, ly) + rim;
      const cap = (lz < 0 ? -lz : lz) - s.sz + rim;
      const ox = side > 0 ? side : 0;
      const oy = cap > 0 ? cap : 0;
      const maxD = side > cap ? side : cap;
      d = (maxD < 0 ? maxD : 0) + Math.sqrt(ox * ox + oy * oy) - rim;
      break;
    }
    case 'outline': {
      const rim = clamp(s.round + polRound, 0, Math.min(s.sx, s.sy, s.sz) * 0.95);
      const side = distanceToOutline(s.edges, lx, lz) + rim;
      const cap = Math.abs(ly) - s.sy + rim;
      const ox = Math.max(side, 0), oy = Math.max(cap, 0);
      d = Math.min(Math.max(side, cap), 0) + Math.sqrt(ox * ox + oy * oy) - rim;
      break;
    }
    case 'lathe': {
      if (!s.latheData) { d = 1e5; break; }
      let rEval = Math.sqrt(lx * lx + lz * lz);
      if (s.latheSides >= 3) {
        const sec = s.latheSector;
        const halfSec = sec * 0.5;
        const ang = Math.atan2(lz, lx);
        const rel = (((ang + halfSec) % sec) + sec) % sec - halfSec;
        rEval *= Math.cos(rel);
      }
      d = distanceToLathe(s.latheData, rEval, ly);
      break;
    }
    case 'sphere': {
      const ix = lx / s.sx, iy = ly / s.sy, iz = lz / s.sz;
      const k0 = Math.sqrt(ix * ix + iy * iy + iz * iz);
      if (k0 < 1e-6) { d = -Math.min(s.sx, s.sy, s.sz); break; }
      const jx = ix / s.sx, jy = iy / s.sy, jz = iz / s.sz;
      const k1 = Math.sqrt(jx * jx + jy * jy + jz * jz);
      d = k0 * (k0 - 1.0) / (k1 || 1e-6);
      break;
    }
    case 'roundbox': {
      const r = clamp(s.round + polRound, 0, Math.min(s.sx, s.sy, s.sz) * 0.95);
      const qx = (lx < 0 ? -lx : lx) - (s.sx - r);
      const qy = (ly < 0 ? -ly : ly) - (s.sy - r);
      const qz = (lz < 0 ? -lz : lz) - (s.sz - r);
      const ox = qx > 0 ? qx : 0;
      const oy = qy > 0 ? qy : 0;
      const oz = qz > 0 ? qz : 0;
      const out = Math.sqrt(ox * ox + oy * oy + oz * oz);
      const maxQ = qx > qy ? (qx > qz ? qx : qz) : (qy > qz ? qy : qz);
      d = out + (maxQ < 0 ? maxQ : 0) - r;
      break;
    }
    case 'cylinder': {
      const rad = (s.sx + s.sz) * 0.5;
      const r = clamp(s.round + polRound, 0, Math.min(rad, s.sy) * 0.9);
      const dx = Math.sqrt(lx * lx + lz * lz) - (rad - r);
      const dy = (ly < 0 ? -ly : ly) - (s.sy - r);
      const ox = dx > 0 ? dx : 0;
      const oy = dy > 0 ? dy : 0;
      const maxD = dx > dy ? dx : dy;
      d = (maxD < 0 ? maxD : 0) + Math.sqrt(ox * ox + oy * oy) - r;
      break;
    }
    case 'capsule': {
      const rad = (s.sx + s.sz) * 0.5;
      const h = s.sy - rad > 0.001 ? s.sy - rad : 0.001;
      const cy = ly < -h ? -h : (ly > h ? h : ly);
      const py = ly - cy;
      d = Math.sqrt(lx * lx + py * py + lz * lz) - rad;
      break;
    }
    case 'torus': {
      const majorR = Math.max(0.08, (s.sx + s.sz) * 0.5);
      const minorR = clamp(s.round > 0.01 ? s.round : majorR * 0.3, 0.03, majorR * 0.75);
      const qx = Math.sqrt(lx * lx + lz * lz) - majorR;
      d = Math.sqrt(qx * qx + ly * ly) - minorR;
      break;
    }
    case 'cone': {
      const h = s.sy;
      const r1 = s.sx;
      const r2 = clamp(s.round, 0.01, 0.95) * s.sx;
      const qx = Math.sqrt(lx * lx + lz * lz);
      const qy = ly;
      const k1x = r2, k1y = h;
      const k2x = r2 - r1, k2y = 2.0 * h;
      const lim = qy < 0 ? r1 : r2;
      const cax = qx - (qx < lim ? qx : lim);
      const cay = (qy < 0 ? -qy : qy) - h;
      const dotK2 = k2x * k2x + k2y * k2y;
      let t = ((k1x - qx) * k2x + (k1y - qy) * k2y) / (dotK2 || 1e-6);
      if (t < 0) t = 0; else if (t > 1) t = 1;
      const cbx = qx - k1x + k2x * t;
      const cby = qy - k1y + k2y * t;
      const sign = (cbx < 0 && cay < 0) ? -1.0 : 1.0;
      const ca2 = cax * cax + cay * cay;
      const cb2 = cbx * cbx + cby * cby;
      d = sign * Math.sqrt(ca2 < cb2 ? ca2 : cb2);
      break;
    }
    case 'tube': {
      const segs = s.segs;
      if (!segs || segs.length === 0) return 1e5;
      d = 1e5;
      for (let i = 0; i < segs.length; i++) {
        const seg = segs[i];
        const pax = lx - seg.ax, pay = ly - seg.ay, paz = lz - seg.az;
        let h = (pax * seg.bax + pay * seg.bay + paz * seg.baz) * seg.invLenSq;
        if (h < 0) h = 0; else if (h > 1) h = 1;
        const dx = pax - seg.bax * h;
        const dy = pay - seg.bay * h;
        const dz = paz - seg.baz * h;
        const rad = seg.ra + (seg.rb - seg.ra) * h;
        const sd = Math.sqrt(dx * dx + dy * dy + dz * dz) - rad;
        if (sd < d) d = sd;
      }
      break;
    }
    case 'clay': {
      if (!s.clayVol) { d = 1e5; break; }
      const minSc = Math.min(s.sx, s.sy, s.sz);
      d = sampleClayLocal(s.clayVol, lx / s.sx, ly / s.sy, lz / s.sz) * minSc;
      break;
    }
    case 'mesh': {
      if (!s.polyMesh) { d = 1e5; break; }
      if (!s.polySdf) s.polySdf = buildPolySdfCache(s.polyMesh);
      if (!s.polySdf) { d = 1e5; break; }
      const minSc = Math.min(s.sx, s.sy, s.sz);
      d = evalPolySdfLocal(s.polySdf, lx / s.sx, ly / s.sy, lz / s.sz) * minSc;
      break;
    }
    default:
      d = Math.sqrt(lx * lx + ly * ly + lz * lz) - 0.5;
  }

  // Exact inward hollow shell: outer surface stays at d == 0, inner cavity at d == -s.hollow
  // Total wall thickness is EXACTLY s.hollow (e.g. 0.04 units = 2.0 mm on 50mm STL scale!).
  if (s.hollow > 0.004) {
    const halfT = s.hollow * 0.5;
    const shifted = d + halfT;
    d = (shifted < 0 ? -shifted : shifted) - halfT;
  }
  return d * dScale;
}

function evalLocalWithLineRepeat(s, lx, ly, lz) {
  if (s.repeat > 1 && s.repeatMode === 'line') {
    const halfSpan = (s.repeat - 1) * 0.5;
    const id = clamp(Math.round(lx / s.repeatGap + halfSpan), 0, s.repeat - 1);
    lx -= (id - halfSpan) * s.repeatGap;
  }
  return evalPrimitiveLocal(s, lx, ly, lz);
}

export function evalShapeAt(s, wx, wy, wz) {
  let x = wx, z = wz;
  if (s.repeat > 1 && s.repeatMode === 'ring') {
    // Centered polar fold: ang == baseAng maps to rel == 0 (zero angular shift for any repeat count!)
    const ang = Math.atan2(z, x);
    const sec = s.sectorAngle;
    const halfSec = sec * 0.5;
    const baseAng = s.baseAng;
    let rel = ang - baseAng + halfSec;
    rel = ((rel % sec) + sec) % sec - halfSec;
    const foldedAng = baseAng + rel;
    const r = Math.sqrt(x * x + z * z);
    x = Math.cos(foldedAng) * r;
    z = Math.sin(foldedAng) * r;
  }

  let tx = x - s.px, ty = wy - s.py, tz = z - s.pz;
  let d = evalLocalWithLineRepeat(
    s,
    s.im0 * tx + s.im1 * ty + s.im2 * tz,
    s.im3 * tx + s.im4 * ty + s.im5 * tz,
    s.im6 * tx + s.im7 * ty + s.im8 * tz
  );

  if (s.mirrorX) {
    tx = -x - s.px;
    const dm = evalLocalWithLineRepeat(
      s,
      s.im0 * tx + s.im1 * ty + s.im2 * tz,
      s.im3 * tx + s.im4 * ty + s.im5 * tz,
      s.im6 * tx + s.im7 * ty + s.im8 * tz
    );
    if (dm < d) d = dm;
  }
  return d;
}

export function evalSceneDist(shapes, x, y, z) {
  let d = 1e5;
  let polish = 0.0;
  for (let i = 0; i < shapes.length; i++) {
    const s = shapes[i];
    const sd = evalShapeAt(s, x, y, z);
    const sp = s.polish || 0.0;

    if (s.op === 'add') {
      if (d > 1e4) {
        d = sd;
        polish = sp;
      } else {
        const k = Math.max(s.blend, sp * 0.085);
        if (k > 1e-4) {
          const prevD = d;
          const h = clamp(0.5 + 0.5 * (sd - prevD) / k, 0, 1);
          d = sd * (1 - h) + prevD * h - k * h * (1 - h);
          polish += (sp - polish) * (1 - h);
        } else if (sd < d) {
          d = sd;
          polish = sp;
        }
      }
    } else if (s.op === 'cut') {
      if (d > 1e4) continue;
      const effPol = sp > polish ? sp : polish;
      const k = Math.max(s.blend, effPol * 0.11);
      if (k > 1e-4) {
        const h = clamp(0.5 - 0.5 * (d + sd) / k, 0, 1);
        d = d * (1 - h) + (-sd) * h + k * h * (1 - h);
        if (sp > polish && h > 0.05) polish += (sp - polish) * Math.min(1, h * 2.0);
      } else if (-sd > d) {
        d = -sd;
        if (sp > polish) polish = sp;
      }
    } else if (s.op === 'intersect') {
      if (d > 1e4) continue; // Intersecting empty space stays empty!
      const effPol = sp > polish ? sp : polish;
      const k = Math.max(s.blend, effPol * 0.11);
      if (k > 1e-4) {
        const h = clamp(0.5 - 0.5 * (sd - d) / k, 0, 1);
        d = sd * (1 - h) + d * h + k * h * (1 - h);
        if (sp > polish) polish += (sp - polish) * (1 - h);
      } else if (sd > d) {
        d = sd;
        if (sp > polish) polish = sp;
      }
    }
  }
  return d;
}

const _matOut = { d: 1e5, r: 0.8, g: 0.8, b: 0.8, rough: 0.5, metal: 0.0, flat: 0, polish: 0 };

export function evalSceneFull(shapes, x, y, z, out = _matOut) {
  let d = 1e5;
  let r = 0.82, g = 0.80, b = 0.76, rough = 0.5, metal = 0.0, flat = 0.0, polish = 0.0;

  for (let i = 0; i < shapes.length; i++) {
    const s = shapes[i];
    const sd = evalShapeAt(s, x, y, z);
    const sf = s.flat ? 1.0 : 0.0;
    const sp = s.polish || 0.0;

    if (s.op === 'add') {
      if (d > 1e4) {
        d = sd; r = s.r; g = s.g; b = s.b; rough = s.roughness; metal = s.metallic; flat = sf; polish = sp;
      } else {
        const k = Math.max(s.blend, sp * 0.085);
        if (k > 1e-4) {
          const prevD = d;
          const h = clamp(0.5 + 0.5 * (sd - prevD) / k, 0, 1);
          d = sd * (1 - h) + prevD * h - k * h * (1 - h);
          const w = 1 - h;
          r += (s.r - r) * w;
          g += (s.g - g) * w;
          b += (s.b - b) * w;
          rough += (s.roughness - rough) * w;
          metal += (s.metallic - metal) * w;
          flat += (sf - flat) * w;
          polish += (sp - polish) * w;
        } else if (sd < d) {
          d = sd; r = s.r; g = s.g; b = s.b; rough = s.roughness; metal = s.metallic; flat = sf; polish = sp;
        }
      }
    } else if (s.op === 'cut') {
      if (d > 1e4) continue;
      const effPol = sp > polish ? sp : polish;
      const k = Math.max(s.blend, effPol * 0.11);
      if (k > 1e-4) {
        const h = clamp(0.5 - 0.5 * (d + sd) / k, 0, 1);
        d = d * (1 - h) + (-sd) * h + k * h * (1 - h);
        if (h > 0.25) {
          const cw = clamp((h - 0.25) * 1.33, 0, 1);
          r += (s.r - r) * cw;
          g += (s.g - g) * cw;
          b += (s.b - b) * cw;
          rough += (s.roughness - rough) * cw;
          metal += (s.metallic - metal) * cw;
          flat += (sf - flat) * cw;
        }
        if (sp > polish && h > 0.05) polish += (sp - polish) * Math.min(1, h * 2.0);
      } else if (-sd > d) {
        d = -sd;
        r = s.r; g = s.g; b = s.b; rough = s.roughness; metal = s.metallic; flat = sf;
        if (sp > polish) polish = sp;
      }
    } else if (s.op === 'intersect') {
      if (d > 1e4) continue;
      const effPol = sp > polish ? sp : polish;
      const k = Math.max(s.blend, effPol * 0.11);
      if (k > 1e-4) {
        const h = clamp(0.5 - 0.5 * (sd - d) / k, 0, 1);
        d = sd * (1 - h) + d * h + k * h * (1 - h);
        const w = 1 - h;
        r += (s.r - r) * w;
        g += (s.g - g) * w;
        b += (s.b - b) * w;
        rough += (s.roughness - rough) * w;
        metal += (s.metallic - metal) * w;
        flat += (sf - flat) * w;
        if (sp > polish) polish += (sp - polish) * w;
      } else if (sd > d) {
        d = sd; r = s.r; g = s.g; b = s.b; rough = s.roughness; metal = s.metallic; flat = sf;
        if (sp > polish) polish = sp;
      }
    }
  }

  out.d = d; out.r = r; out.g = g; out.b = b; out.rough = rough; out.metal = metal; out.flat = flat >= 0.5 ? 1 : 0; out.polish = polish;
  return out;
}

export function evalSceneNormal(shapes, x, y, z, eps = 0.004) {
  const dx = evalSceneDist(shapes, x + eps, y, z) - evalSceneDist(shapes, x - eps, y, z);
  const dy = evalSceneDist(shapes, x, y + eps, z) - evalSceneDist(shapes, x, y - eps, z);
  const dz = evalSceneDist(shapes, x, y, z + eps) - evalSceneDist(shapes, x, y, z - eps);
  const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
  return [dx / len, dy / len, dz / len];
}

export function raycastScene(compiledShapes, origin, dir, maxDist = 25) {
  const visible = compiledShapes.filter(s => s.visible);
  if (visible.length === 0) return null;

  let t = 0.02;
  let prevT = t;
  let prevD = evalSceneDist(visible, origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t);
  let hitT = -1;

  const hasClay = visible.some(s => s.type === 'clay');
  if (prevD < 0.0025) {
    hitT = t;
  } else {
    for (let step = 0; step < 224; step++) {
      // Conservative step near surfaces & inside clay bounds so thin 3mm needles are never overshot
      let stride = prevD < 0.25 ? Math.max(0.006, prevD * 0.60) : Math.max(0.015, prevD * 0.85);
      if (hasClay && prevD < 0.60 && stride > 0.045) stride = 0.045;
      t += stride;
      if (t > maxDist) break;
      const px = origin[0] + dir[0] * t;
      const py = origin[1] + dir[1] * t;
      const pz = origin[2] + dir[2] * t;
      const d = evalSceneDist(visible, px, py, pz);
      if (d <= 0.0025) {
        if (d < 0 && prevD > 0) {
          // Exact 6-step secant/bisection root polish onto d == 0 so normals & sculpt dabs never bury inside thin limbs
          let lo = prevT, hi = t, loD = prevD, hiD = d;
          for (let k = 0; k < 6; k++) {
            const w = Math.max(0.15, Math.min(0.85, loD / Math.max(loD - hiD, 1e-12)));
            const mid = lo + (hi - lo) * w;
            const md = evalSceneDist(visible, origin[0] + dir[0] * mid, origin[1] + dir[1] * mid, origin[2] + dir[2] * mid);
            if (Math.abs(md) < 1e-4) { lo = hi = mid; break; }
            if (md > 0) { lo = mid; loD = md; }
            else { hi = mid; hiD = md; }
          }
          hitT = lo + (hi - lo) * (loD / Math.max(loD - hiD, 1e-12));
        } else {
          hitT = t;
        }
        break;
      }
      prevT = t;
      prevD = d;
    }
  }

  if (hitT < 0) return null;
  const px = origin[0] + dir[0] * hitT;
  const py = origin[1] + dir[1] * hitT;
  const pz = origin[2] + dir[2] * hitT;
  let bestId = visible[0].id;
  let bestDist = Infinity;
  for (const s of visible) {
    const sd = Math.abs(evalShapeAt(s, px, py, pz));
    if (sd < bestDist) {
      bestDist = sd;
      bestId = s.id;
    }
  }
  return {
    hit: [px, py, pz],
    normal: evalSceneNormal(visible, px, py, pz, 0.005),
    shapeId: bestId,
    dist: hitT
  };
}

export function raycastShapesDirect(compiledShapes, origin, dir, maxDist = 25) {
  const visible = compiledShapes.filter(s => s.visible);
  if (visible.length === 0) return null;

  const composite = raycastScene(visible, origin, dir, maxDist);
  if (composite) return composite;

  let best = null;
  for (const s of visible) {
    if (s.op !== 'cut' && s.op !== 'intersect') continue;
    let t = 0.05;
    for (let step = 0; step < 48; step++) {
      const px = origin[0] + dir[0] * t;
      const py = origin[1] + dir[1] * t;
      const pz = origin[2] + dir[2] * t;
      const d = evalShapeAt(s, px, py, pz);
      if (d < 0.01) {
        if (!best || t < best.dist) {
          best = { hit: [px, py, pz], shapeId: s.id, dist: t };
        }
        break;
      }
      t += Math.max(0.02, d);
      if (t > maxDist) break;
    }
  }
  return best;
}

// Raycast EVERY visible, unlocked shape independently (both Solids AND buried Carves/Trims!)
// Sorted front-to-back so a deliberate second tap cycles effortlessly into buried inner cavities!
export function raycastAllShapes(compiledShapes, origin, dir, maxDist = 25) {
  const hits = [];
  for (const s of compiledShapes) {
    if (!s.visible || s.locked) continue;
    // Fast bounding-sphere reject
    const ocx = origin[0] - s.cx, ocy = origin[1] - s.cy, ocz = origin[2] - s.cz;
    const b = ocx * dir[0] + ocy * dir[1] + ocz * dir[2];
    const c = ocx * ocx + ocy * ocy + ocz * ocz - (s.br + 0.08) * (s.br + 0.08);
    const disc = b * b - c;
    if (disc < 0) continue;
    const sqrtD = Math.sqrt(disc);
    const tStart = Math.max(0.02, -b - sqrtD - 0.02);
    const tEnd = Math.min(maxDist, -b + sqrtD + 0.04);
    if (tEnd < tStart) continue;

    let t = tStart;
    for (let step = 0; step < 52; step++) {
      const px = origin[0] + dir[0] * t;
      const py = origin[1] + dir[1] * t;
      const pz = origin[2] + dir[2] * t;
      const d = evalShapeAt(s, px, py, pz);
      if (d < 0.008) {
        hits.push({ hit: [px, py, pz], shapeId: s.id, dist: t });
        break;
      }
      t += Math.max(0.014, d * 0.9);
      if (t > tEnd) break;
    }
  }
  hits.sort((a, b) => a.dist - b.dist);
  return hits;
}
