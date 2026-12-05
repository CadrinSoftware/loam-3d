// Blocky Polygon / Quad-Cage Modeling Engine for LOAM 3D (Zero DOM Dependencies — Browser, Workers & Node)
// Implements Blender-style Edit Mode topology operations with 100% watertight 2-manifold CCW outward winding:
//  - Starter cages: Box (Cube), Cylinder, Quad-Sphere, Cone, Grid Slab + auto-convert from SDF primitives
//  - Selection modes: Face, Edge (with double-tap Edge Loop), Vertex + local Mirror X symmetry matching
//  - Core operations: Extrude (single & multi-face islands), Inset, Bevel (1 edge / face rim / all edges),
//    Loop Cut (full quad ring split), Bridge Two Faces, Merge Vertices, Delete Faces, Move/Scale/Rotate elements
//  - Fast ray-face picking, screen-space edge/vertex hit testing & exact flat/smooth triangulation

import { clamp, eulerToMat3 } from './math.js';

export function edgeKey(a, b) {
  return a < b ? `${a}_${b}` : `${b}_${a}`;
}

export function clonePolyMesh(mesh) {
  if (!mesh) return createBoxPolyMesh();
  return {
    verts: (mesh.verts || []).map(v => [Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0]),
    faces: (mesh.faces || []).map(f => f.map(i => i | 0)),
    subdiv: clamp(Math.round(mesh.subdiv || 0), 0, 3)
  };
}

// ---------- Clean Watertight Starter Quad Cages ----------
export function createBoxPolyMesh(hx = 0.5, hy = 0.5, hz = 0.5) {
  return {
    verts: [
      [-hx, -hy, -hz], // 0
      [ hx, -hy, -hz], // 1
      [ hx,  hy, -hz], // 2
      [-hx,  hy, -hz], // 3
      [-hx, -hy,  hz], // 4
      [ hx, -hy,  hz], // 5
      [ hx,  hy,  hz], // 6
      [-hx,  hy,  hz]  // 7
    ],
    faces: [
      [4, 5, 6, 7], // +Z front
      [1, 0, 3, 2], // -Z back
      [5, 1, 2, 6], // +X right
      [0, 4, 7, 3], // -X left
      [7, 6, 2, 3], // +Y top
      [0, 1, 5, 4]  // -Y bottom
    ],
    subdiv: 0
  };
}

export function createCylinderPolyMesh(rx = 0.46, hy = 0.5, rz = rx, segs = 12) {
  const n = clamp(Math.round(segs), 5, 24);
  const verts = [];
  const faces = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    verts.push([c * rx, -hy, s * rz]); // bottom ring: 0..n-1
  }
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    verts.push([c * rx, hy, s * rz]); // top ring: n..2n-1
  }
  // Side quads (CCW viewed from outside: as angle increases from +X toward +Z, outward is +R,
  // so bottom(i+1) -> bottom(i) -> top(i) -> top(i+1) has outward normal!)
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    faces.push([j, i, n + i, n + j]);
  }
  // Top cap (+Y outward: decreasing angle around Y is CCW viewed from +Y)
  const top = [];
  const bot = [];
  for (let i = n - 1; i >= 0; i--) top.push(n + i);
  for (let i = 0; i < n; i++) bot.push(i);
  faces.push(top);
  faces.push(bot);
  return { verts, faces, subdiv: 0 };
}

export function createConePolyMesh(rBot = 0.48, rTop = 0.08, hy = 0.5, segs = 12) {
  const n = clamp(Math.round(segs), 5, 24);
  const rt = Math.max(0.03, rTop);
  const verts = [];
  const faces = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    verts.push([Math.cos(a) * rBot, -hy, Math.sin(a) * rBot]);
  }
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    verts.push([Math.cos(a) * rt, hy, Math.sin(a) * rt]);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    faces.push([j, i, n + i, n + j]);
  }
  const top = [], bot = [];
  for (let i = n - 1; i >= 0; i--) top.push(n + i);
  for (let i = 0; i < n; i++) bot.push(i);
  faces.push(top);
  faces.push(bot);
  return { verts, faces, subdiv: 0 };
}

// All-quad sphere (spherified subdivided cube: 26 verts, 24 quads, zero pinched poles!)
export function createQuadSpherePolyMesh(rx = 0.5, ry = rx, rz = rx) {
  const base = createBoxPolyMesh(1, 1, 1);
  // 1 simple quad-split of the cube, then normalize onto ellipsoid (rx, ry, rz)
  const verts = base.verts.map(v => [...v]);
  const edgeMid = new Map();
  const getMid = (a, b) => {
    const k = edgeKey(a, b);
    if (edgeMid.has(k)) return edgeMid.get(k);
    const va = verts[a], vb = verts[b];
    const idx = verts.length;
    verts.push([(va[0] + vb[0]) * 0.5, (va[1] + vb[1]) * 0.5, (va[2] + vb[2]) * 0.5]);
    edgeMid.set(k, idx);
    return idx;
  };
  const faces = [];
  for (const f of base.faces) {
    const [a, b, c, d] = f;
    const ab = getMid(a, b), bc = getMid(b, c), cd = getMid(c, d), da = getMid(d, a);
    const fc = verts.length;
    verts.push([
      (verts[a][0] + verts[b][0] + verts[c][0] + verts[d][0]) * 0.25,
      (verts[a][1] + verts[b][1] + verts[c][1] + verts[d][1]) * 0.25,
      (verts[a][2] + verts[b][2] + verts[c][2] + verts[d][2]) * 0.25
    ]);
    faces.push([a, ab, fc, da], [ab, b, bc, fc], [fc, bc, c, cd], [da, fc, cd, d]);
  }
  for (const v of verts) {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    v[0] = (v[0] / l) * rx;
    v[1] = (v[1] / l) * ry;
    v[2] = (v[2] / l) * rz;
  }
  return { verts, faces, subdiv: 0 };
}

// Convert any analytical LOAM primitive into a matching editable quad cage (so user can tap Blocky Edit on any part!)
export function convertShapeToPolyMesh(shape) {
  if (!shape) return createBoxPolyMesh();
  if (shape.type === 'mesh' && shape.mesh) return clonePolyMesh(shape.mesh);
  const sx = Math.max(0.05, Math.abs(shape.scale?.[0] ?? 0.5));
  const sy = Math.max(0.05, Math.abs(shape.scale?.[1] ?? 0.5));
  const sz = Math.max(0.05, Math.abs(shape.scale?.[2] ?? 0.5));
  if (shape.type === 'cylinder' || shape.type === 'capsule') {
    return createCylinderPolyMesh(sx, sy, sz, 12);
  }
  if (shape.type === 'cone') {
    const topR = clamp(shape.round ?? 0.15, 0.04, 0.9) * sx;
    return createConePolyMesh(sx, topR, sy, 12);
  }
  if (shape.type === 'sphere') {
    const m = createQuadSpherePolyMesh(sx, sy, sz);
    m.subdiv = 1;
    return m;
  }
  return createBoxPolyMesh(sx, sy, sz);
}

// ---------- Geometry, Bounds & Topology Helpers ----------
export function computePolyBounds(mesh) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  const verts = mesh?.verts || [];
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
    if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
    if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
  }
  if (!Number.isFinite(minX)) {
    minX = -0.5; minY = -0.5; minZ = -0.5;
    maxX = 0.5; maxY = 0.5; maxZ = 0.5;
  }
  const size = [maxX - minX, maxY - minY, maxZ - minZ];
  const half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
  const center = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  return {
    minX, minY, minZ, maxX, maxY, maxZ,
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center,
    half,
    size
  };
}

export function computeFaceCenter(mesh, faceIdx) {
  const f = mesh.faces[faceIdx];
  if (!f || f.length === 0) return [0, 0, 0];
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < f.length; i++) {
    const v = mesh.verts[f[i]];
    cx += v[0]; cy += v[1]; cz += v[2];
  }
  const inv = 1 / f.length;
  return [cx * inv, cy * inv, cz * inv];
}

// Newell's method computes exact outward normal even for slightly non-planar quads & n-gons
export function computeFaceNormal(mesh, faceIdx) {
  const f = mesh.faces[faceIdx];
  if (!f || f.length < 3) return [0, 1, 0];
  let nx = 0, ny = 0, nz = 0;
  const n = f.length;
  for (let i = 0; i < n; i++) {
    const a = mesh.verts[f[i]];
    const b = mesh.verts[f[(i + 1) % n]];
    nx += (a[1] - b[1]) * (a[2] + b[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1]);
  }
  const len = Math.hypot(nx, ny, nz) || 1;
  return [nx / len, ny / len, nz / len];
}

// Build deterministic undirected edge list with adjacent face references
export function buildEdgeList(mesh) {
  const map = new Map();
  const edges = [];
  for (let fi = 0; fi < mesh.faces.length; fi++) {
    const f = mesh.faces[fi];
    const n = f.length;
    for (let i = 0; i < n; i++) {
      const a = f[i], b = f[(i + 1) % n];
      const k = edgeKey(a, b);
      let e = map.get(k);
      if (!e) {
        e = { id: edges.length, key: k, a: Math.min(a, b), b: Math.max(a, b), faces: [] };
        map.set(k, e);
        edges.push(e);
      }
      e.faces.push(fi);
    }
  }
  return { edges, edgeMap: map };
}

// Walk opposite edges across quads to find a full Edge Ring (for Loop Cut!)
export function findEdgeRing(mesh, seedEdgeIdx) {
  const { edges, edgeMap } = buildEdgeList(mesh);
  const seed = edges[seedEdgeIdx];
  if (!seed) return { edgeIndices: [], quadFaces: [] };

  const visitedEdges = new Set([seed.id]);
  const orderedEdges = [seed.id];
  const quadFaces = [];
  const visitedFaces = new Set();

  const walk = (startEdge, startFace, append) => {
    let curEdge = startEdge;
    let curFace = startFace;
    while (curFace != null && !visitedFaces.has(curFace)) {
      const f = mesh.faces[curFace];
      if (!f || f.length !== 4) break;
      visitedFaces.add(curFace);
      if (append) quadFaces.push(curFace);
      else quadFaces.unshift(curFace);

      // Find index of curEdge in quad f, then take the opposite edge (idx + 2) % 4
      let ePos = -1;
      for (let i = 0; i < 4; i++) {
        if (edgeKey(f[i], f[(i + 1) & 3]) === curEdge.key) { ePos = i; break; }
      }
      if (ePos < 0) break;
      const oppIdx = (ePos + 2) & 3;
      const oppEdge = edgeMap.get(edgeKey(f[oppIdx], f[(oppIdx + 1) & 3]));
      if (!oppEdge) break;
      if (!visitedEdges.has(oppEdge.id)) {
        visitedEdges.add(oppEdge.id);
        if (append) orderedEdges.push(oppEdge.id);
        else orderedEdges.unshift(oppEdge.id);
        curEdge = oppEdge;
        curFace = oppEdge.faces.find(fi => fi !== curFace) ?? null;
      } else {
        break;
      }
    }
  };

  if (seed.faces[0] != null) walk(seed, seed.faces[0], true);
  if (seed.faces[1] != null) walk(seed, seed.faces[1], false);
  return { edgeIndices: orderedEdges, quadFaces };
}

// Walk across valence-4 vertices to find a full Edge Loop (Blender Alt+Click / double-tap edge!)
export function findEdgeLoop(mesh, seedEdgeIdx) {
  const { edges, edgeMap } = buildEdgeList(mesh);
  const seed = edges[seedEdgeIdx];
  if (!seed) return [];

  // Map vertex -> incident edges
  const vEdges = Array.from({ length: mesh.verts.length }, () => []);
  for (const e of edges) {
    vEdges[e.a].push(e);
    vEdges[e.b].push(e);
  }

  const loop = new Set([seed.id]);
  const walkDir = (startEdge, tipVert) => {
    let curEdge = startEdge;
    let curV = tipVert;
    for (let guard = 0; guard < edges.length; guard++) {
      const inc = vEdges[curV];
      if (!inc || inc.length !== 4) break; // Classic quad-topology loop stops cleanly at poles/corners
      // Opposite edge at valence-4 vertex shares NO faces with curEdge!
      const sharedFaces = new Set(curEdge.faces);
      const opp = inc.find(e => e.id !== curEdge.id && !e.faces.some(fi => sharedFaces.has(fi)));
      if (!opp || loop.has(opp.id)) break;
      loop.add(opp.id);
      curV = opp.a === curV ? opp.b : opp.a;
      curEdge = opp;
    }
  };

  walkDir(seed, seed.a);
  walkDir(seed, seed.b);
  return [...loop];
}

// Collect unique vertex indices, centroid & average outward normal for any Face / Edge / Vert selection
export function getSelectionInfo(mesh, selMode, selIndices) {
  const vertSet = new Set();
  let nx = 0, ny = 0, nz = 0;
  let nCount = 0;

  if (selMode === 'face') {
    for (const fi of selIndices) {
      const f = mesh.faces[fi];
      if (!f) continue;
      for (const vi of f) vertSet.add(vi);
      const fn = computeFaceNormal(mesh, fi);
      nx += fn[0]; ny += fn[1]; nz += fn[2];
      nCount++;
    }
  } else if (selMode === 'edge') {
    const { edges } = buildEdgeList(mesh);
    for (const ei of selIndices) {
      const e = edges[ei];
      if (!e) continue;
      vertSet.add(e.a);
      vertSet.add(e.b);
      for (const fi of e.faces) {
        const fn = computeFaceNormal(mesh, fi);
        nx += fn[0]; ny += fn[1]; nz += fn[2];
        nCount++;
      }
    }
  } else {
    // Vertex mode
    for (const vi of selIndices) {
      if (vi >= 0 && vi < mesh.verts.length) vertSet.add(vi);
    }
    for (let fi = 0; fi < mesh.faces.length; fi++) {
      const f = mesh.faces[fi];
      if (f.some(vi => vertSet.has(vi))) {
        const fn = computeFaceNormal(mesh, fi);
        nx += fn[0]; ny += fn[1]; nz += fn[2];
        nCount++;
      }
    }
  }

  const vertIndices = [...vertSet];
  if (vertIndices.length === 0) return { vertIndices: [], center: [0, 0, 0], normal: [0, 1, 0] };

  let cx = 0, cy = 0, cz = 0;
  for (const vi of vertIndices) {
    const v = mesh.verts[vi];
    cx += v[0]; cy += v[1]; cz += v[2];
  }
  const inv = 1 / vertIndices.length;
  const nl = Math.hypot(nx, ny, nz);
  return {
    vertIndices,
    center: [cx * inv, cy * inv, cz * inv],
    normal: nl > 1e-5 ? [nx / nl, ny / nl, nz / nl] : [0, 1, 0]
  };
}

// Find Mirror X counterparts for symmetry editing across local X = 0
export function expandSelectionMirrorX(mesh, selMode, selIndices, tol = 0.025) {
  const out = new Set(selIndices);
  const matchPt = (p, q) => Math.hypot(p[0] + q[0], p[1] - q[1], p[2] - q[2]) <= tol;

  if (selMode === 'vert') {
    for (const vi of selIndices) {
      const v = mesh.verts[vi];
      if (!v || Math.abs(v[0]) < tol * 0.5) continue;
      for (let j = 0; j < mesh.verts.length; j++) {
        if (matchPt(v, mesh.verts[j])) { out.add(j); break; }
      }
    }
  } else if (selMode === 'face') {
    const centers = mesh.faces.map((_, i) => computeFaceCenter(mesh, i));
    for (const fi of selIndices) {
      const c = centers[fi];
      if (!c || Math.abs(c[0]) < tol * 0.5) continue;
      for (let j = 0; j < centers.length; j++) {
        if (j !== fi && matchPt(c, centers[j])) { out.add(j); break; }
      }
    }
  } else if (selMode === 'edge') {
    const { edges } = buildEdgeList(mesh);
    const mids = edges.map(e => {
      const a = mesh.verts[e.a], b = mesh.verts[e.b];
      return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
    });
    for (const ei of selIndices) {
      const c = mids[ei];
      if (!c || Math.abs(c[0]) < tol * 0.5) continue;
      for (let j = 0; j < mids.length; j++) {
        if (j !== ei && matchPt(c, mids[j])) { out.add(j); break; }
      }
    }
  }
  return [...out];
}

// Remove unreferenced orphan vertices and remap face indices cleanly
export function pruneOrphanVerts(mesh) {
  const used = new Int32Array(mesh.verts.length).fill(-1);
  const nextVerts = [];
  for (const f of mesh.faces) {
    for (let i = 0; i < f.length; i++) {
      const old = f[i];
      if (used[old] < 0) {
        used[old] = nextVerts.length;
        nextVerts.push(mesh.verts[old]);
      }
      f[i] = used[old];
    }
  }
  mesh.verts = nextVerts;
  return used;
}

// ---------- Core Blender Edit Operations (100% Watertight 2-Manifold!) ----------

// 1. EXTRUDE FACES: supports single face OR multi-face connected/disconnected islands with zero internal walls!
export function extrudeFaces(mesh, faceIndices, dist = 0.0) {
  const selSet = new Set(faceIndices.filter(fi => fi >= 0 && fi < mesh.faces.length));
  if (selSet.size === 0) return null;

  // Compute average outward normal across selected faces
  let nx = 0, ny = 0, nz = 0;
  for (const fi of selSet) {
    const fn = computeFaceNormal(mesh, fi);
    nx += fn[0]; ny += fn[1]; nz += fn[2];
  }
  const nl = Math.hypot(nx, ny, nz) || 1;
  const avgNorm = [nx / nl, ny / nl, nz / nl];

  // Collect all directed half-edges inside selected faces
  const dirHalfEdges = new Set();
  const selVerts = new Set();
  for (const fi of selSet) {
    const f = mesh.faces[fi];
    for (let i = 0; i < f.length; i++) {
      const u = f[i], v = f[(i + 1) % f.length];
      dirHalfEdges.add(`${u}>${v}`);
      selVerts.add(u);
    }
  }

  // Boundary half-edges are those whose reverse (v>u) is NOT in selSet!
  const boundary = [];
  for (const fi of selSet) {
    const f = mesh.faces[fi];
    for (let i = 0; i < f.length; i++) {
      const u = f[i], v = f[(i + 1) % f.length];
      if (!dirHalfEdges.has(`${v}>${u}`)) {
        boundary.push([u, v]);
      }
    }
  }

  // Duplicate every vertex used by the selected faces
  const dupMap = new Map();
  const movedVerts = [];
  for (const vi of selVerts) {
    const orig = mesh.verts[vi];
    const newIdx = mesh.verts.length;
    mesh.verts.push([
      orig[0] + avgNorm[0] * dist,
      orig[1] + avgNorm[1] * dist,
      orig[2] + avgNorm[2] * dist
    ]);
    dupMap.set(vi, newIdx);
    movedVerts.push(newIdx);
  }

  // Remap selected cap faces to use new vertices
  for (const fi of selSet) {
    const f = mesh.faces[fi];
    for (let i = 0; i < f.length; i++) {
      f[i] = dupMap.get(f[i]);
    }
  }

  // Stitch clean outward CCW side-wall quads around every boundary half-edge
  for (const [u, v] of boundary) {
    mesh.faces.push([u, v, dupMap.get(v), dupMap.get(u)]);
  }

  const remap = pruneOrphanVerts(mesh);
  const remappedMoved = movedVerts.map(i => remap[i]).filter(i => i >= 0);
  return {
    faceIndices: [...selSet],
    newFaceIndices: [...selSet],
    movedVertIndices: remappedMoved,
    normal: avgNorm
  };
}

// 2. INSET FACES: zero-distance extrude + pull cap verts cleanly inward toward region centroid (100% manifold!)
export function insetFaces(mesh, faceIndices, amount = 0.22) {
  const amt = clamp(amount, 0.02, 0.88);
  const ext = extrudeFaces(mesh, faceIndices, 0.0);
  if (!ext) return null;

  let cx = 0, cy = 0, cz = 0;
  for (const vi of ext.movedVertIndices) {
    const v = mesh.verts[vi];
    cx += v[0]; cy += v[1]; cz += v[2];
  }
  const inv = 1 / Math.max(1, ext.movedVertIndices.length);
  cx *= inv; cy *= inv; cz *= inv;

  for (const vi of ext.movedVertIndices) {
    const v = mesh.verts[vi];
    v[0] = v[0] + (cx - v[0]) * amt;
    v[1] = v[1] + (cy - v[1]) * amt;
    v[2] = v[2] + (cz - v[2]) * amt;
  }
  return {
    faceIndices: ext.faceIndices,
    newFaceIndices: ext.faceIndices,
    movedVertIndices: ext.movedVertIndices,
    center: [cx, cy, cz],
    normal: ext.normal
  };
}

// 3. LOOP CUT: splits an entire quad edge ring cleanly in half, returning the new edge loop!
export function loopCutEdgeRing(mesh, seedEdgeIdx, frac = 0.5) {
  const t = clamp(frac, 0.08, 0.92);
  const { edges } = buildEdgeList(mesh);
  const ring = findEdgeRing(mesh, seedEdgeIdx);
  if (ring.edgeIndices.length === 0 || ring.quadFaces.length === 0) return null;

  // Create one split vertex on every edge in the ring
  const splitVertByEdgeKey = new Map();
  const newVertIndices = [];
  for (const ei of ring.edgeIndices) {
    const e = edges[ei];
    const va = mesh.verts[e.a], vb = mesh.verts[e.b];
    const vi = mesh.verts.length;
    mesh.verts.push([
      va[0] + (vb[0] - va[0]) * t,
      va[1] + (vb[1] - va[1]) * t,
      va[2] + (vb[2] - va[2]) * t
    ]);
    splitVertByEdgeKey.set(e.key, vi);
    newVertIndices.push(vi);
  }

  // Split every traversed quad into 2 clean quads preserving CCW winding
  const newEdgeKeys = [];
  for (const fi of ring.quadFaces) {
    const f = mesh.faces[fi];
    if (!f || f.length !== 4) continue;
    // Find the first edge of quad f that lies in the ring
    let e0 = -1;
    for (let i = 0; i < 4; i++) {
      if (splitVertByEdgeKey.has(edgeKey(f[i], f[(i + 1) & 3]))) { e0 = i; break; }
    }
    if (e0 < 0) continue;
    const v0 = f[e0];
    const v1 = f[(e0 + 1) & 3];
    const v2 = f[(e0 + 2) & 3];
    const v3 = f[(e0 + 3) & 3];
    const m01 = splitVertByEdgeKey.get(edgeKey(v0, v1));
    const m23 = splitVertByEdgeKey.get(edgeKey(v2, v3));
    if (m01 == null || m23 == null) continue;

    // Replace original quad with half A, push half B
    mesh.faces[fi] = [v0, m01, m23, v3];
    mesh.faces.push([m01, v1, v2, m23]);
    newEdgeKeys.push(edgeKey(m01, m23));
  }

  const rebuilt = buildEdgeList(mesh);
  const newEdgeIndices = [];
  for (const k of newEdgeKeys) {
    const e = rebuilt.edgeMap.get(k);
    if (e) newEdgeIndices.push(e.id);
  }
  return { newEdgeIndices, loopEdgeIds: newEdgeIndices, newVertIndices };
}

// 4. BEVEL EDGES (and Face Rims!): cyclic-group vertex splitting guaranteeing 100% watertight 2-manifold geometry!
// Works cleanly on a single edge, a face border loop (e.g. top of a cube), OR all 12 edges of a cube!
export function bevelEdges(mesh, edgeIndices, width = 0.14) {
  const { edges, edgeMap } = buildEdgeList(mesh);
  const bevelKeys = new Set();
  for (const ei of edgeIndices) {
    const e = edges[ei];
    if (e && e.faces.length === 2) bevelKeys.add(e.key);
  }
  if (bevelKeys.size === 0) return null;

  const w = clamp(width, 0.015, 0.42);
  const origVerts = mesh.verts.map(v => [...v]);
  const origFaces = mesh.faces.map(f => [...f]);
  const numV = origVerts.length;

  // Build vertex -> cyclic CCW ordered faces & half-edges around each vertex!
  // For each face f containing vertex v: f has incoming edge (prev -> v) and outgoing edge (v -> next).
  const vFaceCorners = Array.from({ length: numV }, () => []);
  for (let fi = 0; fi < origFaces.length; fi++) {
    const f = origFaces[fi];
    const n = f.length;
    for (let i = 0; i < n; i++) {
      const v = f[i];
      const prev = f[(i - 1 + n) % n];
      const next = f[(i + 1) % n];
      vFaceCorners[v].push({ fi, prev, next });
    }
  }

  // Order incident faces around each vertex v in cyclic order:
  // Face A's outgoing edge (v -> nextA) matches Face B's incoming edge (prevB -> v), i.e., nextA === prevB!
  // Walking nextA -> prevB walks CLOCKWISE viewed from outside; reversing gives CCW order around outward normal!
  const cornerVertMap = new Map(); // `${v}:${fi}` -> newVertIdx
  const nextVerts = [];
  const cornerCaps = []; // New n-gon faces created at vertices where >= 3 beveled edges meet

  for (let v = 0; v < numV; v++) {
    const corners = vFaceCorners[v];
    if (corners.length === 0) continue;

    // Order into a single closed cycle around v
    const ordered = [corners[0]];
    const used = new Set([0]);
    while (ordered.length < corners.length) {
      const cur = ordered[ordered.length - 1];
      const nextIdx = corners.findIndex((c, idx) => !used.has(idx) && c.prev === cur.next);
      if (nextIdx < 0) break;
      used.add(nextIdx);
      ordered.push(corners[nextIdx]);
    }
    // Note: ordered[i] and ordered[(i+1)%k] share the undirected edge (v, ordered[i].next)!
    const k = ordered.length;
    const isEdgeBeveled = ordered.map(c => bevelKeys.has(edgeKey(v, c.next)));
    const bevelCount = isEdgeBeveled.reduce((acc, b) => acc + (b ? 1 : 0), 0);

    if (bevelCount === 0) {
      // Untouched vertex
      const nv = nextVerts.length;
      nextVerts.push([...origVerts[v]]);
      for (const c of ordered) cornerVertMap.set(`${v}:${c.fi}`, nv);
      continue;
    }

    const pV = origVerts[v];
    const slideAlong = (otherIdx, frac) => {
      const pO = origVerts[otherIdx];
      const dx = pO[0] - pV[0], dy = pO[1] - pV[1], dz = pO[2] - pV[2];
      const len = Math.hypot(dx, dy, dz) || 1;
      const step = Math.min(len * 0.42, w * frac);
      return [pV[0] + (dx / len) * step, pV[1] + (dy / len) * step, pV[2] + (dz / len) * step];
    };

    if (bevelCount === 1) {
      // Single beveled edge meeting v: split into 2 verts slid cleanly along the two faces flanking the beveled edge!
      // Rotate so index 0 is right AFTER the single beveled edge (ordered[k-1].next is the beveled edge)
      const bPos = isEdgeBeveled.indexOf(true);
      const rot = [];
      for (let i = 0; i < k; i++) rot.push(ordered[(bPos + 1 + i) % k]);
      // rot[0] is on one side of the beveled edge (its prev is the beveled edge neighbor);
      // rot[k-1] is on the other side of the beveled edge (its next is the beveled edge neighbor).
      // Split into 2 corners: one at rot[0] slid along rot[0].next, one at rot[k-1] slid along rot[k-1].prev!
      // Intermediate faces rot[1..k-2] span BOTH new vertices so zero T-junctions occur!
      const pA = slideAlong(rot[0].next, 1.0);
      const pB = slideAlong(rot[k - 1].prev, 1.0);
      const vA = nextVerts.length; nextVerts.push(pA);
      const vB = nextVerts.length; nextVerts.push(pB);
      cornerVertMap.set(`${v}:${rot[0].fi}`, vA);
      cornerVertMap.set(`${v}:${rot[k - 1].fi}`, vB);
      // For any intermediate face between rot[0] and rot[k-1], store pair [vA, vB] so we splice both into that face!
      for (let i = 1; i < k - 1; i++) {
        cornerVertMap.set(`${v}:${rot[i].fi}`, [vA, vB]);
      }
      continue;
    }

    // bevelCount >= 2: partition the cycle cleanly into `bevelCount` groups separated by beveled edges!
    const firstB = isEdgeBeveled.indexOf(true);
    const rot = [];
    const rotB = [];
    for (let i = 0; i < k; i++) {
      const idx = (firstB + 1 + i) % k;
      rot.push(ordered[idx]);
      rotB.push(isEdgeBeveled[idx]);
    }

    const groups = [];
    let curGroup = [];
    for (let i = 0; i < k; i++) {
      curGroup.push(rot[i]);
      if (rotB[i]) {
        groups.push(curGroup);
        curGroup = [];
      }
    }
    if (curGroup.length > 0) groups.push(curGroup);

    const groupVerts = [];
    for (const grp of groups) {
      let px = pV[0], py = pV[1], pz = pV[2];
      if (grp.length === 1) {
        // Single face bounded by TWO beveled edges (e.g. corner of top face on a cube!)
        // Offset along BOTH face edges inward cleanly!
        const c = grp[0];
        const s1 = slideAlong(c.prev, 1.0);
        const s2 = slideAlong(c.next, 1.0);
        px = pV[0] + (s1[0] - pV[0]) + (s2[0] - pV[0]);
        py = pV[1] + (s1[1] - pV[1]) + (s2[1] - pV[1]);
        pz = pV[2] + (s1[2] - pV[2]) + (s2[2] - pV[2]);
      } else {
        // 2+ faces sharing an un-beveled edge inside the group (e.g. vertical edge below a beveled cube rim!)
        // Slide smoothly along the average of internal un-beveled edges!
        let sx = 0, sy = 0, sz = 0;
        const internalCount = grp.length - 1;
        for (let i = 0; i < internalCount; i++) {
          const s = slideAlong(grp[i].next, 1.0);
          sx += s[0]; sy += s[1]; sz += s[2];
        }
        px = sx / internalCount;
        py = sy / internalCount;
        pz = sz / internalCount;
      }
      const nv = nextVerts.length;
      nextVerts.push([px, py, pz]);
      groupVerts.push(nv);
      for (const c of grp) cornerVertMap.set(`${v}:${c.fi}`, nv);
    }

    // If >= 3 beveled edges met at v, emit a crisp corner cap polygon in CCW outward order!
    // Remember: `rot` walked CW around outward normal, so reversing `groupVerts` is strictly CCW outward!
    if (groupVerts.length >= 3) {
      cornerCaps.push([...groupVerts].reverse());
    }
  }

  // Rebuild all original faces with their new split corners
  const nextFaces = [];
  for (let fi = 0; fi < origFaces.length; fi++) {
    const f = origFaces[fi];
    const nf = [];
    for (let i = 0; i < f.length; i++) {
      const entry = cornerVertMap.get(`${f[i]}:${fi}`);
      if (Array.isArray(entry)) {
        // Single-edge bevel splice: preserves CCW order across intermediate face
        nf.push(entry[0], entry[1]);
      } else {
        nf.push(entry);
      }
    }
    if (nf.length >= 3) nextFaces.push(nf);
  }

  // Helper to fetch the single corner vertex of (v, fi)
  const getCorner = (v, fi) => {
    const e = cornerVertMap.get(`${v}:${fi}`);
    return Array.isArray(e) ? e[0] : e;
  };

  // Emit crisp bevel quads along every beveled edge!
  const newBevelFaceIndices = [];
  for (const key of bevelKeys) {
    const e = edgeMap.get(key);
    if (!e || e.faces.length !== 2) continue;
    const fA = e.faces[0], fB = e.faces[1];
    // Find directed orientation (u -> v) inside face fA
    const faVerts = origFaces[fA];
    let u = e.a, v = e.b;
    for (let i = 0; i < faVerts.length; i++) {
      if (faVerts[i] === e.a && faVerts[(i + 1) % faVerts.length] === e.b) { u = e.a; v = e.b; break; }
      if (faVerts[i] === e.b && faVerts[(i + 1) % faVerts.length] === e.a) { u = e.b; v = e.a; break; }
    }
    // Inside fA the edge runs u -> v, inside fB it runs v -> u.
    // Outward bevel quad runs [corner(u, fA), corner(u, fB), corner(v, fB), corner(v, fA)]!
    // Check: fA has u->v; bevel quad has v_fA -> u_fA (exact opposite half-edge!),
    // fB has v->u; bevel quad has u_fB -> v_fB (exact opposite half-edge!) => 100% consistent CCW manifold!
    const q = [getCorner(u, fA), getCorner(u, fB), getCorner(v, fB), getCorner(v, fA)];
    newBevelFaceIndices.push(nextFaces.length);
    nextFaces.push(q);
  }

  for (const cap of cornerCaps) {
    newBevelFaceIndices.push(nextFaces.length);
    nextFaces.push(cap);
  }

  mesh.verts = nextVerts;
  mesh.faces = nextFaces;
  pruneOrphanVerts(mesh);
  return { bevelFaceIndices: newBevelFaceIndices };
}

export function bevelFaces(mesh, faceIndices, width = 0.12) {
  const selSet = new Set(faceIndices);
  const { edgeMap } = buildEdgeList(mesh);
  const dir = new Set();
  for (const fi of selSet) {
    const f = mesh.faces[fi];
    if (!f) continue;
    for (let i = 0; i < f.length; i++) dir.add(`${f[i]}>${f[(i + 1) % f.length]}`);
  }
  const borderEdgeIds = [];
  for (const fi of selSet) {
    const f = mesh.faces[fi];
    if (!f) continue;
    for (let i = 0; i < f.length; i++) {
      const u = f[i], v = f[(i + 1) % f.length];
      if (!dir.has(`${v}>${u}`)) {
        const e = edgeMap.get(edgeKey(u, v));
        if (e) borderEdgeIds.push(e.id);
      }
    }
  }
  return bevelEdges(mesh, borderEdgeIds, width);
}

// 5. BRIDGE TWO FACES: removes two opposing faces of equal vertex count & stitches clean quad walls between them!
export function bridgeTwoFaces(mesh, faceAIdx, faceBIdx) {
  if (faceAIdx === faceBIdx) return null;
  const fA = mesh.faces[faceAIdx], fB = mesh.faces[faceBIdx];
  if (!fA || !fB || fA.length !== fB.length || fA.length < 3) return null;
  const k = fA.length;

  // Match loopB reversed (so opposing outward normals face each other) with minimum total edge length (zero twist!)
  const revB = [...fB].reverse();
  let bestShift = 0, bestCost = Infinity;
  for (let shift = 0; shift < k; shift++) {
    let cost = 0;
    for (let i = 0; i < k; i++) {
      const pa = mesh.verts[fA[i]];
      const pb = mesh.verts[revB[(i + shift) % k]];
      cost += Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    }
    if (cost < bestCost) { bestCost = cost; bestShift = shift; }
  }

  const loopA = [...fA];
  const loopB = [];
  for (let i = 0; i < k; i++) loopB.push(revB[(i + bestShift) % k]);

  // Remove the two end faces (higher index first)
  const hi = Math.max(faceAIdx, faceBIdx), lo = Math.min(faceAIdx, faceBIdx);
  mesh.faces.splice(hi, 1);
  mesh.faces.splice(lo, 1);

  // Guard against duplicate coplanar bridge quads (e.g. bridging two facing walls that share an existing floor face!):
  // if a new bridge quad matches an existing face's exact vertex set, cancel both out so topology stays 100% 2-manifold!
  const faceSig = f => [...f].sort((x, y) => x - y).join(',');
  const existingBySig = new Map();
  for (let fi = 0; fi < mesh.faces.length; fi++) existingBySig.set(faceSig(mesh.faces[fi]), fi);
  const dropExisting = new Set();
  const pendingBridge = [];
  for (let i = 0; i < k; i++) {
    const j = (i + 1) % k;
    const quad = [loopA[i], loopA[j], loopB[j], loopB[i]];
    const sig = faceSig(quad);
    if (existingBySig.has(sig)) {
      dropExisting.add(existingBySig.get(sig));
    } else {
      pendingBridge.push(quad);
    }
  }
  if (dropExisting.size > 0) {
    mesh.faces = mesh.faces.filter((_, fi) => !dropExisting.has(fi));
  }

  const newFaces = [];
  for (const quad of pendingBridge) {
    newFaces.push(mesh.faces.length);
    mesh.faces.push(quad);
  }
  pruneOrphanVerts(mesh);
  return { bridgeFaceIndices: newFaces };
}

// 6. MERGE SELECTED VERTICES TO CENTER (collapses degenerate faces cleanly)
export function mergeVertsToCenter(mesh, vertIndices) {
  const unique = [...new Set(vertIndices)].filter(i => i >= 0 && i < mesh.verts.length);
  if (unique.length < 2) return null;
  let cx = 0, cy = 0, cz = 0;
  for (const vi of unique) {
    cx += mesh.verts[vi][0]; cy += mesh.verts[vi][1]; cz += mesh.verts[vi][2];
  }
  cx /= unique.length; cy /= unique.length; cz /= unique.length;

  const target = unique[0];
  mesh.verts[target] = [cx, cy, cz];
  const dropSet = new Set(unique.slice(1));

  const nextFaces = [];
  for (const f of mesh.faces) {
    const mapped = f.map(vi => (dropSet.has(vi) ? target : vi));
    // Collapse consecutive duplicate verts
    const clean = [];
    for (let i = 0; i < mapped.length; i++) {
      if (mapped[i] !== mapped[(i + 1) % mapped.length]) clean.push(mapped[i]);
    }
    if (clean.length >= 3 && new Set(clean).size >= 3) nextFaces.push(clean);
  }
  mesh.faces = nextFaces;
  const remap = pruneOrphanVerts(mesh);
  return { mergedVertIdx: remap[target] };
}

// 7. DELETE SELECTED FACES
export function deleteFaces(mesh, faceIndices) {
  const drop = new Set(faceIndices);
  if (drop.size === 0 || drop.size >= mesh.faces.length) return false;
  mesh.faces = mesh.faces.filter((_, i) => !drop.has(i));
  pruneOrphanVerts(mesh);
  return true;
}

// 8. BLENDER EDIT-MODE SUBDIVIDE (Flat topological quad/edge split — keeps cube crisp & editable, 100% 2-manifold!)
// - Whole mesh (no selection or all faces): splits every quad flat into 4 editable quads (Cube 6 -> 24 -> 96 faces!)
// - Partial face selection: splits selected faces into 2x2 flat quads & stitches adjacent faces cleanly (0 T-junctions!)
// - Edge/Vert selection: splits selected edges at midpoint & fans adjacent faces cleanly!
export function subdividePolyMesh(mesh, selMode = 'face', selIndices = []) {
  if (!mesh || !mesh.verts?.length || !mesh.faces?.length) return null;
  if (mesh.faces.length > 3600) return null; // Safety guard for mobile responsiveness

  const origVerts = mesh.verts;
  const origFaces = mesh.faces;
  const nF = origFaces.length;
  const selArr = [...(selIndices || [])];

  const splitEdgeVert = new Map(); // edgeKey -> new midpoint vert idx
  const fullFaceSet = new Set();
  const ensureMidpoint = (a, b) => {
    const k = edgeKey(a, b);
    if (splitEdgeVert.has(k)) return splitEdgeVert.get(k);
    const va = origVerts[a], vb = origVerts[b];
    const idx = origVerts.length;
    origVerts.push([
      (va[0] + vb[0]) * 0.5,
      (va[1] + vb[1]) * 0.5,
      (va[2] + vb[2]) * 0.5
    ]);
    splitEdgeVert.set(k, idx);
    return idx;
  };

  let wholeMesh = selArr.length === 0;
  if (!wholeMesh && selMode === 'face') {
    const valid = selArr.filter(fi => fi >= 0 && fi < nF);
    if (valid.length === 0 || valid.length >= nF) {
      wholeMesh = true;
    } else {
      for (const fi of valid) {
        fullFaceSet.add(fi);
        const f = origFaces[fi];
        for (let i = 0; i < f.length; i++) ensureMidpoint(f[i], f[(i + 1) % f.length]);
      }
    }
  } else if (!wholeMesh && selMode === 'edge') {
    const { edges } = buildEdgeList(mesh);
    const valid = selArr.filter(ei => ei >= 0 && ei < edges.length);
    if (valid.length === 0) {
      wholeMesh = true;
    } else {
      for (const ei of valid) ensureMidpoint(edges[ei].a, edges[ei].b);
    }
  } else if (!wholeMesh && selMode === 'vert') {
    const vSet = new Set(selArr.filter(vi => vi >= 0 && vi < origVerts.length));
    const { edges } = buildEdgeList(mesh);
    let splitAny = false;
    for (const e of edges) {
      if (vSet.has(e.a) && vSet.has(e.b)) {
        ensureMidpoint(e.a, e.b);
        splitAny = true;
      }
    }
    if (!splitAny) wholeMesh = true;
  }

  if (wholeMesh) {
    for (let fi = 0; fi < nF; fi++) {
      fullFaceSet.add(fi);
      const f = origFaces[fi];
      for (let i = 0; i < f.length; i++) ensureMidpoint(f[i], f[(i + 1) % f.length]);
    }
  }

  if (splitEdgeVert.size === 0) return null;

  const nextFaces = [];
  const newSelectedFaces = [];
  const newMidVerts = [...splitEdgeVert.values()];

  for (let fi = 0; fi < nF; fi++) {
    const f = origFaces[fi];
    const k = f.length;
    if (k < 3) continue;

    const mids = new Array(k);
    let splitCount = 0;
    for (let i = 0; i < k; i++) {
      const m = splitEdgeVert.get(edgeKey(f[i], f[(i + 1) % k]));
      mids[i] = m !== undefined ? m : -1;
      if (m !== undefined) splitCount++;
    }

    if (splitCount === 0) {
      nextFaces.push([...f]);
      continue;
    }

    // Full face split -> k strictly CCW flat quads!
    if (fullFaceSet.has(fi) || splitCount === k) {
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < k; i++) {
        const v = origVerts[f[i]];
        cx += v[0]; cy += v[1]; cz += v[2];
      }
      const cf = origVerts.length;
      origVerts.push([cx / k, cy / k, cz / k]);
      for (let i = 0; i < k; i++) {
        const vCur = f[i];
        const mNext = mids[i];
        const mPrev = mids[(i - 1 + k) % k];
        const qIdx = nextFaces.length;
        nextFaces.push([vCur, mNext, cf, mPrev]);
        if (!wholeMesh && fullFaceSet.has(fi)) newSelectedFaces.push(qIdx);
      }
      continue;
    }

    // Partial split on a quad (zero T-junctions, exact Blender Create-N-Gons clean sides!)
    if (k === 4) {
      if (splitCount === 1) {
        // Keep neighboring side as a clean flat 5-gon (ZERO diagonal triangle slashes across sides!)
        // Rotate so opposite corner v2 is f[0] (strictly non-collinear fan apex for triangulation!)
        const s0 = mids.findIndex(m => m >= 0);
        const v0 = f[s0], v1 = f[(s0 + 1) & 3], v2 = f[(s0 + 2) & 3], v3 = f[(s0 + 3) & 3];
        const m01 = mids[s0];
        nextFaces.push([v2, v3, v0, m01, v1]);
        continue;
      }
      if (splitCount === 2) {
        const s0 = mids.findIndex(m => m >= 0);
        const s1 = mids.findIndex((m, idx) => idx > s0 && m >= 0);
        if ((s1 - s0) === 2) {
          // Opposite edges split -> 2 clean quads!
          const v0 = f[s0], v1 = f[(s0 + 1) & 3], v2 = f[(s0 + 2) & 3], v3 = f[(s0 + 3) & 3];
          const m01 = mids[s0], m23 = mids[s1];
          nextFaces.push([v0, m01, m23, v3], [m01, v1, v2, m23]);
          continue;
        } else {
          // Adjacent edges split -> clean 6-gon rotated to opposite corner v3 (strictly non-collinear fan!)
          const base = (s0 === 0 && s1 === 3) ? 3 : s0;
          const v0 = f[base], v1 = f[(base + 1) & 3], v2 = f[(base + 2) & 3], v3 = f[(base + 3) & 3];
          const m01 = mids[base], m12 = mids[(base + 1) & 3];
          nextFaces.push([v3, v0, m01, v1, m12, v2]);
          continue;
        }
      }
      if (splitCount === 3) {
        // 3 edges split -> rotate so edge 3 (v3->v0) is the unsplit edge, start fan at middle midpoint m12!
        const u0 = mids.findIndex(m => m < 0);
        const base = (u0 + 1) & 3;
        const v0 = f[base], v1 = f[(base + 1) & 3], v2 = f[(base + 2) & 3], v3 = f[(base + 3) & 3];
        const m01 = mids[base], m12 = mids[(base + 1) & 3], m23 = mids[(base + 2) & 3];
        nextFaces.push([m12, v2, m23, v3, v0, m01, v1]);
        continue;
      }
    }

    // General polygon with partial edge splits -> clean single n-gon preserving boundary midpoints
    const ring = [];
    let bestApex = -1;
    for (let i = 0; i < k; i++) {
      const prevSplit = mids[(i - 1 + k) % k] >= 0;
      const nextSplit = mids[i] >= 0;
      if (bestApex < 0 && !prevSplit && !nextSplit) bestApex = ring.length;
      ring.push(f[i]);
      if (mids[i] >= 0) ring.push(mids[i]);
    }
    if (bestApex > 0) {
      nextFaces.push([...ring.slice(bestApex), ...ring.slice(0, bestApex)]);
    } else {
      nextFaces.push(ring);
    }
  }

  mesh.faces = nextFaces;
  return {
    wholeMesh,
    newFaceIndices: wholeMesh ? [] : newSelectedFaces,
    newVertIndices: newMidVerts
  };
}

// 9. DISSOLVE EDGES (Blender X -> Dissolve Edges: merges adjacent faces without punching a hole + cleans valence-2 verts!)
export function dissolveEdges(mesh, edgeIndices) {
  if (!mesh || !mesh.faces?.length) return null;
  const { edges } = buildEdgeList(mesh);
  const dissolveKeys = new Set();
  const dissolvedVertCandidates = new Set();
  for (const ei of edgeIndices) {
    const e = edges[ei];
    if (e && e.faces.length === 2) {
      dissolveKeys.add(e.key);
      dissolvedVertCandidates.add(e.a);
      dissolvedVertCandidates.add(e.b);
    }
  }
  if (dissolveKeys.size === 0) return null;

  // Group faces connected strictly across dissolved edges (e.g. dissolving a 4-edge loop cut forms 4 independent pairs!)
  const nF = mesh.faces.length;
  const adj = Array.from({ length: nF }, () => []);
  for (const e of edges) {
    if (dissolveKeys.has(e.key) && e.faces.length === 2) {
      adj[e.faces[0]].push(e.faces[1]);
      adj[e.faces[1]].push(e.faces[0]);
    }
  }

  const visited = new Uint8Array(nF);
  const nextFaces = [];
  let dissolvedCount = 0;

  for (let fi = 0; fi < nF; fi++) {
    if (visited[fi]) continue;
    if (adj[fi].length === 0) {
      visited[fi] = 1;
      nextFaces.push([...mesh.faces[fi]]);
      continue;
    }

    // BFS connected component of faces to merge into 1 outer CCW boundary polygon
    const comp = [];
    const queue = [fi];
    visited[fi] = 1;
    while (queue.length > 0) {
      const cur = queue.shift();
      comp.push(cur);
      for (const nb of adj[cur]) {
        if (!visited[nb]) { visited[nb] = 1; queue.push(nb); }
      }
    }

    // Collect directed half-edges of this component; keep only outer boundary half-edges (reverse NOT in comp!)
    const dirSet = new Set();
    for (const cfi of comp) {
      const f = mesh.faces[cfi];
      for (let i = 0; i < f.length; i++) dirSet.add(`${f[i]}>${f[(i + 1) % f.length]}`);
    }
    const nextMap = new Map();
    let invalid = false;
    for (const cfi of comp) {
      const f = mesh.faces[cfi];
      for (let i = 0; i < f.length; i++) {
        const u = f[i], v = f[(i + 1) % f.length];
        if (!dirSet.has(`${v}>${u}`)) {
          if (nextMap.has(u)) { invalid = true; break; } // Pinched non-simple boundary -> keep original faces safe
          nextMap.set(u, v);
        }
      }
      if (invalid) break;
    }

    if (invalid || nextMap.size < 3) {
      for (const cfi of comp) nextFaces.push([...mesh.faces[cfi]]);
      continue;
    }

    // Walk single closed outer CCW loop
    const startV = nextMap.keys().next().value;
    const loop = [];
    let curV = startV;
    for (let guard = 0; guard <= nextMap.size; guard++) {
      loop.push(curV);
      curV = nextMap.get(curV);
      if (curV === undefined || curV === startV) break;
    }

    if (curV === startV && loop.length === nextMap.size && loop.length >= 3) {
      nextFaces.push(loop);
      dissolvedCount++;
    } else {
      // Multi-loop (e.g. cylindrical belt) cannot flatten into 1 face -> keep original faces safely
      for (const cfi of comp) nextFaces.push([...mesh.faces[cfi]]);
    }
  }

  if (dissolvedCount === 0 || nextFaces.length < 1) return null;

  // Clean up degree-2 bridge vertices left behind by dissolved edges (e.g. restores a loop-cut cube back to pure quads!)
  const tempMesh = { verts: mesh.verts, faces: nextFaces };
  const { edges: postEdges } = buildEdgeList(tempMesh);
  const vDeg = new Int32Array(mesh.verts.length);
  for (const e of postEdges) { vDeg[e.a]++; vDeg[e.b]++; }
  const dropDeg2 = new Set();
  for (const vi of dissolvedVertCandidates) {
    if (vDeg[vi] === 2) dropDeg2.add(vi);
  }
  if (dropDeg2.size > 0) {
    for (let i = 0; i < nextFaces.length; i++) {
      const cleaned = nextFaces[i].filter(v => !dropDeg2.has(v));
      if (cleaned.length >= 3) nextFaces[i] = cleaned;
    }
  }

  mesh.faces = nextFaces;
  pruneOrphanVerts(mesh);
  return { dissolvedCount };
}

// 10. DELETE EDGES (removes adjacent faces to open a gap cleanly when re-wiring!)
export function deleteEdges(mesh, edgeIndices) {
  if (!mesh || !mesh.faces?.length) return false;
  const { edges } = buildEdgeList(mesh);
  const dropFaces = new Set();
  for (const ei of edgeIndices) {
    const e = edges[ei];
    if (!e) continue;
    for (const fi of e.faces) dropFaces.add(fi);
  }
  if (dropFaces.size === 0 || dropFaces.size >= mesh.faces.length) return false;
  mesh.faces = mesh.faces.filter((_, i) => !dropFaces.has(i));
  pruneOrphanVerts(mesh);
  return true;
}

// 11. DISSOLVE VERTICES (Blender X -> Dissolve Vertices: removes vertex & merges surrounding faces cleanly!)
export function dissolveVerts(mesh, vertIndices) {
  if (!mesh || !mesh.faces?.length) return null;
  const targetSet = new Set(vertIndices.filter(vi => vi >= 0 && vi < mesh.verts.length));
  if (targetSet.size === 0) return null;

  // Dissolve one vertex at a time (highest index or sequentially using coordinates/refs)
  let dissolvedCount = 0;
  const origVertRefs = [...targetSet].map(vi => mesh.verts[vi]);

  for (const vRef of origVertRefs) {
    const vi = mesh.verts.indexOf(vRef);
    if (vi < 0) continue;
    const incFaces = [];
    for (let fi = 0; fi < mesh.faces.length; fi++) {
      if (mesh.faces[fi].includes(vi)) incFaces.push(fi);
    }
    if (incFaces.length === 0) continue;

    // Degree-2 collinear vertex along a face edge -> simply remove from faces (if each keeps >= 3 verts)
    const { edges } = buildEdgeList(mesh);
    let deg = 0;
    for (const e of edges) { if (e.a === vi || e.b === vi) deg++; }
    if (deg <= 2) {
      let ok = true;
      for (const fi of incFaces) {
        if (mesh.faces[fi].length <= 3) { ok = false; break; }
      }
      if (ok) {
        for (const fi of incFaces) mesh.faces[fi] = mesh.faces[fi].filter(v => v !== vi);
        dissolvedCount++;
        continue;
      }
    }

    // Interior vertex (3+ surrounding faces): merge all incident faces into their single outer CCW ring!
    if (incFaces.length >= 2 && mesh.faces.length - incFaces.length + 1 >= 2) {
      const dirSet = new Set();
      for (const fi of incFaces) {
        const f = mesh.faces[fi];
        for (let i = 0; i < f.length; i++) dirSet.add(`${f[i]}>${f[(i + 1) % f.length]}`);
      }
      const nextMap = new Map();
      let invalid = false;
      for (const fi of incFaces) {
        const f = mesh.faces[fi];
        for (let i = 0; i < f.length; i++) {
          const u = f[i], v = f[(i + 1) % f.length];
          if (u === vi || v === vi) continue; // drop spokes touching vi
          if (!dirSet.has(`${v}>${u}`)) {
            if (nextMap.has(u)) { invalid = true; break; }
            nextMap.set(u, v);
          }
        }
        if (invalid) break;
      }
      if (!invalid && nextMap.size >= 3) {
        const startV = nextMap.keys().next().value;
        const loop = [];
        let curV = startV;
        for (let guard = 0; guard <= nextMap.size; guard++) {
          loop.push(curV);
          curV = nextMap.get(curV);
          if (curV === undefined || curV === startV) break;
        }
        if (curV === startV && loop.length === nextMap.size && loop.length >= 3) {
          const dropSet = new Set(incFaces);
          mesh.faces = mesh.faces.filter((_, fi) => !dropSet.has(fi));
          mesh.faces.push(loop);
          dissolvedCount++;
        }
      }
    }
  }

  if (dissolvedCount === 0) return null;
  pruneOrphanVerts(mesh);
  return { dissolvedCount };
}

// 12. DELETE VERTICES (removes all faces touching selected vertices to open a clean gap)
export function deleteVerts(mesh, vertIndices) {
  if (!mesh || !mesh.faces?.length) return false;
  const vSet = new Set(vertIndices);
  if (vSet.size === 0) return false;
  const nextFaces = mesh.faces.filter(f => !f.some(vi => vSet.has(vi)));
  if (nextFaces.length === 0 || nextFaces.length === mesh.faces.length) return false;
  mesh.faces = nextFaces;
  pruneOrphanVerts(mesh);
  return true;
}

// 13. BLENDER CONNECT / FILL (F & J):
//  - 2 Vertices on the SAME face -> splits that face cleanly with a new edge (Blender J / Knife Cut!)
//  - 2 Boundary Edges -> fills a clean outward quad/triangle connecting them (Blender F!)
//  - 3+ Vertices (or 3+ Boundary Edges) -> fills a clean outward face closing the gap (Blender F!)
//  - 2 Vertices on an open hole boundary -> smart F2-style fill along the shortest boundary path!
export function connectVertsOrEdges(mesh, selMode = 'vert', selIndices = []) {
  if (!mesh || !mesh.verts?.length) return null;
  const selArr = [...(selIndices || [])];
  if (selArr.length < 2) return null;

  const { edges } = buildEdgeList(mesh);
  const faceSig = f => [...f].sort((a, b) => a - b).join(',');
  const existingFaceSigs = new Set(mesh.faces.map(faceSig));

  // Build map of existing boundary half-edges: for any edge with faces.length === 1,
  // find its directed half-edge (u -> v) inside its sole face; any new fill face MUST use (v -> u)!
  const boundaryRevNext = new Map(); // v -> [u, ...] (directed fill edges along open holes!)
  const boundaryEdgeInfo = new Map(); // edgeKey -> { u, v } (in existing face)
  for (const e of edges) {
    if (e.faces.length !== 1) continue;
    const f = mesh.faces[e.faces[0]];
    for (let i = 0; i < f.length; i++) {
      const u = f[i], v = f[(i + 1) % f.length];
      if ((u === e.a && v === e.b) || (u === e.b && v === e.a)) {
        boundaryEdgeInfo.set(e.key, { u, v });
        if (!boundaryRevNext.has(v)) boundaryRevNext.set(v, []);
        boundaryRevNext.get(v).push(u);
        break;
      }
    }
  }

  // Case A: Vertex mode with EXACTLY 2 vertices -> split shared face (Blender J!), else smart boundary fill!
  if (selMode === 'vert' && selArr.length === 2) {
    const [vA, vB] = selArr;
    if (vA === vB || vA < 0 || vB < 0 || vA >= mesh.verts.length || vB >= mesh.verts.length) return null;
    for (let fi = 0; fi < mesh.faces.length; fi++) {
      const f = mesh.faces[fi];
      const ia = f.indexOf(vA);
      const ib = f.indexOf(vB);
      if (ia >= 0 && ib >= 0) {
        const k = f.length;
        // Skip if vA and vB are already adjacent along an edge of f
        if ((ia + 1) % k === ib || (ib + 1) % k === ia) continue;
        const f1 = [];
        for (let i = ia; ; i = (i + 1) % k) {
          f1.push(f[i]);
          if (i === ib) break;
        }
        const f2 = [];
        for (let i = ib; ; i = (i + 1) % k) {
          f2.push(f[i]);
          if (i === ia) break;
        }
        if (f1.length >= 3 && f2.length >= 3) {
          mesh.faces[fi] = f1;
          const newIdx = mesh.faces.length;
          mesh.faces.push(f2);
          return { kind: 'cut', newFaceIndices: [fi, newIdx] };
        }
      }
    }

    // Smart Boundary Fill (F on 2 vertices bordering a small 3-5 vert hole!)
    const bfsPath = (start, goal) => {
      const q = [[start]];
      const seen = new Set([start]);
      while (q.length > 0) {
        const path = q.shift();
        if (path.length > 5) continue;
        const tail = path[path.length - 1];
        for (const nxt of (boundaryRevNext.get(tail) || [])) {
          if (nxt === goal && path.length >= 2) return [...path, goal];
          if (!seen.has(nxt)) {
            seen.add(nxt);
            q.push([...path, nxt]);
          }
        }
      }
      return null;
    };
    const pAB = bfsPath(vA, vB);
    const pBA = bfsPath(vB, vA);
    const bestLoop = (pAB && (!pBA || pAB.length <= pBA.length)) ? pAB : pBA;
    if (bestLoop && bestLoop.length >= 3 && !existingFaceSigs.has(faceSig(bestLoop))) {
      const newIdx = mesh.faces.length;
      mesh.faces.push(bestLoop);
      return { kind: 'fill', newFaceIndices: [newIdx] };
    }
    return null;
  }

  // Case B: Edge mode with EXACTLY 2 boundary edges -> fill exact CCW quad/tri bridging them (Blender F!)
  if (selMode === 'edge' && selArr.length === 2) {
    const e0 = edges[selArr[0]], e1 = edges[selArr[1]];
    if (!e0 || !e1) return null;
    const b0 = boundaryEdgeInfo.get(e0.key);
    const b1 = boundaryEdgeInfo.get(e1.key);
    if (b0 && b1) {
      // Required fill half-edges: (b0.v -> b0.u) and (b1.v -> b1.u)!
      let poly = null;
      if (b0.u === b1.v && b0.v !== b1.u) poly = [b0.v, b0.u, b1.u];
      else if (b1.u === b0.v && b1.v !== b0.u) poly = [b1.v, b1.u, b0.u];
      else if (b0.u !== b1.u && b0.u !== b1.v && b0.v !== b1.u && b0.v !== b1.v) {
        poly = [b0.v, b0.u, b1.v, b1.u];
      }
      if (poly && poly.length >= 3 && !existingFaceSigs.has(faceSig(poly))) {
        const newIdx = mesh.faces.length;
        mesh.faces.push(poly);
        return { kind: 'fill', newFaceIndices: [newIdx] };
      }
    }
  }

  // Case C: 3+ Vertices (or 3+ Edges -> their unique vertices) -> fill hole face in exact outward CCW order!
  const vSet = new Set();
  if (selMode === 'edge') {
    for (const ei of selArr) {
      const e = edges[ei];
      if (e) { vSet.add(e.a); vSet.add(e.b); }
    }
  } else {
    for (const vi of selArr) {
      if (vi >= 0 && vi < mesh.verts.length) vSet.add(vi);
    }
  }
  if (vSet.size < 3) return null;

  // First try chaining exact opposite boundary half-edges restricted to vSet (guarantees exact manifold orientation!)
  const subNext = new Map();
  for (const v of vSet) {
    const outs = (boundaryRevNext.get(v) || []).filter(u => vSet.has(u));
    if (outs.length === 1) subNext.set(v, outs[0]);
  }
  let poly = null;
  if (subNext.size === vSet.size) {
    const start = subNext.keys().next().value;
    const loop = [];
    let cur = start;
    for (let guard = 0; guard <= vSet.size; guard++) {
      loop.push(cur);
      cur = subNext.get(cur);
      if (cur === undefined || cur === start) break;
    }
    if (cur === start && loop.length === vSet.size) poly = loop;
  }

  // Fallback: cyclic planar ordering + orient consistently with any boundary half-edge or outward radial normal
  if (!poly) {
    const vertsList = [...vSet];
    let cx = 0, cy = 0, cz = 0;
    for (const vi of vertsList) {
      const p = mesh.verts[vi];
      cx += p[0]; cy += p[1]; cz += p[2];
    }
    cx /= vertsList.length; cy /= vertsList.length; cz /= vertsList.length;

    // Estimate outward normal from faces adjacent to these vertices
    let nx = 0, ny = 0, nz = 0;
    for (let fi = 0; fi < mesh.faces.length; fi++) {
      const f = mesh.faces[fi];
      if (f.some(vi => vSet.has(vi))) {
        const fn = computeFaceNormal(mesh, fi);
        nx += fn[0]; ny += fn[1]; nz += fn[2];
      }
    }
    let nl = Math.hypot(nx, ny, nz);
    if (nl < 1e-4) {
      const a = mesh.verts[vertsList[0]], b = mesh.verts[vertsList[1]], c = mesh.verts[vertsList[2]];
      nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
      ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
      nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      nl = Math.hypot(nx, ny, nz) || 1;
    }
    nx /= nl; ny /= nl; nz /= nl;

    // Build orthonormal tangent frame (u, v) perpendicular to N
    const rx = Math.abs(ny) < 0.9 ? 0 : 1, ry = Math.abs(ny) < 0.9 ? 1 : 0, rz = 0;
    let ux = ry * nz - rz * ny, uy = rz * nx - rx * nz, uz = rx * ny - ry * nx;
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    const vx = ny * uz - nz * uy, vy = nz * ux - nx * uz, vz = nx * uy - ny * ux;

    poly = vertsList.map(vi => {
      const p = mesh.verts[vi];
      const dx = p[0] - cx, dy = p[1] - cy, dz = p[2] - cz;
      return { vi, ang: Math.atan2(dx * vx + dy * vy + dz * vz, dx * ux + dy * uy + dz * uz) };
    }).sort((a, b) => a.ang - b.ang).map(x => x.vi);

    // Check against any existing boundary half-edge: if our loop matches existing direction instead of opposing it, flip!
    let matchOpp = 0, matchSame = 0;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      const info = boundaryEdgeInfo.get(edgeKey(a, b));
      if (info) {
        if (info.v === a && info.u === b) matchOpp++;
        else if (info.u === a && info.v === b) matchSame++;
      }
    }
    if (matchSame > matchOpp) poly.reverse();
  }

  if (!poly || poly.length < 3 || existingFaceSigs.has(faceSig(poly))) return null;
  const newIdx = mesh.faces.length;
  mesh.faces.push(poly);
  return { kind: 'fill', newFaceIndices: [newIdx] };
}

// ---------- Exact Triangulation (WebGL2 Display + Watertight STL/GLB/OBJ Export!) ----------
export function triangulatePolyMesh(mesh, flatShading = true) {
  const verts = mesh?.verts || [];
  const faces = mesh?.faces || [];
  if (verts.length === 0 || faces.length === 0) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      triCount: 0
    };
  }

  // Count total triangles (each k-gon produces k - 2 triangles)
  let totalTris = 0;
  for (let fi = 0; fi < faces.length; fi++) {
    const k = faces[fi].length;
    if (k >= 3) totalTris += k - 2;
  }

  if (flatShading) {
    const positions = new Float32Array(totalTris * 9);
    const normals = new Float32Array(totalTris * 9);
    const indices = new Uint32Array(totalTris * 3);
    let pOff = 0, iOff = 0, vIdx = 0;

    const pushTri = (a, b, c, fn) => {
      positions[pOff] = a[0]; positions[pOff + 1] = a[1]; positions[pOff + 2] = a[2];
      positions[pOff + 3] = b[0]; positions[pOff + 4] = b[1]; positions[pOff + 5] = b[2];
      positions[pOff + 6] = c[0]; positions[pOff + 7] = c[1]; positions[pOff + 8] = c[2];
      normals[pOff] = fn[0]; normals[pOff + 1] = fn[1]; normals[pOff + 2] = fn[2];
      normals[pOff + 3] = fn[0]; normals[pOff + 4] = fn[1]; normals[pOff + 5] = fn[2];
      normals[pOff + 6] = fn[0]; normals[pOff + 7] = fn[1]; normals[pOff + 8] = fn[2];
      pOff += 9;
      indices[iOff++] = vIdx++;
      indices[iOff++] = vIdx++;
      indices[iOff++] = vIdx++;
    };

    for (let fi = 0; fi < faces.length; fi++) {
      const f = faces[fi];
      const k = f.length;
      if (k < 3) continue;
      const fn = computeFaceNormal(mesh, fi);
      if (k === 4) {
        const a = verts[f[0]], b = verts[f[1]], c = verts[f[2]], d = verts[f[3]];
        // Split along shorter diagonal for cleaner quad shading
        const d02 = (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2 + (a[2] - c[2]) ** 2;
        const d13 = (b[0] - d[0]) ** 2 + (b[1] - d[1]) ** 2 + (b[2] - d[2]) ** 2;
        if (d02 <= d13) {
          pushTri(a, b, c, fn);
          pushTri(a, c, d, fn);
        } else {
          pushTri(a, b, d, fn);
          pushTri(b, c, d, fn);
        }
      } else {
        const a = verts[f[0]];
        for (let i = 1; i < k - 1; i++) {
          pushTri(a, verts[f[i]], verts[f[i + 1]], fn);
        }
      }
    }
    return { positions, normals, indices, triCount: totalTris };
  }

  // Smooth indexed vertex shading (shared vertices with area-weighted smooth normals — ideal for Sub-D!)
  const positions = new Float32Array(verts.length * 3);
  const normals = new Float32Array(verts.length * 3);
  for (let i = 0; i < verts.length; i++) {
    positions[i * 3] = verts[i][0];
    positions[i * 3 + 1] = verts[i][1];
    positions[i * 3 + 2] = verts[i][2];
  }
  const indices = new Uint32Array(totalTris * 3);
  let iOff = 0;
  const addTri = (ia, ib, ic) => {
    indices[iOff++] = ia;
    indices[iOff++] = ib;
    indices[iOff++] = ic;
    const a = verts[ia], b = verts[ib], c = verts[ic];
    const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
    const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[ia * 3] += nx; normals[ia * 3 + 1] += ny; normals[ia * 3 + 2] += nz;
    normals[ib * 3] += nx; normals[ib * 3 + 1] += ny; normals[ib * 3 + 2] += nz;
    normals[ic * 3] += nx; normals[ic * 3 + 1] += ny; normals[ic * 3 + 2] += nz;
  };
  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    const k = f.length;
    if (k < 3) continue;
    if (k === 4) {
      const a = verts[f[0]], b = verts[f[1]], c = verts[f[2]], d = verts[f[3]];
      const d02 = (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2 + (a[2] - c[2]) ** 2;
      const d13 = (b[0] - d[0]) ** 2 + (b[1] - d[1]) ** 2 + (b[2] - d[2]) ** 2;
      if (d02 <= d13) { addTri(f[0], f[1], f[2]); addTri(f[0], f[2], f[3]); }
      else { addTri(f[0], f[1], f[3]); addTri(f[1], f[2], f[3]); }
    } else {
      for (let i = 1; i < k - 1; i++) addTri(f[0], f[i], f[i + 1]);
    }
  }
  for (let i = 0; i < verts.length; i++) {
    const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
    const l = Math.hypot(nx, ny, nz) || 1;
    normals[i * 3] = nx / l; normals[i * 3 + 1] = ny / l; normals[i * 3 + 2] = nz / l;
  }
  return { positions, normals, indices, triCount: totalTris };
}

// ---------- World-Space Transform & Exact Face / Edge / Vertex Picking ----------
export function polyLocalToWorld(shape, lp) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const sx = Math.max(0.02, Math.abs(shape.scale[0]));
  const sy = Math.max(0.02, Math.abs(shape.scale[1]));
  const sz = Math.max(0.02, Math.abs(shape.scale[2]));
  const x = lp[0] * sx, y = lp[1] * sy, z = lp[2] * sz;
  return [
    shape.pos[0] + m[0] * x + m[1] * y + m[2] * z,
    shape.pos[1] + m[3] * x + m[4] * y + m[5] * z,
    shape.pos[2] + m[6] * x + m[7] * y + m[8] * z
  ];
}

export function worldToPolyLocal(shape, wp) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const tx = wp[0] - shape.pos[0], ty = wp[1] - shape.pos[1], tz = wp[2] - shape.pos[2];
  const sx = Math.max(0.02, Math.abs(shape.scale[0]));
  const sy = Math.max(0.02, Math.abs(shape.scale[1]));
  const sz = Math.max(0.02, Math.abs(shape.scale[2]));
  return [
    (m[0] * tx + m[3] * ty + m[6] * tz) / sx,
    (m[1] * tx + m[4] * ty + m[7] * tz) / sy,
    (m[2] * tx + m[5] * ty + m[8] * tz) / sz
  ];
}

export function worldDeltaToPolyLocal(shape, wd) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const sx = Math.max(0.02, Math.abs(shape.scale[0]));
  const sy = Math.max(0.02, Math.abs(shape.scale[1]));
  const sz = Math.max(0.02, Math.abs(shape.scale[2]));
  return [
    (m[0] * wd[0] + m[3] * wd[1] + m[6] * wd[2]) / sx,
    (m[1] * wd[0] + m[4] * wd[1] + m[7] * wd[2]) / sy,
    (m[2] * wd[0] + m[5] * wd[1] + m[8] * wd[2]) / sz
  ];
}

export function polyLocalDirToWorld(shape, ld) {
  const m = eulerToMat3(shape.rot[0], shape.rot[1], shape.rot[2]);
  const wx = m[0] * ld[0] + m[1] * ld[1] + m[2] * ld[2];
  const wy = m[3] * ld[0] + m[4] * ld[1] + m[5] * ld[2];
  const wz = m[6] * ld[0] + m[7] * ld[1] + m[8] * ld[2];
  const l = Math.hypot(wx, wy, wz) || 1;
  return [wx / l, wy / l, wz / l];
}

// Möller–Trumbore ray-triangle hit in local space for exact Face picking
function rayTriIntersect(ro, rd, a, b, c) {
  const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
  const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
  const hx = rd[1] * e2z - rd[2] * e2y;
  const hy = rd[2] * e2x - rd[0] * e2z;
  const hz = rd[0] * e2y - rd[1] * e2x;
  const det = e1x * hx + e1y * hy + e1z * hz;
  if (Math.abs(det) < 1e-7) return -1;
  const invDet = 1.0 / det;
  const sx = ro[0] - a[0], sy = ro[1] - a[1], sz = ro[2] - a[2];
  const u = invDet * (sx * hx + sy * hy + sz * hz);
  if (u < 0 || u > 1) return -1;
  const qx = sy * e1z - sz * e1y;
  const qy = sz * e1x - sx * e1z;
  const qz = sx * e1y - sy * e1x;
  const v = invDet * (rd[0] * qx + rd[1] * qy + rd[2] * qz);
  if (v < 0 || u + v > 1) return -1;
  const t = invDet * (e2x * qx + e2y * qy + e2z * qz);
  return t > 1e-4 ? t : -1;
}

export function raycastPolyMesh(shape, mesh, rayOriginW, rayDirW) {
  if (!shape || !mesh || !mesh.faces?.length) return null;
  const ro = worldToPolyLocal(shape, rayOriginW);
  const p1 = worldToPolyLocal(shape, [rayOriginW[0] + rayDirW[0], rayOriginW[1] + rayDirW[1], rayOriginW[2] + rayDirW[2]]);
  const rdRaw = [p1[0] - ro[0], p1[1] - ro[1], p1[2] - ro[2]];
  const rdLen = Math.hypot(rdRaw[0], rdRaw[1], rdRaw[2]) || 1;
  const rd = [rdRaw[0] / rdLen, rdRaw[1] / rdLen, rdRaw[2] / rdLen];

  let bestT = Infinity, bestFace = -1;
  const verts = mesh.verts;
  for (let fi = 0; fi < mesh.faces.length; fi++) {
    const f = mesh.faces[fi];
    const k = f.length;
    if (k < 3) continue;
    const fn = computeFaceNormal(mesh, fi);
    // Backface reject so clicking front of cube never selects the back wall
    if (fn[0] * rd[0] + fn[1] * rd[1] + fn[2] * rd[2] > 0.05) continue;
    const a = verts[f[0]];
    for (let i = 1; i < k - 1; i++) {
      const t = rayTriIntersect(ro, rd, a, verts[f[i]], verts[f[i + 1]]);
      if (t > 0 && t < bestT) {
        bestT = t;
        bestFace = fi;
      }
    }
  }
  if (bestFace < 0) return null;
  const localPos = [ro[0] + rd[0] * bestT, ro[1] + rd[1] * bestT, ro[2] + rd[2] * bestT];
  const worldPos = polyLocalToWorld(shape, localPos);
  const worldDist = Math.hypot(worldPos[0] - rayOriginW[0], worldPos[1] - rayOriginW[1], worldPos[2] - rayOriginW[2]);
  return {
    faceIdx: bestFace,
    dist: worldDist,
    localPos,
    worldPos,
    worldNormal: polyLocalDirToWorld(shape, computeFaceNormal(mesh, bestFace))
  };
}

export function hitTestPolyVertex(shape, mesh, clientX, clientY, worldToScreen, eyeW, thresholdPx = 24) {
  let bestIdx = -1, bestScore = Infinity;
  for (let i = 0; i < mesh.verts.length; i++) {
    const wp = polyLocalToWorld(shape, mesh.verts[i]);
    const sc = worldToScreen(wp[0], wp[1], wp[2]);
    if (!sc) continue;
    const dPx = Math.hypot(sc.x - clientX, sc.y - clientY);
    if (dPx <= thresholdPx) {
      const camD = eyeW ? Math.hypot(wp[0] - eyeW[0], wp[1] - eyeW[1], wp[2] - eyeW[2]) : 0;
      const score = dPx + camD * 1.8; // Prefer frontmost vertex when two overlap on screen
      if (score < bestScore) { bestScore = score; bestIdx = i; }
    }
  }
  return bestIdx;
}

export function hitTestPolyEdge(shape, mesh, clientX, clientY, worldToScreen, eyeW, thresholdPx = 18) {
  const { edges } = buildEdgeList(mesh);
  let bestIdx = -1, bestScore = Infinity;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    const wa = polyLocalToWorld(shape, mesh.verts[e.a]);
    const wb = polyLocalToWorld(shape, mesh.verts[e.b]);
    const sa = worldToScreen(wa[0], wa[1], wa[2]);
    const sb = worldToScreen(wb[0], wb[1], wb[2]);
    if (!sa || !sb) continue;
    const vx = sb.x - sa.x, vy = sb.y - sa.y;
    const lenSq = vx * vx + vy * vy;
    const t = lenSq > 1e-4 ? clamp(((clientX - sa.x) * vx + (clientY - sa.y) * vy) / lenSq, 0, 1) : 0;
    const px = sa.x + vx * t, py = sa.y + vy * t;
    const dPx = Math.hypot(clientX - px, clientY - py);
    if (dPx <= thresholdPx) {
      const mx = wa[0] + (wb[0] - wa[0]) * t;
      const my = wa[1] + (wb[1] - wa[1]) * t;
      const mz = wa[2] + (wb[2] - wa[2]) * t;
      const camD = eyeW ? Math.hypot(mx - eyeW[0], my - eyeW[1], mz - eyeW[2]) : 0;
      const score = dPx + camD * 1.8;
      if (score < bestScore) { bestScore = score; bestIdx = i; }
    }
  }
  return bestIdx;
}
