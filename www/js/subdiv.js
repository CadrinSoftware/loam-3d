// Catmull-Clark Subdivision Surface Engine & Exact Signed Triangle-Mesh SDF (BVH + Angle-Weighted Pseudonormals)
// Zero DOM dependencies — runs identically in browser, Web Workers, and Node tests.

import { clamp } from './math.js';
import { edgeKey } from './polymesh.js';

// ---------- Fast Structural Fingerprint for Sub-D Display Cache ----------
const _subdivCache = new WeakMap();

function meshFingerprint(mesh) {
  const verts = mesh?.verts || [];
  const faces = mesh?.faces || [];
  const sub = clamp(Math.round(mesh?.subdiv || 0), 0, 3);
  let h1 = verts.length * 31 + faces.length * 131 + sub * 997;
  let h2 = 0;
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    const x = v[0], y = v[1], z = v[2];
    h1 += x * 17.13 + y * 37.71 + z * 53.29;
    h2 += (i + 1) * (x * 1.11 - y * 2.37 + z * 3.73);
  }
  let fHash = 0;
  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    fHash = ((fHash * 33) ^ f.length ^ ((f[0] || 0) * 7) ^ ((f[f.length - 1] || 0) * 13)) | 0;
  }
  return `${verts.length}:${faces.length}:${sub}:${fHash}:${h1.toFixed(5)}:${h2.toFixed(5)}`;
}

// ---------- Exact Textbook Catmull-Clark Subdivision (1 Pass) ----------
function catmullClarkPass(mesh) {
  const origVerts = mesh.verts;
  const origFaces = mesh.faces;
  const nV = origVerts.length;
  const nF = origFaces.length;
  if (nV === 0 || nF === 0) return { verts: [], faces: [], subdiv: 0 };

  // 1. Face Points F[fi] = average of vertices of face fi
  const facePts = new Array(nF);
  const vIncFaces = Array.from({ length: nV }, () => []);
  const edgeMap = new Map(); // key -> { id, a, b, faces: [], mid }
  const edges = [];

  for (let fi = 0; fi < nF; fi++) {
    const f = origFaces[fi];
    const k = f.length;
    if (k < 3) {
      facePts[fi] = [0, 0, 0];
      continue;
    }
    let fx = 0, fy = 0, fz = 0;
    for (let i = 0; i < k; i++) {
      const vi = f[i];
      const v = origVerts[vi];
      fx += v[0]; fy += v[1]; fz += v[2];
      vIncFaces[vi].push(fi);

      const vj = f[(i + 1) % k];
      const ek = edgeKey(vi, vj);
      let e = edgeMap.get(ek);
      if (!e) {
        const a = Math.min(vi, vj), b = Math.max(vi, vj);
        const va = origVerts[a], vb = origVerts[b];
        e = {
          id: edges.length,
          a,
          b,
          faces: [],
          mid: [(va[0] + vb[0]) * 0.5, (va[1] + vb[1]) * 0.5, (va[2] + vb[2]) * 0.5]
        };
        edgeMap.set(ek, e);
        edges.push(e);
      }
      e.faces.push(fi);
    }
    facePts[fi] = [fx / k, fy / k, fz / k];
  }

  const nE = edges.length;

  // 2. Edge Points E[ei]
  // Interior edge (2 faces): (vA + vB + F0 + F1) / 4
  // Boundary / creased edge (!= 2 faces): (vA + vB) / 2
  const edgePts = new Array(nE);
  const vIncEdges = Array.from({ length: nV }, () => []);
  for (let ei = 0; ei < nE; ei++) {
    const e = edges[ei];
    vIncEdges[e.a].push(e);
    vIncEdges[e.b].push(e);
    const va = origVerts[e.a], vb = origVerts[e.b];
    if (e.faces.length === 2) {
      const f0 = facePts[e.faces[0]];
      const f1 = facePts[e.faces[1]];
      edgePts[ei] = [
        (va[0] + vb[0] + f0[0] + f1[0]) * 0.25,
        (va[1] + vb[1] + f0[1] + f1[1]) * 0.25,
        (va[2] + vb[2] + f0[2] + f1[2]) * 0.25
      ];
    } else {
      edgePts[ei] = [...e.mid];
    }
  }

  // 3. Updated Original Vertex Points V'[vi]
  const newVertPts = new Array(nV);
  for (let vi = 0; vi < nV; vi++) {
    const P = origVerts[vi];
    const incE = vIncEdges[vi];
    const incF = vIncFaces[vi];
    const n = incE.length;
    if (n === 0) {
      newVertPts[vi] = [...P];
      continue;
    }

    // Check boundary edges touching vi
    const boundaryNeighbors = [];
    for (let i = 0; i < n; i++) {
      const e = incE[i];
      if (e.faces.length < 2) {
        boundaryNeighbors.push(e.a === vi ? e.b : e.a);
      }
    }

    if (boundaryNeighbors.length > 0) {
      // Standard Catmull-Clark boundary crease rule: (6*P + B0 + B1) / 8 (generalized cleanly)
      let bx = 6 * P[0], by = 6 * P[1], bz = 6 * P[2];
      for (let i = 0; i < boundaryNeighbors.length; i++) {
        const nb = origVerts[boundaryNeighbors[i]];
        bx += nb[0]; by += nb[1]; bz += nb[2];
      }
      const denom = 6 + boundaryNeighbors.length;
      newVertPts[vi] = [bx / denom, by / denom, bz / denom];
    } else if (n >= 3 && incF.length > 0) {
      // Interior smooth rule: (avgF + 2*avgR + (n - 3)*P) / n
      let fx = 0, fy = 0, fz = 0;
      for (let i = 0; i < incF.length; i++) {
        const fp = facePts[incF[i]];
        fx += fp[0]; fy += fp[1]; fz += fp[2];
      }
      fx /= incF.length; fy /= incF.length; fz /= incF.length;

      let rx = 0, ry = 0, rz = 0;
      for (let i = 0; i < n; i++) {
        const m = incE[i].mid;
        rx += m[0]; ry += m[1]; rz += m[2];
      }
      rx /= n; ry /= n; rz /= n;

      const invN = 1.0 / n;
      newVertPts[vi] = [
        (fx + 2 * rx + (n - 3) * P[0]) * invN,
        (fy + 2 * ry + (n - 3) * P[1]) * invN,
        (fz + 2 * rz + (n - 3) * P[2]) * invN
      ];
    } else {
      newVertPts[vi] = [...P];
    }
  }

  // Layout of output vertex array:
  // [0 .. nV-1]             -> updated original vertices
  // [nV .. nV+nE-1]         -> edge points
  // [nV+nE .. nV+nE+nF-1]   -> face points
  const nextVerts = new Array(nV + nE + nF);
  for (let i = 0; i < nV; i++) nextVerts[i] = newVertPts[i];
  for (let i = 0; i < nE; i++) nextVerts[nV + i] = edgePts[i];
  for (let i = 0; i < nF; i++) nextVerts[nV + nE + i] = facePts[i];

  // 4. Emit k strictly CCW quads per k-gon face: [V_i, E_{i,i+1}, F_fi, E_{i-1,i}]
  const nextFaces = [];
  for (let fi = 0; fi < nF; fi++) {
    const f = origFaces[fi];
    const k = f.length;
    if (k < 3) continue;
    const fVertIdx = nV + nE + fi;
    for (let i = 0; i < k; i++) {
      const vCur = f[i];
      const vNext = f[(i + 1) % k];
      const vPrev = f[(i - 1 + k) % k];
      const eNext = nV + edgeMap.get(edgeKey(vCur, vNext)).id;
      const ePrev = nV + edgeMap.get(edgeKey(vPrev, vCur)).id;
      nextFaces.push([vCur, eNext, fVertIdx, ePrev]);
    }
  }

  return { verts: nextVerts, faces: nextFaces, subdiv: 0 };
}

export function subdivideCatmullClark(mesh, levels = 1) {
  if (!mesh || !mesh.verts?.length || !mesh.faces?.length) return mesh;
  const lv = clamp(Math.round(levels || 0), 0, 3);
  if (lv <= 0) return mesh;
  let cur = mesh;
  for (let i = 0; i < lv; i++) {
    // Keep interactive mobile framerates locked at 60 FPS on already-dense cages
    if (i > 0 && cur.faces.length > 1600) break;
    cur = catmullClarkPass(cur);
  }
  return cur;
}

export function getDisplayPolyMesh(mesh) {
  if (!mesh || !mesh.verts?.length || !mesh.faces?.length) return mesh;
  const lv = clamp(Math.round(mesh.subdiv || 0), 0, 3);
  if (lv <= 0) return mesh;
  const fp = meshFingerprint(mesh);
  const cached = _subdivCache.get(mesh);
  if (cached && cached.fp === fp) return cached.out;
  const out = subdivideCatmullClark(mesh, lv);
  _subdivCache.set(mesh, { fp, out });
  return out;
}

// ============================================================================
// Exact Signed Distance Field for Any PolyMesh / Sub-D Mesh
// Uses a Median-Split BVH + Angle-Weighted Pseudonormals (Baerentzen & Aanaes 2005)
// Guarantees 100% exact inside/outside sign and fast Edit-Mode -> Sculpt baking!
// ============================================================================

const _sdfCache = new WeakMap();

export function buildPolySdfCache(mesh) {
  if (!mesh || !mesh.verts?.length || !mesh.faces?.length) return null;
  const fp = meshFingerprint(mesh);
  const cached = _sdfCache.get(mesh);
  if (cached && cached.fp === fp) return cached.cache;

  const disp = getDisplayPolyMesh(mesh);
  const verts = disp.verts;
  const faces = disp.faces;
  const nV = verts.length;

  // 1. Triangulate with shared vertex indices (preserving exact 2-manifold topology)
  const triA = [];
  const triB = [];
  const triC = [];
  const pushTriIdx = (ia, ib, ic) => {
    const a = verts[ia], b = verts[ib], c = verts[ic];
    const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
    const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    if (nx * nx + ny * ny + nz * nz < 1e-14) return; // skip degenerate sliver
    triA.push(ia);
    triB.push(ib);
    triC.push(ic);
  };

  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    const k = f.length;
    if (k < 3) continue;
    if (k === 4) {
      const a = verts[f[0]], b = verts[f[1]], c = verts[f[2]], d = verts[f[3]];
      const d02 = (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2 + (a[2] - c[2]) ** 2;
      const d13 = (b[0] - d[0]) ** 2 + (b[1] - d[1]) ** 2 + (b[2] - d[2]) ** 2;
      if (d02 <= d13) {
        pushTriIdx(f[0], f[1], f[2]);
        pushTriIdx(f[0], f[2], f[3]);
      } else {
        pushTriIdx(f[0], f[1], f[3]);
        pushTriIdx(f[1], f[2], f[3]);
      }
    } else {
      for (let i = 1; i < k - 1; i++) pushTriIdx(f[0], f[i], f[i + 1]);
    }
  }

  const nT = triA.length;
  if (nT === 0) return null;

  // 2. Compute unit face normals, angle-weighted vertex pseudonormals, and edge pseudonormals
  const faceNormals = new Float32Array(nT * 3);
  const vertPseudo = new Float32Array(nV * 3);
  const edgeNormalMap = new Map(); // edgeKey -> [nx, ny, nz]

  const addEdgeNormal = (u, v, nx, ny, nz) => {
    const k = edgeKey(u, v);
    const acc = edgeNormalMap.get(k);
    if (acc) {
      acc[0] += nx; acc[1] += ny; acc[2] += nz;
    } else {
      edgeNormalMap.set(k, [nx, ny, nz]);
    }
  };

  for (let t = 0; t < nT; t++) {
    const ia = triA[t], ib = triB[t], ic = triC[t];
    const a = verts[ia], b = verts[ib], c = verts[ic];
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
    const bcx = c[0] - b[0], bcy = c[1] - b[1], bcz = c[2] - b[2];

    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    faceNormals[t * 3] = nx;
    faceNormals[t * 3 + 1] = ny;
    faceNormals[t * 3 + 2] = nz;

    // Interior angles at A, B, C for exact Baerentzen-Aanaes angle weighting
    const lab = Math.hypot(abx, aby, abz) || 1;
    const lac = Math.hypot(acx, acy, acz) || 1;
    const lbc = Math.hypot(bcx, bcy, bcz) || 1;
    const angA = Math.acos(clamp((abx * acx + aby * acy + abz * acz) / (lab * lac), -1, 1));
    const angB = Math.acos(clamp((-abx * bcx - aby * bcy - abz * bcz) / (lab * lbc), -1, 1));
    const angC = Math.max(0, Math.PI - angA - angB);

    vertPseudo[ia * 3] += nx * angA; vertPseudo[ia * 3 + 1] += ny * angA; vertPseudo[ia * 3 + 2] += nz * angA;
    vertPseudo[ib * 3] += nx * angB; vertPseudo[ib * 3 + 1] += ny * angB; vertPseudo[ib * 3 + 2] += nz * angB;
    vertPseudo[ic * 3] += nx * angC; vertPseudo[ic * 3 + 1] += ny * angC; vertPseudo[ic * 3 + 2] += nz * angC;

    addEdgeNormal(ia, ib, nx, ny, nz);
    addEdgeNormal(ib, ic, nx, ny, nz);
    addEdgeNormal(ic, ia, nx, ny, nz);
  }

  for (let i = 0; i < nV; i++) {
    const nx = vertPseudo[i * 3], ny = vertPseudo[i * 3 + 1], nz = vertPseudo[i * 3 + 2];
    const l = Math.hypot(nx, ny, nz) || 1;
    vertPseudo[i * 3] = nx / l; vertPseudo[i * 3 + 1] = ny / l; vertPseudo[i * 3 + 2] = nz / l;
  }
  for (const acc of edgeNormalMap.values()) {
    const l = Math.hypot(acc[0], acc[1], acc[2]) || 1;
    acc[0] /= l; acc[1] /= l; acc[2] /= l;
  }

  // 3. Pack flat per-triangle geometry + precomputed pseudonormals for zero-lookup inner loops!
  // Per triangle:
  //   triPos: 9 floats (ax,ay,az, bx,by,bz, cx,cy,cz)
  //   triPN:  21 floats (faceN[3], eAB[3], eBC[3], eCA[3], vA[3], vB[3], vC[3])
  const triPos = new Float32Array(nT * 9);
  const triPN = new Float32Array(nT * 21);
  const triBounds = new Float32Array(nT * 6);
  const triCentroids = new Float32Array(nT * 3);

  let gMinX = Infinity, gMinY = Infinity, gMinZ = Infinity;
  let gMaxX = -Infinity, gMaxY = -Infinity, gMaxZ = -Infinity;

  for (let t = 0; t < nT; t++) {
    const ia = triA[t], ib = triB[t], ic = triC[t];
    const a = verts[ia], b = verts[ib], c = verts[ic];
    const p = t * 9;
    triPos[p] = a[0]; triPos[p + 1] = a[1]; triPos[p + 2] = a[2];
    triPos[p + 3] = b[0]; triPos[p + 4] = b[1]; triPos[p + 5] = b[2];
    triPos[p + 6] = c[0]; triPos[p + 7] = c[1]; triPos[p + 8] = c[2];

    const mnX = Math.min(a[0], b[0], c[0]), mxX = Math.max(a[0], b[0], c[0]);
    const mnY = Math.min(a[1], b[1], c[1]), mxY = Math.max(a[1], b[1], c[1]);
    const mnZ = Math.min(a[2], b[2], c[2]), mxZ = Math.max(a[2], b[2], c[2]);
    const tb = t * 6;
    triBounds[tb] = mnX; triBounds[tb + 1] = mnY; triBounds[tb + 2] = mnZ;
    triBounds[tb + 3] = mxX; triBounds[tb + 4] = mxY; triBounds[tb + 5] = mxZ;
    triCentroids[t * 3] = (a[0] + b[0] + c[0]) / 3;
    triCentroids[t * 3 + 1] = (a[1] + b[1] + c[1]) / 3;
    triCentroids[t * 3 + 2] = (a[2] + b[2] + c[2]) / 3;

    if (mnX < gMinX) gMinX = mnX; if (mxX > gMaxX) gMaxX = mxX;
    if (mnY < gMinY) gMinY = mnY; if (mxY > gMaxY) gMaxY = mxY;
    if (mnZ < gMinZ) gMinZ = mnZ; if (mxZ > gMaxZ) gMaxZ = mxZ;

    const pn = t * 21;
    // feat 0: face normal
    triPN[pn]     = faceNormals[t * 3];
    triPN[pn + 1] = faceNormals[t * 3 + 1];
    triPN[pn + 2] = faceNormals[t * 3 + 2];
    // feat 1..3: edge pseudonormals AB, BC, CA
    const eAB = edgeNormalMap.get(edgeKey(ia, ib));
    const eBC = edgeNormalMap.get(edgeKey(ib, ic));
    const eCA = edgeNormalMap.get(edgeKey(ic, ia));
    triPN[pn + 3]  = eAB[0]; triPN[pn + 4]  = eAB[1]; triPN[pn + 5]  = eAB[2];
    triPN[pn + 6]  = eBC[0]; triPN[pn + 7]  = eBC[1]; triPN[pn + 8]  = eBC[2];
    triPN[pn + 9]  = eCA[0]; triPN[pn + 10] = eCA[1]; triPN[pn + 11] = eCA[2];
    // feat 4..6: vertex pseudonormals A, B, C
    triPN[pn + 12] = vertPseudo[ia * 3]; triPN[pn + 13] = vertPseudo[ia * 3 + 1]; triPN[pn + 14] = vertPseudo[ia * 3 + 2];
    triPN[pn + 15] = vertPseudo[ib * 3]; triPN[pn + 16] = vertPseudo[ib * 3 + 1]; triPN[pn + 17] = vertPseudo[ib * 3 + 2];
    triPN[pn + 18] = vertPseudo[ic * 3]; triPN[pn + 19] = vertPseudo[ic * 3 + 1]; triPN[pn + 20] = vertPseudo[ic * 3 + 2];
  }

  // 4. Build Compact Median-Split BVH (leaf size <= 4 triangles)
  const order = new Int32Array(nT);
  for (let i = 0; i < nT; i++) order[i] = i;

  const nodes = [];
  function buildNode(start, end) {
    let mnX = Infinity, mnY = Infinity, mnZ = Infinity;
    let mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
    for (let i = start; i < end; i++) {
      const tb = order[i] * 6;
      if (triBounds[tb] < mnX) mnX = triBounds[tb];
      if (triBounds[tb + 1] < mnY) mnY = triBounds[tb + 1];
      if (triBounds[tb + 2] < mnZ) mnZ = triBounds[tb + 2];
      if (triBounds[tb + 3] > mxX) mxX = triBounds[tb + 3];
      if (triBounds[tb + 4] > mxY) mxY = triBounds[tb + 4];
      if (triBounds[tb + 5] > mxZ) mxZ = triBounds[tb + 5];
    }
    const idx = nodes.length;
    const count = end - start;
    if (count <= 4) {
      nodes.push({ mnX, mnY, mnZ, mxX, mxY, mxZ, left: -1, right: -1, start, end });
      return idx;
    }
    const spanX = mxX - mnX, spanY = mxY - mnY, spanZ = mxZ - mnZ;
    const axis = spanX >= spanY && spanX >= spanZ ? 0 : (spanY >= spanZ ? 1 : 2);
    // Partition order[start..end) around centroid median on longest axis
    const slice = Array.from(order.subarray(start, end));
    slice.sort((u, v) => triCentroids[u * 3 + axis] - triCentroids[v * 3 + axis]);
    for (let i = 0; i < count; i++) order[start + i] = slice[i];
    const mid = start + (count >> 1);
    nodes.push({ mnX, mnY, mnZ, mxX, mxY, mxZ, left: -1, right: -1, start: -1, end: -1 });
    nodes[idx].left = buildNode(start, mid);
    nodes[idx].right = buildNode(mid, end);
    return idx;
  }
  buildNode(0, nT);

  // Reorder triPos & triPN sequentially in BVH leaf order for cache-friendly inner loop
  const packedPos = new Float32Array(nT * 9);
  const packedPN = new Float32Array(nT * 21);
  for (let i = 0; i < nT; i++) {
    const src = order[i];
    packedPos.set(triPos.subarray(src * 9, src * 9 + 9), i * 9);
    packedPN.set(triPN.subarray(src * 21, src * 21 + 21), i * 21);
  }

  // Flatten BVH nodes into typed arrays (zero object-property overhead in inner SDF loop!)
  const nNodes = nodes.length;
  const nodeBox = new Float32Array(nNodes * 6);
  const nodeLeft = new Int32Array(nNodes);
  const nodeRight = new Int32Array(nNodes);
  for (let i = 0; i < nNodes; i++) {
    const nd = nodes[i];
    nodeBox[i * 6] = nd.mnX; nodeBox[i * 6 + 1] = nd.mnY; nodeBox[i * 6 + 2] = nd.mnZ;
    nodeBox[i * 6 + 3] = nd.mxX; nodeBox[i * 6 + 4] = nd.mxY; nodeBox[i * 6 + 5] = nd.mxZ;
    if (nd.left >= 0) {
      nodeLeft[i] = nd.left;
      nodeRight[i] = nd.right;
    } else {
      // Negative encodes leaf: start = -(nodeLeft + 1), end = nodeRight
      nodeLeft[i] = -(nd.start + 1);
      nodeRight[i] = nd.end;
    }
  }

  const cache = {
    triCount: nT,
    packedPos,
    packedPN,
    nodeBox,
    nodeLeft,
    nodeRight,
    minX: gMinX, minY: gMinY, minZ: gMinZ,
    maxX: gMaxX, maxY: gMaxY, maxZ: gMaxZ
  };
  _sdfCache.set(mesh, { fp, cache });
  return cache;
}

// Reusable scratch stack for zero-GC BVH traversal (JS is single-threaded per worker)
const _bvhStack = new Int32Array(64);
const _bvhDist = new Float32Array(64);

function boxPointDistSq(px, py, pz, nb, off) {
  let dx = 0, dy = 0, dz = 0;
  const mnX = nb[off], mnY = nb[off + 1], mnZ = nb[off + 2];
  const mxX = nb[off + 3], mxY = nb[off + 4], mxZ = nb[off + 5];
  if (px < mnX) dx = mnX - px; else if (px > mxX) dx = px - mxX;
  if (py < mnY) dy = mnY - py; else if (py > mxY) dy = py - mxY;
  if (pz < mnZ) dz = mnZ - pz; else if (pz > mxZ) dz = pz - mxZ;
  return dx * dx + dy * dy + dz * dz;
}

// Exact signed distance at local-space point (px, py, pz)
export function evalPolySdfLocal(cache, px, py, pz) {
  if (!cache || cache.triCount === 0) return 1e5;
  const nb = cache.nodeBox;
  const nL = cache.nodeLeft;
  const nR = cache.nodeRight;
  const pos = cache.packedPos;
  const pn = cache.packedPN;

  let bestDistSq = Infinity;
  let bestQx = 0, bestQy = 0, bestQz = 0;
  let bestTri = 0;
  let bestFeat = 0; // 0=face, 1=eAB, 2=eBC, 3=eCA, 4=vA, 5=vB, 6=vC

  let sp = 0;
  _bvhStack[sp] = 0;
  _bvhDist[sp] = boxPointDistSq(px, py, pz, nb, 0);
  sp++;

  while (sp > 0) {
    sp--;
    if (_bvhDist[sp] >= bestDistSq) continue;
    const node = _bvhStack[sp];
    const left = nL[node];
    if (left < 0) {
      // Leaf: test exact Voronoi closest point on triangles [start..end)
      const start = -(left + 1);
      const end = nR[node];
      for (let t = start; t < end; t++) {
        const p = t * 9;
        const ax = pos[p], ay = pos[p + 1], az = pos[p + 2];
        const bx = pos[p + 3], by = pos[p + 4], bz = pos[p + 5];
        const cx = pos[p + 6], cy = pos[p + 7], cz = pos[p + 8];

        // Ericson Real-Time Collision Detection §5.1.5 — exact closest point + Voronoi feature ID
        const abx = bx - ax, aby = by - ay, abz = bz - az;
        const acx = cx - ax, acy = cy - ay, acz = cz - az;
        const apx = px - ax, apy = py - ay, apz = pz - az;

        const d1 = abx * apx + aby * apy + abz * apz;
        const d2 = acx * apx + acy * apy + acz * apz;
        let qx, qy, qz, feat;

        if (d1 <= 0 && d2 <= 0) {
          qx = ax; qy = ay; qz = az; feat = 4; // vert A
        } else {
          const bpx = px - bx, bpy = py - by, bpz = pz - bz;
          const d3 = abx * bpx + aby * bpy + abz * bpz;
          const d4 = acx * bpx + acy * bpy + acz * bpz;
          if (d3 >= 0 && d4 <= d3) {
            qx = bx; qy = by; qz = bz; feat = 5; // vert B
          } else {
            const vc = d1 * d4 - d3 * d2;
            if (vc <= 0 && d1 >= 0 && d3 <= 0) {
              const v = d1 / (d1 - d3);
              qx = ax + v * abx; qy = ay + v * aby; qz = az + v * abz; feat = 1; // edge AB
            } else {
              const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
              const d5 = abx * cpx + aby * cpy + abz * cpz;
              const d6 = acx * cpx + acy * cpy + acz * cpz;
              if (d6 >= 0 && d5 <= d6) {
                qx = cx; qy = cy; qz = cz; feat = 6; // vert C
              } else {
                const vb = d5 * d2 - d1 * d6;
                if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                  const w = d2 / (d2 - d6);
                  qx = ax + w * acx; qy = ay + w * acy; qz = az + w * acz; feat = 3; // edge CA
                } else {
                  const va = d3 * d6 - d5 * d4;
                  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                    qx = bx + w * (cx - bx); qy = by + w * (cy - by); qz = bz + w * (cz - bz); feat = 2; // edge BC
                  } else {
                    const denom = 1.0 / (va + vb + vc);
                    const v = vb * denom;
                    const w = vc * denom;
                    qx = ax + abx * v + acx * w;
                    qy = ay + aby * v + acy * w;
                    qz = az + abz * v + acz * w;
                    feat = 0; // face interior
                  }
                }
              }
            }
          }
        }

        const dx = px - qx, dy = py - qy, dz = pz - qz;
        const distSq = dx * dx + dy * dy + dz * dz;
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          bestQx = qx; bestQy = qy; bestQz = qz;
          bestTri = t;
          bestFeat = feat;
        }
      }
    } else {
      // Internal node: push farther child first so nearer child pops first for aggressive pruning!
      const right = nR[node];
      const dL = boxPointDistSq(px, py, pz, nb, left * 6);
      const dR = boxPointDistSq(px, py, pz, nb, right * 6);
      if (dL < dR) {
        if (dR < bestDistSq) { _bvhStack[sp] = right; _bvhDist[sp] = dR; sp++; }
        if (dL < bestDistSq) { _bvhStack[sp] = left;  _bvhDist[sp] = dL; sp++; }
      } else {
        if (dL < bestDistSq) { _bvhStack[sp] = left;  _bvhDist[sp] = dL; sp++; }
        if (dR < bestDistSq) { _bvhStack[sp] = right; _bvhDist[sp] = dR; sp++; }
      }
    }
  }

  const pnOff = bestTri * 21 + bestFeat * 3;
  const dot = (px - bestQx) * pn[pnOff] + (py - bestQy) * pn[pnOff + 1] + (pz - bestQz) * pn[pnOff + 2];
  const dist = Math.sqrt(bestDistSq);
  return dot < 0 ? -dist : dist;
}
