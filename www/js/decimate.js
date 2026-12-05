// Watertight 2-Manifold Quadric Error Metric (QEM) Mesh Decimator
// - Reduces dense voxel/SDF meshes to crisp low-poly game assets (e.g. 3,500 tris -> 150-300 tris)
// - Preserves sharp silhouette edges, color boundaries, and per-part PBR materials
// - Enforces the topological Link Condition + normal-flip guard so exports stay 100% 2-manifold watertight!

class MinHeap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  push(item) {
    const a = this.a;
    let i = a.length;
    a.push(item);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].cost <= item.cost) break;
      a[i] = a[p];
      i = p;
    }
    a[i] = item;
  }
  pop() {
    const a = this.a;
    const n = a.length;
    if (n === 0) return null;
    const top = a[0];
    const last = a.pop();
    if (n > 1) {
      let i = 0;
      const half = (n - 1) >> 1;
      while (i < half) {
        let l = (i << 1) + 1;
        const r = l + 1;
        if (r < n - 1 && a[r].cost < a[l].cost) l = r;
        if (last.cost <= a[l].cost) break;
        a[i] = a[l];
        i = l;
      }
      a[i] = last;
    }
    return top;
  }
}

function addPlaneQuadric(Q, off, a, b, c, d, w = 1.0) {
  Q[off]     += w * a * a;
  Q[off + 1] += w * a * b;
  Q[off + 2] += w * a * c;
  Q[off + 3] += w * a * d;
  Q[off + 4] += w * b * b;
  Q[off + 5] += w * b * c;
  Q[off + 6] += w * b * d;
  Q[off + 7] += w * c * c;
  Q[off + 8] += w * c * d;
  Q[off + 9] += w * d * d;
}

function evalQuadric(q, x, y, z) {
  const err =
    q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x +
    q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y +
    q[7] * z * z + 2 * q[8] * z + q[9];
  return err > 0 ? err : 0;
}

function solveOptimalPoint(q, ux, uy, uz, vx, vy, vz, out) {
  const a00 = q[0], a01 = q[1], a02 = q[2], b0 = q[3];
  const a11 = q[4], a12 = q[5], b1 = q[6];
  const a22 = q[7], b2 = q[8];

  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const det = a00 * c00 + a01 * c01 + a02 * c02;

  const mx = (ux + vx) * 0.5, my = (uy + vy) * 0.5, mz = (uz + vz) * 0.5;
  const edgeLen = Math.hypot(vx - ux, vy - uy, vz - uz);

  if (Math.abs(det) > 1e-8) {
    const c11 = a00 * a22 - a02 * a02;
    const c12 = a01 * a02 - a00 * a12;
    const c22 = a00 * a11 - a01 * a01;
    const inv = -1.0 / det;
    const px = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
    const py = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
    const pz = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
    if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz) &&
        Math.hypot(px - mx, py - my, pz - mz) <= Math.max(edgeLen * 1.15, 0.02)) {
      out[0] = px; out[1] = py; out[2] = pz;
      return evalQuadric(q, px, py, pz);
    }
  }

  const eu = evalQuadric(q, ux, uy, uz);
  const ev = evalQuadric(q, vx, vy, vz);
  const em = evalQuadric(q, mx, my, mz);
  if (eu <= ev && eu <= em) { out[0] = ux; out[1] = uy; out[2] = uz; return eu; }
  if (ev <= em)             { out[0] = vx; out[1] = vy; out[2] = vz; return ev; }
  out[0] = mx; out[1] = my; out[2] = mz;
  return em;
}

export function decimateMesh(mesh, targetTriangles) {
  const { vertCount: V, triCount: T } = mesh;
  if (!mesh || T <= targetTriangles || targetTriangles < 16 || V < 8) return mesh;

  const pos = new Float32Array(mesh.positions);
  const col = new Float32Array(mesh.colors);
  const mat = new Float32Array(mesh.mats);
  const triVerts = new Int32Array(mesh.indices);
  const triAlive = new Uint8Array(T).fill(1);
  const vertAlive = new Uint8Array(V).fill(1);
  const vertVer = new Int32Array(V);
  const vertTris = Array.from({ length: V }, () => []);
  const Q = new Float64Array(V * 10);

  // Precompute triangle normals + initial face quadrics + edge-to-tri adjacency for seam detection
  const triNorm = new Float32Array(T * 3);
  const edgeTris = new Map();

  for (let t = 0; t < T; t++) {
    const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
    vertTris[a].push(t); vertTris[b].push(t); vertTris[c].push(t);
    const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    const ux = pos[b * 3] - ax, uy = pos[b * 3 + 1] - ay, uz = pos[b * 3 + 2] - az;
    const vx = pos[c * 3] - ax, vy = pos[c * 3 + 1] - ay, vz = pos[c * 3 + 2] - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-12) {
      nx /= len; ny /= len; nz /= len;
      triNorm[t * 3] = nx; triNorm[t * 3 + 1] = ny; triNorm[t * 3 + 2] = nz;
      const d = -(nx * ax + ny * ay + nz * az);
      const areaW = Math.max(1e-5, len * 0.5);
      addPlaneQuadric(Q, a * 10, nx, ny, nz, d, areaW);
      addPlaneQuadric(Q, b * 10, nx, ny, nz, d, areaW);
      addPlaneQuadric(Q, c * 10, nx, ny, nz, d, areaW);
    }

    const pairs = [[a, b], [b, c], [c, a]];
    for (let i = 0; i < 3; i++) {
      const u = pairs[i][0] < pairs[i][1] ? pairs[i][0] : pairs[i][1];
      const v = pairs[i][0] < pairs[i][1] ? pairs[i][1] : pairs[i][0];
      const k = u * V + v;
      let pair = edgeTris.get(k);
      if (!pair) { pair = [t, -1]; edgeTris.set(k, pair); }
      else if (pair[1] === -1) pair[1] = t;
    }
  }

  // Add sharp-crease & color/material boundary protection planes so silhouettes & colors stay crisp!
  for (const [k, pair] of edgeTris.entries()) {
    const t1 = pair[0], t2 = pair[1];
    const u = Math.floor(k / V), v = k - u * V;
    const ex = pos[v * 3] - pos[u * 3];
    const ey = pos[v * 3 + 1] - pos[u * 3 + 1];
    const ez = pos[v * 3 + 2] - pos[u * 3 + 2];
    const elen = Math.hypot(ex, ey, ez);
    if (elen < 1e-8) continue;

    let penalty = 0;
    if (t2 === -1) {
      penalty = 10.0; // Open boundary lock
    } else {
      const n1x = triNorm[t1 * 3], n1y = triNorm[t1 * 3 + 1], n1z = triNorm[t1 * 3 + 2];
      const n2x = triNorm[t2 * 3], n2y = triNorm[t2 * 3 + 1], n2z = triNorm[t2 * 3 + 2];
      const dot = n1x * n2x + n1y * n2y + n1z * n2z;
      if (dot < 0.86) penalty = Math.max(penalty, (1.0 - dot) * 3.0 * elen * elen);
      const colDiff = Math.abs(col[u * 3] - col[v * 3]) + Math.abs(col[u * 3 + 1] - col[v * 3 + 1]) + Math.abs(col[u * 3 + 2] - col[v * 3 + 2]);
      const matDiff = Math.abs(mat[u * 2] - mat[v * 2]) + Math.abs(mat[u * 2 + 1] - mat[v * 2 + 1]);
      if (colDiff > 0.12 || matDiff > 0.15) penalty = Math.max(penalty, 2.5 * elen * elen);
    }

    if (penalty > 0) {
      const anX = t2 >= 0 ? triNorm[t1 * 3] + triNorm[t2 * 3] : triNorm[t1 * 3];
      const anY = t2 >= 0 ? triNorm[t1 * 3 + 1] + triNorm[t2 * 3 + 1] : triNorm[t1 * 3 + 1];
      const anZ = t2 >= 0 ? triNorm[t1 * 3 + 2] + triNorm[t2 * 3 + 2] : triNorm[t1 * 3 + 2];
      let px = ey * anZ - ez * anY;
      let py = ez * anX - ex * anZ;
      let pz = ex * anY - ey * anX;
      const pl = Math.hypot(px, py, pz);
      if (pl > 1e-8) {
        px /= pl; py /= pl; pz /= pl;
        const d = -(px * pos[u * 3] + py * pos[u * 3 + 1] + pz * pos[u * 3 + 2]);
        addPlaneQuadric(Q, u * 10, px, py, pz, d, penalty);
        addPlaneQuadric(Q, v * 10, px, py, pz, d, penalty);
      }
    }
  }

  const qSum = new Float64Array(10);
  const optPt = new Float64Array(3);
  const heap = new MinHeap();

  const evaluateEdge = (u, v) => {
    const u10 = u * 10, v10 = v * 10;
    for (let i = 0; i < 10; i++) qSum[i] = Q[u10 + i] + Q[v10 + i];
    const ux = pos[u * 3], uy = pos[u * 3 + 1], uz = pos[u * 3 + 2];
    const vx = pos[v * 3], vy = pos[v * 3 + 1], vz = pos[v * 3 + 2];
    let cost = solveOptimalPoint(qSum, ux, uy, uz, vx, vy, vz, optPt);
    // Mild penalty for collapsing across very different colors/materials so material borders stay sharp
    const colJump = Math.abs(col[u * 3] - col[v * 3]) + Math.abs(col[u * 3 + 1] - col[v * 3 + 1]) + Math.abs(col[u * 3 + 2] - col[v * 3 + 2]);
    const matJump = Math.abs(mat[u * 2] - mat[v * 2]) + Math.abs(mat[u * 2 + 1] - mat[v * 2 + 1]);
    if (colJump > 0.15 || matJump > 0.15) cost += 0.0025 * (colJump + matJump);
    heap.push({
      cost,
      u, v,
      vu: vertVer[u],
      vv: vertVer[v],
      px: optPt[0], py: optPt[1], pz: optPt[2]
    });
  };

  for (const k of edgeTris.keys()) {
    const u = Math.floor(k / V), v = k - u * V;
    evaluateEdge(u, v);
  }
  edgeTris.clear();

  // Helpers to check 2-manifold Link Condition + no inverted/degenerate triangles
  const nU = new Set();
  const nV = new Set();
  const sharedTris = [];
  const commonVerts = [];

  let aliveTriCount = T;

  while (aliveTriCount > targetTriangles && heap.size > 0) {
    const e = heap.pop();
    const { u, v, vu, vv, px, py, pz } = e;
    if (!vertAlive[u] || !vertAlive[v] || vertVer[u] !== vu || vertVer[v] !== vv) continue;

    // Gather live neighbor sets & shared triangles
    nU.clear();
    nV.clear();
    sharedTris.length = 0;

    const uTris = vertTris[u];
    const vTris = vertTris[v];

    for (let i = 0; i < uTris.length; i++) {
      const t = uTris[i];
      if (!triAlive[t]) continue;
      const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
      if (a !== u) nU.add(a);
      if (b !== u) nU.add(b);
      if (c !== u) nU.add(c);
      if (a === v || b === v || c === v) sharedTris.push(t);
    }

    // Strict closed-manifold interior edge: must share exactly 2 triangles!
    if (sharedTris.length !== 2) continue;

    for (let i = 0; i < vTris.length; i++) {
      const t = vTris[i];
      if (!triAlive[t]) continue;
      const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
      if (a !== v) nV.add(a);
      if (b !== v) nV.add(b);
      if (c !== v) nV.add(c);
    }

    // Link Condition: |N(u) ∩ N(v)| must equal EXACTLY 2 (the 2 opposite vertices of sharedTris)!
    commonVerts.length = 0;
    for (const w of nU) {
      if (w !== v && nV.has(w)) commonVerts.push(w);
    }
    if (commonVerts.length !== 2) continue;

    // Prevent collapsing a 4-triangle tetrahedron component into a 0-volume degenerate shell
    const w1 = commonVerts[0], w2 = commonVerts[1];
    let w1Deg = 0, w2Deg = 0;
    let w12Shared = false;
    for (let i = 0; i < vertTris[w1].length; i++) {
      const t = vertTris[w1][i];
      if (!triAlive[t]) continue;
      w1Deg++;
      const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
      if ((a === w2 || b === w2 || c === w2) && a !== u && b !== u && c !== u && a !== v && b !== v && c !== v) {
        w12Shared = true;
      }
    }
    for (let i = 0; i < vertTris[w2].length; i++) {
      if (triAlive[vertTris[w2][i]]) w2Deg++;
    }
    if (w1Deg <= 3 || w2Deg <= 3) continue;
    // Also check no existing triangle already connects (u, w1, w2) or (v, w1, w2) when w1-w2 is an edge
    if (w12Shared && nU.size <= 3 && nV.size <= 3) continue;

    // Verify NO surviving incident triangle flips normal or becomes degenerate at (px, py, pz)!
    let flip = false;
    const checkList = (list, movedVert) => {
      for (let i = 0; i < list.length; i++) {
        const t = list[i];
        if (!triAlive[t] || t === sharedTris[0] || t === sharedTris[1]) continue;
        const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
        const ax = a === movedVert ? px : pos[a * 3];
        const ay = a === movedVert ? py : pos[a * 3 + 1];
        const az = a === movedVert ? pz : pos[a * 3 + 2];
        const bx = b === movedVert ? px : pos[b * 3];
        const by = b === movedVert ? py : pos[b * 3 + 1];
        const bz = b === movedVert ? pz : pos[b * 3 + 2];
        const cx = c === movedVert ? px : pos[c * 3];
        const cy = c === movedVert ? py : pos[c * 3 + 1];
        const cz = c === movedVert ? pz : pos[c * 3 + 2];

        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (nLen < 1e-11) { flip = true; return; }
        const dot = (nx * triNorm[t * 3] + ny * triNorm[t * 3 + 1] + nz * triNorm[t * 3 + 2]) / nLen;
        if (dot < 0.25) { flip = true; return; }
      }
    };
    checkList(uTris, u);
    if (!flip) checkList(vTris, v);
    if (flip) continue;

    // Commit collapse: merge v into u at (px, py, pz)!
    const ux = pos[u * 3], uy = pos[u * 3 + 1], uz = pos[u * 3 + 2];
    const vx = pos[v * 3], vy = pos[v * 3 + 1], vz = pos[v * 3 + 2];
    const dx = vx - ux, dy = vy - uy, dz = vz - uz;
    const dSq = dx * dx + dy * dy + dz * dz;
    const alpha = dSq > 1e-12 ? Math.max(0, Math.min(1, ((px - ux) * dx + (py - uy) * dy + (pz - uz) * dz) / dSq)) : 0.5;

    pos[u * 3] = px; pos[u * 3 + 1] = py; pos[u * 3 + 2] = pz;
    // Blend color/mat smoothly when similar, snap toward closer endpoint across sharp color seams
    const cDiff = Math.abs(col[u * 3] - col[v * 3]) + Math.abs(col[u * 3 + 1] - col[v * 3 + 1]) + Math.abs(col[u * 3 + 2] - col[v * 3 + 2]);
    const wBlend = cDiff > 0.15 ? (alpha > 0.5 ? 1 : 0) : alpha;
    col[u * 3]     += (col[v * 3]     - col[u * 3])     * wBlend;
    col[u * 3 + 1] += (col[v * 3 + 1] - col[u * 3 + 1]) * wBlend;
    col[u * 3 + 2] += (col[v * 3 + 2] - col[u * 3 + 2]) * wBlend;

    const uR = Math.abs(mat[u * 2]), vR = Math.abs(mat[v * 2]);
    const flatOut = wBlend >= 0.5 ? (mat[v * 2] < 0) : (mat[u * 2] < 0);
    const mergedR = uR + (vR - uR) * wBlend;
    mat[u * 2] = flatOut ? -mergedR : mergedR;
    mat[u * 2 + 1] += (mat[v * 2 + 1] - mat[u * 2 + 1]) * wBlend;

    const u10 = u * 10, v10 = v * 10;
    for (let i = 0; i < 10; i++) Q[u10 + i] += Q[v10 + i];

    triAlive[sharedTris[0]] = 0;
    triAlive[sharedTris[1]] = 0;
    aliveTriCount -= 2;
    vertAlive[v] = 0;
    vertVer[u]++;

    // Redirect all surviving triangles of v to u and compact uTris
    const compactU = [];
    for (let i = 0; i < uTris.length; i++) {
      if (triAlive[uTris[i]]) compactU.push(uTris[i]);
    }
    for (let i = 0; i < vTris.length; i++) {
      const t = vTris[i];
      if (!triAlive[t]) continue;
      if (triVerts[t * 3] === v) triVerts[t * 3] = u;
      if (triVerts[t * 3 + 1] === v) triVerts[t * 3 + 1] = u;
      if (triVerts[t * 3 + 2] === v) triVerts[t * 3 + 2] = u;
      compactU.push(t);
    }
    vertTris[u] = compactU;
    vertTris[v] = [];

    // Update triangle normals & re-queue all live edges touching u
    nU.clear();
    for (let i = 0; i < compactU.length; i++) {
      const t = compactU[i];
      const a = triVerts[t * 3], b = triVerts[t * 3 + 1], c = triVerts[t * 3 + 2];
      const e1x = pos[b * 3] - pos[a * 3], e1y = pos[b * 3 + 1] - pos[a * 3 + 1], e1z = pos[b * 3 + 2] - pos[a * 3 + 2];
      const e2x = pos[c * 3] - pos[a * 3], e2y = pos[c * 3 + 1] - pos[a * 3 + 1], e2z = pos[c * 3 + 2] - pos[a * 3 + 2];
      let nx = e1y * e2z - e1z * e2y;
      let ny = e1z * e2x - e1x * e2z;
      let nz = e1x * e2y - e1y * e2x;
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      triNorm[t * 3] = nx / nl; triNorm[t * 3 + 1] = ny / nl; triNorm[t * 3 + 2] = nz / nl;
      if (a !== u) nU.add(a);
      if (b !== u) nU.add(b);
      if (c !== u) nU.add(c);
    }
    for (const w of nU) {
      evaluateEdge(u < w ? u : w, u < w ? w : u);
    }
  }

  // Compact surviving vertices & triangles and compute fresh area-weighted normals
  const remap = new Int32Array(V).fill(-1);
  let outVerts = 0;
  for (let t = 0; t < T; t++) {
    if (!triAlive[t]) continue;
    for (let k = 0; k < 3; k++) {
      const vi = triVerts[t * 3 + k];
      if (remap[vi] === -1) remap[vi] = outVerts++;
    }
  }

  const outPos = new Float32Array(outVerts * 3);
  const outNorm = new Float32Array(outVerts * 3);
  const outCol = new Float32Array(outVerts * 3);
  const outMat = new Float32Array(outVerts * 2);
  const outIdx = new Uint32Array(aliveTriCount * 3);

  for (let i = 0; i < V; i++) {
    const ni = remap[i];
    if (ni === -1) continue;
    outPos[ni * 3] = pos[i * 3]; outPos[ni * 3 + 1] = pos[i * 3 + 1]; outPos[ni * 3 + 2] = pos[i * 3 + 2];
    outCol[ni * 3] = col[i * 3]; outCol[ni * 3 + 1] = col[i * 3 + 1]; outCol[ni * 3 + 2] = col[i * 3 + 2];
    outMat[ni * 2] = mat[i * 2]; outMat[ni * 2 + 1] = mat[i * 2 + 1];
  }

  let io = 0;
  for (let t = 0; t < T; t++) {
    if (!triAlive[t]) continue;
    const a = remap[triVerts[t * 3]];
    const b = remap[triVerts[t * 3 + 1]];
    const c = remap[triVerts[t * 3 + 2]];
    outIdx[io++] = a; outIdx[io++] = b; outIdx[io++] = c;
    const e1x = outPos[b * 3] - outPos[a * 3], e1y = outPos[b * 3 + 1] - outPos[a * 3 + 1], e1z = outPos[b * 3 + 2] - outPos[a * 3 + 2];
    const e2x = outPos[c * 3] - outPos[a * 3], e2y = outPos[c * 3 + 1] - outPos[a * 3 + 1], e2z = outPos[c * 3 + 2] - outPos[a * 3 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    outNorm[a * 3] += nx; outNorm[a * 3 + 1] += ny; outNorm[a * 3 + 2] += nz;
    outNorm[b * 3] += nx; outNorm[b * 3 + 1] += ny; outNorm[b * 3 + 2] += nz;
    outNorm[c * 3] += nx; outNorm[c * 3 + 1] += ny; outNorm[c * 3 + 2] += nz;
  }

  for (let i = 0; i < outVerts; i++) {
    const nx = outNorm[i * 3], ny = outNorm[i * 3 + 1], nz = outNorm[i * 3 + 2];
    const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    outNorm[i * 3] = nx / nl; outNorm[i * 3 + 1] = ny / nl; outNorm[i * 3 + 2] = nz / nl;
  }

  return {
    positions: outPos,
    normals: outNorm,
    colors: outCol,
    mats: outMat,
    indices: outIdx,
    vertCount: outVerts,
    triCount: aliveTriCount
  };
}
