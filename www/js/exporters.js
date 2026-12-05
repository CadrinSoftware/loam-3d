// Multi-Format 3D Exporters & Topology Verifier
// - .GLB (glTF 2.0): Preserves per-part roughness & metallic finishes via quantized PBR material buckets
// - .STL (Binary): Watertight mm-scaled export with live edge-manifold & dimension verification
// - .OBJ (Wavefront): Universal mesh with normals and vertex colors

import { eulerToMat3, hexToRgb, srgbToLinear } from './math.js';
import { SparseBrickMesher } from './mesher.js';
import { createStudioWorker } from './create-worker.js';
import { decimateMesh } from './decimate.js';
import { getClayVolume } from './sculpt.js';
import { triangulatePolyMesh } from './polymesh.js';
import { getDisplayPolyMesh } from './subdiv.js';

export function attachClayPayloads(shapes) {
  if (!Array.isArray(shapes)) return shapes;
  return shapes.map(s => {
    if (!s || s.type !== 'clay' || s._clayPayload) return s;
    const vol = getClayVolume(s.clay?.id);
    if (!vol) return s;
    return {
      ...s,
      _clayPayload: { id: vol.id, res: vol.res, half: [...vol.half], data: vol.data, version: vol.version }
    };
  });
}

// Build exact shared-vertex watertight PBR triangle mesh directly from Blocky Poly / Sub-D shapes
// (Preserves razor-sharp geometry & exact triangle counts without voxelization!)
export function buildPolyExportMesh(meshShapes) {
  const parts = [];
  let totalVerts = 0;
  let totalIdx = 0;

  for (const s of meshShapes) {
    if (!s || s.visible === false || s.type !== 'mesh' || !s.mesh || !s.mesh.faces?.length) continue;
    const disp = getDisplayPolyMesh(s.mesh);
    // Use shared-vertex smooth topology indexing so verifyMeshTopology validates 0 open edges;
    // crisp flat shading is encoded via negative roughness in mats[v*2] (honored by GLB & PBR shader)!
    const tri = triangulatePolyMesh(disp, false);
    if (tri.triCount === 0) continue;
    const isFlat = !!s.flat || (s.mesh.subdiv || 0) === 0;
    const copies = s.mirrorX ? 2 : 1;
    const vCount = tri.positions.length / 3;
    parts.push({ shape: s, tri, isFlat, copies, vCount });
    totalVerts += vCount * copies;
    totalIdx += tri.indices.length * copies;
  }

  if (totalVerts === 0 || totalIdx === 0) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      colors: new Float32Array(0),
      mats: new Float32Array(0),
      indices: new Uint32Array(0),
      vertCount: 0,
      triCount: 0
    };
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);
  const mats = new Float32Array(totalVerts * 2);
  const indices = new Uint32Array(totalIdx);

  let vOff = 0;
  let iOff = 0;
  for (const { shape: s, tri, isFlat, copies, vCount } of parts) {
    const m = eulerToMat3(s.rot[0], s.rot[1], s.rot[2]);
    const sx = Math.max(0.02, Math.abs(s.scale[0]));
    const sy = Math.max(0.02, Math.abs(s.scale[1]));
    const sz = Math.max(0.02, Math.abs(s.scale[2]));
    const invSx = 1 / sx, invSy = 1 / sy, invSz = 1 / sz;
    const px = s.pos[0], py = s.pos[1], pz = s.pos[2];
    const rgb = hexToRgb(s.color);
    const rough = Math.max(0.06, Math.min(0.98, s.roughness ?? 0.42));
    const encodedRough = isFlat ? -rough : rough;
    const metal = Math.max(0, Math.min(1, s.metallic ?? 0.05));

    for (let copy = 0; copy < copies; copy++) {
      const mir = copy === 1 ? -1 : 1;
      for (let v = 0; v < vCount; v++) {
        const lx = tri.positions[v * 3] * sx;
        const ly = tri.positions[v * 3 + 1] * sy;
        const lz = tri.positions[v * 3 + 2] * sz;
        const wx = (px + m[0] * lx + m[1] * ly + m[2] * lz) * mir;
        const wy = py + m[3] * lx + m[4] * ly + m[5] * lz;
        const wz = pz + m[6] * lx + m[7] * ly + m[8] * lz;

        const nlx = tri.normals[v * 3] * invSx;
        const nly = tri.normals[v * 3 + 1] * invSy;
        const nlz = tri.normals[v * 3 + 2] * invSz;
        let nwx = (m[0] * nlx + m[1] * nly + m[2] * nlz) * mir;
        let nwy = m[3] * nlx + m[4] * nly + m[5] * nlz;
        let nwz = m[6] * nlx + m[7] * nly + m[8] * nlz;
        const nl = Math.hypot(nwx, nwy, nwz) || 1;
        nwx /= nl; nwy /= nl; nwz /= nl;

        const dv = (vOff + v) * 3;
        positions[dv] = wx; positions[dv + 1] = wy; positions[dv + 2] = wz;
        normals[dv] = nwx; normals[dv + 1] = nwy; normals[dv + 2] = nwz;
        colors[dv] = rgb[0]; colors[dv + 1] = rgb[1]; colors[dv + 2] = rgb[2];
        const dm = (vOff + v) * 2;
        mats[dm] = encodedRough; mats[dm + 1] = metal;
      }
      if (mir > 0) {
        for (let k = 0; k < tri.indices.length; k++) indices[iOff + k] = tri.indices[k] + vOff;
      } else {
        for (let k = 0; k < tri.indices.length; k += 3) {
          indices[iOff + k]     = tri.indices[k] + vOff;
          indices[iOff + k + 1] = tri.indices[k + 2] + vOff;
          indices[iOff + k + 2] = tri.indices[k + 1] + vOff;
        }
      }
      vOff += vCount;
      iOff += tri.indices.length;
    }
  }

  return { positions, normals, colors, mats, indices, vertCount: totalVerts, triCount: totalIdx / 3 };
}

function concatExportMeshes(a, b) {
  if (!a || a.triCount === 0) return b;
  if (!b || b.triCount === 0) return a;
  const vertCount = a.vertCount + b.vertCount;
  const idxCount = a.indices.length + b.indices.length;
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const colors = new Float32Array(vertCount * 3);
  const mats = new Float32Array(vertCount * 2);
  const indices = new Uint32Array(idxCount);

  positions.set(a.positions, 0); positions.set(b.positions, a.vertCount * 3);
  normals.set(a.normals, 0);     normals.set(b.normals, a.vertCount * 3);
  colors.set(a.colors, 0);       colors.set(b.colors, a.vertCount * 3);
  mats.set(a.mats, 0);           mats.set(b.mats, a.vertCount * 2);
  indices.set(a.indices, 0);
  for (let i = 0; i < b.indices.length; i++) indices[a.indices.length + i] = b.indices[i] + a.vertCount;
  return { positions, normals, colors, mats, indices, vertCount, triCount: idxCount / 3 };
}

export function buildModelExport({ shapes, voxelSize, format, name, targetTriangles = 0, previewOnly = false }) {
  const polyShapes = Array.isArray(shapes) ? shapes.filter(s => s && s.visible !== false && s.type === 'mesh') : [];
  const sdfShapes = Array.isArray(shapes) ? shapes.filter(s => s && s.visible !== false && s.type !== 'mesh') : [];
  const sdfMesh = sdfShapes.length > 0 ? new SparseBrickMesher().buildMergedMesh(sdfShapes, voxelSize) : null;
  const polyMesh = polyShapes.length > 0 ? buildPolyExportMesh(polyShapes) : null;
  let mesh = concatExportMeshes(sdfMesh, polyMesh);
  if (!mesh || mesh.triCount === 0) return { triCount: 0 };
  const sourceTriCount = mesh.triCount;
  if (targetTriangles > 0 && mesh.triCount > targetTriangles) {
    mesh = decimateMesh(mesh, targetTriangles);
  }
  const topology = verifyMeshTopology(mesh);
  if (previewOnly) {
    return {
      previewMesh: {
        positions: mesh.positions,
        normals: mesh.normals,
        colors: mesh.colors,
        mats: mesh.mats,
        indices: mesh.indices,
        vertCount: mesh.vertCount,
        triCount: mesh.triCount
      },
      topology,
      triCount: mesh.triCount,
      sourceTriCount
    };
  }
  let bytes;
  if (format === 'glb') bytes = exportGLB(mesh, name);
  else if (format === 'stl') bytes = exportSTL(mesh);
  else bytes = exportOBJ(mesh, name);
  return { bytes, topology, triCount: mesh.triCount, sourceTriCount };
}

export async function prepareModelExport(request) {
  const hydratedRequest = { ...request, shapes: attachClayPayloads(request.shapes) };
  let worker, result;
  if (typeof Worker === 'function') {
    try {
      worker = createStudioWorker('export-worker.js');
      result = await new Promise(resolve => {
        worker.onmessage = event => resolve(event.data);
        worker.onerror = event => { event.preventDefault(); resolve(null); };
        worker.onmessageerror = () => resolve(null);
        worker.postMessage(hydratedRequest);
      });
    } catch {
      // Some browsers expose Worker but cannot start a module worker.
    } finally {
      worker?.terminate();
    }
    if (result?.error) throw new Error(result.error);
    if (result) return result;
  }
  await new Promise(resolve => setTimeout(resolve, 16));
  return buildModelExport(hydratedRequest);
}

// Verify mesh topology (0 open edges, 0 non-manifold edges) and exact physical dimensions in mm
export function verifyMeshTopology(mesh, scaleMm = 50.0) {
  const { positions, indices, vertCount, triCount } = mesh;
  const edgeCounts = new Map();
  let degenerateTris = 0;

  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3];
    const b = indices[t * 3 + 1];
    const c = indices[t * 3 + 2];
    if (a === b || b === c || a === c) {
      degenerateTris++;
      continue;
    }
    const pairs = [[a, b], [b, c], [c, a]];
    for (let i = 0; i < 3; i++) {
      const u = pairs[i][0], v = pairs[i][1];
      const k = u < v ? `${u},${v}` : `${v},${u}`;
      edgeCounts.set(k, (edgeCounts.get(k) || 0) + 1);
    }
  }

  let openEdges = 0;
  let nonManifoldEdges = 0;
  for (const cnt of edgeCounts.values()) {
    if (cnt === 1) openEdges++;
    else if (cnt !== 2) nonManifoldEdges++;
  }

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  const widthMm = vertCount > 0 ? Math.round((maxX - minX) * scaleMm * 10) / 10 : 0;
  const heightMm = vertCount > 0 ? Math.round((maxY - minY) * scaleMm * 10) / 10 : 0;
  const depthMm = vertCount > 0 ? Math.round((maxZ - minZ) * scaleMm * 10) / 10 : 0;

  return {
    watertight: openEdges === 0 && nonManifoldEdges === 0 && triCount > 0,
    openEdges,
    nonManifoldEdges,
    degenerateTris,
    widthMm,
    heightMm,
    depthMm
  };
}

// 1. Binary glTF 2.0 (.glb) with per-part PBR roughness, metallic & flat/smooth shading preserved
export function exportGLB(mesh, name = 'loam_model') {
  const { positions: rawPos, normals: rawNorm, colors: rawCol, mats, indices, vertCount: rawVertCount, triCount } = mesh;

  // Count flat-shaded triangles (encoded as negative roughness in mats[v*2])
  let flatTriCount = 0;
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    if ((mats[a * 2] < 0 ? 1 : 0) + (mats[b * 2] < 0 ? 1 : 0) + (mats[c * 2] < 0 ? 1 : 0) >= 2) {
      flatTriCount++;
    }
  }

  let positions = rawPos;
  let normals = rawNorm;
  let linColors;
  let vertCount = rawVertCount;

  // Group triangles by quantized (roughness, metallic) finish (step 0.05) so glossy, matte,
  // metallic, smooth, and faceted flat parts each keep their true appearance in Blender/Unity/Godot!
  const bucketMap = new Map();
  const buckets = [];
  const pushBucketTri = (a, b, c, outA, outB, outC) => {
    const rAvg = (Math.abs(mats[a * 2]) + Math.abs(mats[b * 2]) + Math.abs(mats[c * 2])) / 3;
    const mAvg = (mats[a * 2 + 1] + mats[b * 2 + 1] + mats[c * 2 + 1]) / 3;
    const rQ = Math.round(rAvg * 20) / 20;
    const mQ = Math.round(mAvg * 20) / 20;
    const key = `${rQ.toFixed(2)}_${mQ.toFixed(2)}`;
    let bucket = bucketMap.get(key);
    if (!bucket) {
      bucket = { rough: rQ, metal: mQ, indices: [] };
      bucketMap.set(key, bucket);
      buckets.push(bucket);
    }
    bucket.indices.push(outA, outB, outC);
  };

  if (flatTriCount === 0) {
    linColors = new Float32Array(vertCount * 3);
    for (let i = 0; i < vertCount; i++) {
      linColors[i * 3]     = srgbToLinear(rawCol[i * 3]);
      linColors[i * 3 + 1] = srgbToLinear(rawCol[i * 3 + 1]);
      linColors[i * 3 + 2] = srgbToLinear(rawCol[i * 3 + 2]);
    }
    for (let t = 0; t < triCount; t++) {
      const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
      pushBucketTri(a, b, c, a, b, c);
    }
  } else {
    // Preserve smooth verts for smooth tris + append unshared face-normal verts for flat tris
    vertCount = rawVertCount + flatTriCount * 3;
    positions = new Float32Array(vertCount * 3);
    normals = new Float32Array(vertCount * 3);
    linColors = new Float32Array(vertCount * 3);
    positions.set(rawPos, 0);
    normals.set(rawNorm, 0);
    for (let i = 0; i < rawVertCount; i++) {
      linColors[i * 3]     = srgbToLinear(rawCol[i * 3]);
      linColors[i * 3 + 1] = srgbToLinear(rawCol[i * 3 + 1]);
      linColors[i * 3 + 2] = srgbToLinear(rawCol[i * 3 + 2]);
    }
    let nextV = rawVertCount;
    for (let t = 0; t < triCount; t++) {
      const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
      const isFlat = (mats[a * 2] < 0 ? 1 : 0) + (mats[b * 2] < 0 ? 1 : 0) + (mats[c * 2] < 0 ? 1 : 0) >= 2;
      if (!isFlat) {
        pushBucketTri(a, b, c, a, b, c);
      } else {
        const ax = rawPos[a * 3], ay = rawPos[a * 3 + 1], az = rawPos[a * 3 + 2];
        const bx = rawPos[b * 3], by = rawPos[b * 3 + 1], bz = rawPos[b * 3 + 2];
        const cx = rawPos[c * 3], cy = rawPos[c * 3 + 1], cz = rawPos[c * 3 + 2];
        let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        let nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        const oa = nextV++, ob = nextV++, oc = nextV++;
        const src = [a, b, c], dst = [oa, ob, oc];
        for (let k = 0; k < 3; k++) {
          const s = src[k], d = dst[k];
          positions[d * 3] = rawPos[s * 3]; positions[d * 3 + 1] = rawPos[s * 3 + 1]; positions[d * 3 + 2] = rawPos[s * 3 + 2];
          normals[d * 3] = nx; normals[d * 3 + 1] = ny; normals[d * 3 + 2] = nz;
          linColors[d * 3] = linColors[s * 3]; linColors[d * 3 + 1] = linColors[s * 3 + 1]; linColors[d * 3 + 2] = linColors[s * 3 + 2];
        }
        pushBucketTri(a, b, c, oa, ob, oc);
      }
    }
  }

  const minPos = [Infinity, Infinity, Infinity];
  const maxPos = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertCount; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minPos[0]) minPos[0] = x; if (x > maxPos[0]) maxPos[0] = x;
    if (y < minPos[1]) minPos[1] = y; if (y > maxPos[1]) maxPos[1] = y;
    if (z < minPos[2]) minPos[2] = z; if (z > maxPos[2]) maxPos[2] = z;
  }

  const posBytes = positions.byteLength;
  const normBytes = normals.byteLength;
  const colBytes = linColors.byteLength;

  const bufferViews = [
    { buffer: 0, byteOffset: 0, byteLength: posBytes, target: 34962 },
    { buffer: 0, byteOffset: posBytes, byteLength: normBytes, target: 34962 },
    { buffer: 0, byteOffset: posBytes + normBytes, byteLength: colBytes, target: 34962 }
  ];

  const accessors = [
    { bufferView: 0, componentType: 5126, count: vertCount, type: 'VEC3', min: minPos, max: maxPos },
    { bufferView: 1, componentType: 5126, count: vertCount, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: vertCount, type: 'VEC3' }
  ];

  const materials = [];
  const primitives = [];
  const indexTypedArrays = [];

  let binOffset = posBytes + normBytes + colBytes;
  for (let bi = 0; bi < buckets.length; bi++) {
    const b = buckets[bi];
    const idxArr = new Uint32Array(b.indices);
    indexTypedArrays.push(idxArr);

    const bvIndex = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset: binOffset,
      byteLength: idxArr.byteLength,
      target: 34963
    });
    binOffset += idxArr.byteLength;

    const accIndex = accessors.length;
    accessors.push({
      bufferView: bvIndex,
      componentType: 5125,
      count: idxArr.length,
      type: 'SCALAR'
    });

    materials.push({
      name: `LoamMat_R${Math.round(b.rough * 100)}_M${Math.round(b.metal * 100)}`,
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        metallicFactor: b.metal,
        roughnessFactor: b.rough
      }
    });

    primitives.push({
      attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
      indices: accIndex,
      material: bi,
      mode: 4
    });
  }

  const binPaddedLength = (binOffset + 3) & ~3;

  const gltf = {
    asset: { version: '2.0', generator: 'LOAM 3D Mobile Sparse-Brick SDF' },
    scene: 0,
    scenes: [{ name, nodes: [0] }],
    nodes: [{ name, mesh: 0 }],
    materials,
    meshes: [{ name, primitives }],
    buffers: [{ byteLength: binPaddedLength }],
    bufferViews,
    accessors
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPaddedLength = (jsonBytes.length + 3) & ~3;
  const totalLength = 12 + 8 + jsonPaddedLength + 8 + binPaddedLength;

  const buffer = new ArrayBuffer(totalLength);
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  view.setUint32(0, 0x46546C67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);

  view.setUint32(12, jsonPaddedLength, true);
  view.setUint32(16, 0x4E4F534A, true);
  u8.set(jsonBytes, 20);
  for (let i = jsonBytes.length; i < jsonPaddedLength; i++) u8[20 + i] = 0x20;

  const binChunkOffset = 20 + jsonPaddedLength;
  view.setUint32(binChunkOffset, binPaddedLength, true);
  view.setUint32(binChunkOffset + 4, 0x004E4942, true);

  let cursor = binChunkOffset + 8;
  u8.set(new Uint8Array(positions.buffer, positions.byteOffset, posBytes), cursor); cursor += posBytes;
  u8.set(new Uint8Array(normals.buffer, normals.byteOffset, normBytes), cursor); cursor += normBytes;
  u8.set(new Uint8Array(linColors.buffer, linColors.byteOffset, colBytes), cursor); cursor += colBytes;
  for (const idxArr of indexTypedArrays) {
    u8.set(new Uint8Array(idxArr.buffer, idxArr.byteOffset, idxArr.byteLength), cursor);
    cursor += idxArr.byteLength;
  }

  return u8;
}

// 2. Binary .STL (1 studio unit = 50mm, Z-up for 3D slicers)
export function exportSTL(mesh, scaleMm = 50.0) {
  const { positions, indices, triCount } = mesh;
  const buffer = new ArrayBuffer(84 + triCount * 50);
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  const header = new TextEncoder().encode('LOAM 3D binary STL (millimeters)');
  u8.set(header.slice(0, 80), 0);
  view.setUint32(80, triCount, true);

  let offset = 84;
  for (let t = 0; t < triCount; t++) {
    const ia = indices[t * 3] * 3;
    const ib = indices[t * 3 + 1] * 3;
    const ic = indices[t * 3 + 2] * 3;

    const ax = positions[ia] * scaleMm, ay = -positions[ia + 2] * scaleMm, az = positions[ia + 1] * scaleMm;
    const bx = positions[ib] * scaleMm, by = -positions[ib + 2] * scaleMm, bz = positions[ib + 1] * scaleMm;
    const cx = positions[ic] * scaleMm, cy = -positions[ic + 2] * scaleMm, cz = positions[ic + 1] * scaleMm;

    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    view.setFloat32(offset, nx, true); offset += 4;
    view.setFloat32(offset, ny, true); offset += 4;
    view.setFloat32(offset, nz, true); offset += 4;

    view.setFloat32(offset, ax, true); offset += 4;
    view.setFloat32(offset, ay, true); offset += 4;
    view.setFloat32(offset, az, true); offset += 4;

    view.setFloat32(offset, bx, true); offset += 4;
    view.setFloat32(offset, by, true); offset += 4;
    view.setFloat32(offset, bz, true); offset += 4;

    view.setFloat32(offset, cx, true); offset += 4;
    view.setFloat32(offset, cy, true); offset += 4;
    view.setFloat32(offset, cz, true); offset += 4;

    view.setUint16(offset, 0, true); offset += 2;
  }

  return u8;
}

// 3. Wavefront .OBJ
export function exportOBJ(mesh, name = 'loam_model') {
  const { positions, normals, colors, indices, vertCount, triCount } = mesh;
  const lines = [`# LOAM 3D Export`, `o ${name}`];
  for (let i = 0; i < vertCount; i++) {
    lines.push(
      `v ${positions[i * 3].toFixed(5)} ${positions[i * 3 + 1].toFixed(5)} ${positions[i * 3 + 2].toFixed(5)} ` +
      `${colors[i * 3].toFixed(4)} ${colors[i * 3 + 1].toFixed(4)} ${colors[i * 3 + 2].toFixed(4)}`
    );
  }
  for (let i = 0; i < vertCount; i++) {
    lines.push(`vn ${normals[i * 3].toFixed(5)} ${normals[i * 3 + 1].toFixed(5)} ${normals[i * 3 + 2].toFixed(5)}`);
  }
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3] + 1;
    const b = indices[t * 3 + 1] + 1;
    const c = indices[t * 3 + 2] + 1;
    lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
  }
  return new TextEncoder().encode(lines.join('\n') + '\n');
}
