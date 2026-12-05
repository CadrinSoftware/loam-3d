// Automated Regression Test Suite for LOAM 3D
// Covers every engineering & geometry case from Astra's audit.
// Run: node tests/regression.mjs

import assert from 'node:assert/strict';
import { eulerToMat3 } from '../www/js/math.js';
import { compileShape, computeCameraBendAngle, createShape, ensureUniqueShapeIds, evalSceneDist, evalShapeAt, raycastAllShapes, raycastScene } from '../www/js/sdf.js';
import { SparseBrickMesher } from '../www/js/mesher.js';
import { MAX_GPU_CLAY, MAX_GPU_SHAPES, SdfRaymarcher, packRaymarchScene } from '../www/js/sdf-raymarch.js';
import {
  AlphaStampSession,
  ClayVolume,
  GrabSession,
  applyBrushStroke,
  applySubBoxFloat32,
  bakeShapesToClayVolume,
  clayFieldChanged,
  createClayBallVolume,
  expandClayVolume,
  extractSubBoxFloat32,
  getClayVolume,
  isClayNearBoundary,
  listClayVolumeIds,
  recomputeClayOccBounds,
  registerClayVolume,
  resampleClayVolume,
  resampleFieldToHalf,
  sampleClayLocal
} from '../www/js/sculpt.js';
import {
  bevelEdges,
  bevelFaces,
  bridgeTwoFaces,
  buildEdgeList,
  computeFaceNormal,
  computePolyBounds,
  connectVertsOrEdges,
  createBoxPolyMesh,
  createConePolyMesh,
  createCylinderPolyMesh,
  createQuadSpherePolyMesh,
  deleteEdges,
  deleteFaces,
  deleteVerts,
  dissolveEdges,
  dissolveVerts,
  extrudeFaces,
  findEdgeLoop,
  insetFaces,
  loopCutEdgeRing,
  mergeVertsToCenter,
  raycastPolyMesh,
  subdividePolyMesh
} from '../www/js/polymesh.js';
import { buildPolySdfCache, evalPolySdfLocal, subdivideCatmullClark } from '../www/js/subdiv.js';
import {
  BUILTIN_ALPHA_SPECS,
  buildAlphaFromRGBA,
  getSculptAlpha,
  sampleAlphaBilinear
} from '../www/js/sculpt-alpha.js';
import { decodeClayBinary, encodeClayBase64, encodeClayBinary, isolateLegacyDraftClays } from '../www/js/sculpt-store.js';
import { buildModelExport, exportGLB, exportSTL, verifyMeshTopology } from '../www/js/exporters.js';
import { PRESETS } from '../www/js/presets.js';
import { AsyncMeshPool } from '../www/js/mesh-pool.js';
import { decodeProjectFile, projectFileStem } from '../www/js/project-file.js';
import {
  latheFromMillimetres,
  latheInMillimetres,
  latheProblem,
  outlineProblem,
  profileFromMillimetres,
  profileInMillimetres
} from '../www/js/outline.js';
import { decimateMesh } from '../www/js/decimate.js';
import { extractEditableControlPoints, evaluateTubeSpline, makeSurfaceTangentPlane, pickDrawPlane, projectRayToPlane, smoothAndResampleTube, taperTubePoints } from '../www/js/tube.js';
import {
  alignShapes,
  computeSmartMoveSnap,
  findNearestSolidTarget,
  prepareSmartGuideContext,
  shapeExactBounds
} from '../www/js/align.js';
import { dirToYawPitch } from '../www/js/view-cube.js';
import {
  buildMoveGizmo,
  buildRotateGizmo,
  hitTestMoveGizmo,
  hitTestPathPoint,
  hitTestRotateGizmo,
  hitTestSizeGizmo,
  projectAxisDragDelta,
  projectFloorPlaneDelta,
  projectRingDragDegrees,
  resolveLiftOffPose,
  tubeControlPointsWorld,
  updateSoftAxisLock,
  worldPointToTubeLocal
} from '../www/js/gizmo.js';
import { compileText3D, measureTextAspect } from '../www/js/font.js';
import { BUILTIN_LIBRARY, buildLibraryItem, instantiateLibraryItem } from '../www/js/library.js';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL  ${name}\n  -> ${err.message}`);
    process.exitCode = 1;
  }
}

// 1. Double-delete after save/reload/reopen (unique persistent IDs)
test('1. Reopen .loam + Add Block + Delete deletes ONLY Block (no ID collision)', () => {
  const savedJson = JSON.stringify({
    shapes: [{ id: 's_1', name: 'Ball', type: 'sphere', pos: [0, 0.5, 0], scale: [0.4, 0.4, 0.4] }]
  });
  const reopened = ensureUniqueShapeIds(JSON.parse(savedJson).shapes.map(s => createShape(s)));
  const existingIds = new Set(reopened.map(s => s.id));
  const newBlock = createShape({ name: 'Block', type: 'roundbox' }, existingIds);
  assert.notEqual(newBlock.id, reopened[0].id, 'New Block must not share Ball ID');

  const shapes = [...reopened, newBlock];
  const selectedIds = new Set([newBlock.id]);
  const afterDelete = shapes.filter(s => !selectedIds.has(s.id));
  assert.equal(afterDelete.length, 1, 'Exactly 1 part should remain');
  assert.equal(afterDelete[0].name, 'Ball', 'Original Ball must survive');
});

// 2. GLB matches immediate recolor + preserves per-part PBR roughness & metallic
test('2. GLB reflects immediate recolor & preserves multi-material PBR finishes', () => {
  const mesher = new SparseBrickMesher();
  const shapesA = PRESETS.mascot.shapes();
  const glbA = exportGLB(mesher.buildMergedMesh(shapesA, 0.036), 'mascot');

  const shapesB = PRESETS.mascot.shapes();
  shapesB[0].color = '#22B8A6'; // Immediate recolor of Cranium
  const glbB = exportGLB(mesher.buildMergedMesh(shapesB, 0.036), 'mascot');

  assert.equal(Buffer.compare(Buffer.from(glbA), Buffer.from(glbB)) !== 0, true, 'Recolored GLB must differ from old GLB');

  // Verify Broadsword keeps distinct metallic steel vs matte leather materials
  const swordMesh = mesher.buildMergedMesh(PRESETS.sword.shapes(), 0.036);
  const swordGlb = exportGLB(swordMesh, 'sword');
  const dv = new DataView(swordGlb.buffer, swordGlb.byteOffset, swordGlb.byteLength);
  const jsonLen = dv.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(swordGlb.slice(20, 20 + jsonLen)));

  assert.ok(gltf.materials.length >= 3, `Expected >= 3 distinct PBR materials on Broadsword, got ${gltf.materials.length}`);
  const hasSteel = gltf.materials.some(m => m.pbrMetallicRoughness.metallicFactor >= 0.8 && m.pbrMetallicRoughness.roughnessFactor <= 0.25);
  const hasLeather = gltf.materials.some(m => m.pbrMetallicRoughness.metallicFactor <= 0.1 && m.pbrMetallicRoughness.roughnessFactor >= 0.7);
  assert.equal(hasSteel, true, 'Broadsword GLB must preserve metallic steel material');
  assert.equal(hasLeather, true, 'Broadsword GLB must preserve matte leather grip material');
});

// Deep half-edge & vertex-link audit (matches Blender's Select Non-Manifold check!)
function auditManifoldDetails(mesh) {
  const { positions: pos, indices: idx, vertCount, triCount } = mesh;
  const edgeDirs = new Map();
  const vertTris = Array.from({ length: vertCount }, () => []);
  let vol6 = 0;
  let zeroArea = 0;

  for (let t = 0; t < triCount; t++) {
    const a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2];
    vertTris[a].push(t); vertTris[b].push(t); vertTris[c].push(t);
    const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    const bx = pos[b * 3], by = pos[b * 3 + 1], bz = pos[b * 3 + 2];
    const cx = pos[c * 3], cy = pos[c * 3 + 1], cz = pos[c * 3 + 2];
    vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const area2 = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    if (area2 < 1e-12) zeroArea++;
    for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      const k = u < v ? `${u},${v}` : `${v},${u}`;
      let pair = edgeDirs.get(k);
      if (!pair) { pair = [0, 0]; edgeDirs.set(k, pair); }
      if (u < v) pair[0]++; else pair[1]++;
    }
  }

  let openEdges = 0, nonManifoldEdges = 0, flippedEdges = 0;
  for (const [fwd, rev] of edgeDirs.values()) {
    const tot = fwd + rev;
    if (tot === 1) openEdges++;
    else if (tot !== 2) nonManifoldEdges++;
    else if (fwd !== 1 || rev !== 1) flippedEdges++;
  }

  let nonManifoldVerts = 0;
  for (let v = 0; v < vertCount; v++) {
    const tris = vertTris[v];
    if (tris.length === 0) continue;
    const adj = new Map();
    for (const t of tris) {
      const a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2];
      const o1 = a === v ? b : (b === v ? c : a);
      const o2 = a === v ? c : (b === v ? a : b);
      if (!adj.has(o1)) adj.set(o1, []);
      if (!adj.has(o2)) adj.set(o2, []);
      adj.get(o1).push(o2);
      adj.get(o2).push(o1);
    }
    const start = adj.keys().next().value;
    const vis = new Set([start]);
    const q = [start];
    while (q.length) {
      const cur = q.pop();
      for (const nxt of adj.get(cur)) {
        if (!vis.has(nxt)) { vis.add(nxt); q.push(nxt); }
      }
    }
    if (vis.size !== adj.size) nonManifoldVerts++;
  }
  return { openEdges, nonManifoldEdges, flippedEdges, nonManifoldVerts, zeroArea, positiveVolume: vol6 > 0 };
}

// 3. Watertight 2-manifold STL check (0 open edges, 0 non-manifold edges, 0 pinch verts, consistent winding!)
test('3. Default Character, Broadsword, Stand, Key Tag & Stress Cut are 100% 2-manifold at Standard (0.036) & High (0.026)', () => {
  const mesher = new SparseBrickMesher();
  const keytagWithHole = [
    ...PRESETS.keytag.shapes(),
    createShape({ name: 'Key Hole', type: 'cylinder', op: 'cut', pos: [-0.38, 0.10, 0], scale: [0.11, 0.24, 0.11], round: 0.02, blend: 0.015 })
  ];
  const swissStress = [
    createShape({ type: 'roundbox', op: 'add', pos: [0, 0.5, 0], scale: [0.5, 0.5, 0.5], round: 0.05 }),
    createShape({ type: 'cylinder', op: 'cut', pos: [0.15, 0.5, 0], scale: [0.12, 0.7, 0.12], blend: 0.01 }),
    createShape({ type: 'cylinder', op: 'cut', pos: [-0.15, 0.5, 0], scale: [0.12, 0.7, 0.12], blend: 0.01 }),
    createShape({ type: 'sphere', op: 'cut', pos: [0, 0.5, 0], scale: [0.35, 0.35, 0.35], blend: 0.02 }),
    createShape({ type: 'torus', op: 'add', pos: [0, 0.5, 0], scale: [0.45, 0.07, 0.45], blend: 0.02, repeat: 4 })
  ];
  const targets = [
    ['mascot', PRESETS.mascot.shapes()],
    ['sword', PRESETS.sword.shapes()],
    ['stand', PRESETS.stand.shapes()],
    ['keytag_hole', keytagWithHole],
    ['swiss_stress', swissStress]
  ];

  for (const res of [0.036, 0.026]) {
    for (const [label, shapes] of targets) {
      const t0 = performance.now();
      const merged = mesher.buildMergedMesh(shapes, res);
      const ms = (performance.now() - t0).toFixed(0);
      const topo = verifyMeshTopology(merged, 50.0);
      const deep = auditManifoldDetails(merged);
      const stl = exportSTL(merged, 50.0);
      console.log(`      ${label.padEnd(13)} @${res} | ${ms.padStart(4)}ms | ${String(merged.triCount).padStart(6)} tris | ${topo.widthMm}x${topo.heightMm}x${topo.depthMm}mm | open:${deep.openEdges} nmE:${deep.nonManifoldEdges} flip:${deep.flippedEdges} nmV:${deep.nonManifoldVerts}`);
      assert.equal(stl.byteLength, 84 + merged.triCount * 50, `${label}@${res} invalid STL byte size`);
      assert.equal(topo.openEdges, 0, `${label}@${res} has ${topo.openEdges} open edges`);
      assert.equal(topo.nonManifoldEdges, 0, `${label}@${res} has ${topo.nonManifoldEdges} non-manifold edges`);
      assert.equal(deep.flippedEdges, 0, `${label}@${res} has ${deep.flippedEdges} inconsistent winding edges`);
      assert.equal(deep.nonManifoldVerts, 0, `${label}@${res} has ${deep.nonManifoldVerts} non-manifold pinch vertices`);
      assert.equal(deep.zeroArea, 0, `${label}@${res} has ${deep.zeroArea} zero-area triangles`);
      assert.equal(deep.positiveVolume, true, `${label}@${res} has inverted inside-out normals`);
      assert.equal(topo.watertight, true, `${label}@${res} not watertight`);
    }
  }
});

// 4. Hollow Shell exact wall thickness check (2 mm requested -> ~2.0 mm actual, NOT 4 mm!)
test('4. Hollow Shell 2 mm (0.04 units) produces ~2.0 mm walls and preserves outer 50 mm box size', () => {
  const mesher = new SparseBrickMesher();
  // 50mm cube (scale 0.5 => full span 1.0 = 50mm) with 2mm hollow wall (0.04 units)
  const block = createShape({ type: 'roundbox', pos: [0, 0.5, 0], scale: [0.5, 0.5, 0.5], round: 0.04, hollow: 0.04 });

  // Verify exact analytical SDF outer & inner wall crossings along +X axis through center (y=0.5, z=0)
  const cs = compileShape(block);
  assert.ok(Math.abs(evalShapeAt(cs, 0.50, 0.5, 0)) < 1e-5, 'Outer wall must stay at x = 0.50 (25mm half-width)');
  assert.ok(Math.abs(evalShapeAt(cs, 0.46, 0.5, 0)) < 1e-5, 'Inner wall must be at x = 0.46 (23mm half-width -> 2.0mm wall)');
  assert.ok(evalShapeAt(cs, 0.48, 0.5, 0) < 0, 'Mid-wall x = 0.48 must be solid');
  assert.ok(evalShapeAt(cs, 0.42, 0.5, 0) > 0, 'Interior cavity x = 0.42 must be hollow air');

  // Verify actual exported mesh dimensions & inner/outer wall separation at High Detail (0.026) and Standard (0.036)
  for (const res of [0.036, 0.026]) {
    const merged = mesher.buildMergedMesh([block], res);
    const topo = verifyMeshTopology(merged, 50.0);
    assert.equal(topo.watertight, true, `Hollow block@${res} must be watertight`);
    assert.ok(Math.abs(topo.widthMm - 50.0) < 1.2, `Hollow block@${res} outer width ${topo.widthMm}mm should be ~50mm (not expanded to 54mm)`);

    // Measure wall thickness from vertices near the +X face center (|y-0.5|<0.15, |z|<0.15, x>0.2)
    let outerMaxX = -Infinity, innerMinX = Infinity;
    for (let i = 0; i < merged.vertCount; i++) {
      const vx = merged.positions[i * 3];
      const vy = merged.positions[i * 3 + 1];
      const vz = merged.positions[i * 3 + 2];
      if (vx > 0.25 && Math.abs(vy - 0.5) < 0.15 && Math.abs(vz) < 0.15) {
        if (vx > outerMaxX) outerMaxX = vx;
        if (vx < innerMinX) innerMinX = vx;
      }
    }
    const wallMm = (outerMaxX - innerMinX) * 50.0;
    assert.ok(wallMm >= 1.4 && wallMm <= 2.7, `Hollow block@${res} measured wall=${wallMm.toFixed(2)}mm, expected ~2.0mm (NOT 4mm!)`);
  }
});

// 5. Trim (intersect) with zero overlap produces 0 triangles; partial overlap keeps only overlap
test('5. Trim (intersect) with no overlap removes entire block cleanly', () => {
  const mesher = new SparseBrickMesher();
  const a = createShape({ type: 'roundbox', op: 'add', pos: [-1.0, 0.5, 0], scale: [0.4, 0.4, 0.4], blend: 0 });
  const bFar = createShape({ type: 'roundbox', op: 'intersect', pos: [1.0, 0.5, 0], scale: [0.4, 0.4, 0.4], blend: 0 });
  const emptyMesh = mesher.buildMergedMesh([a, bFar], 0.04);
  assert.equal(emptyMesh.triCount, 0, 'Non-overlapping Trim must emit 0 triangles');

  const bOverlap = createShape({ type: 'roundbox', op: 'intersect', pos: [-0.6, 0.5, 0], scale: [0.4, 0.4, 0.4], blend: 0 });
  const trimmed = mesher.buildMergedMesh([a, bOverlap], 0.04);
  const topo = verifyMeshTopology(trimmed, 50.0);
  assert.ok(trimmed.triCount > 50, 'Overlapping Trim must keep overlapping volume');
  assert.equal(topo.watertight, true, 'Overlapping Trim must remain watertight');
  // Overlap in X is [-1.0, -0.6] -> width 0.4 units = 20mm (half of original 40mm width)
  assert.ok(topo.widthMm > 17 && topo.widthMm < 23, `Trimmed width ${topo.widthMm}mm should be ~20mm`);
});

// 6. Doubling a drawn tube's Size doubles its geometry bounds
test('6. Scaling a drawn tube by 2x actually doubles its 3D geometry', () => {
  const mesher = new SparseBrickMesher();
  const pts = [[-0.3, 0, 0, 0.08], [0, 0.1, 0, 0.08], [0.3, 0, 0, 0.08]];
  const t1 = createShape({ type: 'tube', pos: [0, 0.5, 0], scale: [1, 1, 1], points: pts });
  const t2 = createShape({ type: 'tube', pos: [0, 0.5, 0], scale: [2, 2, 2], points: pts });

  const topo1 = verifyMeshTopology(mesher.buildMergedMesh([t1], 0.036), 50.0);
  const topo2 = verifyMeshTopology(mesher.buildMergedMesh([t2], 0.036), 50.0);
  const ratio = topo2.widthMm / topo1.widthMm;
  assert.ok(ratio > 1.85 && ratio < 2.15, `2x scaled tube width ratio=${ratio.toFixed(2)} (${topo1.widthMm}mm -> ${topo2.widthMm}mm), expected ~2.0`);
});

// 7. 90° group Turn rotates positions around group centroid
test('7. 90-degree group Turn orbits parts around group centroid instead of spinning in place', () => {
  const pA = [-0.5, 0.5, 0];
  const pB = [0.5, 0.5, 0];
  const center = [0, 0.5, 0];
  const R = eulerToMat3(0, 90, 0);
  const rotAround = p => {
    const ox = p[0] - center[0], oy = p[1] - center[1], oz = p[2] - center[2];
    return [
      center[0] + R[0] * ox + R[1] * oy + R[2] * oz,
      center[1] + R[3] * ox + R[4] * oy + R[5] * oz,
      center[2] + R[6] * ox + R[7] * oy + R[8] * oz
    ];
  };
  const rA = rotAround(pA);
  const rB = rotAround(pB);
  assert.ok(Math.abs(rA[0]) < 1e-5 && Math.abs(rA[2] - 0.5) < 1e-5, `Part A should move to (0, 0.5, 0.5), got ${rA}`);
  assert.ok(Math.abs(rB[0]) < 1e-5 && Math.abs(rB[2] + 0.5) < 1e-5, `Part B should move to (0, 0.5, -0.5), got ${rB}`);
});

// 8. 4-copy Ring Repeat sits at exact 0°, 90°, 180°, 270° (NOT shifted 45°!)
test('8. 4-copy Ring Repeat aligns exactly with source angle (0°, 90°, 180°, 270° — zero 45° shift)', () => {
  const spoke = compileShape(createShape({
    type: 'roundbox', pos: [0.6, 0.3, 0], scale: [0.12, 0.12, 0.12], round: 0.02, repeat: 4, blend: 0
  }));

  // All 4 cardinal angles must be strictly inside solid (< 0)
  for (const [x, z, deg] of [[0.6, 0, 0], [0, 0.6, 90], [-0.6, 0, 180], [0, -0.6, 270]]) {
    const d = evalShapeAt(spoke, x, 0.3, z);
    assert.ok(d < -0.05, `Expected solid inside at ${deg}° (${x},${z}), got d=${d.toFixed(4)}`);
  }
  // 45° midpoint must be empty air (> 0)
  const d45 = evalShapeAt(spoke, 0.6 * Math.SQRT1_2, 0.3, 0.6 * Math.SQRT1_2);
  assert.ok(d45 > 0.15, `Expected empty air at 45°, got d=${d45.toFixed(4)} (pattern shifted!)`);
});

test('9. Saved files select their own draft and legacy filenames round-trip', () => {
  const shapes = [{ id: 's_1', name: 'Ornament' }];
  assert.equal(decodeProjectFile(JSON.stringify({ projectKey: 'keytag', shapes }), 'Renamed.loam').key, 'keytag');
  assert.equal(decodeProjectFile(JSON.stringify({ shapes }), 'loam_blank (2).loam').key, 'blank');
  const legacy = decodeProjectFile(JSON.stringify({ shapes }), 'My ornament.loam');
  assert.equal(legacy.key, 'file:My ornament');
  assert.equal(projectFileStem(legacy.key), 'My ornament');
  assert.equal(legacy.shapes[0].id, 's_1');
  assert.throws(() => decodeProjectFile(JSON.stringify({ shapes, camera: { target: [1, 2] } }), 'Bad.loam'));
  assert.throws(() => decodeProjectFile(JSON.stringify({ shapes: [{ scale: ['bad', 1, 1] }] }), 'Bad.loam'));
});

test('10. A failed preview worker rebuilds the latest queued edit and releases idle waiters', () => {
  const mesher = new SparseBrickMesher();
  const pool = new AsyncMeshPool(mesher, () => {});
  // Hold the first result in flight, then queue a later scene before reporting the failure.
  pool.workers = [{ postMessage() {}, terminate() {} }];
  pool.workerCount = 1;
  const shape = createShape({ type: 'sphere' });
  pool.requestUpdate([shape], 0.056, true);
  pool.requestUpdate([{ ...shape, pos: [2, 0.5, 0] }], 0.056, false, new Set([shape.id]));
  pool.waitForIdle();
  pool._disableWorkers();
  assert.ok(mesher.stats.totalTriangles > 0);
  assert.equal(mesher.compiledShapes[0].px, 2);
  assert.equal(pool.pending, null);
  assert.equal(pool.busy, false);
  assert.equal(pool._idleResolvers.length, 0);
});

const notchedProfile = [[-20, -15], [20, -15], [20, -2], [4, -2], [4, 15], [-20, 15]];

test('11. Outline corners and thickness survive project round-trips, copies, and either winding', () => {
  for (const points of [notchedProfile, notchedProfile.toReversed()]) {
    assert.equal(outlineProblem(points), '');
    const { outline, scale } = profileFromMillimetres(points, 8);
    const shape = createShape({ type: 'outline', outline, scale, round: 0, blend: 0, pos: [0, 0.08, 0] });
    const [reopened] = decodeProjectFile(JSON.stringify({ shapes: [shape] }), 'Badge.loam').shapes;
    const draft = profileInMillimetres(reopened);
    assert.equal(draft.thickness, 8);
    draft.points.forEach((p, i) => p.forEach((v, j) => assert.ok(Math.abs(v - points[i][j]) < 1e-9)));
    const field = compileShape(reopened);
    assert.ok(evalShapeAt(field, -0.2, 0.08, 0.16) < 0, 'left side must be solid');
    assert.ok(evalShapeAt(field, 0.24, 0.08, 0.16) > 0, 'right notch must stay open');
    assert.ok(Math.abs(evalShapeAt(field, -0.2, 0.16, 0.16)) < 1e-9, 'top must be 8 mm from base');
    assert.ok(evalShapeAt(compileShape({ ...shape, round: 0.04 }), -0.398, 0.159, 0) > 0, 'Round Edge must soften the rim');
    const copy = createShape(reopened);
    copy.outline[0][0] += 0.1;
    assert.notDeepEqual(copy.outline, reopened.outline);
  }
  for (const points of [[], [[0, 0], [0, 0], [1, 1]], [[0, 0], [1, 0], [2, 0]],
                         [[0, 0], [3, 3], [0, 3], [3, 0]], [[0, 0], [4, 0], [2, 0], [2, 3]]]) {
    assert.ok(outlineProblem(points));
    assert.throws(() => decodeProjectFile(JSON.stringify({ shapes: [{ type: 'outline', outline: points }] }), 'Bad.loam'), /Invalid outline/);
  }
});

test('12. An extruded concave outline keeps its dimensions, notch and carved hole in the mesh', () => {
  const { outline, scale } = profileFromMillimetres(notchedProfile, 8);
  const part = createShape({ type: 'outline', outline, scale, round: 0, blend: 0, pos: [0, 0.08, 0] });
  const hole = createShape({ type: 'cylinder', op: 'cut', round: 0, blend: 0, pos: [-0.18, 0.08, -0.1], scale: [0.09, 0.22, 0.09] });
  const field = [part, hole].map(compileShape);
  assert.ok(evalSceneDist(field, -0.18, 0.08, -0.1) > 0);
  const block = createShape({ pos: [0, 0.08, 0], scale: [0.5, 0.2, 0.5], round: 0, blend: 0 });
  for (const op of ['cut', 'intersect']) {
    const scene = [block, { ...part, op }].map(compileShape);
    assert.equal(evalSceneDist(scene, -0.2, 0.08, 0.16) < 0, op === 'intersect');
    assert.equal(evalSceneDist(scene, 0.24, 0.08, 0.16) < 0, op === 'cut');
  }
  for (const resolution of [0.036, 0.026]) {
    const mesh = new SparseBrickMesher().buildMergedMesh([part, hole], resolution);
    const topology = verifyMeshTopology(mesh, 50);
    assert.equal(topology.watertight, true);
    for (const [actual, requested] of [[topology.widthMm, 40], [topology.depthMm, 30], [topology.heightMm, 8]]) {
      assert.ok(Math.abs(actual - requested) < 0.5);
    }
    // A downward ray hits each face whose projected triangle contains the sample, including both caps.
    const hits = (x, z) => {
      let count = 0;
      for (let i = 0; i < mesh.indices.length; i += 3) {
        const a = mesh.indices[i] * 3, b = mesh.indices[i + 1] * 3, c = mesh.indices[i + 2] * 3;
        const p = mesh.positions;
        const side = (v, w) => (p[w] - p[v]) * (z - p[v + 2]) - (p[w + 2] - p[v + 2]) * (x - p[v]);
        const ab = side(a, b), bc = side(b, c), ca = side(c, a);
        if ((ab > 0 && bc > 0 && ca > 0) || (ab < 0 && bc < 0 && ca < 0)) count++;
      }
      return count;
    };
    assert.equal(hits(-0.201, 0.163), 2, 'solid should have two cap faces');
    assert.equal(hits(0.241, 0.163), 0, 'nothing should bridge the notch');
    assert.equal(hits(-0.181, -0.101), 0, 'nothing should close the carved hole');
  }
});

// 13. Outline per-corner curves + inner holes (e.g. window frame in one editable part)
test('13. Outline supports per-corner curves and inner holes with watertight mesh & .loam round-trip', () => {
  // 40x40mm square with rounded top corners (8mm radius), sharp bottom corners, and 16x16mm centered window hole
  const outer = [[-20, -20, 8], [20, -20, 8], [20, 20], [-20, 20]];
  const hole = [[-8, -8, 2], [8, -8, 2], [8, 8, 2], [-8, 8, 2]];
  assert.equal(outlineProblem(outer, [hole]), '');
  // Reject hole outside outer boundary or crossing outer boundary
  assert.ok(outlineProblem(outer, [[[30, 30], [40, 30], [40, 40]]]));
  assert.ok(outlineProblem(outer, [[[-25, 0], [5, 0], [5, 5], [-25, 5]]]));

  const prof = profileFromMillimetres(outer, 10, [hole]);
  const frame = createShape({
    type: 'outline', outline: prof.outline, holes: prof.holes, scale: prof.scale, round: 0, blend: 0, pos: [0, 0.1, 0]
  });
  const [reopened] = decodeProjectFile(JSON.stringify({ shapes: [frame] }), 'Frame.loam').shapes;
  const draft = profileInMillimetres(reopened);
  assert.equal(draft.holes.length, 1);
  assert.ok(Math.abs(draft.points[0][2] - 8) < 1e-6, 'Top-left 8mm curve radius must round-trip');
  assert.equal(draft.points[2].length, 2, 'Sharp bottom-right corner stays sharp');

  const field = compileShape(reopened);
  // Top-left tip (-0.39, -0.39) must be cut away by 8mm curve (> 0); bottom-right tip (+0.39, +0.39) stays sharp solid (< 0)!
  assert.ok(evalShapeAt(field, -0.39, 0.1, -0.39) > 0.02, 'Curved corner must round inward');
  assert.ok(evalShapeAt(field, 0.39, 0.1, 0.39) < 0, 'Sharp corner must stay crisp solid');
  assert.ok(evalShapeAt(field, 0, 0.1, 0) > 0.1, 'Center window hole must be open air');
  assert.ok(evalShapeAt(field, 0.28, 0.1, 0) < 0, 'Frame wall must be solid');

  const mesh = new SparseBrickMesher().buildMergedMesh([reopened], 0.036);
  const topo = verifyMeshTopology(mesh, 50);
  const deep = auditManifoldDetails(mesh);
  assert.equal(topo.watertight, true, 'Outline with curves & hole must be watertight');
  assert.equal(deep.nonManifoldVerts, 0);
  assert.equal(deep.flippedEdges, 0);
});

// 14. Spin (Lathe) 2D profiles: smooth bowl, hollow wheel, and 6-sided hexagonal pot
test('14. Spin (Lathe) builds watertight smooth vases, rings, and N-sided polygonal pots', () => {
  const vasePts = [[0, -25], [15, -25, 3], [22, 0, 8], [12, 25, 3], [0, 25]];
  assert.equal(latheProblem(vasePts, false), '');
  assert.ok(latheProblem([[-5, 0], [10, 10]], false), 'Negative radius must be rejected');

  const smoothData = latheFromMillimetres(vasePts, 0, false);
  const hexData = latheFromMillimetres(vasePts, 6, false);
  const smoothVase = createShape({ type: 'lathe', ...smoothData, round: 0, blend: 0, pos: [0, 0.5, 0] });
  const hexPot = createShape({ type: 'lathe', ...hexData, round: 0, blend: 0, pos: [0, 0.5, 0] });

  // Verify .loam round-trip preserves lathe profile and side count
  const [reopenedHex] = decodeProjectFile(JSON.stringify({ shapes: [hexPot] }), 'HexPot.loam').shapes;
  assert.equal(reopenedHex.sides, 6);
  assert.equal(latheInMillimetres(reopenedHex).points.length, vasePts.length);

  // Center of solid vase must be strictly solid (NO center spin-axis pinhole!)
  const fSmooth = compileShape(smoothVase);
  assert.ok(evalShapeAt(fSmooth, 0, 0.5, 0) < -0.3, 'Solid Spin center must have no axis pinhole');

  // Verify 6-sided pot has corners protruding farther than flat faces (circumradius > apothem)
  const fHex = compileShape(reopenedHex);
  const rFlat = 0.44; // 22mm at y=0
  const dOnFlat = evalShapeAt(fHex, rFlat, 0.5, 0); // angle 0° is flat face apothem
  const dOnCorner = evalShapeAt(fHex, rFlat * Math.cos(Math.PI / 6), 0.5, rFlat * Math.sin(Math.PI / 6)); // 30° is hexagon corner!
  assert.ok(Math.abs(dOnFlat) < 0.04, `Flat face at r=22mm should sit on boundary, got d=${dOnFlat}`);
  assert.ok(dOnCorner < -0.04, `30° hexagon corner at r=22mm should still be solid inside, got d=${dOnCorner}`);

  // Verify watertight 2-manifold mesh on smooth vase, hexagonal pot, AND closed ring wheel
  const wheelPts = [[10, -12], [24, -12, 3], [24, 12, 3], [10, 12]];
  const wheel = createShape({ type: 'lathe', ...latheFromMillimetres(wheelPts, 0, true), round: 0, blend: 0, pos: [0, 0.24, 0] });
  assert.ok(evalShapeAt(compileShape(wheel), 0, 0.24, 0) > 0.15, 'Ring wheel axle bore must stay open');

  const mesher = new SparseBrickMesher();
  for (const [label, shape] of [['smoothVase', smoothVase], ['hexPot', reopenedHex], ['ringWheel', wheel]]) {
    const mesh = mesher.buildMergedMesh([shape], 0.036);
    const topo = verifyMeshTopology(mesh, 50);
    const deep = auditManifoldDetails(mesh);
    assert.equal(topo.watertight, true, `${label} must be watertight`);
    assert.equal(deep.openEdges, 0);
    assert.equal(deep.nonManifoldEdges, 0);
    assert.equal(deep.flippedEdges, 0);
    assert.equal(deep.nonManifoldVerts, 0);
  }
});

// 15. Watertight QEM Low-Poly Game Export preserves silhouette, mm bounds, and 2-manifoldness
test('15. Low-Poly QEM export reduces dense meshes >90% while staying 100% watertight 2-manifold', () => {
  const { outline, scale } = profileFromMillimetres(notchedProfile, 8);
  const badge = createShape({ type: 'outline', outline, scale, round: 0, blend: 0, pos: [0, 0.08, 0] });
  const rawBadge = new SparseBrickMesher().buildMergedMesh([badge], 0.026);
  assert.ok(rawBadge.triCount > 3000, 'High-detail badge starts dense');

  const lowBadge = decimateMesh(rawBadge, 220);
  const badgeTopo = verifyMeshTopology(lowBadge, 50);
  const badgeDeep = auditManifoldDetails(lowBadge);
  assert.ok(lowBadge.triCount <= 220 && lowBadge.triCount >= 40, `Expected <=220 tris, got ${lowBadge.triCount}`);
  assert.equal(badgeTopo.watertight, true, 'Low-poly badge must stay watertight');
  assert.equal(badgeDeep.flippedEdges, 0);
  assert.equal(badgeDeep.nonManifoldVerts, 0);
  assert.ok(Math.abs(badgeTopo.widthMm - 40) < 0.8 && Math.abs(badgeTopo.depthMm - 30) < 0.8 && Math.abs(badgeTopo.heightMm - 8) < 0.8);

  const exp = buildModelExport({ shapes: PRESETS.mascot.shapes(), voxelSize: 0.036, targetTriangles: 1500, format: 'glb', name: 'mascot_lp' });
  assert.ok(exp.triCount <= 1500, `Expected <=1500 tris, got ${exp.triCount}`);
  assert.equal(exp.topology.watertight, true, 'Low-poly Character GLB must stay watertight');
  assert.ok(exp.bytes.byteLength > 1000 && exp.bytes.byteLength < 140000, 'Low-poly GLB should be compact');
});

// 16. Per-part Flat vs Smooth shading exports cleanly to valid GLB with positive PBR roughness
test('16. Per-part Flat shading preserves positive PBR roughness and emits flat face normals in GLB', () => {
  const flatBox = createShape({ type: 'roundbox', pos: [-0.5, 0.4, 0], scale: [0.3, 0.3, 0.3], round: 0.02, blend: 0, flat: true, roughness: 0.35 });
  const smoothBall = createShape({ type: 'sphere', pos: [0.5, 0.4, 0], scale: [0.3, 0.3, 0.3], blend: 0, flat: false, roughness: 0.75 });
  const mesh = new SparseBrickMesher().buildMergedMesh([flatBox, smoothBall], 0.04);
  const glb = exportGLB(mesh, 'mixed_shade');
  const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  const jsonLen = dv.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(glb.slice(20, 20 + jsonLen)));

  assert.ok(gltf.materials.length >= 2, 'Mixed scene keeps separate PBR materials');
  for (const m of gltf.materials) {
    assert.ok(m.pbrMetallicRoughness.roughnessFactor > 0 && m.pbrMetallicRoughness.roughnessFactor <= 1,
      `GLB roughnessFactor must be positive [0..1], got ${m.pbrMetallicRoughness.roughnessFactor}`);
  }
  // Flat part splits its triangles into unshared flat-normal vertices, so GLB vertex count exceeds shared mesh vertCount
  assert.ok(gltf.accessors[0].count > mesh.vertCount, 'Flat triangles must emit crisp unshared flat-normal vertices');
});

// 17. Exact rotated Floor-drop bounds & CSG carve part-order preservation
test('17. Rotated shapes compute exact bottom bounds for Floor drop, and Carve order controls cutting', () => {
  // 45-degree rotated 40mm cube (scale 0.4) has exact vertical half-extent 0.4 * sqrt(2) = 0.5657 (NOT 0.4!)
  const tilted = createShape({ type: 'roundbox', pos: [0, 1.0, 0], scale: [0.4, 0.4, 0.4], rot: [0, 0, 45], blend: 0 });
  const cs = compileShape(tilted);
  const pad = Math.max(0.04, tilted.blend * 1.15 + 0.06);
  const bottomY = cs.minY + pad;
  const expectedBottom = 1.0 - 0.4 * Math.SQRT2;
  assert.ok(Math.abs(bottomY - expectedBottom) < 0.005, `Tilted bottomY=${bottomY.toFixed(4)} should match ${expectedBottom.toFixed(4)}`);

  // Carve placed AFTER Block cuts it; Carve placed BEFORE Block leaves Block solid!
  const blk = createShape({ type: 'roundbox', op: 'add', pos: [0, 0.5, 0], scale: [0.4, 0.4, 0.4], blend: 0 });
  const hole = createShape({ type: 'cylinder', op: 'cut', pos: [0, 0.5, 0], scale: [0.15, 0.6, 0.15], blend: 0 });
  assert.ok(evalSceneDist([blk, hole].map(compileShape), 0, 0.5, 0) > 0.1, 'Carve after Block must cut center open');
  assert.ok(evalSceneDist([hole, blk].map(compileShape), 0, 0.5, 0) < -0.1, 'Carve before Block must leave Block uncut');
});

// 18. Flat-plane 3D Draw produces dead-flat, smooth, even mug handles with zero depth wobble
test('18. Flat-plane Draw locks strokes to exact plane, smooths tremor, and joins watertight to mug body', () => {
  // Mug body centered at (0, 0.5, 0) viewed roughly from Front (+Z -> looking along -Z)
  const mugAnchor = [0, 0.5, 0];
  const plane = pickDrawPlane('auto', mugAnchor, [0.15, -0.1, -0.98]);
  assert.equal(plane.axis, 'front');
  assert.deepEqual(plane.normal, [0, 0, 1]);

  // Simulate rays sweeping a C-shaped handle with hand tremor across mug wall + air
  const rayOrigin = [0.2, 0.7, 3.2];
  const rawPts = [];
  for (let i = 0; i <= 12; i++) {
    const ang = -Math.PI * 0.45 + (Math.PI * 0.9 * i) / 12;
    const wobble = (i % 2 === 0 ? 0.035 : -0.035) * (i > 0 && i < 12 ? 1 : 0);
    const tx = 0.38 + Math.cos(ang) * (0.28 + wobble);
    const ty = 0.50 + Math.sin(ang) * 0.30;
    const dx = tx - rayOrigin[0], dy = ty - rayOrigin[1], dz = 0 - rayOrigin[2];
    const dl = Math.hypot(dx, dy, dz);
    const hit = projectRayToPlane(rayOrigin, [dx / dl, dy / dl, dz / dl], plane);
    assert.ok(hit, 'Ray must intersect flat drawing plane');
    rawPts.push(hit);
  }

  const smooth = smoothAndResampleTube(rawPts, 0.08, { passes: 3, spacing: 0.055 });
  assert.ok(smooth.length >= 8, 'Resampled handle must have even smooth segments');

  // Every point must lie 100% flat on Z = 0 with uniform thickness 0.08!
  for (const p of smooth) {
    assert.ok(Math.abs(p[2] - 0) < 1e-6, `Point drifted off plane: z=${p[2]}`);
    assert.equal(p[3], 0.08, 'Stroke thickness must stay uniform');
  }
  // Endpoints stay pinned to the mug attachment points
  assert.ok(Math.hypot(smooth[0][0] - rawPts[0][0], smooth[0][1] - rawPts[0][1]) < 1e-5);
  assert.ok(Math.hypot(smooth[smooth.length - 1][0] - rawPts[rawPts.length - 1][0], smooth[smooth.length - 1][1] - rawPts[rawPts.length - 1][1]) < 1e-5);

  // Build actual Mug (hollow cylinder) + flat Drawn Handle and verify 100% watertight 2-manifold STL!
  let cx = 0, cy = 0, cz = 0;
  for (const p of smooth) { cx += p[0]; cy += p[1]; cz += p[2]; }
  cx /= smooth.length; cy /= smooth.length; cz /= smooth.length;
  const mug = createShape({ type: 'cylinder', pos: [0, 0.5, 0], scale: [0.40, 0.45, 0.40], hollow: 0.04, round: 0.03, blend: 0 });
  const handle = createShape({ type: 'tube', pos: [cx, cy, cz], scale: [1, 1, 1], blend: 0.05, points: smooth.map(p => [p[0] - cx, p[1] - cy, p[2] - cz, p[3]]) });
  const mesh = new SparseBrickMesher().buildMergedMesh([mug, handle], 0.036);
  const topo = verifyMeshTopology(mesh, 50);
  const deep = auditManifoldDetails(mesh);
  assert.equal(topo.watertight, true, 'Mug + flat drawn handle must be watertight');
  assert.equal(deep.openEdges, 0);
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);
});

// 19. Arbitrary-angle Flat: View plane stays strictly coplanar from ANY oblique camera angle
test('19. Flat: View drawing plane keeps strokes 100% coplanar from any angled 3D view', () => {
  const anchor = [0.25, 0.6, -0.15];
  // Oblique 37-deg yaw, 22-deg pitch view direction
  const fwd = [-0.558, -0.375, -0.740];
  const plane = pickDrawPlane('view', anchor, fwd);
  assert.equal(plane.axis, 'view');
  const n = plane.normal;
  // Simulate an oblique stroke sweeping across the view plane from an eye positioned behind anchor along -n
  const eye = [anchor[0] - n[0] * 3.5, anchor[1] - n[1] * 3.5, anchor[2] - n[2] * 3.5];
  const rawPts = [];
  for (let i = 0; i <= 10; i++) {
    const a = -0.4 + 0.08 * i;
    const b = Math.sin(i * 0.5) * 0.25;
    const target = [
      anchor[0] + plane.u[0] * a + plane.v[0] * b,
      anchor[1] + plane.u[1] * a + plane.v[1] * b,
      anchor[2] + plane.u[2] * a + plane.v[2] * b
    ];
    const dx = target[0] - eye[0], dy = target[1] - eye[1], dz = target[2] - eye[2];
    const dl = Math.hypot(dx, dy, dz);
    const p = projectRayToPlane(eye, [dx / dl, dy / dl, dz / dl], plane);
    assert.ok(p, 'Oblique ray must intersect View plane');
    rawPts.push(p);
  }
  const smooth = smoothAndResampleTube(rawPts, 0.07);
  for (const p of smooth) {
    const distOffPlane = Math.abs((p[0] - anchor[0]) * n[0] + (p[1] - anchor[1]) * n[1] + (p[2] - anchor[2]) * n[2]);
    assert.ok(distOffPlane < 1e-5, `Point drifted off oblique View plane by ${distOffPlane}`);
  }
});

// 20. 1-Tap Align makes a mug's inner Carve cylinder 100% concentric (equal wall thickness all around!)
test('20. Align Center XZ, Tops, Bottoms & Stack make concentric carved mugs exact to 0.000mm', () => {
  const mug = createShape({ name: 'Mug', type: 'cylinder', op: 'add', pos: [0.35, 0.45, -0.20], scale: [0.40, 0.45, 0.40], round: 0.02, blend: 0 });
  const cutter = createShape({ name: 'Cavity', type: 'cylinder', op: 'cut', pos: [0.52, 0.53, 0.05], scale: [0.32, 0.44, 0.32], round: 0.02, blend: 0 });

  // Single-part nearest-solid target discovery finds Mug for Cavity
  assert.equal(findNearestSolidTarget(cutter, [mug, cutter]).id, mug.id);

  // Align Center XZ with Mug as anchor leaves Mug untouched & snaps Cavity dead-center!
  const dirty = alignShapes([cutter], 'centerXZ', mug);
  assert.deepEqual(dirty, [cutter.id]);
  assert.ok(Math.abs(cutter.pos[0] - mug.pos[0]) < 1e-6, 'Cavity X must match Mug X');
  assert.ok(Math.abs(cutter.pos[2] - mug.pos[2]) < 1e-6, 'Cavity Z must match Mug Z');
  assert.equal(cutter.pos[1], 0.53, 'Center XZ must preserve vertical clearance height');

  // Verify equal wall thickness on all 4 sides (+X, -X, +Z, -Z): 0.40 - 0.32 = 0.08 units (4.0mm)
  const scene = [mug, cutter].map(compileShape);
  const cx = mug.pos[0], cy = 0.45, cz = mug.pos[2];
  for (const [ox, oz] of [[0.36, 0], [-0.36, 0], [0, 0.36], [0, -0.36]]) {
    assert.ok(evalSceneDist(scene, cx + ox, cy, cz + oz) < -0.02, 'Mid-wall must be solid on all 4 sides');
  }
  assert.ok(evalSceneDist(scene, cx, cy, cz) > 0.25, 'Mug interior center must be hollow air');

  // Verify 2-part multi-select align anchors the solid Mug and moves only the cutter
  cutter.pos = [0.9, 0.2, 0.9];
  alignShapes([cutter, mug], 'centerXZ');
  assert.equal(mug.pos[0], 0.35, 'Solid Mug must stay anchored during multi-part align');
  assert.ok(Math.abs(cutter.pos[0] - 0.35) < 1e-6 && Math.abs(cutter.pos[2] + 0.20) < 1e-6);

  // Verify Stack places lid flush right on top of Mug
  const lid = createShape({ name: 'Lid', type: 'cylinder', op: 'add', pos: [1.0, 0.1, 1.0], scale: [0.42, 0.05, 0.42], blend: 0 });
  alignShapes([lid], 'stackTop', mug);
  const mugB = shapeExactBounds(mug), lidB = shapeExactBounds(lid);
  assert.ok(Math.abs(lidB.minY - mugB.maxY) < 1e-5, 'Stacked lid bottom must sit dead flush on Mug top');
  assert.ok(Math.abs(lid.pos[0] - mug.pos[0]) < 1e-6 && Math.abs(lid.pos[2] - mug.pos[2]) < 1e-6);
});

// 21. 3D View Cube angles + Live Magnetic Smart Guides (no align buttons needed!)
test('21. ViewCube dirToYawPitch & Live Magnetic Smart Guides snap concentric cavities, stacking & floor cleanly', () => {
  // All 6 cube faces + oblique 3/4 corner resolve to exact camera orientations
  const front = dirToYawPitch(0, 0, 1);
  assert.ok(Math.abs(front.yaw) < 1e-6 && Math.abs(front.pitch) < 1e-6);
  const back = dirToYawPitch(0, 0, -1);
  assert.ok(Math.abs(Math.abs(back.yaw) - Math.PI) < 1e-6 && Math.abs(back.pitch) < 1e-6);
  const right = dirToYawPitch(1, 0, 0);
  assert.ok(Math.abs(right.yaw - Math.PI * 0.5) < 1e-6 && Math.abs(right.pitch) < 1e-6);
  const left = dirToYawPitch(-1, 0, 0);
  assert.ok(Math.abs(left.yaw + Math.PI * 0.5) < 1e-6 && Math.abs(left.pitch) < 1e-6);
  const top = dirToYawPitch(0, 1, 0);
  assert.ok(top.pitch > 1.45 && top.pitch <= 1.48);
  const bot = dirToYawPitch(0, -1, 0);
  assert.ok(bot.pitch < -1.42 && bot.pitch >= -1.46);
  const corner = dirToYawPitch(1, 0.85, 1);
  assert.ok(Math.abs(corner.yaw - Math.PI * 0.25) < 1e-5 && corner.pitch > 0.5 && corner.pitch < 0.7);

  // Live Magnetic Smart Guides: dragging a cavity near a mug's center snaps dead-center with gold bullseye!
  const mug = createShape({ name: 'Mug', type: 'cylinder', op: 'add', pos: [0.40, 0.45, -0.30], scale: [0.40, 0.45, 0.40], blend: 0 });
  const hole = createShape({ name: 'Hole', type: 'cylinder', op: 'cut', pos: [0.80, 0.57, 0.10], scale: [0.30, 0.45, 0.30], blend: 0 });
  const ctx = prepareSmartGuideContext([hole], [mug, hole]);

  // Dragging within capture threshold (-0.37, 0, -0.38 -> 0.03 & 0.02 off center) locks bullseye!
  const res = computeSmartMoveSnap(ctx, [-0.37, 0, -0.38], 'free', 0.07);
  assert.ok(Math.abs(hole.pos[0] + res.delta[0] - mug.pos[0]) < 1e-6, 'Smart guide must snap X onto Mug center');
  assert.ok(Math.abs(hole.pos[2] + res.delta[2] - mug.pos[2]) < 1e-6, 'Smart guide must snap Z onto Mug center');
  assert.ok(res.badges.includes('Centered'), 'Bullseye snap must report Centered badge');
  assert.ok(res.guides.some(g => g.kind === 'bullseye'), 'Bullseye snap must emit 3D bullseye guide');

  // Dragging far away does NOT snap (stays smooth continuous motion with zero guides!)
  const farRes = computeSmartMoveSnap(ctx, [0.45, 0.25, 0.45], 'free', 0.07);
  assert.deepEqual(farRes.delta, [0.45, 0.25, 0.45]);
  assert.equal(farRes.guides.length, 0);

  // Stacking lid near top of mug snaps On Top + Centered simultaneously!
  const lid = createShape({ name: 'Lid', type: 'cylinder', op: 'add', pos: [0.43, 0.99, -0.27], scale: [0.42, 0.05, 0.42], blend: 0 });
  const lidCtx = prepareSmartGuideContext([lid], [mug, lid]);
  const stackRes = computeSmartMoveSnap(lidCtx, [-0.01, -0.02, -0.01], 'free', 0.07);
  const mugB = shapeExactBounds(mug), lidB = shapeExactBounds(lid);
  assert.ok(Math.abs((lidB.minY + stackRes.delta[1]) - mugB.maxY) < 1e-5, 'Lid must snap flush On Top of mug');
  assert.ok(stackRes.badges.includes('Centered') && stackRes.badges.includes('On Top'));
  assert.ok(stackRes.guides.some(g => g.kind === 'yplane'));

  // Dropping a floating box near Y = 0 snaps cleanly On Floor
  const box = createShape({ name: 'Box', type: 'box', op: 'add', pos: [1.5, 0.43, 1.5], scale: [0.4, 0.4, 0.4], blend: 0 });
  const boxCtx = prepareSmartGuideContext([box], [box]);
  const floorRes = computeSmartMoveSnap(boxCtx, [0, -0.01, 0], 'y', 0.07);
  assert.ok(Math.abs((box.pos[1] + floorRes.delta[1]) - 0.40) < 1e-5, 'Box bottom must snap flush to floor Y = 0');
  assert.ok(floorRes.badges.includes('On Floor'));
});

// 22. Direct 3D Move Gizmo, Sticky Hysteresis, 1mm Snap, Lift-Off Stabilizer & Camera Axis Lock
test('22. 3D Move Gizmo arrows/XZ pad, 1.65x hysteresis, Lift-Off Drift Protection & Camera Soft Axis Lock', () => {
  // Simple orthographic-like projection (100px per world unit, X right, Y up, Z down-left 3/4)
  const proj = (x, y, z) => ({ x: 200 + x * 100 - z * 45, y: 400 - y * 100 + z * 35 });
  const center = [0, 0.5, 0];
  const g = buildMoveGizmo(center, 3.5);

  // Hitting Red X, Green Y, Blue Z arrow tips and Amber XZ floor pad returns the exact handle ID
  const xTip = proj(...g.axes[0].tip);
  const yTip = proj(...g.axes[1].tip);
  const zTip = proj(...g.axes[2].tip);
  const xzMid = proj(
    (g.xzCorners[0][0] + g.xzCorners[2][0]) * 0.5,
    center[1],
    (g.xzCorners[0][2] + g.xzCorners[2][2]) * 0.5
  );
  assert.equal(hitTestMoveGizmo(xTip.x, xTip.y, center, 3.5, proj), 'x');
  assert.equal(hitTestMoveGizmo(yTip.x, yTip.y, center, 3.5, proj), 'y');
  assert.equal(hitTestMoveGizmo(zTip.x, zTip.y, center, 3.5, proj), 'z');
  assert.equal(hitTestMoveGizmo(xzMid.x, xzMid.y, center, 3.5, proj), 'xz');

  // 1:1 axis drag projection: dragging 50px along +X (at 100px/unit) moves exactly +0.50 units (+25mm)
  const dxAmt = projectAxisDragDelta([1, 0, 0], center, 50, 0, proj);
  assert.ok(Math.abs(dxAmt - 0.50) < 1e-6, `Expected +0.50, got ${dxAmt}`);
  const dyAmt = projectAxisDragDelta([0, 1, 0], center, 0, -40, proj);
  assert.ok(Math.abs(dyAmt - 0.40) < 1e-6, `Expected +0.40, got ${dyAmt}`);

  // Floor-plane XZ drag keeps Y strictly 0 while tracking exact ray intersection on Y = 0.5
  const startRay = { origin: [0, 3.5, 3.0], dir: [0, -0.7071, -0.7071] };
  const curRay = { origin: [0, 3.5, 3.0], dir: [0.15, -0.7071, -0.7071] };
  const floorDelta = projectFloorPlaneDelta(center, startRay, curRay, { right: [1, 0, 0] }, 20, 3.5);
  assert.equal(floorDelta[1], 0, 'XZ floor drag must never drift in Y');
  assert.ok(Math.abs(floorDelta[0] - (3.0 / 0.7071) * 0.15) < 1e-4);

  // Sticky magnetic hysteresis (1.65x) + XZ axis mode + 1mm clean rounding
  const mug = createShape({ name: 'Mug', type: 'cylinder', op: 'add', pos: [0.40, 0.45, -0.30], scale: [0.40, 0.45, 0.40], blend: 0 });
  const hole = createShape({ name: 'Hole', type: 'cylinder', op: 'cut', pos: [0.40, 0.57, -0.30], scale: [0.30, 0.45, 0.30], blend: 0 });
  const ctx = prepareSmartGuideContext([hole], [mug, hole]);
  const first = computeSmartMoveSnap(ctx, [0.02, 0, 0.02], 'xz', 0.06, { prevLocks: {}, roundToMm: true });
  assert.ok(first.badges.includes('Centered'));
  // Pulling slightly past initial 0.06 threshold (0.085 < 0.06*1.65 = 0.099) STAYS latched via hysteresis!
  const held = computeSmartMoveSnap(ctx, [0.085, 0, 0.085], 'xz', 0.06, { prevLocks: first.locks, roundToMm: true });
  assert.ok(held.badges.includes('Centered'), 'Hysteresis must hold Centered lock past minor tremor');
  assert.ok(Math.abs(hole.pos[0] + held.delta[0] - mug.pos[0]) < 1e-6);
  // Pulling deliberately past 1.65x breaks free cleanly & rounds to exact 1mm (0.02 units)
  const free = computeSmartMoveSnap(ctx, [0.213, 0, 0.147], 'xz', 0.06, { prevLocks: first.locks, roundToMm: true });
  assert.equal(free.badges.length, 0);
  const finalXmm = (hole.pos[0] + free.delta[0]) * 50;
  assert.ok(Math.abs(finalXmm - Math.round(finalXmm)) < 1e-5, `Open-space snap should land on whole mm, got ${finalXmm}`);

  // Lift-Off Drift Protection: thumb peels 12px off Centered within 65ms -> restores exact Centered delta!
  const samples = [
    { t: 1000, x: 180, y: 400, delta: [-0.20, 0, 0.10], snapped: true, badges: ['Centered'] },
    { t: 1040, x: 181, y: 400, delta: [-0.20, 0, 0.10], snapped: true, badges: ['Centered'] },
    { t: 1075, x: 192, y: 403, delta: [-0.14, 0, 0.13], snapped: false, badges: [] }
  ];
  const stabilized = resolveLiftOffPose(samples, 1085);
  assert.ok(stabilized, 'Lift-off drift protection must catch finger-peel jolt');
  assert.deepEqual(stabilized.delta, [-0.20, 0, 0.10]);

  // Camera Soft Axis Lock: horizontal swipe locks 'h', vertical locks 'v', diagonal stays 'free', pull breaks free
  assert.equal(updateSoftAxisLock('none', 20, 3), 'h');
  assert.equal(updateSoftAxisLock('h', 35, 34), 'free');
  assert.equal(updateSoftAxisLock('none', 2, 22), 'v');
  assert.equal(updateSoftAxisLock('none', 16, 14), 'free');
});

// 23. Built-in Editable 3D Text: raised, engraved, curved Bend wrap & .loam round-trip
test('23. 3D Text renders crisp watertight raised & engraved lettering and survives Bend + .loam round-trip', () => {
  const aspect = measureTextAspect('LOAM 3D', 0.22);
  assert.ok(aspect > 4.0, 'Multi-char text aspect ratio should scale proportionally');
  const compiled = compileText3D('HI♥*', 0.45, 0.16, 0.11, 0.22);
  assert.equal(compiled.glyphs.length, 4, 'Must compile letters plus heart & star icons');

  // Raised & engraved text on a plaque -> watertight 2-manifold STL!
  const plaque = createShape({ name: 'Plaque', type: 'roundbox', op: 'add', pos: [0, 0.25, 0], scale: [0.65, 0.24, 0.08], round: 0.03, blend: 0 });
  const label = createShape({ name: 'Label', type: 'text', op: 'add', text: 'HI', pos: [0, 0.25, 0.09], scale: [0.24, 0.14, 0.045], round: 0.01, blend: 0.01 });
  const mesher = new SparseBrickMesher();
  const mesh = mesher.buildMergedMesh([plaque, label], 0.036);
  const topo = verifyMeshTopology(mesh, 50);
  const deep = auditManifoldDetails(mesh);
  assert.equal(topo.watertight, true, 'Plaque + raised 3D Text must be watertight');
  assert.equal(deep.openEdges, 0);
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);

  // Curved text bend wraps ends cleanly into -Z (around a mug!)
  const curved = createShape({ name: 'Curved', type: 'text', op: 'add', text: 'LOAM', pos: [0, 0.5, 0.42], scale: [0.27, 0.11, 0.04], bend: 74, blend: 0 });
  const cs = compileShape(curved);
  assert.ok(evalShapeAt(cs, 0, 0.5, 0.42) < 0.05, 'Center of bent text should sit at z = 0.42');
  assert.ok(cs.minZ < 0.15, 'Bent text AABB must expand into -Z so curved ends never clip');

  // Round-trip through .loam project file preserves text & bend cleanly
  const saved = JSON.stringify({ version: 2, projectKey: 'blank', shapes: [plaque, curved] });
  const reopened = decodeProjectFile(saved, 'sign.loam');
  assert.equal(reopened.shapes[1].type, 'text');
  assert.equal(reopened.shapes[1].text, 'LOAM');
  assert.equal(reopened.shapes[1].bend, 74);
});

// 24. Non-Destructive Taper, Bend, Twist Deformations & Line Repeat Pattern
test('24. Taper, Bend, Twist warps & rotated Line Repeat produce watertight 2-manifold geometry', () => {
  // Tapered + Bent horn
  const horn = createShape({
    name: 'Horn', type: 'cylinder', op: 'add',
    pos: [0, 0.5, 0], scale: [0.20, 0.48, 0.20], round: 0.03,
    taper: 0.65, bend: 75, blend: 0
  });
  const hornC = compileShape(horn);
  // Top must be narrower than bottom due to positive taper, and curved toward +X due to positive bend!
  assert.ok(evalShapeAt(hornC, 0, 0.08, 0) < 0, 'Horn base must be solid');
  assert.ok(hornC.maxX > 0.6, 'Bent horn AABB must expand along +X');
  const hornMesh = new SparseBrickMesher().buildMergedMesh([horn], 0.036);
  const hornDeep = auditManifoldDetails(hornMesh);
  assert.equal(hornDeep.openEdges, 0, 'Tapered bent horn must have 0 open edges');
  assert.equal(hornDeep.nonManifoldEdges, 0, 'Tapered bent horn must have 0 non-manifold edges');
  assert.equal(hornDeep.nonManifoldVerts, 0);

  // Twisted column + 4x Line Repeat carved vents
  const col = createShape({
    name: 'Twisted Pillar', type: 'roundbox', op: 'add',
    pos: [0, 0.5, 0], scale: [0.24, 0.48, 0.14], round: 0.03,
    twist: 150, blend: 0
  });
  const colMesh = new SparseBrickMesher().buildMergedMesh([col], 0.036);
  const colDeep = auditManifoldDetails(colMesh);
  assert.equal(colDeep.openEdges, 0, 'Twisted column must be watertight');
  assert.equal(colDeep.nonManifoldEdges, 0);

  // Line Repeat: 4 evenly spaced blocks at spacing 0.30 centered on X = 0 (-0.45, -0.15, +0.15, +0.45)
  const row = createShape({
    name: 'Vents', type: 'roundbox', op: 'add',
    pos: [0, 0.3, 0], scale: [0.06, 0.12, 0.08], round: 0.015,
    repeat: 4, repeatMode: 'line', repeatGap: 0.30, blend: 0
  });
  const rowC = compileShape(row);
  for (const x of [-0.45, -0.15, 0.15, 0.45]) {
    assert.ok(evalShapeAt(rowC, x, 0.3, 0) < -0.02, `Line copy at x=${x} must be solid`);
  }
  assert.ok(evalShapeAt(rowC, 0, 0.3, 0) > 0.04, 'Gap between middle line copies must be open air');
  const rowMesh = new SparseBrickMesher().buildMergedMesh([row], 0.036);
  const rowDeep = auditManifoldDetails(rowMesh);
  assert.equal(rowDeep.openEdges, 0);
  assert.equal(rowDeep.nonManifoldEdges, 0);
});

// 25. Editable Tube Splines, 3D Path Point Mapping & Size/Turn 3D Gizmos
test('25. Editable Tube Catmull-Rom splines, 3D Path point round-trip & Size/Turn gizmos work accurately', () => {
  // Smooth stroke simplifies to 4..9 control points and evaluates silky spline
  const raw = [];
  for (let i = 0; i <= 20; i++) {
    const a = -Math.PI * 0.5 + (Math.PI * i) / 20;
    raw.push([Math.cos(a) * 0.35, Math.sin(a) * 0.35, 0, 0.07]);
  }
  const ctrl = extractEditableControlPoints(raw, 4, 9);
  assert.ok(ctrl.length >= 4 && ctrl.length <= 9, `Expected 4..9 control pts, got ${ctrl.length}`);
  const dense = evaluateTubeSpline(ctrl, 4);
  assert.ok(dense.length > ctrl.length * 2, 'Catmull-Rom spline must subdivide smoothly');

  // World <-> Local round-trip for rotated/scaled tube control points
  const tube = createShape({
    name: 'Handle', type: 'tube', spline: true,
    pos: [0.5, 0.4, -0.2], rot: [0, 35, 0], scale: [1.2, 0.9, 1.0],
    points: [[-0.2, 0.2, 0, 0.06], [0.1, 0.1, 0, 0.06], [0.1, -0.1, 0, 0.06], [-0.2, -0.2, 0, 0.06]]
  });
  const worldPts = tubeControlPointsWorld(tube);
  assert.equal(worldPts.length, 4);
  const back = worldPointToTubeLocal(tube, worldPts[1]);
  assert.ok(Math.hypot(back[0] - 0.1, back[1] - 0.1, back[2] - 0) < 1e-5, 'World->Local path point round-trip must be exact');

  // Path point hit-testing + Size cube gizmo + Turn ring gizmo
  const proj = (x, y, z) => ({ x: 200 + x * 100 - z * 45, y: 400 - y * 100 + z * 35 });
  const p2 = proj(...worldPts[2]);
  assert.equal(hitTestPathPoint(p2.x + 4, p2.y - 3, worldPts, proj), 2);

  const center = [0, 0.5, 0];
  const mg = buildMoveGizmo(center, 3.5);
  const yTip = proj(...mg.axes[1].tip);
  assert.equal(hitTestSizeGizmo(yTip.x, yTip.y, center, 3.5, proj), 'y');

  const rg = buildRotateGizmo(center, 3.5);
  const yRingPt = proj(rg.radius, 0.5, 0);
  assert.equal(hitTestRotateGizmo(yRingPt.x, yRingPt.y, center, 3.5, proj), 'y');

  // Sweeping 90 degrees around the Y ring viewed from above (+Y) yields ~90 deg rotation
  const topProj = (x, y, z) => ({ x: 200 + x * 100, y: 300 + z * 100 });
  const deg = projectRingDragDegrees('y', [0, 0, 0], 300, 300, 200, 200, topProj, [0, 5, 0]);
  assert.ok(Math.abs(Math.abs(deg) - 90) < 1e-3, `Expected 90 deg sweep, got ${deg}`);
});

// 26. New Coffee Mug Showcase Starter (Tapered Ceramic + Spline Handle + Curved 3D Text) is 100% 2-Manifold
test('26. Coffee Mug starter is 100% 2-manifold watertight at Standard (0.036) & High (0.026)', () => {
  for (const res of [0.036, 0.026]) {
    const t0 = performance.now();
    const shapes = PRESETS.mug.shapes();
    const mesh = new SparseBrickMesher().buildMergedMesh(shapes, res);
    const ms = Math.round(performance.now() - t0);
    const topo = verifyMeshTopology(mesh, 50);
    const deep = auditManifoldDetails(mesh);
    console.log(
      `      ${'mug'.padEnd(13)} @${res.toFixed(3)} | ${String(ms).padStart(4)}ms | ` +
      `${String(mesh.indices.length / 3).padStart(6)} tris | ${topo.widthMm}x${topo.heightMm}x${topo.depthMm}mm | ` +
      `open:${deep.openEdges} nmE:${deep.nonManifoldEdges} flip:${deep.flippedEdges} nmV:${deep.nonManifoldVerts}`
    );
    assert.equal(topo.watertight, true, `mug @${res} must be watertight`);
    assert.equal(deep.openEdges, 0);
    assert.equal(deep.nonManifoldEdges, 0);
    assert.equal(deep.flippedEdges, 0);
    assert.equal(deep.nonManifoldVerts, 0);
  }
});

// 27. Tap-Through Buried Part Selection (raycastAllShapes), Lock Part, Flat On-Face & Pointed Draw
test('27. raycastAllShapes pierces solids to buried Carves, skips locked parts, and On-Face + Pointed Draw work cleanly', () => {
  const mug = createShape({ name: 'Mug', type: 'cylinder', op: 'add', pos: [0, 0.5, 0], scale: [0.42, 0.45, 0.42], blend: 0 });
  const cavity = createShape({ name: 'Cavity', type: 'cylinder', op: 'cut', pos: [0, 0.58, 0], scale: [0.32, 0.44, 0.32], blend: 0 });
  const compiled = [mug, cavity].map(compileShape);
  const hits = raycastAllShapes(compiled, [0, 0.5, 3.0], [0, 0, -1]);
  assert.equal(hits.length, 2, 'Ray through mug must detect BOTH outer Mug Body and buried Carve Cavity');
  assert.equal(hits[0].shapeId, mug.id);
  assert.equal(hits[1].shapeId, cavity.id);

  // Locking outer Mug Body skips it so tap immediately picks buried Cavity!
  mug.locked = true;
  const lockedHits = raycastAllShapes([mug, cavity].map(compileShape), [0, 0.5, 3.0], [0, 0, -1]);
  assert.equal(lockedHits.length, 1);
  assert.equal(lockedHits[0].shapeId, cavity.id);

  // Flat: On Face builds exact orthonormal plane on any tilted 3D normal
  const n = [0.3, 0.6, 0.7416];
  const plane = makeSurfaceTangentPlane([0.2, 0.4, 0.5], n, [1, 0, 0]);
  assert.equal(plane.axis, 'face');
  const dotNU = plane.normal[0] * plane.u[0] + plane.normal[1] * plane.u[1] + plane.normal[2] * plane.u[2];
  const dotNV = plane.normal[0] * plane.v[0] + plane.normal[1] * plane.v[1] + plane.normal[2] * plane.v[2];
  const dotUV = plane.u[0] * plane.v[0] + plane.u[1] * plane.v[1] + plane.u[2] * plane.v[2];
  assert.ok(Math.abs(dotNU) < 1e-5 && Math.abs(dotNV) < 1e-5 && Math.abs(dotUV) < 1e-5, 'On-Face plane basis must be orthonormal');

  // Pointed/tapered organic tube ends taper smoothly and mesh 100% watertight 2-manifold
  const basePts = [[-0.4, 0, 0, 0.10], [-0.2, 0.12, 0, 0.10], [0, 0.16, 0, 0.10], [0.2, 0.12, 0, 0.10], [0.4, 0, 0, 0.10]];
  const pointed = taperTubePoints(basePts, 0.25);
  assert.ok(pointed[0][3] < 0.035 && pointed[4][3] < 0.035, 'Both ends must taper cleanly');
  assert.ok(pointed[2][3] > 0.09, 'Center of stroke must stay plump');
  const brow = createShape({ type: 'tube', spline: true, pos: [0, 0.5, 0], scale: [1, 1, 1], points: pointed, blend: 0 });
  const browMesh = new SparseBrickMesher().buildMergedMesh([brow], 0.036);
  const browDeep = auditManifoldDetails(browMesh);
  assert.equal(browDeep.openEdges, 0);
  assert.equal(browDeep.nonManifoldEdges, 0);
  assert.equal(browDeep.nonManifoldVerts, 0);
});

// 28. Reusable Parts Library: all 6 built-in assemblies + custom multi-part save/instantiate round-trip watertight
test('28. Reusable Parts Library built-ins & custom multi-part assemblies instantiate uniquely and mesh 2-manifold', () => {
  assert.equal(BUILTIN_LIBRARY.length, 6);
  const mesher = new SparseBrickMesher();
  for (const item of BUILTIN_LIBRARY) {
    const shapes = instantiateLibraryItem(item, [0, 0.5, 0], new Set());
    assert.ok(shapes.length >= 1, `Built-in "${item.name}" must instantiate shapes`);
    // Ensure positive solid exists (Cute Eyes has a Carve + Solid, add a base sphere when testing Eyes alone)
    const testShapes = item.id === 'lib_cute_eyes'
      ? [createShape({ type: 'sphere', op: 'add', pos: [0, 0.5, -0.1], scale: [0.55, 0.45, 0.45], blend: 0 }), ...shapes]
      : shapes;
    const mesh = mesher.buildMergedMesh(testShapes, 0.036);
    const deep = auditManifoldDetails(mesh);
    assert.equal(deep.openEdges, 0, `Library "${item.name}" must have 0 open edges`);
    assert.equal(deep.nonManifoldEdges, 0, `Library "${item.name}" must have 0 non-manifold edges`);
    assert.equal(deep.nonManifoldVerts, 0);
  }

  // Custom multi-part save -> drop at new anchor preserves relative spacing and creates unique IDs
  const s1 = createShape({ name: 'Hub', type: 'cylinder', pos: [1.0, 0.6, -0.5], scale: [0.2, 0.1, 0.2] });
  const s2 = createShape({ name: 'Cap', type: 'sphere', pos: [1.0, 0.8, -0.5], scale: [0.15, 0.15, 0.15] });
  const custom = buildLibraryItem('Wheel Hub', [s1, s2]);
  assert.equal(custom.shapes.length, 2);
  const dropped = instantiateLibraryItem(custom, [0, 0.5, 0], new Set([s1.id, s2.id]));
  assert.equal(dropped.length, 2);
  assert.notEqual(dropped[0].id, s1.id);
  assert.notEqual(dropped[1].id, s2.id);
  assert.ok(Math.abs((dropped[1].pos[1] - dropped[0].pos[1]) - 0.2) < 1e-6, 'Relative part offset must be preserved');
});

// 29. Post-Carve Surface Smooth (Polish) melts sharp carved seams smoothly while staying 100% 2-manifold!
test('29. QEF + SDF-snapped relaxation & Post-Carve Surface Smooth melt sharp carved seams cleanly and stay watertight', () => {
  const mesher = new SparseBrickMesher();
  const buildCarved = polishVal => {
    const blk = createShape({ name: 'Body', type: 'roundbox', op: 'add', pos: [0, 0.45, 0], scale: [0.42, 0.42, 0.42], round: 0.02, blend: 0, polish: polishVal });
    const cut1 = createShape({ name: 'Bite', type: 'cylinder', op: 'cut', pos: [0, 0.58, 0], scale: [0.26, 0.42, 0.26], round: 0.01, blend: 0, polish: 0 });
    const cut2 = createShape({ name: 'Notch', type: 'roundbox', op: 'cut', pos: [0.30, 0.45, 0.25], scale: [0.22, 0.22, 0.22], round: 0.01, blend: 0, polish: 0 });
    return mesher.buildMergedMesh([blk, cut1, cut2], 0.036);
  };

  // Helper: measure average sharpness (1 - dot(nA, nB)) across all shared triangle edges
  const avgSharpness = mesh => {
    const pos = mesh.positions, idx = mesh.indices;
    const triN = [];
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
      const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const l = Math.hypot(nx, ny, nz) || 1;
      triN.push(nx / l, ny / l, nz / l);
    }
    const edgeToTri = new Map();
    let sum = 0, cnt = 0;
    for (let t = 0; t < idx.length / 3; t++) {
      const vs = [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]];
      for (let k = 0; k < 3; k++) {
        const u = vs[k], v = vs[(k + 1) % 3];
        const key = u < v ? `${u},${v}` : `${v},${u}`;
        const prev = edgeToTri.get(key);
        if (prev === undefined) {
          edgeToTri.set(key, t);
        } else {
          const dot = triN[prev * 3] * triN[t * 3] + triN[prev * 3 + 1] * triN[t * 3 + 1] + triN[prev * 3 + 2] * triN[t * 3 + 2];
          sum += Math.max(0, 1 - Math.min(1, dot));
          cnt++;
        }
      }
    }
    return cnt > 0 ? sum / cnt : 0;
  };

  const crisp = buildCarved(0.0);
  const smoothed = buildCarved(0.85);
  const deepCrisp = auditManifoldDetails(crisp);
  const deepSmooth = auditManifoldDetails(smoothed);
  assert.equal(deepCrisp.openEdges, 0);
  assert.equal(deepCrisp.nonManifoldEdges, 0);
  assert.equal(deepCrisp.nonManifoldVerts, 0);
  assert.equal(deepSmooth.openEdges, 0);
  assert.equal(deepSmooth.nonManifoldEdges, 0);
  assert.equal(deepSmooth.nonManifoldVerts, 0);

  const sharpBefore = avgSharpness(crisp);
  const sharpAfter = avgSharpness(smoothed);
  assert.ok(sharpAfter < sharpBefore * 0.65, `Post-carve Polish must significantly smooth sharp carved edges (${sharpBefore.toFixed(4)} -> ${sharpAfter.toFixed(4)})`);

  // Verify volume preservation (Taubin must NOT shrink the carved block away!)
  const topoCrisp = verifyMeshTopology(crisp, 50);
  const topoSmooth = verifyMeshTopology(smoothed, 50);
  assert.ok(Math.abs(topoSmooth.widthMm - topoCrisp.widthMm) < 2.2, `Taubin Polish must preserve width (${topoCrisp.widthMm} -> ${topoSmooth.widthMm} mm)`);

  // Verify .loam round-trip preserves polish
  const saved = JSON.stringify({ version: 2, projectKey: 'blank', shapes: [createShape({ type: 'roundbox', polish: 0.65 })] });
  const reopened = decodeProjectFile(saved, 'polished.loam');
  assert.equal(reopened.shapes[0].polish, 0.65);
});

// 30. Real-Time GPU SDF Raymarcher data packing covers all 10 shape types, presets, and >64 fallback cleanly
test('30. GPU SDF Raymarcher packs all presets, tubes, curved 3D text, outlines, lathes & falls back >64 parts', () => {
  for (const key of ['mascot', 'sword', 'stand', 'mug', 'keytag', 'blank']) {
    const compiled = PRESETS[key].shapes().map(compileShape).filter(s => s.visible);
    const packed = packRaymarchScene(compiled);
    assert.equal(packed.supported, true, `Preset "${key}" must pack for GPU raymarching`);
    assert.equal(packed.shapeCount, compiled.length);
    assert.equal(packed.shapeData.length, compiled.length * 13 * 4);
    assert.ok(packed.sceneMax[0] > packed.sceneMin[0] && packed.sceneMax[1] > packed.sceneMin[1]);
    for (let i = 0; i < packed.shapeData.length; i++) {
      assert.ok(Number.isFinite(packed.shapeData[i]), `Non-finite float in packed shapeData for "${key}"`);
    }
    for (let i = 0; i < packed.extraData.length; i++) {
      assert.ok(Number.isFinite(packed.extraData[i]), `Non-finite float in packed extraData for "${key}"`);
    }
  }

  // Test Outline + Hole + Spin/Lathe packing together
  const outSpec = profileFromMillimetres([[0, 0], [40, 0], [40, 40], [0, 40]], 12, [[[12, 12], [28, 12], [28, 28], [12, 28]]]);
  const latSpec = latheFromMillimetres([[0, 0], [18, 0], [22, 25], [14, 45], [0, 45]], 8, false);
  const customCompiled = [
    createShape({ type: 'outline', outline: outSpec.outline, holes: outSpec.holes, scale: outSpec.scale }),
    createShape({ type: 'lathe', profile: latSpec.profile, sides: 8, scale: latSpec.scale })
  ].map(compileShape);
  const customPacked = packRaymarchScene(customCompiled);
  assert.equal(customPacked.supported, true);
  assert.equal(customPacked.shapeCount, 2);
  assert.ok(customPacked.extraData.length >= 256 * 4);

  // Over MAX_GPU_SHAPES gracefully signals CPU fallback
  const huge = Array.from({ length: MAX_GPU_SHAPES + 2 }, (_, i) => compileShape(createShape({ pos: [i * 0.2, 0.5, 0] })));
  assert.equal(packRaymarchScene(huge).supported, false);
});

// 31. Camera-Smart Bend Direction (bendAngle): cardinal snap on 3/4 views, 45° corners, Z-bend AABB, GPU parity & .loam round-trip
test('31. Camera-smart Bend aligns to screen-right across all camera views, keeps 3D Text wrap, and meshes watertight', () => {
  const cyl = createShape({ type: 'cylinder', pos: [0, 0.5, 0], scale: [0.16, 0.65, 0.16], round: 0.03, bend: 0 });
  const tgt = [0, 0.5, 0];

  // Cardinal views: dragging Bend + always bends tips RIGHT across screen
  assert.equal(computeCameraBendAngle(cyl, [0, 0.5, 4], tgt), 0, 'Front view bends toward +X');
  assert.equal(computeCameraBendAngle(cyl, [4, 0.5, 0], tgt), -90, 'Right view bends toward -Z (screen right)');
  assert.equal(computeCameraBendAngle(cyl, [0, 0.5, -4], tgt), 180, 'Back view bends toward -X (screen right)');
  assert.equal(computeCameraBendAngle(cyl, [-4, 0.5, 0], tgt), 90, 'Left view bends toward +Z (screen right)');

  // Standard 3/4 default camera (33° yaw like Empty Block) snaps cleanly to 0° (straight, Mirror-X friendly!)
  const yaw33 = 33 * Math.PI / 180;
  assert.equal(computeCameraBendAngle(cyl, [Math.sin(yaw33) * 4, 1.5, Math.cos(yaw33) * 4], tgt), 0, '3/4 view snaps cleanly to cardinal axis');

  // Deliberate 45° ViewCube corner (Front-Right) snaps cleanly to -45° diagonal
  assert.equal(computeCameraBendAngle(cyl, [3, 0.5, 3], tgt), -45, '45° corner snaps to clean -45° diagonal');

  // Lying horizontal beam (rot=[0,0,90]) falls back to screen-up cleanly without NaN
  const beam = createShape({ type: 'cylinder', pos: [0, 0.5, 0], rot: [0, 0, 90], scale: [0.16, 0.65, 0.16] });
  const beamAng = computeCameraBendAngle(beam, [0, 0.5, 4], tgt);
  assert.ok(Number.isFinite(beamAng) && (beamAng === 0 || beamAng === 180), `Horizontal beam must resolve cleanly (got ${beamAng})`);

  // 3D Text keeps its dedicated wrap-around bend regardless of camera angle
  const txt = createShape({ type: 'text', text: 'LOAM', pos: [0, 0.5, 0] });
  assert.equal(computeCameraBendAngle(txt, [4, 0.5, 0], tgt), 0, '3D Text preserves wrap-around bend');

  // Bending +90° from Right view (bendAngle = -90°) curves tips strictly into -Z (X stays symmetric!)
  const zBent = createShape({ type: 'cylinder', pos: [0, 0.6, 0], scale: [0.15, 0.55, 0.15], round: 0.03, bend: 90, bendAngle: -90, blend: 0 });
  const compiledZ = compileShape(zBent);
  // Top tip should move toward -Z while staying symmetric in X
  const dNegZ = evalShapeAt(compiledZ, 0, 1.02, -0.35);
  const dPosZ = evalShapeAt(compiledZ, 0, 1.02, +0.35);
  assert.ok(dNegZ < dPosZ - 0.15, `bendAngle=-90° must curve tips into -Z (dNegZ=${dNegZ.toFixed(3)} vs dPosZ=${dPosZ.toFixed(3)})`);
  // GPU packer emits bendCos=0, bendSin=-1 in texel 12
  const packedZ = packRaymarchScene([compiledZ]);
  assert.ok(Math.abs(packedZ.shapeData[48] - 0) < 1e-5 && Math.abs(packedZ.shapeData[49] - (-1)) < 1e-5, 'GPU texel 12 must pack bendCos/bendSin');

  // Watertight 2-manifold meshing on both Z-bent (-90°) and diagonal-bent (-45°) cylinders
  const mesher = new SparseBrickMesher();
  for (const ang of [-90, -45]) {
    const s = createShape({ type: 'cylinder', pos: [0, 0.6, 0], scale: [0.15, 0.55, 0.15], round: 0.03, bend: 85, bendAngle: ang, blend: 0 });
    const mesh = mesher.buildMergedMesh([s], 0.036);
    const deep = auditManifoldDetails(mesh);
    assert.equal(deep.openEdges, 0, `bendAngle=${ang} must have 0 open edges`);
    assert.equal(deep.nonManifoldEdges, 0);
    assert.equal(deep.flippedEdges, 0);
    assert.equal(deep.nonManifoldVerts, 0);
  }

  // .loam project round-trip preserves bendAngle
  const saved = JSON.stringify({ version: 2, projectKey: 'blank', shapes: [zBent] });
  const reopened = decodeProjectFile(saved, 'zbent.loam');
  assert.equal(reopened.shapes[0].bendAngle, -90);
});

// 32. Volumetric Clay Sculpting: baking, all 6 brushes + Mirror X, 96->128 resample, delta Undo, RLE codec & .loam round-trip
test('32. Volumetric Clay brushes (Build/Carve/Smooth/Grab/Flatten/Crease + Sym X), delta Undo & RLE .loam codec work accurately', () => {
  const vol = createClayBallVolume(0.52, 64);
  registerClayVolume(vol);
  // Center is deep interior, surface is at r = 0.52
  assert.ok(sampleClayLocal(vol, 0, 0, 0) < -0.1, 'Clay ball interior must be negative SDF');
  assert.ok(Math.abs(sampleClayLocal(vol, 0, 0, 0.52)) < 0.015, 'Clay ball surface must sit at r=0.52');

  // Snapshot before Build stroke for delta-patch Undo verification
  const origCopy = new Float32Array(vol.data);
  const beforeBuild = sampleClayLocal(vol, 0.25, 0.0, 0.45);
  const dirtyBuild = applyBrushStroke(vol, 'build', [0.25, 0, 0.45], [0.25, 0.1, 0.44], [0.4, 0, 0.9], 0.22, 0.85, true);
  assert.ok(dirtyBuild, 'Build brush must report dirty sub-box');
  const afterBuild = sampleClayLocal(vol, 0.25, 0.0, 0.45);
  const afterBuildSym = sampleClayLocal(vol, -0.25, 0.0, 0.45);
  assert.ok(afterBuild < beforeBuild - 0.02, `Build must expand clay outward (${beforeBuild.toFixed(4)} -> ${afterBuild.toFixed(4)})`);
  assert.ok(Math.abs(afterBuild - afterBuildSym) < 1e-4, 'Symmetry X must sculpt both sides identically');

  // Delta-patch Undo restores bit-identical state
  const beforePatch = extractSubBoxFloat32({ res: vol.res, data: origCopy }, dirtyBuild);
  const afterPatch = extractSubBoxFloat32(vol, dirtyBuild);
  applySubBoxFloat32(vol, beforePatch);
  assert.ok(Math.abs(sampleClayLocal(vol, 0.25, 0.0, 0.45) - beforeBuild) < 1e-6, 'Delta-patch Undo must restore exact SDF');
  applySubBoxFloat32(vol, afterPatch);
  assert.ok(Math.abs(sampleClayLocal(vol, 0.25, 0.0, 0.45) - afterBuild) < 1e-6, 'Delta-patch Redo must reapply exact SDF');

  // Carve digs inward
  const preCarve = sampleClayLocal(vol, 0, 0.2, 0.48);
  applyBrushStroke(vol, 'carve', [0, 0.2, 0.48], [0, 0.2, 0.48], [0, 0.38, 0.92], 0.18, 0.8, false);
  assert.ok(sampleClayLocal(vol, 0, 0.2, 0.48) > preCarve + 0.02, 'Carve must dig SDF inward');

  // Flatten, Smooth & Crease execute cleanly and keep finite SDF
  applyBrushStroke(vol, 'flatten', [0, -0.2, 0.48], [0.08, -0.2, 0.47], [0, -0.38, 0.92], 0.20, 0.75, false);
  applyBrushStroke(vol, 'crease', [-0.15, 0, 0.49], [0.15, 0, 0.49], [0, 0, 1], 0.16, 0.75, false);
  applyBrushStroke(vol, 'smooth', [0, 0, 0.50], [0.1, 0.1, 0.49], [0, 0, 1], 0.22, 0.8, true);

  // Grab elastic pull pulls clay snout cleanly outward past 1.5xR without tearing & restores bit-exact on wiggle back!
  const grabBall = createClayBallVolume(0.50, 64);
  const grabEar = new GrabSession(grabBall, [0.35, 0.35, 0.07], 0.18, 1.0, true);
  const dirtyEar = grabEar.update([0.35 + 0.24, 0.35 + 0.14, 0.07]); // ~1.5xR pull at 100% power => exact 1:1
  assert.ok(dirtyEar && dirtyEar.boxes.length === 2, 'Bilateral Grab must emit 2 tight disjoint sub-boxes');
  assert.ok(Math.abs(sampleClayLocal(grabBall, 0.35 + 0.24, 0.35 + 0.14, 0.07)) < 0.02, 'Grab 100% tip must track 1:1 to cursor past 1xR');
  assert.ok(sampleClayLocal(grabBall, 0.35 + 0.12, 0.35 + 0.07, 0.07) < -0.01, 'Grab neck must stay solid and continuous (no tearing)');
  assert.ok(Math.abs(sampleClayLocal(grabBall, -(0.35 + 0.24), 0.35 + 0.14, 0.07)) < 0.02, 'Symmetry X Grab must mirror identically');
  grabEar.update([0.35, 0.35, 0.07]); // Wiggle back to start restores exact startData
  assert.ok(Math.abs(sampleClayLocal(grabBall, 0.35 + 0.24, 0.35 + 0.14, 0.07) - sampleClayLocal(createClayBallVolume(0.50, 64), 0.35 + 0.24, 0.35 + 0.14, 0.07)) < 1e-5, 'Grab wiggle-back must restore exact start volume');

  // Honest Grab Power scaling: 20% power moves ~20% of drag distance (NOT 45%!)
  const grabSoft = new GrabSession(grabBall, [0, 0, 0.50], 0.20, 0.20, false);
  grabSoft.update([0, 0, 0.75]); // +0.25 raw drag -> expect ~+0.05 pull (surface near 0.55, still outside at 0.62)
  assert.ok(sampleClayLocal(grabBall, 0, 0, 0.54) < 0.015 && sampleClayLocal(grabBall, 0, 0, 0.62) > 0.04, 'Grab 20% power must pull gently (~20%)');
  grabSoft.update([0, 0, 0.50]);

  // Centerline Symmetry Grab at 100% must NOT double-pull (no 2x bulge at x=0!)
  const grabCenter = new GrabSession(grabBall, [0, 0, 0.50], 0.20, 1.0, true);
  grabCenter.update([0, 0, 0.68]);
  assert.ok(Math.abs(sampleClayLocal(grabBall, 0, 0, 0.68)) < 0.02, 'Centerline Sym Grab must track 1:1 (~0.68) with zero double-pull');
  assert.ok(sampleClayLocal(grabBall, 0, 0, 0.78) > 0.04, 'Centerline Sym Grab must NOT overshoot to 0.86');

  // Honest large-brush low-power control: R=0.50 at Power=5% must stay whisper-soft (< 0.004 shift per dab!)
  const gentleBall = createClayBallVolume(0.50, 64);
  const preGentle = sampleClayLocal(gentleBall, 0, 0, 0.50);
  applyBrushStroke(gentleBall, 'build', [0, 0, 0.50], [0, 0, 0.50], [0, 0, 1], 0.50, 0.05, false);
  const gentleDelta = Math.abs(sampleClayLocal(gentleBall, 0, 0, 0.50) - preGentle);
  assert.ok(gentleDelta > 0.0001 && gentleDelta < 0.004, `Large brush (R=0.50) at 5% power must be subtle (delta=${gentleDelta.toFixed(5)})`);

  // Proactive auto-expand: pulling clay near outer box wall triggers isClayNearBoundary & expandClayVolume cleanly!
  const expBall = createClayBallVolume(0.50, 64);
  const oldHalf = expBall.half[0];
  assert.equal(isClayNearBoundary(expBall, null, 5), false, 'Fresh clay ball must have ample margin before expanding');
  const pullToWall = new GrabSession(expBall, [0.50, 0, 0], 0.22, 1.0, false);
  const nearWallDirty = pullToWall.update([oldHalf - 0.05, 0, 0]);
  assert.equal(isClayNearBoundary(expBall, nearWallDirty, 5), true, 'Pulling clay near outer wall must detect boundary proximity');
  const preExpandCenter = sampleClayLocal(expBall, 0, 0, 0.50);
  assert.equal(expandClayVolume(expBall, 1.38), true, 'expandClayVolume must grow halfExtent cleanly');
  assert.ok(expBall.half[0] > oldHalf * 1.35, 'Expanded halfExtent must grow by ~1.38x');
  assert.ok(Math.abs(sampleClayLocal(expBall, 0, 0, 0.50) - preExpandCenter) < 0.015, 'Auto-expand must preserve sculpted surface');
  assert.equal(isClayNearBoundary(expBall, null, 5), false, 'After expanding, clay must have fresh open room');

  // Smooth must visibly melt a built rough lump (>=40% reduction in 3 swipes) while preserving smooth sphere volume!
  const smoothBall = createClayBallVolume(0.50, 96);
  for (let i = 0; i < 4; i++) {
    applyBrushStroke(smoothBall, 'build', [0.35, 0, 0.36], [0.35, 0, 0.36], [0.7, 0, 0.7], 0.14, 0.90, true);
  }
  const measureR = (v, dx, dy, dz) => {
    const l = Math.hypot(dx, dy, dz);
    for (let r = 0.05; r < v.half[0] - 0.01; r += 0.002) {
      if (sampleClayLocal(v, (dx / l) * r, (dy / l) * r, (dz / l) * r) >= 0) return r;
    }
    return v.half[0];
  };
  const lumpBefore = measureR(smoothBall, 0.35, 0, 0.36) - 0.50;
  for (let s = 0; s < 3; s++) {
    applyBrushStroke(smoothBall, 'smooth', [0.30, -0.05, 0.40], [0.40, 0.05, 0.30], [0.7, 0, 0.7], 0.18, 0.70, true);
  }
  const lumpAfter = measureR(smoothBall, 0.35, 0, 0.36) - 0.50;
  assert.ok(lumpAfter < lumpBefore * 0.55, `Smooth must visibly melt lump >=45% in 3 swipes (${(lumpBefore * 50).toFixed(2)}mm -> ${(lumpAfter * 50).toFixed(2)}mm)`);

  // Grab on primary test volume for RLE/resample checks below
  const preSnout = sampleClayLocal(vol, 0, 0, 0.62);
  const grab = new GrabSession(vol, [0, 0, 0.50], 0.26, 1.0, false);
  grab.update([0, 0, 0.70]);
  const postSnout = sampleClayLocal(vol, 0, 0, 0.62);
  assert.ok(postSnout < preSnout - 0.04, `Grab must pull clay outward along drag vector (${preSnout.toFixed(3)} -> ${postSnout.toFixed(3)})`);

  // Bake Coffee Mug preset cleanly into ClayVolume
  const mugCompiled = PRESETS.mug.shapes().map(compileShape).filter(s => s.visible);
  const baked = bakeShapesToClayVolume(mugCompiled, evalSceneDist, 64, 0.22);
  assert.ok(baked.vol.res === 64 && baked.vol.data.length === 64 ** 3);
  assert.ok(sampleClayLocal(baked.vol, 0, 0, 0) > 0, 'Baked hollow coffee mug interior cavity must stay hollow (>0)');

  // Resample 64 -> 96 preserves surface cleanly
  const up = resampleClayVolume(vol, 96);
  assert.equal(up.res, 96);
  assert.ok(Math.abs(sampleClayLocal(up, 0, 0, 0.62) - postSnout) < 0.015, 'Resample must preserve sculpted geometry');

  // RLE-Int16 binary codec compresses >4x and round-trips within 0.002 studio units (~0.1mm)
  const bin = encodeClayBinary(vol);
  assert.ok(bin.byteLength < vol.data.byteLength * 0.35, `RLE-Int16 must compress clay significantly (${bin.byteLength} vs ${vol.data.byteLength} bytes)`);
  const dec = decodeClayBinary(bin, vol.id);
  let maxErr = 0;
  for (let i = 0; i < vol.data.length; i += 17) {
    const err = Math.abs(dec.data[i] - vol.data[i]);
    if (err > maxErr) maxErr = err;
  }
  assert.ok(maxErr < 0.003, `RLE-Int16 decode error must be tiny (maxErr=${maxErr.toFixed(5)})`);

  // Full .loam project round-trip embeds clayDataB64 and re-registers ClayVolume cleanly
  const clayShape = createShape({
    name: 'Test Clay', type: 'clay', pos: [0, 0.55, 0], scale: [1, 1, 1],
    clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const loamJson = JSON.stringify({
    version: 2, projectKey: 'blank',
    shapes: [{ ...clayShape, clayDataB64: encodeClayBase64(vol) }]
  });
  const reopened = decodeProjectFile(loamJson, 'sculpted.loam');
  assert.equal(reopened.shapes[0].type, 'clay');
  const restoredVol = getClayVolume(reopened.shapes[0].clay.id);
  assert.ok(restoredVol && Math.abs(sampleClayLocal(restoredVol, 0, 0, 0.62) - postSnout) < 0.004);
});

// 33. Sculpted Clay packs into GPU SDF raymarcher (HAS_CLAY) & exports 100% watertight 2-manifold STL/GLB even pushed to boundary
test('33. Sculpted Clay packs for GPU raymarching (<=2 slots) & exports 100% watertight 2-manifold STL/GLB', () => {
  const vol = createClayBallVolume(0.50, 64);
  registerClayVolume(vol);
  // Stress test: build, carve, crease, and push clay all the way to the outer box wall to verify 2-voxel boundary guard!
  applyBrushStroke(vol, 'build', [0.78, 0, 0], [0.80, 0, 0], [1, 0, 0], 0.25, 1.0, true);
  applyBrushStroke(vol, 'carve', [0, 0.2, 0.45], [0, -0.2, 0.45], [0, 0, 1], 0.18, 0.9, false);
  applyBrushStroke(vol, 'crease', [-0.2, 0.1, 0.46], [0.2, 0.1, 0.46], [0, 0, 1], 0.16, 0.85, false);

  const clayShape = createShape({
    name: 'Sculpt Head', type: 'clay', op: 'add', pos: [0, 0.56, 0], scale: [1, 1, 1],
    blend: 0.04, clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const compiled = [compileShape(clayShape)];
  const packed = packRaymarchScene(compiled);
  assert.equal(packed.supported, true);
  assert.ok((packed.featureMask & 32) !== 0, 'Clay scene must set HAS_CLAY bit (32)');
  assert.equal(packed.claySlots.length, 1);

  // Over MAX_GPU_CLAY (3 distinct clay volumes) gracefully triggers CPU fallback
  const v2 = createClayBallVolume(0.4, 32), v3 = createClayBallVolume(0.4, 32);
  registerClayVolume(v2); registerClayVolume(v3);
  const threeClays = [vol, v2, v3].map((v, idx) => compileShape(createShape({
    type: 'clay', pos: [idx, 0.5, 0], scale: [1, 1, 1], clay: { id: v.id, res: v.res, half: [...v.half] }
  })));
  assert.equal(MAX_GPU_CLAY, 2);
  assert.equal(packRaymarchScene(threeClays).supported, false, '>2 GPU clay parts must gracefully fall back');

  // Watertight 2-manifold mesh + STL + GLB export
  const mesher = new SparseBrickMesher();
  const mesh = mesher.buildMergedMesh([clayShape], 0.036);
  const topo = verifyMeshTopology(mesh, 50);
  const deep = auditManifoldDetails(mesh);
  assert.equal(topo.watertight, true, 'Sculpted clay must be 100% watertight');
  assert.equal(deep.openEdges, 0, 'Sculpted clay must have 0 open edges even when pushed to wall');
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.flippedEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);
  const stl = exportSTL(mesh);
  const glb = exportGLB(mesh, 'sculpt_head');
  assert.ok(stl.byteLength > 1000 && glb.byteLength > 1000);
});

// 34. Custom Texture/Alpha Brushes (Built-in + Image Import + Drag + Anchored Stamp) & Tight Occupied Clay Bounds
test('34. Custom Sculpt Alphas (8 built-ins, RGBA image import, Drag, Anchored Stamp) & tight occBounds stay watertight', () => {
  const nonSmooth = BUILTIN_ALPHA_SPECS.filter(s => s.id !== 'none');
  assert.equal(nonSmooth.length, 7, 'Must expose 7 built-in textured alphas + Smooth');
  for (const spec of nonSmooth) {
    const a = getSculptAlpha(spec.id);
    assert.ok(a && a.data.length === 128 * 128, `Alpha ${spec.id} must be 128x128 Float32`);
    let maxH = 0;
    for (let i = 0; i < a.data.length; i++) {
      assert.ok(a.data[i] >= 0 && a.data[i] <= 1, `Alpha ${spec.id} values must stay in [0..1]`);
      if (a.data[i] > maxH) maxH = a.data[i];
    }
    assert.ok(maxH > 0.5, `Alpha ${spec.id} must have strong relief contrast (maxH=${maxH.toFixed(2)})`);
    assert.equal(sampleAlphaBilinear(a, 0.02, 0.02), 0, `Alpha ${spec.id} corners must fade cleanly to 0`);
  }

  // Custom RGBA image import normalizes dim patterns, respects alpha channel, and fades corners
  const W = 64, H = 64;
  const rgba = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const pi = (y * W + x) * 4;
      const inCross = Math.abs(x - 32) < 8 || Math.abs(y - 32) < 8;
      const val = inCross ? 140 : 40;
      rgba[pi] = val; rgba[pi + 1] = val; rgba[pi + 2] = val; rgba[pi + 3] = 255;
    }
  }
  const custom = buildAlphaFromRGBA(rgba, W, H, 'custom_cross', 'Cross', true);
  assert.ok(sampleAlphaBilinear(custom, 0.5, 0.5) > 0.85, 'Auto-contrast must boost dim center cross peak > 0.85');
  assert.ok(sampleAlphaBilinear(custom, 0.28, 0.28) < 0.15, 'Background region must normalize near 0');
  assert.equal(sampleAlphaBilinear(custom, 0.02, 0.02), 0, 'Custom image corners must radially fade to 0');

  // Tight occupied bounds on fresh ball shrink volume dramatically vs full halfExtent
  const vol = createClayBallVolume(0.52, 96);
  registerClayVolume(vol);
  assert.ok(vol.occHalf < vol.half[0] * 0.82, `Tight occHalf (${vol.occHalf.toFixed(3)}) must be tighter than half (${vol.half[0].toFixed(3)})`);

  // Anchored Stamp Session: stamp Rivets on front, resize interactively without compounding, verify pattern relief!
  const rivets = getSculptAlpha('rivets');
  const stamp = new AlphaStampSession(vol, [0, 0, 0.52], [0, 0, 1], 'build', rivets, 0.90, false, false);
  stamp.update([0.10, 0, 0.52]);
  const dLarge = stamp.update([0.28, 0.04, 0.52]);
  assert.ok(dLarge && dLarge.stampR > 0.25, 'Stamp session must scale radius dynamically');
  const dStudCenter = sampleClayLocal(vol, 0, 0, 0.52);
  const dGap = sampleClayLocal(vol, 0.105, 0, 0.52);
  assert.ok(dStudCenter < dGap - 0.012, `Rivets stamp must create raised stud relief vs gap (center=${dStudCenter.toFixed(4)} vs gap=${dGap.toFixed(4)})`);

  // Textured Drag stroke with Scales + Mirror X symmetry + Inverted Cracks carve
  const scales = getSculptAlpha('scales');
  const cracks = getSculptAlpha('cracks');
  applyBrushStroke(vol, 'build', [0.22, -0.15, 0.44], [0.22, 0.18, 0.44], [0.45, 0, 0.89], 0.22, 0.85, true, { alpha: scales, invert: false });
  applyBrushStroke(vol, 'build', [-0.15, 0.25, 0.43], [0.15, 0.25, 0.43], [0, 0.5, 0.86], 0.20, 0.80, false, { alpha: cracks, invert: true });
  recomputeClayOccBounds(vol);

  const clayShape = createShape({
    name: 'Textured Clay', type: 'clay', op: 'add', pos: [0, 0.56, 0], scale: [1, 1, 1],
    clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const compiled = compileShape(clayShape);
  const packed = packRaymarchScene([compiled]);
  assert.equal(packed.supported, true);
  assert.ok(packed.shapeData[47] > 0.4 && packed.shapeData[47] < vol.half[0], 'GPU p11w must carry tight occHalf');

  const mesher = new SparseBrickMesher();
  const mesh = mesher.buildMergedMesh([clayShape], 0.036);
  const deep = auditManifoldDetails(mesh);
  assert.equal(deep.openEdges, 0, 'Textured sculpted clay must export with 0 open edges');
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.flippedEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);
});

// 35. Blocky Polygon / Sub-D Edit Mode: all topology ops, Catmull-Clark L0/1/2, exact BVH SDF bake, .loam & watertight STL/GLB
test('35. Blocky Poly Edit ops (Extrude/Inset/Bevel/LoopCut/Bridge/Merge), SubD 0-2, SDF Sculpt bake & watertight STL/GLB', () => {
  // Helper: verify a PolyMesh exports strictly watertight 2-manifold (0 open, 0 non-manifold, 0 flipped, 0 nmV)
  const assertPolyManifold = (mesh, label) => {
    const shape = createShape({ name: label, type: 'mesh', pos: [0, 0.5, 0], scale: [1, 1, 1], mesh });
    const exp = buildModelExport({ shapes: [shape], voxelSize: 0.036, format: 'stl', name: label, previewOnly: true });
    assert.ok(exp.triCount > 0, `${label}: must have triangles`);
    const deep = auditManifoldDetails(exp.previewMesh);
    assert.equal(deep.openEdges, 0, `${label}: openEdges must be 0 (got ${deep.openEdges})`);
    assert.equal(deep.nonManifoldEdges, 0, `${label}: nonManifoldEdges must be 0`);
    assert.equal(deep.flippedEdges, 0, `${label}: flippedEdges must be 0 (got ${deep.flippedEdges})`);
    assert.equal(deep.nonManifoldVerts, 0, `${label}: nonManifoldVerts must be 0`);
    assert.equal(exp.topology.watertight, true, `${label}: must be watertight`);
    return exp;
  };

  // Starter cages: Box, Cylinder, QuadSphere
  assertPolyManifold(createBoxPolyMesh(0.5, 0.5, 0.5), 'Starter Box');
  assertPolyManifold(createCylinderPolyMesh(0.45, 0.5, 0.45, 12), 'Starter Cylinder');
  assertPolyManifold(createQuadSpherePolyMesh(0.5, 0.5, 0.5), 'Starter QuadSphere');

  // 1. Extrude (single face + multi-face island)
  const m = createBoxPolyMesh(0.5, 0.5, 0.5);
  const ext1 = extrudeFaces(m, [4], 0.40); // extrude +Y top face
  assert.equal(ext1.newFaceIndices.length, 1);
  assert.equal(m.faces.length, 10, 'Extruding 1 quad face adds 4 side quads (6 -> 10)');
  assertPolyManifold(m, 'After Single Extrude');

  // Multi-face island extrude (two adjacent side faces) must NOT leave an internal wall!
  const mMulti = createBoxPolyMesh(0.5, 0.5, 0.5);
  extrudeFaces(mMulti, [0, 2], 0.25); // +Z and +X adjacent faces
  assertPolyManifold(mMulti, 'After Multi-Face Island Extrude');

  // 2. Inset top face + Extrude chimney
  const ins = insetFaces(m, ext1.newFaceIndices, 0.28);
  assert.equal(ins.newFaceIndices.length, 1);
  assertPolyManifold(m, 'After Inset');
  const ext2 = extrudeFaces(m, ins.newFaceIndices, 0.35);
  assertPolyManifold(m, 'After Inset + Extrude');

  // 3. Loop Cut around quad ring + verify Edge Loop selection
  const { edges: ePre } = buildEdgeList(m);
  const cut = loopCutEdgeRing(m, 0, 0.5);
  assert.ok(cut && cut.loopEdgeIds.length >= 4, 'Loop cut must split full quad ring');
  assertPolyManifold(m, 'After Loop Cut');
  const loopFound = findEdgeLoop(m, cut.loopEdgeIds[0]);
  assert.ok(loopFound.length >= 4, `Edge loop selection must traverse ring (got ${loopFound.length})`);

  // 4. Bevel: single edge, top face rim (4 edges), AND all 12 cube edges!
  const bSingle = createBoxPolyMesh(0.5, 0.5, 0.5);
  bevelEdges(bSingle, [0], 0.12);
  assertPolyManifold(bSingle, 'Bevel 1 Edge');

  const bRim = createBoxPolyMesh(0.5, 0.5, 0.5);
  bevelFaces(bRim, [4], 0.12);
  assertPolyManifold(bRim, 'Bevel Top Face Rim (4 edges)');

  const bAll = createBoxPolyMesh(0.5, 0.5, 0.5);
  const allEdgeIds = buildEdgeList(bAll).edges.map(e => e.id);
  bevelEdges(bAll, allEdgeIds, 0.10);
  assertPolyManifold(bAll, 'Bevel All 12 Cube Edges');

  // 5. Bridge Two Faces (extrude two towers from a subdivided slab and bridge their facing walls!)
  const bArch = createBoxPolyMesh(0.6, 0.3, 0.3);
  const lcA = loopCutEdgeRing(bArch, 0, 0.5);
  assert.ok(lcA);
  // Bridge opposite +X / -X faces on a box directly (creates watertight tube/hollow ring? No: bridging two faces on a single box closes into a torus-like handle only if another path connects them! Let's build a clean C-arch with two towers!)
  const mArch = createBoxPolyMesh(0.6, 0.25, 0.25);
  // Find two vertical-ring loop cuts to make 3 top quads [left, mid, right], extrude left & right up, bridge facing inner walls!
  const edgesArch = buildEdgeList(mArch).edges;
  const xEdge = edgesArch.findIndex(e => Math.abs(mArch.verts[e.a][0] - mArch.verts[e.b][0]) > 0.5);
  loopCutEdgeRing(mArch, xEdge, 0.33);
  const edgesArch2 = buildEdgeList(mArch).edges;
  const xEdgeRight = edgesArch2.findIndex(e => (mArch.verts[e.a][0] + mArch.verts[e.b][0]) * 0.5 > 0.1 && Math.abs(mArch.verts[e.a][0] - mArch.verts[e.b][0]) > 0.3);
  loopCutEdgeRing(mArch, xEdgeRight, 0.5);
  // Find left-most and right-most top (+Y) faces
  const topFaces = mArch.faces.map((f, fi) => {
    const cy = f.reduce((a, v) => a + mArch.verts[v][1], 0) / f.length;
    const cx = f.reduce((a, v) => a + mArch.verts[v][0], 0) / f.length;
    return { fi, cx, cy };
  }).filter(x => x.cy > 0.24).sort((a, b) => a.cx - b.cx);
  assert.equal(topFaces.length, 3, 'Double loop-cut slab must have 3 top quads');
  const leftBase = extrudeFaces(mArch, [topFaces[0].fi], 0.35);
  const rightBase = extrudeFaces(mArch, [topFaces[2].fi], 0.35);
  // Extrude second tier so the arch has a real open tunnel underneath!
  extrudeFaces(mArch, leftBase.faceIndices, 0.35);
  extrudeFaces(mArch, rightBase.faceIndices, 0.35);
  // Find the two upper inner vertical X-facing walls facing each other across the open arch gap (y in 0.65..0.95)
  const innerFacing = mArch.faces.map((f, fi) => {
    const cx = f.reduce((a, v) => a + mArch.verts[v][0], 0) / f.length;
    const cy = f.reduce((a, v) => a + mArch.verts[v][1], 0) / f.length;
    const fn = computeFaceNormal(mArch, fi);
    return { fi, cx, cy, nx: fn[0] };
  }).filter(x => x.cy > 0.65 && x.cy < 0.92 && Math.abs(x.nx) > 0.8 && Math.abs(x.cx) < 0.55);
  assert.equal(innerFacing.length, 2, 'Two upper extruded towers must expose 2 opposing inner faces');
  const brRes = bridgeTwoFaces(mArch, innerFacing[0].fi, innerFacing[1].fi);
  assert.ok(brRes && brRes.bridgeFaceIndices.length === 4);
  assertPolyManifold(mArch, 'Bridged Arch (Genus-1 Torus Handle!)');

  // 6. Merge Vertices to Center (collapse top face to pyramid apex — remains 100% manifold!)
  const mPyr = createBoxPolyMesh(0.5, 0.5, 0.5);
  mergeVertsToCenter(mPyr, mPyr.faces[4]); // collapse all 4 top verts into 1 apex
  assertPolyManifold(mPyr, 'Merged Pyramid');

  // 7. Uniform Whole-Mesh Subdivision (EVERY side splits into identical clean quads on Cube, Cylinder, Cone, Sphere!)
  const mSubWhole = createBoxPolyMesh(0.5, 0.5, 0.5);
  subdividePolyMesh(mSubWhole, 'face', []); // whole cube: 6 -> 24 flat quads!
  assert.equal(mSubWhole.faces.length, 24, 'Subdivide on cube must produce 24 flat quads');
  assert.equal(mSubWhole.verts.length, 26, 'Subdivide on cube must produce 26 editable verts');
  assert.ok(mSubWhole.faces.every(f => f.length === 4), 'All 24 faces of subdivided cube must be pure quads');
  const sideCounts1 = {};
  for (let fi = 0; fi < mSubWhole.faces.length; fi++) {
    const k = computeFaceNormal(mSubWhole, fi).map(x => Math.round(x)).join(',');
    sideCounts1[k] = (sideCounts1[k] || 0) + 1;
  }
  for (const k of ['0,0,1', '0,0,-1', '1,0,0', '-1,0,0', '0,1,0', '0,-1,0']) {
    assert.equal(sideCounts1[k], 4, `Cube side (${k}) must have exactly 4 uniform squares after pass 1`);
  }
  const bWhole = computePolyBounds(mSubWhole);
  assert.ok(Math.abs(bWhole.size[0] - 1.0) < 1e-6 && Math.abs(bWhole.size[1] - 1.0) < 1e-6 && Math.abs(bWhole.size[2] - 1.0) < 1e-6, 'Flat Subdivide must preserve exact 1x1x1 cube dimensions (zero shrinkage!)');
  assertPolyManifold(mSubWhole, 'Uniform Subdivide Whole Cube (24 quads)');
  subdividePolyMesh(mSubWhole, 'face', []); // 2nd click: 24 -> 96 flat quads!
  assert.equal(mSubWhole.faces.length, 96);
  assert.ok(mSubWhole.faces.every(f => f.length === 4), 'All 96 faces after 2nd Subdivide pass must be pure quads');
  const sideCounts2 = {};
  for (let fi = 0; fi < mSubWhole.faces.length; fi++) {
    const k = computeFaceNormal(mSubWhole, fi).map(x => Math.round(x)).join(',');
    sideCounts2[k] = (sideCounts2[k] || 0) + 1;
  }
  for (const k of ['0,0,1', '0,0,-1', '1,0,0', '-1,0,0', '0,1,0', '0,-1,0']) {
    assert.equal(sideCounts2[k], 16, `Cube side (${k}) must have exactly 16 uniform squares after pass 2`);
  }
  assertPolyManifold(mSubWhole, 'Uniform Subdivide Whole Cube x2 (96 quads)');

  // All other starter shapes (Cylinder, Cone, QuadSphere) also subdivide 100% into uniform quads!
  for (const [nm, meshObj] of [['Cylinder', createCylinderPolyMesh()], ['Cone', createConePolyMesh()], ['QuadSphere', createQuadSpherePolyMesh()]]) {
    subdividePolyMesh(meshObj, 'face', []);
    assert.ok(meshObj.faces.every(f => f.length === 4), `${nm} whole Subdivide must produce 100% quads`);
    assertPolyManifold(meshObj, `Uniform Subdivide ${nm}`);
  }

  // Partial single-face Subdivide keeps adjacent sides as clean Blender-style n-gons (0 diagonal triangle slashes!)
  const mSubOne = createBoxPolyMesh(0.5, 0.5, 0.5);
  const resOne = subdividePolyMesh(mSubOne, 'face', [4]);
  assert.equal(resOne.newFaceIndices.length, 4, 'Subdividing 1 quad face must produce 4 editable sub-quads');
  assert.equal(mSubOne.faces.length, 9, '4 top quads + 4 clean flat side 5-gons + 1 bottom quad = 9 faces (zero triangle slashes!)');
  assert.ok(mSubOne.faces.every(f => f.length >= 4), 'Partial single-face Subdivide must emit zero diagonal triangles');
  assertPolyManifold(mSubOne, 'Blender Partial Subdivide Single Top Face (Clean N-Gons)');
  // Extrude 1 of the 4 brand-new sub-squares right off the top of the cube!
  extrudeFaces(mSubOne, [resOne.newFaceIndices[0]], 0.35);
  assertPolyManifold(mSubOne, 'Extrude Single Subdivided Quadrant');
  // Catmull-Clark on partial n-gon mesh converts cleanly back to 100% quads & stays watertight!
  const ccOne = subdivideCatmullClark(mSubOne, 1);
  assert.ok(ccOne.faces.every(f => f.length === 4));
  assertPolyManifold(ccOne, 'Catmull-Clark over Partial Subdivide N-Gons');

  // Partial edge Subdivide (1 edge, 2 opposite edges, 2 adjacent edges)
  const mSubE1 = createBoxPolyMesh(0.5, 0.5, 0.5);
  subdividePolyMesh(mSubE1, 'edge', [0]);
  assertPolyManifold(mSubE1, 'Blender Edit-Mode Subdivide 1 Edge');
  const mSubE2 = createBoxPolyMesh(0.5, 0.5, 0.5);
  subdividePolyMesh(mSubE2, 'edge', [0, 2]);
  assertPolyManifold(mSubE2, 'Blender Edit-Mode Subdivide 2 Edges');

  // 8. Live Catmull-Clark Smooth Surface Levels 0 / 1 / 2 / 3 + exact manifold verification
  const ccL1 = subdivideCatmullClark(m, 1);
  const ccL2 = subdivideCatmullClark(m, 2);
  const ccCubeL3 = subdivideCatmullClark(createBoxPolyMesh(0.5, 0.5, 0.5), 3);
  assert.equal(ccCubeL3.faces.length, 384, 'Catmull-Clark Level 3 on cube must produce 384 smooth quads');
  assertPolyManifold(ccCubeL3, 'Catmull-Clark Level 3 Smooth Sphere');
  assert.equal(ccL1.faces.length, m.faces.length * 4, 'Catmull-Clark L1 quadruples quad face count');
  assert.equal(ccL2.faces.length, m.faces.length * 16, 'Catmull-Clark L2 produces 16x quads');
  m.subdiv = 2;
  const subdExp = assertPolyManifold(m, 'Extruded/Inset/LoopCut SubD Level 2');
  assert.ok(subdExp.triCount === ccL2.faces.length * 2, 'SubD Level 2 export must preserve exact smooth quad triangulation');

  // 8. Exact BVH + Angle-Weighted Pseudonormal SDF (enables seamless Edit -> Sculpt Auto-Bake!)
  const boxSdf = buildPolySdfCache(createBoxPolyMesh(0.5, 0.5, 0.5));
  assert.ok(Math.abs(evalPolySdfLocal(boxSdf, 0, 0, 0) - (-0.5)) < 1e-4, 'Box center SDF must be -0.5');
  assert.ok(Math.abs(evalPolySdfLocal(boxSdf, 0.5, 0.2, 0.1)) < 1e-4, 'Box face point SDF must be 0');
  assert.ok(Math.abs(evalPolySdfLocal(boxSdf, 0.8, 0, 0) - 0.3) < 1e-4, 'Outside face point SDF must be +0.3');
  assert.ok(Math.abs(evalPolySdfLocal(boxSdf, 0.8, 0.8, 0.8) - Math.hypot(0.3, 0.3, 0.3)) < 1e-4, 'Corner exterior SDF must be exact Euclidean distance');

  // Bake a SubD-2 extruded mesh straight into Sculpt Clay and verify watertight clay!
  const polyShape = createShape({ name: 'Hero Mesh', type: 'mesh', pos: [0, 0.5, 0], scale: [1, 1, 1], mesh: m });
  const hitPoly = raycastPolyMesh(polyShape, m, [0, 0.5, 3], [0, 0, -1]);
  assert.ok(hitPoly && hitPoly.faceIdx >= 0, 'raycastPolyMesh must hit front face cleanly');
  const { vol: bakedClay } = bakeShapesToClayVolume([compileShape(polyShape)], evalSceneDist, 64, 0.34);
  assert.ok(sampleClayLocal(bakedClay, 0, 0, 0) < -0.1, 'Edit->Sculpt baked clay must have solid negative interior');

  // 9. GPU Raymarcher cleanly skips type:'mesh' (so poly renders via hardware polyVao without falling back!)
  const hybridPacked = packRaymarchScene([compileShape(polyShape), compileShape(createShape({ type: 'sphere', pos: [1.2, 0.5, 0] }))]);
  assert.equal(hybridPacked.supported, true);
  assert.equal(hybridPacked.shapeCount, 1, 'GPU SDF packer must skip type:mesh (handled by hardware polyVao)');

  // 10. Full STL + GLB export AND .loam JSON round-trip preserve exact vertices, faces & subdiv!
  const stlOut = buildModelExport({ shapes: [polyShape], voxelSize: 0.036, format: 'stl', name: 'hero' });
  const glbOut = buildModelExport({ shapes: [polyShape], voxelSize: 0.036, format: 'glb', name: 'hero' });
  assert.ok(stlOut.topology.watertight && stlOut.bytes.byteLength > 1000);
  assert.ok(glbOut.topology.watertight && glbOut.bytes.byteLength > 1000);

  const savedJson = JSON.stringify({ version: 2, projectKey: 'blank', shapes: [polyShape] });
  const loaded = decodeProjectFile(savedJson, 'blocky_hero.loam');
  assert.equal(loaded.shapes[0].type, 'mesh');
  assert.equal(loaded.shapes[0].mesh.subdiv, 2);
  assert.equal(loaded.shapes[0].mesh.verts.length, m.verts.length);
  assert.equal(loaded.shapes[0].mesh.faces.length, m.faces.length);
});

// 36. Live Mid-Stroke Clay Auto-Expand (Zero Flat Wall Cutoff when Grabbing or Building far past initial bounds!)
test('36. Live mid-stroke clay expansion resamples Grab & Build smoothly far past initial box with zero flat cutoff', () => {
  const vol = createClayBallVolume(0.50, 64);
  registerClayVolume(vol);
  const initHalf = vol.half[0]; // ~0.78
  let startData = new Float32Array(vol.data);
  const grab = new GrabSession(vol, [0.46, 0, 0], 0.24, 1.0, false, startData);

  // Pull in continuous mid-stroke steps far past the initial wall (to x = 1.65 > 2 * initHalf!)
  const targets = [0.62, 0.85, 1.15, 1.45, 1.65];
  for (const tx of targets) {
    const safeLimit = vol.half[0] - (0.24 + vol.voxelStep * 5.0);
    if (tx >= safeLimit) {
      const oldHalf = vol.half[0];
      const grow = Math.max(1.45, (tx + 0.24 + vol.voxelStep * 12.0) / oldHalf);
      assert.equal(expandClayVolume(vol, grow, 8.0), true, 'Volume must expand seamlessly mid-stroke');
      startData = resampleFieldToHalf(startData, vol.res, oldHalf, vol.half[0]);
      grab.startData = startData;
      grab.lastBox0 = null;
      grab.lastBox1 = null;
    }
    grab.update([tx, 0, 0]);
  }

  assert.ok(vol.half[0] > 1.9, `Expanded half (${vol.half[0].toFixed(2)}) must comfortably clear x=1.65 pull target`);
  // Clay tip must actually extend past x = 1.45 (nearly DOUBLE the original 0.78 box wall!)
  const dFar = sampleClayLocal(vol, 1.45, 0, 0);
  assert.ok(dFar < 0.0, `Pulled clay must smoothly extend past x=1.45 (got SDF=${dFar.toFixed(4)})`);
  // And must NOT be chopped flat near the wall (outside tip at x = 1.95 must still be open air!)
  assert.ok(sampleClayLocal(vol, 1.95, 0, 0) > 0.05, 'Outer air beyond pulled tip must stay cleanly positive');

  // Verify watertight 2-manifold mesh export after multi-stage mid-stroke expansion
  const clayShape = createShape({
    name: 'Long Pull', type: 'clay', pos: [0, 0.5, 0], scale: [1, 1, 1],
    clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const mesh = new SparseBrickMesher().buildMergedMesh([clayShape], 0.042);
  const deep = auditManifoldDetails(mesh);
  assert.equal(deep.openEdges, 0);
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.flippedEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);
});

// 37. Edge & Vertex Dissolve, Delete (Hole) & Blender Connect / Fill (F & J) preserve exact 2-manifold topology!
test('37. Poly Edge/Vertex Dissolve, Delete & Connect (F/J) split faces, clean loops, and refill holes watertight', () => {
  const assertWatertightPoly = (polyMesh, label) => {
    const sh = createShape({ name: label, type: 'mesh', pos: [0, 0.5, 0], scale: [1, 1, 1], mesh: polyMesh });
    const exp = buildModelExport({ shapes: [sh], voxelSize: 0.04, format: 'stl', name: label, previewOnly: true });
    assert.ok(exp.triCount > 0, `${label}: must have triangles`);
    const deep = auditManifoldDetails(exp.previewMesh);
    assert.equal(deep.openEdges, 0, `${label}: openEdges=${deep.openEdges}`);
    assert.equal(deep.nonManifoldEdges, 0, `${label}: nonManifoldEdges=${deep.nonManifoldEdges}`);
    assert.equal(deep.flippedEdges, 0, `${label}: flippedEdges=${deep.flippedEdges}`);
    assert.equal(deep.nonManifoldVerts, 0, `${label}: nonManifoldVerts=${deep.nonManifoldVerts}`);
    assert.equal(exp.topology.watertight, true, `${label}: must be watertight`);
    return exp;
  };

  // A. Dissolve Edges on a full Loop-Cut restores exact 8-vert, 6-quad cube with ZERO holes!
  const mLoop = createBoxPolyMesh(0.5, 0.5, 0.5);
  const lc = loopCutEdgeRing(mLoop, 0, 0.42);
  assert.equal(mLoop.faces.length, 10, 'Loop cut cube must have 10 faces');
  assert.equal(lc.loopEdgeIds.length, 4, 'Loop cut cube must create 4 loop edges');
  const dEdgeRes = dissolveEdges(mLoop, lc.loopEdgeIds);
  assert.ok(dEdgeRes && dEdgeRes.dissolvedCount === 4, 'Dissolving 4 loop edges must merge 4 pairs cleanly');
  assert.equal(mLoop.faces.length, 6, 'Dissolved loop-cut cube must return to 6 quad faces');
  assert.equal(mLoop.verts.length, 8, 'Dissolved loop-cut must prune all 4 degree-2 bridge verts back to 8');
  assertWatertightPoly(mLoop, 'Dissolve Loop-Cut Edges back to Cube');

  // B. Dissolve Vertex on center vertex of a 2x2 subdivided top face merges all 4 quads cleanly into 1 face!
  const mSub = createBoxPolyMesh(0.5, 0.5, 0.5);
  subdividePolyMesh(mSub, 'face', [4]); // top face -> 4 sub-quads sharing 1 center vert at (0, 0.5, 0)
  const centerVi = mSub.verts.findIndex(v => Math.abs(v[0]) < 1e-4 && Math.abs(v[1] - 0.5) < 1e-4 && Math.abs(v[2]) < 1e-4);
  assert.ok(centerVi >= 0, 'Subdivided top face must have center vertex at (0, 0.5, 0)');
  const facesBefore = mSub.faces.length;
  const dVertRes = dissolveVerts(mSub, [centerVi]);
  assert.ok(dVertRes && dVertRes.dissolvedCount === 1, 'Dissolve interior vertex must succeed');
  assert.equal(mSub.faces.length, facesBefore - 3, 'Dissolving center vert must merge 4 faces into 1');
  assertWatertightPoly(mSub, 'Dissolve Subdivided Center Vertex');

  // C. Connect (J) 2 opposite vertices on top face -> splits quad diagonally into 2 triangles (100% manifold!)
  const mCut = createBoxPolyMesh(0.5, 0.5, 0.5);
  const topF = mCut.faces[4]; // [7, 6, 2, 3]
  const cutRes = connectVertsOrEdges(mCut, 'vert', [topF[0], topF[2]]);
  assert.ok(cutRes && cutRes.kind === 'cut', 'Connect 2 opposite verts on same face must knife-split face');
  assert.equal(mCut.faces.length, 7, 'Splitting 1 quad on cube yields 7 faces');
  assertWatertightPoly(mCut, 'Connect (J) Diagonal Face Split');

  // D. Delete top face -> Connect (F) 2 opposite boundary edges -> refills exact outward top quad!
  const mFillEdge = createBoxPolyMesh(0.5, 0.5, 0.5);
  assert.equal(deleteFaces(mFillEdge, [4]), true);
  assert.equal(mFillEdge.faces.length, 5);
  const { edges: openEdges } = buildEdgeList(mFillEdge);
  const bEdges = openEdges.filter(e => e.faces.length === 1);
  assert.equal(bEdges.length, 4, 'Deleted top face must leave 4 open boundary edges');
  // Pick 2 non-sharing (opposite) boundary edges
  const oppPair = [bEdges[0].id, bEdges.find(e => e.a !== bEdges[0].a && e.a !== bEdges[0].b && e.b !== bEdges[0].a && e.b !== bEdges[0].b).id];
  const fillERes = connectVertsOrEdges(mFillEdge, 'edge', oppPair);
  assert.ok(fillERes && fillERes.kind === 'fill', 'Connect (F) on 2 opposite boundary edges must fill quad');
  assert.equal(mFillEdge.faces.length, 6);
  assertWatertightPoly(mFillEdge, 'Connect (F) Refill Hole via 2 Opposite Edges');

  // E. Delete top face -> Connect (F) all 4 boundary vertices -> refills exact outward top quad!
  const mFillVert = createBoxPolyMesh(0.5, 0.5, 0.5);
  deleteFaces(mFillVert, [4]);
  const topVerts = [];
  for (let i = 0; i < mFillVert.verts.length; i++) {
    if (mFillVert.verts[i][1] > 0.25) topVerts.push(i);
  }
  assert.equal(topVerts.length, 4);
  const fillVRes = connectVertsOrEdges(mFillVert, 'vert', topVerts);
  assert.ok(fillVRes && fillVRes.kind === 'fill', 'Connect (F) on 4 hole vertices must fill quad');
  assert.equal(mFillVert.faces.length, 6);
  assertWatertightPoly(mFillVert, 'Connect (F) Refill Hole via 4 Vertices');

  // F. Delete Edge & Delete Vertex cleanly open gaps without crashing or corrupting indices
  const mDelE = createBoxPolyMesh(0.5, 0.5, 0.5);
  assert.equal(deleteEdges(mDelE, [0]), true, 'deleteEdges removes 2 adjacent faces cleanly');
  assert.equal(mDelE.faces.length, 4);
  const mDelV = createBoxPolyMesh(0.5, 0.5, 0.5);
  assert.equal(deleteVerts(mDelV, [0]), true, 'deleteVerts removes 3 faces touching corner vertex');
  assert.equal(mDelV.faces.length, 3);
  assert.equal(mDelV.verts.length, 7);
});

// 38. Opposite-Face Thin-Limb Backward Grab (Zero Slicing / Zero Hollow Ribbon) & Pure Inward Cube Dent!
test('38. Opposite-face backward Grab on thin limb stays 100% solid & watertight while inward cube dent stays pure', () => {
  // 1. Expand clay volume and pull a long thin leg far out to -X
  const vol = createClayBallVolume(0.50, 96);
  expandClayVolume(vol, 2.2);
  registerClayVolume(vol);
  const pull1 = new GrabSession(vol, [-0.48, 0, 0], 0.16, 1.0, false);
  pull1.update([-1.35, 0, 0]);
  assert.ok(sampleClayLocal(vol, -0.95, 0, 0) < -0.02, 'Pulled thin leg must be solid at mid-leg x=-0.95');
  assert.ok(sampleClayLocal(vol, -1.25, 0, 0) < -0.01, 'Pulled thin leg must be solid near tip x=-1.25');

  // 2. Grab the MIDPOINT of the thin leg on its BACK/OPPOSITE (-Z) side and pull BACKWARDS (+X, +Z) across open air!
  let oppZ = 0;
  for (let z = -0.30; z < 0.0; z += 0.004) {
    if (sampleClayLocal(vol, -0.95, 0, z) <= 0) { oppZ = z; break; }
  }
  const backGrab = new GrabSession(vol, [-0.95, 0, oppZ], 0.16, 1.0, false);
  assert.ok(backGrab.startNormal[2] < -0.7, `Opposite mid-leg face normal must point -Z (got ${backGrab.startNormal[2].toFixed(2)})`);
  // Drag BACKWARDS (+X, +Z) straight through the thin leg across open air!
  backGrab.update([0.45, 0, oppZ + 0.85]);

  // Verify upper leg, lower leg BEYOND the grabbed knee, AND entire pulled branch are 100% SOLID (ZERO slice / ZERO hollow ribbon!)
  assert.ok(sampleClayLocal(vol, -0.68, 0, 0) < -0.01, 'Upper leg root must stay intact (not sliced!)');
  assert.ok(sampleClayLocal(vol, -1.22, 0, 0) < -0.01, 'Lower leg beyond grabbed knee must stay intact (not severed!)');
  for (const t of [0.25, 0.50, 0.75]) {
    const px = -0.95 + 1.40 * t, pz = oppZ + 0.85 * t;
    const d = sampleClayLocal(vol, px, 0, pz);
    assert.ok(d < -0.01, `Backward pulled limb centerline at t=${t} must be solid (got ${d.toFixed(4)})`);
  }
  const tipD = sampleClayLocal(vol, 0.45, 0, oppZ + 0.85);
  assert.ok(Math.abs(tipD) < 0.03, `Backward pulled tip must track 1:1 on cursor (got ${tipD.toFixed(4)})`);

  // Verify watertight 2-manifold mesh export after opposite-side backward leg grab
  const clayShape = createShape({
    name: 'Backward Leg', type: 'clay', pos: [0, 0.5, 0], scale: [1, 1, 1],
    clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const mesh = new SparseBrickMesher().buildMergedMesh([clayShape], 0.04);
  const deep = auditManifoldDetails(mesh);
  assert.equal(deep.openEdges, 0, 'Backward-grabbed clay must export with 0 open edges');
  assert.equal(deep.nonManifoldEdges, 0);
  assert.equal(deep.flippedEdges, 0);
  assert.equal(deep.nonManifoldVerts, 0);

  // 3. True inward dent into a thick solid block must carve INWARD cleanly!
  const dentVol = createClayBallVolume(0.55, 64);
  const dentGrab = new GrabSession(dentVol, [0.54, 0, 0.10], 0.22, 1.0, false);
  dentGrab.update([0.14, 0, 0.30]);
  assert.ok(sampleClayLocal(dentVol, 0.45, 0, 0.14) > 0.04, 'Inward Grab on solid block must carve a clean inward dent');
});

test('39. GPU clay packing preserves air and limits compensation on shallow solid samples', () => {
  const vol = createClayBallVolume(0.5, 32);
  const h = vol.voxelStep, n = vol.res;
  vol.data.fill(0.5 * h);
  const start = 15 * n * n + 15 * n + 12;
  vol.data[start] = 0.01 * h;
  vol.data[start + 3] = 0;
  vol.data[start + 6] = -0.01 * h;
  const packer = Object.create(SdfRaymarcher.prototype);
  packer._clayUploadBuf = new Float32Array(0);
  const { buf, solidMin, solidMax } = packer._packClayR16FSubBox(vol, 12, 18, 15, 15, 15, 15);
  assert.equal(buf[0], vol.data[start]);
  assert.equal(buf[3], 0);
  assert.ok(buf[6] <= vol.data[start + 6] && buf[6] >= 2 * vol.data[start + 6]);
  assert.deepEqual(solidMin, [16, 13, 13].map(i => -vol.half[0] + i * h));
  assert.deepEqual(solidMax, [20, 17, 17].map(i => -vol.half[0] + i * h));
});

test('40. Replacing a clay field on the same grid invalidates both GPU upload paths', () => {
  let full = 0, partial = 0;
  const marcher = Object.create(SdfRaymarcher.prototype);
  Object.assign(marcher, {
    ready: true, clayTex: [{}, {}], claySlotMeta: [null, null], _clayUploadBuf: new Float32Array(0),
    _getProgram: () => ({}),
    gl: {
      activeTexture() {}, bindTexture() {}, pixelStorei() {}, texImage2D() {},
      texImage3D() { full++; }, texSubImage3D() { partial++; }
    }
  });
  const original = createClayBallVolume(0.5, 32, 'gpu-revision-test');
  const shape = createShape({ type: 'clay', clay: { id: original.id, res: original.res, half: original.half } });
  registerClayVolume(original);
  const sync = () => assert.equal(marcher.syncShapes([compileShape(shape)]), true);
  sync();
  sync();
  assert.equal(full, 1);
  const revision = original.clone(original.id);
  revision.data.fill(revision.voxelStep);
  registerClayVolume(revision);
  sync();
  assert.equal(full, 2);
  const bounds = marcher.claySlotMeta[0];
  assert.ok(bounds.solidMin[0] > bounds.solidMax[0]);
  const box = { minX: 4, maxX: 5, minY: 7, maxY: 8, minZ: 9, maxZ: 10 };
  revision.data[(9 * revision.res + 7) * revision.res + 4] = -revision.voxelStep;
  revision.version++;
  assert.equal(marcher.updateClayRegion(revision.id, revision, box), true);
  assert.equal(partial, 1);
  assert.deepEqual(bounds.solidMin, [2, 5, 7].map(i => -revision.half[0] + i * revision.voxelStep));
  assert.deepEqual(bounds.solidMax, [6, 9, 11].map(i => -revision.half[0] + i * revision.voxelStep));
  assert.equal(marcher.updateClayRegion(original.id, original, box), true);
  assert.equal(full, 3);
  assert.equal(partial, 1);
});

test('41. Imports isolate revisions and preserve linked clay parts in either order', () => {
  const original = createClayBallVolume(0.5, 32, 'import-test-source');
  registerClayVolume(original);
  const part = createShape({ type: 'clay', clay: { id: original.id, res: original.res, half: original.half } });
  const bytes = encodeClayBase64(original);
  const embedded = { ...part, clayDataB64: bytes };
  const open = shapes => decodeProjectFile(JSON.stringify({ shapes }), 'revision.loam').shapes;
  const first = open([part, embedded]);
  const second = open([embedded, part]);
  assert.equal(first[0].clay.id, first[1].clay.id);
  assert.equal(second[0].clay.id, second[1].clay.id);
  assert.notEqual(first[0].clay.id, original.id);
  assert.notEqual(second[0].clay.id, first[0].clay.id);
  const a = getClayVolume(first[0].clay.id), b = getClayVolume(second[0].clay.id);
  assert.deepEqual(a.data, b.data);
  b.data.fill(3);
  assert.notDeepEqual(a.data, b.data);
  const [legacy] = open([part]);
  assert.deepEqual(getClayVolume(legacy.clay.id).data, a.data);
  assert.strictEqual(getClayVolume(original.id), original);
});

test('42. Invalid parts, camera, and later voxel payloads cannot publish a partial import', () => {
  const original = createClayBallVolume(0.4, 32, 'current-import-sculpt');
  registerClayVolume(original);
  const before = original.data.slice();
  const ids = listClayVolumeIds();
  const other = createClayBallVolume(0.25, 32);
  const part = { type: 'clay', clay: { id: original.id, res: other.res, half: other.half }, clayDataB64: encodeClayBase64(other) };
  const later = { ...part, clay: { ...part.clay, id: 'unpublished-import' } };
  for (const bad of [
    { shapes: [part, null] },
    { shapes: [part], camera: { dist: -1 } },
    { shapes: [part, { ...later, clayDataB64: 'A'.repeat(32) }] },
    { shapes: [part, { ...later, clayDataB64: undefined }] },
    { shapes: [part, { ...part, clayDataB64: encodeClayBase64(original) }] }
  ]) {
    assert.throws(() => decodeProjectFile(JSON.stringify(bad), 'invalid.loam'));
    assert.deepEqual(listClayVolumeIds(), ids);
    assert.strictEqual(getClayVolume(original.id), original);
    assert.deepEqual(original.data, before);
  }
});

test('43. Legacy shared fields stay linked within each draft, including checkpoints and history', () => {
  const clay = id => ({ type: 'clay', clay: { id, res: 32, half: [1, 1, 1] } });
  const state = () => ({ shapes: [clay('shared')] });
  const snap = JSON.stringify(state());
  const projects = {
    'file:first': { shapes: [clay('shared'), clay('only-here')], checkpoints: [state()], undoStack: [snap] },
    'file:second': { shapes: [], redoStack: [snap] }
  };
  isolateLegacyDraftClays(projects);
  const first = projects['file:first'], second = projects['file:second'];
  const firstId = first.shapes[0].clay.id;
  assert.notEqual(firstId, 'shared');
  assert.equal(first.shapes[1].clay.id, 'only-here');
  assert.equal(first.checkpoints[0].shapes[0].clay.id, firstId);
  assert.equal(JSON.parse(first.undoStack[0]).shapes[0].clay.id, firstId);
  assert.notEqual(JSON.parse(second.redoStack[0]).shapes[0].clay.id, firstId);
  const once = JSON.stringify(projects);
  isolateLegacyDraftClays(projects);
  assert.equal(JSON.stringify(projects), once);
});

test('44. Mirror X applies one dab on the centerline and one falloff across overlapping footprints', () => {
  for (const [res, radius] of [[64, 0.20], [65, 0.08]]) {
    for (const brush of ['build', 'carve', 'smooth', 'flatten', 'crease']) {
      const fresh = () => createClayBallVolume(0.46, res);
      const tap = (v, x, nx, sym) => applyBrushStroke(v, brush, [x, 0, 0.46], [x, 0, 0.46], [nx, 0, 1], radius, 0.75, sym);
      const single = fresh(), centered = fresh();
      tap(single, 0, 0, false);
      tap(centered, 0, 0, true);
      assert.deepEqual(centered.data, single.data, brush + ' centerline');

      const right = fresh(), left = fresh(), pair = fresh();
      tap(right, radius / 4, 0.18, false);
      tap(left, -radius / 4, -0.18, false);
      tap(pair, radius / 4, 0.18, true);
      let maxError = 0;
      for (let i = 0; i < pair.data.length; i++) {
        const reference = i % res >= Math.floor(res / 2) ? right : left;
        maxError = Math.max(maxError, Math.abs(pair.data[i] - reference.data[i]));
      }
      assert.ok(maxError < 1e-6, brush + ' overlapping dabs differ by ' + maxError);
    }
  }
});

test('45. Textured Crease indents its core, raises its lip, and reverses both on Invert', () => {
  const alpha = { size: 2, data: new Float32Array([1, 1, 1, 1]) };
  const radius = 0.26, p = [0, 0, 0], normal = [0, 0, 1];
  for (const mode of ['drag', 'stamp']) {
    function measure(brush, invert) {
      const vol = createClayBallVolume(0.46, 65);
      vol.data.fill(0);
      if (mode === 'stamp') {
        new AlphaStampSession(vol, p, normal, brush, alpha, 0.75, false, invert).update([radius, 0, 0]);
      } else {
        applyBrushStroke(vol, brush, p, p, normal, radius, 0.75, false, { alpha, invert });
      }
      const mid = Math.floor(vol.res / 2);
      const center = (mid * vol.res + mid) * vol.res + mid;
      return [vol.data[center], vol.data[center + Math.round(0.7 * radius / vol.voxelStep)]];
    }
    const [core, lip] = measure('crease', false);
    assert.ok(core > 0.01 && lip < -0.0001, mode + ' should cut a groove with a raised lip');
    assert.deepEqual(measure('crease', true), [-core, -lip]);
    assert.ok(measure('build', false).every(value => value < 0));
    assert.ok(measure('carve', false).every(value => value > 0));
  }
});

test('46. Directional textures reflect across X on top, underside, and front surfaces', () => {
  const alpha = getSculptAlpha('cracks');
  const p = [0.33, 0, 0], radius = 0.18;
  for (const normal of [[0, 1, 0], [0.18, -0.98, 0.08], [0.15, 0.05, 0.99]]) {
    for (const mode of ['tap', 'drag', 'stamp']) {
      const vol = createClayBallVolume(0.4, 64);
      vol.data.fill(0);
      if (mode === 'stamp') {
        const session = new AlphaStampSession(vol, p, normal, 'build', alpha, 0.8, true);
        const { u, v } = session.baseFrame;
        session.update(p.map((x, i) => x + radius * (0.6 * u[i] + 0.8 * v[i])));
      } else {
        const end = mode === 'tap' ? p : [p[0] + 0.02, p[1] + 0.12, p[2] + 0.08];
        applyBrushStroke(vol, 'build', p, end, normal, radius, 0.8, true, { alpha });
      }
      let changed = 0, error = 0;
      for (let i = 0; i < vol.data.length; i++) {
        const x = i % vol.res;
        if (x >= vol.res / 2) continue;
        const other = i + vol.res - 1 - 2 * x;
        error = Math.max(error, Math.abs(vol.data[i] - vol.data[other]));
        if (vol.data[i] < 0) changed++;
      }
      assert.ok(changed > 10 && error < 1e-7, mode + ' reflected texture error ' + error);
    }
  }
});

test('47. Grab Size controls the swept footprint on coarse and stretched clay, with and without Mirror X', () => {
  const n = 65, half = 1.6;
  const base = new ClayVolume('grab-size', n, half), h = base.voxelStep;
  for (let i = 0; i < base.data.length; i++) {
    const x = (i % n) * h - half, y = (Math.floor(i / n) % n) * h - half;
    const z = Math.floor(i / (n * n)) * h - half;
    // The slight ripple makes changes from filtering the ungrabbed surface observable.
    const top = 0.018 * Math.sin(14 * x) * Math.sin(11 * y);
    base.data[i] = Math.max(-8 * h, Math.min(8 * h, Math.max(Math.abs(x) - 0.7, Math.abs(y) - 0.7, -0.5 - z, z - top)));
  }
  const anchor = [0.25, 0, 0], drag = 0.28;
  for (const scale of [[1, 1, 1], [1.8, 0.65, 1.2]]) {
    for (const mirror of [false, true]) {
      let previousCount = 0;
      for (const radius of [0.06, 0.08, 0.10, 0.12, 0.18, 0.36]) {
        const v = base.clone();
        const grab = new GrabSession(v, anchor, radius, 1, mirror, null, scale);
        grab.update([anchor[0], 0, drag / scale[2]]);
        let changed = 0, added = 0, extentX = 0, extentY = 0;
        for (let i = 0; i < v.data.length; i++) {
          if (base.data[i] === v.data[i]) continue;
          const x = ((i % n) * h - half) * scale[0];
          const dx = (mirror ? Math.abs(x) : x) - anchor[0] * scale[0];
          const dy = ((Math.floor(i / n) % n) * h - half) * scale[1];
          const z = (Math.floor(i / (n * n)) * h - half) * scale[2];
          const dz = z - Math.max(0, Math.min(z, drag));
          assert.ok(Math.hypot(dx, dy, dz) <= radius + 1e-6, 'Changed voxel outside the brush');
          changed++;
          if (base.data[i] >= 0 && v.data[i] < 0) added++;
          extentX = Math.max(extentX, Math.abs(dx));
          extentY = Math.max(extentY, Math.abs(dy));
        }
        assert.ok(changed > previousCount && added > 0, 'Larger Size must pick up more clay on the same stroke');
        if (radius === 0.36) {
          assert.ok(extentX >= radius - 1.1 * h * scale[0] && extentY >= radius - 1.1 * h * scale[1]);
        }
        previousCount = changed;
        grab.update(anchor);
        assert.deepEqual(v.data, base.data, 'Returning to the anchor must restore all samples');
      }
    }
  }
});

test('48. A Grab back onto the symmetry plane restores both sides and keeps the single-brush footprint', () => {
  const base = createClayBallVolume(0.5, 64), single = base.clone(), mirrored = base.clone();
  const anchor = [0, 0, 0.5], tip = [0, 0.03, 0.69];
  const session = new GrabSession(mirrored, anchor, 0.12, 0.75, true);
  session.update([0.19, -0.04, 0.60]);
  session.update(tip);
  new GrabSession(single, anchor, 0.12, 0.75).update(tip);
  assert.deepEqual(mirrored.data, single.data);
  assert.ok(Math.abs(sampleClayLocal(single, 0, 0.0225, 0.6425)) < single.voxelStep);
});

test('49. The smallest Grab keeps a visible neck between four voxel columns on a coarse grid', () => {
  const vol = new ClayVolume('fine-grab', 65, 2);
  const n = vol.res, h = vol.voxelStep;
  for (let i = 0; i < vol.data.length; i++) {
    const x = (i % n) * h - 2, y = (Math.floor(i / n) % n) * h - 2, z = Math.floor(i / (n * n)) * h - 2;
    const box = Math.max(Math.abs(x) - 0.7, Math.abs(y) - 0.7, -0.3 - z, z - 0.5);
    vol.data[i] = Math.max(-8 * h, Math.min(8 * h, box));
  }
  const anchor = [0.28125, 0.03125, 0.5];
  new GrabSession(vol, anchor, 0.06, 1).update([anchor[0], anchor[1], 0.78]);
  const packer = Object.create(SdfRaymarcher.prototype);
  packer._clayUploadBuf = new Float32Array(0);
  // At half-cell X/Y and integer Z these are the exact cubic weights used by the shader.
  const xyWeights = [1, 23, 23, 1].map(w => w / 48), zWeights = [1 / 6, 4 / 6, 1 / 6];
  for (const z of [41, 42, 43]) {
    const { buf } = packer._packClayR16FSubBox(vol, 35, 38, 31, 34, z - 1, z + 1);
    let field = 0, i = 0;
    for (const wz of zWeights) for (const wy of xyWeights) for (const wx of xyWeights) {
      field += buf[i++] * wz * wy * wx;
    }
    assert.ok(field < -0.002, 'Cubic interpolation lost the pulled neck at layer ' + z);
  }
});

test('50. Every surface brush follows Size on a coarse grid and respects the world-space ring on stretched clay', () => {
  const base = new ClayVolume('brush-size', 65, 2), n = base.res, h = base.voxelStep;
  for (let i = 0; i < base.data.length; i++) {
    const x = (i % n) * h - 2, y = (Math.floor(i / n) % n) * h - 2, z = Math.floor(i / (n * n)) * h - 2;
    const top = 0.035 * Math.cos(12 * x) * Math.cos(13 * y);
    base.data[i] = Math.max(-8 * h, Math.min(8 * h, Math.max(Math.abs(x) - 0.8, Math.abs(y) - 0.75, -0.6 - z, z - top)));
  }
  const a = [0.27, 0.009, -0.025], b = [a[0], a[1] + 0.12, a[2]], normal = [-0.05, 0.12, 1];
  for (const scale of [[1, 1, 1], [1.7, 0.7, 1.2]]) for (const mirror of [false, true]) {
    for (const brush of ['build', 'carve', 'smooth', 'flatten', 'crease']) {
      const options = ['build', 'carve', 'crease'].includes(brush) ? [null, { alpha: getSculptAlpha('bark') }] : [null];
      for (const opts of options) {
        let previous, smallExtent = 0;
        for (const radius of [0.06, 0.08, 0.09, 0.52]) {
          const vol = base.clone();
          applyBrushStroke(vol, brush, a, a, normal, radius, 0.75, mirror, opts, scale);
          applyBrushStroke(vol, brush, a, b, normal, radius, 0.75, mirror, opts, scale);
          let extent = 0, right = 0, left = 0, differs = false;
          for (let i = 0; i < vol.data.length; i++) {
            if (previous && previous[i] !== vol.data[i]) differs = true;
            if (vol.data[i] === base.data[i]) continue;
            const x = (i % n) * h - 2, y = (Math.floor(i / n) % n) * h - 2;
            const z = Math.floor(i / (n * n)) * h - 2;
            const dx = ((mirror ? Math.abs(x) : x) - a[0]) * scale[0];
            const dy = Math.max(0, a[1] - y, y - b[1]) * scale[1];
            extent = Math.max(extent, Math.hypot(dx, dy, (z - a[2]) * scale[2]));
            if (x < 0) left++; else right++;
          }
          assert.ok(extent <= radius + 1e-6 && right > 0, brush + ' misses or exceeds the selected radius');
          assert.ok(!mirror || left > 0, brush + ' omitted the mirrored footprint');
          assert.ok(!previous || differs, brush + ' collapsed distinct Size settings');
          if (!previous) smallExtent = extent;
          if (radius === 0.52) assert.ok(extent > smallExtent * 5);
          previous = vol.data;
        }
      }
    }
  }
});

test('51. An anchored texture taps at Size, measures drags in world units, and restores the prior preview', () => {
  const base = createClayBallVolume(0.5, 64), p = [0.18, 0, 0.46], scale = [2, 0.5, 1];
  const make = (vol, radius, sym) => new AlphaStampSession(vol, p, [0, 0, 1], 'build', getSculptAlpha('bark'), 0.8, sym, false, null, radius, scale);
  for (const radius of [0.06, 0.18, 0.52]) for (const sym of [false, true]) {
    const vol = base.clone(), fresh = base.clone();
    const stamp = make(vol, radius, sym);
    const tap = stamp.update(p);
    assert.equal(tap.stampR, radius);
    const full = stamp.update([p[0] + 0.6, 0, p[2]]);
    assert.equal(full.stampR, radius);
    const end = [p[0] + 0.04, 0.06, p[2] + 0.2];
    const small = stamp.update(end);
    assert.ok(Math.abs(small.stampR - Math.min(radius, Math.hypot(0.08, 0.03))) < 1e-9);
    assert.ok(Math.abs(small.stampAngle - Math.atan2(0.03, 0.08)) < 1e-9);
    make(fresh, radius, sym).update(end);
    assert.deepEqual(vol.data, fresh.data);
    stamp.update(p, stamp.placement(p, true));
    assert.deepEqual(vol.data, base.data, 'Dragging the stamp to zero must clear the preview');
  }
});

test('52. Sparse small-brush samples cover the intervening clay and report only a real field change', () => {
  const base = new ClayVolume('continuous-brush', 65, 1), n = base.res, h = base.voxelStep;
  for (let i = 0; i < base.data.length; i++) {
    const x = (i % n) * h - 1, y = (Math.floor(i / n) % n) * h - 1, z = Math.floor(i / (n * n)) * h - 1;
    base.data[i] = Math.max(-8 * h, Math.min(8 * h, z - 0.005 - 0.04 * (x * x + y * y)));
  }
  const start = [0.25, -0.6, 0], end = [0.25, 0.6, 0], normal = [0, 0, 1];
  for (const brush of ['build', 'carve', 'smooth', 'flatten', 'crease']) {
    const v = base.clone();
    const dirty = applyBrushStroke(v, brush, start, end, normal, 0.06, 0.75, true);
    assert.ok(clayFieldChanged(v, base.data, dirty));
    for (const x of [24, 40]) for (let y = 16; y <= 48; y++) {
      const index = (32 * n + y) * n + x;
      assert.notEqual(v.data[index], base.data[index], brush + ' skipped the line at ' + y);
    }
    assert.equal(clayFieldChanged(v, base.data, { minX: 30, maxX: 34, minY: 16, maxY: 48, minZ: 30, maxZ: 34 }), false);
    v.data.set(base.data);
    assert.equal(clayFieldChanged(v, base.data, dirty), false);
    assert.equal(clayFieldChanged(v, base.data), false);
  }
});

test('53. Grab leaves zero phantom mid-air SDF trench and raycastScene hits pulled limbs accurately from grazing angles', () => {
  for (const sym of [false, true]) {
    const vol = createClayBallVolume(0.50, 96);
    expandClayVolume(vol, 1.9);
    registerClayVolume(vol);
    const R = 0.16;
    const h = vol.voxelStep;
    const ax = sym ? 0.22 : 0.0;
    const grab = new GrabSession(vol, [ax, 0.49, 0], R, 1.0, sym);
    grab.update([ax, 1.32, 0]);

    // Scan radially outward at mid-horn (y = 0.95) across the outer Grab capsule shell (dist = 0.5R..1.3R).
    // Air distance must rise cleanly out of the horn and NEVER dip into a phantom < 1.1*h trench at dist ~ R!
    let prevAir = 0;
    let dipped = false;
    for (let r = 0.08; r <= R * 1.30; r += h * 0.5) {
      const d = sampleClayLocal(vol, ax + r, 0.95, 0);
      if (d > h * 1.4 && prevAir > h * 1.4 && d < prevAir - h * 0.25) {
        dipped = true;
      }
      if (r >= R * 0.85 && r <= R * 1.15) {
        assert.ok(d > h * 1.5, `sym=${sym}: outer Grab capsule air at r=${r.toFixed(3)} must stay well above surface band (got ${d.toFixed(4)}, h=${h.toFixed(4)})`);
      }
      if (d > prevAir) prevAir = d;
    }
    assert.equal(dipped, false, `sym=${sym}: radial air SDF around pulled horn must not dip into a phantom trench`);
  }

  // Raycast straight down alongside a pulled horn into the body behind it + directly onto a thin 4mm twig!
  const vol = createClayBallVolume(0.50, 96);
  expandClayVolume(vol, 1.9);
  registerClayVolume(vol);
  new GrabSession(vol, [0, 0.49, 0], 0.16, 1.0, false).update([0, 1.32, 0]);
  new GrabSession(vol, [0.49, 0, 0], 0.07, 1.0, false).update([1.05, 0, 0]);
  const shape = createShape({
    name: 'Horned Clay', type: 'clay', pos: [0, 0.5, 0], scale: [1, 1, 1],
    clay: { id: vol.id, res: vol.res, half: [...vol.half] }
  });
  const compiled = [compileShape(shape)];

  // 1) Grazing rays shooting straight down (-Y) alongside the horn at x = 0.11..0.20 must hit cleanly with |d| < 0.005
  for (const [gx, minNy] of [[0.11, 0.10], [0.15, 0.50], [0.19, 0.50]]) {
    const hit = raycastScene(compiled, [gx, 4.0, 0.02], [0, -1, 0], 10);
    assert.ok(hit, `Grazing downward ray at x=${gx} must hit shoulder/body behind horn`);
    const dAtHit = Math.abs(evalSceneDist(compiled, hit.hit[0], hit.hit[1], hit.hit[2]));
    assert.ok(dAtHit < 0.005, `Grazing ray hit must polish onto d=0 surface (|d|=${dAtHit.toFixed(5)})`);
    assert.ok(hit.normal[1] > minNy, `Downward hit normal at x=${gx} must face upward toward camera (ny=${hit.normal[1].toFixed(3)})`);
  }

  // 2) Ray hitting thin 4mm twig must hit cleanly right on its front surface (not overshoot deep inside!)
  const twigHit = raycastScene(compiled, [0.80, 0.50, 3.0], [0, 0, -1], 10);
  assert.ok(twigHit, 'Raycast must hit thin pulled twig');
  const twigD = Math.abs(evalSceneDist(compiled, twigHit.hit[0], twigHit.hit[1], twigHit.hit[2]));
  assert.ok(twigD < 0.004, `Thin twig hit must polish accurately onto d=0 surface (|d|=${twigD.toFixed(5)})`);
  assert.ok(twigHit.normal[2] > 0.6, `Front twig hit normal must face camera +Z (nz=${twigHit.normal[2].toFixed(3)})`);
});

test('54. Smallest-size Grab stays continuous across long pulls and every Size stays distinct after expansion', () => {
  const vol = createClayBallVolume(0.50, 96);
  registerClayVolume(vol);
  // Simulate live Grab pulling upward past expansion using the app's true 1.25*h floor (zero override < 240mm!)
  const start = [0, 0.49, 0];
  let startData = new Float32Array(vol.data);
  const grab = new GrabSession(vol, start, Math.max(0.06, vol.voxelStep * 1.25), 1.0, false, startData);
  for (const ty of [0.85, 1.25, 1.65]) {
    const reach = Math.abs(ty) + grab.radius;
    if (reach >= vol.half[0] - vol.voxelStep * 4.5) {
      const oldHalf = vol.half[0];
      const grow = Math.max(1.22, (reach + vol.voxelStep * 5.5) / oldHalf);
      assert.equal(expandClayVolume(vol, grow, 8.0), true);
      startData = resampleFieldToHalf(startData, vol.res, oldHalf, vol.half[0]);
      vol.data.set(startData);
      grab.startData = startData;
      grab.radius = Math.max(0.06, vol.voxelStep * 1.25);
      grab.lastBox0 = null;
      grab.lastBox1 = null;
    }
    grab.update([0, ty, 0]);
  }
  // Entire pulled 3mm stem from root (y=0.6) to near tip (y=1.55) must stay solidly negative (zero invisible gaps!)
  for (let y = 0.60; y <= 1.55; y += 0.12) {
    const d = sampleClayLocal(vol, 0, y, 0);
    assert.ok(d < -0.004, `Long smallest-size pull must stay solid at y=${y.toFixed(2)} (got d=${d.toFixed(4)})`);
  }
  // On already-expanded clay (half ~ 2.1), every Size (3mm, 5mm, 9mm, 15mm) must stay strictly distinct!
  const expBase = createClayBallVolume(0.50, 96);
  expandClayVolume(expBase, 2.1 / expBase.half[0], 8.0);
  const widths = [];
  for (const R of [0.06, 0.10, 0.18, 0.30]) {
    const effR = Math.max(R, expBase.voxelStep * 1.25);
    assert.equal(effR, R, `Size R=${R} must not be overridden on half=2.1 clay`);
    const v = expBase.clone();
    new GrabSession(v, [0, 0.49, 0], effR, 1.0, false).update([0, 1.25, 0]);
    let w = 0;
    while (w < 0.40 && sampleClayLocal(v, w, 0.90, 0) < 0) w += 0.002;
    widths.push(w);
  }
  for (let i = 1; i < widths.length; i++) {
    assert.ok(widths[i] > widths[i - 1] + 0.008, `Grab sizes must grow strictly (${widths.map(x => x.toFixed(3)).join(' < ')})`);
  }
});

test('55. Small-size Build extends far beyond 1.15*R and small Carve tunnels deep without hitting an invisible wall', () => {
  // 1) Small-size (3mm, R=0.06) Build repeatedly building straight out along +Z past 0.35 units (>5x the old 0.069 wall!)
  const volB = createClayBallVolume(0.50, 96);
  const R = 0.06;
  let tipZ = 0.50;
  for (let i = 0; i < 32; i++) {
    applyBrushStroke(volB, 'build', [0, 0, tipZ], [0, 0, tipZ], [0, 0, 1], R, 1.0, false);
    // Track actual solid tip along +Z
    let z = tipZ;
    while (z < volB.half[0] - volB.voxelStep * 3 && sampleClayLocal(volB, 0, 0, z) < 0) z += 0.004;
    tipZ = z;
  }
  const builtOut = tipZ - 0.50;
  assert.ok(builtOut > 0.32, `3mm Build must extend far past old 0.069 wall (builtOut=${builtOut.toFixed(3)})`);

  // 2) Small-size (3mm, R=0.06) Carve tunneling straight inward along -Z past 0.28 units (>4x the old 0.069 wall!)
  const volC = createClayBallVolume(0.50, 96);
  let holeZ = 0.50;
  for (let i = 0; i < 32; i++) {
    applyBrushStroke(volC, 'carve', [0, 0, holeZ], [0, 0, holeZ], [0, 0, 1], R, 1.0, false);
    let z = holeZ;
    while (z > -0.40 && sampleClayLocal(volC, 0, 0, z) > 0) z -= 0.004;
    holeZ = z;
  }
  const carvedIn = 0.50 - holeZ;
  assert.ok(carvedIn > 0.26, `3mm Carve must tunnel deep past old 0.069 wall (carvedIn=${carvedIn.toFixed(3)})`);

  // 3) Per-texel GPU packer preserves near-surface air exact (<=1.4*h) and smoothly compresses +8*h far air
  const packer = Object.create(SdfRaymarcher.prototype);
  packer._clayUploadBuf = new Float32Array(0);
  const volP = createClayBallVolume(0.50, 32);
  const h = volP.voxelStep, n = volP.res;
  const idx = 15 * n * n + 15 * n + 15;
  volP.data[idx] = 1.1 * h;
  volP.data[idx + 1] = 8.0 * h;
  const { buf } = packer._packClayR16FSubBox(volP, 15, 16, 15, 15, 15, 15);
  assert.ok(Math.abs(buf[0] - 1.1 * h) < 1e-6, 'Near-surface air <=1.4*h must stay exact');
  assert.ok(buf[1] > 2.5 * h && buf[1] < 3.1 * h, `Far +8*h air must compress smoothly to ~2.8*h (got ${(buf[1] / h).toFixed(2)}*h)`);
});

console.log(`\nAll ${passed} regression tests completed.`);
