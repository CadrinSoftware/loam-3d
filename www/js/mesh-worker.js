// Parallel Sparse-Brick SDF Meshing Web Worker
// Runs brick surface-net generation off the main UI thread with zero-copy ArrayBuffer transfers.

import { meshSingleBrick } from './mesher.js';

self.onmessage = e => {
  const { jobId, voxelSize, compiledShapes, coords } = e.data;
  const results = [];
  const transfers = [];

  for (let i = 0; i < coords.length; i++) {
    const [bx, by, bz, key] = coords[i];
    const mesh = meshSingleBrick(bx, by, bz, voxelSize, compiledShapes);
    if (mesh) {
      results.push({ key, mesh });
      transfers.push(
        mesh.positions.buffer,
        mesh.normals.buffer,
        mesh.colors.buffer,
        mesh.mats.buffer,
        mesh.polishes.buffer,
        mesh.cellCoords.buffer,
        mesh.indices.buffer
      );
    } else {
      results.push({ key, mesh: null });
    }
  }

  self.postMessage({ jobId, results }, transfers);
};
