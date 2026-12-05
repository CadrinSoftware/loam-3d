import { buildModelExport } from './exporters.js';

self.onmessage = ({ data }) => {
  try {
    const result = buildModelExport(data);
    const transfers = [];
    if (result.bytes) transfers.push(result.bytes.buffer);
    if (result.previewMesh) {
      transfers.push(
        result.previewMesh.positions.buffer,
        result.previewMesh.normals.buffer,
        result.previewMesh.colors.buffer,
        result.previewMesh.mats.buffer,
        result.previewMesh.indices.buffer
      );
    }
    self.postMessage(result, transfers);
  } catch (error) {
    self.postMessage({ error: error.message || String(error) });
  }
};
