import { PRESETS } from './presets.js';
import { createShape, ensureUniqueShapeIds } from './sdf.js';
import { latheProblem, outlineProblem } from './outline.js';
import { generateClayId, getClayVolume, registerClayVolume } from './sculpt.js';
import { clayBytesFromBase64, decodeClayBinary, encodeClayBinary } from './sculpt-store.js';

export const FILE_PROJECT_PREFIX = 'file:';

export function projectFileStem(key) {
  return key.startsWith(FILE_PROJECT_PREFIX) ? key.slice(FILE_PROJECT_PREFIX.length) : `loam_${key}`;
}

function isVector(value, length) {
  return Array.isArray(value) && value.length === length && value.every(Number.isFinite);
}

// Parsing and decoding are staged so a later invalid part or camera cannot alter the open draft.
export function parseProjectFile(text, filename) {
  const data = JSON.parse(text);
  if (!Array.isArray(data?.shapes)) throw new Error('Expected a list of parts.');
  const sources = new Map();
  const shapes = data.shapes.map((entry, i) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) throw new Error(`Invalid part ${i + 1}.`);
    if (entry.type === 'outline') {
      const problem = outlineProblem(entry.outline, entry.holes || []);
      if (problem) throw new Error(`Invalid outline on part ${i + 1}. ${problem}`);
    }
    if (entry.type === 'lathe') {
      const problem = latheProblem(entry.profile, !!entry.latheClosed);
      if (problem) throw new Error(`Invalid spin profile on part ${i + 1}. ${problem}`);
    }
    if (entry.type === 'mesh') {
      const m = entry.mesh;
      if (!m || typeof m !== 'object' || !Array.isArray(m.verts) || !Array.isArray(m.faces) ||
          !m.verts.every(v => isVector(v, 3)) ||
          !m.faces.every(f => Array.isArray(f) && f.length >= 3 && f.every(idx => Number.isInteger(idx) && idx >= 0 && idx < m.verts.length))) {
        throw new Error(`Invalid polygon mesh on part ${i + 1}.`);
      }
    }
    let source;
    if (entry.type === 'clay') {
      const meta = entry.clay;
      if (!meta || typeof meta !== 'object' || !Array.isArray(meta.half) || !isVector(meta.half, 3) || !Number.isFinite(meta.res)) {
        throw new Error(`Invalid clay volume on part ${i + 1}.`);
      }
      const clayId = typeof meta.id === 'string' && meta.id ? meta.id : generateClayId();
      source = sources.get(clayId);
      if (!source) {
        source = { id: clayId, bytes: null, parts: [] };
        sources.set(clayId, source);
      }
      if (entry.clayDataB64 != null && entry.clayDataB64 !== '') {
        const bytes = clayBytesFromBase64(entry.clayDataB64);
        if (source.bytes && (bytes.length !== source.bytes.length || bytes.some((v, j) => v !== source.bytes[j]))) {
          throw new Error(`Conflicting clay data on part ${i + 1}.`);
        }
        source.bytes = bytes;
      }
      entry = { ...entry, clay: { id: clayId, res: meta.res, half: [...meta.half] } };
      delete entry.clayDataB64;
      delete entry._clayPayload;
    }
    const shape = createShape(entry);
    if (![shape.pos, shape.rot, shape.scale].every(v => isVector(v, 3)) ||
        ![shape.round, shape.blend, shape.hollow, shape.repeat, shape.repeatGap, shape.taper, shape.bend, shape.bendAngle, shape.twist, shape.polish, shape.roughness, shape.metallic].every(Number.isFinite) ||
        ![shape.name, shape.color, shape.type, shape.op].every(value => typeof value === 'string') ||
        (shape.points && !shape.points.every(pt => isVector(pt, 3) || isVector(pt, 4)))) {
      throw new Error(`Invalid properties on part ${i + 1}.`);
    }
    if (source) source.parts.push(shape);
    return shape;
  });
  const camera = {};
  if (data.camera != null) {
    if (typeof data.camera !== 'object' || Array.isArray(data.camera)) throw new Error('Invalid camera settings.');
    for (const key of ['yaw', 'pitch', 'dist']) {
      const value = data.camera[key];
      if (value == null) continue;
      if (!Number.isFinite(value) || (key === 'dist' && value <= 0)) throw new Error('Invalid camera settings.');
      camera[key] = value;
    }
    if (data.camera.target != null) {
      if (!isVector(data.camera.target, 3)) throw new Error('Invalid camera target.');
      camera.target = [...data.camera.target];
    }
  }
  const stem = filename.replace(/\.(loam|json)$/i, '') || 'Imported project';
  const legacyStem = stem.replace(/ \(\d+\)$/, '');
  let key = FILE_PROJECT_PREFIX + stem;
  if (typeof data.projectKey === 'string' && Object.hasOwn(PRESETS, data.projectKey)) {
    key = data.projectKey;
  } else if (data.projectKey == null) {
    const starter = Object.keys(PRESETS).find(id => projectFileStem(id) === legacyStem);
    if (starter) key = starter;
  }
  const guideFlags = {};
  for (const flag of ['holed', 'styled', 'saved', 'exported']) guideFlags[flag] = data.guideFlags?.[flag] === true;
  return { key, fileKey: FILE_PROJECT_PREFIX + stem, shapes: ensureUniqueShapeIds(shapes), camera, guideFlags, claySources: [...sources.values()] };
}

export function decodeProjectClays(sources) {
  return sources.map(({ id, bytes, parts }) => {
    if (!bytes) {
      const local = getClayVolume(id);
      if (!local) throw new Error(`Missing voxel data for ${parts[0].name}. Open a .loam file containing its clay.`);
      bytes = encodeClayBinary(local);
    }
    // Each import owns its fields, including an older revision retained by Undo.
    const volume = decodeClayBinary(bytes, generateClayId());
    for (const part of parts) part.clay = { id: volume.id, res: volume.res, half: [...volume.half] };
    return { id: volume.id, volume, bytes };
  });
}

// Synchronous callers publish only after the entire file and all its fields decode.
export function decodeProjectFile(text, filename) {
  const { claySources, ...project } = parseProjectFile(text, filename);
  const fields = decodeProjectClays(claySources);
  for (const { volume } of fields) registerClayVolume(volume);
  return project;
}
