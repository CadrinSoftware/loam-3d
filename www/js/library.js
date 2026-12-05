// Reusable Parts Library — Built-In Starter Assemblies + User-Saved Custom Parts
// Allows saving any single part or multi-part assembly (e.g. eyes, handle, bolt, wheel)
// normalized around its centroid and dropping it cleanly into any future project.

import { createShape } from './sdf.js';

const LIBRARY_STORAGE_KEY = 'loam3d_parts_library_v1';

export const BUILTIN_LIBRARY = [
  {
    id: 'lib_mug_handle',
    name: 'Mug Handle',
    tag: 'Editable curve',
    builtin: true,
    shapes: [
      {
        name: 'Handle', type: 'tube', op: 'add', spline: true,
        pos: [0.46, 0, 0], scale: [1, 1, 1], blend: 0.045,
        color: '#D87344', roughness: 0.36, metallic: 0.04,
        points: [
          [-0.16,  0.22, 0, 0.062],
          [ 0.09,  0.24, 0, 0.062],
          [ 0.17,  0.00, 0, 0.062],
          [ 0.09, -0.22, 0, 0.062],
          [-0.16, -0.20, 0, 0.062]
        ]
      }
    ]
  },
  {
    id: 'lib_keyring',
    name: 'Keyring Loop',
    tag: 'Print-ready ring',
    builtin: true,
    shapes: [
      {
        name: 'Keyring Loop', type: 'torus', op: 'add',
        pos: [0, 0, 0], rot: [90, 0, 0], scale: [0.16, 0.16, 0.16],
        round: 0.048, blend: 0.02, color: '#D4A143', roughness: 0.24, metallic: 0.80
      }
    ]
  },
  {
    id: 'lib_hex_bolt',
    name: 'Hex Bolt',
    tag: '6-sided hardware',
    builtin: true,
    shapes: [
      {
        name: 'Bolt Head', type: 'lathe', op: 'add',
        sides: 6, latheClosed: false, flat: true,
        profile: [[0, -1], [1, -1], [1, 1], [0, 1]],
        pos: [0, 0.12, 0], scale: [0.18, 0.09, 0.18], round: 0.01, blend: 0,
        color: '#C9D2DC', roughness: 0.24, metallic: 0.85
      },
      {
        name: 'Bolt Shaft', type: 'cylinder', op: 'add',
        pos: [0, -0.10, 0], scale: [0.10, 0.18, 0.10], round: 0.015, blend: 0,
        color: '#B2BDC8', roughness: 0.28, metallic: 0.82
      }
    ]
  },
  {
    id: 'lib_cute_eyes',
    name: 'Cute Eyes',
    tag: 'Mirrored pair',
    builtin: true,
    shapes: [
      {
        name: 'Eye Sockets', type: 'sphere', op: 'cut',
        pos: [0.22, 0, 0.04], scale: [0.14, 0.13, 0.09],
        blend: 0.04, mirrorX: true, color: '#9E5334', roughness: 0.58, metallic: 0.0
      },
      {
        name: 'Eyes', type: 'sphere', op: 'add',
        pos: [0.22, 0, 0.0], scale: [0.095, 0.105, 0.095],
        blend: 0.01, mirrorX: true, color: '#1B1F27', roughness: 0.07, metallic: 0.14
      }
    ]
  },
  {
    id: 'lib_arch',
    name: 'Curved Arch',
    tag: 'Bent form',
    builtin: true,
    shapes: [
      {
        name: 'Curved Arch', type: 'roundbox', op: 'add',
        pos: [0, 0, 0], rot: [0, 0, 90], scale: [0.11, 0.44, 0.11],
        round: 0.035, bend: 145, blend: 0.03, color: '#E2DDD5', roughness: 0.42, metallic: 0.04
      }
    ]
  },
  {
    id: 'lib_heart',
    name: 'Heart Badge',
    tag: '3D emblem',
    builtin: true,
    shapes: [
      {
        name: 'Heart Badge', type: 'text', op: 'add',
        text: '♥', textWeight: 0.13, textSpacing: 0.22,
        pos: [0, 0, 0], scale: [0.22, 0.22, 0.055],
        round: 0.018, blend: 0.02, color: '#C94C4C', roughness: 0.28, metallic: 0.06
      }
    ]
  }
];

export function loadCustomLibrary(storage = typeof localStorage !== 'undefined' ? localStorage : null) {
  if (!storage) return [];
  try {
    const raw = storage.getItem(LIBRARY_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(it => it && typeof it.name === 'string' && Array.isArray(it.shapes) && it.shapes.length > 0) : [];
  } catch {
    return [];
  }
}

export function saveCustomLibrary(items, storage = typeof localStorage !== 'undefined' ? localStorage : null) {
  if (!storage) return;
  try {
    storage.setItem(LIBRARY_STORAGE_KEY, JSON.stringify(items.slice(0, 24)));
  } catch {}
}

// Package 1+ selected shapes into a clean, centroid-normalized reusable library item
export function buildLibraryItem(name, selectedShapes) {
  if (!Array.isArray(selectedShapes) || selectedShapes.length === 0) return null;
  const cleanName = String(name || selectedShapes[0].name || 'Saved Part').trim().slice(0, 24) || 'Saved Part';
  let cx = 0, cy = 0, cz = 0;
  for (const s of selectedShapes) {
    cx += s.pos[0]; cy += s.pos[1]; cz += s.pos[2];
  }
  cx /= selectedShapes.length;
  cy /= selectedShapes.length;
  cz /= selectedShapes.length;

  // Keep symmetric mirrorX parts anchored relative to X = 0 so mirroring stays exact on drop!
  const anyMirrored = selectedShapes.some(s => s.mirrorX);
  if (anyMirrored) cx = 0;

  const shapes = selectedShapes.map(s => {
    const clone = JSON.parse(JSON.stringify(s));
    delete clone.id;
    clone.locked = false;
    clone.visible = true;
    clone.pos = [s.pos[0] - cx, s.pos[1] - cy, s.pos[2] - cz];
    return clone;
  });

  return {
    id: `lib_u_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name: cleanName,
    tag: shapes.length > 1 ? `${shapes.length} parts` : (shapes[0].type === 'tube' ? 'Curve' : shapes[0].type),
    builtin: false,
    shapes
  };
}

// Instantiate all shapes in a library item cleanly at targetAnchor with guaranteed unique IDs
export function instantiateLibraryItem(item, targetAnchor = [0, 0.5, 0], existingIds = null) {
  if (!item || !Array.isArray(item.shapes)) return [];
  const used = new Set(existingIds || []);
  const created = [];
  const hasMirror = item.shapes.some(s => s.mirrorX);
  const ax = hasMirror ? 0 : targetAnchor[0];
  const ay = targetAnchor[1];
  const az = targetAnchor[2];

  for (const tpl of item.shapes) {
    const s = createShape({
      ...tpl,
      id: undefined,
      pos: [
        (tpl.pos?.[0] ?? 0) + ax,
        (tpl.pos?.[1] ?? 0) + ay,
        (tpl.pos?.[2] ?? 0) + az
      ]
    }, used);
    used.add(s.id);
    created.push(s);
  }
  return created;
}
