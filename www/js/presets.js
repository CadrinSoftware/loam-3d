// Three Benchmark Showcase Presets covering Organic Characters, Hard-Surface Game Props,
// and Functional 3D-Printable Parts — all built strictly from LOAM's SDF primitives & tubes.

import { createShape } from './sdf.js';

export const PRESETS = {
  mascot: {
    label: 'Character Bust',
    tag: 'Organic · Clay Blend + Curve Tubes',
    camera: { yaw: 0.42, pitch: 0.24, dist: 3.55, target: [0, 0.92, 0] },
    shapes: () => [
      createShape({
        name: 'Cranium', type: 'sphere', op: 'add',
        pos: [0, 1.05, 0], scale: [0.64, 0.58, 0.62],
        blend: 0.0, color: '#D87344', roughness: 0.52, metallic: 0.02
      }),
      createShape({
        name: 'Cheeks', type: 'sphere', op: 'add',
        pos: [0.34, 0.86, 0.16], scale: [0.36, 0.28, 0.34],
        blend: 0.22, mirrorX: true, color: '#F0DEC8', roughness: 0.56, metallic: 0.02
      }),
      createShape({
        name: 'Snout', type: 'sphere', op: 'add',
        pos: [0, 0.84, 0.50], scale: [0.24, 0.18, 0.30],
        blend: 0.18, color: '#F2E3CF', roughness: 0.55, metallic: 0.02
      }),
      createShape({
        name: 'Nose Tip', type: 'sphere', op: 'add',
        pos: [0, 0.89, 0.76], scale: [0.09, 0.07, 0.07],
        blend: 0.02, color: '#24262C', roughness: 0.16, metallic: 0.1
      }),
      createShape({
        name: 'Eye Sockets', type: 'sphere', op: 'cut',
        pos: [0.24, 1.08, 0.59], scale: [0.155, 0.145, 0.10],
        blend: 0.055, mirrorX: true, color: '#9E5334', roughness: 0.60, metallic: 0.0
      }),
      createShape({
        name: 'Eyes', type: 'sphere', op: 'add',
        pos: [0.24, 1.08, 0.55], scale: [0.105, 0.115, 0.105],
        blend: 0.015, mirrorX: true, color: '#1B1F27', roughness: 0.07, metallic: 0.14
      }),
      createShape({
        name: 'Ears Outer', type: 'cone', op: 'add',
        pos: [0.42, 1.58, -0.02], rot: [6, 0, -22], scale: [0.24, 0.36, 0.21], round: 0.18,
        blend: 0.12, mirrorX: true, color: '#D87344', roughness: 0.50, metallic: 0.02
      }),
      createShape({
        name: 'Ear Hollow', type: 'capsule', op: 'cut',
        pos: [0.43, 1.56, 0.14], rot: [6, 0, -22], scale: [0.09, 0.20, 0.09],
        blend: 0.04, mirrorX: true, color: '#F0DEC8', roughness: 0.62, metallic: 0.0
      }),
      createShape({
        name: 'Neck & Shoulders', type: 'cylinder', op: 'add',
        pos: [0, 0.34, -0.04], scale: [0.46, 0.34, 0.42], round: 0.18,
        blend: 0.14, color: '#2E3A4A', roughness: 0.62, metallic: 0.04
      }),
      createShape({
        name: 'Scarf Tube', type: 'tube', op: 'add',
        pos: [0, 0, 0], blend: 0.05, mirrorX: true,
        color: '#E59A28', roughness: 0.58, metallic: 0.04,
        points: [
          [0.0, 0.54, 0.38, 0.13],
          [0.28, 0.56, 0.30, 0.12],
          [0.42, 0.58, 0.02, 0.12],
          [0.34, 0.60, -0.30, 0.11],
          [0.0, 0.60, -0.40, 0.11]
        ]
      })
    ]
  },

  sword: {
    label: 'Relic Broadsword',
    tag: 'Hard-Surface · Sharp Booleans + Metallic PBR',
    camera: { yaw: 0.52, pitch: 0.18, dist: 4.45, target: [0, 1.28, 0] },
    shapes: () => [
      createShape({
        name: 'Blade Core', type: 'roundbox', op: 'add',
        pos: [0, 1.48, 0], scale: [0.18, 0.92, 0.055], round: 0.022,
        blend: 0.0, color: '#C9D2DC', roughness: 0.18, metallic: 0.88
      }),
      createShape({
        name: 'Blade Tip', type: 'cone', op: 'add',
        pos: [0, 2.52, 0], scale: [0.18, 0.20, 0.055], round: 0.04,
        blend: 0.03, color: '#D2DBE5', roughness: 0.16, metallic: 0.90
      }),
      createShape({
        name: 'Fuller Groove', type: 'capsule', op: 'cut',
        pos: [0, 1.38, 0.068], scale: [0.055, 0.62, 0.055],
        blend: 0.015, color: '#6E7A88', roughness: 0.32, metallic: 0.80
      }),
      createShape({
        name: 'Fuller Back', type: 'capsule', op: 'cut',
        pos: [0, 1.38, -0.068], scale: [0.055, 0.62, 0.055],
        blend: 0.015, color: '#6E7A88', roughness: 0.32, metallic: 0.80
      }),
      createShape({
        name: 'Edge Notch', type: 'cylinder', op: 'cut',
        pos: [0.18, 1.85, 0], rot: [90, 0, 0], scale: [0.075, 0.15, 0.075], round: 0.01,
        blend: 0.0, color: '#9BA7B4', roughness: 0.25, metallic: 0.85
      }),
      createShape({
        name: 'Crossguard', type: 'roundbox', op: 'add',
        pos: [0, 0.56, 0], scale: [0.58, 0.095, 0.12], round: 0.035,
        blend: 0.0, color: '#D4A143', roughness: 0.26, metallic: 0.82
      }),
      createShape({
        name: 'Guard Wings', type: 'roundbox', op: 'add',
        pos: [0.58, 0.63, 0], rot: [0, 0, 26], scale: [0.14, 0.085, 0.10], round: 0.03,
        blend: 0.02, mirrorX: true, color: '#D4A143', roughness: 0.26, metallic: 0.82
      }),
      createShape({
        name: 'Guard Gem Socket', type: 'cylinder', op: 'cut',
        pos: [0, 0.56, 0.11], rot: [90, 0, 0], scale: [0.065, 0.06, 0.065], round: 0.01,
        blend: 0.0, color: '#8A6420', roughness: 0.35, metallic: 0.75
      }),
      createShape({
        name: 'Guard Gem', type: 'sphere', op: 'add',
        pos: [0, 0.56, 0.095], scale: [0.065, 0.065, 0.055],
        blend: 0.0, color: '#22B8A6', roughness: 0.08, metallic: 0.12
      }),
      createShape({
        name: 'Grip', type: 'cylinder', op: 'add',
        pos: [0, 0.28, 0], scale: [0.085, 0.24, 0.075], round: 0.02,
        blend: 0.0, color: '#4B3226', roughness: 0.78, metallic: 0.02
      }),
      createShape({
        name: 'Pommel', type: 'sphere', op: 'add',
        pos: [0, 0.06, 0], scale: [0.13, 0.11, 0.11],
        blend: 0.01, color: '#D4A143', roughness: 0.24, metallic: 0.84
      })
    ]
  },

  stand: {
    label: 'Desk Phone Stand',
    tag: '3D-Printable · Watertight STL + Cable Slot',
    camera: { yaw: 0.58, pitch: 0.34, dist: 3.45, target: [0, 0.54, 0] },
    shapes: () => [
      createShape({
        name: 'Base Plate', type: 'roundbox', op: 'add',
        pos: [0, 0.09, 0.04], scale: [0.68, 0.09, 0.72], round: 0.045,
        blend: 0.0, color: '#E2DDD5', roughness: 0.42, metallic: 0.04
      }),
      createShape({
        name: 'Back Cradle', type: 'roundbox', op: 'add',
        pos: [0, 0.64, -0.18], rot: [-20, 0, 0], scale: [0.64, 0.66, 0.125], round: 0.05,
        blend: 0.06, color: '#E2DDD5', roughness: 0.42, metallic: 0.04
      }),
      createShape({
        name: 'Rear Buttress', type: 'roundbox', op: 'add',
        pos: [0.38, 0.34, -0.40], rot: [16, 0, 0], scale: [0.09, 0.30, 0.18], round: 0.035,
        blend: 0.05, mirrorX: true, color: '#D8D2C8', roughness: 0.45, metallic: 0.04
      }),
      createShape({
        name: 'Front Tray Lip', type: 'roundbox', op: 'add',
        pos: [0, 0.22, 0.42], rot: [-20, 0, 0], scale: [0.64, 0.11, 0.22], round: 0.045,
        blend: 0.04, color: '#E2DDD5', roughness: 0.42, metallic: 0.04
      }),
      createShape({
        name: 'Front Catch Hooks', type: 'roundbox', op: 'add',
        pos: [0.42, 0.33, 0.56], rot: [-20, 0, 0], scale: [0.19, 0.14, 0.08], round: 0.035,
        blend: 0.0, mirrorX: true, color: '#E59A28', roughness: 0.34, metallic: 0.06
      }),
      createShape({
        name: 'Cable Slot Cut', type: 'roundbox', op: 'cut',
        pos: [0, 0.28, 0.22], scale: [0.17, 0.30, 0.52], round: 0.07,
        blend: 0.03, color: '#C6BFB4', roughness: 0.48, metallic: 0.0
      }),
      createShape({
        name: 'Rear Cable Hole', type: 'cylinder', op: 'cut',
        pos: [0, 0.44, -0.22], rot: [70, 0, 0], scale: [0.17, 0.38, 0.17], round: 0.03,
        blend: 0.03, color: '#C6BFB4', roughness: 0.48, metallic: 0.0
      }),
      createShape({
        name: 'Cooling Vent Cut', type: 'roundbox', op: 'cut',
        pos: [0, 0.88, -0.24], rot: [-20, 0, 0], scale: [0.24, 0.19, 0.30], round: 0.08,
        blend: 0.035, color: '#C6BFB4', roughness: 0.48, metallic: 0.0
      })
    ]
  },

  mug: {
    label: 'Coffee Mug',
    tag: 'Tapered Ceramic · Editable Spline Handle + Curved 3D Text',
    camera: { yaw: 0.48, pitch: 0.28, dist: 2.95, target: [0.06, 0.46, 0] },
    shapes: () => [
      createShape({
        name: 'Mug Body', type: 'cylinder', op: 'add',
        pos: [0, 0.45, 0], scale: [0.42, 0.45, 0.42], round: 0.04,
        taper: -0.06, blend: 0.0, color: '#D87344', roughness: 0.34, metallic: 0.04
      }),
      createShape({
        name: 'Mug Cavity', type: 'cylinder', op: 'cut',
        pos: [0, 0.56, 0], scale: [0.33, 0.44, 0.33], round: 0.03,
        taper: -0.06, blend: 0.024, color: '#C76238', roughness: 0.38, metallic: 0.04
      }),
      createShape({
        name: 'Handle', type: 'tube', op: 'add', spline: true,
        pos: [0.54, 0.46, 0], scale: [1, 1, 1], blend: 0.045,
        color: '#D87344', roughness: 0.34, metallic: 0.04,
        points: [
          [-0.17,  0.22, 0, 0.064],
          [ 0.08,  0.24, 0, 0.064],
          [ 0.16,  0.00, 0, 0.064],
          [ 0.08, -0.22, 0, 0.064],
          [-0.17, -0.20, 0, 0.064]
        ]
      }),
      createShape({
        name: 'Mug Label', type: 'text', op: 'add',
        text: 'LOAM', textWeight: 0.11, textSpacing: 0.22,
        pos: [0, 0.48, 0.412], scale: [0.27, 0.11, 0.048],
        bend: 74, round: 0.015, blend: 0.020,
        color: '#F0DEC8', roughness: 0.34, metallic: 0.05
      })
    ]
  },

  keytag: {
    label: '5-Min Key Tag',
    tag: 'Guided Starter · Shape, Punch Hole & Export',
    guided: true,
    camera: { yaw: 0.48, pitch: 0.56, dist: 2.8, target: [0, 0.14, 0] },
    shapes: () => [
      createShape({
        name: 'Key Tag Blank', type: 'roundbox', op: 'add',
        pos: [0, 0.10, 0], scale: [0.62, 0.10, 0.30], round: 0.08,
        blend: 0.0, color: '#E59A28', roughness: 0.36, metallic: 0.06
      })
    ]
  },

  blank: {
    label: 'Empty Block',
    tag: 'Start Fresh',
    camera: { yaw: 0.58, pitch: 0.32, dist: 3.0, target: [0, 0.5, 0] },
    shapes: () => [
      createShape({
        name: 'Base Form', type: 'roundbox', op: 'add',
        pos: [0, 0.5, 0], scale: [0.55, 0.55, 0.55], round: 0.10,
        blend: 0.0, color: '#D87344', roughness: 0.44, metallic: 0.04
      })
    ]
  }
};
