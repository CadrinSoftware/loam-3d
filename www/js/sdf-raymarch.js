// Real-Time WebGL2 Exact GPU SDF Raymarcher
// Renders ALL 10 LOAM 3D primitives (sphere, roundbox, cylinder, capsule, torus, cone, tube,
// outline + holes, spin/lathe, curved 3D text), ALL warps (Taper, Bend, Twist), ALL modifiers
// (Round, Blend, Hollow, Surface Smooth, Ring/Line Repeat, Mirror X), booleans (Solid/Carve/Trim),
// and Slice cutaway at infinite mathematical sub-pixel resolution — even WHILE dragging sliders!
//
// Architecture:
// - Single-call-site unified state machine (raymarch -> 4-step bisection -> 4-tap normal ->
//   4-tap AO -> 1-tap PBR material) emits ONLY ONE inlined copy of the SDF evaluator, preventing
//   Windows ANGLE/D3D11 (FXC) shader compile blowups.
// - Per-feature shader cache (#define HAS_TUBE / HAS_OUTLINE / HAS_LATHE / HAS_TEXT / HAS_DEFORM)
//   keeps compilation < 100 ms and GPU register pressure tiny on both desktop & mobile GPUs.
// - Zero WebGL extensions required: core WebGL2 RGBA32F texelFetch + gl_FragDepth so floor grid,
//   selection cages, smart guides, and 3D transform gizmos depth-test seamlessly.

import { extractSubBoxInto } from './sculpt.js';

export const MAX_GPU_SHAPES = 64;
export const MAX_GPU_CLAY = 2;
const SHAPE_TEXELS = 13; // 13 RGBA32F texels (52 floats) per shape
const EXTRA_TEX_WIDTH = 256;

const TYPE_IDS = {
  sphere: 0,
  roundbox: 1,
  cylinder: 2,
  capsule: 3,
  torus: 4,
  cone: 5,
  tube: 6,
  outline: 7,
  lathe: 8,
  text: 9,
  clay: 10
};

const OP_IDS = {
  add: 0,
  cut: 1,
  intersect: 2
};

// Pure JS data packer (unit-testable in Node & zero-GC reusable on browser)
export function packRaymarchScene(compiledShapes) {
  const visible = [];
  for (let i = 0; i < compiledShapes.length; i++) {
    const cs = compiledShapes[i];
    // type:'mesh' shapes render directly as hardware PBR triangles in StudioRenderer.polyVao (depth-tested with raymarcher!)
    if (cs && cs.visible !== false && cs.type !== 'mesh') visible.push(cs);
  }
  const count = visible.length;
  if (count === 0) {
    return {
      supported: true,
      shapeCount: 0,
      featureMask: 0,
      claySlots: [],
      sceneMin: [0, 0, 0],
      sceneMax: [0, 0, 0],
      shapeData: new Float32Array(SHAPE_TEXELS * 4),
      extraData: new Float32Array(EXTRA_TEX_WIDTH * 4),
      extraHeight: 1
    };
  }
  if (count > MAX_GPU_SHAPES) {
    return { supported: false, shapeCount: count, featureMask: 0, claySlots: [] };
  }

  const shapeData = new Float32Array(SHAPE_TEXELS * count * 4);
  const extraVecs = []; // flat floats, 4 per texel
  const claySlots = [];
  const claySlotById = new Map();
  const pushExtra = (x, y, z, w) => {
    const idx = extraVecs.length >> 2;
    extraVecs.push(x, y, z, w);
    return idx;
  };

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let hasAdd = false;
  let featureMask = 0; // bit0=tube, bit1=outline, bit2=lathe, bit3=text, bit4=deform

  for (let i = 0; i < count; i++) {
    const s = visible[i];
    const typeId = TYPE_IDS[s.type] ?? 0;
    const opId = OP_IDS[s.op] ?? 0;
    if (s.hasDeform) featureMask |= 16;

    if (opId === 0) {
      hasAdd = true;
      if (s.minX < minX) minX = s.minX;
      if (s.minY < minY) minY = s.minY;
      if (s.minZ < minZ) minZ = s.minZ;
      if (s.maxX > maxX) maxX = s.maxX;
      if (s.maxY > maxY) maxY = s.maxY;
      if (s.maxZ > maxZ) maxZ = s.maxZ;
    }

    let extraOffset = 0;
    let extraCount = 0;
    let p11x = 0, p11y = 0, p11z = 0, p11w = 0;

    if (typeId === 6 && s.segs && s.segs.length > 0) {
      featureMask |= 1;
      const tb = s.tubeBounds || [-s.lx, -s.ly, -s.lz, s.lx, s.ly, s.lz];
      extraOffset = pushExtra(tb[0], tb[1], tb[2], tb[3]);
      pushExtra(tb[4], tb[5], 0, 0);
      extraCount = Math.min(256, s.segs.length);
      for (let k = 0; k < extraCount; k++) {
        const seg = s.segs[k];
        pushExtra(seg.ax, seg.ay, seg.az, seg.ra);
        pushExtra(seg.bax, seg.bay, seg.baz, seg.rb);
      }
    } else if (typeId === 7 && s.edges) {
      featureMask |= 2;
      const outer = Array.isArray(s.edges) ? s.edges : (s.edges.outer || []);
      const holes = Array.isArray(s.edges) ? [] : (s.edges.holes || []);
      const allLoops = [{ edges: outer, hole: 0 }];
      for (let hIdx = 0; hIdx < holes.length && allLoops.length < 12; hIdx++) {
        if (holes[hIdx] && holes[hIdx].length > 0) allLoops.push({ edges: holes[hIdx], hole: 1 });
      }
      extraOffset = extraVecs.length >> 2;
      extraCount = allLoops.length;
      for (let l = 0; l < extraCount; l++) pushExtra(0, 0, 0, 0);
      for (let l = 0; l < extraCount; l++) {
        const loop = allLoops[l];
        const segOff = extraVecs.length >> 2;
        const segCnt = Math.min(256, loop.edges.length);
        const hBase = (extraOffset + l) * 4;
        extraVecs[hBase] = segOff;
        extraVecs[hBase + 1] = segCnt;
        extraVecs[hBase + 2] = loop.hole;
        for (let k = 0; k < segCnt; k++) {
          const e = loop.edges[k];
          pushExtra(e.ax, e.az, e.dx, e.dz);
        }
      }
      p11x = s.edges.maxX || s.sx;
      p11y = s.edges.maxZ || s.sz;
    } else if (typeId === 8 && s.latheData && s.latheData.edges) {
      featureMask |= 4;
      const edges = s.latheData.edges;
      extraOffset = extraVecs.length >> 2;
      extraCount = Math.min(256, edges.length);
      for (let k = 0; k < extraCount; k++) {
        const e = edges[k];
        pushExtra(e.ax, e.az, e.dx, e.dz);
      }
      p11x = s.latheSides || 0;
      p11y = s.latheSector || 0;
      p11z = s.latheData.maxR || s.sx;
      p11w = s.latheData.maxY || s.sy;
    } else if (typeId === 9 && s.textData && s.textData.glyphs) {
      featureMask |= 8;
      const glyphs = s.textData.glyphs;
      extraOffset = extraVecs.length >> 2;
      extraCount = Math.min(24, glyphs.length);
      for (let g = 0; g < extraCount; g++) {
        pushExtra(0, 0, 0, 0);
        pushExtra(0, 0, 0, 0);
      }
      for (let g = 0; g < extraCount; g++) {
        const gl = glyphs[g];
        const segOff = extraVecs.length >> 2;
        const segCnt = Math.min(128, gl.segs.length / 5);
        const hBase = (extraOffset + g * 2) * 4;
        extraVecs[hBase] = gl.minX;
        extraVecs[hBase + 1] = gl.maxX;
        extraVecs[hBase + 2] = gl.minY;
        extraVecs[hBase + 3] = gl.maxY;
        extraVecs[hBase + 4] = segOff;
        extraVecs[hBase + 5] = segCnt;
        for (let k = 0; k < segCnt; k++) {
          const j = k * 5;
          pushExtra(gl.segs[j], gl.segs[j + 1], gl.segs[j + 2], gl.segs[j + 3]);
        }
      }
      p11x = s.textData.strokeR || 0.04;
      p11y = s.textData.maxX || s.sx;
      p11z = s.textData.maxY || s.sy;
    } else if (typeId === 10 && s.clayVol) {
      let slot = claySlotById.get(s.clayVol.id);
      if (slot === undefined) {
        if (claySlots.length >= MAX_GPU_CLAY) {
          return { supported: false, shapeCount: count, featureMask, claySlots };
        }
        slot = claySlots.length;
        claySlotById.set(s.clayVol.id, slot);
        claySlots.push(s.clayVol);
      }
      featureMask |= 32;
      p11x = slot;
      p11y = s.clayVol.half[0];
      p11z = s.clayVol.res;
      p11w = Math.min(s.clayVol.half[0], s.clayVol.occHalf || s.clayVol.half[0]);
    }

    const flags =
      (s.mirrorX ? 1 : 0) |
      (s.flat ? 2 : 0) |
      (s.hasDeform ? 4 : 0);
    const signedRepeat = s.repeatMode === 'line' ? -(s.repeat || 1) : (s.repeat || 1);
    const brSafe = (s.br || 1.0) + 0.14;

    const base = i * SHAPE_TEXELS * 4;
    shapeData[base + 0]  = typeId;         shapeData[base + 1]  = opId;            shapeData[base + 2]  = s.px;           shapeData[base + 3]  = s.py;
    shapeData[base + 4]  = s.pz;           shapeData[base + 5]  = s.sx;            shapeData[base + 6]  = s.sy;           shapeData[base + 7]  = s.sz;
    shapeData[base + 8]  = s.round;        shapeData[base + 9]  = s.blend;         shapeData[base + 10] = s.hollow;       shapeData[base + 11] = s.polish || 0;
    shapeData[base + 12] = s.taper;        shapeData[base + 13] = s.bendRad;       shapeData[base + 14] = s.twistRad;     shapeData[base + 15] = s.deformScale;
    shapeData[base + 16] = s.baseLx;       shapeData[base + 17] = s.baseLy;        shapeData[base + 18] = s.baseLz;       shapeData[base + 19] = signedRepeat;
    shapeData[base + 20] = s.repeatGap;    shapeData[base + 21] = s.sectorAngle;   shapeData[base + 22] = s.baseAng;      shapeData[base + 23] = flags;
    shapeData[base + 24] = s.im0;          shapeData[base + 25] = s.im1;           shapeData[base + 26] = s.im2;          shapeData[base + 27] = s.r;
    shapeData[base + 28] = s.im3;          shapeData[base + 29] = s.im4;           shapeData[base + 30] = s.im5;          shapeData[base + 31] = s.g;
    shapeData[base + 32] = s.im6;          shapeData[base + 33] = s.im7;           shapeData[base + 34] = s.im8;          shapeData[base + 35] = s.b;
    shapeData[base + 36] = s.cx;           shapeData[base + 37] = s.cy;            shapeData[base + 38] = s.cz;           shapeData[base + 39] = brSafe;
    shapeData[base + 40] = s.roughness;    shapeData[base + 41] = s.metallic;      shapeData[base + 42] = extraOffset;    shapeData[base + 43] = extraCount;
    shapeData[base + 44] = p11x;           shapeData[base + 45] = p11y;            shapeData[base + 46] = p11z;           shapeData[base + 47] = p11w;
    shapeData[base + 48] = s.bendCos ?? 1; shapeData[base + 49] = s.bendSin ?? 0;  shapeData[base + 50] = 0;              shapeData[base + 51] = 0;
  }

  const totalExtraTexels = Math.max(1, extraVecs.length >> 2);
  const extraHeight = Math.max(1, Math.ceil(totalExtraTexels / EXTRA_TEX_WIDTH));
  const extraData = new Float32Array(EXTRA_TEX_WIDTH * extraHeight * 4);
  extraData.set(extraVecs, 0);

  if (!hasAdd) {
    return {
      supported: true,
      shapeCount: 0,
      featureMask,
      claySlots,
      sceneMin: [0, 0, 0],
      sceneMax: [0, 0, 0],
      shapeData,
      extraData,
      extraHeight
    };
  }

  const pad = 0.22;
  return {
    supported: true,
    shapeCount: count,
    featureMask,
    claySlots,
    sceneMin: [minX - pad, minY - pad, minZ - pad],
    sceneMax: [maxX + pad, maxY + pad, maxZ + pad],
    shapeData,
    extraData,
    extraHeight
  };
}

const RM_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

// Zero-halo linear color + exact hardware depth composite for interactive high-DPI orbit FBO
const COMP_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
out vec4 fragColor;
void main() {
  float d = texture(uDepthTex, vUv).r;
  if (d >= 0.99999) discard;
  vec4 c = texture(uColorTex, vUv);
  fragColor = vec4(c.rgb / max(c.a, 0.001), 1.0);
  gl_FragDepth = d;
}
`;

function buildFragmentShader(mask) {
  const defs = [
    (mask & 1) ? '#define HAS_TUBE 1' : '',
    (mask & 2) ? '#define HAS_OUTLINE 1' : '',
    (mask & 4) ? '#define HAS_LATHE 1' : '',
    (mask & 8) ? '#define HAS_TEXT 1' : '',
    (mask & 16) ? '#define HAS_DEFORM 1' : '',
    (mask & 32) ? '#define HAS_CLAY 1' : ''
  ].filter(Boolean).join('\n');

  return `#version 300 es
${defs}
precision highp float;
precision highp int;
precision highp sampler2D;
#if defined(HAS_CLAY)
precision highp sampler3D;
#endif

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uShapeTex;
uniform sampler2D uExtraTex;
#if defined(HAS_CLAY)
uniform sampler3D uClayTex0;
uniform sampler3D uClayTex1;
uniform vec3 uClaySolidMin;
uniform vec3 uClaySolidMax;
#endif
uniform int uShapeCount;

uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;

uniform vec3 uSceneMin;
uniform vec3 uSceneMax;
uniform int uShadingMode;
uniform int uSliceEnabled;
uniform float uSliceY;

const float PI = 3.14159265;
#define ZERO (min(uShapeCount, 0))

vec4 fetchShape(int i, int row) {
  return texelFetch(uShapeTex, ivec2(row, i), 0);
}

vec4 fetchExtra(int idx) {
  return texelFetch(uExtraTex, ivec2(idx & 255, idx >> 8), 0);
}

#if defined(HAS_OUTLINE) || defined(HAS_LATHE)
float distToLoopEdges(int segOff, int segCnt, vec2 p) {
  float closestSq = 1e12;
  bool inside = false;
  for (int i = ZERO; i < segCnt; i++) {
    vec4 e = fetchExtra(segOff + i); // ax, az, dx, dz
    float px = p.x - e.x;
    float pz = p.y - e.y;
    float lenSq = e.z * e.z + e.w * e.w;
    float t = clamp((px * e.z + pz * e.w) / max(lenSq, 1e-12), 0.0, 1.0);
    vec2 diff = vec2(px - t * e.z, pz - t * e.w);
    closestSq = min(closestSq, dot(diff, diff));
    float bz = e.y + e.w;
    if ((e.y > p.y) != (bz > p.y)) {
      if (abs(e.w) > 1e-12 && px < pz * (e.z / e.w)) inside = !inside;
    }
  }
  return (inside ? -1.0 : 1.0) * sqrt(closestSq);
}
#endif

#if defined(HAS_TEXT)
float distToText2D(int glyphOff, int glyphCnt, float strokeR, vec2 p) {
  float best = 1e5;
  for (int g = ZERO; g < glyphCnt; g++) {
    vec4 box = fetchExtra(glyphOff + g * 2);     // minX, maxX, minY, maxY
    float bx = p.x < box.x ? box.x - p.x : (p.x > box.y ? p.x - box.y : 0.0);
    float by = p.y < box.z ? box.z - p.y : (p.y > box.w ? p.y - box.w : 0.0);
    if (best > 0.0 && (bx * bx + by * by) >= best * best) continue;

    vec4 hdr = fetchExtra(glyphOff + g * 2 + 1); // segOff, segCnt
    int segOff = int(hdr.x + 0.5);
    int segCnt = int(hdr.y + 0.5);
    float minSq = 1e10;
    for (int k = ZERO; k < segCnt; k++) {
      vec4 seg = fetchExtra(segOff + k); // ax, ay, bax, bay
      vec2 pa = p - seg.xy;
      vec2 ba = seg.zw;
      float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-10), 0.0, 1.0);
      vec2 df = pa - ba * h;
      minSq = min(minSq, dot(df, df));
    }
    best = min(best, sqrt(minSq) - strokeR);
  }
  return best;
}
#endif

#if defined(HAS_CLAY)
// Eight hardware trilinear samples evaluate the exact linear C2 cubic B-spline (Ruijters / Sigg & Hadwiger).
// Must stay strictly linear across hardware trilinear taps so integer voxel planes are exact C2 with zero grid creases.
float sampleClayTricubic(sampler3D tex, vec3 sp, float halfE, float resF) {
  vec3 tc = clamp((sp / halfE) * 0.5 + 0.5, 0.0, 1.0) * (resF - 1.0);
  vec3 i = floor(tc);
  vec3 f = tc - i;
  vec3 f2 = f * f;
  vec3 f3 = f2 * f;

  vec3 invF = 1.0 - f;
  vec3 w0 = (1.0 / 6.0) * invF * invF * invF;
  vec3 w1 = (1.0 / 6.0) * (3.0 * f3 - 6.0 * f2 + 4.0);
  vec3 w3 = (1.0 / 6.0) * f3;

  vec3 g0 = w0 + w1;
  vec3 g1 = 1.0 - g0;
  float invRes = 1.0 / resF;
  // Hardware GL_CLAMP_TO_EDGE handles edge texel clamping automatically
  vec3 h0 = (i - 0.5 + (w1 / g0)) * invRes;
  vec3 h1 = (i + 1.5 + (w3 / g1)) * invRes;

  float c000 = texture(tex, vec3(h0.x, h0.y, h0.z)).r;
  float c100 = texture(tex, vec3(h1.x, h0.y, h0.z)).r;
  float c010 = texture(tex, vec3(h0.x, h1.y, h0.z)).r;
  float c110 = texture(tex, vec3(h1.x, h1.y, h0.z)).r;
  float c001 = texture(tex, vec3(h0.x, h0.y, h1.z)).r;
  float c101 = texture(tex, vec3(h1.x, h0.y, h1.z)).r;
  float c011 = texture(tex, vec3(h0.x, h1.y, h1.z)).r;
  float c111 = texture(tex, vec3(h1.x, h1.y, h1.z)).r;

  float c00 = mix(c000, c100, g1.x);
  float c10 = mix(c010, c110, g1.x);
  float c01 = mix(c001, c101, g1.x);
  float c11 = mix(c011, c111, g1.x);
  return mix(mix(c00, c10, g1.y), mix(c01, c11, g1.y), g1.z);
}
#endif

float evalPrimitiveLocal(
  int typeId, vec3 lp, vec3 sc, float roundR, float blendR, float hollow, float polish,
  vec4 r3, vec4 r4, int flags, int extraOff, int extraCnt, vec4 r11, vec2 bendDir, bool useTricubic
) {
  float dScale = 1.0;
#if defined(HAS_DEFORM)
  if ((flags & 4) != 0) {
    float bendRad = r3.y;
    if (abs(bendRad) > 0.005) {
      if (typeId == 9) {
        float k = bendRad / (2.0 * r4.x);
        float sg = k >= 0.0 ? 1.0 : -1.0;
        float R = 1.0 / abs(k);
        float rx = lp.x;
        float rz = R + sg * lp.z;
        lp.x = R * atan(rx, rz);
        lp.z = sg * (length(vec2(rx, rz)) - R);
      } else {
        float bc = bendDir.x, bs = bendDir.y;
        float u = lp.x * bc + lp.z * bs;
        float v = -lp.x * bs + lp.z * bc;
        float k = bendRad / (2.0 * r4.y);
        float sg = k >= 0.0 ? 1.0 : -1.0;
        float R = 1.0 / abs(k);
        float rx = R - sg * u;
        float ry = lp.y;
        lp.y = R * atan(ry, rx);
        float u2 = sg * (R - length(vec2(rx, ry)));
        lp.x = u2 * bc - v * bs;
        lp.z = u2 * bs + v * bc;
      }
    }
    float twistRad = r3.z;
    if (abs(twistRad) > 0.005) {
      float ang = (lp.y / (2.0 * r4.y)) * twistRad;
      float c = cos(ang), sn = sin(ang);
      lp.xz = vec2(c * lp.x - sn * lp.z, sn * lp.x + c * lp.z);
    }
    float taper = r3.x;
    if (abs(taper) > 1e-3) {
      float u = clamp(lp.y / r4.y, -1.25, 1.25);
      float f = max(0.18, 1.0 - taper * u);
      lp.x /= f;
      lp.z /= f;
      dScale *= min(f, 1.0);
    }
    dScale = min(dScale, r3.w);
  }
#endif

  float polRound = polish > 0.005 ? polish * 0.045 : 0.0;
  float d = 1e5;

  if (typeId == 0) {
    vec3 ip = lp / sc;
    float k0 = length(ip);
    if (k0 < 1e-6) {
      d = -min(sc.x, min(sc.y, sc.z));
    } else {
      float k1 = length(ip / sc);
      d = k0 * (k0 - 1.0) / max(k1, 1e-6);
    }
  } else if (typeId == 1) {
    float r = clamp(roundR + polRound, 0.0, min(sc.x, min(sc.y, sc.z)) * 0.95);
    vec3 q = abs(lp) - (sc - vec3(r));
    d = length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
  } else if (typeId == 2) {
    float rad = (sc.x + sc.z) * 0.5;
    float r = clamp(roundR + polRound, 0.0, min(rad, sc.y) * 0.9);
    vec2 q = vec2(length(lp.xz) - (rad - r), abs(lp.y) - (sc.y - r));
    d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
  } else if (typeId == 3) {
    float rad = (sc.x + sc.z) * 0.5;
    float h = max(sc.y - rad, 0.001);
    float py = lp.y - clamp(lp.y, -h, h);
    d = length(vec3(lp.x, py, lp.z)) - rad;
  } else if (typeId == 4) {
    float majorR = max(0.08, (sc.x + sc.z) * 0.5);
    float minorR = clamp(roundR > 0.01 ? roundR : majorR * 0.3, 0.03, majorR * 0.75);
    vec2 q = vec2(length(lp.xz) - majorR, lp.y);
    d = length(q) - minorR;
  } else if (typeId == 5) {
    float h = sc.y;
    float r1 = sc.x;
    float r2 = clamp(roundR, 0.01, 0.95) * sc.x;
    vec2 q = vec2(length(lp.xz), lp.y);
    vec2 k1 = vec2(r2, h);
    vec2 k2 = vec2(r2 - r1, 2.0 * h);
    vec2 ca = vec2(q.x - min(q.x, q.y < 0.0 ? r1 : r2), abs(q.y) - h);
    vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / max(dot(k2, k2), 1e-6), 0.0, 1.0);
    float sg = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
    d = sg * sqrt(min(dot(ca, ca), dot(cb, cb)));
  }
#if defined(HAS_TUBE)
  else if (typeId == 6) {
    if (extraCnt > 0) {
      vec4 b0 = fetchExtra(extraOff);
      vec4 b1 = fetchExtra(extraOff + 1);
      vec3 bMin = b0.xyz;
      vec3 bMax = vec3(b0.w, b1.x, b1.y);
      vec3 q = max(bMin - lp, lp - bMax);
      float boxD = length(max(q, 0.0));
      if (boxD > max(0.08, blendR + 0.03)) {
        d = boxD;
      } else {
        int baseSeg = extraOff + 2;
        for (int k = ZERO; k < extraCnt; k++) {
          vec4 s0 = fetchExtra(baseSeg + k * 2);
          vec4 s1 = fetchExtra(baseSeg + k * 2 + 1);
          vec3 pa = lp - s0.xyz;
          vec3 ba = s1.xyz;
          float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
          float rad = mix(s0.w, s1.w, h);
          d = min(d, length(pa - ba * h) - rad);
        }
      }
    }
  }
#endif
#if defined(HAS_OUTLINE)
  else if (typeId == 7) {
    if (extraCnt > 0) {
      vec3 bq = abs(lp) - vec3(r11.x, sc.y, r11.y);
      float boxD = length(max(bq, 0.0));
      if (boxD > 0.22) {
        d = boxD;
      } else {
        float rim = clamp(roundR + polRound, 0.0, min(sc.x, min(sc.y, sc.z)) * 0.95);
        float side = 1e5;
        for (int l = ZERO; l < extraCnt; l++) {
          vec4 lh = fetchExtra(extraOff + l);
          float ld = distToLoopEdges(int(lh.x + 0.5), int(lh.y + 0.5), lp.xz);
          if (lh.z > 0.5) side = max(side, -ld);
          else side = ld;
        }
        side += rim;
        float cap = abs(lp.y) - sc.y + rim;
        vec2 o = max(vec2(side, cap), 0.0);
        d = min(max(side, cap), 0.0) + length(o) - rim;
      }
    }
  }
#endif
#if defined(HAS_LATHE)
  else if (typeId == 8) {
    if (extraCnt > 0) {
      float rEval = length(lp.xz);
      float lSides = r11.x;
      if (lSides >= 3.0) {
        float sec = r11.y;
        float halfSec = sec * 0.5;
        float ang = atan(lp.z, lp.x);
        float rel = mod(ang + halfSec, sec) - halfSec;
        rEval *= cos(rel);
      }
      vec2 bq = vec2(rEval - r11.z, abs(lp.y) - r11.w);
      float boxD = length(max(bq, 0.0));
      if (boxD > 0.22) {
        d = boxD;
      } else {
        d = distToLoopEdges(extraOff, extraCnt, vec2(rEval, lp.y));
      }
    }
  }
#endif
#if defined(HAS_TEXT)
  else if (typeId == 9) {
    if (extraCnt > 0) {
      vec3 bq = abs(lp) - vec3(r11.y, r11.z, sc.z);
      float boxD = length(max(bq, 0.0));
      if (boxD > max(0.06, blendR + 0.025)) {
        d = boxD;
      } else {
        float strokeR = r11.x;
        float rim = clamp(roundR + polRound * 0.4, 0.0, min(sc.z * 0.85, strokeR * 0.85));
        float side = distToText2D(extraOff, extraCnt, strokeR, lp.xy) + rim;
        float cap = abs(lp.z) - sc.z + rim;
        vec2 o = max(vec2(side, cap), 0.0);
        d = min(max(side, cap), 0.0) + length(o) - rim;
      }
    }
  }
#endif
#if defined(HAS_CLAY)
  else if (typeId == 10) {
    vec3 sp = lp / sc;
    float minSc = min(sc.x, min(sc.y, sc.z));
    float halfE = max(r11.y, 0.05);
    float resF = max(r11.z, 32.0);
    float occE = clamp(r11.w > 0.05 ? r11.w : halfE, 0.05, halfE);
    vec3 qOcc = abs(sp) - vec3(occE);
    float occD = length(max(qOcc, 0.0));
    if (occD > 0.05) {
      d = occD * minSc;
    } else {
      vec3 qFull = abs(sp) - vec3(halfE);
      float fullBoxD = length(max(qFull, 0.0));
      float vd;
      if (useTricubic && fullBoxD <= 0.0) {
        // Pure 8-tap C2 Tricubic B-Spline (ZERO wasted trilinear pre-fetch!)
        vd = (r11.x < 0.5)
          ? sampleClayTricubic(uClayTex0, sp, halfE, resF)
          : sampleClayTricubic(uClayTex1, sp, halfE, resF);
      } else {
        // Fast 1-tap hardware trilinear for empty-space marching, AO, and material queries
        vec3 norm = clamp((sp / halfE) * 0.5 + 0.5, 0.0, 1.0);
        vec3 uvw = (norm * (resF - 1.0) + 0.5) / resF;
        vd = (r11.x < 0.5) ? texture(uClayTex0, uvw).r : texture(uClayTex1, uvw).r;
      }
      d = (fullBoxD > 0.0 ? (fullBoxD + max(vd, 0.0)) : vd) * minSc;
    }
  }
#endif

  if (hollow > 0.004) {
    float halfT = hollow * 0.5;
    d = abs(d + halfT) - halfT;
  }
  return d * dScale;
}

// Unified single-call-site evaluator: returns SDF distance, optional PBR material, and clay voxel pitch
float evalSceneUnified(vec3 wp, bool wantMat, bool applySlice, bool useTricubic, out vec3 outCol, out float outRough, out float outMetal, out float outClayStep) {
  float d = 1e5;
  float pol = 0.0;
  vec3 col = vec3(0.82, 0.80, 0.76);
  float rough = 0.5;
  float metal = 0.0;
  float clayStep = 0.0;

  for (int i = ZERO; i < uShapeCount; i++) {
    vec4 r0 = fetchShape(i, 0);
    int opId = int(r0.y + 0.5);
    vec4 r2 = fetchShape(i, 2);
    float sp = r2.w;

    if (!wantMat) {
      vec4 bs = fetchShape(i, 9);
      float dBound = length(wp - bs.xyz) - bs.w;
      if (opId == 0) {
        float kPre = max(r2.y, sp * 0.085);
        if (d < 1e4 && dBound > d + kPre + 0.02) continue;
      } else if (opId == 1) {
        if (d > 1e4) continue;
        float kPre = max(r2.y, max(pol, sp) * 0.11);
        if (dBound > 0.0 && dBound > max(0.0, -d) + kPre + 0.02) continue;
      } else {
        if (d > 1e4) continue;
      }
    } else if (opId != 0 && d > 1e4) {
      continue;
    }

    vec4 r1 = fetchShape(i, 1);
    vec4 r4 = fetchShape(i, 4);
    vec4 r5 = fetchShape(i, 5);
    vec4 r6 = fetchShape(i, 6);
    vec4 r7 = fetchShape(i, 7);
    vec4 r8 = fetchShape(i, 8);
    int typeId = int(r0.x + 0.5);
    int flags = int(r5.w + 0.5);

#if defined(HAS_DEFORM)
    vec4 r3 = ((flags & 4) != 0) ? fetchShape(i, 3) : vec4(0.0, 0.0, 0.0, 1.0);
    vec2 bendDir = ((flags & 4) != 0) ? fetchShape(i, 12).xy : vec2(1.0, 0.0);
#else
    vec4 r3 = vec4(0.0, 0.0, 0.0, 1.0);
    vec2 bendDir = vec2(1.0, 0.0);
#endif
    bool needExtra = (typeId >= 6 && typeId <= 9);
    vec4 r10 = (wantMat || needExtra) ? fetchShape(i, 10) : vec4(0.5, 0.0, 0.0, 0.0);
    vec4 r11 = (typeId >= 7) ? fetchShape(i, 11) : vec4(0.0);

    float signedRep = r4.w;
    float repAbs = abs(signedRep);
    bool isLineRep = signedRep < -1.5;
    bool isRingRep = signedRep > 1.5;

    vec3 pos = vec3(r0.z, r0.w, r1.x);
    vec3 sc = r1.yzw;
    mat3 invRot = mat3(
      r6.x, r7.x, r8.x,
      r6.y, r7.y, r8.y,
      r6.z, r7.z, r8.z
    );
    int extraOff = int(r10.z + 0.5);
    int extraCnt = int(r10.w + 0.5);

    vec3 p = wp;
    if (isRingRep) {
      float ang = atan(p.z, p.x);
      float sec = r5.y;
      float halfSec = sec * 0.5;
      float baseAng = r5.z;
      float rel = mod(ang - baseAng + halfSec, sec) - halfSec;
      float folded = baseAng + rel;
      float rr = length(p.xz);
      p.x = cos(folded) * rr;
      p.z = sin(folded) * rr;
    }

    float sd = 1e5;
    int passes = ((flags & 1) != 0) ? 2 : 1;
    for (int mPass = ZERO; mPass < passes; mPass++) {
      vec3 mp = (mPass == 1) ? vec3(-p.x, p.y, p.z) : p;
      vec3 lp = invRot * (mp - pos);
      if (isLineRep) {
        float halfSpan = (repAbs - 1.0) * 0.5;
        float id = clamp(floor(lp.x / r5.x + halfSpan + 0.5), 0.0, repAbs - 1.0);
        lp.x -= (id - halfSpan) * r5.x;
      }
      float dp = evalPrimitiveLocal(typeId, lp, sc, r2.x, r2.y, r2.z, r2.w, r3, r4, flags, extraOff, extraCnt, r11, bendDir, useTricubic);
      sd = min(sd, dp);
    }

    vec3 sCol = vec3(r6.w, r7.w, r8.w);
    float sRough = r10.x;
    float sMetal = r10.y;
#if defined(HAS_CLAY)
    float sClayStep = (typeId == 10) ? ((2.0 * max(r11.y, 0.05) / max(r11.z - 1.0, 1.0)) * min(sc.x, min(sc.y, sc.z))) : 0.0;
#else
    float sClayStep = 0.0;
#endif

    if (opId == 0) {
      if (d > 1e4) {
        d = sd; pol = sp; clayStep = sClayStep;
        if (wantMat) { col = sCol; rough = sRough; metal = sMetal; }
      } else {
        float k = max(r2.y, sp * 0.085);
        if (k > 1e-4) {
          float h = clamp(0.5 + 0.5 * (sd - d) / k, 0.0, 1.0);
          d = mix(sd, d, h) - k * h * (1.0 - h);
          float w = 1.0 - h;
          pol += (sp - pol) * w;
          clayStep = mix(clayStep, sClayStep, w);
          if (wantMat) {
            col = mix(col, sCol, w);
            rough = mix(rough, sRough, w);
            metal = mix(metal, sMetal, w);
          }
        } else if (sd < d) {
          d = sd; pol = sp; clayStep = sClayStep;
          if (wantMat) { col = sCol; rough = sRough; metal = sMetal; }
        }
      }
    } else if (opId == 1) {
      float effPol = max(pol, sp);
      float k = max(r2.y, effPol * 0.11);
      if (k > 1e-4) {
        float h = clamp(0.5 - 0.5 * (d + sd) / k, 0.0, 1.0);
        d = mix(d, -sd, h) + k * h * (1.0 - h);
        clayStep = max(clayStep, sClayStep * h);
        if (wantMat && h > 0.25) {
          float cw = clamp((h - 0.25) * 1.33, 0.0, 1.0);
          col = mix(col, sCol, cw);
          rough = mix(rough, sRough, cw);
          metal = mix(metal, sMetal, cw);
        }
        if (sp > pol && h > 0.05) pol += (sp - pol) * min(1.0, h * 2.0);
      } else if (-sd > d) {
        d = -sd;
        clayStep = sClayStep;
        if (wantMat) { col = sCol; rough = sRough; metal = sMetal; }
        if (sp > pol) pol = sp;
      }
    } else {
      float effPol = max(pol, sp);
      float k = max(r2.y, effPol * 0.11);
      if (k > 1e-4) {
        float h = clamp(0.5 - 0.5 * (sd - d) / k, 0.0, 1.0);
        d = mix(sd, d, h) + k * h * (1.0 - h);
        float w = 1.0 - h;
        clayStep = mix(clayStep, sClayStep, w);
        if (wantMat) {
          col = mix(col, sCol, w);
          rough = mix(rough, sRough, w);
          metal = mix(metal, sMetal, w);
        }
        if (sp > pol) pol += (sp - pol) * w;
      } else if (sd > d) {
        d = sd;
        clayStep = sClayStep;
        if (wantMat) { col = sCol; rough = sRough; metal = sMetal; }
        if (sp > pol) pol = sp;
      }
    }
  }

  if (applySlice && uSliceEnabled == 1) {
    d = max(d, wp.y - uSliceY);
  }
  outCol = col;
  outRough = rough;
  outMetal = metal;
  outClayStep = clayStep;
  return d;
}

// Identical PBR Studio lighting & ACES Filmic tone mapping as StudioRenderer MESH_FS
vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

float D_GGX(float NdotH, float r) {
  float a = r * r;
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-5);
}

float G_SchlickGGX(float NdotV, float r) {
  float k = ((r + 1.0) * (r + 1.0)) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

vec3 fresnelSchlick(float cosT, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRough(float cosT, vec3 F0, float rough) {
  return F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 lightCol, vec3 albedo, float rough, float metal, vec3 F0) {
  vec3 H = normalize(V + L);
  float NdotL = max(dot(N, L), 0.0);
  if (NdotL <= 0.0) return vec3(0.0);
  float NdotV = max(dot(N, V), 0.001);
  float NdotH = max(dot(N, H), 0.0);
  float HdotV = max(dot(H, V), 0.0);
  float D = D_GGX(NdotH, rough);
  float G = G_SchlickGGX(NdotV, rough) * G_SchlickGGX(NdotL, rough);
  vec3 F = fresnelSchlick(HdotV, F0);
  vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
  return (kD * albedo / PI + spec) * lightCol * NdotL;
}

vec3 studioEnv(vec3 R, float rough) {
  float t = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 ground = vec3(0.07, 0.075, 0.085);
  vec3 horizon = vec3(0.24, 0.26, 0.30);
  vec3 zenith = vec3(0.42, 0.46, 0.54);
  vec3 base = mix(ground, mix(horizon, zenith, smoothstep(0.45, 1.0, t)), smoothstep(0.0, 0.52, t));
  float box1 = smoothstep(0.55 - rough * 0.3, 0.96, dot(R, normalize(vec3(0.65, 0.72, 0.55))));
  float box2 = smoothstep(0.60 - rough * 0.3, 0.95, dot(R, normalize(vec3(-0.75, 0.45, -0.45))));
  base += vec3(1.15, 1.06, 0.95) * box1 * (1.0 - rough * 0.75);
  base += vec3(0.45, 0.60, 0.85) * box2 * (1.0 - rough * 0.7);
  return base;
}

vec2 intersectAABB(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
  vec3 safeRd = mix(rd, vec3(1e-6), lessThan(abs(rd), vec3(1e-6)));
  vec3 invD = 1.0 / safeRd;
  vec3 t0 = (bMin - ro) * invD;
  vec3 t1 = (bMax - ro) * invD;
  vec3 tMin = min(t0, t1);
  vec3 tMax = max(t0, t1);
  float tNear = max(max(tMin.x, tMin.y), tMin.z);
  float tFar = min(min(tMax.x, tMax.y), tMax.z);
  return vec2(tNear, tFar);
}

void main() {
  if (uShapeCount <= 0) discard;

  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 ro = uCamPos;
  vec3 rd = normalize(uCamFwd + uCamRight * (ndc.x * uAspect * uTanHalfFov) + uCamUp * (ndc.y * uTanHalfFov));

  vec3 sMin = uSceneMin;
  vec3 sMax = uSceneMax;
  if (uSliceEnabled == 1) {
    sMax.y = min(sMax.y, uSliceY + 0.02);
    if (sMax.y < sMin.y) discard;
  }

  vec2 boxHit = intersectAABB(ro, rd, sMin, sMax);
  if (boxHit.y < max(boxHit.x, 0.05)) discard;

  float t = max(0.05, boxHit.x);
  float tEnd = min(boxHit.y, 78.0);
  float prevT = t;
  float prevD = 1e5;

  bool hit = false;
  vec3 hitPos = vec3(0.0);
  float epsN = 0.0005;
  vec3 N = vec3(0.0, 1.0, 0.0);
  float occ = 0.0;
  float rawDistAtHit = 0.0;
  vec3 matCol = vec3(0.82, 0.80, 0.76);
  float matRough = 0.5;
  float matMetal = 0.0;

#if defined(HAS_CLAY)
  // A single unmodified clay shape can be traced entirely in local coordinates.
  bool ranFastClay = false;
  if (uShapeCount == 1 && uSliceEnabled == 0) {
    vec4 fr0 = fetchShape(0, 0);
    vec4 fr2 = fetchShape(0, 2);
    vec4 fr4 = fetchShape(0, 4);
    vec4 fr5 = fetchShape(0, 5);
    vec4 fr11 = fetchShape(0, 11);
    if (int(fr0.x + 0.5) == 10 && int(fr0.y + 0.5) == 0 && (int(fr5.w + 0.5) & 5) == 0 && abs(fr4.w) <= 1.5 && fr2.z <= 0.004 && fr11.x < 0.5) {
      ranFastClay = true;
      vec4 fr1 = fetchShape(0, 1);
      vec4 fr6 = fetchShape(0, 6);
      vec4 fr7 = fetchShape(0, 7);
      vec4 fr8 = fetchShape(0, 8);
      vec4 fr10 = fetchShape(0, 10);

      vec3 pos = vec3(fr0.z, fr0.w, fr1.x);
      vec3 sc = max(fr1.yzw, vec3(1e-5));
      float minSc = min(sc.x, min(sc.y, sc.z));
      vec3 invSc = 1.0 / sc;
      mat3 invRot = mat3(
        fr6.x, fr7.x, fr8.x,
        fr6.y, fr7.y, fr8.y,
        fr6.z, fr7.z, fr8.z
      );

      float halfE = max(fr11.y, 0.05);
      float resF = max(fr11.z, 32.0);
      float cellH = (2.0 * halfE) / max(resF - 1.0, 1.0);

      vec3 spRo = (invRot * (ro - pos)) * invSc;
      vec3 spRd = (invRot * rd) * invSc;
      float spRdLen = max(length(spRd), 1e-5);
      float invSpRdLen = 1.0 / spRdLen;

      if (uClaySolidMin.x > uClaySolidMax.x) discard;
      vec2 occHit = intersectAABB(spRo, spRd, max(uClaySolidMin, vec3(-halfE)), min(uClaySolidMax, vec3(halfE)));
      float ft = max(0.05, occHit.x);
      float ftEnd = min(occHit.y, 78.0);
      if (ftEnd < ft) discard;

      float uvScale = (resF - 1.0) / (2.0 * halfE * resF);
      vec3 uvRo = spRo * uvScale + vec3(0.5);
      vec3 uvRd = spRd * uvScale;
      // Separated Lockstep Fast Path:
      //  Phase 1: Pure 1-tap hardware trilinear empty-space march (ZERO tricubic in loop -> full GPU occupancy!).
      //  Phase 2: Tight near-surface C2 tricubic bracket search (1 call site; supports grazing past limbs).
      //  Phase 3: Separate 4-step secant/bisection root polish AFTER the march loop (only on hit pixels!).
      float initG = texture(uClayTex0, uvRo + uvRd * ft).r;
      bool startedInside = initG < 0.0;
      if (abs(initG) < cellH * 1.1) {
        startedInside = sampleClayTricubic(uClayTex0, spRo + spRd * ft, halfE, resF) < 0.0;
      }
      bool bracketed = false;
      float lo = ft, hi = ft, loD = 1.0, hiD = -1.0;

      for (int pass = ZERO; pass < 8 && ft < ftEnd && !bracketed; pass++) {
        // Phase 1: Ultra-fast 1-tap trilinear jump through empty air
        float prevT = ft;
        float prevG = initG;
        bool nearSurf = false;
        bool trilCrossed = false;
        for (int m = ZERO; m < 140 && ft < ftEnd; m++) {
          float g = texture(uClayTex0, uvRo + uvRd * ft).r;
          if ((g < 0.0) != startedInside) {
            nearSurf = true;
            trilCrossed = true;
            break;
          }
          if (abs(g) < cellH * 0.90) {
            nearSurf = true;
            break;
          }
          prevT = ft;
          prevG = g;
          // Cap empty-air stride at 1.40*cellH inside the tight solid AABB so rays never leap over thin 3mm needles!
          float stepSp = clamp(abs(g) * 0.72, cellH * 0.32, cellH * 1.40);
          float nextT = min(ftEnd, ft + stepSp * invSpRdLen);
          if (nextT <= ft) break;
          ft = nextT;
        }
        if (!nearSurf) {
          if (ft >= ftEnd) break;
          continue;
        }

        // Phase 2: Lockstep near-surface C2 tricubic search.
        // If trilinear already crossed zero, back up at most 1.15 voxels to bracket cleanly;
        // otherwise start right at ft where |g| < 0.90*cellH!
        float cT = trilCrossed ? max(prevT, ft - cellH * 1.15 * invSpRdLen) : ft;
        float prevC = sampleClayTricubic(uClayTex0, spRo + spRd * cT, halfE, resF);
        if ((prevC < 0.0) != startedInside) {
          lo = max(max(0.05, occHit.x), prevT);
          hi = cT;
          loD = (prevG < 0.0) == startedInside ? prevG : (startedInside ? -cellH * 0.5 : cellH * 0.5);
          hiD = prevC;
          bracketed = true;
          break;
        }
        for (int n = ZERO; n < 40 && cT < ftEnd; n++) {
          float minNear = cellH * (0.14 + float(n) * 0.02 + float(pass) * 0.08);
          float stepC = clamp(abs(prevC) * 0.65, minNear, cellH * 1.45);
          float nextT = min(ftEnd, cT + stepC * invSpRdLen);
          if (nextT <= cT) { cT = ftEnd; break; }
          float c = sampleClayTricubic(uClayTex0, spRo + spRd * nextT, halfE, resF);
          if ((c < 0.0) != startedInside) {
            lo = cT; hi = nextT; loD = prevC; hiD = c;
            bracketed = true;
            break;
          }
          bool receding = abs(c) > abs(prevC);
          cT = nextT;
          prevC = c;
          // Return to Phase 1 trilinear ONLY when BOTH cubic AND trilinear are safely back in open air
          // (prevents Phase 1 <-> Phase 2 ping-pong discard holes along pulled limbs & sharp creases!).
          if (receding && abs(c) > cellH * 1.25 && (c < 0.0) == startedInside) {
            float gExit = texture(uClayTex0, uvRo + uvRd * cT).r;
            if ((gExit < 0.0) == startedInside && abs(gExit) > cellH * 1.05) {
              break;
            }
          }
        }
        ft = cT;
      }

      // Safety catch-up: if an extreme grazing ray exhausted all 8 passes while still inside solid AABB,
      // scan remaining distance with cheap 1-tap trilinear so solid clay behind limbs NEVER discards to black!
      if (!bracketed && ft < ftEnd) {
        float prevT = ft;
        float prevG = texture(uClayTex0, uvRo + uvRd * ft).r;
        for (int s = ZERO; s < 96 && ft < ftEnd; s++) {
          float stepSp = clamp(abs(prevG) * 0.72, cellH * 0.45, cellH * 1.40);
          float nextT = min(ftEnd, ft + stepSp * invSpRdLen);
          if (nextT <= ft) break;
          float g = texture(uClayTex0, uvRo + uvRd * nextT).r;
          if ((g < 0.0) != startedInside) {
            lo = prevT; hi = nextT; loD = prevG; hiD = g;
            bracketed = true;
            break;
          }
          prevT = nextT; prevG = g; ft = nextT;
        }
      }

      if (!bracketed) discard;

      // Phase 3: Exact C2 tricubic secant/bisection root polish (OUTSIDE the march loops!)
      for (int k = 0; k < 4; k++) {
        float w = clamp(abs(loD) / max(abs(loD) + abs(hiD), 1e-12), 0.15, 0.85);
        float mid = mix(lo, hi, w);
        float md = sampleClayTricubic(uClayTex0, spRo + spRd * mid, halfE, resF);
        if (abs(md) < cellH * 0.001) { lo = mid; hi = mid; break; }
        if ((md < 0.0) == startedInside) { lo = mid; loD = md; }
        else { hi = mid; hiD = md; }
      }
      ft = mix(lo, hi, abs(loD) / max(abs(loD) + abs(hiD), 1e-12));
      hit = true;

      // Estimate the normal on the same cubic field used to locate the surface.
      hitPos = ro + rd * ft;
      vec3 hitSp = spRo + spRd * ft;
      float epsSpN = max(0.00045, max(ft * 0.00055 * spRdLen, cellH * 0.25));
      float d0 = sampleClayTricubic(uClayTex0, hitSp + vec3( epsSpN, -epsSpN, -epsSpN) * 0.5773, halfE, resF);
      float d1 = sampleClayTricubic(uClayTex0, hitSp + vec3(-epsSpN, -epsSpN,  epsSpN) * 0.5773, halfE, resF);
      float d2 = sampleClayTricubic(uClayTex0, hitSp + vec3(-epsSpN,  epsSpN, -epsSpN) * 0.5773, halfE, resF);
      float d3 = sampleClayTricubic(uClayTex0, hitSp + vec3( epsSpN,  epsSpN,  epsSpN) * 0.5773, halfE, resF);
      vec3 gradSp = vec3(d0 - d1 - d2 + d3, -d0 - d1 + d2 + d3, -d0 + d1 - d2 + d3);
      vec3 gradW = transpose(invRot) * (gradSp * invSc);
      float nLen = length(gradW);
      N = (nLen > 1e-5) ? (gradW / nLen) : -rd;
      if (startedInside && nLen > 1e-5) N = -N;
      float ndv = dot(N, -rd);
      if (ndv < 0.06) N = normalize(N + rd * (ndv - 0.06));

      // Phase 4: Lockstep 3-tap fast trilinear AO + pre-fetched material
      if (uShadingMode != 2) {
        vec3 nSp = (invRot * N) * invSc;
        float aoScaF = 1.0;
        for (int a = 0; a < 3; a++) {
          float aoH = 0.06 + 0.09 * float(a);
          vec3 pAo = hitSp + nSp * aoH;
          vec3 qFull = abs(pAo) - vec3(halfE);
          float fullD = length(max(qFull, 0.0));
          float vd = texture(uClayTex0, pAo * uvScale + vec3(0.5)).r;
          // Invert per-texel far-air compression so AO reads true Euclidean distance in open air
          float aoLo = cellH * 1.40;
          float aoSpan = cellH * 1.80;
          if (vd > aoLo) {
            float u = min(0.92, (vd - aoLo) / aoSpan);
            vd = aoLo + aoSpan * (u / (1.0 - u));
          }
          float dWorld = (fullD > 0.0 ? (fullD + max(vd, 0.0)) : vd) * minSc;
          occ += max(0.0, aoH - dWorld) * aoScaF;
          aoScaF *= 0.65;
        }
        matCol = vec3(fr6.w, fr7.w, fr8.w);
        matRough = fr10.x;
        matMetal = fr10.y;
      }
    }
  }
  if (!ranFastClay)
#endif
  {
  // Unified Single-Call-Site State Machine (multi-shape, booleans, Mirror X, deform, slice):
  int stage = 0;
  int subStep = 0;
  bool haveSample = false;
  bool exitHit = false;
  float bisLo = t, bisHi = t;
  float dLo = 1.0, dHi = -1.0;
  float hitClayStep = 0.0;
  float hitD = 0.0;
  vec3 normAcc = vec3(0.0);
  float aoSca = 1.0;

#ifdef HAS_CLAY
  const int marchLimit = 176;
#else
  const int marchLimit = 96;
#endif
  for (int iter = ZERO; iter < marchLimit + 20; iter++) {
    if (stage == 0 && iter >= marchLimit) break;

    vec3 evalP;
    bool wantMat = false;
    bool applySlice = true;
#ifdef HAS_CLAY
    // Pure 1-tap hardware trilinear during stage 0 march (8x faster!); exact 8-tap C2 tricubic for hit polish & normals!
    bool useTricubic = (stage == 1 || stage == 2);
#else
    bool useTricubic = false;
#endif
    float evalT = t;
    vec3 tetE = vec3(0.0);
    float aoH = 0.0;

    if (stage == 0) {
      evalP = ro + rd * t;
    } else if (stage == 1) {
      float w = abs(dLo) / max(abs(dLo) + abs(dHi), 1e-12);
      evalT = mix(bisLo, bisHi, clamp(w, 0.15, 0.85));
      evalP = ro + rd * evalT;
    } else if (stage == 2) {
      if (hitClayStep > 0.0) {
        // 3-tap forward difference on C2 Tricubic (saves 8 3D texture fetches per hit pixel!)
        tetE = (subStep == 0) ? vec3(1.0, 0.0, 0.0) : ((subStep == 1) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
      } else {
        tetE = 0.5773 * (2.0 * vec3(float(((subStep + 3) >> 1) & 1), float((subStep >> 1) & 1), float(subStep & 1)) - 1.0);
      }
      evalP = hitPos + tetE * epsN;
    } else if (stage == 3) {
      aoH = 0.06 + 0.09 * float(subStep);
      evalP = hitPos + N * aoH;
    } else {
      evalP = hitPos;
      wantMat = true;
      applySlice = false;
    }

    vec3 tmpCol;
    float tmpRough, tmpMetal, tmpClayStep;
    float d = evalSceneUnified(evalP, wantMat, applySlice, useTricubic, tmpCol, tmpRough, tmpMetal, tmpClayStep);

    if (stage == 0) {
      float eps = max(0.00025, t * 0.00042);
      if (haveSample && (d < 0.0) != (prevD < 0.0)) {
        bisLo = max(0.05, prevT - tmpClayStep * 0.35);
        bisHi = min(tEnd, t + tmpClayStep * 0.45);
        dLo = prevD; dHi = d;
        exitHit = prevD < 0.0;
        subStep = 0;
        stage = 1;
#ifndef HAS_CLAY
      } else if (d >= 0.0 && d < eps) {
        hit = true;
        hitPos = evalP;
        hitD = d;
        epsN = max(0.00045, t * 0.00055);
        subStep = 0;
        stage = 2;
#endif
      } else {
        haveSample = true;
        prevT = t;
        prevD = d;
        float stride = max(abs(d) * 0.85, eps * 0.85);
#ifdef HAS_CLAY
        if (tmpClayStep > 0.0 && abs(d) <= 8.01 * tmpClayStep) {
          float minNear = tmpClayStep * (0.18 + float(iter) * 0.008);
          stride = clamp(abs(d) * 0.70, minNear, tmpClayStep * 1.45);
        }
#endif
        t = min(t + stride, tEnd);
        if (t <= prevT) break;
      }
    } else if (stage == 1) {
      if ((d < 0.0) == (dLo < 0.0)) { bisLo = evalT; dLo = d; }
      else { bisHi = evalT; dHi = d; }
      subStep++;
      if (abs(d) < 0.00008 || subStep >= 5) {
        t = evalT;
        hit = true;
        hitPos = evalP;
        hitD = d;
        hitClayStep = tmpClayStep;
        epsN = max(0.00045, max(t * 0.00055, tmpClayStep * 0.28));
        subStep = 0;
        stage = 2;
      }
    } else if (stage == 2) {
      int nTaps = (hitClayStep > 0.0) ? 3 : 4;
      normAcc += tetE * ((hitClayStep > 0.0) ? (d - hitD) : d);
      subStep++;
      if (subStep >= nTaps) {
        float nLen = length(normAcc);
        N = (nLen > 1e-5) ? (normAcc / nLen) : -rd;
        if (exitHit && nLen > 1e-5) N = -N;
        // Project grazing normals gently into view hemisphere instead of flipping to pitch-black backside!
        float ndv = dot(N, -rd);
        if (ndv < 0.06) N = normalize(N + rd * (ndv - 0.06));
        if (uShadingMode == 2 && uSliceEnabled == 0) break;
        subStep = 0;
        stage = 3;
      }
    } else if (stage == 3) {
      occ += max(0.0, aoH - d) * aoSca;
      aoSca *= 0.65;
      subStep++;
      if (subStep >= 3) {
        if (uShapeCount == 1 && uSliceEnabled == 0) {
          vec4 mr6 = fetchShape(0, 6);
          vec4 mr7 = fetchShape(0, 7);
          vec4 mr8 = fetchShape(0, 8);
          vec4 mr10 = fetchShape(0, 10);
          matCol = vec3(mr6.w, mr7.w, mr8.w);
          matRough = mr10.x;
          matMetal = mr10.y;
          break;
        }
        stage = 4;
      }
    } else {
      rawDistAtHit = d;
      matCol = tmpCol;
      matRough = tmpRough;
      matMetal = tmpMetal;
      break;
    }
  }
  } // end general state machine

  if (!hit) discard;

  vec4 clipPos = uViewProj * vec4(hitPos, 1.0);
  gl_FragDepth = (clipPos.z / clipPos.w) * 0.5 + 0.5;

  bool isSliceCap = (uSliceEnabled == 1) && (abs(hitPos.y - uSliceY) < epsN * 3.5) && (rawDistAtHit < epsN * 2.0);
  if (isSliceCap) N = vec3(0.0, 1.0, 0.0);

  if (uShadingMode == 2) {
    fragColor = vec4(N * 0.5 + 0.5, 1.0);
    return;
  }

  if (isSliceCap) {
    float rim = 1.0 - smoothstep(0.0, 0.022, abs(rawDistAtHit));
    vec3 cutCol = mix(vec3(0.24, 0.27, 0.34), vec3(0.96, 0.62, 0.18), rim * 0.88);
    fragColor = vec4(cutCol, 1.0);
    return;
  }

  vec3 V = -rd;
  vec3 albedo = uShadingMode == 1 ? toLinear(vec3(0.76, 0.47, 0.36)) : toLinear(matCol);
  float rough = uShadingMode == 1 ? 0.52 : clamp(matRough, 0.06, 0.98);
  float metal = uShadingMode == 1 ? 0.02 : clamp(matMetal, 0.0, 1.0);
  vec3 F0 = mix(vec3(0.04), albedo, metal);

  vec3 Lo = vec3(0.0);
  Lo += evalLight(N, V, normalize(vec3(0.65, 0.82, 0.55)), vec3(2.55, 2.42, 2.26), albedo, rough, metal, F0);
  Lo += evalLight(N, V, normalize(vec3(-0.75, 0.35, 0.45)), vec3(0.85, 1.02, 1.32), albedo, rough, metal, F0);
  Lo += evalLight(N, V, normalize(vec3(-0.20, 0.55, -0.85)), vec3(1.10, 1.02, 0.96), albedo, rough, metal, F0);

  vec3 R = reflect(-V, N);
  float NdotV = max(dot(N, V), 0.06);
  vec3 Fenv = fresnelSchlickRough(NdotV, F0, rough);
  vec3 envSpec = studioEnv(R, rough) * Fenv * (1.0 - rough * 0.72);
  vec3 envDiff = studioEnv(N, 0.9) * albedo * (1.0 - metal) * 0.36;

  float sdfAO = clamp(1.0 - occ * 1.45, 0.52, 1.0);
  float floorAO = mix(0.68, 1.0, smoothstep(-0.02, 0.38, hitPos.y));
  vec3 color = (Lo * mix(0.72, 1.0, sdfAO) + (envDiff + envSpec) * sdfAO) * floorAO;

  // ACES Filmic tone mapping + gamma
  color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
  color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));

  if (uSliceEnabled == 1) {
    float rim = 1.0 - smoothstep(0.0, 0.015, abs(uSliceY - hitPos.y));
    color = mix(color, vec3(0.96, 0.62, 0.18), rim * 0.9);
  }

  fragColor = vec4(color, 1.0);
}
`;
}

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'Raymarch shader compile error';
    gl.deleteShader(sh);
    throw new Error(log);
  }
  return sh;
}

export class SdfRaymarcher {
  constructor(gl) {
    this.gl = gl;
    this.ready = false;
    this.supported = false;
    this.shapeCount = 0;
    this.featureMask = 0;
    this.sceneMin = [0, 0, 0];
    this.sceneMax = [0, 0, 0];
    this.programs = new Map(); // featureMask -> { prog, loc }
    this.activeEntry = null;
    this.claySlotMeta = [null, null];
    this._clayUploadBuf = new Float32Array(0);
    this._fbo = null;
    this._fboColor = null;
    this._fboDepth = null;
    this._fboW = 0;
    this._fboH = 0;
    this._fboFailed = false;
    this._compProg = null;
    this._compLoc = null;

    try {
      this.vs = compileShader(gl, gl.VERTEX_SHADER, RM_VS);
      this.vao = gl.createVertexArray();
      this.shapeTex = gl.createTexture();
      this.extraTex = gl.createTexture();
      for (const tex of [this.shapeTex, this.extraTex]) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      }
      gl.bindTexture(gl.TEXTURE_2D, null);

      // Initialize 2 WebGL2 3D textures (universal half-bandwidth R16F + hardware trilinear filtering)
      // holding one-sided shrinkage-compensated SDF values (zero RG16F driver quirks, 2x less VRAM/bandwidth!).
      this.clayTex = [gl.createTexture(), gl.createTexture()];
      const dummy1 = new Float32Array([10.0]);
      for (let s = 0; s < MAX_GPU_CLAY; s++) {
        gl.bindTexture(gl.TEXTURE_3D, this.clayTex[s]);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.R16F, 1, 1, 1, 0, gl.RED, gl.FLOAT, dummy1);
      }
      gl.bindTexture(gl.TEXTURE_3D, null);
      this.ready = true;
    } catch (err) {
      console.warn('GPU SDF Raymarcher unavailable, using CPU mesh fallback:', err);
      this.ready = false;
    }
  }

  _getProgram(mask) {
    const cached = this.programs.get(mask);
    if (cached) return cached;
    const gl = this.gl;
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, buildFragmentShader(mask));
    const prog = gl.createProgram();
    gl.attachShader(prog, this.vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || 'Raymarch link error';
      gl.deleteProgram(prog);
      throw new Error(log);
    }
    const entry = {
      prog,
      loc: {
        uShapeTex: gl.getUniformLocation(prog, 'uShapeTex'),
        uExtraTex: gl.getUniformLocation(prog, 'uExtraTex'),
        uClayTex0: gl.getUniformLocation(prog, 'uClayTex0'),
        uClayTex1: gl.getUniformLocation(prog, 'uClayTex1'),
        uClaySolidMin: gl.getUniformLocation(prog, 'uClaySolidMin'),
        uClaySolidMax: gl.getUniformLocation(prog, 'uClaySolidMax'),
        uShapeCount: gl.getUniformLocation(prog, 'uShapeCount'),
        uViewProj: gl.getUniformLocation(prog, 'uViewProj'),
        uCamPos: gl.getUniformLocation(prog, 'uCamPos'),
        uCamRight: gl.getUniformLocation(prog, 'uCamRight'),
        uCamUp: gl.getUniformLocation(prog, 'uCamUp'),
        uCamFwd: gl.getUniformLocation(prog, 'uCamFwd'),
        uTanHalfFov: gl.getUniformLocation(prog, 'uTanHalfFov'),
        uAspect: gl.getUniformLocation(prog, 'uAspect'),
        uSceneMin: gl.getUniformLocation(prog, 'uSceneMin'),
        uSceneMax: gl.getUniformLocation(prog, 'uSceneMax'),
        uShadingMode: gl.getUniformLocation(prog, 'uShadingMode'),
        uSliceEnabled: gl.getUniformLocation(prog, 'uSliceEnabled'),
        uSliceY: gl.getUniformLocation(prog, 'uSliceY')
      }
    };
    this.programs.set(mask, entry);
    return entry;
  }

  _resetUnpack3D() {
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_IMAGES, 0);
  }

  _packClayR16FSubBox(vol, minX, maxX, minY, maxY, minZ, maxZ) {
    const N = vol.res;
    const N2 = N * N;
    const data = vol.data;
    const x0 = Math.max(0, minX | 0);
    const x1 = Math.min(N - 1, maxX | 0);
    const y0 = Math.max(0, minY | 0);
    const y1 = Math.min(N - 1, maxY | 0);
    const z0 = Math.max(0, minZ | 0);
    const z1 = Math.min(N - 1, maxZ | 0);
    const w = x1 - x0 + 1;
    const h = y1 - y0 + 1;
    const d = z1 - z0 + 1;
    const count = w * h * d;
    if (this._clayUploadBuf.length < count) {
      this._clayUploadBuf = new Float32Array(count);
    }
    const buf = this._clayUploadBuf;
    const hStep = vol.voxelStep || ((2.0 * vol.half[0]) / Math.max(1, N - 1));
    const maxComp = -hStep * 0.42;
    // Per-texel C1 far-air compression BEFORE hardware trilinear/tricubic filtering:
    // Exact identity for all solid & near-surface air (<= 1.4*h), smoothly compresses +8*h air to ~2.8*h
    // so sampleClayTricubic stays strictly linear C2 (zero grid-plane slashes!) while eliminating
    // +8*h cliff waves and B-spline washout on narrow 3mm-4mm pulled horns!
    const airLo = hStep * 1.40;
    const airSpan = hStep * 1.80;
    let firstX = N, firstY = N, firstZ = N;
    let lastX = -1, lastY = -1, lastZ = -1;
    const k = 1.0 / 6.0;
    let o = 0;
    for (let z = z0; z <= z1; z++) {
      const zm = z > 0 ? -N2 : 0;
      const zp = z < N - 1 ? N2 : 0;
      const zOff = z * N2;
      for (let y = y0; y <= y1; y++) {
        const ym = y > 0 ? -N : 0;
        const yp = y < N - 1 ? N : 0;
        const row = zOff + y * N;
        for (let x = x0; x <= x1; x++) {
          const idx = row + x;
          const c = data[idx];
          // A wholly nonnegative cubic stencil must not produce a negative value,
          // even on a flattened patch left by a Grab.
          if (c >= 0) {
            if (c > airLo) {
              const t = (c - airLo) / airSpan;
              buf[o++] = airLo + airSpan * (t / (1.0 + t));
            } else {
              buf[o++] = c;
            }
            continue;
          }
          firstX = Math.min(firstX, x); lastX = Math.max(lastX, x);
          firstY = Math.min(firstY, y); lastY = Math.max(lastY, y);
          firstZ = Math.min(firstZ, z); lastZ = Math.max(lastZ, z);
          const xm = x > 0 ? -1 : 0;
          const xp = x < N - 1 ? 1 : 0;
          const avg6 = (data[idx + xm] + data[idx + xp] + data[idx + ym] + data[idx + yp] + data[idx + zm] + data[idx + zp]) * k;
          // Compensate convex solid tips, bounded by both voxel size and the
          // sample's own depth so a nearly zero sample cannot acquire a thick skin.
          buf[o++] = c + Math.max(maxComp, c, Math.min(0, c - avg6));
        }
      }
    }
    // A negative texel can influence the cubic field up to two grid intervals away.
    const origin = -vol.half[0];
    const solidMin = [firstX, firstY, firstZ].map(v => origin + (v - 2) * hStep);
    const solidMax = [lastX, lastY, lastZ].map(v => origin + (v + 2) * hStep);
    return { buf, count, x0, y0, z0, w, h, d, solidMin, solidMax };
  }

  _uploadClayFull(slot, vol) {
    const gl = this.gl;
    const N = vol.res;
    const sub = this._packClayR16FSubBox(vol, 0, N - 1, 0, N - 1, 0, N - 1);
    gl.activeTexture(gl.TEXTURE2 + slot);
    gl.bindTexture(gl.TEXTURE_3D, this.clayTex[slot]);
    this._resetUnpack3D();
    gl.texImage3D(
      gl.TEXTURE_3D, 0, gl.R16F,
      N, N, N, 0,
      gl.RED, gl.FLOAT, sub.buf.subarray(0, sub.count)
    );
    gl.bindTexture(gl.TEXTURE_3D, null);
    this.claySlotMeta[slot] = {
      id: vol.id, data: vol.data, res: N, half: vol.half[0], version: vol.version,
      solidMin: sub.solidMin, solidMax: sub.solidMax
    };
  }

  // Include each dirty voxel's six neighbors because their stored compensation can change too.
  updateClayRegion(clayId, vol, dirtyBox = null) {
    if (!this.ready || !vol) return false;
    let slot = -1;
    for (let s = 0; s < MAX_GPU_CLAY; s++) {
      if (this.claySlotMeta[s]?.id === clayId) { slot = s; break; }
    }
    if (slot < 0) return false;
    const meta = this.claySlotMeta[slot];
    if (!dirtyBox || meta.data !== vol.data || meta.res !== vol.res || Math.abs(meta.half - vol.half[0]) > 1e-5) {
      this._uploadClayFull(slot, vol);
      return true;
    }
    const boxes = Array.isArray(dirtyBox.boxes) && dirtyBox.boxes.length > 0
      ? dirtyBox.boxes
      : (Array.isArray(dirtyBox) ? dirtyBox : [dirtyBox]);
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2 + slot);
    gl.bindTexture(gl.TEXTURE_3D, this.clayTex[slot]);
    this._resetUnpack3D();
    for (let i = 0; i < boxes.length; i++) {
      const box = boxes[i];
      if (!box) continue;
      const sub = this._packClayR16FSubBox(
        vol,
        box.minX - 1, box.maxX + 1,
        box.minY - 1, box.maxY + 1,
        box.minZ - 1, box.maxZ + 1
      );
      // Bounds grow on partial edits. A full upload also removes space cleared by the brush.
      if (sub.solidMin[0] <= sub.solidMax[0]) {
        for (let axis = 0; axis < 3; axis++) {
          meta.solidMin[axis] = Math.min(meta.solidMin[axis], sub.solidMin[axis]);
          meta.solidMax[axis] = Math.max(meta.solidMax[axis], sub.solidMax[axis]);
        }
      }
      gl.texSubImage3D(
        gl.TEXTURE_3D, 0,
        sub.x0, sub.y0, sub.z0,
        sub.w, sub.h, sub.d,
        gl.RED, gl.FLOAT, sub.buf.subarray(0, sub.count)
      );
    }
    gl.bindTexture(gl.TEXTURE_3D, null);
    meta.version = vol.version;
    return true;
  }

  syncShapes(compiledShapes) {
    if (!this.ready) return false;
    const packed = packRaymarchScene(compiledShapes);
    this.supported = packed.supported;
    if (!packed.supported) return false;

    try {
      this.activeEntry = this._getProgram(packed.featureMask);
    } catch (err) {
      console.warn('GPU SDF variant compile failed, falling back to CPU mesh:', err);
      this.supported = false;
      return false;
    }

    this.shapeCount = packed.shapeCount;
    this.featureMask = packed.featureMask;
    this.sceneMin = packed.sceneMin;
    this.sceneMax = packed.sceneMax;

    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shapeTex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA32F,
      SHAPE_TEXELS, Math.max(1, packed.shapeCount), 0,
      gl.RGBA, gl.FLOAT, packed.shapeData
    );

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.extraTex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA32F,
      EXTRA_TEX_WIDTH, packed.extraHeight, 0,
      gl.RGBA, gl.FLOAT, packed.extraData
    );
    gl.bindTexture(gl.TEXTURE_2D, null);

    // Decoding a saved revision can reuse the ID, grid and version with new voxel data.
    for (let s = 0; s < MAX_GPU_CLAY; s++) {
      const vol = packed.claySlots[s] || null;
      if (!vol) {
        this.claySlotMeta[s] = null;
        continue;
      }
      const prev = this.claySlotMeta[s];
      if (!prev || prev.id !== vol.id || prev.data !== vol.data || prev.res !== vol.res || prev.version !== vol.version || Math.abs(prev.half - vol.half[0]) > 1e-5) {
        this._uploadClayFull(s, vol);
      }
    }
    return true;
  }

  _ensureOrbitFbo(rw, rh) {
    if (this._fboFailed) return false;
    const gl = this.gl;
    if (!this._compProg) {
      try {
        const fs = compileShader(gl, gl.FRAGMENT_SHADER, COMP_FS);
        const prog = gl.createProgram();
        gl.attachShader(prog, this.vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
          gl.deleteProgram(prog);
          this._fboFailed = true;
          return false;
        }
        this._compProg = prog;
        this._compLoc = {
          uColorTex: gl.getUniformLocation(prog, 'uColorTex'),
          uDepthTex: gl.getUniformLocation(prog, 'uDepthTex')
        };
      } catch {
        this._fboFailed = true;
        return false;
      }
    }
    if (!this._fbo) {
      this._fbo = gl.createFramebuffer();
      this._fboColor = gl.createTexture();
      this._fboDepth = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this._fboColor);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, this._fboDepth);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }
    if (this._fboW !== rw || this._fboH !== rh) {
      gl.bindTexture(gl.TEXTURE_2D, this._fboColor);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, rw, rh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindTexture(gl.TEXTURE_2D, this._fboDepth);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, rw, rh, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
      gl.bindTexture(gl.TEXTURE_2D, null);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._fboColor, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this._fboDepth, 0);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        this._fboFailed = true;
        return false;
      }
      this._fboW = rw;
      this._fboH = rh;
    }
    return true;
  }

  render(viewProj, camera, effectiveFov, aspect, shadingMode, sliceEnabled, sliceY, interactiveScale = 1.0) {
    if (!this.ready || !this.supported || this.shapeCount <= 0 || !this.activeEntry) return;
    const gl = this.gl;
    const { prog, loc } = this.activeEntry;

    // Exact camera basis matching mat4LookAt(eye, target, [0, 1, 0])
    const eye = camera.eye, tgt = camera.target;
    let fx = tgt[0] - eye[0], fy = tgt[1] - eye[1], fz = tgt[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let rx = -fz, ry = 0, rz = fx;
    let rl = Math.hypot(rx, ry, rz);
    if (rl < 1e-5) { rx = 1; ry = 0; rz = 0; rl = 1; }
    rx /= rl; rz /= rl;

    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const fullW = gl.drawingBufferWidth;
    const fullH = gl.drawingBufferHeight;
    let useFbo = false;
    let rw = fullW, rh = fullH;
    if (interactiveScale < 0.98 && !this._fboFailed && fullW > 64 && fullH > 64) {
      rw = Math.max(64, Math.round(fullW * interactiveScale));
      rh = Math.max(64, Math.round(fullH * interactiveScale));
      useFbo = this._ensureOrbitFbo(rw, rh);
    }

    if (useFbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
      gl.viewport(0, 0, rw, rh);
      gl.clearColor(0.0, 0.0, 0.0, 0.0);
      gl.clearDepth(1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }

    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shapeTex);
    gl.uniform1i(loc.uShapeTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.extraTex);
    gl.uniform1i(loc.uExtraTex, 1);

    if ((this.featureMask & 32) !== 0) {
      gl.uniform3fv(loc.uClaySolidMin, this.claySlotMeta[0].solidMin);
      gl.uniform3fv(loc.uClaySolidMax, this.claySlotMeta[0].solidMax);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_3D, this.clayTex[0]);
      if (loc.uClayTex0) gl.uniform1i(loc.uClayTex0, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_3D, this.clayTex[1]);
      if (loc.uClayTex1) gl.uniform1i(loc.uClayTex1, 3);
    }

    gl.uniform1i(loc.uShapeCount, this.shapeCount);
    gl.uniformMatrix4fv(loc.uViewProj, false, viewProj);
    gl.uniform3fv(loc.uCamPos, eye);
    gl.uniform3f(loc.uCamRight, rx, ry, rz);
    gl.uniform3f(loc.uCamUp, ux, uy, uz);
    gl.uniform3f(loc.uCamFwd, fx, fy, fz);
    gl.uniform1f(loc.uTanHalfFov, Math.tan(effectiveFov * 0.5));
    gl.uniform1f(loc.uAspect, aspect);
    gl.uniform3fv(loc.uSceneMin, this.sceneMin);
    gl.uniform3fv(loc.uSceneMax, this.sceneMax);
    gl.uniform1i(loc.uShadingMode, shadingMode);
    gl.uniform1i(loc.uSliceEnabled, sliceEnabled ? 1 : 0);
    gl.uniform1f(loc.uSliceY, sliceY);

    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (useFbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, fullW, fullH);
      gl.useProgram(this._compProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._fboColor);
      gl.uniform1i(this._compLoc.uColorTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._fboDepth);
      gl.uniform1i(this._compLoc.uDepthTex, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    gl.bindVertexArray(null);
  }
}
