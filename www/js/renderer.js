// Custom WebGL2 PBR Studio Renderer with per-brick VBO caching,
// studio grid, selection cage, symmetry plane, and optional sparse-brick X-ray view.

import { eulerToMat3, hexToRgb, mat4LookAt, mat4Multiply, mat4Perspective } from './math.js';
import { SdfRaymarcher } from './sdf-raymarch.js';
import { buildEdgeList, computePolyBounds, polyLocalToWorld, triangulatePolyMesh } from './polymesh.js';
import { getDisplayPolyMesh } from './subdiv.js';

const MESH_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec2 aMat; // x = roughness, y = metallic

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec2 vMat;

void main() {
  vWorldPos = aPos;
  vNormal = aNormal;
  vColor = aColor;
  vMat = aMat;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

const MESH_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec2 vMat;

uniform vec3 uCamPos;
uniform int uShadingMode; // 0 = PBR Studio, 1 = Sculpt Clay, 2 = Normals
uniform int uSliceEnabled;
uniform float uSliceY;

out vec4 fragColor;

const float PI = 3.14159265;

vec3 toLinear(vec3 c) {
  return pow(max(c, vec3(0.0)), vec3(2.2));
}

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
  vec3 ground = vec3(0.18, 0.17, 0.16);
  vec3 horizon = vec3(0.26, 0.27, 0.30);
  vec3 zenith = vec3(0.42, 0.46, 0.54);
  vec3 base = mix(ground, mix(horizon, zenith, smoothstep(0.45, 1.0, t)), smoothstep(0.0, 0.52, t));
  // Soft studio softbox highlight
  float box1 = smoothstep(0.55 - rough * 0.3, 0.96, dot(R, normalize(vec3(0.65, 0.72, 0.55))));
  float box2 = smoothstep(0.60 - rough * 0.3, 0.95, dot(R, normalize(vec3(-0.75, 0.45, -0.45))));
  base += vec3(1.15, 1.06, 0.95) * box1 * (1.0 - rough * 0.75);
  base += vec3(0.45, 0.60, 0.85) * box2 * (1.0 - rough * 0.7);
  return base;
}

void main() {
  if (uSliceEnabled == 1 && vWorldPos.y > uSliceY) discard;

  // Per-part flat shading encoded cleanly via negative roughness sign (vMat.x < 0.0)
  vec3 smoothN = normalize(vNormal);
  vec3 flatN = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
  vec3 N = vMat.x < -0.001 ? flatN : smoothN;
  vec3 V = normalize(uCamPos - vWorldPos);
  bool backFace = !gl_FrontFacing;
  if (dot(N, V) < 0.0) N = -N;

  if (uShadingMode == 2) {
    fragColor = vec4(N * 0.5 + 0.5, 1.0);
    return;
  }

  // Cross-section cutaway interior tint + crisp glowing slice rim
  if (uSliceEnabled == 1 && backFace) {
    float rim = 1.0 - smoothstep(0.0, 0.018, abs(uSliceY - vWorldPos.y));
    vec3 cutCol = mix(vec3(0.24, 0.27, 0.34), vec3(0.96, 0.62, 0.18), rim * 0.85);
    fragColor = vec4(cutCol, 1.0);
    return;
  }

  vec3 albedo = uShadingMode == 1 ? toLinear(vec3(0.76, 0.47, 0.36)) : toLinear(vColor);
  float rough = uShadingMode == 1 ? 0.52 : clamp(abs(vMat.x), 0.06, 0.98);
  float metal = uShadingMode == 1 ? 0.02 : clamp(vMat.y, 0.0, 1.0);
  vec3 F0 = mix(vec3(0.04), albedo, metal);

  // 3-point studio rig + gentle warm underside bounce so curved Sub-D bottoms stay dimensional (never pitch black!)
  vec3 Lo = vec3(0.0);
  Lo += evalLight(N, V, normalize(vec3(0.65, 0.82, 0.55)), vec3(2.55, 2.42, 2.26), albedo, rough, metal, F0);
  Lo += evalLight(N, V, normalize(vec3(-0.75, 0.35, 0.45)), vec3(0.85, 1.02, 1.32), albedo, rough, metal, F0);
  Lo += evalLight(N, V, normalize(vec3(-0.20, 0.55, -0.85)), vec3(1.10, 1.02, 0.96), albedo, rough, metal, F0);
  Lo += evalLight(N, V, normalize(vec3(0.18, -0.92, 0.34)), vec3(0.58, 0.52, 0.48), albedo, rough, metal, F0);

  // Environment IBL + subtle ground contact AO
  vec3 R = reflect(-V, N);
  float NdotV = max(dot(N, V), 0.001);
  vec3 Fenv = fresnelSchlick(NdotV, F0);
  vec3 envSpec = studioEnv(R, rough) * Fenv * (1.0 - rough * 0.65);
  vec3 envDiff = studioEnv(N, 0.9) * albedo * (1.0 - metal) * 0.36;

  float floorAO = mix(0.68, 1.0, smoothstep(-0.02, 0.38, vWorldPos.y));
  vec3 color = (Lo + envDiff + envSpec) * floorAO;

  // ACES Filmic tone mapping + gamma
  color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
  color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));

  if (uSliceEnabled == 1) {
    float rim = 1.0 - smoothstep(0.0, 0.015, abs(uSliceY - vWorldPos.y));
    color = mix(color, vec3(0.96, 0.62, 0.18), rim * 0.9);
  }

  fragColor = vec4(color, 1.0);
}
`;

const BG_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.9999, 1.0);
}
`;

const BG_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform int uBgMode;
out vec4 fragColor;
void main() {
  vec2 d = (vUv - vec2(0.5, 0.54)) * vec2(1.04, 1.30);
  float vig = clamp(dot(d, d), 0.0, 1.0);
  if (uBgMode == 2) {
    // Paper — neutral daylight seamless studio cyclorama (zero blue cast)
    vec3 center = vec3(0.946, 0.939, 0.925);
    vec3 edge = vec3(0.836, 0.826, 0.808);
    vec3 col = mix(center, edge, smoothstep(0.0, 0.96, vig));
    fragColor = vec4(col, 1.0);
  } else if (uBgMode == 1) {
    // Stone — calibrated neutral mid-grey sculptor's turntable backdrop
    vec3 center = vec3(0.320, 0.313, 0.303);
    vec3 edge = vec3(0.172, 0.168, 0.162);
    vec3 col = mix(center, edge, smoothstep(0.0, 0.94, vig));
    fragColor = vec4(col, 1.0);
  } else {
    // Carbon — true achromatic neutral studio dark backdrop (zero blue tint)
    vec3 center = vec3(0.122, 0.121, 0.120);
    vec3 edge = vec3(0.056, 0.056, 0.057);
    vec3 col = mix(center, edge, smoothstep(0.0, 0.92, vig));
    fragColor = vec4(col, 1.0);
  }
}
`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
uniform mat4 uViewProj;
out vec4 vCol;
out vec3 vPos;
void main() {
  vCol = aCol;
  vPos = aPos;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vCol;
in vec3 vPos;
uniform float uFadeRadius;
out vec4 fragColor;
void main() {
  float alpha = vCol.a;
  if (uFadeRadius > 0.0) {
    float dist = length(vPos.xz);
    alpha *= 1.0 - smoothstep(uFadeRadius * 0.45, uFadeRadius, dist);
  }
  if (alpha < 0.01) discard;
  fragColor = vec4(vCol.rgb, alpha);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || 'Shader compile error');
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || 'Program link error');
  }
  return prog;
}

export class StudioRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false
    });
    if (!gl) throw new Error('WebGL2 is required on this browser.');
    this.gl = gl;

    this.meshProg = linkProgram(gl, MESH_VS, MESH_FS);
    this.meshLoc = {
      uViewProj: gl.getUniformLocation(this.meshProg, 'uViewProj'),
      uCamPos: gl.getUniformLocation(this.meshProg, 'uCamPos'),
      uShadingMode: gl.getUniformLocation(this.meshProg, 'uShadingMode'),
      uSliceEnabled: gl.getUniformLocation(this.meshProg, 'uSliceEnabled'),
      uSliceY: gl.getUniformLocation(this.meshProg, 'uSliceY')
    };

    this.bgProg = linkProgram(gl, BG_VS, BG_FS);
    this.bgLoc = {
      uBgMode: gl.getUniformLocation(this.bgProg, 'uBgMode')
    };
    this.bgVao = gl.createVertexArray();
    this.bgMode = 0; // 0 = carbon, 1 = stone, 2 = paper
    this.lightTheme = false;
    this.showGrid = true;

    this.lineProg = linkProgram(gl, LINE_VS, LINE_FS);
    this.lineLoc = {
      uViewProj: gl.getUniformLocation(this.lineProg, 'uViewProj'),
      uFadeRadius: gl.getUniformLocation(this.lineProg, 'uFadeRadius')
    };

    this.shadingMode = 0;      // 0 PBR, 1 Clay, 2 Normals
    this.showBricks = false;
    this.showSymmetry = false;
    this.sliceEnabled = false;
    this.sliceY = 0.8;
    this.previewWire = false;
    this.previewMeshActive = false;

    // Real-time exact GPU SDF Raymarcher (infinite sub-pixel smoothness even while dragging sliders!)
    this.raymarcher = new SdfRaymarcher(gl);
    this.useRaymarch = false;
    this._lastCamKey = '';
    this._lastCamMoveMs = 0;
    this._camMoveStreak = 0;
    this._needsSharpSettle = false;

    // Single batched GPU mesh (1 draw call per frame instead of 100-200 per-brick draw calls!)
    this.meshVao = gl.createVertexArray();
    this.meshPosBuf = gl.createBuffer();
    this.meshNormBuf = gl.createBuffer();
    this.meshColBuf = gl.createBuffer();
    this.meshMatBuf = gl.createBuffer();
    this.meshIdxBuf = gl.createBuffer();
    this.meshIdxCount = 0;

    // Dedicated hardware triangle buffer for Blocky Poly / Sub-D shapes (renders seamlessly alongside GPU SDF!)
    this.polyVao = gl.createVertexArray();
    this.polyPosBuf = gl.createBuffer();
    this.polyNormBuf = gl.createBuffer();
    this.polyColBuf = gl.createBuffer();
    this.polyMatBuf = gl.createBuffer();
    this.polyIdxBuf = gl.createBuffer();
    this.polyIdxCount = 0;

    // Reusable grow-only typed-array scratch buffers (zero per-frame GC stalls on mobile!)
    this._packVertCap = 0;
    this._packIdxCap = 0;
    this._packPos = null;
    this._packNorm = null;
    this._packCol = null;
    this._packMat = null;
    this._packIdx = null;
    this._dynFloatCap = 4096;
    this._dynFloatBuf = new Float32Array(this._dynFloatCap);
    this._sceneVersion = 1;
    this._lastRenderHash = '';
    this._camMoveStreak = 0;
    this._lastCamMoveMs = 0;
    this._lastCamKey = '';
    this._needsSharpSettle = false;
    this._dynScale = 0.92;
    this._slowStreak = 0;
    this._fastStreak = 0;
    this._lastInteractFrameMs = 0;
    this._wasInteracting = false;

    this._initGrid();
    this._initDynamicLines();
  }

  markDirty() {
    this._sceneVersion++;
  }

  setTheme(theme) {
    const next = theme === 'paper' ? 2 : (theme === 'stone' ? 1 : 0);
    if (this.bgMode === next) return;
    this.bgMode = next;
    this.lightTheme = next === 2;
    this._initGrid();
    this._sceneVersion++;
  }

  setLightTheme(isLight) {
    this.setTheme(isLight ? 'paper' : 'carbon');
  }

  setShowGrid(show) {
    const next = !!show;
    if (this.showGrid === next) return;
    this.showGrid = next;
    this._sceneVersion++;
  }

  _uploadDynArray(arr) {
    const gl = this.gl;
    const len = arr.length;
    if (len > this._dynFloatCap) {
      while (this._dynFloatCap < len) this._dynFloatCap *= 2;
      this._dynFloatBuf = new Float32Array(this._dynFloatCap);
    }
    this._dynFloatBuf.set(arr);
    gl.bindVertexArray(this.dynVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this._dynFloatBuf.subarray(0, len), gl.DYNAMIC_DRAW);
  }

  _initGrid() {
    const gl = this.gl;
    const verts = [];
    const extent = 6;
    const step = 0.25;
    const mode = this.bgMode || 0;
    const pushLine = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
      verts.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
    };

    for (let i = -extent / step; i <= extent / step; i++) {
      const p = i * step;
      const major = Math.abs(i % 4) === 0;
      if (i === 0) {
        if (mode === 2) {
          pushLine(-extent, 0, 0, extent, 0, 0, 0.72, 0.30, 0.26, 0.42); // X axis
          pushLine(0, 0, -extent, 0, 0, extent, 0.34, 0.46, 0.38, 0.38); // Z axis
        } else if (mode === 1) {
          pushLine(-extent, 0, 0, extent, 0, 0, 0.74, 0.36, 0.32, 0.46); // X axis
          pushLine(0, 0, -extent, 0, 0, extent, 0.40, 0.56, 0.46, 0.40); // Z axis
        } else {
          pushLine(-extent, 0, 0, extent, 0, 0, 0.72, 0.34, 0.30, 0.44); // X axis
          pushLine(0, 0, -extent, 0, 0, extent, 0.42, 0.54, 0.46, 0.38); // Z axis
        }
      } else {
        if (mode === 2) {
          const a = major ? 0.16 : 0.07;
          pushLine(p, 0, -extent, p, 0, extent, 0.22, 0.21, 0.19, a);
          pushLine(-extent, 0, p, extent, 0, p, 0.22, 0.21, 0.19, a);
        } else if (mode === 1) {
          const a = major ? 0.18 : 0.08;
          pushLine(p, 0, -extent, p, 0, extent, 0.10, 0.098, 0.094, a);
          pushLine(-extent, 0, p, extent, 0, p, 0.10, 0.098, 0.094, a);
        } else {
          const a = major ? 0.16 : 0.065;
          const c = major ? 0.56 : 0.44;
          pushLine(p, 0, -extent, p, 0, extent, c, c, c, a);
          pushLine(-extent, 0, p, extent, 0, p, c, c, c, a);
        }
      }
    }

    this.gridVertCount = verts.length / 7;
    if (!this.gridVao) this.gridVao = gl.createVertexArray();
    if (!this.gridBuf) this.gridBuf = gl.createBuffer();
    gl.bindVertexArray(this.gridVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  _initDynamicLines() {
    const gl = this.gl;
    this.dynVao = gl.createVertexArray();
    this.dynBuf = gl.createBuffer();
    gl.bindVertexArray(this.dynVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  clearBricks() {
    this.meshIdxCount = 0;
    this._sceneVersion++;
  }

  _uploadMeshBuffers(pos, norm, col, mat, idx) {
    const gl = this.gl;
    gl.bindVertexArray(this.meshVao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshNormBuf);
    gl.bufferData(gl.ARRAY_BUFFER, norm, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshMatBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mat, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW);

    this.meshIdxCount = idx.length;
    this._sceneVersion++;
    gl.bindVertexArray(null);
  }

  // Upload a temporary decimated Low-Poly preview mesh (with optional wireframe edge lines)
  setPreviewMesh(mesh) {
    if (!mesh || !mesh.indices?.length) return;
    this.previewMeshActive = true;
    this._uploadMeshBuffers(mesh.positions, mesh.normals, mesh.colors, mesh.mats, mesh.indices);
    // Build lightweight edge lines for visual low-poly inspection
    const pos = mesh.positions, idx = mesh.indices;
    const edgeLines = [];
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const pushE = (u, v) => {
        edgeLines.push(pos[u], pos[u + 1], pos[u + 2], 0.96, 0.68, 0.24, 0.28,
                       pos[v], pos[v + 1], pos[v + 2], 0.96, 0.68, 0.24, 0.28);
      };
      pushE(a, b); pushE(b, c); pushE(c, a);
    }
    this._previewWireLines = new Float32Array(edgeLines);
    this._sceneVersion++;
  }

  clearPreviewMesh(mesher) {
    if (!this.previewMeshActive) return;
    this.previewMeshActive = false;
    this._previewWireLines = null;
    this._sceneVersion++;
    if (mesher && !this.useRaymarch) this.syncBricks(mesher);
  }

  // Push compiled shapes directly to the GPU SDF Raymarcher (<0.1ms, infinite resolution!)
  syncRaymarchScene(compiledShapes) {
    if (!this.raymarcher || !this.raymarcher.ready) {
      this.useRaymarch = false;
      return false;
    }
    const prevShapes = this.raymarcher.shapeCount;
    const prevMask = this.raymarcher.featureMask;
    const ok = this.raymarcher.syncShapes(compiledShapes);
    this.useRaymarch = ok;
    if (ok && (this.raymarcher.shapeCount !== prevShapes || this.raymarcher.featureMask !== prevMask)) {
      this._dynScale = 0.92;
      this._slowStreak = 0;
      this._fastStreak = 0;
    }
    this._sceneVersion++;
    return ok;
  }

  // Fast <0.3 ms partial 3D texture sub-box update during live clay sculpting
  updateClayRegion(clayId, vol, dirtyBox = null) {
    if (!this.raymarcher || !this.useRaymarch) return false;
    const ok = this.raymarcher.updateClayRegion(clayId, vol, dirtyBox);
    if (ok) this._sceneVersion++;
    return ok;
  }

  // Pack all visible Blocky Poly / Sub-D shapes into ONE hardware PBR draw call (depth-tests with GPU SDF!)
  syncPolyMeshes(shapes) {
    const gl = this.gl;
    if (!Array.isArray(shapes) || shapes.length === 0) {
      if (this.polyIdxCount !== 0) {
        this.polyIdxCount = 0;
        this._sceneVersion++;
      }
      return;
    }

    const parts = [];
    let totalVerts = 0;
    let totalIdx = 0;

    for (let si = 0; si < shapes.length; si++) {
      const s = shapes[si];
      if (!s || s.visible === false || s.type !== 'mesh' || !s.mesh || !s.mesh.faces?.length) continue;
      const disp = getDisplayPolyMesh(s.mesh);
      const isFlat = !!s.flat || (s.mesh.subdiv || 0) === 0;
      const tri = triangulatePolyMesh(disp, isFlat);
      if (tri.triCount === 0) continue;
      const copies = s.mirrorX ? 2 : 1;
      const vCount = tri.positions.length / 3;
      parts.push({ shape: s, tri, isFlat, copies, vCount });
      totalVerts += vCount * copies;
      totalIdx += tri.indices.length * copies;
    }

    if (totalVerts === 0 || totalIdx === 0) {
      if (this.polyIdxCount !== 0) {
        this.polyIdxCount = 0;
        this._sceneVersion++;
      }
      return;
    }

    const pos = new Float32Array(totalVerts * 3);
    const norm = new Float32Array(totalVerts * 3);
    const col = new Float32Array(totalVerts * 3);
    const mat = new Float32Array(totalVerts * 2);
    const idx = new Uint32Array(totalIdx);

    let vOff = 0;
    let iOff = 0;
    for (let pi = 0; pi < parts.length; pi++) {
      const { shape: s, tri, isFlat, copies, vCount } = parts[pi];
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
        const srcP = tri.positions;
        const srcN = tri.normals;
        for (let v = 0; v < vCount; v++) {
          const lx = srcP[v * 3] * sx;
          const ly = srcP[v * 3 + 1] * sy;
          const lz = srcP[v * 3 + 2] * sz;
          const wx = (px + m[0] * lx + m[1] * ly + m[2] * lz) * mir;
          const wy = py + m[3] * lx + m[4] * ly + m[5] * lz;
          const wz = pz + m[6] * lx + m[7] * ly + m[8] * lz;

          const nlx = srcN[v * 3] * invSx;
          const nly = srcN[v * 3 + 1] * invSy;
          const nlz = srcN[v * 3 + 2] * invSz;
          let nwx = (m[0] * nlx + m[1] * nly + m[2] * nlz) * mir;
          let nwy = m[3] * nlx + m[4] * nly + m[5] * nlz;
          let nwz = m[6] * nlx + m[7] * nly + m[8] * nlz;
          const nl = Math.hypot(nwx, nwy, nwz) || 1;
          nwx /= nl; nwy /= nl; nwz /= nl;

          const dv = (vOff + v) * 3;
          pos[dv] = wx; pos[dv + 1] = wy; pos[dv + 2] = wz;
          norm[dv] = nwx; norm[dv + 1] = nwy; norm[dv + 2] = nwz;
          col[dv] = rgb[0]; col[dv + 1] = rgb[1]; col[dv + 2] = rgb[2];
          const dm = (vOff + v) * 2;
          mat[dm] = encodedRough; mat[dm + 1] = metal;
        }

        const srcI = tri.indices;
        if (mir > 0) {
          for (let k = 0; k < srcI.length; k++) idx[iOff + k] = srcI[k] + vOff;
        } else {
          // Flip triangle winding on X-mirrored copy so front faces stay CCW outward!
          for (let k = 0; k < srcI.length; k += 3) {
            idx[iOff + k]     = srcI[k] + vOff;
            idx[iOff + k + 1] = srcI[k + 2] + vOff;
            idx[iOff + k + 2] = srcI[k + 1] + vOff;
          }
        }
        vOff += vCount;
        iOff += srcI.length;
      }
    }

    gl.bindVertexArray(this.polyVao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.polyPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.polyNormBuf);
    gl.bufferData(gl.ARRAY_BUFFER, norm, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.polyColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.polyMatBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mat, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.polyIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW);

    gl.bindVertexArray(null);
    this.polyIdxCount = totalIdx;
    this._sceneVersion++;
  }

  // Pack all active sparse bricks into ONE contiguous GPU mesh -> 1 draw call per frame!
  // On crisp settles (or whenever Polish > 0), welds brick seams & runs tangential SDF relaxation
  // + Taubin Polish so carved rims & seams look silky-smooth with zero stair-stepping!
  syncBricks(mesher) {
    if (this.previewMeshActive) return;
    const wantWelded = mesher.voxelSize <= 0.045 || mesher.compiledShapes?.some(s => s.polish > 0.01);
    if (wantWelded && typeof mesher.buildDisplayMesh === 'function') {
      const display = mesher.buildDisplayMesh();
      if (!display || display.triCount === 0) {
        this.meshIdxCount = 0;
        this._sceneVersion++;
        return;
      }
      this._uploadMeshBuffers(display.positions, display.normals, display.colors, display.mats, display.indices);
      return;
    }

    let totalVerts = 0;
    let totalIndices = 0;
    for (const b of mesher.bricks.values()) {
      totalVerts += b.vertCount;
      totalIndices += b.indices.length;
    }

    if (totalVerts === 0 || totalIndices === 0) {
      this.meshIdxCount = 0;
      this._sceneVersion++;
      return;
    }

    if (totalVerts > this._packVertCap) {
      this._packVertCap = Math.max(4096, Math.ceil(totalVerts * 1.35));
      this._packPos = new Float32Array(this._packVertCap * 3);
      this._packNorm = new Float32Array(this._packVertCap * 3);
      this._packCol = new Float32Array(this._packVertCap * 3);
      this._packMat = new Float32Array(this._packVertCap * 2);
    }
    if (totalIndices > this._packIdxCap) {
      this._packIdxCap = Math.max(8192, Math.ceil(totalIndices * 1.35));
      this._packIdx = new Uint32Array(this._packIdxCap);
    }

    const pos = this._packPos;
    const norm = this._packNorm;
    const col = this._packCol;
    const mat = this._packMat;
    const idx = this._packIdx;

    let vOff = 0;
    let iOff = 0;
    for (const b of mesher.bricks.values()) {
      pos.set(b.positions, vOff * 3);
      norm.set(b.normals, vOff * 3);
      col.set(b.colors, vOff * 3);
      mat.set(b.mats, vOff * 2);
      const bi = b.indices;
      for (let k = 0; k < bi.length; k++) {
        idx[iOff + k] = bi[k] + vOff;
      }
      vOff += b.vertCount;
      iOff += bi.length;
    }

    this._uploadMeshBuffers(
      pos.subarray(0, totalVerts * 3),
      norm.subarray(0, totalVerts * 3),
      col.subarray(0, totalVerts * 3),
      mat.subarray(0, totalVerts * 2),
      idx.subarray(0, totalIndices)
    );
  }

  resize(width, height, dpr) {
    const w = Math.max(1, Math.floor(width * dpr));
    const h = Math.max(1, Math.floor(height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this._sceneVersion++;
    }
    this.gl.viewport(0, 0, w, h);
  }

  render(camera, selectedShapes, mesher, activeTubePts = null, drawPlane = null, mirrorPreview = false, smartGuides = null, gizmo = null, sculptCursor = null, polyEditOverlay = null, isInteracting = false) {
    const gl = this.gl;
    const selList = Array.isArray(selectedShapes)
      ? selectedShapes
      : (selectedShapes ? [selectedShapes] : []);

    // Smart idle-frame skip: zero redundant GPU redraws when camera, mesh, selection & gizmos are unchanged!
    let selKey = '';
    for (let i = 0; i < selList.length; i++) {
      const s = selList[i];
      if (!s || !s.visible) continue;
      selKey += `${s.id}:${s.pos[0].toFixed(3)},${s.pos[1].toFixed(3)},${s.pos[2].toFixed(3)},${s.scale[0].toFixed(3)},${s.scale[1].toFixed(3)},${s.scale[2].toFixed(3)},${s.rot[0].toFixed(1)},${s.rot[1].toFixed(1)},${s.rot[2].toFixed(1)},${s.op},${s.mirrorX ? 1 : 0};`;
    }
    const gizKey = !gizmo ? '' : (gizmo.kind === 'path'
      ? `path:${gizmo.activeIdx}:${gizmo.points?.map(p => `${p[0].toFixed(3)},${p[1].toFixed(3)},${p[2].toFixed(3)}`).join('|')}`
      : `${gizmo.kind}:${gizmo.activeAxis || ''}:${gizmo.center[0].toFixed(3)},${gizmo.center[1].toFixed(3)},${gizmo.center[2].toFixed(3)}:${(gizmo.len || gizmo.radius || 0).toFixed(3)}`);
    const dpKey = drawPlane ? `${drawPlane.axis}:${drawPlane.origin[0].toFixed(2)},${drawPlane.origin[1].toFixed(2)},${drawPlane.origin[2].toFixed(2)}:${drawPlane.normal[0].toFixed(2)},${drawPlane.normal[1].toFixed(2)},${drawPlane.normal[2].toFixed(2)}` : '';
    const gKey = smartGuides?.length ? `${smartGuides.length}:${smartGuides.map(g => g.kind + (g.x ?? g.a?.[0] ?? 0).toFixed(2) + (g.y ?? g.ringY ?? 0).toFixed(2)).join('|')}` : '';
    const scKey = sculptCursor ? `${sculptCursor.brush}:${sculptCursor.pos[0].toFixed(3)},${sculptCursor.pos[1].toFixed(3)},${sculptCursor.pos[2].toFixed(3)}:${sculptCursor.radius.toFixed(3)}:${sculptCursor.mirrorPos ? 1 : 0}:${sculptCursor.stampAngle != null ? sculptCursor.stampAngle.toFixed(2) : ''}` : '';
    const peKey = polyEditOverlay
      ? `${polyEditOverlay.shape?.id || ''}:${polyEditOverlay.selMode}:${polyEditOverlay.selSet ? [...polyEditOverlay.selSet].join(',') : ''}:${polyEditOverlay.mesh?.verts?.length || 0}:${polyEditOverlay.mesh?.faces?.length || 0}:${polyEditOverlay.mesh?.subdiv || 0}:${polyEditOverlay.extrudeHandle ? `${polyEditOverlay.extrudeHandle.origin[0].toFixed(3)},${polyEditOverlay.extrudeHandle.origin[1].toFixed(3)},${polyEditOverlay.extrudeHandle.origin[2].toFixed(3)}` : ''}`
      : '';
    // Track continuous camera motion & active pointer gestures so ALL heavy raymarched scenes
    // (multi-shape, 3D text, spline tubes, volumetric clay, sculpting) stay locked at 60 FPS via
    // closed-loop adaptive FBO scaling, then snap cleanly back to 100% native Retina DPR on release!
    const nowMs = performance.now();
    const camKey = `${camera.eye[0].toFixed(4)},${camera.eye[1].toFixed(4)},${camera.eye[2].toFixed(4)}|${camera.target[0].toFixed(4)},${camera.target[1].toFixed(4)},${camera.target[2].toFixed(4)}`;
    if (!this._lastCamKey) {
      this._lastCamKey = camKey;
    } else if (camKey !== this._lastCamKey) {
      this._camMoveStreak = (nowMs - this._lastCamMoveMs) < 220 ? Math.min(10, this._camMoveStreak + 1) : 1;
      this._lastCamKey = camKey;
      this._lastCamMoveMs = nowMs;
    }
    const isActivelyMoving = this._camMoveStreak >= 2 && (nowMs - this._lastCamMoveMs) < 220;
    const interactingNow = isActivelyMoving || !!isInteracting;
    if (!interactingNow && this._needsSharpSettle && (this._wasInteracting || (nowMs - this._lastCamMoveMs) >= 150)) {
      this._needsSharpSettle = false;
      this._camMoveStreak = 0;
      this._lastRenderHash = '';
    }
    this._wasInteracting = !!isInteracting;

    const frameHash = `${this._sceneVersion}|${this.bgMode}|${this.showGrid ? 1 : 0}|${this.canvas.width}x${this.canvas.height}|${camKey}|${this.shadingMode}|${this.showBricks ? 1 : 0}|${this.showSymmetry ? 1 : 0}|${this.sliceEnabled ? this.sliceY.toFixed(3) : 'off'}|${selKey}|${activeTubePts?.length || 0}:${mirrorPreview ? 1 : 0}|${dpKey}|${gKey}|${gizKey}|${scKey}|${peKey}`;
    if (frameHash === this._lastRenderHash) return false;
    this._lastRenderHash = frameHash;
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    // Keep horizontal framing comfortable on tall portrait phones (e.g. 390x844 iPhone)
    const effectiveFov = aspect < 0.85
      ? Math.min(68 * Math.PI / 180, 2 * Math.atan(Math.tan(camera.fov * 0.5) * (0.85 / Math.max(0.42, aspect))))
      : camera.fov;
    // Dynamic near/far planes scale cleanly from macro close-ups (dist=0.14) to huge builds (dist=48)
    const camNear = Math.max(0.004, Math.min(0.25, (camera.dist || 3.5) * 0.018));
    const camFar = Math.max(140, (camera.dist || 3.5) * 14);
    const proj = mat4Perspective(effectiveFov, aspect, camNear, camFar);
    const view = mat4LookAt(camera.eye, camera.target, [0, 1, 0]);
    const viewProj = mat4Multiply(proj, view);
    this.lastViewProj = viewProj;

    if (this.bgMode === 2) {
      gl.clearColor(0.836, 0.826, 0.808, 1.0);
    } else if (this.bgMode === 1) {
      gl.clearColor(0.172, 0.168, 0.162, 1.0);
    } else {
      gl.clearColor(0.056, 0.056, 0.057, 1.0);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 0. Studio cyclorama backdrop gradient (Carbon dark, Stone mid-grey, or Paper daylight)
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.useProgram(this.bgProg);
    gl.uniform1i(this.bgLoc.uBgMode, this.bgMode);
    gl.bindVertexArray(this.bgVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    if (this.sliceEnabled) {
      gl.disable(gl.CULL_FACE);
    } else {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
    }

    // 1. Render sculpture: Exact Real-Time GPU SDF Raymarcher (infinite sub-pixel smoothness!)
    //    Seamlessly uses triangle mesh for Low-Poly Preview, Sparse Brick X-Ray, or >64-part fallback.
    const drawRaymarch = this.useRaymarch && !this.previewMeshActive && !this.showBricks;
    if (drawRaymarch) {
      const pxCount = this.canvas.width * this.canvas.height;
      let orbitScale = 1.0;
      if (interactingNow) {
        const dt = this._lastInteractFrameMs > 0 ? (nowMs - this._lastInteractFrameMs) : 0;
        if (dt > 5 && dt < 280) {
          if (dt > 23.5) {
            this._slowStreak++;
            this._fastStreak = 0;
            // Require 2 consecutive slow frames so a 1-frame GC/bake hitch never blurs a fast 60 FPS scene
            if (this._slowStreak >= 2) {
              this._dynScale = Math.max(0.42, this._dynScale * Math.sqrt(16.5 / Math.min(dt, 85.0)));
              this._slowStreak = 0;
            }
          } else if (dt <= 18.5) {
            // 60 Hz VSync frames (~16.7ms) count as fast -> recover sharpness automatically!
            this._fastStreak++;
            this._slowStreak = 0;
            if (this._fastStreak >= 8) {
              this._dynScale = Math.min(1.0, this._dynScale + 0.08);
              this._fastStreak = 0;
            }
          } else {
            this._slowStreak = 0;
            this._fastStreak = 0;
          }
        }
        this._lastInteractFrameMs = nowMs;

        const sc = this.raymarcher.shapeCount;
        const fm = this.raymarcher.featureMask;
        const hasClay = (fm & 32) !== 0;
        const hasHeavyPrim = (fm & 27) !== 0; // Tube(1), Outline(2), Lathe(8), Text(16)
        let targetPx = 1200000;
        if (hasHeavyPrim || sc >= 6 || (hasClay && (sc > 1 || this.sliceEnabled))) {
          targetPx = 340000;
        } else if (hasClay || sc >= 3 || this.sliceEnabled) {
          targetPx = 580000;
        }
        const baseScale = pxCount > targetPx ? Math.max(0.48, Math.min(0.92, Math.sqrt(targetPx / pxCount))) : 1.0;
        const minCrisp = pxCount <= 380000 ? 0.65 : 0.42;
        const rawScale = Math.max(minCrisp, Math.min(baseScale, this._dynScale));
        if (rawScale < 0.94 && pxCount > 180000) {
          // Quantize to 1/12 steps so FBO textures are reused with zero per-frame reallocations
          orbitScale = Math.max(minCrisp, Math.round(rawScale * 12) / 12);
          this._needsSharpSettle = true;
        }
      } else {
        this._lastInteractFrameMs = 0;
        this._slowStreak = 0;
      }
      this.raymarcher.render(viewProj, camera, effectiveFov, aspect, this.shadingMode, this.sliceEnabled, this.sliceY, orbitScale);
    } else if (this.meshIdxCount > 0) {
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(this.meshLoc.uViewProj, false, viewProj);
      gl.uniform3fv(this.meshLoc.uCamPos, camera.eye);
      gl.uniform1i(this.meshLoc.uShadingMode, this.shadingMode);
      gl.uniform1i(this.meshLoc.uSliceEnabled, this.sliceEnabled ? 1 : 0);
      gl.uniform1f(this.meshLoc.uSliceY, this.sliceY);
      gl.bindVertexArray(this.meshVao);
      gl.drawElements(gl.TRIANGLES, this.meshIdxCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
    }

    // 1b. Render Blocky Polygon / Sub-D meshes (hardware PBR triangles depth-testing seamlessly with GPU SDF!)
    if (!this.previewMeshActive && this.polyIdxCount > 0) {
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(this.meshLoc.uViewProj, false, viewProj);
      gl.uniform3fv(this.meshLoc.uCamPos, camera.eye);
      gl.uniform1i(this.meshLoc.uShadingMode, this.shadingMode);
      gl.uniform1i(this.meshLoc.uSliceEnabled, this.sliceEnabled ? 1 : 0);
      gl.uniform1f(this.meshLoc.uSliceY, this.sliceY);
      gl.bindVertexArray(this.polyVao);
      gl.drawElements(gl.TRIANGLES, this.polyIdxCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
    }

    // 2. Render studio floor grid
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(this.lineLoc.uViewProj, false, viewProj);
    gl.uniform1f(this.lineLoc.uFadeRadius, 5.5);

    if (this.showGrid) {
      gl.bindVertexArray(this.gridVao);
      gl.drawArrays(gl.LINES, 0, this.gridVertCount);
    }

    // Optional Low-Poly preview wireframe overlay
    if (this.previewMeshActive && this._previewWireLines && this._previewWireLines.length > 0) {
      gl.uniform1f(this.lineLoc.uFadeRadius, -1.0);
      gl.bindVertexArray(this.dynVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this._previewWireLines, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, this._previewWireLines.length / 7);
    }

    // 3. Render dynamic overlays (selection cage, symmetry line, live tube stroke, brick X-ray)
    const dyn = [];
    const pushLine = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
      dyn.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
    };

    const pushBox = (cx, cy, cz, sx, sy, sz, rot, r, g, b, a) => {
      const m = rot ? eulerToMat3(rot[0], rot[1], rot[2]) : [1, 0, 0, 0, 1, 0, 0, 0, 1];
      const corners = [
        [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
        [-sx, -sy,  sz], [sx, -sy,  sz], [sx, sy,  sz], [-sx, sy,  sz]
      ].map(([x, y, z]) => [
        cx + m[0] * x + m[1] * y + m[2] * z,
        cy + m[3] * x + m[4] * y + m[5] * z,
        cz + m[6] * x + m[7] * y + m[8] * z
      ]);
      const edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
      ];
      for (const [i, j] of edges) {
        pushLine(
          corners[i][0], corners[i][1], corners[i][2],
          corners[j][0], corners[j][1], corners[j][2],
          r, g, b, a
        );
      }
    };

    let anyMirror = false;
    for (const selectedShape of selList) {
      if (!selectedShape || !selectedShape.visible) continue;
      if (selectedShape.mirrorX) anyMirror = true;
      // When actively editing this poly mesh in Blocky Edit Mode, show its clean wireframe cage instead of outer box
      if (polyEditOverlay && polyEditOverlay.shape === selectedShape) continue;
      const isCut = selectedShape.op === 'cut';
      const isTrim = selectedShape.op === 'intersect';
      const cr = isTrim ? 0.18 : 0.95;
      const cg = isCut ? 0.36 : (isTrim ? 0.78 : 0.58);
      const cb = isCut ? 0.34 : (isTrim ? 0.72 : 0.20);
      const [px, py, pz] = selectedShape.pos;
      let sx = selectedShape.scale[0], sy = selectedShape.scale[1], sz = selectedShape.scale[2];
      if (selectedShape.type === 'mesh' && selectedShape.mesh) {
        const b = computePolyBounds(selectedShape.mesh);
        const m = eulerToMat3(selectedShape.rot[0], selectedShape.rot[1], selectedShape.rot[2]);
        const lcx = b.center[0] * sx, lcy = b.center[1] * sy, lcz = b.center[2] * sz;
        const wcx = px + m[0] * lcx + m[1] * lcy + m[2] * lcz;
        const wcy = py + m[3] * lcx + m[4] * lcy + m[5] * lcz;
        const wcz = pz + m[6] * lcx + m[7] * lcy + m[8] * lcz;
        pushBox(wcx, wcy, wcz, Math.max(0.03, b.half[0] * sx), Math.max(0.03, b.half[1] * sy), Math.max(0.03, b.half[2] * sz), selectedShape.rot, cr, cg, cb, 0.82);
        if (selectedShape.mirrorX) {
          pushBox(-wcx, wcy, wcz, Math.max(0.03, b.half[0] * sx), Math.max(0.03, b.half[1] * sy), Math.max(0.03, b.half[2] * sz), [selectedShape.rot[0], -selectedShape.rot[1], -selectedShape.rot[2]], cr, cg, cb, 0.35);
        }
      } else if (selectedShape.type === 'tube' && selectedShape.points && selectedShape.points.length >= 2) {
        const radScale = (sx + sy + sz) / 3;
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        for (const p of selectedShape.points) {
          const rad = (p[3] || 0.1) * radScale;
          const x = p[0] * sx, y = p[1] * sy, z = p[2] * sz;
          minX = Math.min(minX, x - rad); maxX = Math.max(maxX, x + rad);
          minY = Math.min(minY, y - rad); maxY = Math.max(maxY, y + rad);
          minZ = Math.min(minZ, z - rad); maxZ = Math.max(maxZ, z + rad);
        }
        const cx = px + (minX + maxX) * 0.5;
        const cy = py + (minY + maxY) * 0.5;
        const cz = pz + (minZ + maxZ) * 0.5;
        pushBox(cx, cy, cz, (maxX - minX) * 0.5, (maxY - minY) * 0.5, (maxZ - minZ) * 0.5, selectedShape.rot, cr, cg, cb, 0.85);
      } else {
        if (selectedShape.type === 'torus') {
          const majorR = Math.max(0.08, (sx + sz) * 0.5);
          const minorR = Math.min(majorR * 0.75, Math.max(0.03, selectedShape.round > 0.01 ? selectedShape.round : majorR * 0.3));
          sx = majorR + minorR; sy = minorR; sz = majorR + minorR;
        } else if (selectedShape.type === 'lathe') {
          const r = (sx + sz) * 0.5;
          const boost = selectedShape.sides >= 3 ? (1.0 / Math.cos(Math.PI / selectedShape.sides)) : 1.0;
          sx = r * boost; sz = r * boost;
        } else if (selectedShape.type === 'clay' && selectedShape.clay?.half) {
          sx *= selectedShape.clay.half[0];
          sy *= selectedShape.clay.half[1];
          sz *= selectedShape.clay.half[2];
        } else if (selectedShape.type === 'cylinder' || selectedShape.type === 'capsule') {
          const r = (sx + sz) * 0.5;
          sx = r; sz = r;
          if (selectedShape.type === 'capsule') sy = Math.max(sy, r);
        }
        pushBox(px, py, pz, sx, sy, sz, selectedShape.rot, cr, cg, cb, 0.82);
        if (selectedShape.mirrorX) {
          pushBox(-px, py, pz, sx, sy, sz, [selectedShape.rot[0], -selectedShape.rot[1], -selectedShape.rot[2]], cr, cg, cb, 0.35);
        }
      }

      if (selList.length === 1 && !gizmo) {
        const ax = 0.22;
        pushLine(px - ax, py, pz, px + ax, py, pz, 0.95, 0.34, 0.30, 0.9);
        pushLine(px, py - ax, pz, px, py + ax, pz, 0.35, 0.85, 0.45, 0.9);
        pushLine(px, py, pz - ax, px, py, pz + ax, 0.32, 0.65, 0.98, 0.9);
      }
    }

    if (this.sliceEnabled) {
      const sy = this.sliceY;
      const ext = 1.45;
      pushLine(-ext, sy, -ext, ext, sy, -ext, 0.95, 0.58, 0.20, 0.55);
      pushLine(ext, sy, -ext, ext, sy, ext, 0.95, 0.58, 0.20, 0.55);
      pushLine(ext, sy, ext, -ext, sy, ext, 0.95, 0.58, 0.20, 0.55);
      pushLine(-ext, sy, ext, -ext, sy, -ext, 0.95, 0.58, 0.20, 0.55);
    }

    if (this.showSymmetry || anyMirror) {
      pushLine(0, 0.002, -3.5, 0, 0.002, 3.5, 0.96, 0.62, 0.08, 0.55);
      pushLine(0, 0, 0, 0, 2.2, 0, 0.96, 0.62, 0.08, 0.35);
    }

    if (drawPlane) {
      const [ox, oy, oz] = drawPlane.origin;
      const [ux, uy, uz] = drawPlane.u;
      const [vx, vy, vz] = drawPlane.v;
      const ext = 0.80; // ±40mm clean pocket drawing plane centered on target
      const step = 0.20; // 10mm grid spacing
      const isView = drawPlane.axis === 'view';
      const ptAt = (a, b) => [ox + ux * a + vx * b, oy + uy * a + vy * b, oz + uz * a + vz * b];
      for (let i = -4; i <= 4; i++) {
        const d = i * step;
        const isEdge = Math.abs(i) === 4;
        const isCenter = i === 0;
        const alpha = isEdge ? (isView ? 0.40 : 0.50) : (isCenter ? (isView ? 0.22 : 0.30) : (isView ? 0.065 : 0.14));
        const p1 = ptAt(d, -ext), p2 = ptAt(d, ext);
        pushLine(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], 0.95, 0.60, 0.22, alpha);
        const q1 = ptAt(-ext, d), q2 = ptAt(ext, d);
        pushLine(q1[0], q1[1], q1[2], q2[0], q2[1], q2[2], 0.95, 0.60, 0.22, alpha);
      }
    }

    if (smartGuides && smartGuides.length > 0) {
      for (const g of smartGuides) {
        if (g.kind === 'line') {
          const [r, gr, b, a] = g.color;
          pushLine(g.a[0], g.a[1], g.a[2], g.b[0], g.b[1], g.b[2], r, gr, b, a);
        } else if (g.kind === 'bullseye') {
          // Luminous vertical gold centerline beam + concentric alignment ring!
          pushLine(g.x, g.y0, g.z, g.x, g.y1, g.z, 0.98, 0.72, 0.22, 0.96);
          const segs = 28;
          for (let i = 0; i < segs; i++) {
            const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
            pushLine(
              g.x + Math.cos(a0) * g.r, g.ringY, g.z + Math.sin(a0) * g.r,
              g.x + Math.cos(a1) * g.r, g.ringY, g.z + Math.sin(a1) * g.r,
              0.98, 0.72, 0.22, 0.78
            );
          }
        } else if (g.kind === 'yplane') {
          // Clean emerald horizontal plane ring & cross at exact snapped height
          const segs = 24;
          for (let i = 0; i < segs; i++) {
            const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
            pushLine(
              g.x + Math.cos(a0) * g.r, g.y, g.z + Math.sin(a0) * g.r,
              g.x + Math.cos(a1) * g.r, g.y, g.z + Math.sin(a1) * g.r,
              0.35, 0.86, 0.52, 0.80
            );
          }
          pushLine(g.x - g.r, g.y, g.z, g.x + g.r, g.y, g.z, 0.35, 0.86, 0.52, 0.55);
          pushLine(g.x, g.y, g.z - g.r, g.x, g.y, g.z + g.r, 0.35, 0.86, 0.52, 0.55);
        }
      }
    }

    if (activeTubePts && activeTubePts.length >= 2) {
      for (let i = 0; i < activeTubePts.length - 1; i++) {
        const a = activeTubePts[i], b = activeTubePts[i + 1];
        pushLine(a[0], a[1], a[2], b[0], b[1], b[2], 0.98, 0.72, 0.18, 1.0);
        if (mirrorPreview) {
          pushLine(-a[0], a[1], a[2], -b[0], b[1], b[2], 0.98, 0.72, 0.18, 0.45);
        }
      }
    }

    if (this.showBricks && mesher) {
      const span = 8 * mesher.voxelSize;
      const half = span * 0.5;
      for (const b of mesher.bricks.values()) {
        pushBox(b.bx * span + half, b.by * span + half, b.bz * span + half, half, half, half, null, 0.25, 0.82, 0.72, 0.28);
      }
    }

    if (dyn.length > 0) {
      gl.uniform1f(this.lineLoc.uFadeRadius, -1.0);
      this._uploadDynArray(dyn);
      gl.drawArrays(gl.LINES, 0, dyn.length / 7);
    }

    // 3b. Blender-Style Blocky Edit Mode Cage Overlay (Wireframe + Selected Faces / Edges / Verts + Extrude Handle)
    if (polyEditOverlay && polyEditOverlay.shape && polyEditOverlay.mesh && polyEditOverlay.mesh.verts?.length) {
      const peShape = polyEditOverlay.shape;
      const peMesh = polyEditOverlay.mesh;
      const selMode = polyEditOverlay.selMode || 'face';
      const selSet = polyEditOverlay.selSet || new Set();
      const camEye = camera.eye;

      // Precompute world-space cage vertices + camera-biased lifted copies (zero z-fighting, true front/back occlusion!)
      const nV = peMesh.verts.length;
      const wVerts = new Array(nV);
      const liftVerts = new Array(nV);
      for (let i = 0; i < nV; i++) {
        const w = polyLocalToWorld(peShape, peMesh.verts[i]);
        wVerts[i] = w;
        const dx = camEye[0] - w[0], dy = camEye[1] - w[1], dz = camEye[2] - w[2];
        const dl = Math.hypot(dx, dy, dz) || 1;
        const eps = Math.min(0.010, Math.max(0.0008, dl * 0.0028));
        liftVerts[i] = [w[0] + (dx / dl) * eps, w[1] + (dy / dl) * eps, w[2] + (dz / dl) * eps];
      }

      const cageLines = [];
      const hiLines = [];
      const selFaceTris = [];
      const vertBeadsDepth = [];
      const vertBeadsTop = [];

      const pushSeg = (buf, a, b, r, g, bl, al) => {
        buf.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
      };
      const pushTri = (buf, a, b, c, r, g, bl, al) => {
        buf.push(
          a[0], a[1], a[2], r, g, bl, al,
          b[0], b[1], b[2], r, g, bl, al,
          c[0], c[1], c[2], r, g, bl, al
        );
      };
      const pushDiamond = (buf, p, s, r, g, bl, al) => {
        const cx = p[0], cy = p[1], cz = p[2];
        const top = [cx, cy + s, cz], bot = [cx, cy - s, cz];
        const ring = [[cx + s, cy, cz], [cx, cy, cz + s], [cx - s, cy, cz], [cx, cy, cz - s]];
        for (let i = 0; i < 4; i++) {
          const a = ring[i], nb = ring[(i + 1) & 3];
          pushTri(buf, top, a, nb, r, g, bl, al);
          pushTri(buf, bot, nb, a, r * 0.78, g * 0.78, bl * 0.78, al);
        }
      };

      const { edges } = buildEdgeList(peMesh);
      const isSubd = (peMesh.subdiv || 0) > 0;
      const cageAlpha = isSubd ? 0.50 : 0.48;

      // Selected face highlights + border edges
      const selFaceEdgeKeys = new Set();
      if (selMode === 'face' && selSet.size > 0) {
        for (const fi of selSet) {
          const f = peMesh.faces[fi];
          if (!f || f.length < 3) continue;
          const a = liftVerts[f[0]];
          for (let i = 1; i < f.length - 1; i++) {
            pushTri(selFaceTris, a, liftVerts[f[i]], liftVerts[f[i + 1]], 0.98, 0.62, 0.16, 0.36);
          }
          for (let i = 0; i < f.length; i++) {
            const u = f[i], v = f[(i + 1) % f.length];
            selFaceEdgeKeys.add(u < v ? `${u}_${v}` : `${v}_${u}`);
          }
        }
      }

      // Control cage edges
      for (let ei = 0; ei < edges.length; ei++) {
        const e = edges[ei];
        const a = liftVerts[e.a], b = liftVerts[e.b];
        const selectedEdge = (selMode === 'edge' && selSet.has(ei)) ||
          (selMode === 'face' && selFaceEdgeKeys.has(e.key)) ||
          (selMode === 'vert' && selSet.has(e.a) && selSet.has(e.b));
        if (selectedEdge) {
          pushSeg(hiLines, a, b, 1.0, 0.70, 0.18, 1.0);
        } else {
          pushSeg(cageLines, a, b, 0.96, 0.91, 0.84, cageAlpha);
        }
      }

      // Vertex beads in Vertex mode (or small endpoint markers on selected edges)
      if (selMode === 'vert') {
        for (let vi = 0; vi < nV; vi++) {
          const w = liftVerts[vi];
          const dCam = Math.hypot(camEye[0] - w[0], camEye[1] - w[1], camEye[2] - w[2]);
          const isSel = selSet.has(vi);
          const s = Math.max(0.015, dCam * (isSel ? 0.0115 : 0.008));
          if (isSel) {
            pushDiamond(vertBeadsTop, w, s, 1.0, 0.68, 0.16, 1.0);
          } else {
            pushDiamond(vertBeadsDepth, w, s, 0.94, 0.92, 0.88, 0.92);
          }
        }
      } else if (selMode === 'edge' && selSet.size > 0) {
        const endVerts = new Set();
        for (const ei of selSet) {
          const e = edges[ei];
          if (e) { endVerts.add(e.a); endVerts.add(e.b); }
        }
        for (const vi of endVerts) {
          const w = liftVerts[vi];
          const dCam = Math.hypot(camEye[0] - w[0], camEye[1] - w[1], camEye[2] - w[2]);
          pushDiamond(vertBeadsTop, w, Math.max(0.013, dCam * 0.008), 1.0, 0.74, 0.24, 0.95);
        }
      }

      gl.uniform1f(this.lineLoc.uFadeRadius, -1.0);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      if (selFaceTris.length > 0) {
        this._uploadDynArray(selFaceTris);
        gl.drawArrays(gl.TRIANGLES, 0, selFaceTris.length / 7);
      }
      if (cageLines.length > 0) {
        this._uploadDynArray(cageLines);
        gl.drawArrays(gl.LINES, 0, cageLines.length / 7);
      }
      if (vertBeadsDepth.length > 0) {
        this._uploadDynArray(vertBeadsDepth);
        gl.drawArrays(gl.TRIANGLES, 0, vertBeadsDepth.length / 7);
      }

      // Highlighted selected edges & selected verts pop crisply on top (or when SubD wraps inside cage)
      if (hiLines.length > 0) {
        if (isSubd) gl.disable(gl.DEPTH_TEST);
        this._uploadDynArray(hiLines);
        gl.drawArrays(gl.LINES, 0, hiLines.length / 7);
        if (isSubd) gl.enable(gl.DEPTH_TEST);
      }
      if (vertBeadsTop.length > 0) {
        gl.disable(gl.DEPTH_TEST);
        this._uploadDynArray(vertBeadsTop);
        gl.drawArrays(gl.TRIANGLES, 0, vertBeadsTop.length / 7);
        gl.enable(gl.DEPTH_TEST);
      }

      // Interactive golden Normal Extrude handle sticking straight out of selected face(s)
      if (polyEditOverlay.extrudeHandle) {
        const eh = polyEditOverlay.extrudeHandle;
        const o = eh.origin, n = eh.normal, len = eh.len || 0.34;
        const tip = [o[0] + n[0] * len, o[1] + n[1] * len, o[2] + n[2] * len];
        const ehLines = [];
        const ehTris = [];
        pushSeg(ehLines, o, tip, 1.0, 0.78, 0.24, 0.98);
        pushDiamond(ehTris, tip, Math.max(0.022, len * 0.088), 1.0, 0.72, 0.18, 1.0);
        gl.disable(gl.DEPTH_TEST);
        this._uploadDynArray(ehLines);
        gl.drawArrays(gl.LINES, 0, ehLines.length / 7);
        this._uploadDynArray(ehTris);
        gl.drawArrays(gl.TRIANGLES, 0, ehTris.length / 7);
        gl.enable(gl.DEPTH_TEST);
      }

      gl.depthMask(true);
      if (!this.sliceEnabled) gl.enable(gl.CULL_FACE);
    }

    // 4. Unified Always-On-Top 3D Transform Gizmos (Move Arrows / Size Cubes / Turn Rings / Tube Path Beads)
    if (gizmo) {
      const gLines = [];
      const gTris = [];
      const addGLine = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
        gLines.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
      };
      const addGTri = (a, b, c, r, g, bl, al) => {
        gTris.push(
          a[0], a[1], a[2], r, g, bl, al,
          b[0], b[1], b[2], r, g, bl, al,
          c[0], c[1], c[2], r, g, bl, al
        );
      };
      const addSolidCube = (cx, cy, cz, s, r, g, b, al) => {
        const v = [
          [cx - s, cy - s, cz - s], [cx + s, cy - s, cz - s], [cx + s, cy + s, cz - s], [cx - s, cy + s, cz - s],
          [cx - s, cy - s, cz + s], [cx + s, cy - s, cz + s], [cx + s, cy + s, cz + s], [cx - s, cy + s, cz + s]
        ];
        const faces = [
          [0, 1, 2, 3, 0.78], [4, 5, 6, 7, 0.96],
          [0, 4, 7, 3, 0.84], [1, 5, 6, 2, 0.92],
          [3, 2, 6, 7, 1.00], [0, 1, 5, 4, 0.72]
        ];
        for (const [i0, i1, i2, i3, sh] of faces) {
          addGTri(v[i0], v[i1], v[i2], r * sh, g * sh, b * sh, al);
          addGTri(v[i0], v[i2], v[i3], r * sh, g * sh, b * sh, al);
        }
      };
      const addOctaBead = (cx, cy, cz, s, r, g, b, al) => {
        const top = [cx, cy + s, cz], bot = [cx, cy - s, cz];
        const ring = [[cx + s, cy, cz], [cx, cy, cz + s], [cx - s, cy, cz], [cx, cy, cz - s]];
        for (let i = 0; i < 4; i++) {
          const a = ring[i], nb = ring[(i + 1) & 3];
          const shT = 0.88 + 0.12 * (i & 1);
          const shB = 0.68 + 0.12 * (i & 1);
          addGTri(top, a, nb, r * shT, g * shT, b * shT, al);
          addGTri(bot, nb, a, r * shB, g * shB, b * shB, al);
        }
      };

      const axesSpec = [
        { id: 'x', d: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1], col: [0.95, 0.36, 0.32] },
        { id: 'y', d: [0, 1, 0], u: [1, 0, 0], v: [0, 0, 1], col: [0.34, 0.86, 0.48] },
        { id: 'z', d: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0], col: [0.32, 0.66, 0.98] }
      ];

      if (gizmo.kind === 'move' && gizmo.center) {
        const [cx, cy, cz] = gizmo.center;
        const len = gizmo.len || 0.75;
        const pad = gizmo.pad || len * 0.44;
        const active = gizmo.activeAxis || null;

        // Translucent Amber XZ floor-slide square between Red X and Blue Z
        const xzAct = active === 'xz';
        const xzDim = active && !xzAct;
        const p0 = [cx + pad * 0.20, cy, cz + pad * 0.20];
        const p1 = [cx + pad,        cy, cz + pad * 0.20];
        const p2 = [cx + pad,        cy, cz + pad];
        const p3 = [cx + pad * 0.20, cy, cz + pad];
        const xzFillA = xzAct ? 0.48 : (xzDim ? 0.08 : 0.24);
        const xzLineA = xzAct ? 1.00 : (xzDim ? 0.22 : 0.85);
        addGTri(p0, p1, p2, 0.96, 0.66, 0.22, xzFillA);
        addGTri(p0, p2, p3, 0.96, 0.66, 0.22, xzFillA);
        addGLine(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], 0.98, 0.72, 0.26, xzLineA);
        addGLine(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], 0.98, 0.72, 0.26, xzLineA);
        addGLine(p2[0], p2[1], p2[2], p3[0], p3[1], p3[2], 0.98, 0.72, 0.26, xzLineA);
        addGLine(p3[0], p3[1], p3[2], p0[0], p0[1], p0[2], 0.98, 0.72, 0.26, xzLineA);

        const coneLen = len * 0.24;
        const coneRad = len * 0.072;
        const shaftEnd = len - coneLen * 0.85;
        for (const ax of axesSpec) {
          const isAct = active === ax.id;
          const isDim = active && !isAct && !(active === 'xz' && (ax.id === 'x' || ax.id === 'z'));
          const al = isAct ? 1.0 : (isDim ? 0.26 : 0.94);
          const boost = isAct ? 0.14 : 0;
          const r = Math.min(1, ax.col[0] + boost);
          const g = Math.min(1, ax.col[1] + boost);
          const bl = Math.min(1, ax.col[2] + boost);

          addGLine(cx, cy, cz, cx + ax.d[0] * shaftEnd, cy + ax.d[1] * shaftEnd, cz + ax.d[2] * shaftEnd, r, g, bl, al);

          const tip = [cx + ax.d[0] * len, cy + ax.d[1] * len, cz + ax.d[2] * len];
          const base = [cx + ax.d[0] * (len - coneLen), cy + ax.d[1] * (len - coneLen), cz + ax.d[2] * (len - coneLen)];
          const segs = 8;
          for (let i = 0; i < segs; i++) {
            const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
            const c0 = Math.cos(a0) * coneRad, s0 = Math.sin(a0) * coneRad;
            const c1 = Math.cos(a1) * coneRad, s1 = Math.sin(a1) * coneRad;
            const v0 = [base[0] + ax.u[0] * c0 + ax.v[0] * s0, base[1] + ax.u[1] * c0 + ax.v[1] * s0, base[2] + ax.u[2] * c0 + ax.v[2] * s0];
            const v1 = [base[0] + ax.u[0] * c1 + ax.v[0] * s1, base[1] + ax.u[1] * c1 + ax.v[1] * s1, base[2] + ax.u[2] * c1 + ax.v[2] * s1];
            const shade = 0.82 + 0.18 * Math.cos(a0 - 0.6);
            addGTri(tip, v0, v1, r * shade, g * shade, bl * shade, al);
          }
        }
      } else if (gizmo.kind === 'scale' && gizmo.center) {
        const [cx, cy, cz] = gizmo.center;
        const len = gizmo.len || 0.75;
        const cubeHalf = len * 0.085;
        const active = gizmo.activeAxis || null;
        for (const ax of axesSpec) {
          const isAct = active === ax.id;
          const isDim = active && !isAct;
          const al = isAct ? 1.0 : (isDim ? 0.25 : 0.94);
          const boost = isAct ? 0.14 : 0;
          const r = Math.min(1, ax.col[0] + boost);
          const g = Math.min(1, ax.col[1] + boost);
          const bl = Math.min(1, ax.col[2] + boost);
          const tx = cx + ax.d[0] * len, ty = cy + ax.d[1] * len, tz = cz + ax.d[2] * len;
          addGLine(cx, cy, cz, tx, ty, tz, r, g, bl, al);
          addSolidCube(tx, ty, tz, isAct ? cubeHalf * 1.25 : cubeHalf, r, g, bl, al);
        }
      } else if (gizmo.kind === 'rotate' && gizmo.center) {
        const [cx, cy, cz] = gizmo.center;
        const rad = gizmo.radius || 0.66;
        const active = gizmo.activeAxis || null;
        const segs = 40;
        for (const ax of axesSpec) {
          const isAct = active === ax.id;
          const isDim = active && !isAct;
          const al = isAct ? 1.0 : (isDim ? 0.20 : 0.86);
          const boost = isAct ? 0.15 : 0;
          const r = Math.min(1, ax.col[0] + boost);
          const g = Math.min(1, ax.col[1] + boost);
          const bl = Math.min(1, ax.col[2] + boost);
          const rr = isAct ? rad * 1.03 : rad;
          for (let i = 0; i < segs; i++) {
            const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
            const c0 = Math.cos(a0) * rr, s0 = Math.sin(a0) * rr;
            const c1 = Math.cos(a1) * rr, s1 = Math.sin(a1) * rr;
            addGLine(
              cx + ax.u[0] * c0 + ax.v[0] * s0, cy + ax.u[1] * c0 + ax.v[1] * s0, cz + ax.u[2] * c0 + ax.v[2] * s0,
              cx + ax.u[0] * c1 + ax.v[0] * s1, cy + ax.u[1] * c1 + ax.v[1] * s1, cz + ax.u[2] * c1 + ax.v[2] * s1,
              r, g, bl, al
            );
          }
        }
      } else if (gizmo.kind === 'path' && Array.isArray(gizmo.points) && gizmo.points.length >= 2) {
        const pts = gizmo.points;
        const beadR = Math.max(0.032, (gizmo.beadSize || 0.055));
        for (let i = 0; i < pts.length - 1; i++) {
          const a = pts[i], b = pts[i + 1];
          addGLine(a[0], a[1], a[2], b[0], b[1], b[2], 0.98, 0.76, 0.30, 0.92);
        }
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          const isAct = i === gizmo.activeIdx;
          const r = isAct ? 1.0 : 0.96;
          const g = isAct ? 0.95 : 0.62;
          const b = isAct ? 0.80 : 0.22;
          addOctaBead(p[0], p[1], p[2], isAct ? beadR * 1.38 : beadR, r, g, b, 1.0);
        }
      }

      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.uniform1f(this.lineLoc.uFadeRadius, -1.0);
      if (gTris.length > 0) {
        this._uploadDynArray(gTris);
        gl.drawArrays(gl.TRIANGLES, 0, gTris.length / 7);
      }
      if (gLines.length > 0) {
        this._uploadDynArray(gLines);
        gl.drawArrays(gl.LINES, 0, gLines.length / 7);
      }
      gl.enable(gl.CULL_FACE);
      gl.enable(gl.DEPTH_TEST);
    }

    // 5. Render live 3D Surface Sculpt Brush Ring (+ optional Mirror X ghost ring)
    if (sculptCursor && sculptCursor.pos && sculptCursor.radius > 0.005) {
      const brushColors = {
        build: [0.98, 0.62, 0.20],
        carve: [0.95, 0.34, 0.32],
        smooth: [0.36, 0.76, 0.98],
        grab: [0.98, 0.84, 0.28],
        flatten: [0.68, 0.90, 0.42],
        crease: [0.88, 0.48, 0.96]
      };
      const bc = brushColors[sculptCursor.brush] || brushColors.build;
      const ringLines = [];
      const emitTangentRing = (center, normal, rad, r, g, b, alpha, stampAngle = null) => {
        const nLen = Math.hypot(normal[0], normal[1], normal[2]) || 1;
        const nx = normal[0] / nLen, ny = normal[1] / nLen, nz = normal[2] / nLen;
        const refX = Math.abs(ny) < 0.9 ? 0 : 1;
        const refY = Math.abs(ny) < 0.9 ? 1 : 0;
        const refZ = 0;
        let ux = refY * nz - refZ * ny;
        let uy = refZ * nx - refX * nz;
        let uz = refX * ny - refY * nx;
        const ul = Math.hypot(ux, uy, uz) || 1;
        ux /= ul; uy /= ul; uz /= ul;
        const vx = ny * uz - nz * uy;
        const vy = nz * ux - nx * uz;
        const vz = nx * uy - ny * ux;
        const lift = 0.008;
        const cx = center[0] + nx * lift, cy = center[1] + ny * lift, cz = center[2] + nz * lift;
        const segs = 36;
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
          const c0 = Math.cos(a0) * rad, s0 = Math.sin(a0) * rad;
          const c1 = Math.cos(a1) * rad, s1 = Math.sin(a1) * rad;
          ringLines.push(
            cx + ux * c0 + vx * s0, cy + uy * c0 + vy * s0, cz + uz * c0 + vz * s0, r, g, b, alpha,
            cx + ux * c1 + vx * s1, cy + uy * c1 + vy * s1, cz + uz * c1 + vz * s1, r, g, b, alpha
          );
        }
        // Subtle center dot crosshair
        const dotR = rad * 0.12;
        ringLines.push(
          cx - ux * dotR, cy - uy * dotR, cz - uz * dotR, r, g, b, alpha * 0.75,
          cx + ux * dotR, cy + uy * dotR, cz + uz * dotR, r, g, b, alpha * 0.75,
          cx - vx * dotR, cy - vy * dotR, cz - vz * dotR, r, g, b, alpha * 0.75,
          cx + vx * dotR, cy + vy * dotR, cz + vz * dotR, r, g, b, alpha * 0.75
        );
        // Live Stamp drag radius & orientation ray!
        if (stampAngle != null) {
          const ca = Math.cos(stampAngle) * rad, sa = Math.sin(stampAngle) * rad;
          ringLines.push(
            cx, cy, cz, r, g, b, alpha * 0.9,
            cx + ux * ca + vx * sa, cy + uy * ca + vy * sa, cz + uz * ca + vz * sa, r, g, b, alpha * 0.95
          );
        }
      };
      emitTangentRing(sculptCursor.pos, sculptCursor.normal || [0, 1, 0], sculptCursor.radius, bc[0], bc[1], bc[2], 0.94, sculptCursor.stampAngle ?? null);
      if (sculptCursor.mirrorPos) {
        const mAng = sculptCursor.stampAngle != null ? -sculptCursor.stampAngle : null;
        emitTangentRing(sculptCursor.mirrorPos, sculptCursor.mirrorNormal || [0, 1, 0], sculptCursor.radius, bc[0], bc[1], bc[2], 0.45, mAng);
      }
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(this.lineLoc.uFadeRadius, -1.0);
      this._uploadDynArray(ringLines);
      gl.drawArrays(gl.LINES, 0, ringLines.length / 7);
      gl.enable(gl.DEPTH_TEST);
    }

    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    return true;
  }
}
