// Interactive 3D Orientation View Cube (HTML5 Canvas)
// Replaces multiple flat camera buttons with ONE tactile 3D cube:
//  - Live-synced 3D orientation (FRONT / BACK / RIGHT / LEFT / TOP / BOT)
//  - Tap any face, edge, or corner to smoothly glide to that exact angle & frame the model
//  - Drag directly on the cube to orbit from ANY tool (even while in Draw or Move!)
//  - Double-tap to reset to classic 3/4 view

import { updateSoftAxisLock } from './gizmo.js';

const VERTS = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1]
];

// Each face: 4 CCW vertex indices, outward normal, local U/V axes for face-corner hit testing, and clear label
const FACES = [
  { id: 'front',  label: 'FRONT', idx: [4, 5, 6, 7], n: [0, 0, 1],  u: [1, 0, 0],  v: [0, 1, 0],  tint: [52, 48, 43] },
  { id: 'back',   label: 'BACK',  idx: [1, 0, 3, 2], n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0],  tint: [42, 39, 36] },
  { id: 'right',  label: 'RIGHT', idx: [5, 1, 2, 6], n: [1, 0, 0],  u: [0, 0, -1], v: [0, 1, 0],  tint: [48, 44, 40] },
  { id: 'left',   label: 'LEFT',  idx: [0, 4, 7, 3], n: [-1, 0, 0], u: [0, 0, 1],  v: [0, 1, 0],  tint: [44, 41, 37] },
  { id: 'top',    label: 'TOP',   idx: [7, 6, 2, 3], n: [0, 1, 0],  u: [1, 0, 0],  v: [0, 0, -1], tint: [60, 55, 49] },
  { id: 'bottom', label: 'BOT',   idx: [0, 1, 5, 4], n: [0, -1, 0], u: [1, 0, 0],  v: [0, 0, 1],  tint: [35, 33, 30] }
];

// Convert any 3D viewing direction (pointing from target -> eye) to clean (yaw, pitch)
export function dirToYawPitch(dx, dy, dz) {
  const len = Math.hypot(dx, dy, dz) || 1;
  const nx = dx / len, ny = dy / len, nz = dz / len;
  const pitch = Math.max(-1.46, Math.min(1.48, Math.asin(Math.max(-1, Math.min(1, ny)))));
  const horiz = Math.hypot(nx, nz);
  const yaw = horiz > 1e-4 ? Math.atan2(nx, nz) : 0;
  return { yaw, pitch };
}

export class ViewCube {
  constructor(canvas, { onSnapDirection, onOrbitDrag, onReset }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onSnapDirection = onSnapDirection;
    this.onOrbitDrag = onOrbitDrag;
    this.onReset = onReset;

    this.yaw = 0.55;
    this.pitch = 0.30;
    this.hoverZone = null;
    this.drag = null;
    this._lastTapTime = 0;
    this._projectedFaces = [];
    this._basis = null;
    this._lastRenderKey = '';
    this.theme = 'carbon';
    this.lightTheme = false;
    this.accentHex = '#efeae1';

    this._bindEvents();
  }

  setTheme(theme, accentHex = null) {
    const next = theme === 'paper' ? 'paper' : (theme === 'stone' ? 'stone' : 'carbon');
    const nextAccent = accentHex || this.accentHex;
    if (this.theme === next && this.accentHex === nextAccent) return;
    this.theme = next;
    this.lightTheme = next === 'paper';
    this.accentHex = nextAccent;
    this._lastRenderKey = '';
    this.render(this.yaw, this.pitch);
  }

  setLightTheme(isLight) {
    this.setTheme(isLight ? 'paper' : 'carbon');
  }

  _cameraBasis(yaw, pitch) {
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    // z points from target -> eye (matching mat4LookAt)
    const zx = cp * sy, zy = sp, zz = cp * cy;
    // x = normalize(up(0,1,0) x z) = normalize(zz, 0, -zx) -> right on screen
    let xx = zz, xy = 0, xz = -zx;
    let xl = Math.hypot(xx, xz);
    if (xl < 1e-5) { xx = 1; xz = 0; xl = 1; }
    xx /= xl; xz /= xl;
    // y = z x x -> up on screen
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    return { x: [xx, xy, xz], y: [yx, yy, yz], z: [zx, zy, zz] };
  }

  _project(pt, b, cx, cy, scale) {
    const sx = pt[0] * b.x[0] + pt[1] * b.x[1] + pt[2] * b.x[2];
    const sy = pt[0] * b.y[0] + pt[1] * b.y[1] + pt[2] * b.y[2];
    const sz = pt[0] * b.z[0] + pt[1] * b.z[1] + pt[2] * b.z[2];
    return [cx + sx * scale, cy - sy * scale, sz];
  }

  _pointInQuad(px, py, q) {
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) & 3];
      const cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
      if (Math.abs(cross) < 1e-6) continue;
      const s = cross > 0 ? 1 : -1;
      if (sign === 0) sign = s;
      else if (sign !== s) return false;
    }
    return true;
  }

  // Hit test a 2D point on the cube -> face center, edge, or 3/4 corner direction!
  _hitTest(px, py) {
    const rect = this.canvas.getBoundingClientRect();
    const cx = rect.width * 0.5, cy = rect.height * 0.5;
    const scale = rect.width * 0.275;
    const b = this._basis || this._cameraBasis(this.yaw, this.pitch);

    // Check front-to-back across visible faces
    for (let i = this._projectedFaces.length - 1; i >= 0; i--) {
      const pf = this._projectedFaces[i];
      if (!this._pointInQuad(px, py, pf.pts)) continue;
      const f = pf.face;

      // Intersect orthographic ray through (px, py) with face plane dot(P, n) = 1
      const sx = (px - cx) / scale;
      const sy = (cy - py) / scale;
      const rx = sx * b.x[0] + sy * b.y[0];
      const ry = sx * b.x[1] + sy * b.y[1];
      const rz = sx * b.x[2] + sy * b.y[2];
      const denom = b.z[0] * f.n[0] + b.z[1] * f.n[1] + b.z[2] * f.n[2];
      if (denom < 0.05) continue;
      const t = (1 - (rx * f.n[0] + ry * f.n[1] + rz * f.n[2])) / denom;
      const wx = rx + b.z[0] * t;
      const wy = ry + b.z[1] * t;
      const wz = rz + b.z[2] * t;

      const uVal = wx * f.u[0] + wy * f.u[1] + wz * f.u[2];
      const vVal = wx * f.v[0] + wy * f.v[1] + wz * f.v[2];
      const edgeThresh = 0.60;
      const uEdge = Math.abs(uVal) > edgeThresh ? Math.sign(uVal) : 0;
      const vEdge = Math.abs(vVal) > edgeThresh ? Math.sign(vVal) : 0;

      // Combine face normal with tapped edge/corner offsets for exact 26-angle snapping!
      const dx = f.n[0] + f.u[0] * uEdge * 0.85 + f.v[0] * vEdge * 0.85;
      const dy = f.n[1] + f.u[1] * uEdge * 0.85 + f.v[1] * vEdge * 0.85;
      const dz = f.n[2] + f.u[2] * uEdge * 0.85 + f.v[2] * vEdge * 0.85;

      const kind = (uEdge !== 0 && vEdge !== 0) ? 'corner' : ((uEdge !== 0 || vEdge !== 0) ? 'edge' : 'face');
      const label = kind === 'face' ? f.label : (kind === 'corner' ? '3/4 Angle' : `${f.label} Tilt`);
      return { faceId: f.id, kind, dir: [dx, dy, dz], label, uEdge, vEdge };
    }
    return null;
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('pointerdown', e => {
      e.preventDefault();
      e.stopPropagation();
      c.setPointerCapture(e.pointerId);
      const rect = c.getBoundingClientRect();
      this.drag = {
        id: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        localX: e.clientX - rect.left,
        localY: e.clientY - rect.top,
        lastX: e.clientX,
        lastY: e.clientY,
        axisLock: 'none',
        moved: false
      };
    });

    c.addEventListener('pointermove', e => {
      const rect = c.getBoundingClientRect();
      const lx = e.clientX - rect.left, ly = e.clientY - rect.top;
      if (this.drag && this.drag.id === e.pointerId) {
        const totalDx = e.clientX - this.drag.startX;
        const totalDy = e.clientY - this.drag.startY;
        if (!this.drag.moved && Math.hypot(totalDx, totalDy) >= 5) {
          this.drag.moved = true;
        }
        if (this.drag.moved) {
          this.drag.axisLock = updateSoftAxisLock(this.drag.axisLock, totalDx, totalDy, {
            engagePx: 7,
            ratio: 0.28,
            breakawayPx: 22
          });
          let dx = e.clientX - this.drag.lastX;
          let dy = e.clientY - this.drag.lastY;
          this.drag.lastX = e.clientX;
          this.drag.lastY = e.clientY;
          if (this.drag.axisLock === 'h') dy = 0;
          else if (this.drag.axisLock === 'v') dx = 0;
          this.onOrbitDrag?.(dx, dy);
        }
        return;
      }
      this.hoverZone = this._hitTest(lx, ly);
    });

    const onEnd = e => {
      if (!this.drag || this.drag.id !== e.pointerId) return;
      const d = this.drag;
      this.drag = null;
      if (d.moved) return;

      const now = performance.now();
      if (now - this._lastTapTime < 300) {
        this._lastTapTime = 0;
        this.onReset?.();
        return;
      }
      this._lastTapTime = now;

      const hit = this._hitTest(d.localX, d.localY);
      if (hit) {
        this.onSnapDirection?.(hit.dir, hit.label);
      } else {
        this.onReset?.();
      }
    };
    c.addEventListener('pointerup', onEnd);
    c.addEventListener('pointercancel', () => { this.drag = null; });
    c.addEventListener('pointerleave', () => { this.hoverZone = null; });
  }

  render(yaw, pitch) {
    this.yaw = yaw;
    this.pitch = pitch;

    const hoverKey = this.hoverZone
      ? `${this.hoverZone.faceId}:${this.hoverZone.kind}:${this.hoverZone.uEdge}:${this.hoverZone.vEdge}`
      : '';
    const key = `${yaw.toFixed(4)}|${pitch.toFixed(4)}|${hoverKey}|${this.lightTheme ? 1 : 0}`;
    if (key === this._lastRenderKey) return;
    this._lastRenderKey = key;

    const c = this.canvas;
    const size = c.clientWidth || 56;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxSize = Math.round(size * dpr);
    if (c.width !== pxSize || c.height !== pxSize) {
      c.width = pxSize;
      c.height = pxSize;
    }

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);

    const cx = size * 0.5, cy = size * 0.5;
    const scale = size * 0.265;
    const b = this._cameraBasis(yaw, pitch);
    this._basis = b;
    const theme = this.theme || (this.lightTheme ? 'paper' : 'carbon');
    const isPaper = theme === 'paper';
    const isStone = theme === 'stone';
    const accent = this.accentHex || (isPaper ? '#1e1d1b' : '#efeae1');

    // Matte studio instrument ring behind cube (zero blue cast)
    ctx.beginPath();
    ctx.arc(cx, cy, size * 0.46, 0, Math.PI * 2);
    ctx.fillStyle = isPaper
      ? 'rgba(246, 244, 239, 0.84)'
      : (isStone ? 'rgba(54, 52, 49, 0.78)' : 'rgba(24, 24, 26, 0.80)');
    ctx.fill();
    ctx.strokeStyle = isPaper
      ? 'rgba(22, 20, 18, 0.14)'
      : 'rgba(255, 255, 255, 0.12)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Depth-sorted X/Y/Z orientation triad hugging the (-1,-1,-1) cube corner
    const origin = this._project([-1.14, -1.14, -1.14], b, cx, cy, scale);
    const axisSegs = [
      { end: this._project([-0.38, -1.14, -1.14], b, cx, cy, scale), col: 'rgba(218, 88, 76, 0.86)' },
      { end: this._project([-1.14, -0.38, -1.14], b, cx, cy, scale), col: 'rgba(104, 186, 118, 0.86)' },
      { end: this._project([-1.14, -1.14, -0.38], b, cx, cy, scale), col: 'rgba(138, 152, 166, 0.86)' }
    ];
    const drawAxes = frontPass => {
      for (const ax of axisSegs) {
        const midZ = (origin[2] + ax.end[2]) * 0.5;
        if (frontPass ? (midZ < 0) : (midZ >= 0)) continue;
        ctx.beginPath();
        ctx.moveTo(origin[0], origin[1]);
        ctx.lineTo(ax.end[0], ax.end[1]);
        ctx.strokeStyle = ax.col;
        ctx.lineWidth = 1.7;
        ctx.lineCap = 'round';
        ctx.stroke();
      }
    };
    drawAxes(false);

    const pVerts = VERTS.map(v => this._project(v, b, cx, cy, scale));

    // Sort visible faces back-to-front
    const vis = [];
    for (const f of FACES) {
      const nz = f.n[0] * b.z[0] + f.n[1] * b.z[1] + f.n[2] * b.z[2];
      if (nz <= 0.02) continue;
      const pts = f.idx.map(i => pVerts[i]);
      const avgZ = (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) * 0.25;
      vis.push({ face: f, pts, nz, avgZ });
    }
    vis.sort((a, b2) => a.avgZ - b2.avgZ);
    this._projectedFaces = vis;

    // Draw each visible cube face with clean lighting & crisp label
    for (const item of vis) {
      const { face, pts, nz } = item;
      const isHover = this.hoverZone && this.hoverZone.faceId === face.id && this.hoverZone.kind === 'face';

      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[2][0], pts[2][1]);
      ctx.lineTo(pts[3][0], pts[3][1]);
      ctx.closePath();

      const shade = 0.72 + 0.34 * nz;
      if (isPaper) {
        const v = Math.round(218 + 30 * nz);
        ctx.fillStyle = isHover
          ? 'rgba(30, 29, 27, 0.16)'
          : `rgba(${v}, ${v - 2}, ${v - 5}, 0.92)`;
      } else if (isStone) {
        const v = Math.round(62 + 34 * nz);
        ctx.fillStyle = isHover
          ? 'rgba(239, 234, 225, 0.26)'
          : `rgba(${v + 2}, ${v}, ${v - 2}, 0.88)`;
      } else {
        const base = Math.round((34 + 22 * nz) * shade);
        ctx.fillStyle = isHover
          ? 'rgba(239, 234, 225, 0.24)'
          : `rgba(${base}, ${base}, ${base + 1}, 0.90)`;
      }
      ctx.fill();

      ctx.strokeStyle = isHover
        ? accent
        : (isPaper ? 'rgba(22, 20, 18, 0.22)' : 'rgba(255, 255, 255, 0.18)');
      ctx.lineWidth = 1;
      ctx.lineJoin = 'round';
      ctx.stroke();

      // Draw crisp 3D-projected face label directly onto the face quad (foreshortens cleanly, never bleeds past edges!)
      if (nz > 0.25) {
        const pc = this._project(face.n, b, cx, cy, scale);
        const pu = this._project([face.n[0] + face.u[0], face.n[1] + face.u[1], face.n[2] + face.u[2]], b, cx, cy, scale);
        const pv = this._project([face.n[0] - face.v[0], face.n[1] - face.v[1], face.n[2] - face.v[2]], b, cx, cy, scale);
        const ux = (pu[0] - pc[0]) / 24, uy = (pu[1] - pc[1]) / 24;
        const vx = (pv[0] - pc[0]) / 24, vy = (pv[1] - pc[1]) / 24;
        ctx.save();
        ctx.clip();
        ctx.transform(ux, uy, vx, vy, pc[0], pc[1]);
        ctx.font = '800 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const alpha = Math.min(0.95, (nz - 0.16) * 1.35).toFixed(2);
        ctx.fillStyle = isHover
          ? accent
          : (isPaper ? `rgba(22, 20, 18, ${alpha})` : `rgba(238, 236, 232, ${alpha})`);
        ctx.fillText(face.label, 0, 0.5);
        ctx.restore();
      }
    }

    // Highlight hovered edge or 3/4 corner with a crisp dot
    if (this.hoverZone && this.hoverZone.kind !== 'face') {
      const f = FACES.find(x => x.id === this.hoverZone.faceId);
      if (f) {
        const hx = f.n[0] + f.u[0] * this.hoverZone.uEdge + f.v[0] * this.hoverZone.vEdge;
        const hy = f.n[1] + f.u[1] * this.hoverZone.uEdge + f.v[1] * this.hoverZone.vEdge;
        const hz = f.n[2] + f.u[2] * this.hoverZone.uEdge + f.v[2] * this.hoverZone.vEdge;
        const hp = this._project([hx, hy, hz], b, cx, cy, scale);
        ctx.beginPath();
        ctx.arc(hp[0], hp[1], 3.2, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();
      }
    }

    drawAxes(true);
  }
}
