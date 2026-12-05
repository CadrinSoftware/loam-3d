import {
  expandRoundedLoop,
  latheBounds,
  latheFromMillimetres,
  latheInMillimetres,
  latheProblem,
  outlineBounds,
  outlineProblem,
  profileFromMillimetres,
  profileInMillimetres
} from './outline.js';

const SPIN_TEMPLATES = {
  vase: {
    closed: false,
    sides: 0,
    points: [[0, -28], [14, -28, 3], [22, -6, 10], [11, 14, 7], [16, 28, 3], [0, 28]]
  },
  bowl: {
    closed: false,
    sides: 0,
    points: [[0, -20], [16, -20, 4], [28, 4, 12], [26, 18, 2], [21, 18, 2], [22, 4, 9], [12, -14, 4], [0, -14]]
  },
  wheel: {
    closed: true,
    sides: 0,
    points: [[8, -14], [24, -14, 4], [26, -6, 3], [26, 6, 3], [24, 14, 4], [8, 14]]
  }
};

export class OutlineEditor {
  constructor() {
    this.dialog = document.getElementById('outlineDialog');
    this.pad = document.getElementById('outlinePad');
    this.thickness = document.getElementById('outlineThickness');
    this.thicknessRow = document.getElementById('outlineThicknessRow');
    this.loopBar = document.getElementById('outlineLoopBar');
    this.spinBar = document.getElementById('spinControls');
    this.spinTemplates = document.getElementById('spinTemplates');
    this.curveSlider = document.getElementById('cornerCurveSlider');
    this.curveVal = document.getElementById('cornerCurveVal');
    this.apply = document.getElementById('applyOutline');
    this.remove = document.getElementById('removeCorner');
    this.ctx = this.pad.getContext('2d');

    this.mode = 'outline'; // 'outline' | 'lathe'
    this.points = [];
    this.holes = [];
    this.activeLoop = -1; // -1 = outer/main, >= 0 = hole index
    this.latheClosed = false;
    this.latheSides = 0;

    document.getElementById('cancelOutline').onclick = () => this.dialog.close();
    this.dialog.addEventListener('close', () => { this.drag = null; this.onApply = null; });
    this.thickness.addEventListener('input', () => this.update());

    this.remove.onclick = () => {
      const loop = this.currentLoop();
      if (!loop || !loop.length) return;
      loop.splice(this.selected, 1);
      this.selected = Math.min(this.selected, loop.length - 1);
      this.update();
    };

    this.curveSlider.addEventListener('input', () => {
      const loop = this.currentLoop();
      if (!loop || this.selected < 0 || this.selected >= loop.length) return;
      const r = parseFloat(this.curveSlider.value) || 0;
      const pt = loop[this.selected];
      loop[this.selected] = r > 0.05 ? [pt[0], pt[1], r] : [pt[0], pt[1]];
      this.update();
    });

    document.querySelectorAll('#spinTypeGroup .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.latheClosed = btn.dataset.spinclosed === '1';
        this._syncSpinControls();
        this.update();
      });
    });

    document.querySelectorAll('#spinSidesGroup .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.latheSides = parseInt(btn.dataset.sides, 10) || 0;
        this._syncSpinControls();
        this.update();
      });
    });

    document.querySelectorAll('#spinTemplates .tpl-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        const tpl = SPIN_TEMPLATES[btn.dataset.spintpl];
        if (!tpl) return;
        this.points = tpl.points.map(p => [...p]);
        this.latheClosed = tpl.closed;
        this.selected = this.points.length - 1;
        this._syncSpinControls();
        this.update();
      });
    });

    this.apply.onclick = () => {
      if (this.apply.disabled) return;
      if (this.mode === 'lathe') {
        const result = latheFromMillimetres(this.points, this.latheSides, this.latheClosed);
        this.onApply(result);
      } else {
        const cleanHoles = this.holes.filter(h => h.length > 0);
        const profile = profileFromMillimetres(this.points, this.thickness.valueAsNumber, cleanHoles);
        this.onApply(profile);
      }
      this.dialog.close();
    };

    this.pad.onpointerdown = event => this.pointerDown(event);
    this.pad.onpointermove = event => this.pointerMove(event);
    this.pad.onpointerup = event => this.pointerEnd(event, false);
    this.pad.onpointercancel = event => this.pointerEnd(event, true);
    new ResizeObserver(() => { if (this.dialog.open) this.draw(); }).observe(this.pad);
  }

  currentLoop() {
    if (this.mode === 'lathe' || this.activeLoop < 0) return this.points;
    return this.holes[this.activeLoop] || null;
  }

  open(shape, onApply, forcedMode = null) {
    this.mode = forcedMode || (shape?.type === 'lathe' ? 'lathe' : 'outline');
    this.editing = !!shape;
    this.activeLoop = -1;
    this.holes = [];
    this.drag = null;
    this.onApply = onApply;

    if (this.mode === 'lathe') {
      const draft = shape ? latheInMillimetres(shape) : { points: [], sides: 0, closed: false };
      this.points = draft.points.map(p => [...p]);
      this.latheSides = draft.sides || 0;
      this.latheClosed = !!draft.closed;
      this.selected = this.points.length - 1;
      const b = this.points.length ? latheBounds(this.points) : { radius: 0, height: 0 };
      this.span = Math.max(80, Math.ceil(Math.max(b.radius * 2, b.height) * 1.25 / 10) * 10);
      document.getElementById('outlineTitle').textContent = shape ? 'Edit Spin Profile' : 'Spin Profile into 3D';
      document.getElementById('outlineHint').textContent =
        'Tap points right of the gold center line (bottom to top), or pick a starter below.';
      this.apply.textContent = shape ? 'Apply spin' : 'Spin into 3D';
      this.loopBar.classList.add('hidden');
      this.thicknessRow.classList.add('hidden');
      this.spinBar.classList.remove('hidden');
      this.spinTemplates.classList.remove('hidden');
      this._syncSpinControls();
    } else {
      const draft = shape ? profileInMillimetres(shape) : { points: [], holes: [], thickness: 8 };
      this.points = draft.points.map(p => [...p]);
      this.holes = (draft.holes || []).map(h => h.map(p => [...p]));
      this.thickness.value = String(Number(draft.thickness.toFixed(6)));
      this.selected = this.points.length - 1;
      const { width, depth } = this.points.length ? outlineBounds(this.points) : { width: 0, depth: 0 };
      this.span = Math.max(80, Math.ceil(Math.max(width, depth) * 1.2 / 10) * 10);
      document.getElementById('outlineTitle').textContent = shape ? 'Edit Outline' : 'New Outline';
      document.getElementById('outlineHint').textContent = shape
        ? 'Drag a corner, tap an edge to add a point, or add holes.'
        : 'Tap corners in order. Slide Curve to round any corner, or tap + Hole.';
      this.apply.textContent = shape ? 'Apply changes' : 'Make solid';
      this.loopBar.classList.remove('hidden');
      this.thicknessRow.classList.remove('hidden');
      this.spinBar.classList.add('hidden');
      this.spinTemplates.classList.add('hidden');
      this._renderLoopBar();
    }

    this.dialog.showModal();
    this.update();
  }

  _syncSpinControls() {
    document.querySelectorAll('#spinTypeGroup .seg-btn').forEach(b => {
      b.classList.toggle('active', (b.dataset.spinclosed === '1') === this.latheClosed);
    });
    document.querySelectorAll('#spinSidesGroup .seg-btn').forEach(b => {
      b.classList.toggle('active', (parseInt(b.dataset.sides, 10) || 0) === this.latheSides);
    });
  }

  _pruneEmptyHoles() {
    for (let i = this.holes.length - 1; i >= 0; i--) {
      if (i !== this.activeLoop && this.holes[i].length === 0) {
        this.holes.splice(i, 1);
        if (this.activeLoop > i) this.activeLoop--;
      }
    }
  }

  _renderLoopBar() {
    this._pruneEmptyHoles();
    this.loopBar.innerHTML = '';
    const mkBtn = (label, active, cls, onClick) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `loop-chip${active ? ' active' : ''}${cls ? ' ' + cls : ''}`;
      b.textContent = label;
      b.onclick = onClick;
      this.loopBar.appendChild(b);
    };
    mkBtn('Outer', this.activeLoop === -1, '', () => {
      this.activeLoop = -1;
      this.selected = this.points.length - 1;
      this._renderLoopBar();
      this.update();
    });
    this.holes.forEach((_, idx) => {
      mkBtn(`Hole ${idx + 1}`, this.activeLoop === idx, 'hole-chip', () => {
        this.activeLoop = idx;
        this.selected = this.holes[idx].length - 1;
        this._renderLoopBar();
        this.update();
      });
    });
    if (this.holes.length < 4) {
      mkBtn('+ Hole', false, 'add-hole', () => {
        this.holes.push([]);
        this.activeLoop = this.holes.length - 1;
        this.selected = -1;
        this._renderLoopBar();
        this.update();
      });
    }
    if (this.activeLoop >= 0) {
      mkBtn('Del hole', false, 'del-hole', () => {
        this.holes.splice(this.activeLoop, 1);
        this.activeLoop = -1;
        this.selected = this.points.length - 1;
        this._renderLoopBar();
        this.update();
      });
    }
  }

  padPoint(event) {
    const r = this.pad.getBoundingClientRect(), unit = this.span / r.width;
    const limit = Math.floor(this.span / 2 - 5 * unit);
    const snap = value => Math.max(-limit, Math.min(limit, Math.round(value * unit)));
    const sx = snap(event.clientX - r.left - r.width / 2);
    const sy = snap(event.clientY - r.top - r.height / 2);
    if (this.mode === 'lathe') {
      // Right of center axis (r >= 0), +Y upward on screen for intuitive vase/wheel drawing
      let rad = Math.max(0, sx);
      if (!this.latheClosed && rad <= 2) rad = 0;
      return [rad, -sy];
    }
    return [sx, sy];
  }

  nearestEdge(loop, point, limit, closed = true) {
    let index = -1, best = limit * limit;
    const count = closed ? loop.length : loop.length - 1;
    for (let i = 0; i < count; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      const dx = b[0] - a[0], dz = b[1] - a[1], px = point[0] - a[0], pz = point[1] - a[1];
      const t = Math.max(0, Math.min(1, (px * dx + pz * dz) / (dx * dx + dz * dz || 1)));
      const d = (px - t * dx) ** 2 + (pz - t * dz) ** 2;
      if (d < best) { index = i; best = d; }
    }
    return index;
  }

  pointerDown(event) {
    if (!event.isPrimary || event.button !== 0 || this.drag) return;
    event.preventDefault();
    this.thickness.blur();
    const point = this.padPoint(event);
    const reach = 16 * this.span / this.pad.getBoundingClientRect().width;
    const loop = this.currentLoop();
    if (!loop) return;

    let nearest = -1, best = reach;
    loop.forEach((p, i) => {
      const d = Math.hypot(p[0] - point[0], p[1] - point[1]);
      if (d < best) { nearest = i; best = d; }
    });

    let insertAt = loop.length;
    const isClosedLoop = this.mode === 'outline' || this.latheClosed;
    if (nearest < 0 && loop.length >= (isClosedLoop ? 3 : 2)) {
      const edge = this.nearestEdge(loop, point, reach * 0.85, isClosedLoop);
      if (edge >= 0) {
        insertAt = edge + 1;
      } else if (this.editing && this.activeLoop === -1 && this.mode === 'outline') {
        return;
      }
    }

    this.drag = {
      id: event.pointerId,
      index: nearest,
      insertAt,
      start: nearest >= 0 ? [...loop[nearest]] : null,
      x: event.clientX,
      y: event.clientY,
      moved: false
    };
    if (nearest >= 0) {
      this.selected = nearest;
      this._syncCurveSlider();
    }
    this.pad.setPointerCapture(event.pointerId);
    this.draw();
  }

  pointerMove(event) {
    const drag = this.drag;
    if (!drag || drag.id !== event.pointerId) return;
    if (!drag.moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 3) return;
    drag.moved = true;
    const loop = this.currentLoop();
    if (drag.index >= 0 && loop) {
      const np = this.padPoint(event);
      const oldR = loop[drag.index][2];
      loop[drag.index] = oldR > 0 ? [np[0], np[1], oldR] : [np[0], np[1]];
      this.update();
    }
  }

  pointerEnd(event, cancelled) {
    const drag = this.drag;
    if (!drag || drag.id !== event.pointerId) return;
    if (!cancelled) this.pointerMove(event);
    const loop = this.currentLoop();
    if (cancelled && drag.index >= 0 && loop && drag.start) loop[drag.index] = drag.start;
    if (!cancelled && drag.index < 0 && !drag.moved && loop) {
      loop.splice(drag.insertAt, 0, this.padPoint(event));
      this.selected = drag.insertAt;
    }
    this.drag = null;
    this.update();
  }

  _syncCurveSlider() {
    const loop = this.currentLoop();
    const hasSel = !!(loop && this.selected >= 0 && this.selected < loop.length);
    const isOpenEnd = this.mode === 'lathe' && !this.latheClosed &&
      (this.selected === 0 || (loop && this.selected === loop.length - 1));
    this.curveSlider.disabled = !hasSel || isOpenEnd;
    const r = hasSel && !isOpenEnd ? (loop[this.selected][2] || 0) : 0;
    this.curveSlider.value = String(r);
    this.curveVal.textContent = r <= 0.05 ? 'Sharp' : `${Number(r.toFixed(1))} mm`;
  }

  update() {
    const mm = n => Number(n.toFixed(1));
    let problem = '';
    const loop = this.currentLoop();

    if (this.mode === 'lathe') {
      const b = this.points.length ? latheBounds(this.points) : null;
      document.getElementById('outlineSize').textContent = b && b.radius > 0
        ? `Ø ${mm(b.radius * 2)} × ${mm(b.height)} mm` : '10 mm grid';
      problem = latheProblem(this.points, this.latheClosed);
      if (!problem && b.radius < 2) problem = 'Give the spin profile at least 4 mm diameter.';
      if (!problem && b.height < 2) problem = 'Give the spin profile at least 2 mm height.';
      this.invalid = !!problem && this.points.length >= 2;
    } else {
      const bounds = this.points.length ? outlineBounds(this.points) : null;
      document.getElementById('outlineSize').textContent = bounds
        ? `${mm(bounds.width)} × ${mm(bounds.depth)} mm` : '10 mm grid';
      const nonEmptyHoles = this.holes.filter(h => h.length > 0);
      problem = outlineProblem(this.points, nonEmptyHoles);
      if (!problem && Math.min(bounds.width, bounds.depth) < 2) {
        problem = 'The outline must span at least 2 mm in each direction.';
      }
      if (!problem && !(this.thickness.valueAsNumber >= 2 && this.thickness.valueAsNumber <= 250)) {
        problem = 'Choose a thickness from 2 to 250 mm.';
      }
      this.invalid = !!problem && (this.points.length >= 3 || nonEmptyHoles.length > 0);
    }

    document.getElementById('outlineFeedback').textContent = problem;
    this.apply.disabled = !!problem;
    this.remove.disabled = !(loop && loop.length > 0);
    this._syncCurveSlider();
    this.draw();
  }

  _tracePoly(ctx, pts, mid, unit, closed, flipY = false) {
    if (!pts.length) return;
    pts.forEach(([x, y], i) => {
      const sx = mid + x * unit;
      const sy = mid + (flipY ? -y : y) * unit;
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    if (closed && pts.length >= 3) ctx.closePath();
  }

  draw() {
    const size = this.pad.getBoundingClientRect().width;
    if (!size) return;
    const pixels = Math.round(size * (window.devicePixelRatio || 1));
    if (this.pad.width !== pixels || this.pad.height !== pixels) this.pad.width = this.pad.height = pixels;
    const ctx = this.ctx, mid = size / 2, unit = size / this.span;
    ctx.setTransform(pixels / size, 0, 0, pixels / size, 0, 0);
    ctx.clearRect(0, 0, size, size);

    // 10mm grid
    for (let n = -Math.floor(this.span / 20); n <= this.span / 20; n++) {
      const p = mid + n * 10 * unit;
      ctx.strokeStyle = n === 0 ? '#414651' : '#262a32';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(p, 0); ctx.lineTo(p, size);
      ctx.moveTo(0, p); ctx.lineTo(size, p);
      ctx.stroke();
    }

    if (this.mode === 'lathe') {
      // Dim left half slightly + highlight vertical gold Spin Axis
      ctx.fillStyle = 'rgba(0, 0, 0, 0.24)';
      ctx.fillRect(0, 0, mid, size);
      ctx.save();
      ctx.strokeStyle = 'rgba(240, 154, 43, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(mid, 0); ctx.lineTo(mid, size);
      ctx.stroke();
      ctx.restore();

      if (!this.points.length) return;
      const color = this.invalid ? '#e98576' : '#f09a2b';
      const rightExp = expandRoundedLoop(this.points, 1, 1, this.latheClosed, 7);

      // Draw live mirrored silhouette preview across the gold spin axis!
      if (this.points.length >= 2) {
        ctx.beginPath();
        if (this.latheClosed && this.points.length >= 3) {
          this._tracePoly(ctx, rightExp, mid, unit, true, true);
          const leftExp = rightExp.map(([r, y]) => [-r, y]);
          this._tracePoly(ctx, leftExp, mid, unit, true, true);
        } else {
          const full = [...rightExp];
          for (let i = rightExp.length - 1; i >= 0; i--) full.push([-rightExp[i][0], rightExp[i][1]]);
          this._tracePoly(ctx, full, mid, unit, true, true);
        }
        ctx.fillStyle = this.invalid ? 'rgba(233,133,118,0.14)' : 'rgba(240,154,43,0.18)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(240,154,43,0.34)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      // Draw crisp active right-side profile
      ctx.beginPath();
      this._tracePoly(ctx, rightExp, mid, unit, this.latheClosed, true);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.lineJoin = 'round';
      ctx.stroke();

      // Control dots
      this.points.forEach((pt, i) => {
        const sx = mid + pt[0] * unit;
        const sy = mid - pt[1] * unit;
        const isSel = i === this.selected;
        const isCurved = pt[2] > 0.05;
        ctx.beginPath();
        ctx.arc(sx, sy, isSel ? 6 : 4.2, 0, 2 * Math.PI);
        ctx.fillStyle = isSel ? '#f4eee4' : (isCurved ? '#22b8a6' : color);
        ctx.fill();
      });
      return;
    }

    // Outline mode: render outer contour + all holes with smooth curves and evenodd cutout!
    const outerExp = this.points.length >= 2 ? expandRoundedLoop(this.points, 1, 1, true, 7) : this.points;
    const holeExps = this.holes.map(h => h.length >= 2 ? expandRoundedLoop(h, 1, 1, true, 7) : h);

    if (this.points.length >= 3) {
      ctx.beginPath();
      this._tracePoly(ctx, outerExp, mid, unit, true, false);
      holeExps.forEach(h => { if (h.length >= 3) this._tracePoly(ctx, h, mid, unit, true, false); });
      ctx.fillStyle = this.invalid ? 'rgba(233,133,118,0.14)' : 'rgba(240,154,43,0.18)';
      ctx.fill('evenodd');
    }

    // Stroke outer contour
    if (this.points.length >= 1) {
      ctx.beginPath();
      this._tracePoly(ctx, outerExp, mid, unit, this.points.length >= 3, false);
      ctx.strokeStyle = this.invalid ? '#e98576' : (this.activeLoop === -1 ? '#f09a2b' : 'rgba(240,154,43,0.5)');
      ctx.lineWidth = this.activeLoop === -1 ? 2.2 : 1.5;
      ctx.lineJoin = 'round';
      ctx.stroke();
    }

    // Stroke each hole contour
    holeExps.forEach((hExp, hi) => {
      if (!hExp.length) return;
      ctx.beginPath();
      this._tracePoly(ctx, hExp, mid, unit, this.holes[hi].length >= 3, false);
      const active = this.activeLoop === hi;
      ctx.strokeStyle = this.invalid ? '#e98576' : (active ? '#22b8a6' : 'rgba(34,184,166,0.55)');
      ctx.lineWidth = active ? 2.2 : 1.5;
      ctx.lineJoin = 'round';
      ctx.stroke();
    });

    // Draw corner control handles for the active loop (plus subtle dots for inactive loops)
    const drawHandles = (pts, isActive, baseColor) => {
      pts.forEach((pt, i) => {
        const sx = mid + pt[0] * unit;
        const sy = mid + pt[1] * unit;
        const isSel = isActive && i === this.selected;
        const isCurved = pt[2] > 0.05;
        ctx.beginPath();
        ctx.arc(sx, sy, isSel ? 6 : (isActive ? 4.3 : 2.6), 0, 2 * Math.PI);
        ctx.fillStyle = isSel ? '#f4eee4' : (isActive ? (isCurved ? '#5cdbd3' : baseColor) : 'rgba(255,255,255,0.28)');
        ctx.fill();
      });
    };
    drawHandles(this.points, this.activeLoop === -1, this.invalid ? '#e98576' : '#f09a2b');
    this.holes.forEach((h, hi) => drawHandles(h, this.activeLoop === hi, '#22b8a6'));
  }
}
