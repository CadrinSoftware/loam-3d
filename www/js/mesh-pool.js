// Multi-Threaded Web Worker Pool for Sparse-Brick Meshing
// Features:
//  - Splits dirty bricks evenly across 2-4 background workers (keeps UI & camera at 60 FPS!)
//  - Latest-job-wins coalescing so rapid slider/drag inputs NEVER pile up lag queues
//  - Graceful synchronous fallback if module workers are unavailable

import { createStudioWorker } from './create-worker.js';
import { getClayVolume } from './sculpt.js';

export class AsyncMeshPool {
  constructor(mesher, onMeshApplied) {
    this.mesher = mesher;
    this.onMeshApplied = onMeshApplied;
    this.workers = [];
    this.workerCount = 0;
    this.busy = false;
    this.pending = null; // { shapes, voxelSize, forceFull, dirtyIds, maxBricks }
    this.jobId = 0;
    this.activeJob = null;
    this._idleResolvers = [];

    this._initWorkers();
  }

  waitForIdle() {
    if (!this.busy && !this.pending) return Promise.resolve();
    return new Promise(resolve => this._idleResolvers.push(resolve));
  }

  _notifyIdleIfDone() {
    if (!this.busy && !this.pending && this._idleResolvers.length > 0) {
      const list = this._idleResolvers.splice(0);
      for (const fn of list) fn();
    }
  }

  _initWorkers() {
    if (typeof Worker === 'undefined') return;
    const count = Math.min(4, Math.max(2, (navigator.hardwareConcurrency || 4) - 1));
    try {
      for (let i = 0; i < count; i++) {
        const w = createStudioWorker('mesh-worker.js');
        w.onmessage = e => this._onWorkerMessage(e.data);
        w.onerror = event => {
          event.preventDefault();
          this._disableWorkers();
        };
        w.onmessageerror = () => this._disableWorkers();
        this.workers.push(w);
      }
      this.workerCount = this.workers.length;
    } catch {
      this._disableWorkers();
    }
  }

  _disableWorkers() {
    const latest = this.pending || this.activeJob?.request;
    for (const w of this.workers) {
      w.onmessage = w.onerror = w.onmessageerror = null;
      try { w.terminate(); } catch {}
    }
    this.workers = [];
    this.workerCount = 0;
    this.busy = false;
    this.activeJob = null;
    this.pending = null;
    try {
      // Planning can already have discarded the old bricks. Restore the complete latest scene.
      if (latest) this.requestUpdate(latest.shapes, latest.voxelSize, true, null, latest.maxBricks);
    } finally {
      this._notifyIdleIfDone();
    }
  }

  // Request an async mesh update. If workers are busy, coalesces into a single latest pending request!
  requestUpdate(shapes, voxelSize, forceFull = false, dirtyIds = null, maxBricks = 480) {
    // Fallback synchronous path if workers disabled
    if (this.workerCount === 0) {
      const delta = this.mesher.updateScene(shapes, voxelSize, forceFull, dirtyIds, maxBricks);
      this.onMeshApplied(delta.changedKeys, delta.removedKeys, delta.reset);
      return;
    }

    // Clone lightweight shape definitions so main-thread mutations don't race pending payloads
    const snapshot = shapes.map(s => {
      const clayVol = s.type === 'clay' ? getClayVolume(s.clay?.id) : null;
      return {
        ...s,
        pos: [...s.pos],
        rot: [...s.rot],
        scale: [...s.scale],
        points: s.points ? s.points.map(p => [...p]) : null,
        ...(s.outline && { outline: s.outline.map(p => [...p]) }),
        ...(clayVol && { _clayPayload: { id: clayVol.id, res: clayVol.res, half: [...clayVol.half], data: clayVol.data, version: clayVol.version } })
      };
    });

    if (this.busy) {
      // Coalesce pending dirtyIds so we never drop an edited shape while a previous job runs
      let mergedDirty = null;
      const mergedFull = forceFull || (this.pending && this.pending.forceFull);
      if (!mergedFull && dirtyIds && (!this.pending || this.pending.dirtyIds)) {
        mergedDirty = new Set(dirtyIds);
        if (this.pending?.dirtyIds) {
          for (const id of this.pending.dirtyIds) mergedDirty.add(id);
        }
      }
      this.pending = {
        shapes: snapshot,
        voxelSize,
        forceFull: !!mergedFull,
        dirtyIds: mergedDirty,
        maxBricks
      };
      return;
    }

    this._dispatch(snapshot, voxelSize, forceFull, dirtyIds, maxBricks);
  }

  _dispatch(shapes, voxelSize, forceFull, dirtyIds, maxBricks) {
    const t0 = performance.now();
    const plan = this.mesher.planDirtyBricks(shapes, voxelSize, forceFull, dirtyIds, maxBricks);

    if (plan.coords.length === 0) {
      this.mesher._refreshStats(0, 0, performance.now() - t0);
      this.onMeshApplied([], [], plan.reset);
      this._drainPending();
      return;
    }

    this.busy = true;
    const jobId = ++this.jobId;
    const useWorkers = Math.min(this.workerCount, plan.coords.length);
    const buckets = Array.from({ length: useWorkers }, () => []);
    for (let i = 0; i < plan.coords.length; i++) {
      buckets[i % useWorkers].push(plan.coords[i]);
    }

    this.activeJob = {
      jobId,
      request: { shapes, voxelSize, maxBricks },
      t0,
      reset: plan.reset,
      totalCoords: plan.coords.length,
      remaining: useWorkers,
      collected: []
    };

    try {
      for (let w = 0; w < useWorkers; w++) {
        this.workers[w].postMessage({
          jobId,
          voxelSize: plan.voxelSize,
          compiledShapes: plan.compiled,
          coords: buckets[w]
        });
      }
    } catch {
      this._disableWorkers();
    }
  }

  _onWorkerMessage(data) {
    const job = this.activeJob;
    if (!job || data.jobId !== job.jobId) return;

    for (let i = 0; i < data.results.length; i++) {
      job.collected.push(data.results[i]);
    }
    job.remaining--;

    if (job.remaining <= 0) {
      const elapsed = performance.now() - job.t0;
      const delta = this.mesher.applyBrickResults(job.collected, job.totalCoords, elapsed);
      const reset = job.reset;
      this.activeJob = null;
      this.busy = false;

      this.onMeshApplied(delta.changedKeys, delta.removedKeys, reset);
      this._drainPending();
    }
  }

  _drainPending() {
    if (!this.pending || this.busy) {
      this._notifyIdleIfDone();
      return;
    }
    const next = this.pending;
    this.pending = null;
    this._dispatch(next.shapes, next.voxelSize, next.forceFull, next.dirtyIds, next.maxBricks);
  }
}
