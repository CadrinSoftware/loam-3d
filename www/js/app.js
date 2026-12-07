// LOAM 3D — Beginner-Friendly, Thumb-First Mobile SDF Studio Controller
// Features:
//  - Per-project autosave & restore (each starter is an isolated project with its own Undo history)
//  - Collision-proof unique part IDs that survive reload and .loam project reopen
//  - Drag-to-Select multi-part editing with rigid group centroid rotation
//  - Pinch-to-zoom selection lock (zooming never alters or clears selected parts)
//  - Synchronized fresh export with multi-material .GLB and verified watertight .STL checks
//  - Built-in 5-Minute Guided Key Tag project for first-time user testing

import { clamp, eulerToMat3, screenToRay } from './math.js';
import { compileShape, computeCameraBendAngle, createShape, ensureUniqueShapeIds, evalSceneDist, raycastAllShapes, raycastScene, raycastShapesDirect } from './sdf.js';
import {
  DEFAULT_CLAY_RES,
  HIRES_CLAY_RES,
  AlphaStampSession,
  GrabSession,
  applyBrushStroke,
  applySubBoxFloat32,
  bakeShapesToClayVolume,
  clayFieldChanged,
  clayLocalPointToWorld,
  createClayBallVolume,
  expandClayVolume,
  extractSubBoxFloat32,
  generateClayId,
  getClayVolume,
  isClayNearBoundary,
  packTightDirtyBoxes,
  recomputeClayOccBounds,
  registerClayVolume,
  resampleClayVolume,
  resampleFieldToHalf,
  sampleClayNormalLocal,
  unionVoxelBox,
  worldDirToClayLocal,
  worldPointToClayLocal
} from './sculpt.js';
import {
  deleteCustomAlpha,
  getAlphaPreviewUrl,
  getSculptAlpha,
  importAlphaFromFile,
  listAllSculptAlphas,
  loadCustomAlphas
} from './sculpt-alpha.js';
import {
  decodeClayBinary, deleteClayFromIDB, encodeClayBase64, encodeClayBinary,
  isolateLegacyDraftClays, loadBrushStep, loadClayFromIDB, readClayBytesFromIDB, saveClayToIDB, saveImportedClayFields
} from './sculpt-store.js';
import { SparseBrickMesher } from './mesher.js';
import { AsyncMeshPool } from './mesh-pool.js';
import { StudioRenderer } from './renderer.js';
import { prepareModelExport } from './exporters.js';
import { PRESETS } from './presets.js';
import { decodeProjectClays, FILE_PROJECT_PREFIX, parseProjectFile, projectFileStem } from './project-file.js';
import { OutlineEditor } from './outline-editor.js';
import { extractEditableControlPoints, makeSurfaceTangentPlane, pickDrawPlane, projectRayToPlane, smoothAndResampleTube, taperTubePoints } from './tube.js';
import { measureTextAspect, sanitizeTextString } from './font.js';
import { getDisplayPolyMesh } from './subdiv.js';
import { BUILTIN_LIBRARY, buildLibraryItem, instantiateLibraryItem, loadCustomLibrary, saveCustomLibrary } from './library.js';
import { computeSmartMoveSnap, prepareSmartGuideContext } from './align.js';
import { dirToYawPitch, ViewCube } from './view-cube.js';
import {
  buildMoveGizmo,
  buildRotateGizmo,
  hitTestMoveGizmo,
  hitTestPathPoint,
  hitTestRotateGizmo,
  hitTestSizeGizmo,
  projectAxisDragDelta,
  projectFloorPlaneDelta,
  projectRingDragDegrees,
  resolveLiftOffPose,
  tubeControlPointsWorld,
  updateSoftAxisLock,
  worldPointToTubeLocal
} from './gizmo.js';
import {
  bevelEdges,
  bevelFaces,
  bridgeTwoFaces,
  buildEdgeList,
  clonePolyMesh,
  computeFaceNormal,
  computePolyBounds,
  connectVertsOrEdges,
  convertShapeToPolyMesh,
  createBoxPolyMesh,
  deleteEdges,
  deleteFaces,
  deleteVerts,
  dissolveEdges,
  dissolveVerts,
  expandSelectionMirrorX,
  extrudeFaces,
  findEdgeLoop,
  getSelectionInfo,
  hitTestPolyEdge,
  hitTestPolyVertex,
  insetFaces,
  loopCutEdgeRing,
  mergeVertsToCenter,
  polyLocalDirToWorld,
  polyLocalToWorld,
  raycastPolyMesh,
  subdividePolyMesh,
  worldDeltaToPolyLocal
} from './polymesh.js';

const SWATCH_COLORS = [
  '#D87344', '#E59A28', '#D4A143', '#E2DDD5',
  '#C9D2DC', '#2E3A4A', '#22B8A6', '#C94C4C',
  '#6E8A5E', '#4B3226', '#1B1F27'
];

const PREVIEW_VOXEL = 0.056;
const CRISP_VOXEL = 0.020; // Smart-budgeted ultra-crisp resolution (auto-scales cleanly on large scenes via computeBudgetVoxelSize!)
const STORAGE_KEY = 'loam3d_workspace_v1';
const UI_PREFS_KEY = 'loam3d_ui_prefs_v2';
const DEFAULT_UI_PREFS = Object.freeze({
  dockMode: 'compact',
  uiTheme: 'carbon',     // 'carbon' | 'stone' | 'paper'
  accent: 'ivory',       // 'ivory' | 'kiln' | 'moss' | 'signal'
  shading: 'color',      // 'color' | 'clay' | 'normals' | 'bricks'
  cameraFov: 45,         // 35 | 45 | 58
  showGrid: true,
  showViewCube: true,
  orbitSpeed: 1.0,       // 0.5 .. 2.0
  invertOrbitY: false,
  showBrushCursor: true,
  snap: true,
  rightHandRail: false,
  renderQuality: 'auto', // 'battery' | 'auto' | 'sharp'
  defaultClayRes: 96,    // 96 | 128
  showStats: false,
  railLabels: false,
  showHints: false
});

class LoamApp {
  constructor() {
    this.canvas = document.getElementById('viewport');
    this.mesher = new SparseBrickMesher();
    this.renderer = new StudioRenderer(this.canvas);
    this.meshPool = new AsyncMeshPool(this.mesher, (changedKeys, removedKeys, reset) => {
      this.renderer.syncBricks(this.mesher, changedKeys, removedKeys, reset);
      this._updateTelemetry();
    });

    this.shapes = [];
    this.selectedIds = new Set();
    this.currentProjectKey = 'mascot';
    this._projectRequest = 0;

    this.tool = 'orbit';
    this.lastSceneTool = 'orbit';
    this.uiPrefs = this._readUiPrefs();
    this._railWhisperTimer = null;
    this.axis = 'free';
    this.snap = true; // Smart magnetic alignment guides ON by default (no align buttons needed!)
    this.selectAdditive = false;
    this.tubeRadius = 0.10;
    this.tubeMirror = false;
    this.tubeCut = false;
    this.tubeTaper = false;
    this.tubePlaneMode = 'view'; // 'view' | 'face' | 'front' | 'side' | 'top' | 'surface'
    this.lockedDrawPlane = null;
    this.sculptBrush = 'build';
    this.sculptRadius = 0.18;
    this.sculptStrength = 0.50;
    this.sculptSymmetry = true;
    this.sculptAlphaId = 'none';
    this.sculptAlphaMode = 'drag'; // 'drag' | 'stamp'
    this.sculptAlphaInvert = false;
    this.sculptCursor = null;
    this._sculptPreviewTimer = null;
    this._sculptStartBuf = null; // Reusable Float32Array stroke snapshot (eliminates 3.5-8.4 MB GC spikes per tap!)
    this._claySaveTimers = new Map();
    this._brushSteps = new WeakMap();
    this._pendingBrushSteps = new Map();
    this._pendingHistory = null;
    loadCustomAlphas(() => this._renderAlphaGrid());
    this.polySelMode = 'face'; // 'vert' | 'edge' | 'face'
    this.polySel = new Set();
    this.polyGizmoMode = 'move'; // 'move' | 'scale' | 'rotate'
    this.polySymmetry = false;
    this.polyMultiSelect = false;
    this._lastPolyEdgeTap = { idx: -1, time: 0 };
    this.polyChordHeld = null;   // 'extrude' | 'move' | 'scale' | 'rotate' | null (Left-thumb hold!)
    this.polyChordUsed = false;  // True once right finger drags while left thumb holds pad
    this.polyMultiHeld = false;  // Left-thumb hold on '+' multi-select pad
    this.polyModal = null;       // Active modal full-screen drag / micro-nudge session
    this.activeGuides = [];
    this.camAnim = null;
    this.editingPathId = null;
    this.activePathPtIdx = -1;
    this._textModalCtx = null;
    this.addTab = 'shapes';
    this.customLibrary = loadCustomLibrary();
    this._refUrl = null;
    this._refVisible = false;
    this._lastPickSpot = { x: 0, y: 0, time: 0, idx: 0 };
    this.exportVoxel = 0.036;
    this.exportLowPoly = false;
    this.exportTargetTris = 1200;
    this.exportInProgress = false;
    this.dimLocked = false;
    this.addOpMode = 'add';
    this.showStats = false;
    this._lastEmptyTap = { time: 0, x: 0, y: 0 };
    this._lastPartTap = { id: null, time: 0 };

    this.undoStack = [];
    this.redoStack = [];
    this.projectsStore = this._readWorkspaceStore();

    this.camera = {
      yaw: 0.45,
      pitch: 0.25,
      dist: 3.5,
      target: [0, 0.85, 0],
      fov: 45 * Math.PI / 180,
      eye: [0, 1.5, 3.5]
    };

    this.pointers = new Map();
    this.gesture = null;
    this.pinchActive = false;
    this.activeTubePts = null;
    this.refineTimer = null;
    this.toastTimer = null;

    this._frames = 0;
    this._lastFpsTime = performance.now();
    this._fps = 60;

    this.outlineEditor = new OutlineEditor();
    this._bindUi();
    this._applyUiPrefs();
    this._bindViewport();
    this._handleResize();
    window.addEventListener('resize', () => this._handleResize());
    const flushPendingEdit = () => {
      if (this.gesture?.kind === 'sculpt') this._cancelSculptStroke();
      if (this.refineTimer !== null) this._persistCurrentProject();
      this._flushClaySaves();
    };
    window.addEventListener('pagehide', flushPendingEdit);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') flushPendingEdit();
      else this.renderer.markDirty();
    });

    // Restore last autosaved project automatically on reload (never lose a user's sculpture!)
    for (const key of Object.keys(this.projectsStore.projects)) this._addFileProjectOption(key);
    const activeKey = this.projectsStore.activeKey;
    const lastKey = Object.hasOwn(PRESETS, activeKey) || (typeof activeKey === 'string' &&
      activeKey.startsWith(FILE_PROJECT_PREFIX) && Object.hasOwn(this.projectsStore.projects, activeKey))
      ? this.projectsStore.activeKey
      : 'mascot';
    document.getElementById('presetSelect').value = lastKey;
    this.switchProject(lastKey, true);
    this._startLoop();
  }

  // ---------- Studio Settings & Preferences ----------
  _readUiPrefs() {
    try {
      const raw = localStorage.getItem(UI_PREFS_KEY);
      if (raw) {
        const p = JSON.parse(raw);
        if (p && typeof p === 'object') {
          const validTheme = p.uiTheme === 'stone' || p.uiTheme === 'paper' ? p.uiTheme : 'carbon';
          const validAccent = ['ivory', 'kiln', 'moss', 'signal'].includes(p.accent) ? p.accent : 'ivory';
          const validShade = ['color', 'clay', 'normals', 'bricks'].includes(p.shading) ? p.shading : 'color';
          const validFov = [35, 45, 58].includes(Number(p.cameraFov)) ? Number(p.cameraFov) : 45;
          const validQual = ['battery', 'auto', 'sharp'].includes(p.renderQuality) ? p.renderQuality : 'auto';
          const validClayRes = Number(p.defaultClayRes) === 128 ? 128 : 96;
          return {
            ...DEFAULT_UI_PREFS,
            dockMode: p.dockMode === 'classic' ? 'classic' : 'compact',
            uiTheme: validTheme,
            accent: validAccent,
            shading: validShade,
            cameraFov: validFov,
            showGrid: p.showGrid !== false,
            showViewCube: p.showViewCube !== false,
            orbitSpeed: clamp(Number(p.orbitSpeed) || 1.0, 0.5, 2.0),
            invertOrbitY: !!p.invertOrbitY,
            showBrushCursor: p.showBrushCursor !== false,
            snap: p.snap !== false,
            rightHandRail: !!p.rightHandRail,
            renderQuality: validQual,
            defaultClayRes: validClayRes,
            showStats: !!p.showStats,
            railLabels: !!p.railLabels,
            showHints: !!p.showHints
          };
        }
      }
    } catch {}
    return { ...DEFAULT_UI_PREFS };
  }

  _saveUiPrefs() {
    try { localStorage.setItem(UI_PREFS_KEY, JSON.stringify(this.uiPrefs)); } catch {}
  }

  _setSwitchUi(id, on) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.toggle('on', !!on);
    el.setAttribute('aria-checked', on ? 'true' : 'false');
  }

  _syncRangeFill(el) {
    if (!el || el.type !== 'range') return;
    const min = parseFloat(el.min || '0');
    const max = parseFloat(el.max || '100');
    const val = parseFloat(el.value || '0');
    const pct = max > min ? clamp(((val - min) / (max - min)) * 100, 0, 100) : 0;
    el.style.setProperty('--range-pct', `${pct.toFixed(1)}%`);
  }

  _applyShadingPref(rebuildBricks = false) {
    const mode = this.uiPrefs.shading || 'color';
    if (this.renderer) {
      this.renderer.shadingMode = mode === 'clay' ? 1 : (mode === 'normals' ? 2 : 0);
      const wantBricks = mode === 'bricks';
      const bricksChanged = this.renderer.showBricks !== wantBricks;
      this.renderer.showBricks = wantBricks;
      if (rebuildBricks && bricksChanged) this._rebuildScene(CRISP_VOXEL, wantBricks);
      this.renderer.markDirty();
    }
    document.querySelectorAll('#shadeModeSeg [data-shade]').forEach(b => {
      b.classList.toggle('active', b.dataset.shade === mode);
    });
  }

  _applyUiPrefs() {
    const prefs = this.uiPrefs;
    const isCompact = prefs.dockMode !== 'classic';
    const theme = prefs.uiTheme || 'carbon';
    const isPaper = theme === 'paper';
    const isStone = theme === 'stone';
    const accent = prefs.accent || 'ivory';
    const showLabels = !!prefs.railLabels;

    document.body.classList.toggle('ui-compact', isCompact);
    document.body.classList.toggle('theme-light', isPaper);
    document.body.classList.toggle('theme-stone', isStone);
    document.body.classList.toggle('ui-labels', showLabels);
    document.body.classList.toggle('rail-right', !!prefs.rightHandRail);
    document.body.classList.toggle('show-hints', !!prefs.showHints);
    document.body.dataset.accent = accent;

    const themeColors = { carbon: '#141415', stone: '#363431', paper: '#eceae4' };
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute('content', themeColors[theme] || '#141415');

    const accentHexMap = isPaper
      ? { ivory: '#1c1b19', kiln: '#b85d19', moss: '#3a7a42', signal: '#c43b2a' }
      : { ivory: '#efeae1', kiln: '#de8a42', moss: '#7db882', signal: '#e05a47' };
    const accentHex = accentHexMap[accent] || accentHexMap.ivory;

    this.renderer?.setTheme(theme);
    this.renderer?.setShowGrid(prefs.showGrid !== false);
    this.viewCube?.setTheme(theme, accentHex);

    const viewCubeWrap = document.getElementById('viewCube')?.parentElement;
    if (viewCubeWrap) viewCubeWrap.classList.toggle('viewcube-hidden', prefs.showViewCube === false);

    // Camera Lens FOV
    const fovDeg = [35, 45, 58].includes(Number(prefs.cameraFov)) ? Number(prefs.cameraFov) : 45;
    this.camera.fov = fovDeg * Math.PI / 180;
    this.renderer?.markDirty();

    // Sync Snap & Engine Stats
    this.snap = prefs.snap !== false;
    document.getElementById('snapBtn')?.classList.toggle('active', this.snap);
    this.showStats = !!prefs.showStats;
    document.getElementById('telemetry')?.classList.toggle('hidden', !this.showStats);
    document.getElementById('brandStatsBtn')?.classList.toggle('stats-on', this.showStats);

    // Render quality (DPR cap)
    this._handleResize();

    // Sync Settings Sheet controls
    document.querySelectorAll('#dockModeSeg [data-dockmode]').forEach(b => {
      b.classList.toggle('active', b.dataset.dockmode === (isCompact ? 'compact' : 'classic'));
    });
    document.querySelectorAll('#uiThemeSeg [data-uitheme]').forEach(b => {
      b.classList.toggle('active', b.dataset.uitheme === theme);
    });
    document.querySelectorAll('#uiAccentSeg [data-accent]').forEach(b => {
      b.classList.toggle('active', b.dataset.accent === accent);
    });
    document.querySelectorAll('#cameraFovSeg [data-fov]').forEach(b => {
      b.classList.toggle('active', Number(b.dataset.fov) === fovDeg);
    });
    document.querySelectorAll('#renderQualSeg [data-qual]').forEach(b => {
      b.classList.toggle('active', b.dataset.qual === (prefs.renderQuality || 'auto'));
    });
    document.querySelectorAll('#defaultClayResSeg [data-clayres]').forEach(b => {
      b.classList.toggle('active', Number(b.dataset.clayres) === (prefs.defaultClayRes === 128 ? 128 : 96));
    });
    document.querySelectorAll('#uiLabelsSeg [data-uilabels]').forEach(b => {
      b.classList.toggle('active', (b.dataset.uilabels === '1') === showLabels);
    });
    this._applyShadingPref(false);

    const orbitSlider = document.getElementById('setOrbitSpeed');
    const orbitVal = document.getElementById('setOrbitSpeedVal');
    const sp = clamp(Number(prefs.orbitSpeed) || 1.0, 0.5, 2.0);
    if (orbitSlider) {
      orbitSlider.value = sp.toFixed(1);
      this._syncRangeFill(orbitSlider);
    }
    if (orbitVal) orbitVal.textContent = `${sp.toFixed(1)}×`;

    this._setSwitchUi('setShowGrid', prefs.showGrid !== false);
    this._setSwitchUi('setShowViewCube', prefs.showViewCube !== false);
    this._setSwitchUi('setInvertY', !!prefs.invertOrbitY);
    this._setSwitchUi('setBrushCursor', prefs.showBrushCursor !== false);
    this._setSwitchUi('setSnapToggle', this.snap);
    this._setSwitchUi('setRightHandRail', !!prefs.rightHandRail);
    this._setSwitchUi('setShowStats', this.showStats);
    this._setSwitchUi('setShowHints', !!prefs.showHints);

    if (showLabels) this._hideRailWhisper();
  }

  _workspaceForTool(tool) {
    if (tool === 'poly') return 'poly';
    if (tool === 'sculpt') return 'sculpt';
    if (tool === 'tube') return 'draw';
    return 'scene';
  }

  _showRailWhisper(btn, persistMs = 1150) {
    const el = document.getElementById('railWhisper');
    if (!el || !btn || this.uiPrefs.railLabels) return;
    const text = btn.dataset.label;
    if (!text) return;
    const rect = btn.getBoundingClientRect();
    el.textContent = text;
    if (this.uiPrefs.rightHandRail) {
      el.style.left = 'auto';
      el.style.right = `${Math.round(window.innerWidth - rect.left + 10)}px`;
    } else {
      el.style.right = 'auto';
      el.style.left = `${Math.round(rect.right + 10)}px`;
    }
    el.style.top = `${Math.round(rect.top + rect.height * 0.5)}px`;
    el.classList.remove('hidden');
    if (this._railWhisperTimer) clearTimeout(this._railWhisperTimer);
    if (persistMs > 0) {
      this._railWhisperTimer = setTimeout(() => this._hideRailWhisper(), persistMs);
    }
  }

  _hideRailWhisper() {
    if (this._railWhisperTimer) {
      clearTimeout(this._railWhisperTimer);
      this._railWhisperTimer = null;
    }
    document.getElementById('railWhisper')?.classList.add('hidden');
  }

  _closePopovers() {
    const setPop = document.getElementById('settingsPopover');
    const setBtn = document.getElementById('settingsBtn');
    if (setPop) setPop.classList.add('hidden');
    if (setBtn) {
      setBtn.classList.remove('active');
      setBtn.setAttribute('aria-expanded', 'false');
    }
    const polyPop = document.getElementById('polyMorePopover');
    const polyBtn = document.getElementById('polyMoreBtn');
    if (polyPop) polyPop.classList.add('hidden');
    if (polyBtn) {
      polyBtn.classList.remove('active');
      polyBtn.setAttribute('aria-expanded', 'false');
    }
    document.body.classList.remove('settings-open', 'poly-pop-open');
  }

  // ---------- Local Autosave & Per-Project Isolation ----------
  _readWorkspaceStore() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          const projects = parsed.projects && typeof parsed.projects === 'object' ? parsed.projects : {};
          isolateLegacyDraftClays(projects);
          return { activeKey: parsed.activeKey || 'mascot', projects };
        }
      }
    } catch {}
    return { activeKey: 'mascot', projects: {} };
  }

  _currentDraft() {
    const previous = this.projectsStore.projects[this.currentProjectKey];
    return {
      shapes: this.shapes,
      selectedIds: [...this.selectedIds],
      camera: {
        yaw: this.camera.yaw,
        pitch: this.camera.pitch,
        dist: this.camera.dist,
        target: [...this.camera.target]
      },
      undoStack: this.undoStack.slice(-40),
      redoStack: this.redoStack.slice(-40),
      checkpoints: (previous?.checkpoints || []).slice(0, 10),
      ...(previous?.importFileKey && { importFileKey: previous.importFileKey }),
      updatedAt: Date.now()
    };
  }

  _writeWorkspace(store) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
      return true;
    } catch {
      const key = store.activeKey;
      const draft = store.projects[key];
      if (!draft) return false;
      // Under quota pressure keep the uninterrupted sequence of recent brush steps.
      // Its binary payloads are already in IndexedDB. Keep the full history in memory.
      const brushTail = stack => {
        let first = stack.length;
        while (first > 0 && typeof stack[first - 1] !== 'string') first--;
        return stack.slice(first);
      };
      const slim = { ...draft, undoStack: brushTail(draft.undoStack || []), redoStack: brushTail(draft.redoStack || []) };
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...store, projects: { ...store.projects, [key]: slim } }));
        return true;
      } catch { return false; }
    }
  }

  _persistCurrentProject() {
    if (!this.currentProjectKey) return;
    this.projectsStore.activeKey = this.currentProjectKey;
    this.projectsStore.projects[this.currentProjectKey] = this._currentDraft();
    this._writeWorkspace(this.projectsStore);
  }

  _saveImportedDraft(imported) {
    const projects = { ...this.projectsStore.projects, [this.currentProjectKey]: this._currentDraft() };
    let key = imported.key;
    // Differently named revisions exported from the same starter need separate chooser entries.
    if (projects[key]?.importFileKey && projects[key].importFileKey !== imported.fileKey) key = imported.fileKey;
    const previous = projects[key];
    const preset = PRESETS[key] || PRESETS.blank;
    const oldShapes = previous?.shapes || preset.shapes();
    const before = JSON.stringify({
      shapes: oldShapes,
      selectedIds: previous?.selectedIds || (oldShapes[0] ? [oldShapes[0].id] : [])
    });
    projects[key] = {
      shapes: imported.shapes,
      selectedIds: imported.shapes[0] ? [imported.shapes[0].id] : [],
      camera: { ...preset.camera, ...previous?.camera, ...imported.camera },
      undoStack: [...(previous?.undoStack || []), before].slice(-40),
      redoStack: [], checkpoints: previous?.checkpoints || [],
      importFileKey: imported.fileKey, updatedAt: Date.now()
    };
    const next = { ...this.projectsStore, activeKey: key, projects };
    if (!this._writeWorkspace(next)) return null;
    this.projectsStore = next;
    return key;
  }

  _addFileProjectOption(key) {
    if (!key.startsWith(FILE_PROJECT_PREFIX)) return;
    const select = document.getElementById('presetSelect');
    if (Array.from(select.options).some(option => option.value === key)) return;
    let group = select.querySelector('optgroup');
    if (!group) {
      group = document.createElement('optgroup');
      group.label = 'Opened files';
      select.appendChild(group);
    }
    group.appendChild(new Option(projectFileStem(key), key));
  }

  switchProject(key, isInitialLoad = false) {
    this._projectRequest++;
    if (this.gesture?.kind === 'sculpt') this._cancelSculptStroke();
    if (!isInitialLoad) {
      this._persistCurrentProject();
    }
    clearTimeout(this.refineTimer);
    this.refineTimer = null;

    const preset = PRESETS[key] || PRESETS.blank;
    this._addFileProjectOption(key);
    this.currentProjectKey = key;
    document.getElementById('presetSelect').value = key;

    if (this.editingPathId) this._exitPathEdit(true);
    this._clearPolyTransient();
    const saved = this.projectsStore.projects[key];
    if (saved && Array.isArray(saved.shapes)) {
      this.shapes = ensureUniqueShapeIds(saved.shapes.map(s => createShape(s)));
      const validIds = new Set(this.shapes.map(s => s.id));
      this.selectedIds = new Set((saved.selectedIds || []).filter(id => validIds.has(id)));
      if (this.selectedIds.size === 0 && this.shapes[0]) this.selectedIds.add(this.shapes[0].id);

      this.undoStack = Array.isArray(saved.undoStack) ? [...saved.undoStack] : [];
      this.redoStack = Array.isArray(saved.redoStack) ? [...saved.redoStack] : [];
      if (saved.camera) {
        this.camera.yaw = saved.camera.yaw ?? preset.camera.yaw;
        this.camera.pitch = saved.camera.pitch ?? preset.camera.pitch;
        this.camera.dist = saved.camera.dist ?? preset.camera.dist;
        this.camera.target = Array.isArray(saved.camera.target) ? [...saved.camera.target] : [...preset.camera.target];
      } else {
        this.camera.yaw = preset.camera.yaw;
        this.camera.pitch = preset.camera.pitch;
        this.camera.dist = preset.camera.dist;
        this.camera.target = [...preset.camera.target];
      }
    } else {
      this.shapes = ensureUniqueShapeIds(preset.shapes());
      this.selectedIds = new Set(this.shapes[0] ? [this.shapes[0].id] : []);
      this.undoStack = [];
      this.redoStack = [];
      this.camera.yaw = preset.camera.yaw;
      this.camera.pitch = preset.camera.pitch;
      this.camera.dist = preset.camera.dist;
      this.camera.target = [...preset.camera.target];
    }

    this._disableSliceView();
    this._updateCameraEye();
    this._updateUndoButtons();
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();

    if (this.projectsStore.activeKey !== key) {
      this.projectsStore.activeKey = key;
      this._writeWorkspace(this.projectsStore);
    }

    if (!isInitialLoad) {
      const label = key.startsWith(FILE_PROJECT_PREFIX) ? projectFileStem(key) : preset.label;
      this._toast(saved ? `Resumed ${label} draft` : `Opened ${label}`);
    }
  }

  resetCurrentProject() {
    this._clearPolyTransient();
    const preset = PRESETS[this.currentProjectKey] || PRESETS.blank;
    this._pushUndo();
    this.shapes = ensureUniqueShapeIds(preset.shapes());
    this.selectedIds = new Set(this.shapes[0] ? [this.shapes[0].id] : []);
    this.camera.yaw = preset.camera.yaw;
    this.camera.pitch = preset.camera.pitch;
    this.camera.dist = preset.camera.dist;
    this.camera.target = [...preset.camera.target];
    this._disableSliceView();
    this._updateCameraEye();
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    document.getElementById('exportModal').classList.add('hidden');
    this._toast(`Reset ${preset.label} to starter`);
  }

  // ---------- Selection Helpers ----------
  _existingIdSet() {
    return new Set(this.shapes.map(s => s.id));
  }

  getSelectedList() {
    return this.shapes.filter(s => this.selectedIds.has(s.id));
  }

  getPrimarySelected() {
    const list = this.getSelectedList();
    return list.length > 0 ? list[list.length - 1] : null;
  }

  setSingleSelection(id) {
    this.selectedIds.clear();
    if (id) this.selectedIds.add(id);
    this._syncInspector();
    this._updateModeBanner();
  }

  // ---------- Camera Math ----------
  _updateCameraEye() {
    const cp = Math.cos(this.camera.pitch);
    const sp = Math.sin(this.camera.pitch);
    const cy = Math.cos(this.camera.yaw);
    const sy = Math.sin(this.camera.yaw);
    this.camera.eye = [
      this.camera.target[0] + this.camera.dist * cp * sy,
      this.camera.target[1] + this.camera.dist * sp,
      this.camera.target[2] + this.camera.dist * cp * cy
    ];
    if (this.sculptCursor && this.gesture?.kind !== 'sculpt') {
      this.sculptCursor = null;
    }
  }

  _effectiveFov(aspect) {
    return aspect < 0.85
      ? Math.min(68 * Math.PI / 180, 2 * Math.atan(Math.tan(this.camera.fov * 0.5) * (0.85 / Math.max(0.42, aspect))))
      : this.camera.fov;
  }

  _cameraBasis() {
    this._updateCameraEye();
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    return screenToRay(0, 0, this.camera.eye, this.camera.target, this._effectiveFov(aspect), aspect);
  }

  _worldToScreen(wx, wy, wz) {
    const m = this.renderer.lastViewProj;
    if (!m) return null;
    const cx = m[0] * wx + m[4] * wy + m[8]  * wz + m[12];
    const cy = m[1] * wx + m[5] * wy + m[9]  * wz + m[13];
    const cw = m[3] * wx + m[7] * wy + m[11] * wz + m[15];
    if (cw <= 0.001) return null;
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: rect.left + (cx / cw * 0.5 + 0.5) * rect.width,
      y: rect.top  + (0.5 - cy / cw * 0.5) * rect.height
    };
  }

  // ---------- Undo / Redo ----------
  _snapshot() {
    return JSON.stringify({ shapes: this.shapes, selectedIds: [...this.selectedIds] });
  }

  _pushUndo() {
    this.undoStack.push(this._snapshot());
    if (this.undoStack.length > 40) this.undoStack.shift();
    this.redoStack.length = 0;
    this._updateUndoButtons();
  }

  _recordBrushStep(vol, edit) {
    // Keep large typed arrays out of workspace JSON. A new branch can reuse its discarded redo slots.
    if (this.undoStack.length >= 40) this.undoStack.shift();
    const used = new Set(this.undoStack.map(step => step?.slot));
    let slot = 0;
    while (used.has(slot)) slot++;
    const key = this.currentProjectKey;
    const ref = { kind: edit.kind, slot, token: generateClayId() };
    this._brushSteps.set(ref, edit);
    this._pendingBrushSteps.set(JSON.stringify([key, slot]), { key, ref, edit });
    this.undoStack.push(ref);
    this.redoStack.length = 0;
    this._updateUndoButtons();
    this._writeEditedClay(vol);
    this._persistCurrentProject();
  }

  undo() { return this._requestHistory(false); }
  redo() { return this._requestHistory(true); }

  _requestHistory(redo) {
    const stack = this.undoStack;
    const previous = this._pendingHistory;
    // A cold brush step reads from disk. Preserve the order of taps while it loads.
    const work = previous?.stack === stack
      ? previous.work.then(() => this.undoStack === stack ? this._stepHistory(redo) : undefined)
      : this._stepHistory(redo);
    if (!work) return;
    const pending = { stack, work };
    this._pendingHistory = pending;
    return work.finally(() => { if (this._pendingHistory === pending) this._pendingHistory = null; });
  }

  _stepHistory(redo, hydrated = false) {
    const from = redo ? this.redoStack : this.undoStack;
    const to = redo ? this.undoStack : this.redoStack;
    if (!from.length) return;
    const ref = from[from.length - 1];
    if (typeof ref !== 'string') {
      const key = this.currentProjectKey;
      const stillCurrent = () => from === (redo ? this.redoStack : this.undoStack) && from[from.length - 1] === ref;
      const edit = this._brushSteps.get(ref);
      if (!edit) {
        return loadBrushStep(key, ref).then(saved => {
          if (!stillCurrent()) return;
          if (!saved || saved.kind !== ref.kind) {
            this._toast('The saved brush step could not be loaded.');
            return;
          }
          this._brushSteps.set(ref, saved);
          return this._stepHistory(redo);
        });
      }
      let vol;
      if (edit.kind === 'clay-full') {
        vol = decodeClayBinary(redo ? edit.afterBytes : edit.beforeBytes, edit.clayId);
        registerClayVolume(vol);
        for (const shape of this.shapes) {
          if (shape.clay?.id === edit.clayId) {
            shape.clay.res = vol.res;
            shape.clay.half = [...vol.half];
          }
        }
        this._rebuildScene(CRISP_VOXEL, false);
        this._updateSculptUi();
      } else {
        vol = getClayVolume(edit.clayId);
        if (!vol && !hydrated) {
          return this._hydrateProjectClays().then(() => stillCurrent() ? this._stepHistory(redo, true) : undefined);
        }
        if (!vol || (edit.res != null && edit.res !== vol.res) ||
            (edit.half != null && Math.abs(edit.half - vol.half[0]) >= 1e-4)) {
          this._toast('This brush step needs its original clay grid.');
          return;
        }
        const patch = redo ? edit.after : edit.before;
        applySubBoxFloat32(vol, patch);
        const prevOcc = vol.occHalf;
        recomputeClayOccBounds(vol);
        if (Math.abs((vol.occHalf || 0) - (prevOcc || 0)) > vol.voxelStep * 0.5) vol.occDirty = true;
        if (!this.renderer.updateClayRegion(vol.id, vol, patch.box)) this._rebuildScene(CRISP_VOXEL, false);
        this._syncClayOccIfNeeded(vol);
      }
      from.pop();
      to.push(ref);
      this._writeEditedClay(vol);
      this._updateModeBanner();
      this._updateUndoButtons();
      this._persistCurrentProject();
      this._toast(redo ? 'Redid brush stroke' : 'Undid brush stroke');
      return;
    }

    const state = JSON.parse(ref);
    from.pop();
    to.push(this._snapshot());
    this.shapes = ensureUniqueShapeIds(state.shapes.map(s => createShape(s)));
    this.selectedIds = new Set(state.selectedIds || []);
    this.polyModal = null;
    this._sanitizePolySelection();
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._updateUndoButtons();
    this._persistCurrentProject();
    this._toast(redo ? 'Redid step' : 'Undid last step');
  }

  _writeEditedClay(vol, retry = true) {
    const queued = this._claySaveTimers.get(vol.id);
    if (queued) {
      clearTimeout(queued.timer);
      this._claySaveTimers.delete(vol.id);
    }
    const steps = [...this._pendingBrushSteps.values()].filter(step => step.edit.clayId === vol.id);
    return saveClayToIDB(vol, steps).then(saved => {
      if (!saved) {
        if (retry) {
          this._scheduleClaySave(getClayVolume(vol.id) || vol);
          return;
        }
        this._toast('Browser storage could not save this clay edit. Save a .loam copy.');
        return;
      }
      for (const step of steps) {
        const slot = JSON.stringify([step.key, step.ref.slot]);
        if (this._pendingBrushSteps.get(slot) === step) this._pendingBrushSteps.delete(slot);
      }
    });
  }

  _scheduleClaySave(vol) {
    if (!vol || !vol.id) return;
    const prev = this._claySaveTimers.get(vol.id);
    if (prev) clearTimeout(prev.timer);
    const entry = { timer: null, vol };
    const save = () => {
      if (this._claySaveTimers.get(vol.id) !== entry) return;
      if (this.gesture?.kind === 'sculpt') {
        entry.timer = setTimeout(queueIdleSave, 1500);
        return;
      }
      this._claySaveTimers.delete(vol.id);
      this._writeEditedClay(getClayVolume(vol.id) || vol, false);
    };
    const queueIdleSave = () => {
      if (typeof requestIdleCallback === 'function') requestIdleCallback(save, { timeout: 1200 });
      else save();
    };
    // Keep the edit in the map until the write starts so pagehide can flush a pending idle callback.
    entry.timer = setTimeout(queueIdleSave, 2500);
    this._claySaveTimers.set(vol.id, entry);
  }

  _flushClaySaves() {
    const volumes = new Map();
    for (const [id, entry] of this._claySaveTimers.entries()) {
      clearTimeout(entry.timer);
      volumes.set(id, getClayVolume(id) || entry.vol);
    }
    this._claySaveTimers.clear();
    for (const { edit } of this._pendingBrushSteps.values()) {
      const vol = getClayVolume(edit.clayId);
      if (vol) volumes.set(vol.id, vol);
    }
    for (const vol of volumes.values()) this._writeEditedClay(vol, false);
  }

  async _hydrateProjectClays() {
    const clays = this.shapes.filter(s => s.type === 'clay' && s.clay?.id);
    const ids = [...new Set(clays.map(s => s.clay.id))].filter(id => !getClayVolume(id));
    if (!ids.length) return;
    const key = this.currentProjectKey;
    const volumes = await Promise.all(ids.map(id => loadClayFromIDB(id, key)));
    if (this.currentProjectKey !== key) return;
    const active = new Set(this.shapes.map(s => s.clay?.id));
    let restored = false, missing = false;
    for (let i = 0; i < ids.length; i++) {
      if (!active.has(ids[i]) || getClayVolume(ids[i])) continue;
      if (volumes[i]) {
        registerClayVolume(volumes[i]);
        restored = true;
      } else {
        missing = true;
      }
    }
    if (restored) {
      this._rebuildScene(CRISP_VOXEL, false);
      this._updateSculptUi();
    }
    if (missing) this._toast('This draft is missing clay data. Reopen the original .loam file.');
  }

  _updateUndoButtons() {
    document.getElementById('undoBtn').disabled = this.undoStack.length === 0;
    document.getElementById('redoBtn').disabled = this.redoStack.length === 0;
  }

  _rebuildScene(voxelSize = CRISP_VOXEL, forceFull = false, dirtyIds = null) {
    if (this.renderer.previewMeshActive) this._exitLowPolyPreview(false);
    const t0 = performance.now();
    this.renderer.syncPolyMeshes(this.shapes);
    const compiled = this.shapes.map(compileShape).filter(s => s.visible);
    this.mesher.compiledShapes = compiled;
    // Exact Real-Time GPU SDF Raymarcher: updates in <0.1ms at infinite mathematical smoothness!
    // No coarse preview voxels while dragging sliders, no delayed fix-up pop after release!
    if (!this.renderer.showBricks && this.renderer.syncRaymarchScene(compiled)) {
      this._lastGpuSyncMs = Math.round((performance.now() - t0) * 100) / 100;
      this._gpuVisibleParts = compiled.length;
      this._updateTelemetry();
      return;
    }
    const isPreview = voxelSize >= PREVIEW_VOXEL - 1e-4;
    const maxBricks = isPreview ? 160 : 480;
    this.meshPool.requestUpdate(this.shapes, voxelSize, forceFull, dirtyIds, maxBricks);
  }

  _disableSliceView() {
    if (!this.renderer.sliceEnabled) return;
    this.renderer.sliceEnabled = false;
    document.getElementById('sliceToggleBtn')?.classList.remove('active');
    document.getElementById('slicePanel')?.classList.add('hidden');
  }

  _computeFrameGoal(focusSelected = false) {
    const source = focusSelected && this.selectedIds.size > 0
      ? this.getSelectedList().filter(s => s.visible)
      : this.shapes.filter(s => s.visible);
    if (source.length === 0) return { target: [0, 0.5, 0], dist: 3.2 };
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const s of source) {
      const c = compileShape(s);
      if (c.minX < minX) minX = c.minX; if (c.maxX > maxX) maxX = c.maxX;
      if (c.minY < minY) minY = c.minY; if (c.maxY > maxY) maxY = c.maxY;
      if (c.minZ < minZ) minZ = c.minZ; if (c.maxZ > maxZ) maxZ = c.maxZ;
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const radius = Math.max(0.20, Math.hypot(maxX - cx, maxY - cy, maxZ - cz));
    return { target: [cx, cy, cz], dist: clamp(radius * 2.65, 0.55, 36.0) };
  }

  _animateCameraTo({ yaw, pitch, target, dist }, durationMs = 220) {
    let dyaw = (yaw ?? this.camera.yaw) - this.camera.yaw;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    this.camAnim = {
      t0: performance.now(),
      dur: durationMs,
      sYaw: this.camera.yaw,
      eYaw: this.camera.yaw + dyaw,
      sPitch: this.camera.pitch,
      ePitch: pitch ?? this.camera.pitch,
      sDist: this.camera.dist,
      eDist: dist ?? this.camera.dist,
      sTarget: [...this.camera.target],
      eTarget: target ? [...target] : [...this.camera.target]
    };
  }

  _stepCameraAnim(now) {
    if (!this.camAnim) return;
    const a = this.camAnim;
    const raw = clamp((now - a.t0) / a.dur, 0, 1);
    const t = 1 - Math.pow(1 - raw, 3); // cubic ease-out
    this.camera.yaw = a.sYaw + (a.eYaw - a.sYaw) * t;
    this.camera.pitch = a.sPitch + (a.ePitch - a.sPitch) * t;
    this.camera.dist = a.sDist + (a.eDist - a.sDist) * t;
    this.camera.target = [
      a.sTarget[0] + (a.eTarget[0] - a.sTarget[0]) * t,
      a.sTarget[1] + (a.eTarget[1] - a.sTarget[1]) * t,
      a.sTarget[2] + (a.eTarget[2] - a.sTarget[2]) * t
    ];
    this._updateCameraEye();
    if (raw >= 1) {
      this.camAnim = null;
      this._persistCurrentProject();
    }
  }

  _frameCamera(focusSelected = false, animate = true) {
    const goal = this._computeFrameGoal(focusSelected);
    if (animate) {
      this._animateCameraTo(goal, 220);
    } else {
      this.camAnim = null;
      this.camera.target = goal.target;
      this.camera.dist = goal.dist;
      this._updateCameraEye();
    }
  }

  _scheduleCrispRefine() {
    clearTimeout(this.refineTimer);
    this.refineTimer = setTimeout(() => {
      this.refineTimer = null;
      // Only trigger delayed CPU mesh refinement when using CPU fallback (GPU raymarcher is ALREADY infinite-res!)
      if (!this.renderer.useRaymarch || this.renderer.showBricks) {
        this._rebuildScene(CRISP_VOXEL, true);
      }
      this._syncInspector();
      this._updateModeBanner();
      this._persistCurrentProject();
    }, 130);
  }

  _previewVoxelSize() {
    // Adaptive interactive drag voxel size: stays locked at silky 60 FPS even on dense multi-part scenes!
    const bricks = this.mesher.stats.activeBricks || 0;
    const heavyParts = this.shapes.filter(s => s.visible && (s.type === 'tube' || s.type === 'text' || s.repeat > 2 || Math.abs(s.bend || 0) > 1 || Math.abs(s.twist || 0) > 1)).length;
    if (bricks > 110 || heavyParts >= 6 || this.shapes.length >= 18) return 0.070;
    if (bricks > 75 || heavyParts >= 3 || this.shapes.length >= 12) return 0.062;
    return PREVIEW_VOXEL;
  }

  // ---------- Tools & UI ----------
  _enterPathEdit(shape) {
    if (!shape || shape.type !== 'tube' || !Array.isArray(shape.points) || shape.points.length < 2) return;
    this._closePanels();
    this.setSingleSelection(shape.id);
    this.editingPathId = shape.id;
    this.activePathPtIdx = Math.floor(shape.points.length * 0.5);
    document.getElementById('selectBar').classList.add('hidden');
    document.getElementById('contextBar').classList.add('hidden');
    document.getElementById('tubeBar').classList.add('hidden');
    document.getElementById('pathBar').classList.remove('hidden');
    this._updatePathBar();
    this._updateModeBanner();
    this._updateFabPosition();
    this._toast('Drag any gold bead to reshape curve');
  }

  _exitPathEdit(silent = false) {
    if (!this.editingPathId) return;
    this.editingPathId = null;
    this.activePathPtIdx = -1;
    document.getElementById('pathBar').classList.add('hidden');
    const isTransform = this.tool === 'move' || this.tool === 'scale' || this.tool === 'rotate';
    document.getElementById('selectBar').classList.toggle('hidden', this.tool !== 'select');
    document.getElementById('contextBar').classList.toggle('hidden', !isTransform);
    document.getElementById('tubeBar').classList.toggle('hidden', this.tool !== 'tube');
    this._updateModeBanner();
    this._updateFabPosition();
    if (!silent) this._toast('Finished path edit');
  }

  _updatePathBar() {
    const s = this.shapes.find(x => x.id === this.editingPathId);
    const lbl = document.getElementById('pathPointLabel');
    const delBtn = document.getElementById('pathDelPtBtn');
    const addBtn = document.getElementById('pathAddPtBtn');
    if (!s || !s.points) return;
    const n = s.points.length;
    lbl.textContent = this.activePathPtIdx >= 0 ? `Point ${this.activePathPtIdx + 1}/${n}` : `${n} points`;
    delBtn.disabled = n <= 2 || this.activePathPtIdx < 0;
    addBtn.disabled = n >= 16;
  }

  setTool(tool) {
    if (this.editingPathId) this._exitPathEdit(true);
    this.tool = tool;
    const ws = this._workspaceForTool(tool);
    if (ws === 'scene') this.lastSceneTool = tool;
    document.querySelectorAll('.dock-btn[data-tool]').forEach(b => {
      b.classList.toggle('active', b.dataset.tool === tool);
    });
    document.querySelectorAll('#workspaceBar [data-ws]').forEach(b => {
      b.classList.toggle('active', b.dataset.ws === ws);
    });
    document.querySelectorAll('#sceneMiniBar [data-tool]').forEach(b => {
      b.classList.toggle('active', b.dataset.tool === tool);
    });
    document.getElementById('sceneMiniBar')?.classList.toggle('hidden', ws !== 'scene');

    const isTransform = tool === 'move' || tool === 'scale' || tool === 'rotate';
    const isSculpt = tool === 'sculpt';
    const isPoly = tool === 'poly';
    document.getElementById('selectBar').classList.toggle('hidden', tool !== 'select');
    document.getElementById('contextBar').classList.toggle('hidden', !isTransform);
    document.getElementById('tubeBar').classList.toggle('hidden', tool !== 'tube');
    document.getElementById('sculptBar').classList.toggle('hidden', !isSculpt);
    document.getElementById('polyBar')?.classList.toggle('hidden', !isPoly);
    document.getElementById('polyLeftRail')?.classList.toggle('hidden', !isPoly);
    if (!isPoly && this.polyModal) this._commitPolyModal(true);
    if (!isPoly) {
      this.polyChordHeld = null;
      this.polyMultiHeld = false;
      this._hideRailWhisper();
      document.getElementById('polyModalHud')?.classList.add('hidden');
      document.getElementById('polyMorePopover')?.classList.add('hidden');
      document.body.classList.remove('poly-pop-open');
      const moreBtn = document.getElementById('polyMoreBtn');
      if (moreBtn) {
        moreBtn.classList.remove('active');
        moreBtn.setAttribute('aria-expanded', 'false');
      }
    }
    document.body.classList.toggle('sculpt-mode', isSculpt || isPoly);
    document.body.classList.toggle('poly-mode', isPoly);
    document.getElementById('pathBar').classList.add('hidden');
    if (!isSculpt) {
      this.sculptCursor = null;
      document.getElementById('sculptAlphaPopover')?.classList.add('hidden');
    }

    // Context-aware smart shortcut button right in the transform bar
    const floorBtn = document.getElementById('floorBtn');
    if (tool === 'move') floorBtn.textContent = 'Floor';
    else if (tool === 'scale') floorBtn.textContent = 'mm';
    else if (tool === 'rotate') floorBtn.textContent = '0°';

    if (tool !== 'orbit') this._closePanels();

    if (isTransform && this.selectedIds.size === 0 && this.shapes.length > 0) {
      this.selectedIds.add(this.shapes[0].id);
      this._syncInspector();
    }

    // If entering Sculpt mode and a Clay part exists in the scene, auto-focus it if selection isn't clay
    if (isSculpt) {
      const selClay = this.getSelectedList().find(s => s.type === 'clay' && s.visible);
      if (!selClay) {
        const anyClay = this.shapes.find(s => s.type === 'clay' && s.visible);
        if (anyClay) {
          this.selectedIds = new Set([anyClay.id]);
          this._syncInspector();
        }
      }
    }

    // If entering Blocky Poly Edit mode, focus an existing Poly mesh (or spawn a starter Poly Cube if scene is blank)
    if (isPoly) {
      const selPoly = this.getSelectedList().find(s => s.type === 'mesh' && s.visible);
      if (!selPoly) {
        const anyPoly = this.shapes.find(s => s.type === 'mesh' && s.visible);
        if (anyPoly) {
          this.selectedIds = new Set([anyPoly.id]);
          this.polySel.clear();
          this._syncInspector();
        } else if (this.shapes.filter(s => s.visible).length === 0) {
          this._addPolyCube(true);
        }
      }
      this._sanitizePolySelection();
    }

    this._updateSculptUi();
    this._updatePolyUi();
    this._updateModeBanner();
    this._updateFabPosition();
  }

  _updateModeBanner() {
    const banner = document.getElementById('modeBanner');
    const selList = this.getSelectedList();
    const sel = this.getPrimarySelected();
    const countLabel = selList.length === 0 ? 'none' : selList.length === 1 ? `"${selList[0].name}"` : `${selList.length} parts`;

    document.getElementById('selectCountLabel').textContent = `${selList.length} selected`;

    // Update interactive top-left Selected-Part Chip with live color dot + exact mm dimensions!
    const dot = document.getElementById('selChipDot');
    const nameEl = document.getElementById('selChipName');
    const dimsEl = document.getElementById('selChipDims');
    if (selList.length === 1 && sel) {
      dot.style.background = sel.op === 'cut' ? '#e85d56' : sel.color;
      dot.style.opacity = '1';
      nameEl.textContent = sel.op === 'cut' ? `${sel.name} (Carve)` : sel.name;
      const [w, h, d] = this._shapeDimsMm(sel).map(v => Math.round(v));
      dimsEl.textContent = `${w}×${h}×${d} mm`;
    } else if (selList.length > 1) {
      dot.style.background = '#ef9234';
      dot.style.opacity = '1';
      nameEl.textContent = `${selList.length} parts selected`;
      dimsEl.textContent = 'Tap for Style';
    } else {
      dot.style.background = '#6e6961';
      dot.style.opacity = '0.5';
      nameEl.textContent = 'Tap a part';
      dimsEl.textContent = '';
    }

    // Update 1-tap quick Carve/Solid and Edit Sketch/Text/Path chips above the dock
    const qOp = document.getElementById('quickOpBtn');
    const qEdit = document.getElementById('quickEditBtn');
    if (sel) {
      const isCut = sel.op === 'cut';
      qOp.textContent = isCut ? 'Solid' : 'Carve';
      qOp.classList.toggle('carve-active', isCut);
      const isEditable = (sel.type === 'outline' || sel.type === 'lathe' || sel.type === 'text' || sel.type === 'tube') && selList.length === 1;
      qEdit.classList.toggle('hidden', !isEditable || !!this.editingPathId);
      if (isEditable) {
        qEdit.textContent = sel.type === 'text' ? 'Text' : (sel.type === 'tube' ? 'Path' : 'Edit');
      }
    } else {
      qEdit.classList.add('hidden');
    }

    if (this.editingPathId) {
      banner.textContent = 'Drag gold beads to reshape · Drag cube to spin view';
    } else if (this.tool === 'orbit') {
      banner.textContent = 'Drag to spin · 2 fingers pan · Double-tap part';
    } else if (this.tool === 'select') {
      banner.textContent = 'Drag a box over parts to multi-select';
    } else if (this.tool === 'poly') {
      const activePoly = this._getActivePolyTarget();
      if (!activePoly) {
        banner.textContent = 'Tap any block to convert to Poly · or tap + Poly Cube';
      } else if (this.polyModal) {
        banner.textContent = 'Drag anywhere to dial · Tap next element to apply & keep going';
      } else {
        const subd = activePoly.mesh?.subdiv || 0;
        const subdTxt = subd > 0 ? ` · Smooth ${subd}` : '';
        const modeTxt = this.polySelMode === 'vert'
          ? 'Vert · Tap dots · Connect (F) or Dissolve · Hold G/S/R'
          : (this.polySelMode === 'edge'
            ? 'Edge · Double-tap Loop · Connect (F), Bevel, Dissolve'
            : 'Face · Hold E/G/S/R + drag, or tap face');
        banner.textContent = `${modeTxt}${subdTxt}`;
      }
    } else if (this.tool === 'sculpt') {
      const names = { build: 'Build', carve: 'Carve', smooth: 'Smooth', grab: 'Grab', flatten: 'Flatten', crease: 'Crease' };
      const activeAlpha = this._getActiveSculptAlpha();
      const alphaTxt = activeAlpha ? ` · ${activeAlpha.name}${this.sculptAlphaMode === 'stamp' ? ' Stamp' : ''}` : '';
      const symTxt = this.sculptSymmetry ? ' · Sym X' : '';
      const actionTxt = (activeAlpha && this.sculptAlphaMode === 'stamp')
        ? 'Tap at Size · Drag a smaller stamp and rotate'
        : 'Drag any shape to sculpt · Empty space spins';
      banner.textContent = `${names[this.sculptBrush] || 'Sculpt'}${alphaTxt}${symTxt} · ${actionTxt}`;
    } else if (this.tool === 'tube') {
      if (this.tubePlaneMode === 'surface') {
        banner.textContent = 'Draw on 3D surface · Drag cube to spin angle';
      } else if (this.tubePlaneMode === 'face') {
        banner.textContent = 'Touch any 3D face to draw flat right onto it';
      } else if (this.tubePlaneMode === 'view') {
        banner.textContent = 'Draw flat to your view · Drag cube to spin angle';
      } else {
        const plane = this._currentDrawPlane();
        banner.textContent = `Draw flat on ${plane.label} plane · Drag cube to spin`;
      }
    } else {
      const verb = this.tool === 'move' ? 'Move' : this.tool === 'scale' ? 'Resize' : 'Turn';
      const hint = this.tool === 'move'
        ? (this.snap ? 'Drag arrows or screen · Tap coords to type' : 'Drag arrows or screen · Guides OFF')
        : (this.tool === 'scale'
          ? 'Drag colored cubes per-axis · Drag screen for all'
          : 'Drag colored rings to spin cleanly · Drag screen free');
      banner.textContent = selList.length > 0
        ? hint
        : `Tap a part first to ${verb.toLowerCase()}`;
    }

    if (!this.gesture || !this.gesture.moved) this._updateCoordPill();
  }

  _updateCoordPill(overrideText = null, isActive = false) {
    const el = document.getElementById('dragReadout');
    if (!el) return;
    if (overrideText !== null) {
      el.textContent = overrideText;
      el.classList.toggle('is-active', isActive);
      el.classList.remove('is-tappable');
      return;
    }
    const sel = this.getPrimarySelected();
    if (this.tool === 'move' && sel) {
      const rx = Math.round(sel.pos[0] * 50 * 10) / 10;
      const ry = Math.round(sel.pos[1] * 50 * 10) / 10;
      const rz = Math.round(sel.pos[2] * 50 * 10) / 10;
      el.textContent = `X ${rx} · Y ${ry} · Z ${rz} mm`;
      el.classList.remove('is-active');
      el.classList.add('is-tappable');
      this._syncCoordPopover();
    } else {
      el.textContent = '';
      el.classList.remove('is-active', 'is-tappable');
      document.getElementById('coordPopover')?.classList.add('hidden');
    }
  }

  _syncCoordPopover() {
    const pop = document.getElementById('coordPopover');
    const sel = this.getPrimarySelected();
    if (!pop || pop.classList.contains('hidden') || !sel) return;
    const ids = ['posX', 'posY', 'posZ'];
    for (let i = 0; i < 3; i++) {
      const inp = document.getElementById(ids[i]);
      if (inp && document.activeElement !== inp) {
        inp.value = String(Math.round(sel.pos[i] * 50 * 10) / 10);
      }
    }
  }

  _setSelectedPosMm(axisIdx, newMm) {
    if (!Number.isFinite(newMm)) return;
    const list = this.getSelectedList();
    const primary = this.getPrimarySelected();
    if (list.length === 0 || !primary) return;
    const targetVal = clamp(newMm / 50, -6.0, 6.0);
    const delta = targetVal - primary.pos[axisIdx];
    if (Math.abs(delta) < 1e-5) return;
    this._pushUndo();
    const dirty = new Set();
    for (const s of list) {
      s.pos[axisIdx] += delta;
      dirty.add(s.id);
    }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._updateCoordPill();
    this._persistCurrentProject();
  }

  _zeroSelectedXZ() {
    const list = this.getSelectedList();
    const primary = this.getPrimarySelected();
    if (list.length === 0 || !primary) return;
    const dx = -primary.pos[0], dz = -primary.pos[2];
    if (Math.abs(dx) < 1e-5 && Math.abs(dz) < 1e-5) {
      this._toast('Already at X 0, Z 0');
      return;
    }
    this._pushUndo();
    const dirty = new Set();
    for (const s of list) {
      s.pos[0] += dx;
      s.pos[2] += dz;
      dirty.add(s.id);
    }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._updateCoordPill();
    this._persistCurrentProject();
    this._toast('Centered to X 0, Z 0 mm');
  }

  // Smart single-axis camera pan:
  //  - Horizontal drag -> strictly across X/Z floor plane (Y never drifts!)
  //  - Vertical drag -> strictly up/down along world Y (or forward/back X/Z when looking down from Top!)
  _applySmartPan(dx, dy, lock, startTarget, basis) {
    const panFactor = this.camera.dist * 0.0022;
    let tx = startTarget[0], ty = startTarget[1], tz = startTarget[2];
    let label = null;

    if (lock === 'h') {
      tx -= basis.right[0] * dx * panFactor;
      tz -= basis.right[2] * dx * panFactor;
      label = 'Camera: X / Z Floor';
    } else if (lock === 'v') {
      if (Math.abs(this.camera.pitch) > 0.85) {
        // Looking straight down/up: vertical drag glides forward/back across the X/Z floor!
        const fx = basis.up[0], fz = basis.up[2];
        const fl = Math.hypot(fx, fz) || 1;
        tx += (fx / fl) * dy * panFactor;
        tz += (fz / fl) * dy * panFactor;
        label = 'Camera: X / Z Floor';
      } else {
        // Pure Y elevator: straight up/down with zero X/Z drift!
        ty += dy * panFactor;
        label = 'Camera: Y Height';
      }
    } else {
      tx += -basis.right[0] * dx * panFactor + basis.up[0] * dy * panFactor;
      ty += -basis.right[1] * dx * panFactor + basis.up[1] * dy * panFactor;
      tz += -basis.right[2] * dx * panFactor + basis.up[2] * dy * panFactor;
    }

    this.camera.target = [tx, ty, tz];
    this._updateCameraEye();
    if (label) this._updateCoordPill(label, true);
  }

  _updateFabPosition() {
    const fab = document.getElementById('addOpenBtn');
    const qa = document.getElementById('quickActions');
    const panelOpen = !document.getElementById('inspectorDrawer').classList.contains('hidden')
      || !document.getElementById('addSheet').classList.contains('hidden');
    document.body.classList.toggle('panel-open', panelOpen);
    const isSculpt = this.tool === 'sculpt';
    const isPoly = this.tool === 'poly';
    const hasContextBar = this.tool !== 'orbit' || !!this.editingPathId;

    fab.classList.toggle('hidden', panelOpen || !!this.editingPathId || isSculpt || isPoly);
    fab.classList.toggle('raised', hasContextBar);

    qa.classList.toggle('hidden', panelOpen || this.selectedIds.size === 0 || !!this.editingPathId || isSculpt || isPoly);
    qa.classList.toggle('raised', hasContextBar);
    this._updateSculptUi();
    this._updatePolyUi();
  }

  _getActiveClayTarget() {
    const selClay = this.getSelectedList().find(s => s.type === 'clay' && s.visible && getClayVolume(s.clay?.id));
    if (selClay) return selClay;
    return this.shapes.find(s => s.type === 'clay' && s.visible && getClayVolume(s.clay?.id)) || null;
  }

  _getActiveSculptAlpha() {
    if (this.sculptBrush !== 'build' && this.sculptBrush !== 'carve' && this.sculptBrush !== 'crease') return null;
    return getSculptAlpha(this.sculptAlphaId);
  }

  _updateSculptUi() {
    const isSculpt = this.tool === 'sculpt';
    const bakeBanner = document.getElementById('sculptBakeBanner');
    const hiResBtn = document.getElementById('sculptHiResBtn');
    const alphaBtn = document.getElementById('sculptAlphaBtn');
    const bakeAllBtn = document.getElementById('bakeAllBtn');
    const newBallBtn = document.getElementById('newClayBallBtn');
    const clay = this._getActiveClayTarget();
    const vol = clay ? getClayVolume(clay.clay?.id) : null;
    const visShapes = this.shapes.filter(s => s.visible);
    const hasMultiToMerge = visShapes.length >= 2 && visShapes.some(s => s.op === 'add');
    const isEmpty = visShapes.length === 0;
    const alphaOpen = !document.getElementById('sculptAlphaPopover')?.classList.contains('hidden');

    if (bakeBanner) {
      const panelOpen = !document.getElementById('inspectorDrawer').classList.contains('hidden')
        || !document.getElementById('addSheet').classList.contains('hidden')
        || alphaOpen;
      bakeBanner.classList.toggle('hidden', !isSculpt || panelOpen || (!hasMultiToMerge && !isEmpty));
    }
    if (bakeAllBtn) bakeAllBtn.classList.toggle('hidden', !hasMultiToMerge);
    if (newBallBtn) newBallBtn.classList.toggle('hidden', !isEmpty);
    if (alphaBtn) {
      const a = getSculptAlpha(this.sculptAlphaId);
      alphaBtn.textContent = a ? a.name : 'Tex';
      alphaBtn.classList.toggle('active', !!a || alphaOpen);
    }
    if (hiResBtn) {
      const res = vol ? vol.res : DEFAULT_CLAY_RES;
      hiResBtn.textContent = res >= HIRES_CLAY_RES ? '128³ ✓' : '96³ ↑';
      hiResBtn.classList.toggle('active', res >= HIRES_CLAY_RES);
      hiResBtn.disabled = !vol;
    }
  }

  _renderAlphaGrid() {
    const grid = document.getElementById('alphaGrid');
    if (!grid) return;
    const list = listAllSculptAlphas();
    grid.innerHTML = '';
    for (const item of list) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'alpha-card' + (this.sculptAlphaId === item.id ? ' active' : '');
      if (item.alpha) {
        const img = document.createElement('img');
        img.className = 'alpha-thumb';
        img.alt = item.name;
        img.src = getAlphaPreviewUrl(item.alpha);
        card.appendChild(img);
      } else {
        const dot = document.createElement('div');
        dot.className = 'alpha-thumb';
        card.appendChild(dot);
      }
      const lbl = document.createElement('span');
      lbl.textContent = item.name;
      card.appendChild(lbl);
      if (!item.builtin) {
        const del = document.createElement('span');
        del.className = 'alpha-del';
        del.textContent = '×';
        del.title = 'Remove texture';
        del.addEventListener('click', ev => {
          ev.stopPropagation();
          if (this.sculptAlphaId === item.id) this.sculptAlphaId = 'none';
          deleteCustomAlpha(item.id);
          this._renderAlphaGrid();
          this._updateSculptUi();
          this._updateModeBanner();
        });
        card.appendChild(del);
      }
      card.addEventListener('click', () => {
        this.sculptAlphaId = item.id;
        // Auto-switch to Build if currently on Grab/Smooth/Flat so the chosen texture works immediately!
        if (item.id !== 'none' && this.sculptBrush !== 'build' && this.sculptBrush !== 'carve' && this.sculptBrush !== 'crease') {
          this.sculptBrush = 'build';
          document.querySelectorAll('#sculptBrushGroup [data-brush]').forEach(b => b.classList.toggle('active', b.dataset.brush === 'build'));
        }
        document.getElementById('sculptAlphaPopover')?.classList.add('hidden');
        this._renderAlphaGrid();
        this._updateSculptUi();
        this._updateModeBanner();
        this._toast(item.id === 'none' ? 'Smooth brush (no texture)' : `${item.name} brush (${this.sculptAlphaMode === 'stamp' ? 'Stamp' : 'Drag'})`);
      });
      grid.appendChild(card);
    }
  }

  _closePanels() {
    const drawerEl = document.getElementById('inspectorDrawer');
    drawerEl.classList.add('hidden');
    drawerEl.classList.remove('is-scrubbing');
    drawerEl.querySelectorAll('.is-scrub-active').forEach(n => n.classList.remove('is-scrub-active'));
    document.getElementById('addSheet').classList.add('hidden');
    document.getElementById('coordPopover')?.classList.add('hidden');
    document.getElementById('editOpenBtn').classList.remove('active');
    document.getElementById('sceneStyleBtn')?.classList.remove('active');
    this._closePopovers();
    this._updateFabPosition();
  }

  _bindUi() {
    document.getElementById('presetSelect').addEventListener('change', e => {
      this.switchProject(e.target.value, false);
    });

    // Tap LOAM badge to toggle optional developer performance stats (clean by default for beginners!)
    const brandBtn = document.getElementById('brandStatsBtn');
    brandBtn.addEventListener('click', () => {
      this.uiPrefs.showStats = !this.uiPrefs.showStats;
      this._saveUiPrefs();
      this._applyUiPrefs();
    });

    // Tap top-left Selected-Part Chip to jump straight into Style
    document.getElementById('selectionChip').addEventListener('click', () => {
      this._openStyleDrawer('props');
    });

    document.getElementById('undoBtn').addEventListener('click', () => this.undo());
    document.getElementById('redoBtn').addEventListener('click', () => this.redo());

    // Keep custom matte range slider fill bars synced across the entire UI
    document.querySelectorAll('input[type="range"]').forEach(el => this._syncRangeFill(el));
    document.addEventListener('input', e => {
      if (e.target && e.target.type === 'range') this._syncRangeFill(e.target);
    });

    // 4-Mode Workspace Bar (Scene | Poly | Sculpt | Draw) + Compact Scene Mini-Bar
    document.querySelectorAll('#workspaceBar [data-ws]').forEach(btn => {
      btn.addEventListener('click', () => {
        const ws = btn.dataset.ws;
        if (ws === 'poly') this.setTool('poly');
        else if (ws === 'sculpt') this.setTool('sculpt');
        else if (ws === 'draw') this.setTool('tube');
        else this.setTool(this.lastSceneTool || 'orbit');
      });
    });
    document.querySelectorAll('#sceneMiniBar [data-tool]').forEach(btn => {
      btn.addEventListener('click', () => this.setTool(btn.dataset.tool));
    });
    document.getElementById('sceneStyleBtn')?.addEventListener('click', () => {
      const drawer = document.getElementById('inspectorDrawer');
      if (drawer.classList.contains('hidden')) this._openStyleDrawer();
      else this._closePanels();
    });

    // Real Studio Settings Sheet (Viewport, Touch & Controls, Sculpt & Performance, Workspace)
    const settingsBtn = document.getElementById('settingsBtn');
    const settingsPop = document.getElementById('settingsPopover');
    settingsBtn?.addEventListener('click', e => {
      e.stopPropagation();
      if (!settingsPop) return;
      const opening = settingsPop.classList.contains('hidden');
      this._closePopovers();
      if (opening) {
        this._applyUiPrefs();
        settingsPop.classList.remove('hidden');
        const sc = settingsPop.querySelector('.set-scroll');
        if (sc) sc.scrollTop = 0;
        settingsBtn.classList.add('active');
        settingsBtn.setAttribute('aria-expanded', 'true');
        document.body.classList.add('settings-open');
      }
    });
    document.getElementById('closeSettingsBtn')?.addEventListener('click', () => this._closePopovers());

    document.querySelectorAll('#uiThemeSeg [data-uitheme]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.uiTheme = btn.dataset.uitheme;
        this._saveUiPrefs();
        this._applyUiPrefs();
        const names = { carbon: 'Carbon dark studio', stone: 'Stone neutral turntable', paper: 'Paper daylight studio' };
        this._toast(names[this.uiPrefs.uiTheme] || 'Theme updated');
      });
    });
    document.querySelectorAll('#uiAccentSeg [data-accent]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.accent = btn.dataset.accent;
        this._saveUiPrefs();
        this._applyUiPrefs();
      });
    });
    document.querySelectorAll('#shadeModeSeg [data-shade]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.shading = btn.dataset.shade;
        this._saveUiPrefs();
        this._applyShadingPref(true);
        const labels = { color: 'Studio Color view', clay: 'Sculpt Clay view', normals: 'Surface Normals view', bricks: 'Sparse Voxel Grid view' };
        this._toast(labels[this.uiPrefs.shading] || 'Shading updated');
      });
    });
    document.querySelectorAll('#cameraFovSeg [data-fov]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.cameraFov = Number(btn.dataset.fov) || 45;
        this._saveUiPrefs();
        this._applyUiPrefs();
        this._toast(`Camera lens ${this.uiPrefs.cameraFov}°`);
      });
    });
    document.getElementById('setShowGrid')?.addEventListener('click', () => {
      this.uiPrefs.showGrid = !this.uiPrefs.showGrid;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.showGrid ? 'Floor grid ON' : 'Floor grid OFF');
    });
    document.getElementById('setShowViewCube')?.addEventListener('click', () => {
      this.uiPrefs.showViewCube = !this.uiPrefs.showViewCube;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.showViewCube ? 'ViewCube ON' : 'ViewCube hidden');
    });
    const orbitSpeedSlider = document.getElementById('setOrbitSpeed');
    orbitSpeedSlider?.addEventListener('input', () => {
      this.uiPrefs.orbitSpeed = clamp(parseFloat(orbitSpeedSlider.value) || 1.0, 0.5, 2.0);
      const v = document.getElementById('setOrbitSpeedVal');
      if (v) v.textContent = `${this.uiPrefs.orbitSpeed.toFixed(1)}×`;
      this._saveUiPrefs();
    });
    document.getElementById('setInvertY')?.addEventListener('click', () => {
      this.uiPrefs.invertOrbitY = !this.uiPrefs.invertOrbitY;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.invertOrbitY ? 'Inverted Orbit Y ON' : 'Standard Orbit Y');
    });
    document.getElementById('setBrushCursor')?.addEventListener('click', () => {
      this.uiPrefs.showBrushCursor = !this.uiPrefs.showBrushCursor;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.showBrushCursor ? 'Brush ring ON' : 'Brush ring hidden');
    });
    document.getElementById('setSnapToggle')?.addEventListener('click', () => {
      this.uiPrefs.snap = !this.uiPrefs.snap;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._updateModeBanner();
      this._toast(this.snap ? 'Magnetic snap ON' : 'Magnetic snap OFF');
    });
    document.getElementById('setRightHandRail')?.addEventListener('click', () => {
      this.uiPrefs.rightHandRail = !this.uiPrefs.rightHandRail;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.rightHandRail ? 'Poly rail moved to right' : 'Poly rail on left');
    });
    document.querySelectorAll('#renderQualSeg [data-qual]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.renderQuality = btn.dataset.qual;
        this._saveUiPrefs();
        this._applyUiPrefs();
        const labels = { battery: 'Battery saver quality', auto: 'Balanced quality', sharp: 'Max Retina sharpness' };
        this._toast(labels[this.uiPrefs.renderQuality] || 'Quality updated');
      });
    });
    document.querySelectorAll('#defaultClayResSeg [data-clayres]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.defaultClayRes = Number(btn.dataset.clayres) === 128 ? 128 : 96;
        this._saveUiPrefs();
        this._applyUiPrefs();
        this._toast(`New clay grid: ${this.uiPrefs.defaultClayRes}³`);
      });
    });
    document.getElementById('setShowStats')?.addEventListener('click', () => {
      this.uiPrefs.showStats = !this.uiPrefs.showStats;
      this._saveUiPrefs();
      this._applyUiPrefs();
    });
    document.querySelectorAll('#dockModeSeg [data-dockmode]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.dockMode = btn.dataset.dockmode === 'classic' ? 'classic' : 'compact';
        this._saveUiPrefs();
        this._applyUiPrefs();
        this._toast(this.uiPrefs.dockMode === 'classic' ? 'Classic Dock enabled' : 'Compact 4-Mode enabled');
      });
    });
    document.querySelectorAll('#uiLabelsSeg [data-uilabels]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.uiPrefs.railLabels = btn.dataset.uilabels === '1';
        this._saveUiPrefs();
        this._applyUiPrefs();
        this._toast(this.uiPrefs.railLabels ? 'Poly rail labels ON' : 'Poly rail icons only');
      });
    });
    document.getElementById('setShowHints')?.addEventListener('click', () => {
      this.uiPrefs.showHints = !this.uiPrefs.showHints;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._toast(this.uiPrefs.showHints ? 'Tool hints ON' : 'Tool hints OFF');
    });
    document.getElementById('resetSettingsBtn')?.addEventListener('click', () => {
      this.uiPrefs = { ...DEFAULT_UI_PREFS };
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._applyShadingPref(true);
      this._toast('Settings restored to defaults');
    });
    let clearConfirmTimer = null;
    const clearSaveBtn = document.getElementById('clearAutosaveBtn');
    clearSaveBtn?.addEventListener('click', () => {
      if (clearSaveBtn.dataset.armed === '1') {
        clearTimeout(clearConfirmTimer);
        clearSaveBtn.dataset.armed = '';
        clearSaveBtn.textContent = 'Clear Autosave';
        try { localStorage.removeItem(STORAGE_KEY); } catch {}
        this.projectsStore = { activeKey: 'mascot', projects: {} };
        this.switchProject(this.currentProjectKey || 'mascot', false);
        this._closePopovers();
        this._toast('Cleared local autosave');
      } else {
        clearSaveBtn.dataset.armed = '1';
        clearSaveBtn.textContent = 'Tap again to clear';
        clearTimeout(clearConfirmTimer);
        clearConfirmTimer = setTimeout(() => {
          clearSaveBtn.dataset.armed = '';
          clearSaveBtn.textContent = 'Clear Autosave';
        }, 3500);
      }
    });

    // On-Demand Poly Operations Popover (⋯) + Fleeting Left-Rail Whisper Labels
    const polyMoreBtn = document.getElementById('polyMoreBtn');
    const polyMorePop = document.getElementById('polyMorePopover');
    polyMoreBtn?.addEventListener('click', e => {
      e.stopPropagation();
      if (!polyMorePop) return;
      const opening = polyMorePop.classList.contains('hidden');
      this._closePopovers();
      if (opening) {
        polyMorePop.classList.remove('hidden');
        polyMoreBtn.classList.add('active');
        polyMoreBtn.setAttribute('aria-expanded', 'true');
        document.body.classList.add('poly-pop-open');
      }
    });
    document.querySelectorAll('#polyMorePopover .pop-op-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        polyMorePop?.classList.add('hidden');
        document.body.classList.remove('poly-pop-open');
        if (polyMoreBtn) {
          polyMoreBtn.classList.remove('active');
          polyMoreBtn.setAttribute('aria-expanded', 'false');
        }
      });
    });
    document.querySelectorAll('#polyLeftRail [data-label]').forEach(btn => {
      btn.addEventListener('pointerenter', e => {
        if (e.pointerType === 'mouse') this._showRailWhisper(btn, 0);
      });
      btn.addEventListener('pointerleave', e => {
        if (e.pointerType === 'mouse') this._hideRailWhisper();
      });
      btn.addEventListener('pointerdown', () => {
        this._showRailWhisper(btn, 1150);
      });
    });

    // Interactive 3D View Cube: tap any face/edge/corner to glide cleanly, drag to orbit from ANY tool!
    this.viewCube = new ViewCube(document.getElementById('viewCube'), {
      onSnapDirection: (dir, label) => {
        const { yaw, pitch } = dirToYawPitch(dir[0], dir[1], dir[2]);
        const goal = this._computeFrameGoal(false);
        this._animateCameraTo({ yaw, pitch, target: goal.target, dist: goal.dist }, 220);
        this._toast(label);
      },
      onOrbitDrag: (dx, dy) => {
        this.camAnim = null;
        const spd = this.uiPrefs?.orbitSpeed || 1.0;
        const yDir = this.uiPrefs?.invertOrbitY ? -1 : 1;
        this.camera.yaw -= dx * 0.015 * spd;
        this.camera.pitch = clamp(this.camera.pitch + dy * 0.015 * spd * yDir, -1.45, 1.48);
        this._updateCameraEye();
      },
      onReset: () => {
        const goal = this._computeFrameGoal(false);
        this._animateCameraTo({ yaw: 0.55, pitch: 0.30, target: goal.target, dist: goal.dist }, 220);
        this._toast('3/4 View');
      }
    });

    // Cross-Section Cutaway View
    const sliceBtn = document.getElementById('sliceToggleBtn');
    const slicePanel = document.getElementById('slicePanel');
    const sliceSlider = document.getElementById('sliceSlider');
    const sliceVal = document.getElementById('sliceVal');
    const syncSliceUi = () => {
      sliceBtn.classList.toggle('active', this.renderer.sliceEnabled);
      slicePanel.classList.toggle('hidden', !this.renderer.sliceEnabled);
      sliceVal.textContent = `${Math.round(this.renderer.sliceY * 50)} mm`;
    };
    sliceBtn.addEventListener('click', () => {
      this.renderer.sliceEnabled = !this.renderer.sliceEnabled;
      if (this.renderer.sliceEnabled) {
        // Auto-range slider cleanly around the current sculpture height
        let minY = 0, maxY = 1.6;
        if (this.mesher.compiledShapes.length > 0) {
          minY = Infinity; maxY = -Infinity;
          for (const cs of this.mesher.compiledShapes) {
            if (cs.minY < minY) minY = cs.minY;
            if (cs.maxY > maxY) maxY = cs.maxY;
          }
          minY = Math.max(-0.5, minY - 0.05);
          maxY = Math.max(minY + 0.4, maxY + 0.08);
        }
        sliceSlider.min = minY.toFixed(2);
        sliceSlider.max = maxY.toFixed(2);
        this.renderer.sliceY = (minY + maxY) * 0.52;
        sliceSlider.value = this.renderer.sliceY.toFixed(2);
      }
      syncSliceUi();
      this.sculptCursor = null;
      this.renderer.markDirty();
      this._toast(this.renderer.sliceEnabled ? 'Cross-section cutaway ON' : 'Cross-section cutaway OFF');
    });
    sliceSlider.addEventListener('input', () => {
      this.renderer.sliceY = parseFloat(sliceSlider.value) || 0;
      this.sculptCursor = null;
      this.renderer.markDirty();
      sliceVal.textContent = `${Math.round(this.renderer.sliceY * 50)} mm`;
    });

    document.getElementById('exitLowPolyBtn').addEventListener('click', () => this._exitLowPolyPreview(true));

    document.querySelectorAll('.dock-btn[data-tool]').forEach(btn => {
      btn.addEventListener('click', () => this.setTool(btn.dataset.tool));
    });

    document.getElementById('selectAllBtn').addEventListener('click', () => {
      this.selectedIds = new Set(this.shapes.filter(s => s.visible).map(s => s.id));
      this._syncInspector();
      this._updateModeBanner();
      this._toast(`Selected all ${this.selectedIds.size} parts`);
    });
    document.getElementById('selectAddToggle').addEventListener('click', e => {
      this.selectAdditive = !this.selectAdditive;
      e.currentTarget.classList.toggle('active', this.selectAdditive);
      this._toast(this.selectAdditive ? 'Box adds to current selection' : 'Box starts fresh selection');
    });
    document.getElementById('selectClearBtn').addEventListener('click', () => {
      this.selectedIds.clear();
      this._syncInspector();
      this._updateModeBanner();
    });

    document.querySelectorAll('#axisGroup .ctx-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.axis = btn.dataset.axis;
        document.querySelectorAll('#axisGroup .ctx-btn').forEach(b => b.classList.toggle('active', b === btn));
      });
    });
    document.getElementById('snapBtn').addEventListener('click', () => {
      this.uiPrefs.snap = !this.snap;
      this._saveUiPrefs();
      this._applyUiPrefs();
      this._updateModeBanner();
      this._toast(this.snap ? 'Magnetic snap ON' : 'Free drag (snap OFF)');
    });
    document.getElementById('floorBtn').addEventListener('click', () => {
      if (this.tool === 'scale') {
        this._openStyleDrawer('shape');
        const wInp = document.getElementById('dimW');
        wInp.focus(); wInp.select();
      } else if (this.tool === 'rotate') {
        this._resetSelectedRotation();
      } else {
        this._dropSelectedToFloor();
      }
    });

    // Tappable Coordinate Pill -> opens compact inline X / Y / Z mm editor (zero extra toolbar buttons!)
    const coordPopover = document.getElementById('coordPopover');
    document.getElementById('dragReadout').addEventListener('click', () => {
      if (this.tool !== 'move' || this.selectedIds.size === 0) return;
      const opening = coordPopover.classList.contains('hidden');
      coordPopover.classList.toggle('hidden', !opening);
      if (opening) {
        this._syncCoordPopover();
        const xInp = document.getElementById('posX');
        xInp.focus();
        xInp.select();
      }
    });
    ['posX', 'posY', 'posZ'].forEach((id, axisIdx) => {
      const inp = document.getElementById(id);
      const commit = () => {
        const val = parseFloat(inp.value);
        if (Number.isFinite(val)) this._setSelectedPosMm(axisIdx, val);
        else this._syncCoordPopover();
      };
      inp.addEventListener('change', commit);
      inp.addEventListener('keydown', e => {
        if (e.key === 'Enter') { commit(); inp.blur(); }
        if (e.key === 'Escape') { coordPopover.classList.add('hidden'); inp.blur(); }
      });
    });
    document.getElementById('coordZeroXZBtn').addEventListener('click', () => {
      this._zeroSelectedXZ();
      this._syncCoordPopover();
    });
    document.getElementById('coordDoneBtn').addEventListener('click', () => {
      coordPopover.classList.add('hidden');
    });

    const tubePlaneModes = [
      { id: 'view',    label: 'Flat: View',    toast: 'Flat to your screen from any angle' },
      { id: 'face',    label: 'Flat: On Face', toast: 'Locks flat onto whichever 3D face you touch!' },
      { id: 'front',   label: 'Flat: Front',   toast: 'Locked flat to Front plane' },
      { id: 'side',    label: 'Flat: Side',    toast: 'Locked flat to Side plane' },
      { id: 'top',     label: 'Flat: Top',     toast: 'Locked flat to Top (horizontal) plane' },
      { id: 'surface', label: 'Surface',       toast: 'Drawing directly on 3D surfaces' }
    ];
    const tubePlaneBtn = document.getElementById('tubePlaneBtn');
    tubePlaneBtn.addEventListener('click', () => {
      const idx = (tubePlaneModes.findIndex(m => m.id === this.tubePlaneMode) + 1) % tubePlaneModes.length;
      const next = tubePlaneModes[idx];
      this.tubePlaneMode = next.id;
      tubePlaneBtn.textContent = next.label;
      tubePlaneBtn.classList.toggle('active', next.id !== 'surface');
      this._updateModeBanner();
      this._toast(next.toast);
    });

    const tubeThickVal = document.getElementById('tubeThickVal');
    document.getElementById('tubeRadiusSlider').addEventListener('input', e => {
      this.tubeRadius = parseFloat(e.target.value);
      tubeThickVal.textContent = `${Math.round(this.tubeRadius * 100)}mm`;
    });
    document.getElementById('tubeTaperBtn').addEventListener('click', e => {
      this.tubeTaper = !this.tubeTaper;
      e.currentTarget.classList.toggle('active', this.tubeTaper);
      this._toast(this.tubeTaper ? 'Pointed stroke ends ON (great for horns & eyebrows)' : 'Uniform stroke thickness');
    });
    document.getElementById('tubeMirrorBtn').addEventListener('click', e => {
      this.tubeMirror = !this.tubeMirror;
      e.currentTarget.classList.toggle('active', this.tubeMirror);
    });
    document.getElementById('tubeCutBtn').addEventListener('click', e => {
      this.tubeCut = !this.tubeCut;
      e.currentTarget.classList.toggle('active', this.tubeCut);
    });

    document.getElementById('addOpenBtn').addEventListener('click', () => {
      const sheet = document.getElementById('addSheet');
      const open = sheet.classList.contains('hidden');
      this._closePanels();
      if (open) {
        sheet.classList.remove('hidden');
        this._syncAddSheetTab();
        this._updateFabPosition();
      }
    });
    document.getElementById('closeAddBtn').addEventListener('click', () => this._closePanels());
    document.querySelectorAll('#addTabGroup .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.addTab = btn.dataset.addtab === 'library' ? 'library' : 'shapes';
        this._syncAddSheetTab();
      });
    });
    document.getElementById('saveToLibBtn').addEventListener('click', () => {
      const selList = this.getSelectedList();
      if (selList.length === 0) { this._toast('Select 1 or more parts first'); return; }
      const defaultName = selList.length === 1 ? selList[0].name : `${selList[0].name} Set`;
      const name = window.prompt('Save part to Library as:', defaultName);
      if (!name || !name.trim()) return;
      const item = buildLibraryItem(name.trim(), selList);
      if (!item) return;
      this.customLibrary.unshift(item);
      saveCustomLibrary(this.customLibrary);
      this._renderLibrary();
      this._toast(`Saved "${item.name}" to Library`);
    });

    // Reference Image Tracing Layer (lives cleanly inside Parts tab!)
    const refInput = document.getElementById('refImgInput');
    document.getElementById('refLoadBtn').addEventListener('click', () => refInput.click());
    refInput.addEventListener('change', () => {
      const file = refInput.files?.[0];
      refInput.value = '';
      if (!file) return;
      if (this._refUrl) URL.revokeObjectURL(this._refUrl);
      this._refUrl = URL.createObjectURL(file);
      this._refVisible = true;
      document.getElementById('refOverlayImg').src = this._refUrl;
      this._syncRefUi();
      this._toast('Reference photo loaded — adjust opacity in Parts');
    });
    document.getElementById('refToggleBtn').addEventListener('click', () => {
      if (!this._refUrl) return;
      this._refVisible = !this._refVisible;
      this._syncRefUi();
    });
    document.getElementById('refClearBtn').addEventListener('click', () => {
      if (this._refUrl) URL.revokeObjectURL(this._refUrl);
      this._refUrl = null;
      this._refVisible = false;
      document.getElementById('refOverlayImg').removeAttribute('src');
      this._syncRefUi();
      this._toast('Cleared reference photo');
    });
    document.getElementById('refOpacitySlider').addEventListener('input', e => {
      document.getElementById('refOverlayImg').style.opacity = String((parseFloat(e.target.value) || 35) / 100);
    });
    document.getElementById('refScaleSlider').addEventListener('input', e => {
      const sc = (parseFloat(e.target.value) || 85) / 85;
      document.getElementById('refOverlayImg').style.transform = `scale(${sc.toFixed(2)})`;
    });
    document.querySelectorAll('#addOpGroup .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.addOpMode = btn.dataset.addmode === 'cut' ? 'cut' : 'add';
        document.querySelectorAll('#addOpGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
        document.getElementById('addGrid').classList.toggle('carve-mode', this.addOpMode === 'cut');
      });
    });
    document.querySelectorAll('.add-card').forEach(card => {
      card.addEventListener('click', () => {
        this._closePanels();
        const op = card.dataset.forcecut === '1' ? 'cut' : (card.dataset.add === 'hollowcup' ? 'add' : this.addOpMode);
        if (card.dataset.add === 'outline') this._openOutline(null, op);
        else if (card.dataset.add === 'lathe') this._openLathe(null, op);
        else if (card.dataset.add === 'text') this._openTextModal(null, op);
        else if (card.dataset.add === 'clay') this._addClayBall();
        else if (card.dataset.add === 'polymesh') this._addPolyCube();
        else this._addPrimitive(card.dataset.add, op);
      });
    });
    const openSelectedEditable = () => {
      const shape = this.getPrimarySelected();
      if (!shape || this.selectedIds.size !== 1) return;
      this._closePanels();
      if (shape.type === 'outline') this._openOutline(shape);
      else if (shape.type === 'lathe') this._openLathe(shape);
      else if (shape.type === 'text') this._openTextModal(shape);
      else if (shape.type === 'tube') this._enterPathEdit(shape);
    };
    document.getElementById('editOutlineBtn').addEventListener('click', openSelectedEditable);
    document.getElementById('quickEditBtn').addEventListener('click', openSelectedEditable);
    document.getElementById('quickOpBtn').addEventListener('click', () => this._toggleSelectedCarve());

    // Editable 3D Text Modal
    const textModal = document.getElementById('textModal');
    const textInput = document.getElementById('textStringInput');
    const textWeightSlider = document.getElementById('textWeightSlider');
    const textSpacingSlider = document.getElementById('textSpacingSlider');
    const syncTextLabels = () => {
      const w = parseFloat(textWeightSlider.value);
      const sp = parseFloat(textSpacingSlider.value);
      document.getElementById('textWeightVal').textContent = w <= 0.08 ? 'Slim' : (w >= 0.14 ? 'Heavy' : 'Bold');
      document.getElementById('textSpacingVal').textContent = sp <= 0.16 ? 'Tight' : (sp >= 0.34 ? 'Wide' : 'Normal');
    };
    textWeightSlider.addEventListener('input', syncTextLabels);
    textSpacingSlider.addEventListener('input', syncTextLabels);
    const closeTextModal = () => { textModal.classList.add('hidden'); this._textModalCtx = null; };
    document.getElementById('closeTextBtn').addEventListener('click', closeTextModal);
    document.getElementById('textCancelBtn').addEventListener('click', closeTextModal);
    textModal.addEventListener('click', e => { if (e.target.id === 'textModal') closeTextModal(); });
    document.getElementById('textApplyBtn').addEventListener('click', () => this._applyTextModal());
    textInput.addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); this._applyTextModal(); }
      if (e.key === 'Escape') closeTextModal();
    });

    // Direct 3D Tube Path Control-Point Edit Bar (+ Point / - Point / Done)
    document.getElementById('pathDoneBtn').addEventListener('click', () => this._exitPathEdit(false));

    // Real-Time Clay Sculpt Mode Controls
    document.querySelectorAll('#sculptBrushGroup [data-brush]').forEach(btn => {
      btn.addEventListener('click', () => {
        this.sculptBrush = btn.dataset.brush;
        document.querySelectorAll('#sculptBrushGroup [data-brush]').forEach(b => b.classList.toggle('active', b === btn));
        this._updateModeBanner();
        this._flashSculptPreviewCursor();
      });
    });
    document.getElementById('sculptSymBtn')?.addEventListener('click', e => {
      this.sculptSymmetry = !this.sculptSymmetry;
      e.currentTarget.classList.toggle('active', this.sculptSymmetry);
      this._updateModeBanner();
      this._toast(this.sculptSymmetry ? 'Mirror X Symmetry ON' : 'Symmetry OFF');
    });
    const sculptSizeSlider = document.getElementById('sculptSizeSlider');
    const sculptSizeVal = document.getElementById('sculptSizeVal');
    sculptSizeSlider?.addEventListener('input', () => {
      this.sculptRadius = clamp(parseFloat(sculptSizeSlider.value) || 0.18, 0.06, 0.52);
      if (sculptSizeVal) sculptSizeVal.textContent = `${Math.round(this.sculptRadius * 100) / 2}mm`;
      this._flashSculptPreviewCursor();
    });
    const sculptPowerSlider = document.getElementById('sculptPowerSlider');
    const sculptPowerVal = document.getElementById('sculptPowerVal');
    sculptPowerSlider?.addEventListener('input', () => {
      this.sculptStrength = clamp(parseFloat(sculptPowerSlider.value) || 0.50, 0.05, 1.0);
      if (sculptPowerVal) sculptPowerVal.textContent = `${Math.round(this.sculptStrength * 100)}%`;
    });
    document.getElementById('sculptHiResBtn')?.addEventListener('click', () => this._upgradeClayHiRes());
    document.getElementById('bakeAllBtn')?.addEventListener('click', () => this._bakeToClay(true));
    document.getElementById('newClayBallBtn')?.addEventListener('click', () => this._addClayBall());

    // Blender-Style Blocky Polygon / Sub-D Edit Mode Controls
    document.querySelectorAll('#polySelModeGroup [data-polymode], #polyRailSelGroup [data-polymode]').forEach(btn => {
      btn.addEventListener('click', () => this._setPolySelMode(btn.dataset.polymode));
    });
    document.getElementById('polyGizmoBtn')?.addEventListener('click', () => {
      const order = ['move', 'scale', 'rotate'];
      this.polyGizmoMode = order[(order.indexOf(this.polyGizmoMode) + 1) % order.length];
      this._updatePolyUi();
    });
    document.getElementById('polySubdBtn')?.addEventListener('click', () => this._cyclePolySubdiv());
    document.getElementById('polySymBtn')?.addEventListener('click', () => {
      this.polySymmetry = !this.polySymmetry;
      this._updatePolyUi();
      this._toast(this.polySymmetry ? 'Poly Mirror X Symmetry ON' : 'Poly Symmetry OFF');
    });
    document.getElementById('polyMultiBtn')?.addEventListener('click', () => {
      this.polyMultiSelect = !this.polyMultiSelect;
      this._updatePolyUi();
      this._toast(this.polyMultiSelect ? 'Multi-Select ON (tap to add/remove)' : 'Single-Select');
    });
    // Left-Thumb Blender Chord Pads (E / G / S / R): Hold + Drag anywhere on viewport, OR quick-tap to latch Modal Drag!
    document.querySelectorAll('#polyLeftRail [data-polychord]').forEach(btn => {
      const op = btn.dataset.polychord;
      btn.addEventListener('pointerdown', e => {
        if (btn.disabled) return;
        e.preventDefault();
        e.stopPropagation();
        try { btn.setPointerCapture?.(e.pointerId); } catch {}
        this.polyChordHeld = op;
        this.polyChordUsed = false;
        btn.classList.add('is-held');
      });
      const releaseChord = e => {
        e.stopPropagation();
        btn.classList.remove('is-held');
        if (this.polyChordHeld !== op) return;
        const wasUsed = this.polyChordUsed;
        this.polyChordHeld = null;
        this.polyChordUsed = false;
        if (wasUsed) {
          // Two-hand hold-chord finished: commit cleanly so user drops straight back into Orbit!
          if (this.polyModal) this._commitPolyModal(false);
        } else {
          // Quick tap (one-handed or mouse!): toggle Modal Full-Screen Drag for this op!
          if (this.polyModal && this.polyModal.op === op && !this.polyModal.applied) {
            this._cancelPolyModal();
          } else {
            this._startPolyModal(op, false);
          }
        }
      };
      btn.addEventListener('pointerup', releaseChord);
      btn.addEventListener('pointercancel', releaseChord);
    });
    // Left-Thumb '+' Multi-Select Pad: hold to multi-select with right finger, or quick-tap to toggle sticky Multi-Select!
    const railMulti = document.getElementById('polyRailMultiBtn');
    if (railMulti) {
      let multiDownTime = 0;
      railMulti.addEventListener('pointerdown', e => {
        e.preventDefault();
        e.stopPropagation();
        try { railMulti.setPointerCapture?.(e.pointerId); } catch {}
        this.polyMultiHeld = true;
        multiDownTime = performance.now();
        railMulti.classList.add('is-held');
      });
      const releaseMulti = e => {
        e.stopPropagation();
        railMulti.classList.remove('is-held');
        if (!this.polyMultiHeld) return;
        this.polyMultiHeld = false;
        if (performance.now() - multiDownTime < 260) {
          this.polyMultiSelect = !this.polyMultiSelect;
          this._updatePolyUi();
          this._toast(this.polyMultiSelect ? 'Multi-Select ON' : 'Single-Select');
        }
      };
      railMulti.addEventListener('pointerup', releaseMulti);
      railMulti.addEventListener('pointercancel', releaseMulti);
    }
    // Live Modal Operation HUD (Axis Lock + Precision Micro-Nudge + Confirm)
    document.querySelectorAll('#polyModalAxisGroup [data-paxis]').forEach(btn => {
      btn.addEventListener('click', () => {
        if (!this.polyModal) return;
        this.polyModal.axis = btn.dataset.paxis;
        this._applyPolyModalValue(this.polyModal.value);
        this._updatePolyModalHud();
      });
    });
    document.getElementById('polyNudgeMinus')?.addEventListener('click', () => this._nudgePolyModal(-1));
    document.getElementById('polyNudgePlus')?.addEventListener('click', () => this._nudgePolyModal(+1));
    document.getElementById('polyModalDoneBtn')?.addEventListener('click', () => this._commitPolyModal(false));

    document.getElementById('polyExtrudeBtn')?.addEventListener('click', () => this._startPolyModal('extrude', false));
    document.getElementById('polyInsetBtn')?.addEventListener('click', () => this._startPolyModal('inset', false));
    document.getElementById('polyBevelBtn')?.addEventListener('click', () => this._startPolyModal('bevel', false));
    document.getElementById('polyLoopBtn')?.addEventListener('click', () => this._startPolyModal('loop', false));
    document.getElementById('polySubdivBtn')?.addEventListener('click', () => this._polySubdivideAction());
    document.getElementById('polyConnectBtn')?.addEventListener('click', () => this._polyConnectAction());
    document.getElementById('polyBridgeBtn')?.addEventListener('click', () => this._polyBridgeAction());
    document.getElementById('polyMergeBtn')?.addEventListener('click', () => this._polyMergeAction());
    document.getElementById('polyDelBtn')?.addEventListener('click', () => this._polyDeleteAction(false));
    document.getElementById('polyHoleBtn')?.addEventListener('click', () => this._polyDeleteAction(true));
    document.getElementById('polyConvertBtn')?.addEventListener('click', () => this._convertSelectedToPoly());
    document.getElementById('newPolyCubeBtn')?.addEventListener('click', () => this._addPolyCube());

    // 1-Tap Sculpt Texture / Alpha Brush Popover Controls
    const alphaPop = document.getElementById('sculptAlphaPopover');
    document.getElementById('sculptAlphaBtn')?.addEventListener('click', () => {
      if (!alphaPop) return;
      const opening = alphaPop.classList.contains('hidden');
      alphaPop.classList.toggle('hidden', !opening);
      if (opening) this._renderAlphaGrid();
      this._updateSculptUi();
    });
    document.getElementById('alphaCloseBtn')?.addEventListener('click', () => {
      alphaPop?.classList.add('hidden');
      this._updateSculptUi();
    });
    const syncAlphaModeBtns = () => {
      document.getElementById('alphaModeDrag')?.classList.toggle('active', this.sculptAlphaMode === 'drag');
      document.getElementById('alphaModeStamp')?.classList.toggle('active', this.sculptAlphaMode === 'stamp');
    };
    document.getElementById('alphaModeDrag')?.addEventListener('click', () => {
      this.sculptAlphaMode = 'drag';
      syncAlphaModeBtns();
      this._updateModeBanner();
    });
    document.getElementById('alphaModeStamp')?.addEventListener('click', () => {
      this.sculptAlphaMode = 'stamp';
      syncAlphaModeBtns();
      this._updateModeBanner();
    });
    document.getElementById('alphaInvertBtn')?.addEventListener('click', e => {
      this.sculptAlphaInvert = !this.sculptAlphaInvert;
      e.currentTarget.classList.toggle('active', this.sculptAlphaInvert);
      this._toast(this.sculptAlphaInvert ? 'Texture Inverted (Indent)' : 'Texture Normal (Raise)');
    });
    const alphaFileInput = document.getElementById('alphaFileInput');
    document.getElementById('alphaUploadBtn')?.addEventListener('click', () => alphaFileInput?.click());
    alphaFileInput?.addEventListener('change', async e => {
      const file = e.target.files?.[0];
      e.target.value = '';
      if (!file) return;
      try {
        const alpha = await importAlphaFromFile(file);
        this.sculptAlphaId = alpha.id;
        if (this.sculptBrush !== 'build' && this.sculptBrush !== 'carve' && this.sculptBrush !== 'crease') {
          this.sculptBrush = 'build';
          document.querySelectorAll('#sculptBrushGroup [data-brush]').forEach(b => b.classList.toggle('active', b.dataset.brush === 'build'));
        }
        alphaPop?.classList.add('hidden');
        this._renderAlphaGrid();
        this._updateSculptUi();
        this._updateModeBanner();
        this._toast(`Added "${alpha.name}" brush`);
      } catch (err) {
        this._toast(err?.message || 'Could not load texture image');
      }
    });
    document.getElementById('pathAddPtBtn').addEventListener('click', () => {
      const s = this.shapes.find(x => x.id === this.editingPathId);
      if (!s || !s.points || s.points.length >= 16) return;
      this._pushUndo();
      const idx = clamp(this.activePathPtIdx >= 0 ? this.activePathPtIdx : 0, 0, s.points.length - 2);
      const a = s.points[idx], b = s.points[idx + 1];
      const mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5, ((a[3] ?? 0.1) + (b[3] ?? 0.1)) * 0.5];
      s.points.splice(idx + 1, 0, mid);
      s.spline = true;
      this.activePathPtIdx = idx + 1;
      this._rebuildScene(CRISP_VOXEL, false, new Set([s.id]));
      this._updatePathBar();
      this._persistCurrentProject();
      this._toast(`Added control point (${s.points.length} total)`);
    });
    document.getElementById('pathDelPtBtn').addEventListener('click', () => {
      const s = this.shapes.find(x => x.id === this.editingPathId);
      if (!s || !s.points || s.points.length <= 2 || this.activePathPtIdx < 0) return;
      this._pushUndo();
      s.points.splice(this.activePathPtIdx, 1);
      this.activePathPtIdx = Math.min(this.activePathPtIdx, s.points.length - 1);
      this._rebuildScene(CRISP_VOXEL, false, new Set([s.id]));
      this._updatePathBar();
      this._persistCurrentProject();
      this._toast(`Removed point (${s.points.length} left)`);
    });

    document.getElementById('editOpenBtn').addEventListener('click', () => {
      const drawer = document.getElementById('inspectorDrawer');
      if (drawer.classList.contains('hidden')) this._openStyleDrawer();
      else this._closePanels();
    });
    document.getElementById('closeDrawerBtn').addEventListener('click', () => this._closePanels());
    document.getElementById('tabProps').addEventListener('click', () => this._switchDrawerTab('props'));
    document.getElementById('tabShape').addEventListener('click', () => this._switchDrawerTab('shape'));
    document.getElementById('tabParts').addEventListener('click', () => this._switchDrawerTab('parts'));

    document.getElementById('dupBtn').addEventListener('click', () => this._duplicateSelected());
    document.getElementById('delBtn').addEventListener('click', () => this._deleteSelected());

    document.querySelectorAll('#propsPanel .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const list = this.getSelectedList();
        if (list.length === 0) return;
        this._pushUndo();
        const dirty = new Set();
        const isTrim = btn.dataset.op === 'intersect';
        for (const s of list) { s.op = btn.dataset.op; dirty.add(s.id); }
        this._rebuildScene(CRISP_VOXEL, isTrim, dirty);
        this._syncInspector();
        this._persistCurrentProject();
      });
    });

    document.getElementById('mirrorToggle').addEventListener('click', () => {
      const list = this.getSelectedList();
      if (list.length === 0) return;
      this._pushUndo();
      const target = !list[list.length - 1].mirrorX;
      const dirty = new Set();
      for (const s of list) { s.mirrorX = target; dirty.add(s.id); }
      this._rebuildScene(CRISP_VOXEL, false, dirty);
      this._syncInspector();
      this._persistCurrentProject();
      this._toast(target ? 'Mirror ON' : 'Mirror OFF');
    });

    document.getElementById('flatToggle').addEventListener('click', () => {
      const list = this.getSelectedList();
      if (list.length === 0) return;
      this._pushUndo();
      const target = !list[list.length - 1].flat;
      const dirty = new Set();
      for (const s of list) { s.flat = target; dirty.add(s.id); }
      this._rebuildScene(CRISP_VOXEL, false, dirty);
      this._syncInspector();
      this._persistCurrentProject();
      this._toast(target ? 'Flat faceted shading ON' : 'Smooth shading ON');
    });

    // Exact Millimeter Size Inputs (W, H, D) + Aspect Lock
    document.getElementById('dimLockBtn').addEventListener('click', e => {
      this.dimLocked = !this.dimLocked;
      e.currentTarget.classList.toggle('active', this.dimLocked);
      this._toast(this.dimLocked ? 'Size proportions locked' : 'Free axis sizing');
    });
    [
      ['dimW', 0],
      ['dimH', 1],
      ['dimD', 2]
    ].forEach(([id, axisIdx]) => {
      const input = document.getElementById(id);
      input.addEventListener('change', () => {
        const val = parseFloat(input.value);
        if (!Number.isFinite(val) || val < 1 || val > 600) {
          this._syncInspector();
          return;
        }
        this._applyExactSizeMm(axisIdx, val);
      });
    });

    const bindSlider = (id, applyFn, formatFn, valId) => {
      const el = document.getElementById(id);
      let pushed = false;
      el.addEventListener('pointerdown', () => { pushed = false; });
      el.addEventListener('input', () => {
        const list = this.getSelectedList();
        if (list.length === 0) return;
        if (!pushed) { this._pushUndo(); pushed = true; }
        const raw = parseFloat(el.value);
        const dirty = new Set();
        for (const s of list) { applyFn(s, raw); dirty.add(s.id); }
        document.getElementById(valId).textContent = formatFn(raw);
        this._rebuildScene(this._previewVoxelSize(), false, dirty);
        this._scheduleCrispRefine();
      });
    };

    const fmtMmZero = (v, zeroLbl) => v <= 0.004 ? zeroLbl : `${Math.round(v * 50 * 10) / 10} mm`;
    bindSlider('blendSlider', (s, v) => { s.blend = v; }, v => fmtMmZero(v, 'Crisp'), 'blendVal');
    bindSlider('roundSlider', (s, v) => { s.round = v; }, v => fmtMmZero(v, 'Sharp'), 'roundVal');
    bindSlider('hollowSlider', (s, v) => { s.hollow = v; }, v => fmtMmZero(v, 'Solid'), 'hollowVal');
    bindSlider('repeatSlider', (s, v) => {
      s.repeat = Math.round(v);
      const wrap = document.getElementById('repeatGapWrap');
      if (wrap) wrap.classList.toggle('hidden', s.repeat <= 1 || s.repeatMode !== 'line');
    }, v => `${Math.round(v)}×`, 'repeatVal');
    bindSlider('repeatGapSlider', (s, v) => { s.repeatGap = v; }, v => `${Math.round(v * 50)} mm`, 'repeatGapVal');
    bindSlider('taperSlider', (s, v) => { s.taper = v; }, v => `${v > 0 ? '+' : ''}${Math.round(v * 100)}%`, 'taperVal', 'styled');
    const bendSliderEl = document.getElementById('bendSlider');
    const bendViewBtn = document.getElementById('bendViewBtn');
    const bendAimLock = new Map();
    const captureBendLock = () => {
      bendAimLock.clear();
      for (const s of this.getSelectedList()) {
        bendAimLock.set(s.id, Math.abs(s.bend || 0) >= 0.5);
      }
    };
    const clearBendLock = () => { bendAimLock.clear(); };
    bendSliderEl.addEventListener('pointerdown', captureBendLock);
    bendSliderEl.addEventListener('touchstart', captureBendLock, { passive: true });
    bendSliderEl.addEventListener('change', clearBendLock);
    bendSliderEl.addEventListener('pointerup', clearBendLock);
    bendSliderEl.addEventListener('blur', clearBendLock);
    bindSlider('bendSlider', (s, v) => {
      if (!bendAimLock.has(s.id)) bendAimLock.set(s.id, Math.abs(s.bend || 0) >= 0.5);
      if (!bendAimLock.get(s.id) && Math.abs(v) > 0.4 && s.type !== 'text') {
        s.bendAngle = computeCameraBendAngle(s, this.camera.eye, this.camera.target);
        bendAimLock.set(s.id, true);
      }
      s.bend = v;
      if (bendViewBtn) {
        const hasNonText = this.getSelectedList().some(item => item.type !== 'text');
        bendViewBtn.classList.toggle('hidden', Math.abs(v) <= 0.4 || !hasNonText);
      }
    }, v => `${v > 0 ? '+' : ''}${Math.round(v)}°`, 'bendVal', 'styled');
    if (bendViewBtn) {
      bendViewBtn.addEventListener('click', e => {
        e.preventDefault();
        e.stopPropagation();
        const targets = this.getSelectedList().filter(s => s.type !== 'text' && Math.abs(s.bend || 0) > 0.4);
        if (targets.length === 0) return;
        let changed = false;
        const nextAngles = new Map();
        for (const s of targets) {
          const ang = computeCameraBendAngle(s, this.camera.eye, this.camera.target);
          nextAngles.set(s.id, ang);
          if (Math.abs((s.bendAngle || 0) - ang) > 0.5) changed = true;
        }
        if (!changed) {
          this._toast('Bend already matches this view');
          return;
        }
        this._pushUndo();
        const dirty = new Set();
        for (const s of targets) {
          s.bendAngle = nextAngles.get(s.id);
          dirty.add(s.id);
        }
        this._rebuildScene(this._previewVoxelSize(), false, dirty);
        this._scheduleCrispRefine();
        this._toast('Bend aimed to current view');
      });
    }
    bindSlider('twistSlider', (s, v) => { s.twist = v; }, v => `${v > 0 ? '+' : ''}${Math.round(v)}°`, 'twistVal', 'styled');
    bindSlider('polishSlider', (s, v) => { s.polish = v; }, v => v <= 0.01 ? 'Crisp' : `${Math.round(v * 100)}%`, 'polishVal', 'styled');
    bindSlider('shineSlider', (s, v) => { s.roughness = clamp(1 - v / 100, 0.06, 0.95); }, v => `${Math.round(v)}%`, 'shineVal', 'styled');
    bindSlider('metalSlider', (s, v) => { s.metallic = v / 100; }, v => `${Math.round(v)}%`, 'metalVal', 'styled');

    // Live Slider Peek Mode: dragging ANY slider inside the drawer ghosts the backdrop & all other
    // controls invisible so you can watch your 3D sculpture update unobstructed!
    const drawerEl = document.getElementById('inspectorDrawer');
    const beginSliderScrub = sliderInput => {
      const item = sliderInput.closest('.slider-item, .ref-slider');
      if (!item) return;
      drawerEl.querySelectorAll('.is-scrub-active').forEach(n => n.classList.remove('is-scrub-active'));
      item.classList.add('is-scrub-active');
      drawerEl.classList.add('is-scrubbing');
    };
    const endSliderScrub = () => {
      if (!drawerEl.classList.contains('is-scrubbing')) return;
      drawerEl.classList.remove('is-scrubbing');
      drawerEl.querySelectorAll('.is-scrub-active').forEach(n => n.classList.remove('is-scrub-active'));
      this._updateCoordPill();
    };
    drawerEl.querySelectorAll('input[type="range"]').forEach(inp => {
      inp.addEventListener('pointerdown', () => beginSliderScrub(inp));
      inp.addEventListener('touchstart', () => beginSliderScrub(inp), { passive: true });
      inp.addEventListener('input', () => {
        if (!drawerEl.classList.contains('is-scrubbing')) beginSliderScrub(inp);
        const item = inp.closest('.slider-item, .ref-slider');
        const labelEl = item?.querySelector('.slider-head > span, :scope > span');
        const valEl = item?.querySelector('.slider-head strong');
        if (labelEl) {
          const valTxt = valEl ? valEl.textContent : `${inp.value}%`;
          this._updateCoordPill(`${labelEl.textContent}  ${valTxt}`, true);
        }
      });
      inp.addEventListener('change', endSliderScrub);
    });
    window.addEventListener('pointerup', endSliderScrub);
    window.addEventListener('pointercancel', endSliderScrub);
    window.addEventListener('touchend', endSliderScrub, { passive: true });
    window.addEventListener('blur', endSliderScrub);

    document.getElementById('repeatModeBtn').addEventListener('click', e => {
      e.preventDefault();
      e.stopPropagation();
      const list = this.getSelectedList();
      if (list.length === 0) return;
      this._pushUndo();
      const nextMode = list[list.length - 1].repeatMode === 'line' ? 'ring' : 'line';
      const dirty = new Set();
      for (const s of list) {
        s.repeatMode = nextMode;
        if (s.repeat <= 1) s.repeat = 3; // Helpful 1-tap instant pattern preview!
        dirty.add(s.id);
      }
      this._rebuildScene(CRISP_VOXEL, false, dirty);
      this._syncInspector();
      this._persistCurrentProject();
      this._toast(nextMode === 'line' ? 'Line pattern ON (adjust spacing below)' : 'Ring pattern ON');
    });

    const swatchHost = document.getElementById('swatches');
    for (const hex of SWATCH_COLORS) {
      const b = document.createElement('button');
      b.className = 'swatch';
      b.style.background = hex;
      b.dataset.color = hex;
      b.addEventListener('click', () => this._setSelectedColor(hex));
      swatchHost.appendChild(b);
    }
    document.getElementById('customColor').addEventListener('input', e => this._setSelectedColor(e.target.value));

    document.getElementById('exportOpenBtn').addEventListener('click', () => {
      this._closePopovers();
      const st = this.mesher.stats;
      const visCount = this.shapes.filter(s => s.visible).length;
      const summaryLead = st.totalTriangles > 0
        ? `${st.totalTriangles.toLocaleString()} tris`
        : `${visCount} ${visCount === 1 ? 'part' : 'parts'} · live GPU model`;
      document.getElementById('exportSummary').textContent =
        `${summaryLead} · exports rebuild watertight & verify printability.`;
      document.getElementById('exportStatus').textContent = this.exportInProgress ? 'Preparing your download…' : '';
      this._renderCheckpoints();
      document.getElementById('exportModal').classList.remove('hidden');
    });
    document.getElementById('saveCheckpointBtn').addEventListener('click', () => this._saveCheckpoint());
    document.getElementById('closeExportBtn').addEventListener('click', () => {
      document.getElementById('exportModal').classList.add('hidden');
    });
    document.getElementById('exportModal').addEventListener('click', e => {
      if (e.target.id === 'exportModal') e.currentTarget.classList.add('hidden');
    });
    const lowPolyPanel = document.getElementById('lowPolyPanel');
    const lowPolySlider = document.getElementById('lowPolySlider');
    const lowPolyVal = document.getElementById('lowPolyTargetVal');
    const updateLowPolyLabel = () => {
      lowPolyVal.textContent = `${this.exportTargetTris.toLocaleString()} tris`;
      lowPolySlider.value = String(this.exportTargetTris);
    };
    document.querySelectorAll('.export-quality .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.exportVoxel = parseFloat(btn.dataset.expres);
        this.exportLowPoly = btn.dataset.lowpoly === '1';
        document.querySelectorAll('.export-quality .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
        lowPolyPanel.classList.toggle('hidden', !this.exportLowPoly);
        updateLowPolyLabel();
      });
    });
    lowPolySlider.addEventListener('input', () => {
      this.exportTargetTris = parseInt(lowPolySlider.value, 10) || 1200;
      updateLowPolyLabel();
    });
    document.querySelectorAll('.lp-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        this.exportTargetTris = parseInt(btn.dataset.lptarget, 10) || 1200;
        updateLowPolyLabel();
      });
    });
    document.getElementById('previewLowPolyBtn').addEventListener('click', () => this._previewLowPoly());
    document.querySelectorAll('.export-btn').forEach(btn => {
      btn.addEventListener('click', () => this._runExport(btn.dataset.fmt));
    });

    document.getElementById('saveProjBtn').addEventListener('click', () => this._saveProjectFile());
    document.getElementById('loadProjBtn').addEventListener('click', () => {
      document.getElementById('loadProjInput').click();
    });
    document.getElementById('resetProjBtn').addEventListener('click', () => this.resetCurrentProject());
    document.getElementById('loadProjInput').addEventListener('change', e => {
      const file = e.target.files?.[0];
      if (file) this._loadProjectFile(file);
      e.target.value = '';
    });

    // Fast desktop / iPad keyboard shortcuts (automatically ignored while typing or in dialogs!)
    window.addEventListener('keydown', e => {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (document.getElementById('outlineDialog')?.open) return;

      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === 'z') {
        e.preventDefault();
        if (e.shiftKey) this.redo(); else this.undo();
        return;
      }
      if (mod && k === 'y') { e.preventDefault(); this.redo(); return; }
      if (e.shiftKey && k === 'd') { e.preventDefault(); this._duplicateSelected(); return; }
      if (mod && k === 'r' && this.tool === 'poly') { e.preventDefault(); this._startPolyModal('loop', false); return; }
      if (mod) return;

      if (k === 'tab') {
        e.preventDefault();
        this.setTool(this.tool === 'poly' ? 'orbit' : 'poly');
        return;
      }

      if (this.tool === 'poly') {
        if (this.polyModal) {
          if (k === 'enter' || k === ' ') { e.preventDefault(); this._commitPolyModal(false); return; }
          if (k === 'escape') { e.preventDefault(); this._cancelPolyModal(); return; }
          if ((k === 'x' || k === 'y' || k === 'z') && ['extrude', 'move', 'scale', 'rotate'].includes(this.polyModal.op)) {
            e.preventDefault();
            this.polyModal.axis = this.polyModal.axis === k ? 'free' : k;
            this._applyPolyModalValue(this.polyModal.value);
            this._updatePolyModalHud();
            return;
          }
          if (k === '-' || k === '_') { e.preventDefault(); this._nudgePolyModal(-1); return; }
          if (k === '=' || k === '+') { e.preventDefault(); this._nudgePolyModal(+1); return; }
        }
        if (k === '1') { this._setPolySelMode('vert'); return; }
        if (k === '2') { this._setPolySelMode('edge'); return; }
        if (k === '3') { this._setPolySelMode('face'); return; }
        if (k === 'e') { e.preventDefault(); this._startPolyModal('extrude', false); return; }
        if (k === 'g') { e.preventDefault(); this._startPolyModal('move', false); return; }
        if (k === 's') { e.preventDefault(); this._startPolyModal('scale', false); return; }
        if (k === 'r') { e.preventDefault(); this._startPolyModal('rotate', false); return; }
        if (k === 'i') { e.preventDefault(); this._startPolyModal('inset', false); return; }
        if (k === 'b') { e.preventDefault(); this._startPolyModal('bevel', false); return; }
        if (k === 'k') { e.preventDefault(); this._startPolyModal('loop', false); return; }
        if (k === 'w') { e.preventDefault(); this._polySubdivideAction(); return; }
        if (k === 'f' || k === 'j') { e.preventDefault(); this._polyConnectAction(); return; }
        if (k === 'm') { e.preventDefault(); this._polyMergeAction(); return; }
        if ((k === 'x' || k === 'delete' || k === 'backspace') && this.polySel.size > 0) {
          e.preventDefault();
          this._polyDeleteAction(e.shiftKey);
          return;
        }
      }

      if (k === 'escape') {
        if (this.editingPathId) { this._exitPathEdit(false); return; }
        this._closePanels();
        this._closePopovers();
        document.getElementById('exportModal').classList.add('hidden');
        document.getElementById('textModal').classList.add('hidden');
        if (this.tool !== 'orbit') this.setTool('orbit');
      } else if (k === 'delete' || k === 'backspace') {
        e.preventDefault();
        this._deleteSelected();
      } else if (k === '1') this.setTool('orbit');
      else if (k === '2') this.setTool('select');
      else if (k === '3' || k === 'g') this.setTool('move');
      else if (k === '4' || k === 's') this.setTool('scale');
      else if (k === '5' || k === 'r') this.setTool('rotate');
      else if (k === '6') this.setTool('tube');
      else if (k === '7') this.setTool('poly');
      else if (k === '8') this.setTool('sculpt');
      else if (this.tool === 'sculpt' && (k === '[' || k === ']')) {
        sculptSizeSlider.value = (this.sculptRadius + (k === ']' ? 0.03 : -0.03)).toFixed(2);
        sculptSizeSlider.dispatchEvent(new Event('input', { bubbles: true }));
      }
      else if (k === 'a') {
        document.getElementById('addOpenBtn').click();
      } else if (k === 'f') {
        this._frameCamera(this.selectedIds.size > 0);
        this._toast('Centered view');
      } else if (k === 'x' || k === 'y' || k === 'z') {
        if (this.tool === 'move' || this.tool === 'scale' || this.tool === 'rotate') {
          this.axis = this.axis === k ? 'free' : k;
          document.querySelectorAll('#axisGroup .ctx-btn').forEach(b => b.classList.toggle('active', b.dataset.axis === this.axis));
        }
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === 'PageUp' || e.key === 'PageDown') {
        // Effortless single-axis camera glide on keyboard: Arrows = X/Z floor, Shift+Up/Down or PgUp/PgDn = Y height!
        e.preventDefault();
        this.camAnim = null;
        const step = Math.max(0.08, this.camera.dist * 0.06);
        const b = this._cameraBasis();
        if (e.key === 'PageUp' || (e.shiftKey && e.key === 'ArrowUp')) {
          this.camera.target[1] += step;
        } else if (e.key === 'PageDown' || (e.shiftKey && e.key === 'ArrowDown')) {
          this.camera.target[1] -= step;
        } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          const s = e.key === 'ArrowRight' ? 1 : -1;
          this.camera.target[0] += b.right[0] * step * s;
          this.camera.target[2] += b.right[2] * step * s;
        } else {
          const s = e.key === 'ArrowUp' ? 1 : -1;
          let fx = b.forward[0], fz = b.forward[2];
          let fl = Math.hypot(fx, fz);
          if (fl < 0.05) { fx = b.up[0]; fz = b.up[2]; fl = Math.hypot(fx, fz) || 1; }
          this.camera.target[0] += (fx / fl) * step * s;
          this.camera.target[2] += (fz / fl) * step * s;
        }
        this._updateCameraEye();
      }
    });
  }

  _openStyleDrawer(tab = null) {
    this._closePanels();
    document.getElementById('inspectorDrawer').classList.remove('hidden');
    document.getElementById('editOpenBtn').classList.add('active');
    document.getElementById('sceneStyleBtn')?.classList.add('active');
    if (tab) this._switchDrawerTab(tab);
    this._syncInspector();
    this._updateFabPosition();
  }

  _switchDrawerTab(tab) {
    document.getElementById('tabProps').classList.toggle('active', tab === 'props');
    document.getElementById('tabShape').classList.toggle('active', tab === 'shape');
    document.getElementById('tabParts').classList.toggle('active', tab === 'parts');
    document.getElementById('propsPanel').classList.toggle('hidden', tab !== 'props');
    document.getElementById('shapePanel').classList.toggle('hidden', tab !== 'shape');
    document.getElementById('partsPanel').classList.toggle('hidden', tab !== 'parts');
  }

  _openTextModal(shape = null, defaultOp = 'add') {
    const modal = document.getElementById('textModal');
    const title = document.getElementById('textModalTitle');
    const input = document.getElementById('textStringInput');
    const wSl = document.getElementById('textWeightSlider');
    const sSl = document.getElementById('textSpacingSlider');
    this._textModalCtx = { shape, op: shape ? shape.op : defaultOp };
    title.textContent = shape ? 'Edit 3D Text' : (defaultOp === 'cut' ? 'Engrave 3D Text (Carve)' : 'Add 3D Text');
    input.value = shape ? (shape.text || 'LOAM') : 'LOAM';
    wSl.value = String(shape?.textWeight ?? 0.11);
    sSl.value = String(shape?.textSpacing ?? 0.22);
    wSl.dispatchEvent(new Event('input'));
    modal.classList.remove('hidden');
    setTimeout(() => { input.focus(); input.select(); }, 30);
  }

  _applyTextModal() {
    const ctx = this._textModalCtx;
    if (!ctx) return;
    const raw = document.getElementById('textStringInput').value;
    const text = sanitizeTextString(raw);
    const weight = parseFloat(document.getElementById('textWeightSlider').value) || 0.11;
    const spacing = parseFloat(document.getElementById('textSpacingSlider').value) || 0.22;
    const aspect = measureTextAspect(text, spacing);

    this._pushUndo();
    let shape = ctx.shape;
    if (shape) {
      const oldSx = Math.max(0.05, shape.scale[0]);
      shape.text = text;
      shape.textWeight = weight;
      shape.textSpacing = spacing;
      shape.name = `Text "${text.slice(0, 12)}"`;
      // Preserve current letter height (scale[1]) & depth (scale[2]), auto-adjust width proportionally!
      const newSx = clamp(shape.scale[1] * aspect, 0.08, 3.0);
      shape.scale[0] = newSx;
      // Preserve exact curve radius when editing already-bent text so it keeps hugging a mug wall!
      if (Math.abs(shape.bend || 0) > 2) {
        shape.bend = clamp(Math.round((shape.bend * (newSx / oldSx)) / 5) * 5, -180, 180);
      }
    } else {
      const sel = this.getPrimarySelected();
      const support = sel?.visible && sel.op === 'add' ? sel : null;
      const sy = 0.14;
      const sx = clamp(sy * aspect, 0.14, 1.4);
      const sz = ctx.op === 'cut' ? 0.065 : 0.052;
      let pos = [0, 0.55, 0];
      let bend = 0;
      if (support) {
        const cs = compileShape(support);
        const pad = Math.max(0.04, support.blend * 1.15 + 0.06);
        const frontZ = cs.maxZ - pad;
        pos = [support.pos[0], support.pos[1], ctx.op === 'cut' ? frontZ - 0.01 : frontZ + sz * 0.35];
        // Helpful auto-curve when placing text onto a Cylinder or Spin mug!
        if (support.type === 'cylinder' || support.type === 'lathe') {
          const r = Math.max(0.18, (support.scale[0] + support.scale[2]) * 0.5);
          bend = Math.round(clamp((2 * sx / r) * (180 / Math.PI), 15, 130) / 5) * 5;
        }
      }
      shape = createShape({
        name: ctx.op === 'cut' ? `Engrave "${text.slice(0, 10)}"` : `Text "${text.slice(0, 12)}"`,
        type: 'text',
        op: ctx.op,
        text,
        textWeight: weight,
        textSpacing: spacing,
        pos,
        scale: [sx, sy, sz],
        bend,
        round: 0.016,
        blend: 0.020,
        color: ctx.op === 'cut' ? '#C94C4C' : '#F0DEC8',
        roughness: 0.34,
        metallic: 0.06
      }, this._existingIdSet());
      this.shapes.push(shape);
      this.setTool('move');
    }

    document.getElementById('textModal').classList.add('hidden');
    this._textModalCtx = null;
    this.setSingleSelection(shape.id);
    this._rebuildScene(CRISP_VOXEL, false, new Set([shape.id]));
    this._syncInspector();
    this._persistCurrentProject();
    this._toast(ctx.shape ? `Updated text "${text}"` : (shape.bend > 0 ? `Added curved "${text}"` : `Added 3D "${text}"`));
  }

  _syncAddSheetTab() {
    const isLib = this.addTab === 'library';
    document.querySelectorAll('#addTabGroup .seg-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.addtab === this.addTab);
    });
    document.getElementById('addOpGroup').classList.toggle('hidden', isLib);
    document.getElementById('saveToLibBtn').classList.toggle('hidden', !isLib);
    document.getElementById('addGrid').classList.toggle('hidden', isLib);
    document.getElementById('libraryGrid').classList.toggle('hidden', !isLib);
    if (isLib) this._renderLibrary();
  }

  _renderLibrary() {
    const host = document.getElementById('libraryGrid');
    host.innerHTML = '';
    const all = [...this.customLibrary, ...BUILTIN_LIBRARY];
    for (const item of all) {
      const card = document.createElement('div');
      card.className = 'lib-card';
      card.setAttribute('role', 'button');
      card.tabIndex = 0;
      card.innerHTML = `<strong></strong><span></span>`;
      card.children[0].textContent = item.name;
      card.children[1].textContent = item.builtin ? item.tag : `Saved · ${item.tag}`;
      if (!item.builtin) {
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'lib-del';
        del.title = 'Delete from Library';
        del.textContent = '✕';
        del.addEventListener('click', e => {
          e.stopPropagation();
          this.customLibrary = this.customLibrary.filter(x => x.id !== item.id);
          saveCustomLibrary(this.customLibrary);
          this._renderLibrary();
          this._toast(`Removed "${item.name}"`);
        });
        card.appendChild(del);
      }
      card.addEventListener('click', () => this._insertLibraryItem(item));
      host.appendChild(card);
    }
  }

  _insertLibraryItem(item) {
    this._closePanels();
    this._pushUndo();
    const sel = this.getPrimarySelected();
    const anchor = sel ? [sel.pos[0], sel.pos[1], sel.pos[2]] : [0, 0.5, 0];
    const added = instantiateLibraryItem(item, anchor, this._existingIdSet());
    if (added.length === 0) return;
    const dirty = new Set();
    for (const s of added) {
      this.shapes.push(s);
      dirty.add(s.id);
    }
    this.selectedIds = new Set(added.map(s => s.id));
    this.setTool('move');
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Dropped "${item.name}"`);
  }

  _syncRefUi() {
    const has = !!this._refUrl;
    document.getElementById('refOverlay').classList.toggle('hidden', !has || !this._refVisible);
    document.getElementById('refControls').classList.toggle('hidden', !has);
    const toggleBtn = document.getElementById('refToggleBtn');
    toggleBtn.classList.toggle('hidden', !has);
    toggleBtn.textContent = this._refVisible ? 'Hide' : 'Show';
    document.getElementById('refClearBtn').classList.toggle('hidden', !has);
    document.getElementById('refLayerLabel').textContent = has
      ? (this._refVisible ? 'Trace Photo (ON)' : 'Trace Photo (Hidden)')
      : 'Trace Photo';
  }

  _renderCheckpoints() {
    const host = document.getElementById('checkpointsList');
    if (!host) return;
    const cps = this.projectsStore.projects[this.currentProjectKey]?.checkpoints || [];
    host.innerHTML = '';
    if (cps.length === 0) {
      host.innerHTML = '<div class="cp-empty">Save snapshots before trying risky edits.</div>';
      return;
    }
    for (const cp of cps) {
      const row = document.createElement('div');
      row.className = 'cp-row';
      row.innerHTML = `<div class="cp-meta"><strong></strong><span></span></div><div class="cp-btns"><button type="button" class="mini-pill-btn active cp-load">Restore</button><button type="button" class="mini-pill-btn cp-del">✕</button></div>`;
      row.querySelector('strong').textContent = cp.name;
      row.querySelector('span').textContent = `${cp.shapes.length} parts · ${cp.timeLabel || ''}`;
      row.querySelector('.cp-load').addEventListener('click', () => this._restoreCheckpoint(cp.id));
      row.querySelector('.cp-del').addEventListener('click', () => {
        const entry = this.projectsStore.projects[this.currentProjectKey];
        if (!entry || !Array.isArray(entry.checkpoints)) return;
        entry.checkpoints = entry.checkpoints.filter(x => x.id !== cp.id);
        this._persistCurrentProject();
        this._renderCheckpoints();
      });
      host.appendChild(row);
    }
  }

  _saveCheckpoint() {
    this._persistCurrentProject();
    const entry = this.projectsStore.projects[this.currentProjectKey];
    if (!entry) return;
    if (!Array.isArray(entry.checkpoints)) entry.checkpoints = [];
    const num = entry.checkpoints.length + 1;
    const timeLabel = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    const cp = {
      id: `cp_${Date.now().toString(36)}`,
      name: `Version ${num}`,
      timeLabel,
      shapes: JSON.parse(JSON.stringify(this.shapes)),
      selectedIds: [...this.selectedIds]
    };
    entry.checkpoints.unshift(cp);
    entry.checkpoints = entry.checkpoints.slice(0, 10);
    this._persistCurrentProject();
    this._renderCheckpoints();
    this._toast(`Saved "${cp.name}" snapshot`);
  }

  _restoreCheckpoint(cpId) {
    const cps = this.projectsStore.projects[this.currentProjectKey]?.checkpoints || [];
    const cp = cps.find(x => x.id === cpId);
    if (!cp) return;
    this._pushUndo();
    this.shapes = ensureUniqueShapeIds(cp.shapes.map(s => createShape(s)));
    const valid = new Set(this.shapes.map(s => s.id));
    this.selectedIds = new Set((cp.selectedIds || []).filter(id => valid.has(id)));
    if (this.selectedIds.size === 0 && this.shapes[0]) this.selectedIds.add(this.shapes[0].id);
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
    document.getElementById('exportModal').classList.add('hidden');
    this._toast(`Restored "${cp.name}" (Undo to go back)`);
  }

  _openOutline(shape = null, defaultOp = 'add') {
    const isNew = !shape;
    this.outlineEditor.open(shape, ({ outline, holes, scale, center }) => {
      this._pushUndo();
      if (shape) {
        // Recenter the local coordinates without moving untouched corners or the base plane.
        const m = eulerToMat3(...shape.rot);
        const [dx, dz] = center, dy = scale[1] - shape.scale[1];
        shape.pos = shape.pos.map((v, i) => v + m[i * 3] * dx + m[i * 3 + 1] * dy + m[i * 3 + 2] * dz);
        shape.outline = outline;
        if (holes && holes.length > 0) shape.holes = holes;
        else delete shape.holes;
        shape.scale = scale;
      } else {
        const selected = this.getPrimarySelected();
        const support = selected?.visible && selected.op === 'add' ? selected : null;
        const baseY = support ? (defaultOp === 'cut' ? support.pos[1] - scale[1] : compileShape(support).topY) : 0;
        shape = createShape({
          name: defaultOp === 'cut' ? 'Carve Outline' : (holes?.length ? 'Outline Frame' : 'Outline'),
          type: 'outline',
          op: defaultOp,
          outline,
          ...(holes?.length ? { holes } : {}),
          scale,
          round: 0,
          blend: 0,
          pos: [support?.pos[0] ?? 0, baseY + scale[1], support?.pos[2] ?? 0],
          color: selected?.color,
          metallic: selected?.metallic,
          roughness: selected?.roughness
        }, this._existingIdSet());
        this.shapes.push(shape);
        this.setTool('move');
      }
      this.setSingleSelection(shape.id);
      this._rebuildScene(CRISP_VOXEL, shape.op === 'intersect', new Set([shape.id]));
      this._persistCurrentProject();
      this._toast(defaultOp === 'cut' && isNew ? 'Carve outline applied' : 'Outline applied');
    }, 'outline');
  }

  _openLathe(shape = null, defaultOp = 'add') {
    this.outlineEditor.open(shape, ({ profile, sides, latheClosed, scale, centerY }) => {
      this._pushUndo();
      if (shape) {
        const m = eulerToMat3(...shape.rot);
        const dy = (centerY || 0);
        shape.pos = shape.pos.map((v, i) => v + m[i * 3 + 1] * dy);
        shape.profile = profile;
        shape.sides = sides;
        shape.latheClosed = latheClosed;
        shape.scale = scale;
      } else {
        const selected = this.getPrimarySelected();
        const support = selected?.visible && selected.op === 'add' ? selected : null;
        const baseY = support ? (defaultOp === 'cut' ? support.pos[1] - scale[1] : compileShape(support).topY) : 0;
        shape = createShape({
          name: defaultOp === 'cut' ? 'Carve Spin' : (sides >= 3 ? `Spin ${sides}-Side` : 'Spin Form'),
          type: 'lathe',
          op: defaultOp,
          profile,
          sides,
          latheClosed,
          scale,
          round: 0,
          blend: 0,
          flat: sides >= 3 && sides <= 12,
          pos: [support?.pos[0] ?? 0, baseY + scale[1], support?.pos[2] ?? 0],
          color: selected?.color || '#D87344',
          metallic: selected?.metallic ?? 0.06,
          roughness: selected?.roughness ?? 0.38
        }, this._existingIdSet());
        this.shapes.push(shape);
        this.setTool('move');
      }
      this.setSingleSelection(shape.id);
      this._rebuildScene(CRISP_VOXEL, shape.op === 'intersect', new Set([shape.id]));
      this._persistCurrentProject();
      this._toast(sides >= 3 ? `Spun ${sides}-sided form` : 'Spun 3D form');
    }, 'lathe');
  }

  _shapeBaseSpanUnits(s) {
    if (s.type === 'mesh' && s.mesh) {
      const b = computePolyBounds(s.mesh);
      return [Math.max(0.06, b.size[0]), Math.max(0.06, b.size[1]), Math.max(0.06, b.size[2])];
    }
    if (s.type === 'clay' && s.clay?.half) {
      const vol = getClayVolume(s.clay.id);
      if (vol?.actualSpan) {
        return [vol.actualSpan[0], vol.actualSpan[1], vol.actualSpan[2]];
      }
      return [s.clay.half[0] * 2, s.clay.half[1] * 2, s.clay.half[2] * 2];
    }
    if (s.type === 'tube' && s.points && s.points.length >= 2) {
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (const p of s.points) {
        const r = p[3] || 0.1;
        if (p[0] - r < minX) minX = p[0] - r; if (p[0] + r > maxX) maxX = p[0] + r;
        if (p[1] - r < minY) minY = p[1] - r; if (p[1] + r > maxY) maxY = p[1] + r;
        if (p[2] - r < minZ) minZ = p[2] - r; if (p[2] + r > maxZ) maxZ = p[2] + r;
      }
      return [Math.max(0.08, maxX - minX), Math.max(0.08, maxY - minY), Math.max(0.08, maxZ - minZ)];
    }
    return [2, 2, 2]; // Half-extent primitives span 2 * scale in studio units (1 unit = 50mm -> scale * 100mm)
  }

  _shapeDimsMm(s) {
    const base = this._shapeBaseSpanUnits(s);
    const sx = s.scale[0], sy = s.scale[1], sz = s.scale[2];
    if (s.type === 'cylinder' || s.type === 'lathe' || s.type === 'capsule') {
      const r = (sx + sz) * 0.5;
      return [r * base[0] * 50, sy * base[1] * 50, r * base[2] * 50];
    }
    return [sx * base[0] * 50, sy * base[1] * 50, sz * base[2] * 50];
  }

  _applyExactSizeMm(axisIdx, newMm) {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    const dirty = new Set();
    for (const s of list) {
      const curMm = this._shapeDimsMm(s);
      const base = this._shapeBaseSpanUnits(s);
      const oldAxisMm = Math.max(1, curMm[axisIdx]);
      const ratio = newMm / oldAxisMm;
      const radialSym = s.type === 'cylinder' || s.type === 'lathe' || s.type === 'capsule';

      if (this.dimLocked) {
        for (let k = 0; k < 3; k++) {
          s.scale[k] = clamp(s.scale[k] * ratio, 0.02, 5.0);
        }
      } else {
        const targetScale = clamp(newMm / (base[axisIdx] * 50), 0.02, 5.0);
        if (radialSym && (axisIdx === 0 || axisIdx === 2)) {
          s.scale[0] = targetScale;
          s.scale[2] = targetScale;
        } else {
          s.scale[axisIdx] = targetScale;
        }
      }
      dirty.add(s.id);
    }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._persistCurrentProject();
  }

  _addPrimitive(type, op) {
    this._pushUndo();
    const existingIds = this._existingIdSet();
    const sel = this.getPrimarySelected();
    const selIsSolid = !!(sel && sel.visible && sel.op === 'add');

    // Smart concentric placement: carving onto a selected solid drops DEAD-CENTER in X & Z!
    let basePos;
    if (sel) {
      if (op === 'cut' && selIsSolid) {
        basePos = [sel.pos[0], sel.pos[1] + 0.12, sel.pos[2]];
      } else {
        basePos = [sel.pos[0], sel.pos[1] + 0.16, sel.pos[2]];
      }
    } else {
      basePos = [0, 0.55, 0];
    }

    let realType = type;
    let hollow = 0;
    let name = 'Shape';
    let scale = [0.38, 0.38, 0.38];

    if (type === 'hollowcup') {
      realType = 'cylinder';
      hollow = 0.04; // exact 2.0 mm wall thickness!
      name = 'Hollow Shell';
      scale = [0.42, 0.44, 0.42];
    } else {
      const names = { sphere: 'Ball', roundbox: 'Block', cylinder: 'Cylinder', capsule: 'Pill', torus: 'Ring', cone: 'Cone' };
      name = `${op === 'cut' ? 'Carve ' : ''}${names[type] || 'Form'}`;
      if (type === 'torus') scale = [0.42, 0.42, 0.42];
      else if (type === 'capsule') scale = [0.18, 0.55, 0.18];
      else if (op === 'cut' && type === 'cylinder' && selIsSolid) {
        // Fit concentric mug/vessel cavity cleanly inside the selected solid with smooth rim clearance!
        const innerR = clamp(Math.min(sel.scale[0], sel.scale[2]) * 0.74, 0.08, 0.65);
        scale = [innerR, Math.max(0.24, sel.scale[1] * 1.02), innerR];
      } else if (op === 'cut') {
        scale = [0.24, 0.24, 0.24];
      }
    }

    const shape = createShape({
      name,
      type: realType,
      op,
      pos: basePos,
      scale,
      round: realType === 'torus' ? 0.12 : (op === 'cut' ? 0.025 : 0.06),
      blend: op === 'cut' ? 0.025 : 0.06,
      hollow,
      color: sel ? sel.color : '#D87344',
      roughness: sel ? sel.roughness : 0.45,
      metallic: sel ? sel.metallic : 0.05
    }, existingIds);

    this.shapes.push(shape);
    this.setSingleSelection(shape.id);
    this._rebuildScene(CRISP_VOXEL, false, new Set([shape.id]));
    this.setTool('move');
    this._persistCurrentProject();
    this._toast(`Added ${shape.name}`);
  }

  _duplicateSelected() {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    const existingIds = this._existingIdSet();
    const newIds = new Set();
    for (const sel of list) {
      const clonedData = JSON.parse(JSON.stringify(sel));
      if (sel.type === 'clay' && sel.clay?.id) {
        const srcVol = getClayVolume(sel.clay.id);
        if (srcVol) {
          const dupVol = srcVol.clone();
          registerClayVolume(dupVol);
          saveClayToIDB(dupVol);
          clonedData.clay = { id: dupVol.id, res: dupVol.res, half: [...dupVol.half] };
        }
      }
      const copy = createShape({
        ...clonedData,
        id: undefined,
        name: `${sel.name} Copy`,
        pos: [sel.pos[0] + 0.22, sel.pos[1], sel.pos[2]]
      }, existingIds);
      existingIds.add(copy.id);
      this.shapes.push(copy);
      newIds.add(copy.id);
    }
    this.selectedIds = newIds;
    this._rebuildScene(CRISP_VOXEL, false, newIds);
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Copied ${newIds.size} part${newIds.size > 1 ? 's' : ''}`);
  }

  _deleteSelected() {
    if (this.selectedIds.size === 0) return;
    this._pushUndo();
    const beforeLen = this.shapes.length;
    this.shapes = this.shapes.filter(s => !this.selectedIds.has(s.id));
    const removedCount = beforeLen - this.shapes.length;
    this.selectedIds = new Set(this.shapes.length > 0 ? [this.shapes[this.shapes.length - 1].id] : []);
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Deleted ${removedCount} part${removedCount === 1 ? '' : 's'}`);
  }

  _toggleSelectedCarve() {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    const targetOp = list[list.length - 1].op === 'cut' ? 'add' : 'cut';
    const dirty = new Set();
    for (const s of list) { s.op = targetOp; dirty.add(s.id); }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(targetOp === 'cut' ? 'Switched to Carve (hole)' : 'Switched to Solid');
  }

  _resetSelectedRotation() {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    const dirty = new Set();
    for (const s of list) { s.rot = [0, 0, 0]; dirty.add(s.id); }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._persistCurrentProject();
    this._toast('Reset rotation to 0°');
  }

  _moveShapeOrder(id, delta) {
    const idx = this.shapes.findIndex(s => s.id === id);
    const nextIdx = idx + delta;
    if (idx < 0 || nextIdx < 0 || nextIdx >= this.shapes.length) return;
    this._pushUndo();
    const [item] = this.shapes.splice(idx, 1);
    this.shapes.splice(nextIdx, 0, item);
    this._rebuildScene(CRISP_VOXEL, true);
    this._hydrateProjectClays();
    this._syncInspector();
    this._persistCurrentProject();
  }

  _renameShape(shape) {
    const next = window.prompt('Rename part:', shape.name);
    if (next == null) return;
    const trimmed = next.trim();
    if (!trimmed || trimmed === shape.name) return;
    this._pushUndo();
    shape.name = trimmed.slice(0, 32);
    this._syncInspector();
    this._updateModeBanner();
    this._persistCurrentProject();
  }

  _dropSelectedToFloor() {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    let lowestY = Infinity;
    for (const s of list) {
      // Exact rotated bottom Y from compiled bounds minus SDF brick padding
      const cs = compileShape(s);
      const pad = Math.max(0.04, s.blend * 1.15 + 0.06);
      const exactMinY = cs.minY + pad;
      lowestY = Math.min(lowestY, exactMinY);
    }
    const shift = -lowestY;
    const dirty = new Set();
    for (const s of list) {
      s.pos[1] += shift;
      dirty.add(s.id);
    }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._updateCoordPill();
    this._persistCurrentProject();
    this._toast('Dropped flush onto floor (Y = 0)');
  }

  _setSelectedColor(hex) {
    const list = this.getSelectedList();
    if (list.length === 0) return;
    this._pushUndo();
    const dirty = new Set();
    for (const s of list) { s.color = hex; dirty.add(s.id); }
    this._rebuildScene(CRISP_VOXEL, false, dirty);
    this._syncInspector();
    this._persistCurrentProject();
  }

  _syncInspector() {
    const sel = this.getPrimarySelected();
    const editBtn = document.getElementById('editOutlineBtn');
    const isEditable = (sel?.type === 'outline' || sel?.type === 'lathe' || sel?.type === 'text' || sel?.type === 'tube') && this.selectedIds.size === 1;
    editBtn.classList.toggle('hidden', !isEditable);
    if (isEditable) {
      editBtn.textContent = sel.type === 'lathe'
        ? 'Edit spin profile'
        : (sel.type === 'text' ? 'Edit 3D text' : (sel.type === 'tube' ? 'Edit 3D curve points' : 'Edit outline'));
    }
    document.getElementById('partsCount').textContent = String(this.shapes.length);
    document.getElementById('propsEmpty').classList.toggle('hidden', !!sel);
    document.getElementById('propsContent').classList.toggle('hidden', !sel);
    document.getElementById('shapeEmpty').classList.toggle('hidden', !!sel);
    document.getElementById('shapeContent').classList.toggle('hidden', !sel);
    this._updateFabPosition();

    if (sel) {
      document.querySelectorAll('#propsPanel .seg-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.op === sel.op);
      });
      document.getElementById('mirrorToggle').classList.toggle('active', !!sel.mirrorX);
      document.getElementById('flatToggle').classList.toggle('active', !!sel.flat);

      const dims = this._shapeDimsMm(sel);
      const dimIds = ['dimW', 'dimH', 'dimD'];
      for (let i = 0; i < 3; i++) {
        const inp = document.getElementById(dimIds[i]);
        if (document.activeElement !== inp) {
          inp.value = String(Math.round(dims[i] * 10) / 10);
        }
      }

      const fmtMmZero = (v, zeroLbl) => v <= 0.004 ? zeroLbl : `${Math.round(v * 50 * 10) / 10} mm`;
      document.getElementById('blendSlider').value = sel.blend;
      document.getElementById('blendVal').textContent = fmtMmZero(sel.blend, 'Crisp');
      document.getElementById('roundSlider').value = sel.round;
      document.getElementById('roundVal').textContent = fmtMmZero(sel.round, 'Sharp');

      const hVal = sel.hollow || 0;
      document.getElementById('hollowSlider').value = hVal;
      document.getElementById('hollowVal').textContent = fmtMmZero(hVal, 'Solid');

      const rep = sel.repeat || 1;
      const repMode = sel.repeatMode === 'line' ? 'line' : 'ring';
      document.getElementById('repeatSlider').value = rep;
      document.getElementById('repeatVal').textContent = `${rep}×`;
      const repBtn = document.getElementById('repeatModeBtn');
      repBtn.textContent = repMode === 'line' ? 'Line' : 'Ring';
      repBtn.classList.toggle('active', repMode === 'line');
      const gap = sel.repeatGap ?? 0.36;
      document.getElementById('repeatGapSlider').value = gap;
      document.getElementById('repeatGapVal').textContent = `${Math.round(gap * 50)} mm`;
      document.getElementById('repeatGapWrap').classList.toggle('hidden', rep <= 1 || repMode !== 'line');

      const tap = sel.taper || 0;
      document.getElementById('taperSlider').value = tap;
      document.getElementById('taperVal').textContent = `${tap > 0 ? '+' : ''}${Math.round(tap * 100)}%`;

      const bnd = sel.bend || 0;
      document.getElementById('bendSlider').value = bnd;
      document.getElementById('bendVal').textContent = `${bnd > 0 ? '+' : ''}${Math.round(bnd)}°`;
      const bendViewBtnEl = document.getElementById('bendViewBtn');
      if (bendViewBtnEl) bendViewBtnEl.classList.toggle('hidden', Math.abs(bnd) <= 0.4 || sel.type === 'text');

      const tw = sel.twist || 0;
      document.getElementById('twistSlider').value = tw;
      document.getElementById('twistVal').textContent = `${tw > 0 ? '+' : ''}${Math.round(tw)}°`;

      const pol = sel.polish || 0;
      document.getElementById('polishSlider').value = pol;
      document.getElementById('polishVal').textContent = pol <= 0.01 ? 'Crisp' : `${Math.round(pol * 100)}%`;

      const shine = Math.round((1 - sel.roughness) * 100);
      document.getElementById('shineSlider').value = shine;
      document.getElementById('shineVal').textContent = `${shine}%`;

      const metal = Math.round(sel.metallic * 100);
      document.getElementById('metalSlider').value = metal;
      document.getElementById('metalVal').textContent = `${metal}%`;

      document.getElementById('customColor').value = sel.color;
      document.querySelectorAll('.swatch').forEach(sw => {
        sw.classList.toggle('active', sw.dataset.color.toLowerCase() === sel.color.toLowerCase());
      });
      document.querySelectorAll('#inspectorDrawer input[type="range"]').forEach(el => this._syncRangeFill(el));
    }

    const listEl = document.getElementById('partsList');
    listEl.innerHTML = '';
    for (let i = this.shapes.length - 1; i >= 0; i--) {
      const s = this.shapes[i];
      const isSel = this.selectedIds.has(s.id);
      const row = document.createElement('div');
      row.className = 'part-item' + (isSel ? ' selected' : '');
      row.innerHTML = `
        <span class="part-dot"></span>
        <span class="part-name"></span>
        <span class="part-meta"></span>
        <span class="part-actions">
          <button class="part-mini part-up" title="Move later (cuts earlier parts)" aria-label="Move part up">▲</button>
          <button class="part-mini part-down" title="Move earlier" aria-label="Move part down">▼</button>
          <button class="part-mini part-ren" title="Rename part" aria-label="Rename part">✎</button>
          <button class="part-mini part-lock" title="Lock or Unlock part" aria-label="Toggle lock"></button>
          <button class="part-eye" title="Hide or Show"></button>
        </span>
      `;
      const [dot, name, meta, actions] = row.children;
      const [upBtn, downBtn, renBtn, lockBtn, eye] = actions.children;
      dot.style.backgroundColor = s.op === 'cut' ? '#e85d56' : s.color;
      dot.style.opacity = s.visible ? '1' : '0.3';
      name.textContent = s.name;
      const typeLabel = s.type === 'lathe' ? (s.sides >= 3 ? `spin ${s.sides}` : 'spin') : s.type;
      meta.textContent = `${s.op === 'cut' ? 'CARVE' : s.op === 'intersect' ? 'TRIM' : typeLabel}${s.repeat > 1 ? ` · ${s.repeat}×` : ''}${s.mirrorX ? ' · M' : ''}${s.flat ? ' · Flat' : ''}${s.locked ? ' · Locked' : ''}`;
      upBtn.disabled = i === this.shapes.length - 1;
      downBtn.disabled = i === 0;
      lockBtn.classList.toggle('is-locked', !!s.locked);
      lockBtn.textContent = s.locked ? '🔒' : '🔓';
      eye.classList.toggle('is-hidden', !s.visible);
      eye.setAttribute('aria-label', `Toggle visibility of ${s.name}`);
      eye.textContent = s.visible ? '◉' : '○';
      row.addEventListener('click', e => {
        if (e.target.closest('.part-eye')) {
          this._pushUndo();
          s.visible = !s.visible;
          this._rebuildScene(CRISP_VOXEL, true);
          this._syncInspector();
          this._persistCurrentProject();
          return;
        }
        if (e.target.closest('.part-lock')) {
          s.locked = !s.locked;
          this._syncInspector();
          this._persistCurrentProject();
          this._toast(s.locked ? `Locked "${s.name}" (won't bump in 3D)` : `Unlocked "${s.name}"`);
          return;
        }
        if (e.target.closest('.part-up')) { this._moveShapeOrder(s.id, +1); return; }
        if (e.target.closest('.part-down')) { this._moveShapeOrder(s.id, -1); return; }
        if (e.target.closest('.part-ren')) { this._renameShape(s); return; }
        if (this.selectAdditive || e.shiftKey) {
          if (this.selectedIds.has(s.id)) this.selectedIds.delete(s.id);
          else this.selectedIds.add(s.id);
          this._syncInspector();
          this._updateModeBanner();
        } else {
          this.setSingleSelection(s.id);
        }
      });
      listEl.appendChild(row);
    }
  }

  // ---------- Viewport Touch & Pointer Interaction ----------
  _bindViewport() {
    const c = this.canvas;
    const marquee = document.getElementById('marqueeBox');
    c.addEventListener('contextmenu', e => e.preventDefault());

    c.addEventListener('pointerdown', e => {
      this.camAnim = null;
      this._closePopovers();
      this._hideRailWhisper();
      document.getElementById('coordPopover')?.classList.add('hidden');
      const alphaPop = document.getElementById('sculptAlphaPopover');
      if (alphaPop && !alphaPop.classList.contains('hidden')) {
        alphaPop.classList.add('hidden');
        this._updateSculptUi();
      }
      try { c.setPointerCapture(e.pointerId); } catch {}
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY });

      if (this.pointers.size >= 2) {
        this.activeGuides = [];
        // Lock the entire multi-touch pinch as a pure camera gesture so selection is ALWAYS preserved!
        // If finger 1 briefly triggered a marquee, sculpt dab, or drag before finger 2 landed, cleanly revert it first!
        if (!this.pinchActive && this.gesture) {
          if (this.gesture.kind === 'sculpt') {
            this._cancelSculptStroke();
          } else if (this.gesture.kind === 'marquee' && this.gesture.startSelectedIds) {
            this.selectedIds = new Set(this.gesture.startSelectedIds);
            this._syncInspector();
            this._updateModeBanner();
          } else if (this.gesture.pushedUndo && this.undoStack.length > 0 && typeof this.undoStack[this.undoStack.length - 1] === 'string') {
            const state = JSON.parse(this.undoStack.pop());
            this.shapes = ensureUniqueShapeIds(state.shapes.map(s => createShape(s)));
            this.selectedIds = new Set(state.selectedIds || []);
            this._rebuildScene(CRISP_VOXEL, true);
            this._syncInspector();
            this._updateModeBanner();
            this._updateUndoButtons();
          }
        }
        this.pinchActive = true;
        marquee.classList.add('hidden');
        const pts = [...this.pointers.values()];
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;
        const surfHit = this._raycastVisibleSurface(midX, midY);
        const cp = Math.cos(this.camera.pitch);
        const camDir = [cp * Math.sin(this.camera.yaw), Math.sin(this.camera.pitch), cp * Math.cos(this.camera.yaw)];
        this.gesture = {
          kind: 'pinch',
          moved: true,
          dist: Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y),
          midX,
          midY,
          startCamDist: this.camera.dist,
          startTarget: [...this.camera.target],
          focusHit: surfHit ? surfHit.hit : null,
          camDir,
          basis: this._cameraBasis(),
          panLock: 'none'
        };
        this.activeTubePts = null;
        this.lockedDrawPlane = null;
        return;
      }

      if (this.pointers.size === 1) {
        this.pinchActive = false;

        // Desktop power workflow: Right-drag (or Alt+drag) orbits from ANY tool; Middle-drag / Shift+Right pans!
        if (e.button === 1 || (e.button === 2 && e.shiftKey)) {
          this.gesture = {
            kind: 'pan',
            startX: e.clientX,
            startY: e.clientY,
            moved: true,
            startTarget: [...this.camera.target],
            basis: this._cameraBasis(),
            panLock: 'none'
          };
          return;
        }
        if (e.button === 2 || e.altKey) {
          this.gesture = {
            kind: 'orbit',
            startX: e.clientX,
            startY: e.clientY,
            moved: true,
            startYaw: this.camera.yaw,
            startPitch: this.camera.pitch,
            orbitLock: 'none'
          };
          return;
        }

        // Direct 3D Tube Path Control-Point Edit Mode: drag any gold bead in 3D, or drag empty space to orbit!
        if (this.editingPathId) {
          const pathShape = this.shapes.find(s => s.id === this.editingPathId);
          if (pathShape && pathShape.type === 'tube' && Array.isArray(pathShape.points)) {
            const worldPts = tubeControlPointsWorld(pathShape);
            const hitIdx = hitTestPathPoint(e.clientX, e.clientY, worldPts, (x, y, z) => this._worldToScreen(x, y, z));
            if (hitIdx >= 0) {
              this.activePathPtIdx = hitIdx;
              this._updatePathBar();
              const b = this._cameraBasis();
              const pt = worldPts[hitIdx];
              this.gesture = {
                kind: 'pathpt',
                shapeId: pathShape.id,
                ptIdx: hitIdx,
                startX: e.clientX,
                startY: e.clientY,
                moved: false,
                pushedUndo: false,
                plane: { origin: [pt[0], pt[1], pt[2]], normal: b.forward }
              };
              return;
            }
          }
          this.gesture = {
            kind: 'orbit',
            startX: e.clientX,
            startY: e.clientY,
            moved: false,
            startYaw: this.camera.yaw,
            startPitch: this.camera.pitch,
            orbitLock: 'none'
          };
          return;
        }

        if (this.tool === 'tube') {
          this._beginTubeStroke(e.clientX, e.clientY);
          return;
        }

        if (this.tool === 'sculpt') {
          if (this._beginSculptStroke(e.clientX, e.clientY)) return;
          // Dragging empty background in Sculpt mode orbits effortlessly (Nomad Sculpt feel!)
          this.gesture = {
            kind: 'orbit',
            startX: e.clientX,
            startY: e.clientY,
            moved: false,
            startYaw: this.camera.yaw,
            startPitch: this.camera.pitch,
            orbitLock: 'none'
          };
          return;
        }

        if (this.tool === 'poly') {
          this._beginPolyPointerDown(e);
          return;
        }

        if (this.tool === 'select') {
          this.gesture = {
            kind: 'marquee',
            startX: e.clientX,
            startY: e.clientY,
            moved: false,
            additive: this.selectAdditive || e.shiftKey,
            startSelectedIds: new Set(this.selectedIds)
          };
          return;
        }

        const selList = this.getSelectedList();
        const isTransform = (this.tool === 'move' || this.tool === 'scale' || this.tool === 'rotate') && selList.length > 0;

        let cx = 0, cy = 0, cz = 0;
        const startStates = new Map();
        for (const s of selList) {
          cx += s.pos[0]; cy += s.pos[1]; cz += s.pos[2];
          startStates.set(s.id, { pos: [...s.pos], scale: [...s.scale], rot: [...s.rot] });
        }
        if (selList.length > 0) { cx /= selList.length; cy /= selList.length; cz /= selList.length; }

        let gizmoAxis = null;
        if (selList.length > 0) {
          const w2s = (x, y, z) => this._worldToScreen(x, y, z);
          if (this.tool === 'move') gizmoAxis = hitTestMoveGizmo(e.clientX, e.clientY, [cx, cy, cz], this.camera.dist, w2s);
          else if (this.tool === 'scale') gizmoAxis = hitTestSizeGizmo(e.clientX, e.clientY, [cx, cy, cz], this.camera.dist, w2s);
          else if (this.tool === 'rotate') gizmoAxis = hitTestRotateGizmo(e.clientX, e.clientY, [cx, cy, cz], this.camera.dist, w2s);
        }

        this.gesture = {
          kind: isTransform ? this.tool : 'orbit',
          startX: e.clientX,
          startY: e.clientY,
          moved: false,
          pushedUndo: false,
          startYaw: this.camera.yaw,
          startPitch: this.camera.pitch,
          orbitLock: 'none',
          center: [cx, cy, cz],
          startStates,
          basis: this._cameraBasis(),
          gizmoAxis,
          startRay: (this.tool === 'move' && selList.length > 0) ? this._screenRay(e.clientX, e.clientY) : null,
          smartCtx: (this.tool === 'move' && selList.length > 0)
            ? prepareSmartGuideContext(selList, this.shapes)
            : null,
          snapLocks: {},
          dragSamples: []
        };
      }
    });

    c.addEventListener('pointermove', e => {
      const p = this.pointers.get(e.pointerId);
      if (!p) {
        if (this.tool === 'sculpt' && e.pointerType === 'mouse' && this.pointers.size === 0) {
          const hit = this._hitAnyVisibleClay(e.clientX, e.clientY);
          this.sculptCursor = hit ? this._buildSculptCursorFromHit(hit) : null;
        }
        return;
      }
      p.x = e.clientX;
      p.y = e.clientY;

      if (this.pointers.size >= 2 && this.gesture?.kind === 'pinch') {
        const pts = [...this.pointers.values()];
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;

        const scale = this.gesture.dist / Math.max(10, dist);
        let baseTarget = this.gesture.startTarget;
        let effStartDist = this.gesture.startCamDist;

        // Blender Auto-Depth style surface-aware zoom: when pinching IN over a surface (especially on large models!),
        // smoothly glide camera.target toward the surface point under your fingers so you can macro-zoom right up to 7mm!
        if (scale < 0.96 && this.gesture.focusHit && this.gesture.camDir) {
          const h = this.gesture.focusHit;
          const t0 = this.gesture.startTarget;
          const d = this.gesture.camDir;
          const proj = (t0[0] - h[0]) * d[0] + (t0[1] - h[1]) * d[1] + (t0[2] - h[2]) * d[2];
          // Pull target toward the surface (strongest when surface sits in front of center on big builds!)
          const pull = clamp((1 - scale) * 1.15, 0, 0.85);
          baseTarget = [
            t0[0] + (h[0] - t0[0]) * pull,
            t0[1] + (h[1] - t0[1]) * pull,
            t0[2] + (h[2] - t0[2]) * pull
          ];
          effStartDist = Math.max(0.20, this.gesture.startCamDist + proj * pull);
        }

        this.camera.dist = clamp(effStartDist * scale, 0.14, 48.0);

        const dx = midX - this.gesture.midX;
        const dy = midY - this.gesture.midY;
        const isPurePan = Math.abs(scale - 1) < 0.08;
        const prevPanLock = this.gesture.panLock;
        if (isPurePan) {
          this.gesture.panLock = updateSoftAxisLock(this.gesture.panLock, dx, dy, {
            engagePx: 10,
            ratio: 0.30,
            breakawayPx: 28
          });
        } else {
          this.gesture.panLock = 'free';
        }
        if ((prevPanLock === 'h' || prevPanLock === 'v') && this.gesture.panLock === 'free') {
          this.gesture.startTarget = [...this.camera.target];
          this.gesture.midX = midX;
          this.gesture.midY = midY;
          this._applySmartPan(0, 0, 'free', this.gesture.startTarget, this.gesture.basis);
        } else {
          this._applySmartPan(dx, dy, this.gesture.panLock, baseTarget, this.gesture.basis);
        }
        return;
      }

      // If user already pinched during this touch sequence, ignore leftover single-finger motion until all fingers lift
      if (this.pinchActive) return;

      if (this.tool === 'tube' && this.activeTubePts) {
        this._extendTubeStroke(e.clientX, e.clientY);
        return;
      }

      if (this.gesture?.kind === 'sculpt') {
        for (const sample of e.getCoalescedEvents?.() || []) this._queueSculptPoint(sample.clientX, sample.clientY);
        this._queueSculptPoint(e.clientX, e.clientY);
        return;
      }

      if (this.gesture?.kind === 'poly-extrude' || this.gesture?.kind === 'poly-xform' || this.gesture?.kind === 'poly-modal') {
        this._movePolyGesture(e);
        return;
      }

      if (!this.gesture || this.pointers.size !== 1) return;
      const dx = e.clientX - this.gesture.startX;
      const dy = e.clientY - this.gesture.startY;
      const deadzone = this.gesture.kind === 'marquee' ? 10 : 6;
      if (Math.hypot(dx, dy) > deadzone) this.gesture.moved = true;

      if (this.gesture.kind === 'marquee') {
        if (!this.gesture.moved) return;
        const x1 = Math.min(this.gesture.startX, e.clientX);
        const y1 = Math.min(this.gesture.startY, e.clientY);
        const w = Math.abs(e.clientX - this.gesture.startX);
        const h = Math.abs(e.clientY - this.gesture.startY);
        marquee.style.left = `${x1}px`;
        marquee.style.top = `${y1}px`;
        marquee.style.width = `${w}px`;
        marquee.style.height = `${h}px`;
        marquee.classList.remove('hidden');
        this._applyMarqueeSelection(x1, y1, x1 + w, y1 + h, this.gesture.additive);
        return;
      }

      if (this.gesture.kind === 'pan') {
        const prevLock = this.gesture.panLock;
        this.gesture.panLock = updateSoftAxisLock(this.gesture.panLock, dx, dy, {
          engagePx: 10,
          ratio: 0.30,
          breakawayPx: 28
        });
        if ((prevLock === 'h' || prevLock === 'v') && this.gesture.panLock === 'free') {
          this.gesture.startTarget = [...this.camera.target];
          this.gesture.startX = e.clientX;
          this.gesture.startY = e.clientY;
          this._applySmartPan(0, 0, 'free', this.gesture.startTarget, this.gesture.basis);
        } else {
          this._applySmartPan(dx, dy, this.gesture.panLock, this.gesture.startTarget, this.gesture.basis);
        }
        return;
      }

      if (this.gesture.kind === 'orbit') {
        const prevLock = this.gesture.orbitLock;
        this.gesture.orbitLock = updateSoftAxisLock(this.gesture.orbitLock, dx, dy, {
          engagePx: 10,
          ratio: 0.28,
          breakawayPx: 28
        });
        if (prevLock === 'h' && this.gesture.orbitLock === 'free') {
          this.gesture.startY = e.clientY;
          this.gesture.startPitch = this.camera.pitch;
        } else if (prevLock === 'v' && this.gesture.orbitLock === 'free') {
          this.gesture.startX = e.clientX;
          this.gesture.startYaw = this.camera.yaw;
        }
        const curDx = e.clientX - this.gesture.startX;
        const curDy = e.clientY - this.gesture.startY;
        const effDx = this.gesture.orbitLock === 'v' ? 0 : curDx;
        const effDy = this.gesture.orbitLock === 'h' ? 0 : curDy;
        const spd = this.uiPrefs?.orbitSpeed || 1.0;
        const yDir = this.uiPrefs?.invertOrbitY ? -1 : 1;
        this.camera.yaw = this.gesture.startYaw - effDx * 0.0085 * spd;
        this.camera.pitch = clamp(this.gesture.startPitch + effDy * 0.0075 * spd * yDir, -1.42, 1.48);
        this._updateCameraEye();
        return;
      }

      if (this.gesture.kind === 'pathpt') {
        if (!this.gesture.moved) return;
        const s = this.shapes.find(x => x.id === this.gesture.shapeId);
        if (!s || !s.points || !s.points[this.gesture.ptIdx]) return;
        if (!this.gesture.pushedUndo) {
          this._pushUndo();
          this.gesture.pushedUndo = true;
        }
        const ray = this._screenRay(e.clientX, e.clientY);
        const hitW = projectRayToPlane(ray.origin, ray.dir, this.gesture.plane);
        if (hitW) {
          if (this.snap) {
            hitW[0] = Math.round(hitW[0] * 50) / 50;
            hitW[1] = Math.round(hitW[1] * 50) / 50;
            hitW[2] = Math.round(hitW[2] * 50) / 50;
          }
          const loc = worldPointToTubeLocal(s, hitW);
          s.points[this.gesture.ptIdx][0] = loc[0];
          s.points[this.gesture.ptIdx][1] = loc[1];
          s.points[this.gesture.ptIdx][2] = loc[2];
          s.spline = true;
          this._updateCoordPill(`Pt ${this.gesture.ptIdx + 1} · ${Math.round(hitW[0] * 50)}, ${Math.round(hitW[1] * 50)}, ${Math.round(hitW[2] * 50)} mm`, true);
          this._rebuildScene(this._previewVoxelSize(), false, new Set([s.id]));
        }
        return;
      }

      const selList = this.getSelectedList().filter(s => !s.locked);
      if (selList.length === 0 || !this.gesture.moved) {
        if (this.gesture.moved && this.getSelectedList().some(s => s.locked) && !this.gesture.warnedLocked) {
          this.gesture.warnedLocked = true;
          this._toast('Part is locked — unlock in Parts');
        }
        return;
      }
      if (!this.gesture.pushedUndo) {
        this._pushUndo();
        this.gesture.pushedUndo = true;
      }

      const dirty = new Set();

      if (this.gesture.kind === 'move') {
        const speed = this.camera.dist * 0.0026;
        const b = this.gesture.basis;
        const effectiveAxis = this.gesture.gizmoAxis || this.axis;
        let mx = 0, my = 0, mz = 0;

        if (effectiveAxis === 'x' || effectiveAxis === 'y' || effectiveAxis === 'z') {
          const axisDir = effectiveAxis === 'x' ? [1, 0, 0] : (effectiveAxis === 'y' ? [0, 1, 0] : [0, 0, 1]);
          const amt = projectAxisDragDelta(
            axisDir,
            this.gesture.center,
            dx,
            dy,
            (x, y, z) => this._worldToScreen(x, y, z),
            speed * 1.15
          );
          mx = axisDir[0] * amt;
          my = axisDir[1] * amt;
          mz = axisDir[2] * amt;
        } else if (effectiveAxis === 'xz') {
          const curRay = this._screenRay(e.clientX, e.clientY);
          [mx, my, mz] = projectFloorPlaneDelta(
            this.gesture.center,
            this.gesture.startRay,
            curRay,
            b,
            dx,
            this.camera.dist
          );
        } else {
          mx = b.right[0] * dx * speed - b.up[0] * dy * speed;
          my = b.right[1] * dx * speed - b.up[1] * dy * speed;
          mz = b.right[2] * dx * speed - b.up[2] * dy * speed;
        }

        let badges = [];
        if (this.snap && this.gesture.smartCtx) {
          const thresh = clamp(this.camera.dist * 0.02, 0.05, 0.11);
          const snapped = computeSmartMoveSnap(this.gesture.smartCtx, [mx, my, mz], effectiveAxis, thresh, {
            prevLocks: this.gesture.snapLocks,
            roundToMm: true
          });
          [mx, my, mz] = snapped.delta;
          this.activeGuides = snapped.guides;
          badges = snapped.badges;
          const prevKey = `${this.gesture.snapLocks.x || ''}|${this.gesture.snapLocks.y || ''}|${this.gesture.snapLocks.z || ''}`;
          const nextKey = `${snapped.locks.x || ''}|${snapped.locks.y || ''}|${snapped.locks.z || ''}`;
          this.gesture.snapLocks = snapped.locks;
          if (badges.length > 0 && nextKey !== prevKey) {
            try { navigator.vibrate?.(8); } catch {}
          }
        } else {
          this.activeGuides = [];
          this.gesture.snapLocks = {};
        }

        for (const s of selList) {
          const st = this.gesture.startStates.get(s.id);
          s.pos = [st.pos[0] + mx, st.pos[1] + my, st.pos[2] + mz];
          dirty.add(s.id);
        }

        this.gesture.dragSamples.push({
          t: performance.now(),
          x: e.clientX,
          y: e.clientY,
          delta: [mx, my, mz],
          snapped: badges.length > 0,
          badges
        });
        if (this.gesture.dragSamples.length > 16) this.gesture.dragSamples.shift();

        const primary = this.getPrimarySelected() || selList[0];
        const pxMm = Math.round(primary.pos[0] * 50 * 10) / 10;
        const pyMm = Math.round(primary.pos[1] * 50 * 10) / 10;
        const pzMm = Math.round(primary.pos[2] * 50 * 10) / 10;
        const axisTag = effectiveAxis !== 'free' ? `${effectiveAxis.toUpperCase()} · ` : '';
        const txt = badges.length > 0
          ? `${badges.join(' · ')}  (${pxMm}, ${pyMm}, ${pzMm} mm)`
          : `${axisTag}X ${pxMm} · Y ${pyMm} · Z ${pzMm} mm`;
        this._updateCoordPill(txt, true);
      } else if (this.gesture.kind === 'scale') {
        const effectiveAxis = this.gesture.gizmoAxis || this.axis;
        const [cx, cy, cz] = this.gesture.center;
        let factor = Math.max(0.15, 1 + (dx - dy * 0.6) * 0.0045);
        if (effectiveAxis === 'x' || effectiveAxis === 'y' || effectiveAxis === 'z') {
          const axisDir = effectiveAxis === 'x' ? [1, 0, 0] : (effectiveAxis === 'y' ? [0, 1, 0] : [0, 0, 1]);
          const amt = projectAxisDragDelta(axisDir, this.gesture.center, dx, dy, (x, y, z) => this._worldToScreen(x, y, z), 0.006);
          const primaryStart = this.gesture.startStates.get((this.getPrimarySelected() || selList[0]).id);
          const baseAxis = Math.max(0.12, primaryStart.scale[effectiveAxis === 'x' ? 0 : (effectiveAxis === 'y' ? 1 : 2)]);
          factor = Math.max(0.12, 1 + amt / baseAxis);
        }
        for (const s of selList) {
          const st = this.gesture.startStates.get(s.id);
          let [sx, sy, sz] = st.scale;
          const radialSym = s.type === 'cylinder' || s.type === 'lathe' || s.type === 'capsule';
          if (effectiveAxis === 'free') {
            sx *= factor; sy *= factor; sz *= factor;
            if (selList.length > 1) {
              s.pos = [
                cx + (st.pos[0] - cx) * factor,
                cy + (st.pos[1] - cy) * factor,
                cz + (st.pos[2] - cz) * factor
              ];
            }
          }
          else if (effectiveAxis === 'x') { sx *= factor; if (radialSym) sz *= factor; }
          else if (effectiveAxis === 'y') sy *= factor;
          else if (effectiveAxis === 'z') { sz *= factor; if (radialSym) sx *= factor; }
          if (this.snap) {
            sx = Math.max(0.04, Math.round(sx * 20) / 20);
            sy = Math.max(0.04, Math.round(sy * 20) / 20);
            sz = Math.max(0.04, Math.round(sz * 20) / 20);
          }
          const minScale = s.type === 'outline' || s.type === 'lathe' || s.type === 'text' ? 0.02 : 0.04;
          s.scale = [clamp(sx, minScale, 4.0), clamp(sy, minScale, 4.0), clamp(sz, minScale, 4.0)];
          dirty.add(s.id);
        }
        const p = this.getPrimarySelected() || selList[0];
        const dims = this._shapeDimsMm(p).map(v => Math.round(v));
        const tag = effectiveAxis !== 'free' ? `${effectiveAxis.toUpperCase()} · ` : '';
        this._updateCoordPill(`${tag}${Math.round(factor * 100)}%  (${dims[0]}×${dims[1]}×${dims[2]} mm)`, true);
      } else if (this.gesture.kind === 'rotate') {
        const effectiveAxis = this.gesture.gizmoAxis || this.axis;
        let drx = 0, dry = 0, drz = 0;
        if (this.gesture.gizmoAxis) {
          const deg = projectRingDragDegrees(
            this.gesture.gizmoAxis,
            this.gesture.center,
            this.gesture.startX,
            this.gesture.startY,
            e.clientX,
            e.clientY,
            (x, y, z) => this._worldToScreen(x, y, z),
            this.camera.eye
          );
          if (this.gesture.gizmoAxis === 'x') drx = deg;
          else if (this.gesture.gizmoAxis === 'y') dry = deg;
          else drz = deg;
        } else if (effectiveAxis === 'free') { dry = dx * 0.45; drx = dy * 0.45; }
        else if (effectiveAxis === 'x') drx = dy * 0.55;
        else if (effectiveAxis === 'y') dry = dx * 0.55;
        else if (effectiveAxis === 'z') drz = -dx * 0.55;
        if (this.snap) {
          drx = Math.round(drx / 15) * 15;
          dry = Math.round(dry / 15) * 15;
          drz = Math.round(drz / 15) * 15;
        }
        // True rigid group rotation around group centroid!
        const [cx, cy, cz] = this.gesture.center;
        const rotMat = selList.length > 1 ? eulerToMat3(drx, dry, drz) : null;
        for (const s of selList) {
          const st = this.gesture.startStates.get(s.id);
          s.rot = [st.rot[0] + drx, st.rot[1] + dry, st.rot[2] + drz];
          if (rotMat) {
            const ox = st.pos[0] - cx;
            const oy = st.pos[1] - cy;
            const oz = st.pos[2] - cz;
            s.pos = [
              cx + rotMat[0] * ox + rotMat[1] * oy + rotMat[2] * oz,
              cy + rotMat[3] * ox + rotMat[4] * oy + rotMat[5] * oz,
              cz + rotMat[6] * ox + rotMat[7] * oy + rotMat[8] * oz
            ];
          }
          dirty.add(s.id);
        }
        const tag = effectiveAxis !== 'free' ? `Turn ${effectiveAxis.toUpperCase()} · ` : '';
        const angTxt = effectiveAxis === 'x' ? `${Math.round(drx)}°`
          : (effectiveAxis === 'y' ? `${Math.round(dry)}°`
            : (effectiveAxis === 'z' ? `${Math.round(drz)}°`
              : `${Math.round(drx)}° ${Math.round(dry)}° ${Math.round(drz)}°`));
        this._updateCoordPill(`${tag}${angTxt}`, true);
      }

      this._rebuildScene(this._previewVoxelSize(), false, dirty);
    });

    const onPointerEnd = e => {
      const p = this.pointers.get(e.pointerId);
      this.pointers.delete(e.pointerId);
      marquee.classList.add('hidden');

      // Entire pinch-to-zoom ends cleanly without ever touching selection!
      if (this.pinchActive) {
        if (this.pointers.size === 0) {
          this.pinchActive = false;
          this.gesture = null;
          this._updateCoordPill();
          this._persistCurrentProject();
        }
        return;
      }

      if (this.tool === 'tube' && this.activeTubePts) {
        this._finishTubeStroke();
        return;
      }

      if (this.gesture?.kind === 'sculpt') {
        if (!p) return;
        if (e.type === 'pointercancel') this._cancelSculptStroke();
        else {
          if (e.clientX !== p.x || e.clientY !== p.y) this._queueSculptPoint(e.clientX, e.clientY);
          this._finishSculptStroke(e.pointerType !== 'mouse');
        }
        return;
      }

      if (this.gesture?.kind === 'poly-extrude' || this.gesture?.kind === 'poly-xform' || this.gesture?.kind === 'poly-modal') {
        this._finishPolyGesture();
        this.gesture = null;
        return;
      }

      if (p && this.gesture && !this.gesture.moved && this.pointers.size === 0 && !this.editingPathId) {
        if (this.tool === 'poly') {
          this._pickPolyElement(e.clientX, e.clientY, this.polyMultiSelect || this.polyMultiHeld || e.shiftKey);
        } else {
          this._pickAtScreen(e.clientX, e.clientY, this.gesture.additive || e.shiftKey);
        }
      } else if (this.gesture?.kind === 'marquee' && this.gesture.moved) {
        const cnt = this.selectedIds.size;
        this._toast(cnt > 0 ? `Selected ${cnt} part${cnt > 1 ? 's' : ''}` : 'Nothing in box');
      } else if (this.gesture && this.gesture.pushedUndo) {
        // Lift-Off Drift Protection: kill accidental 2-15px finger-peel jolt right as thumb leaves glass!
        if (this.gesture.kind === 'move' && this.gesture.dragSamples?.length >= 2) {
          const stabilized = resolveLiftOffPose(this.gesture.dragSamples, performance.now());
          if (stabilized) {
            const [sx, sy, sz] = stabilized.delta;
            const dirty = new Set();
            for (const s of this.getSelectedList()) {
              const st = this.gesture.startStates.get(s.id);
              if (!st) continue;
              s.pos = [st.pos[0] + sx, st.pos[1] + sy, st.pos[2] + sz];
              dirty.add(s.id);
            }
            if (dirty.size > 0) this._rebuildScene(PREVIEW_VOXEL, false, dirty);
          }
        }
        this._scheduleCrispRefine();
      } else if ((this.gesture?.kind === 'orbit' || this.gesture?.kind === 'pan') && this.gesture.moved) {
        this._persistCurrentProject();
      }

      if (this.pointers.size === 0) {
        this.gesture = null;
        this.activeGuides = [];
        this._updateCoordPill();
      }
    };

    c.addEventListener('pointerup', onPointerEnd);
    c.addEventListener('pointercancel', onPointerEnd);
    c.addEventListener('pointerleave', () => {
      if (this.tool === 'sculpt' && this.pointers.size === 0) this.sculptCursor = null;
    });

    c.addEventListener('wheel', e => {
      e.preventDefault();
      this.camAnim = null;
      const factor = clamp(1 + e.deltaY * 0.0012, 0.72, 1.38);
      if (e.deltaY < 0) {
        const surfHit = this._raycastVisibleSurface(e.clientX, e.clientY);
        if (surfHit) {
          const h = surfHit.hit;
          const t0 = this.camera.target;
          const cp = Math.cos(this.camera.pitch);
          const dx = cp * Math.sin(this.camera.yaw), dy = Math.sin(this.camera.pitch), dz = cp * Math.cos(this.camera.yaw);
          const proj = (t0[0] - h[0]) * dx + (t0[1] - h[1]) * dy + (t0[2] - h[2]) * dz;
          const pull = 0.20;
          this.camera.target = [
            t0[0] + (h[0] - t0[0]) * pull,
            t0[1] + (h[1] - t0[1]) * pull,
            t0[2] + (h[2] - t0[2]) * pull
          ];
          const effDist = Math.max(0.18, this.camera.dist + proj * pull);
          this.camera.dist = clamp(effDist * factor, 0.14, 48.0);
          this._updateCameraEye();
          return;
        }
      }
      this.camera.dist = clamp(this.camera.dist * factor, 0.14, 48.0);
      this._updateCameraEye();
    }, { passive: false });
  }

  _raycastVisibleSurface(clientX, clientY) {
    const ray = this._screenRay(clientX, clientY);
    let best = null;
    // Fast exact raycast against Blocky Poly / Sub-D shapes
    for (const s of this.shapes) {
      if (!s || !s.visible || s.type !== 'mesh' || !s.mesh) continue;
      const mesh = getDisplayPolyMesh(s.mesh);
      for (let copy = 0; copy < (s.mirrorX ? 2 : 1); copy++) {
        const origin = copy ? [-ray.origin[0], ray.origin[1], ray.origin[2]] : ray.origin;
        const dir = copy ? [-ray.dir[0], ray.dir[1], ray.dir[2]] : ray.dir;
        const h = raycastPolyMesh(s, mesh, origin, dir);
        if (h && (!best || h.dist < best.dist)) {
          if (copy) { h.worldPos[0] *= -1; h.worldNormal[0] *= -1; }
          best = { hit: h.worldPos, dist: h.dist, normal: h.worldNormal, shapeId: s.id };
        }
      }
    }
    // Raycast against analytical SDF & Clay shapes
    const nonMesh = (this.mesher.compiledShapes || []).filter(c => c && c.visible && c.type !== 'mesh');
    if (nonMesh.length > 0) {
      const h = raycastScene(nonMesh, ray.origin, ray.dir, Math.max(40, this.camera.dist * 3.5));
      if (h && h.hit && (!best || h.dist < best.dist)) {
        best = h;
      }
    }
    return best;
  }

  _applyMarqueeSelection(x1, y1, x2, y2, additive) {
    const next = additive ? new Set(this.selectedIds) : new Set();
    for (const s of this.mesher.compiledShapes) {
      if (!s.visible) continue;
      const pts = [
        [s.cx, s.cy, s.cz],
        [s.minX, s.minY, s.minZ], [s.maxX, s.minY, s.minZ],
        [s.minX, s.maxY, s.minZ], [s.maxX, s.maxY, s.minZ],
        [s.minX, s.minY, s.maxZ], [s.maxX, s.minY, s.maxZ],
        [s.minX, s.maxY, s.maxZ], [s.maxX, s.maxY, s.maxZ]
      ];
      let minSx = Infinity, minSy = Infinity, maxSx = -Infinity, maxSy = -Infinity;
      let anyVisible = false;
      for (const pt of pts) {
        const sc = this._worldToScreen(pt[0], pt[1], pt[2]);
        if (!sc) continue;
        anyVisible = true;
        if (sc.x < minSx) minSx = sc.x;
        if (sc.y < minSy) minSy = sc.y;
        if (sc.x > maxSx) maxSx = sc.x;
        if (sc.y > maxSy) maxSy = sc.y;
      }
      if (!anyVisible) continue;
      if (maxSx >= x1 && minSx <= x2 && maxSy >= y1 && minSy <= y2) {
        next.add(s.id);
      }
    }
    this.selectedIds = next;
    this._syncInspector();
    this._updateModeBanner();
  }

  _screenRay(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const aspect = rect.width / Math.max(1, rect.height);
    this._updateCameraEye();
    return screenToRay(ndcX, ndcY, this.camera.eye, this.camera.target, this._effectiveFov(aspect), aspect);
  }

  _pickAtScreen(clientX, clientY, additive = false) {
    const ray = this._screenRay(clientX, clientY);
    const hits = raycastAllShapes(this.mesher.compiledShapes, ray.origin, ray.dir, Math.max(35, this.camera.dist * 3.5));
    if (hits.length > 0) {
      const now = performance.now();
      const sameSpot = Math.hypot(clientX - this._lastPickSpot.x, clientY - this._lastPickSpot.y) < 22;
      const dtSpot = now - this._lastPickSpot.time;
      const isDoubleTap = !additive && sameSpot && dtSpot < 340;

      // Deliberate repeat tap at the same spot cycles cleanly through overlapping / buried parts (e.g. Mug Body -> Mug Cavity!)
      let chosenHit = hits[0];
      if (!additive && hits.length > 1 && sameSpot && dtSpot >= 340 && dtSpot < 2200) {
        const curPrimary = this.getPrimarySelected();
        const curIdx = curPrimary ? hits.findIndex(h => h.shapeId === curPrimary.id) : -1;
        const nextIdx = (curIdx + 1) % hits.length;
        chosenHit = hits[nextIdx];
        this._lastPickSpot = { x: clientX, y: clientY, time: now, idx: nextIdx };
      } else {
        this._lastPickSpot = { x: clientX, y: clientY, time: now, idx: 0 };
      }

      const isDoubleTapPart = isDoubleTap && this._lastPartTap.id === chosenHit.shapeId && (now - this._lastPartTap.time) < 340;
      this._lastPartTap = { id: chosenHit.shapeId, time: now };

      if (additive) {
        if (this.selectedIds.has(chosenHit.shapeId)) this.selectedIds.delete(chosenHit.shapeId);
        else this.selectedIds.add(chosenHit.shapeId);
        this._syncInspector();
        this._updateModeBanner();
      } else {
        this.setSingleSelection(chosenHit.shapeId);
      }
      const sel = this.getPrimarySelected();
      if (isDoubleTapPart && sel) {
        this._frameCamera(true);
        this._toast(`Focused: ${sel.name}`);
      } else if (sel) {
        const depthTag = hits.length > 1 ? ` (${hits.findIndex(h => h.shapeId === sel.id) + 1}/${hits.length})` : '';
        this._toast(this.selectedIds.size > 1 ? `${this.selectedIds.size} parts selected` : `Picked: ${sel.name}${depthTag}`);
      }
    } else {
      // Double-tap empty canvas smoothly re-centers the camera on your sculpture!
      const now = performance.now();
      const prev = this._lastEmptyTap;
      if (now - prev.time < 340 && Math.hypot(clientX - prev.x, clientY - prev.y) < 28) {
        this._lastEmptyTap = { time: 0, x: 0, y: 0 };
        this._frameCamera(false);
        this._updateModeBanner();
        this._persistCurrentProject();
        this._toast('Centered view');
        return;
      }
      this._lastEmptyTap = { time: now, x: clientX, y: clientY };

      if (this.tool === 'select' && !additive) {
        this.selectedIds.clear();
        this._syncInspector();
        this._updateModeBanner();
      }
    }
  }

  // ---------- 1-Finger Flat-Plane & Surface 3D Curve Drawing ----------
  _currentDrawPlane() {
    if (this.tubePlaneMode === 'surface') return null;
    if (this.lockedDrawPlane) return this.lockedDrawPlane;
    if (this.tubePlaneMode === 'face') return null; // Face plane locks directly onto the surface you touch!
    const sel = this.getPrimarySelected();
    const anchor = sel ? sel.pos : this.camera.target;
    const basis = this._cameraBasis();
    return pickDrawPlane(this.tubePlaneMode, anchor, basis.forward, basis.right, basis.up);
  }

  _projectTubePoint(clientX, clientY) {
    const ray = this._screenRay(clientX, clientY);
    if (this.tubePlaneMode !== 'surface') {
      const plane = this.lockedDrawPlane || this._currentDrawPlane();
      if (!plane) return null;
      const pt = projectRayToPlane(ray.origin, ray.dir, plane);
      return pt ? [pt[0], pt[1], pt[2], this.tubeRadius] : null;
    }

    // Surface mode: hug 3D surfaces cleanly; if stroke leaves into air, project on a flat camera-facing plane at last depth
    const hit = raycastScene(this.mesher.compiledShapes, ray.origin, ray.dir, 18);
    if (hit) {
      const offset = this.tubeCut ? -this.tubeRadius * 0.25 : this.tubeRadius * 0.35;
      const p = [
        hit.hit[0] + hit.normal[0] * offset,
        hit.hit[1] + hit.normal[1] * offset,
        hit.hit[2] + hit.normal[2] * offset,
        this.tubeRadius
      ];
      this._surfaceFallbackOrigin = [p[0], p[1], p[2]];
      return p;
    }
    const basis = this._cameraBasis();
    const fallbackPlane = {
      origin: this._surfaceFallbackOrigin || this.camera.target,
      normal: basis.forward
    };
    const pt = projectRayToPlane(ray.origin, ray.dir, fallbackPlane);
    return pt ? [pt[0], pt[1], pt[2], this.tubeRadius] : null;
  }

  _beginTubeStroke(x, y) {
    if (this.tubePlaneMode === 'face') {
      const ray = this._screenRay(x, y);
      const hit = raycastScene(this.mesher.compiledShapes, ray.origin, ray.dir, 22);
      const b = this._cameraBasis();
      if (hit) {
        const offset = this.tubeCut ? -this.tubeRadius * 0.15 : this.tubeRadius * 0.30;
        const orig = [
          hit.hit[0] + hit.normal[0] * offset,
          hit.hit[1] + hit.normal[1] * offset,
          hit.hit[2] + hit.normal[2] * offset
        ];
        this.lockedDrawPlane = makeSurfaceTangentPlane(orig, hit.normal, b.right);
      } else {
        const anchor = this.getPrimarySelected()?.pos || this.camera.target;
        this.lockedDrawPlane = pickDrawPlane('view', anchor, b.forward, b.right, b.up);
      }
    } else {
      this.lockedDrawPlane = this.tubePlaneMode === 'surface' ? null : this._currentDrawPlane();
    }
    this._surfaceFallbackOrigin = this.getPrimarySelected()?.pos || this.camera.target;
    const first = this._projectTubePoint(x, y);
    this.activeTubePts = first ? [first] : null;
  }

  _extendTubeStroke(x, y) {
    if (!this.activeTubePts) return;
    const pt = this._projectTubePoint(x, y);
    if (!pt) return;
    const prev = this.activeTubePts[this.activeTubePts.length - 1];
    if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1], pt[2] - prev[2]) > 0.032) {
      this.activeTubePts.push(pt);
    }
  }

  _finishTubeStroke() {
    const rawPts = this.activeTubePts;
    this.activeTubePts = null;
    this.lockedDrawPlane = null;
    if (!rawPts || rawPts.length < 2) return;

    // Smooth finger jitter & resample evenly while keeping attachment ends pinned and thickness uniform!
    const pts = smoothAndResampleTube(rawPts, this.tubeRadius, {
      passes: this.tubePlaneMode === 'surface' ? 2 : 3,
      spacing: 0.055,
      maxPoints: 48
    });
    if (pts.length < 2) return;

    // Simplify into 4..9 clean editable Catmull-Rom control points (tap "Path" to reshape later!)
    let ctrlPts = extractEditableControlPoints(pts, 4, 9);
    if (this.tubeTaper) ctrlPts = taperTubePoints(ctrlPts, 0.24);

    // Store tube points centered around their centroid so Move/Size/Turn behave around the tube itself!
    let cx = 0, cy = 0, cz = 0;
    for (const p of ctrlPts) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= ctrlPts.length; cy /= ctrlPts.length; cz /= ctrlPts.length;
    const localPts = ctrlPts.map(p => [p[0] - cx, p[1] - cy, p[2] - cz, p[3]]);

    this._pushUndo();
    const sel = this.getPrimarySelected();
    const shape = createShape({
      name: this.tubeCut ? 'Carve Stroke' : 'Drawn Tube',
      type: 'tube',
      op: this.tubeCut ? 'cut' : 'add',
      spline: true,
      pos: [cx, cy, cz],
      rot: [0, 0, 0],
      scale: [1, 1, 1],
      blend: this.tubeCut ? 0.03 : 0.06,
      mirrorX: this.tubeMirror,
      color: sel ? sel.color : '#E59A28',
      roughness: sel ? sel.roughness : 0.45,
      metallic: sel ? sel.metallic : 0.04,
      points: localPts
    }, this._existingIdSet());

    this.shapes.push(shape);
    this.setSingleSelection(shape.id);
    this._rebuildScene(CRISP_VOXEL, false, new Set([shape.id]));
    this._persistCurrentProject();
    this._toast(`Added editable ${shape.name} (tap Path to tweak)`);
  }

  // ---------- Blocky Polygon / Sub-D Edit Mode ----------
  _getActivePolyTarget() {
    const selPoly = this.getSelectedList().find(s => s.type === 'mesh' && s.visible && s.mesh);
    if (selPoly) return selPoly;
    return this.shapes.find(s => s.type === 'mesh' && s.visible && s.mesh) || null;
  }

  _pickTopFaceIndex(mesh) {
    if (!mesh || !mesh.faces?.length) return -1;
    let bestFi = 0, bestY = -Infinity;
    for (let fi = 0; fi < mesh.faces.length; fi++) {
      const f = mesh.faces[fi];
      if (!f || f.length < 3) continue;
      let cy = 0;
      for (const vi of f) cy += mesh.verts[vi][1];
      cy /= f.length;
      if (cy > bestY) { bestY = cy; bestFi = fi; }
    }
    return bestFi;
  }

  _sanitizePolySelection() {
    const target = this._getActivePolyTarget();
    if (!target || !target.mesh) {
      this.polySel.clear();
      return;
    }
    const mesh = target.mesh;
    const maxCount = this.polySelMode === 'vert'
      ? mesh.verts.length
      : (this.polySelMode === 'edge' ? buildEdgeList(mesh).edges.length : mesh.faces.length);
    for (const idx of [...this.polySel]) {
      if (!Number.isInteger(idx) || idx < 0 || idx >= maxCount) this.polySel.delete(idx);
    }
  }

  _setPolySelMode(mode) {
    if (mode !== 'vert' && mode !== 'edge' && mode !== 'face') return;
    if (this.polyModal) this._commitPolyModal(true);
    if (this.polySelMode !== mode) {
      this.polySelMode = mode;
      this.polySel.clear();
    }
    this._updatePolyUi();
    this._updateModeBanner();
  }

  _isPolyConvertible(s) {
    return !!s && s.visible && !s.locked && (
      s.type === 'box' || s.type === 'roundbox' || s.type === 'cylinder'
      || s.type === 'capsule' || s.type === 'cone' || s.type === 'sphere'
    );
  }

  _clearPolyTransient() {
    this.polyModal = null;
    this.polyChordHeld = null;
    this.polyChordUsed = false;
    this.polyMultiHeld = false;
    this.polySel.clear();
    if (this.gesture?.kind === 'poly-modal') this.gesture = null;
    document.getElementById('polyModalHud')?.classList.add('hidden');
  }

  _updatePolyUi() {
    const bar = document.getElementById('polyBar');
    const rail = document.getElementById('polyLeftRail');
    const banner = document.getElementById('polyConvertBanner');
    if (!bar) return;
    const isPoly = this.tool === 'poly';
    bar.classList.toggle('hidden', !isPoly);
    rail?.classList.toggle('hidden', !isPoly);
    if (!isPoly) {
      banner?.classList.add('hidden');
      document.getElementById('polyModalHud')?.classList.add('hidden');
      return;
    }

    const activePoly = this._getActivePolyTarget();
    const selPrim = this.getPrimarySelected();
    const canConvert = this._isPolyConvertible(selPrim);

    if (banner) {
      const showBanner = !activePoly;
      banner.classList.toggle('hidden', !showBanner);
      const convBtn = document.getElementById('polyConvertBtn');
      if (convBtn) {
        const fallbackTarget = canConvert ? selPrim : this.shapes.find(s => this._isPolyConvertible(s));
        convBtn.classList.toggle('hidden', !fallbackTarget);
        if (fallbackTarget) {
          convBtn.textContent = `Convert "${fallbackTarget.name}" → Poly`;
        }
      }
    }

    document.querySelectorAll('#polySelModeGroup [data-polymode], #polyRailSelGroup [data-polymode]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.polymode === this.polySelMode);
    });

    const gizBtn = document.getElementById('polyGizmoBtn');
    if (gizBtn) {
      const labels = { move: 'Move', scale: 'Size', rotate: 'Turn' };
      gizBtn.textContent = labels[this.polyGizmoMode] || 'Move';
      gizBtn.classList.add('active');
    }

    const subdBtn = document.getElementById('polySubdBtn');
    const subdLevel = activePoly?.mesh?.subdiv || 0;
    if (subdBtn) {
      subdBtn.textContent = `Smooth ${subdLevel}`;
      subdBtn.classList.toggle('active', subdLevel > 0);
      subdBtn.disabled = !activePoly;
    }

    document.getElementById('polySymBtn')?.classList.toggle('active', this.polySymmetry);
    document.getElementById('polyMultiBtn')?.classList.toggle('active', this.polyMultiSelect);
    document.getElementById('polyRailMultiBtn')?.classList.toggle('active', this.polyMultiSelect || this.polyMultiHeld);

    const hasPoly = !!activePoly;
    const selCount = this.polySel.size;
    const isFace = this.polySelMode === 'face';
    const isEdge = this.polySelMode === 'edge';
    const isVert = this.polySelMode === 'vert';
    const faceCount = activePoly?.mesh?.faces?.length || 0;

    // Sync Left-Thumb Blender Chord Pads (E / G / S / R)
    document.querySelectorAll('#polyLeftRail [data-polychord]').forEach(btn => {
      const op = btn.dataset.polychord;
      btn.classList.toggle('active', this.polyModal?.op === op);
      btn.disabled = !hasPoly || (op === 'extrude' && !isFace);
    });

    const setDisabled = (id, dis) => {
      const el = document.getElementById(id);
      if (el) el.disabled = dis;
    };
    setDisabled('polyExtrudeBtn', !hasPoly || !isFace || selCount === 0);
    setDisabled('polyInsetBtn', !hasPoly || !isFace || selCount === 0);
    setDisabled('polyBevelBtn', !hasPoly || !(isEdge || isFace) || selCount === 0);
    setDisabled('polyLoopBtn', !hasPoly || faceCount === 0);
    setDisabled('polySubdivBtn', !hasPoly || faceCount === 0 || faceCount > 3600);
    setDisabled('polyConnectBtn', !hasPoly || !((isVert && selCount >= 2) || (isEdge && selCount >= 2)));
    setDisabled('polyBridgeBtn', !hasPoly || !isFace || selCount !== 2);
    setDisabled('polyMergeBtn', !hasPoly || (isVert ? selCount < 2 : selCount === 0));

    // Context-aware Del / Dissolve + Hole buttons:
    //  - Face mode: Del removes faces; Hole hidden.
    //  - Edge / Vert mode: Dissolve removes element cleanly WITHOUT punching a hole; Hole deletes adjacent faces!
    const delBtn = document.getElementById('polyDelBtn');
    const holeBtn = document.getElementById('polyHoleBtn');
    if (delBtn) {
      const delLbl = delBtn.querySelector('span');
      if (isFace) {
        if (delLbl) delLbl.textContent = 'Del'; else delBtn.textContent = 'Del';
        delBtn.title = 'Delete selected faces (X)';
        delBtn.disabled = !hasPoly || selCount === 0 || faceCount <= selCount;
      } else {
        if (delLbl) delLbl.textContent = 'Dissolve'; else delBtn.textContent = 'Dissolve';
        delBtn.title = isEdge
          ? 'Dissolve edges cleanly without punching a hole (X)'
          : 'Dissolve vertices cleanly without punching a hole (X)';
        delBtn.disabled = !hasPoly || selCount === 0;
      }
    }
    if (holeBtn) {
      holeBtn.classList.toggle('hidden', isFace);
      holeBtn.disabled = !hasPoly || selCount === 0;
    }

    this._updatePolyModalHud();
  }

  _updatePolyModalHud() {
    const hud = document.getElementById('polyModalHud');
    if (!hud) return;
    const m = this.polyModal;
    const show = this.tool === 'poly' && !!m;
    hud.classList.toggle('hidden', !show);
    if (!show) return;

    const lbl = document.getElementById('polyModalLabel');
    const axisGroup = document.getElementById('polyModalAxisGroup');
    const hasAxis = m.op === 'extrude' || m.op === 'move' || m.op === 'scale' || m.op === 'rotate';
    if (axisGroup) {
      axisGroup.classList.toggle('hidden', !hasAxis);
      axisGroup.querySelectorAll('[data-paxis]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.paxis === m.axis);
      });
    }

    if (lbl) {
      const axTag = hasAxis && m.axis !== 'free' ? ` ${m.axis.toUpperCase()}` : '';
      let txt = '';
      if (m.op === 'extrude') {
        const mm = Math.round(m.value * 50 * 10) / 10;
        txt = `Extrude${axTag} · ${mm >= 0 ? '+' : ''}${mm} mm`;
      } else if (m.op === 'move') {
        const [x, y, z] = m.value;
        txt = `Move${axTag} · ${Math.round(x * 50)}, ${Math.round(y * 50)}, ${Math.round(z * 50)} mm`;
      } else if (m.op === 'scale') {
        txt = `Scale${axTag} · ${Math.round(m.value * 100)}%`;
      } else if (m.op === 'rotate') {
        const deg = Math.round(m.value);
        txt = `Rotate${axTag} · ${deg >= 0 ? '+' : ''}${deg}°`;
      } else if (m.op === 'inset') {
        txt = `Inset · ${Math.round(m.value * 100)}%`;
      } else if (m.op === 'bevel') {
        const mm = Math.round(m.value * 50 * 10) / 10;
        txt = `Bevel · ${mm} mm`;
      } else if (m.op === 'loop') {
        txt = `Loop Cut · ${Math.round(m.value * 100)}%`;
      }
      lbl.textContent = txt;
    }
  }

  _startPolyModal(op, fromChord = false) {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || !shape.mesh.faces?.length) {
      this._toast('Tap a block or + Poly Cube first');
      return false;
    }

    const mesh = shape.mesh;
    const isFace = this.polySelMode === 'face';
    const isEdge = this.polySelMode === 'edge';

    if ((op === 'extrude' || op === 'inset') && (!isFace || this.polySel.size === 0)) {
      this._toast(`Select face(s) first to ${op === 'extrude' ? 'Extrude' : 'Inset'}`);
      return false;
    }
    if (op === 'bevel' && (!(isEdge || isFace) || this.polySel.size === 0)) {
      this._toast('Select edge(s) or face(s) to Bevel');
      return false;
    }
    if ((op === 'move' || op === 'scale' || op === 'rotate') && this.polySel.size === 0) {
      this._toast(`Select face, edge, or vert first to ${op === 'move' ? 'Move' : (op === 'scale' ? 'Scale' : 'Rotate')}`);
      return false;
    }

    const baseMesh = clonePolyMesh(mesh);
    const modal = {
      op,
      fromChord,
      shapeId: shape.id,
      axis: 'free',
      baseMesh,
      baseSelMode: this.polySelMode,
      baseSel: new Set(this.polySel),
      applied: false,
      value: 0
    };

    if (op === 'extrude') {
      const origFaces = [...this.polySel];
      const allFaces = this._polyMirrorFaces(mesh, origFaces);
      const origSet = new Set(origFaces);
      const primInfo = getSelectionInfo(mesh, 'face', origSet);
      const extBase = clonePolyMesh(mesh);
      const res = extrudeFaces(extBase, allFaces, 0);
      if (!res) return false;

      // Compute per-cap-vertex outward normal (so symmetric left/right ears & legs extrude outward together!)
      const extVertNormals = new Map();
      const extBaseVerts = new Map();
      const extMirrorVerts = new Set();
      const primCapVerts = new Set();
      for (const fi of origFaces) {
        const f = extBase.faces[fi];
        if (f) for (const vi of f) primCapVerts.add(vi);
      }
      for (const vi of res.movedVertIndices) {
        extBaseVerts.set(vi, [...extBase.verts[vi]]);
        if (!primCapVerts.has(vi)) extMirrorVerts.add(vi);
        let nx = 0, ny = 0, nz = 0;
        for (const fi of res.newFaceIndices) {
          const f = extBase.faces[fi];
          if (f && f.includes(vi)) {
            const fn = computeFaceNormal(extBase, fi);
            nx += fn[0]; ny += fn[1]; nz += fn[2];
          }
        }
        const nl = Math.hypot(nx, ny, nz);
        extVertNormals.set(vi, nl > 1e-5 ? [nx / nl, ny / nl, nz / nl] : [...res.normal]);
      }

      modal.faces = allFaces;
      modal.extBaseMesh = extBase;
      modal.extBaseVerts = extBaseVerts;
      modal.extVertNormals = extVertNormals;
      modal.extMirrorVerts = extMirrorVerts;
      modal.extNewFaces = res.newFaceIndices;
      modal.originW = polyLocalToWorld(shape, primInfo.center || [0, 0, 0]);
      modal.normalW = polyLocalDirToWorld(shape, primInfo.normal || res.normal || [0, 1, 0]);
      modal.value = fromChord ? 0 : 0.18;
    } else if (op === 'move' || op === 'scale' || op === 'rotate') {
      const info = getSelectionInfo(mesh, this.polySelMode, this.polySel);
      if (!info.center || info.vertIndices.length === 0) return false;
      const primarySet = new Set(info.vertIndices);
      const allSet = this.polySymmetry ? expandSelectionMirrorX(mesh, primarySet) : primarySet;
      const mirrorOnly = [];
      for (const vi of allSet) if (!primarySet.has(vi)) mirrorOnly.push(vi);
      const startVerts = new Map();
      for (const vi of allSet) startVerts.set(vi, [...mesh.verts[vi]]);
      const fwdLoc = worldDeltaToPolyLocal(shape, this._cameraBasis().forward);
      const fl = Math.hypot(fwdLoc[0], fwdLoc[1], fwdLoc[2]) || 1;
      modal.primaryVerts = [...primarySet];
      modal.mirrorVerts = mirrorOnly;
      modal.startVerts = startVerts;
      modal.centerL = [...info.center];
      modal.centerW = polyLocalToWorld(shape, info.center);
      modal.camFwdLocal = [fwdLoc[0] / fl, fwdLoc[1] / fl, fwdLoc[2] / fl];
      modal.value = op === 'move' ? [0, 0, 0] : (op === 'scale' ? 1.0 : 0);
    } else if (op === 'inset') {
      modal.faces = this._polyMirrorFaces(mesh, [...this.polySel]);
      modal.value = 0.22;
    } else if (op === 'bevel') {
      modal.bevelMode = isEdge ? 'edge' : 'face';
      modal.bevelIds = isEdge
        ? this._polyMirrorEdges(mesh, [...this.polySel])
        : this._polyMirrorFaces(mesh, [...this.polySel]);
      modal.value = 0.10;
    } else if (op === 'loop') {
      const { edges } = buildEdgeList(mesh);
      if (edges.length === 0) return false;
      let seedEdgeIdx = -1;
      if (isEdge && this.polySel.size > 0) {
        seedEdgeIdx = [...this.polySel][0];
      } else if (isFace && this.polySel.size > 0) {
        const fi = [...this.polySel][0];
        const f = mesh.faces[fi];
        if (f && f.length >= 3) {
          const u = f[0], v = f[1];
          const k = u < v ? `${u}_${v}` : `${v}_${u}`;
          seedEdgeIdx = edges.findIndex(e => e.key === k);
        }
      }
      if (seedEdgeIdx < 0) seedEdgeIdx = 0;
      // Validate that seed edge belongs to a quad ring before opening modal!
      const testLoop = loopCutEdgeRing(clonePolyMesh(mesh), seedEdgeIdx, 0.5);
      if (!testLoop || !testLoop.loopEdgeIds?.length) {
        this._toast('Loop Cut requires a quad ring');
        return false;
      }
      modal.seedEdgeIdx = seedEdgeIdx;
      modal.value = 0.50;
    } else {
      return false;
    }

    this.polyModal = modal;

    // Button / hotkey taps immediately show a live draggable preview for topology ops!
    if (!fromChord && (op === 'extrude' || op === 'inset' || op === 'bevel' || op === 'loop')) {
      this._applyPolyModalValue(modal.value);
    }

    this._updatePolyUi();
    this._updateModeBanner();
    return true;
  }

  _applyPolyModalValue(val) {
    const m = this.polyModal;
    if (!m) return false;
    const shape = this.shapes.find(s => s.id === m.shapeId);
    if (!shape || !shape.mesh) return false;

    if (m.op === 'extrude') {
      const dist = clamp(Number(val) || 0, -4.0, 4.0);
      if (!m.applied) {
        this._pushUndo();
        shape.mesh = clonePolyMesh(m.extBaseMesh);
        this.polySelMode = 'face';
        this.polySel = new Set(m.extNewFaces);
        m.applied = true;
      }
      if (m.axis === 'free') {
        const lVec = worldDeltaToPolyLocal(shape, [m.normalW[0] * dist, m.normalW[1] * dist, m.normalW[2] * dist]);
        const mag = (dist < 0 ? -1 : 1) * Math.hypot(lVec[0], lVec[1], lVec[2]);
        for (const [vi, sv] of m.extBaseVerts) {
          const vn = m.extVertNormals.get(vi) || [0, 1, 0];
          shape.mesh.verts[vi][0] = sv[0] + vn[0] * mag;
          shape.mesh.verts[vi][1] = sv[1] + vn[1] * mag;
          shape.mesh.verts[vi][2] = sv[2] + vn[2] * mag;
        }
      } else {
        const wVec = m.axis === 'x' ? [dist, 0, 0] : (m.axis === 'y' ? [0, dist, 0] : [0, 0, dist]);
        const dl = worldDeltaToPolyLocal(shape, wVec);
        for (const [vi, sv] of m.extBaseVerts) {
          const signX = (m.axis === 'x' && m.extMirrorVerts.has(vi)) ? -1 : 1;
          shape.mesh.verts[vi][0] = sv[0] + dl[0] * signX;
          shape.mesh.verts[vi][1] = sv[1] + dl[1];
          shape.mesh.verts[vi][2] = sv[2] + dl[2];
        }
      }
      m.value = dist;
    } else if (m.op === 'move') {
      const v = Array.isArray(val) ? val : [0, 0, 0];
      const wx = (m.axis === 'free' || m.axis === 'x') ? (Number(v[0]) || 0) : 0;
      const wy = (m.axis === 'free' || m.axis === 'y') ? (Number(v[1]) || 0) : 0;
      const wz = (m.axis === 'free' || m.axis === 'z') ? (Number(v[2]) || 0) : 0;
      if (!m.applied) {
        this._pushUndo();
        m.applied = true;
      }
      const dl = worldDeltaToPolyLocal(shape, [wx, wy, wz]);
      for (const vi of m.primaryVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        const pinX = this.polySymmetry && Math.abs(sv[0]) < 0.012;
        shape.mesh.verts[vi][0] = pinX ? 0 : sv[0] + dl[0];
        shape.mesh.verts[vi][1] = sv[1] + dl[1];
        shape.mesh.verts[vi][2] = sv[2] + dl[2];
      }
      for (const vi of m.mirrorVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        shape.mesh.verts[vi][0] = sv[0] - dl[0];
        shape.mesh.verts[vi][1] = sv[1] + dl[1];
        shape.mesh.verts[vi][2] = sv[2] + dl[2];
      }
      m.value = [wx, wy, wz];
    } else if (m.op === 'scale') {
      const f = clamp(Number(val) || 1, 0.06, 5.0);
      if (!m.applied) {
        this._pushUndo();
        m.applied = true;
      }
      const sxF = (m.axis === 'free' || m.axis === 'x') ? f : 1;
      const syF = (m.axis === 'free' || m.axis === 'y') ? f : 1;
      const szF = (m.axis === 'free' || m.axis === 'z') ? f : 1;
      const [cx, cy, cz] = m.centerL;
      for (const vi of m.primaryVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        const pinX = this.polySymmetry && Math.abs(sv[0]) < 0.012;
        shape.mesh.verts[vi][0] = pinX ? 0 : cx + (sv[0] - cx) * sxF;
        shape.mesh.verts[vi][1] = cy + (sv[1] - cy) * syF;
        shape.mesh.verts[vi][2] = cz + (sv[2] - cz) * szF;
      }
      for (const vi of m.mirrorVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        shape.mesh.verts[vi][0] = -cx + (sv[0] + cx) * sxF;
        shape.mesh.verts[vi][1] = cy + (sv[1] - cy) * syF;
        shape.mesh.verts[vi][2] = cz + (sv[2] - cz) * szF;
      }
      m.value = f;
    } else if (m.op === 'rotate') {
      const deg = clamp(Number(val) || 0, -360, 360);
      if (!m.applied) {
        this._pushUndo();
        m.applied = true;
      }
      let ax = m.camFwdLocal;
      if (m.axis === 'x') ax = [1, 0, 0];
      else if (m.axis === 'y') ax = [0, 1, 0];
      else if (m.axis === 'z') ax = [0, 0, 1];
      const rad = (deg * Math.PI) / 180;
      const cosA = Math.cos(rad), sinA = Math.sin(rad), omc = 1 - cosA;
      const rotVec = (k, ox, oy, oz) => {
        const dot = k[0] * ox + k[1] * oy + k[2] * oz;
        const cx = k[1] * oz - k[2] * oy;
        const cy = k[2] * ox - k[0] * oz;
        const cz = k[0] * oy - k[1] * ox;
        return [
          ox * cosA + cx * sinA + k[0] * dot * omc,
          oy * cosA + cy * sinA + k[1] * dot * omc,
          oz * cosA + cz * sinA + k[2] * dot * omc
        ];
      };
      const [cx, cy, cz] = m.centerL;
      const mirAxis = [ax[0], -ax[1], -ax[2]];
      for (const vi of m.primaryVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        const r = rotVec(ax, sv[0] - cx, sv[1] - cy, sv[2] - cz);
        shape.mesh.verts[vi][0] = cx + r[0];
        shape.mesh.verts[vi][1] = cy + r[1];
        shape.mesh.verts[vi][2] = cz + r[2];
      }
      for (const vi of m.mirrorVerts) {
        const sv = m.startVerts.get(vi);
        if (!sv) continue;
        const r = rotVec(mirAxis, sv[0] + cx, sv[1] - cy, sv[2] - cz);
        shape.mesh.verts[vi][0] = -cx + r[0];
        shape.mesh.verts[vi][1] = cy + r[1];
        shape.mesh.verts[vi][2] = cz + r[2];
      }
      m.value = deg;
    } else if (m.op === 'inset') {
      const amt = clamp(Number(val) || 0.22, 0.04, 0.86);
      const nextMesh = clonePolyMesh(m.baseMesh);
      const res = insetFaces(nextMesh, m.faces, amt);
      if (!res) return false;
      if (!m.applied) { this._pushUndo(); m.applied = true; }
      shape.mesh = nextMesh;
      this.polySelMode = 'face';
      this.polySel = new Set(res.newFaceIndices);
      m.value = amt;
    } else if (m.op === 'bevel') {
      const w = clamp(Number(val) || 0.10, 0.015, 0.38);
      const nextMesh = clonePolyMesh(m.baseMesh);
      const res = m.bevelMode === 'edge'
        ? bevelEdges(nextMesh, m.bevelIds, w)
        : bevelFaces(nextMesh, m.bevelIds, w);
      if (!res) return false;
      if (!m.applied) { this._pushUndo(); m.applied = true; }
      shape.mesh = nextMesh;
      this.polySelMode = 'face';
      this.polySel = new Set(res.bevelFaceIndices || []);
      m.value = w;
    } else if (m.op === 'loop') {
      const frac = clamp(Number(val) || 0.50, 0.08, 0.92);
      const nextMesh = clonePolyMesh(m.baseMesh);
      const res = loopCutEdgeRing(nextMesh, m.seedEdgeIdx, frac);
      if (!res || !res.loopEdgeIds?.length) return false;
      if (!m.applied) { this._pushUndo(); m.applied = true; }
      shape.mesh = nextMesh;
      this.polySelMode = 'edge';
      this.polySel = new Set(res.loopEdgeIds);
      m.value = frac;
    }

    this.renderer.syncPolyMeshes(this.shapes);
    this._updatePolyModalHud();
    return true;
  }

  _nudgePolyModal(dir) {
    const m = this.polyModal;
    if (!m) return;
    const s = dir < 0 ? -1 : 1;
    let next = m.value;
    if (m.op === 'extrude') next = Math.round((m.value + s * 0.02) * 100) / 100;
    else if (m.op === 'move') {
      const v = [...m.value];
      const idx = m.axis === 'x' ? 0 : (m.axis === 'z' ? 2 : 1);
      v[idx] = Math.round((v[idx] + s * 0.02) * 100) / 100;
      next = v;
    } else if (m.op === 'scale') next = clamp(Math.round((m.value + s * 0.05) * 100) / 100, 0.06, 5.0);
    else if (m.op === 'rotate') next = clamp(Math.round(m.value + s * 5), -360, 360);
    else if (m.op === 'inset') next = clamp(Math.round((m.value + s * 0.04) * 100) / 100, 0.04, 0.86);
    else if (m.op === 'bevel') next = clamp(Math.round((m.value + s * 0.015) * 1000) / 1000, 0.015, 0.38);
    else if (m.op === 'loop') next = clamp(Math.round((m.value + s * 0.04) * 100) / 100, 0.08, 0.92);

    this._applyPolyModalValue(next);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._persistCurrentProject();
  }

  _commitPolyModal(silent = false) {
    const m = this.polyModal;
    if (!m) return;
    const wasApplied = m.applied;
    this.polyModal = null;
    if (this.gesture?.kind === 'poly-modal') this.gesture = null;
    document.getElementById('polyModalHud')?.classList.add('hidden');
    if (wasApplied) {
      this._rebuildScene(CRISP_VOXEL, false);
      this._syncInspector();
      this._persistCurrentProject();
    }
    this._updateCoordPill();
    this._updatePolyUi();
    this._updateModeBanner();
    if (!silent && wasApplied) {
      const names = { extrude: 'Extruded', move: 'Moved', scale: 'Scaled', rotate: 'Rotated', inset: 'Inset', bevel: 'Beveled', loop: 'Loop Cut' };
      this._toast(names[m.op] || 'Applied');
    }
  }

  _cancelPolyModal() {
    const m = this.polyModal;
    if (!m) return;
    const shape = this.shapes.find(s => s.id === m.shapeId);
    if (shape && m.applied) {
      shape.mesh = clonePolyMesh(m.baseMesh);
      this.polySelMode = m.baseSelMode;
      this.polySel = new Set(m.baseSel);
      if (this.undoStack.length > 0) this.undoStack.pop();
      this._updateUndoButtons();
    }
    this.polyModal = null;
    if (this.gesture?.kind === 'poly-modal') this.gesture = null;
    document.getElementById('polyModalHud')?.classList.add('hidden');
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updateCoordPill();
    this._updatePolyUi();
    this._updateModeBanner();
    this._toast('Cancelled');
  }

  _addPolyCube(silent = false) {
    if (this.polyModal) this._commitPolyModal(true);
    this._pushUndo();
    const existingIds = this._existingIdSet();
    const mesh = createBoxPolyMesh(0.5, 0.5, 0.5);
    const shape = createShape({
      name: 'Poly Cube',
      type: 'mesh',
      op: 'add',
      pos: [0, 0.5, 0],
      rot: [0, 0, 0],
      scale: [1, 1, 1],
      round: 0,
      blend: 0,
      flat: true,
      color: '#D87344',
      roughness: 0.44,
      metallic: 0.04,
      mesh
    }, existingIds);

    this.shapes.push(shape);
    this.selectedIds = new Set([shape.id]);
    this.polySelMode = 'face';
    this.polySel = new Set([this._pickTopFaceIndex(shape.mesh)]);
    this._rebuildScene(CRISP_VOXEL, false);
    if (this.tool !== 'poly') this.setTool('poly');
    else {
      this._updatePolyUi();
      this._updateModeBanner();
    }
    this._syncInspector();
    this._persistCurrentProject();
    if (!silent) {
      const goal = this._computeFrameGoal(true);
      this._animateCameraTo({ target: goal.target, dist: goal.dist }, 220);
      this._toast('Added Poly Cube · Pull gold tip or tap Extrude');
    }
  }

  _convertSelectedToPoly(targetShape = null, autoSelectFace = true) {
    if (this.polyModal) this._commitPolyModal(true);
    const prim = this.getPrimarySelected();
    const shape = targetShape
      || (this._isPolyConvertible(prim) ? prim : null)
      || this.shapes.find(s => this._isPolyConvertible(s));
    if (!shape) {
      this._addPolyCube();
      return null;
    }
    if (shape.type === 'mesh' && shape.mesh) return shape;
    if (!this._isPolyConvertible(shape)) {
      this._toast('Tap + Poly Cube (only Blocks, Cylinders, Cones & Spheres convert to Poly)');
      return null;
    }
    this._pushUndo();
    const mesh = convertShapeToPolyMesh(shape);
    shape.type = 'mesh';
    shape.mesh = mesh;
    shape.scale = [1, 1, 1]; // Dimensions baked cleanly into mesh vertices so gizmos stay 1:1!
    shape.flat = (mesh.subdiv || 0) === 0;
    shape.round = 0;
    shape.blend = 0;
    this.selectedIds = new Set([shape.id]);
    this.polySelMode = 'face';
    this.polySel = autoSelectFace ? new Set([this._pickTopFaceIndex(mesh)]) : new Set();
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Converted "${shape.name}" to Blocky Poly`);
    return shape;
  }

  _cyclePolySubdiv() {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh) return;
    this._pushUndo();
    const next = ((shape.mesh.subdiv || 0) + 1) % 4;
    shape.mesh.subdiv = next;
    shape.flat = next === 0;
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(next === 0 ? 'Smooth OFF (Crisp Blocky)' : `Smooth Surface Level ${next} (Catmull-Clark)`);
  }

  // Uniform Whole-Mesh Subdivision: splits EVERY face on EVERY side consistently into clean editable quads!
  _polySubdivideAction() {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || !shape.mesh.faces?.length) return;
    if (shape.mesh.faces.length > 3600) {
      this._toast('Mesh already high density');
      return;
    }

    this._pushUndo();
    // Always subdivide the ENTIRE mesh uniformly so all sides stay 100% consistent (never only an auto-selected face!)
    const res = subdividePolyMesh(shape.mesh, 'face', []);
    if (!res) return;

    this.polySel.clear();
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Subdivided whole mesh → ${shape.mesh.faces.length} uniform quads`);
  }

  _polyMirrorFaces(mesh, faceIds) {
    if (!this.polySymmetry) return [...faceIds];
    const out = new Set(faceIds);
    for (const fi of faceIds) {
      const f = mesh.faces[fi];
      if (!f) continue;
      let cx = 0, cy = 0, cz = 0;
      for (const vi of f) { cx += mesh.verts[vi][0]; cy += mesh.verts[vi][1]; cz += mesh.verts[vi][2]; }
      cx /= f.length; cy /= f.length; cz /= f.length;
      if (Math.abs(cx) < 0.02) continue;
      let best = -1, bestD = 0.08;
      for (let oi = 0; oi < mesh.faces.length; oi++) {
        if (out.has(oi)) continue;
        const of = mesh.faces[oi];
        let ox = 0, oy = 0, oz = 0;
        for (const vi of of) { ox += mesh.verts[vi][0]; oy += mesh.verts[vi][1]; oz += mesh.verts[vi][2]; }
        ox /= of.length; oy /= of.length; oz /= of.length;
        const d = Math.hypot(ox + cx, oy - cy, oz - cz);
        if (d < bestD) { bestD = d; best = oi; }
      }
      if (best >= 0) out.add(best);
    }
    return [...out];
  }

  _polyMirrorEdges(mesh, edgeIds) {
    if (!this.polySymmetry) return [...edgeIds];
    const { edges } = buildEdgeList(mesh);
    const out = new Set(edgeIds);
    for (const ei of edgeIds) {
      const e = edges[ei];
      if (!e) continue;
      const a = mesh.verts[e.a], b = mesh.verts[e.b];
      const mx = (a[0] + b[0]) * 0.5, my = (a[1] + b[1]) * 0.5, mz = (a[2] + b[2]) * 0.5;
      if (Math.abs(mx) < 0.02) continue;
      let best = -1, bestD = 0.08;
      for (let oi = 0; oi < edges.length; oi++) {
        if (out.has(oi)) continue;
        const oe = edges[oi];
        const oa = mesh.verts[oe.a], ob = mesh.verts[oe.b];
        const omx = (oa[0] + ob[0]) * 0.5, omy = (oa[1] + ob[1]) * 0.5, omz = (oa[2] + ob[2]) * 0.5;
        const d = Math.hypot(omx + mx, omy - my, omz - mz);
        if (d < bestD) { bestD = d; best = oi; }
      }
      if (best >= 0) out.add(best);
    }
    return [...out];
  }

  _polyExtrudeAction(dist = 0.22) {
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySelMode !== 'face' || this.polySel.size === 0) {
      this._toast('Select a face first to Extrude');
      return;
    }
    const faces = this._polyMirrorFaces(shape.mesh, [...this.polySel]);
    this._pushUndo();
    const res = extrudeFaces(shape.mesh, faces, dist);
    if (!res) return;
    this.polySel = new Set(res.newFaceIndices);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Extruded ${res.newFaceIndices.length} face${res.newFaceIndices.length > 1 ? 's' : ''}`);
  }

  _polyInsetAction(amount = 0.24) {
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySelMode !== 'face' || this.polySel.size === 0) {
      this._toast('Select a face first to Inset');
      return;
    }
    const faces = this._polyMirrorFaces(shape.mesh, [...this.polySel]);
    this._pushUndo();
    const res = insetFaces(shape.mesh, faces, amount);
    if (!res) return;
    this.polySel = new Set(res.newFaceIndices);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast('Inset face · Pull gold tip to Extrude');
  }

  _polyBevelAction(width = 0.12) {
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySel.size === 0) {
      this._toast('Select edge(s) or face(s) to Bevel');
      return;
    }
    this._pushUndo();
    let res = null;
    if (this.polySelMode === 'edge') {
      const eIds = this._polyMirrorEdges(shape.mesh, [...this.polySel]);
      res = bevelEdges(shape.mesh, eIds, width);
    } else if (this.polySelMode === 'face') {
      const fIds = this._polyMirrorFaces(shape.mesh, [...this.polySel]);
      res = bevelFaces(shape.mesh, fIds, width);
    }
    if (!res) return;
    this.polySelMode = 'face';
    this.polySel = new Set(res.bevelFaceIndices || []);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Beveled (${res.bevelFaceIndices?.length || 0} chamfer faces)`);
  }

  _polyLoopCutAction() {
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || !shape.mesh.faces?.length) return;
    const { edges } = buildEdgeList(shape.mesh);
    if (edges.length === 0) return;

    let seedEdgeIdx = -1;
    if (this.polySelMode === 'edge' && this.polySel.size > 0) {
      seedEdgeIdx = [...this.polySel][0];
    } else if (this.polySelMode === 'face' && this.polySel.size > 0) {
      const fi = [...this.polySel][0];
      const f = shape.mesh.faces[fi];
      if (f && f.length >= 3) {
        const u = f[0], v = f[1];
        const k = u < v ? `${u}_${v}` : `${v}_${u}`;
        seedEdgeIdx = edges.findIndex(e => e.key === k);
      }
    }
    if (seedEdgeIdx < 0) seedEdgeIdx = 0;

    this._pushUndo();
    const res = loopCutEdgeRing(shape.mesh, seedEdgeIdx, 0.5);
    if (!res || !res.loopEdgeIds?.length) {
      this._toast('Loop Cut requires a quad ring');
      return;
    }
    this.polySelMode = 'edge';
    this.polySel = new Set(res.loopEdgeIds);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(`Loop Cut (${res.loopEdgeIds.length} edges) · Drag gizmo to shape`);
  }

  _polyBridgeAction() {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySelMode !== 'face' || this.polySel.size !== 2) {
      this._toast('Select 2 faces (turn on +Sel) to Bridge');
      return;
    }
    const [fA, fB] = [...this.polySel];
    const testMesh = clonePolyMesh(shape.mesh);
    const res = bridgeTwoFaces(testMesh, fA, fB);
    if (!res) {
      this._toast('Faces must have matching edge count to Bridge');
      return;
    }
    this._pushUndo();
    shape.mesh = testMesh;
    this.polySel = new Set(res.bridgeFaceIndices);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast('Bridged 2 faces');
  }

  _polyMergeAction() {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySel.size === 0) return;
    const info = getSelectionInfo(shape.mesh, this.polySelMode, this.polySel);
    if (info.vertIndices.length < 2) {
      this._toast('Select 2+ vertices (or an edge/face) to Merge');
      return;
    }
    const testMesh = clonePolyMesh(shape.mesh);
    const res = mergeVertsToCenter(testMesh, info.vertIndices);
    if (!res) return;
    this._pushUndo();
    shape.mesh = testMesh;
    this.polySelMode = 'vert';
    this.polySel = res.mergedVertIdx >= 0 ? new Set([res.mergedVertIdx]) : new Set();
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast('Merged vertices to center');
  }

  _polyConnectAction() {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh) return;
    if ((this.polySelMode !== 'vert' && this.polySelMode !== 'edge') || this.polySel.size < 2) {
      this._toast('Select 2+ vertices or edges (turn on +Sel) to Connect (F)');
      return;
    }
    const sel = [...this.polySel];
    const testMesh = clonePolyMesh(shape.mesh);
    const res = connectVertsOrEdges(testMesh, this.polySelMode, sel);
    if (!res) {
      this._toast('Select 2 verts on one face to split, or 2+ open boundary edges/verts to fill');
      return;
    }
    this._pushUndo();
    shape.mesh = testMesh;
    if (res.kind === 'fill' && res.newFaceIndices?.length) {
      this.polySelMode = 'face';
      this.polySel = new Set(res.newFaceIndices);
    } else {
      this._sanitizePolySelection();
    }
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    this._toast(res.kind === 'cut' ? 'Split face with new edge (J)' : 'Filled new face (F)');
  }

  _polyDeleteAction(forceHole = false) {
    if (this.polyModal) this._commitPolyModal(true);
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh || this.polySel.size === 0) {
      this._toast('Select face(s), edge(s), or vert(s) first');
      return;
    }

    if (this.polySelMode === 'face') {
      const faces = this._polyMirrorFaces(shape.mesh, [...this.polySel]);
      if (faces.length >= shape.mesh.faces.length) {
        this._toast('Cannot delete all faces of a mesh');
        return;
      }
      this._pushUndo();
      if (!deleteFaces(shape.mesh, faces)) return;
      this.polySel.clear();
      this._rebuildScene(CRISP_VOXEL, false);
      this._syncInspector();
      this._updatePolyUi();
      this._updateModeBanner();
      this._persistCurrentProject();
      this._toast(`Deleted ${faces.length} face${faces.length > 1 ? 's' : ''}`);
      return;
    }

    if (this.polySelMode === 'edge') {
      const eIds = this._polyMirrorEdges(shape.mesh, [...this.polySel]);
      if (!forceHole) {
        const testMesh = clonePolyMesh(shape.mesh);
        const res = dissolveEdges(testMesh, eIds);
        if (res) {
          this._pushUndo();
          shape.mesh = testMesh;
          this.polySel.clear();
          this._rebuildScene(CRISP_VOXEL, false);
          this._syncInspector();
          this._updatePolyUi();
          this._updateModeBanner();
          this._persistCurrentProject();
          this._toast('Dissolved edge(s) cleanly');
          return;
        }
      }
      const holeMesh = clonePolyMesh(shape.mesh);
      if (!deleteEdges(holeMesh, eIds)) {
        this._toast('Cannot delete those edges (would remove whole mesh)');
        return;
      }
      this._pushUndo();
      shape.mesh = holeMesh;
      this.polySel.clear();
      this._rebuildScene(CRISP_VOXEL, false);
      this._syncInspector();
      this._updatePolyUi();
      this._updateModeBanner();
      this._persistCurrentProject();
      this._toast('Deleted edges (opened hole)');
      return;
    }

    if (this.polySelMode === 'vert') {
      const vSet = this.polySymmetry ? expandSelectionMirrorX(shape.mesh, this.polySel) : new Set(this.polySel);
      const vIds = [...vSet];
      if (!forceHole) {
        const testMesh = clonePolyMesh(shape.mesh);
        const res = dissolveVerts(testMesh, vIds);
        if (res) {
          this._pushUndo();
          shape.mesh = testMesh;
          this.polySel.clear();
          this._rebuildScene(CRISP_VOXEL, false);
          this._syncInspector();
          this._updatePolyUi();
          this._updateModeBanner();
          this._persistCurrentProject();
          this._toast('Dissolved vertex cleanly');
          return;
        }
      }
      const holeMesh = clonePolyMesh(shape.mesh);
      if (!deleteVerts(holeMesh, vIds)) {
        this._toast('Cannot delete those vertices (would remove whole mesh)');
        return;
      }
      this._pushUndo();
      shape.mesh = holeMesh;
      this.polySel.clear();
      this._rebuildScene(CRISP_VOXEL, false);
      this._syncInspector();
      this._updatePolyUi();
      this._updateModeBanner();
      this._persistCurrentProject();
      this._toast('Deleted vertices (opened hole)');
    }
  }

  _buildPolyEditOverlay() {
    if (this.tool !== 'poly') return null;
    const shape = this._getActivePolyTarget();
    if (!shape || !shape.mesh) return null;
    this._sanitizePolySelection();
    let extrudeHandle = null;
    if (!this.polyModal && this.polySelMode === 'face' && this.polySel.size > 0 && this.gesture?.kind !== 'poly-xform') {
      const info = getSelectionInfo(shape.mesh, 'face', this.polySel);
      if (info.center && info.normal) {
        const origin = polyLocalToWorld(shape, info.center);
        const normal = polyLocalDirToWorld(shape, info.normal);
        const gizLen = buildMoveGizmo(origin, this.camera.dist).len;
        extrudeHandle = { origin, normal, len: gizLen * 1.08 };
      }
    }
    return {
      shape,
      mesh: shape.mesh,
      selMode: this.polySelMode,
      selSet: this.polySel,
      extrudeHandle
    };
  }

  _beginPolyPointerDown(e) {
    const w2s = (x, y, z) => this._worldToScreen(x, y, z);

    // 0A. Two-Hand Left-Thumb Blender Chord held (E / G / S / R): drag ANYWHERE on screen right away!
    if (this.polyChordHeld) {
      if (this.polySel.size === 0) {
        // Zero-friction mobile magic: if nothing selected yet, auto-pick element right under finger!
        this._pickPolyElement(e.clientX, e.clientY, false);
      }
      if (this._startPolyModal(this.polyChordHeld, true)) {
        this.polyChordUsed = true;
        const m = this.polyModal;
        const centerSc = m.centerW ? w2s(m.centerW[0], m.centerW[1], m.centerW[2]) : null;
        this.gesture = {
          kind: 'poly-modal',
          shapeId: m.shapeId,
          startX: e.clientX,
          startY: e.clientY,
          prevX: e.clientX,
          prevY: e.clientY,
          startVal: Array.isArray(m.value) ? [...m.value] : m.value,
          accumDeg: m.op === 'rotate' ? m.value : 0,
          centerSc,
          basis: this._cameraBasis(),
          moved: false,
          samples: []
        };
        return;
      }
    }

    // 0B. Active Modal Operation (from button tap or E/G/S/R/I/B/K): drag anywhere to dial, OR quick-tap next element to commit & chain!
    if (this.polyModal) {
      const m = this.polyModal;
      const shape = this.shapes.find(s => s.id === m.shapeId);
      if (shape && m.op === 'rotate' && m.value === 0) {
        const fwdLoc = worldDeltaToPolyLocal(shape, this._cameraBasis().forward);
        const fl = Math.hypot(fwdLoc[0], fwdLoc[1], fwdLoc[2]) || 1;
        m.camFwdLocal = [fwdLoc[0] / fl, fwdLoc[1] / fl, fwdLoc[2] / fl];
      }
      const centerSc = m.centerW ? w2s(m.centerW[0], m.centerW[1], m.centerW[2]) : null;
      this.gesture = {
        kind: 'poly-modal',
        shapeId: m.shapeId,
        startX: e.clientX,
        startY: e.clientY,
        prevX: e.clientX,
        prevY: e.clientY,
        startVal: Array.isArray(m.value) ? [...m.value] : m.value,
        accumDeg: m.op === 'rotate' ? m.value : 0,
        centerSc,
        basis: this._cameraBasis(),
        moved: false,
        samples: []
      };
      return;
    }

    const overlay = this._buildPolyEditOverlay();

    // 1. Check golden Normal Extrude handle tip (pull any selected face right out!)
    if (overlay && overlay.extrudeHandle) {
      const eh = overlay.extrudeHandle;
      const tip = [
        eh.origin[0] + eh.normal[0] * eh.len,
        eh.origin[1] + eh.normal[1] * eh.len,
        eh.origin[2] + eh.normal[2] * eh.len
      ];
      const sc = w2s(tip[0], tip[1], tip[2]);
      if (sc && Math.hypot(sc.x - e.clientX, sc.y - e.clientY) <= 30) {
        this.gesture = {
          kind: 'poly-extrude',
          shapeId: overlay.shape.id,
          selFaces: [...this.polySel],
          startX: e.clientX,
          startY: e.clientY,
          originW: eh.origin,
          normalW: eh.normal,
          moved: false,
          extruded: false,
          capVerts: null,
          startVerts: null,
          localNormal: null
        };
        return;
      }
    }

    // 2. Check 3D Element Transform Gizmo (Move / Scale / Rotate selected verts/edges/faces)
    if (overlay && this.polySel.size > 0) {
      const info = getSelectionInfo(overlay.mesh, this.polySelMode, this.polySel);
      if (info.vertIndices.length > 0 && info.center) {
        const centerW = polyLocalToWorld(overlay.shape, info.center);
        let gizmoAxis = null;
        if (this.polyGizmoMode === 'move') gizmoAxis = hitTestMoveGizmo(e.clientX, e.clientY, centerW, this.camera.dist, w2s);
        else if (this.polyGizmoMode === 'scale') gizmoAxis = hitTestSizeGizmo(e.clientX, e.clientY, centerW, this.camera.dist, w2s);
        else if (this.polyGizmoMode === 'rotate') gizmoAxis = hitTestRotateGizmo(e.clientX, e.clientY, centerW, this.camera.dist, w2s);

        if (gizmoAxis) {
          const primarySet = new Set(info.vertIndices);
          const allSet = this.polySymmetry ? expandSelectionMirrorX(overlay.mesh, primarySet) : primarySet;
          const mirrorOnly = new Set();
          for (const vi of allSet) {
            if (!primarySet.has(vi)) mirrorOnly.add(vi);
          }
          const startVerts = new Map();
          for (const vi of allSet) startVerts.set(vi, [...overlay.mesh.verts[vi]]);

          this.gesture = {
            kind: 'poly-xform',
            mode: this.polyGizmoMode,
            shapeId: overlay.shape.id,
            gizmoAxis,
            startX: e.clientX,
            startY: e.clientY,
            centerW,
            centerL: [...info.center],
            primaryVerts: [...primarySet],
            mirrorVerts: [...mirrorOnly],
            startVerts,
            basis: this._cameraBasis(),
            startRay: this._screenRay(e.clientX, e.clientY),
            moved: false,
            pushedUndo: false
          };
          return;
        }
      }
    }

    // 3. Default: Orbit on drag, Select element (or auto-convert block!) on crisp tap
    this.gesture = {
      kind: 'orbit',
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      startYaw: this.camera.yaw,
      startPitch: this.camera.pitch,
      orbitLock: 'none'
    };
  }

  _movePolyGesture(e) {
    const g = this.gesture;
    if (!g) return;
    const shape = this.shapes.find(s => s.id === g.shapeId);
    if (!shape || !shape.mesh) return;
    const dx = e.clientX - g.startX;
    const dy = e.clientY - g.startY;
    if (Math.hypot(dx, dy) > 4) g.moved = true;
    if (!g.moved) return;

    const w2s = (x, y, z) => this._worldToScreen(x, y, z);

    if (g.kind === 'poly-modal') {
      const m = this.polyModal;
      if (!m) return;
      let nextVal = m.value;

      if (m.op === 'extrude') {
        const dirW = m.axis === 'x' ? [1, 0, 0] : (m.axis === 'y' ? [0, 1, 0] : (m.axis === 'z' ? [0, 0, 1] : m.normalW));
        const speed = this.camera.dist * 0.0028;
        const delta = projectAxisDragDelta(dirW, m.originW, dx, dy, w2s, speed);
        let dist = g.startVal + delta;
        if (this.snap) dist = Math.round(dist * 50) / 50; // Clean 1mm precision steps
        nextVal = dist;
      } else if (m.op === 'move') {
        const speed = this.camera.dist * 0.0026;
        let wx = 0, wy = 0, wz = 0;
        if (m.axis === 'x' || m.axis === 'y' || m.axis === 'z') {
          const dir = m.axis === 'x' ? [1, 0, 0] : (m.axis === 'y' ? [0, 1, 0] : [0, 0, 1]);
          const amt = projectAxisDragDelta(dir, m.centerW, dx, dy, w2s, speed * 1.15);
          wx = dir[0] * amt; wy = dir[1] * amt; wz = dir[2] * amt;
        } else {
          const b = g.basis;
          wx = b.right[0] * dx * speed - b.up[0] * dy * speed;
          wy = b.right[1] * dx * speed - b.up[1] * dy * speed;
          wz = b.right[2] * dx * speed - b.up[2] * dy * speed;
        }
        let vx = g.startVal[0] + wx;
        let vy = g.startVal[1] + wy;
        let vz = g.startVal[2] + wz;
        if (this.snap) {
          vx = Math.round(vx * 50) / 50;
          vy = Math.round(vy * 50) / 50;
          vz = Math.round(vz * 50) / 50;
        }
        nextVal = [vx, vy, vz];
      } else if (m.op === 'scale') {
        // Exponential scaling: shrinking to 50% takes the exact same comfortable travel as growing to 200%!
        let f = clamp(g.startVal * Math.exp((dx - dy * 0.45) * 0.0062), 0.08, 4.5);
        if (this.snap) f = Math.round(f * 100) / 100;
        nextVal = f;
      } else if (m.op === 'rotate') {
        let deg;
        if (m.axis === 'x' || m.axis === 'y' || m.axis === 'z') {
          deg = g.startVal + projectRingDragDegrees(m.axis, m.centerW, g.startX, g.startY, e.clientX, e.clientY, w2s, this.camera.eye);
        } else if (g.centerSc && Math.hypot(g.startX - g.centerSc.x, g.startY - g.centerSc.y) >= 24) {
          const a0 = Math.atan2(g.prevY - g.centerSc.y, g.prevX - g.centerSc.x);
          const a1 = Math.atan2(e.clientY - g.centerSc.y, e.clientX - g.centerSc.x);
          let da = a1 - a0;
          if (da > Math.PI) da -= Math.PI * 2;
          if (da < -Math.PI) da += Math.PI * 2;
          g.accumDeg += (da * 180) / Math.PI;
          deg = g.accumDeg;
        } else {
          deg = g.startVal + dx * 0.65;
        }
        if (this.snap) deg = Math.round(deg / 5) * 5;
        nextVal = deg;
      } else if (m.op === 'inset') {
        nextVal = clamp(Math.round((g.startVal + (dx - dy * 0.35) * 0.0030) * 100) / 100, 0.04, 0.86);
      } else if (m.op === 'bevel') {
        nextVal = clamp(Math.round((g.startVal + (dx - dy * 0.35) * 0.0014) * 1000) / 1000, 0.015, 0.38);
      } else if (m.op === 'loop') {
        nextVal = clamp(Math.round((g.startVal + (dx - dy * 0.35) * 0.0026) * 100) / 100, 0.08, 0.92);
      }

      g.prevX = e.clientX;
      g.prevY = e.clientY;
      g.samples.push({
        t: performance.now(),
        x: e.clientX,
        y: e.clientY,
        delta: Array.isArray(nextVal) ? [...nextVal] : nextVal,
        snapped: false
      });
      if (g.samples.length > 14) g.samples.shift();

      this._applyPolyModalValue(nextVal);
      return;
    }

    if (g.kind === 'poly-extrude') {
      if (!g.extruded) {
        this._pushUndo();
        const faces = this._polyMirrorFaces(shape.mesh, g.selFaces);
        const res = extrudeFaces(shape.mesh, faces, 0);
        if (!res) return;
        this.polySel = new Set(res.newFaceIndices);
        const capInfo = getSelectionInfo(shape.mesh, 'face', this.polySel);
        const startVerts = new Map();
        for (const vi of capInfo.vertIndices) startVerts.set(vi, [...shape.mesh.verts[vi]]);
        const locN = worldDeltaToPolyLocal(shape, g.normalW);
        const nLen = Math.hypot(locN[0], locN[1], locN[2]) || 1;
        g.capVerts = capInfo.vertIndices;
        g.startVerts = startVerts;
        g.localNormal = [locN[0] / nLen, locN[1] / nLen, locN[2] / nLen];
        g.extruded = true;
      }
      const speed = this.camera.dist * 0.0028;
      let amt = projectAxisDragDelta(g.normalW, g.originW, dx, dy, w2s, speed);
      if (this.snap) amt = Math.round(amt * 50) / 50; // 1mm crisp steps!
      // Convert world distance along normal into local units
      const locVec = worldDeltaToPolyLocal(shape, [g.normalW[0] * amt, g.normalW[1] * amt, g.normalW[2] * amt]);
      for (const vi of g.capVerts) {
        const sv = g.startVerts.get(vi);
        if (!sv) continue;
        shape.mesh.verts[vi][0] = sv[0] + locVec[0];
        shape.mesh.verts[vi][1] = sv[1] + locVec[1];
        shape.mesh.verts[vi][2] = sv[2] + locVec[2];
      }
      this.renderer.syncPolyMeshes(this.shapes);
      const mm = Math.round(amt * 50 * 10) / 10;
      this._updateCoordPill(`Extrude ${mm >= 0 ? '+' : ''}${mm} mm`, true);
      return;
    }

    if (g.kind === 'poly-xform') {
      if (!g.pushedUndo) {
        this._pushUndo();
        g.pushedUndo = true;
      }
      const ax = g.gizmoAxis;

      if (g.mode === 'move') {
        const speed = this.camera.dist * 0.0026;
        let wx = 0, wy = 0, wz = 0;
        if (ax === 'x' || ax === 'y' || ax === 'z') {
          const dir = ax === 'x' ? [1, 0, 0] : (ax === 'y' ? [0, 1, 0] : [0, 0, 1]);
          const amt = projectAxisDragDelta(dir, g.centerW, dx, dy, w2s, speed * 1.15);
          wx = dir[0] * amt; wy = dir[1] * amt; wz = dir[2] * amt;
        } else if (ax === 'xz') {
          [wx, wy, wz] = projectFloorPlaneDelta(g.centerW, g.startRay, this._screenRay(e.clientX, e.clientY), g.basis, dx, this.camera.dist);
        }
        if (this.snap) {
          wx = Math.round(wx * 50) / 50;
          wy = Math.round(wy * 50) / 50;
          wz = Math.round(wz * 50) / 50;
        }
        const dl = worldDeltaToPolyLocal(shape, [wx, wy, wz]);
        for (const vi of g.primaryVerts) {
          const sv = g.startVerts.get(vi);
          const pinX = this.polySymmetry && Math.abs(sv[0]) < 0.012;
          shape.mesh.verts[vi][0] = pinX ? 0 : sv[0] + dl[0];
          shape.mesh.verts[vi][1] = sv[1] + dl[1];
          shape.mesh.verts[vi][2] = sv[2] + dl[2];
        }
        for (const vi of g.mirrorVerts) {
          const sv = g.startVerts.get(vi);
          shape.mesh.verts[vi][0] = sv[0] - dl[0];
          shape.mesh.verts[vi][1] = sv[1] + dl[1];
          shape.mesh.verts[vi][2] = sv[2] + dl[2];
        }
        this._updateCoordPill(`Move ${ax.toUpperCase()} · ${Math.round(wx * 50)}, ${Math.round(wy * 50)}, ${Math.round(wz * 50)} mm`, true);
      } else if (g.mode === 'scale') {
        const dir = ax === 'x' ? [1, 0, 0] : (ax === 'y' ? [0, 1, 0] : [0, 0, 1]);
        const amt = projectAxisDragDelta(dir, g.centerW, dx, dy, w2s, 0.006);
        const f = clamp(1 + amt * 1.4, 0.05, 5.0);
        const sxF = ax === 'x' ? f : 1;
        const syF = ax === 'y' ? f : 1;
        const szF = ax === 'z' ? f : 1;
        const [cx, cy, cz] = g.centerL;
        for (const vi of g.primaryVerts) {
          const sv = g.startVerts.get(vi);
          shape.mesh.verts[vi][0] = cx + (sv[0] - cx) * sxF;
          shape.mesh.verts[vi][1] = cy + (sv[1] - cy) * syF;
          shape.mesh.verts[vi][2] = cz + (sv[2] - cz) * szF;
        }
        for (const vi of g.mirrorVerts) {
          const sv = g.startVerts.get(vi);
          shape.mesh.verts[vi][0] = -cx + (sv[0] + cx) * sxF;
          shape.mesh.verts[vi][1] = cy + (sv[1] - cy) * syF;
          shape.mesh.verts[vi][2] = cz + (sv[2] - cz) * szF;
        }
        this._updateCoordPill(`Scale ${ax.toUpperCase()} · ${Math.round(f * 100)}%`, true);
      } else if (g.mode === 'rotate') {
        let deg = projectRingDragDegrees(ax, g.centerW, g.startX, g.startY, e.clientX, e.clientY, w2s, this.camera.eye);
        if (this.snap) deg = Math.round(deg / 15) * 15;
        const rx = ax === 'x' ? deg : 0;
        const ry = ax === 'y' ? deg : 0;
        const rz = ax === 'z' ? deg : 0;
        const rm = eulerToMat3(rx, ry, rz);
        const rmMir = eulerToMat3(rx, -ry, -rz);
        const [cx, cy, cz] = g.centerL;
        for (const vi of g.primaryVerts) {
          const sv = g.startVerts.get(vi);
          const ox = sv[0] - cx, oy = sv[1] - cy, oz = sv[2] - cz;
          shape.mesh.verts[vi][0] = cx + rm[0] * ox + rm[1] * oy + rm[2] * oz;
          shape.mesh.verts[vi][1] = cy + rm[3] * ox + rm[4] * oy + rm[5] * oz;
          shape.mesh.verts[vi][2] = cz + rm[6] * ox + rm[7] * oy + rm[8] * oz;
        }
        for (const vi of g.mirrorVerts) {
          const sv = g.startVerts.get(vi);
          const ox = sv[0] + cx, oy = sv[1] - cy, oz = sv[2] - cz;
          shape.mesh.verts[vi][0] = -cx + rmMir[0] * ox + rmMir[1] * oy + rmMir[2] * oz;
          shape.mesh.verts[vi][1] = cy + rmMir[3] * ox + rmMir[4] * oy + rmMir[5] * oz;
          shape.mesh.verts[vi][2] = cz + rmMir[6] * ox + rmMir[7] * oy + rmMir[8] * oz;
        }
        this._updateCoordPill(`Turn ${ax.toUpperCase()} · ${Math.round(deg)}°`, true);
      }
      this.renderer.syncPolyMeshes(this.shapes);
    }
  }

  _finishPolyGesture() {
    const g = this.gesture;
    if (!g) return;
    if (g.kind === 'poly-modal') {
      const m = this.polyModal;
      if (!m) return;
      if (!g.moved && !m.fromChord) {
        // Zero-overhead chaining: quick-tapping the next face/edge/vert commits current op & selects the new element!
        this._commitPolyModal(true);
        this._pickPolyElement(g.startX, g.startY, this.polyMultiSelect || this.polyMultiHeld);
        return;
      }
      if (g.moved && g.samples?.length >= 2) {
        // Lift-off drift protection: cancel finger-peel jolt right as thumb leaves glass!
        const stabilized = resolveLiftOffPose(g.samples, performance.now());
        if (stabilized) this._applyPolyModalValue(stabilized.delta);
      }
      if (m.applied) {
        this._rebuildScene(CRISP_VOXEL, false);
        this._syncInspector();
        this._persistCurrentProject();
      }
      if (m.fromChord && !this.polyChordHeld) {
        this._commitPolyModal(false);
      }
      return;
    }
    if (g.kind === 'poly-extrude' && !g.extruded) {
      // Quick tap on the gold Extrude diamond opens live Modal Extrude!
      this._startPolyModal('extrude', false);
      return;
    }
    this._updateCoordPill();
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updatePolyUi();
    this._updateModeBanner();
    this._persistCurrentProject();
  }

  _pickPolyElement(clientX, clientY, additive = false) {
    let shape = this._getActivePolyTarget();
    const ray = this._screenRay(clientX, clientY);
    const w2s = (x, y, z) => this._worldToScreen(x, y, z);

    // If user tapped a non-poly primitive in Poly mode (e.g. Starter Block), seamlessly auto-convert it!
    if (!shape) {
      const hit = raycastShapesDirect(this.mesher.compiledShapes, ray.origin, ray.dir);
      if (hit) {
        const hitShape = this.shapes.find(s => s.id === hit.shapeId && s.visible && !s.locked);
        if (this._isPolyConvertible(hitShape)) {
          shape = this._convertSelectedToPoly(hitShape, false);
        }
      }
      if (!shape) return;
    }

    const mesh = shape.mesh;
    if (!mesh || !mesh.faces?.length) return;

    let hitIdx = -1;
    let isEdgeLoop = false;

    if (this.polySelMode === 'vert') {
      hitIdx = hitTestPolyVertex(shape, mesh, clientX, clientY, w2s, this.camera.eye, 26);
    } else if (this.polySelMode === 'edge') {
      hitIdx = hitTestPolyEdge(shape, mesh, clientX, clientY, w2s, this.camera.eye, 20);
      if (hitIdx >= 0) {
        const now = performance.now();
        if (this._lastPolyEdgeTap.idx === hitIdx && (now - this._lastPolyEdgeTap.time) < 380) {
          isEdgeLoop = true;
          this._lastPolyEdgeTap = { idx: -1, time: 0 };
        } else {
          this._lastPolyEdgeTap = { idx: hitIdx, time: now };
        }
      }
    } else {
      const hit = raycastPolyMesh(shape, mesh, ray.origin, ray.dir);
      if (hit) hitIdx = hit.faceIdx;
    }

    if (hitIdx < 0) {
      // Check if user tapped a DIFFERENT poly shape in the scene to switch editing to it!
      let otherPoly = null, bestD = Infinity;
      for (const s of this.shapes) {
        if (s === shape || !s.visible || s.locked || s.type !== 'mesh' || !s.mesh) continue;
        const h = raycastPolyMesh(s, s.mesh, ray.origin, ray.dir);
        if (h && h.dist < bestD) { bestD = h.dist; otherPoly = { shape: s, faceIdx: h.faceIdx }; }
      }
      if (otherPoly) {
        this.selectedIds = new Set([otherPoly.shape.id]);
        this.polySel = this.polySelMode === 'face' ? new Set([otherPoly.faceIdx]) : new Set();
        this._syncInspector();
        this._updatePolyUi();
        this._updateModeBanner();
        return;
      }
      if (!additive) {
        this.polySel.clear();
        this._updatePolyUi();
        this._updateModeBanner();
      }
      return;
    }

    if (isEdgeLoop) {
      const loopIds = findEdgeLoop(mesh, hitIdx);
      if (!additive) this.polySel.clear();
      for (const id of loopIds) this.polySel.add(id);
      this._toast(`Selected Edge Loop (${loopIds.length} edges)`);
    } else if (additive) {
      if (this.polySel.has(hitIdx)) this.polySel.delete(hitIdx);
      else this.polySel.add(hitIdx);
    } else {
      this.polySel = new Set([hitIdx]);
    }
    this._updatePolyUi();
    this._updateModeBanner();
  }

  // ---------- Volumetric Clay Sculpting Mode ----------
  _defaultClayRes() {
    return this.uiPrefs?.defaultClayRes === 128 ? HIRES_CLAY_RES : DEFAULT_CLAY_RES;
  }

  _addClayBall() {
    this._pushUndo();
    const existingIds = this._existingIdSet();
    const vol = createClayBallVolume(0.52, this._defaultClayRes());
    registerClayVolume(vol);
    saveClayToIDB(vol);

    const shape = createShape({
      name: 'Sculpt Clay',
      type: 'clay',
      op: 'add',
      pos: [0, 0.56, 0],
      scale: [1, 1, 1],
      round: 0,
      blend: 0.04,
      color: '#D87344',
      roughness: 0.44,
      metallic: 0.03,
      clay: { id: vol.id, res: vol.res, half: [...vol.half] }
    }, existingIds);

    this.shapes.push(shape);
    this.selectedIds = new Set([shape.id]);
    this._rebuildScene(CRISP_VOXEL, false);
    this.setTool('sculpt');
    this._syncInspector();
    this._persistCurrentProject();
    const goal = this._computeFrameGoal(true);
    this._animateCameraTo({ target: goal.target, dist: goal.dist }, 220);
    this._toast('Added Sculpt Clay · Drag surface to sculpt');
  }

  _bakeToClay(bakeAll = false) {
    const sourceShapes = bakeAll
      ? this.shapes.filter(s => s.visible)
      : this.getSelectedList().filter(s => s.visible);
    if (sourceShapes.length === 0) {
      this._toast('Select a part to bake first');
      return;
    }
    const compiled = sourceShapes.map(compileShape).filter(s => s.visible);
    if (!compiled.some(s => s.op === 'add')) {
      this._toast('Need at least one Solid part to bake');
      return;
    }

    this._pushUndo();
    const t0 = performance.now();
    const { vol, center } = bakeShapesToClayVolume(compiled, evalSceneDist, this._defaultClayRes(), 0.34);
    registerClayVolume(vol);
    saveClayToIDB(vol);

    const primary = sourceShapes.find(s => s.op === 'add') || sourceShapes[0];
    const bakedIds = new Set(sourceShapes.map(s => s.id));
    const remaining = this.shapes.filter(s => !bakedIds.has(s.id));
    const existingIds = new Set(remaining.map(s => s.id));

    const clayShape = createShape({
      name: bakeAll ? 'Sculpted Model' : `${primary.name} Clay`,
      type: 'clay',
      op: 'add',
      pos: center,
      scale: [1, 1, 1],
      round: 0,
      blend: 0.04,
      color: primary.color || '#D87344',
      roughness: primary.roughness ?? 0.44,
      metallic: primary.metallic ?? 0.03,
      clay: { id: vol.id, res: vol.res, half: [...vol.half] }
    }, existingIds);

    this.shapes = [...remaining, clayShape];
    this.selectedIds = new Set([clayShape.id]);
    this._rebuildScene(CRISP_VOXEL, false);
    this.setTool('sculpt');
    this._syncInspector();
    this._persistCurrentProject();
    this._toast(`Baked to 96³ Clay (${Math.round(performance.now() - t0)}ms) · Drag to sculpt`);
  }

  _upgradeClayHiRes() {
    const shape = this._getActiveClayTarget();
    if (!shape) return;
    const vol = getClayVolume(shape.clay?.id);
    if (!vol) return;
    if (vol.res >= HIRES_CLAY_RES) {
      this._toast('Already at High Detail (128³)');
      return;
    }
    const t0 = performance.now();
    const beforeBytes = encodeClayBinary(vol);
    const nextVol = resampleClayVolume(vol, HIRES_CLAY_RES);
    registerClayVolume(nextVol);
    shape.clay = { id: nextVol.id, res: nextVol.res, half: [...nextVol.half] };
    const afterBytes = encodeClayBinary(nextVol);
    this._recordBrushStep(nextVol, { kind: 'clay-full', clayId: nextVol.id, shapeId: shape.id, beforeBytes, afterBytes });
    this._rebuildScene(CRISP_VOXEL, false);
    this._updateSculptUi();
    this._toast(`Upgraded clay to 128³ Hi-Res (${Math.round(performance.now() - t0)}ms)`);
  }

  _flashSculptPreviewCursor() {
    const shape = this._getActiveClayTarget();
    if (!shape) return;
    const vol = getClayVolume(shape.clay?.id);
    if (!vol) return;
    const compiled = compileShape(shape);
    const dir = [
      shape.pos[0] - this.camera.eye[0],
      shape.pos[1] - this.camera.eye[1],
      shape.pos[2] - this.camera.eye[2]
    ];
    const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
    const hit = raycastScene([compiled], this.camera.eye, [dir[0] / len, dir[1] / len, dir[2] / len], Math.max(35, this.camera.dist * 3.5));
    if (!hit || !hit.hit) return;
    const lp = worldPointToClayLocal(shape, hit.hit);
    const ln = sampleClayNormalLocal(vol, lp[0], lp[1], lp[2]);
    this.sculptCursor = this._buildSculptCursorFromHit({
      shape,
      worldPos: hit.hit,
      worldNormal: hit.normal || ln,
      localPos: lp,
      localNormal: ln
    });
    clearTimeout(this._sculptPreviewTimer);
    this._sculptPreviewTimer = setTimeout(() => {
      if (!this.gesture || this.gesture.kind !== 'sculpt') this.sculptCursor = null;
    }, 650);
  }

  _hitAnyVisibleClay(clientX, clientY, hit = this._raycastVisibleSurface(clientX, clientY)) {
    if (!hit) return null;
    const shape = this.shapes.find(s => s.id === hit.shapeId);
    if (shape?.type !== 'clay' || shape.locked) return null;
    const vol = getClayVolume(shape.clay?.id);
    if (!vol) return null;
    const compiled = this.mesher.compiledShapes.find(c => c.id === shape.id) || compileShape(shape);
    const localPos = worldPointToClayLocal(shape, hit.hit);
    return {
      shape, vol, compiled, dist: hit.dist, worldPos: hit.hit, worldNormal: hit.normal,
      localPos, localNormal: sampleClayNormalLocal(vol, ...localPos)
    };
  }

  _autoBakeShapeOnTouch(targetShape) {
    if (!targetShape || targetShape.type === 'clay' || targetShape.op !== 'add') return null;
    // Respect 2-slot GPU clay budget so sculpting always stays on the fast WebGL2 raymarcher!
    const liveClayIds = new Set(
      this.shapes.filter(s => s.visible && s.type === 'clay' && s.clay?.id && getClayVolume(s.clay.id)).map(s => s.clay.id)
    );
    if (liveClayIds.size >= 2) {
      this._toast('Max 2 live clay parts — tap Merge All to combine');
      return null;
    }

    this._pushUndo();
    const compiled = [compileShape(targetShape)];
    const { vol, center } = bakeShapesToClayVolume(compiled, evalSceneDist, this._defaultClayRes(), 0.34);
    registerClayVolume(vol);
    saveClayToIDB(vol);

    const idx = this.shapes.findIndex(s => s.id === targetShape.id);
    const existingIds = new Set(this.shapes.filter(s => s.id !== targetShape.id).map(s => s.id));
    const clayShape = createShape({
      name: targetShape.name,
      type: 'clay',
      op: 'add',
      pos: center,
      scale: [1, 1, 1],
      round: 0,
      blend: targetShape.blend ?? 0.04,
      color: targetShape.color || '#D87344',
      roughness: targetShape.roughness ?? 0.44,
      metallic: targetShape.metallic ?? 0.03,
      clay: { id: vol.id, res: vol.res, half: [...vol.half] }
    }, existingIds);

    if (idx >= 0) this.shapes.splice(idx, 1, clayShape);
    else this.shapes.push(clayShape);

    this.selectedIds = new Set([clayShape.id]);
    this._rebuildScene(CRISP_VOXEL, false);
    this._syncInspector();
    this._updateSculptUi();
    this._updateModeBanner();
    this._persistCurrentProject();
    return clayShape;
  }

  _syncClayOccIfNeeded(vol) {
    if (!vol || !vol.occDirty) return;
    vol.occDirty = false;
    const compiled = this.shapes.map(compileShape).filter(s => s.visible);
    this.mesher.compiledShapes = compiled;
    if (this.renderer.useRaymarch) {
      this.renderer.syncRaymarchScene(compiled);
    }
  }

  // Live Mid-Stroke Auto-Expand: proactively expands clay space BEFORE brush/grab can EVER touch the 2-voxel wall!
  // Resamples BOTH vol.data AND startData in lockstep so Grab/Stamp/Build drag infinitely outward with zero flat cutoff!
  _ensureClayRoomLive(g, ptLocal, radius, shapeScale = null) {
    if (!g || !g.vol || !ptLocal) return false;
    const vol = g.vol;
    const half = vol.half[0];
    if (half >= 7.8) return false;
    // Leave full brush radius + 5-voxel guard cushion so outer brush halo NEVER touches the 2-voxel wall!
    const reach = Math.max(...ptLocal.map((value, axis) => {
      const s = shapeScale ? Math.max(0.02, Math.abs(shapeScale[axis])) : 1;
      return Math.abs(value) + radius / s;
    }));
    if (reach < half - vol.voxelStep * 4.5) return false;

    const oldHalf = half;
    if (!g.originalGrid && g.startData) {
      g.originalGrid = { res: vol.res, half: [...vol.half], voxelStep: vol.voxelStep, data: g.startData };
    }
    const grow = Math.max(1.22, (reach + vol.voxelStep * 5.5) / oldHalf);
    if (!expandClayVolume(vol, grow, 8.0)) return false;

    if (g.startData) {
      // Keep the original Float32 stroke snapshot for exact cancellation on its native grid.
      this._sculptStartBuf = resampleFieldToHalf(g.startData, vol.res, oldHalf, vol.half[0]);
      g.startData = this._sculptStartBuf;
      if (g.grabSession || g.stampSession) {
        // Critical: Grab & Stamp evaluate every frame against stroke-start startData.
        // Reset vol.data cleanly to the resampled startData so stale mid-stroke clay is NEVER baked in
        // when lastBox0/lastBox1 are cleared (prevents sliced 90-deg ghost box cutouts on sweeping drags!).
        vol.data.set(g.startData);
        recomputeClayOccBounds(vol);
        vol.version++;
      }
      if (g.grabSession) {
        g.grabSession.startData = g.startData;
        const maxAxisScale = Math.max(...g.grabSession.axisScale);
        // Only intervene past true sub-voxel invisibility (1.25*h, i.e. >240mm on 96^3 / >320mm on 128^3)
        // so every Size slider value (3mm-26mm) stays distinct and honest everywhere!
        g.grabSession.radius = Math.max(this.sculptRadius, vol.voxelStep * maxAxisScale * 1.25);
        g.grabSession.lastBox0 = null;
        g.grabSession.lastBox1 = null;
      }
      if (g.stampSession) {
        g.stampSession.startData = g.startData;
        g.stampSession.lastBox0 = null;
        g.stampSession.lastBox1 = null;
      }
    }
    if (g.shape?.clay) g.shape.clay.half = [...vol.half];
    g.expandedThisStroke = true;
    g.totalDirty = null;
    this._rebuildScene(CRISP_VOXEL, false);
    g.compiled = this.mesher.compiledShapes.find(c => c.id === g.shape.id) || compileShape(g.shape);
    return true;
  }

  _buildSculptCursorFromHit(hit, radiusOverride = null, stampAngle = null) {
    const rad = radiusOverride != null ? radiusOverride : this.sculptRadius;
    const cursor = {
      brush: this.sculptBrush,
      pos: hit.worldPos,
      normal: hit.worldNormal || [0, 1, 0],
      radius: rad,
      stampAngle,
      mirrorPos: null,
      mirrorNormal: null
    };
    if (this.sculptSymmetry && hit.shape && hit.localPos) {
      const mLocal = [-hit.localPos[0], hit.localPos[1], hit.localPos[2]];
      cursor.mirrorPos = clayLocalPointToWorld(hit.shape, mLocal);
      const m = eulerToMat3(hit.shape.rot[0], hit.shape.rot[1], hit.shape.rot[2]);
      const n = cursor.normal;
      const alongX = n[0] * m[0] + n[1] * m[3] + n[2] * m[6];
      cursor.mirrorNormal = [
        n[0] - 2 * alongX * m[0], n[1] - 2 * alongX * m[3], n[2] - 2 * alongX * m[6]
      ];
    }
    return cursor;
  }

  _beginSculptStroke(clientX, clientY) {
    const surface = this._raycastVisibleSurface(clientX, clientY);
    if (!surface) return false;
    let hit = this._hitAnyVisibleClay(clientX, clientY, surface);
    if (!hit) {
      const target = this.shapes.find(s => s.id === surface.shapeId);
      if (!target || target.locked || target.type === 'clay' || target.op !== 'add') return false;
      const baked = this._autoBakeShapeOnTouch(target);
      if (!baked) return false;
      hit = this._hitAnyVisibleClay(clientX, clientY);
      if (hit?.shape.id !== baked.id) return false;
    }
    if (!this.selectedIds.has(hit.shape.id)) {
      this.selectedIds = new Set([hit.shape.id]);
      this._syncInspector();
      this._updateSculptUi();
    }

    clearTimeout(this._sculptPreviewTimer);

    const { shape, vol, compiled, worldPos, worldNormal, localPos, localNormal } = hit;
    const axisScale = shape.scale.map(s => Math.max(0.02, Math.abs(s)));
    const radius = this.sculptRadius;
    // Reuse a single Float32Array stroke snapshot buffer across strokes (zero 3.5-8.4 MB GC spikes!)
    if (!this._sculptStartBuf || this._sculptStartBuf.length !== vol.data.length) {
      this._sculptStartBuf = new Float32Array(vol.data.length);
    }
    this._sculptStartBuf.set(vol.data);
    const startData = this._sculptStartBuf;
    const activeAlpha = this._getActiveSculptAlpha();
    const isStamp = !!(activeAlpha && this.sculptAlphaMode === 'stamp');
    const g = {
      kind: 'sculpt',
      shape,
      vol,
      compiled,
      brush: this.sculptBrush,
      alpha: activeAlpha,
      alphaInvert: this.sculptAlphaInvert,
      axisScale,
      radius,
      lastLocal: localPos,
      lastScreen: [clientX, clientY],
      startHit: hit,
      startData,
      originalGrid: null,
      startOccHalf: vol.occHalf,
      startSpan: vol.actualSpan,
      expandedThisStroke: false,
      totalDirty: null,
      grabSession: null,
      grabPlane: null,
      stampSession: null,
      stampPlane: null,
      pendingPoints: [],
      moved: true
    };
    // Expand BEFORE even the initial tap dab if user clicked near the outer wall!
    const isGrab = g.brush === 'grab';
    this._ensureClayRoomLive(g, localPos, radius, axisScale);

    let cursorRadius = this.sculptRadius;
    let cursorStampAngle = null;

    if (isGrab) {
      const maxAxisScale = Math.max(...axisScale);
      const effectiveGrabR = Math.max(this.sculptRadius, vol.voxelStep * maxAxisScale * 1.25);
      g.grabSession = new GrabSession(vol, localPos, effectiveGrabR, this.sculptStrength, this.sculptSymmetry, g.startData, shape.scale);
      cursorRadius = effectiveGrabR;
      const basis = this._cameraBasis();
      g.grabPlane = { origin: [...worldPos], normal: basis.forward };
    } else if (isStamp) {
      g.stampSession = new AlphaStampSession(
        vol, localPos, localNormal, this.sculptBrush, activeAlpha,
        this.sculptStrength, this.sculptSymmetry, this.sculptAlphaInvert, g.startData, radius, axisScale
      );
      const basis = this._cameraBasis();
      const dotView = Math.abs(worldNormal[0] * basis.forward[0] + worldNormal[1] * basis.forward[1] + worldNormal[2] * basis.forward[2]);
      g.stampPlane = { origin: [...worldPos], normal: dotView > 0.25 ? [...worldNormal] : basis.forward };
      g.totalDirty = g.stampSession.update(localPos);
      if (g.totalDirty) {
        cursorRadius = g.totalDirty.stampR;
        cursorStampAngle = g.totalDirty.stampAngle;
        if (!this.renderer.updateClayRegion(vol.id, vol, g.totalDirty)) {
          this._rebuildScene(CRISP_VOXEL, false);
        }
        this._syncClayOccIfNeeded(vol);
      }
    } else {
      const alphaOpts = activeAlpha ? { alpha: activeAlpha, invert: this.sculptAlphaInvert } : null;
      g.totalDirty = applyBrushStroke(
        vol, this.sculptBrush, localPos, localPos, localNormal,
        radius, this.sculptStrength, this.sculptSymmetry, alphaOpts, axisScale
      );
      if (g.totalDirty && !this.renderer.updateClayRegion(vol.id, vol, g.totalDirty)) {
        this._rebuildScene(CRISP_VOXEL, false);
      }
      this._syncClayOccIfNeeded(vol);
    }

    this.sculptCursor = this._buildSculptCursorFromHit(hit, cursorRadius, cursorStampAngle);
    this.gesture = g;
    return true;
  }

  _queueSculptPoint(x, y) {
    const g = this.gesture;
    const points = g.pendingPoints;
    if (g.stampSession && Math.hypot(x - g.lastScreen[0], y - g.lastScreen[1]) >= 3) g.stampDragging = true;
    // Grab and anchored stamps regenerate a preview from the stroke-start field.
    // Surface brushes accumulate material along every pointer sample, including bends.
    if (g.grabSession || g.stampSession) points.length = 0;
    else if (!points.length && x === g.lastScreen[0] && y === g.lastScreen[1]) return;
    const last = points[points.length - 1];
    if (!last || last.x !== x || last.y !== y) points.push({ x, y });
  }

  _flushPendingSculptMove() {
    const g = this.gesture, points = g?.pendingPoints;
    if (!points?.length) return;
    const changedBoxes = [null, null];
    for (const pt of points) this._moveSculptStroke(pt.x, pt.y, changedBoxes);
    points.length = 0;
    this._uploadBrushBoxes(g, changedBoxes);
  }

  _uploadBrushBoxes(g, boxes) {
    if (!boxes[0]) return;
    const dirty = packTightDirtyBoxes(boxes[0], boxes[1]);
    if (!this.renderer.updateClayRegion(g.vol.id, g.vol, dirty)) this._rebuildScene(CRISP_VOXEL, false);
  }

  _brushSurfacePath(g, screen, previousScreen, endHit) {
    if (!g.lastLocal) return [endHit];
    const dx = screen[0] - previousScreen[0], dy = screen[1] - previousScreen[1];
    const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    let previous = clayLocalPointToWorld(g.shape, g.lastLocal);
    const span = distance(previous, endHit.hit);
    const pixels = Math.hypot(dx, dy);
    const probes = Math.max(1, Math.min(Math.ceil(pixels), Math.ceil(Math.max(pixels / 6, span / (1.5 * g.radius)))));
    const maxDepthStep = Math.max(g.radius * 2.5, span * 3 / probes);
    const path = [];
    let lastDab = previous;
    for (let i = 1; i <= probes; i++) {
      const hit = i === probes ? endHit : this._raycastVisibleSurface(previousScreen[0] + dx * i / probes, previousScreen[1] + dy * i / probes);
      if (hit?.shapeId !== g.shape.id || distance(hit.hit, previous) > maxDepthStep) {
        // Another part, a gap or a sudden depth change breaks this interpolation segment.
        g.lastLocal = null;
        return [endHit];
      }
      if (i === probes || (distance(lastDab, hit.hit) >= 1.5 * g.radius && distance(hit.hit, endHit.hit) > g.radius * 0.5)) {
        path.push(hit);
        lastDab = hit.hit;
      }
      previous = hit.hit;
    }
    return path;
  }

  _moveSculptStroke(clientX, clientY, frameBoxes = null) {
    const g = this.gesture;
    if (!g || g.kind !== 'sculpt') return;

    if (g.brush === 'grab' && g.grabSession && g.grabPlane) {
      const ray = this._screenRay(clientX, clientY);
      const worldPt = projectRayToPlane(ray.origin, ray.dir, g.grabPlane);
      if (!worldPt) return;
      const curLocal = worldPointToClayLocal(g.shape, worldPt);
      // Check actual Power-scaled clay tip (not raw cursor!) so half-extent never balloons 2x-3x on 50% Power drags!
      const p0 = g.grabSession.startLocal;
      const gain = g.grabSession.strength;
      const tipLocal = [
        p0[0] + (curLocal[0] - p0[0]) * gain,
        p0[1] + (curLocal[1] - p0[1]) * gain,
        p0[2] + (curLocal[2] - p0[2]) * gain
      ];
      this._ensureClayRoomLive(g, tipLocal, g.grabSession.radius, g.grabSession.axisScale);
      const dirty = g.grabSession.update(curLocal);
      g.totalDirty = unionVoxelBox(g.totalDirty, dirty);
      if (dirty && !this.renderer.updateClayRegion(g.vol.id, g.vol, dirty)) {
        this._rebuildScene(CRISP_VOXEL, false);
      }
      this._syncClayOccIfNeeded(g.vol);
      this.sculptCursor = this._buildSculptCursorFromHit({
        shape: g.shape,
        worldPos: clayLocalPointToWorld(g.shape, g.grabSession.tipLocal),
        worldNormal: g.grabPlane.normal,
        localPos: g.grabSession.tipLocal,
        localNormal: worldDirToClayLocal(g.shape, g.grabPlane.normal)
      }, g.grabSession.radius);
      return;
    }

    if (g.stampSession && g.stampPlane) {
      if (!g.stampDragging && Math.hypot(clientX - g.lastScreen[0], clientY - g.lastScreen[1]) < 3) return;
      g.stampDragging = true;
      const ray = this._screenRay(clientX, clientY);
      const worldPt = projectRayToPlane(ray.origin, ray.dir, g.stampPlane);
      if (!worldPt) return;
      const curLocal = worldPointToClayLocal(g.shape, worldPt);
      const placement = g.stampSession.placement(curLocal, true);
      this._ensureClayRoomLive(g, g.stampSession.centerLocal, placement.stampR, g.axisScale);
      const dirty = g.stampSession.update(curLocal, placement);
      g.totalDirty = unionVoxelBox(g.totalDirty, dirty);
      if (dirty && !this.renderer.updateClayRegion(g.vol.id, g.vol, dirty)) {
        this._rebuildScene(CRISP_VOXEL, false);
      }
      this._syncClayOccIfNeeded(g.vol);
      this.sculptCursor = this._buildSculptCursorFromHit(
        g.startHit,
        placement.stampR, placement.angle
      );
      return;
    }

    const previousScreen = g.lastScreen;
    g.lastScreen = [clientX, clientY];
    const hit = this._raycastVisibleSurface(clientX, clientY);
    if (hit?.shapeId !== g.shape.id) {
      // Resume with a fresh dab after the pointer crosses empty space or a foreground part.
      g.lastLocal = null;
      this.sculptCursor = null;
      return;
    }
    const alphaOpts = g.alpha ? { alpha: g.alpha, invert: g.alphaInvert } : null;
    const changedBoxes = frameBoxes || [null, null];
    const path = this._brushSurfacePath(g, g.lastScreen, previousScreen, hit);
    for (const contact of path) {
      const local = worldPointToClayLocal(g.shape, contact.hit);
      this._ensureClayRoomLive(g, local, g.radius, g.axisScale);
      const normal = sampleClayNormalLocal(g.vol, ...local);
      const dirty = applyBrushStroke(g.vol, g.brush, g.lastLocal || local, local, normal,
        g.radius, this.sculptStrength, this.sculptSymmetry, alphaOpts, g.axisScale);
      g.lastLocal = local;
      g.totalDirty = unionVoxelBox(g.totalDirty, dirty);
      if (dirty) dirty.boxes.forEach((box, i) => { changedBoxes[i] = unionVoxelBox(changedBoxes[i], box); });
    }
    if (!frameBoxes) this._uploadBrushBoxes(g, changedBoxes);
    this._syncClayOccIfNeeded(g.vol);
    this.sculptCursor = this._buildSculptCursorFromHit({
      shape: g.shape,
      worldPos: hit.hit,
      worldNormal: hit.normal,
      localPos: g.lastLocal
    }, g.radius);
  }

  _cancelSculptStroke() {
    const g = this.gesture;
    if (!g || g.kind !== 'sculpt') return;
    const { vol, originalGrid } = g;
    if (g.pendingPoints) g.pendingPoints.length = 0;
    if (originalGrid) {
      vol.half = [...originalGrid.half];
      vol.voxelStep = originalGrid.voxelStep;
      if (g.shape?.clay) g.shape.clay.half = [...vol.half];
    }
    vol.data.set(originalGrid ? originalGrid.data : g.startData);
    vol.version++;
    vol.occHalf = g.startOccHalf;
    vol.actualSpan = g.startSpan;
    vol.occDirty = false;
    this.gesture = null;
    this.sculptCursor = null;
    this._rebuildScene(CRISP_VOXEL, true);
    this._updateModeBanner();
  }

  _finishSculptStroke(clearCursor = true) {
    const g = this.gesture;
    if (!g || g.kind !== 'sculpt') return;
    // Flush any final coalesced move before capturing the Undo snapshot
    this._flushPendingSculptMove();
    if (g.startData && (g.totalDirty || g.expandedThisStroke) &&
        !clayFieldChanged(g.vol, g.startData, g.expandedThisStroke ? null : g.totalDirty)) {
      // A preview can touch the GPU or expand the grid and still finish with the original clay.
      this._cancelSculptStroke();
      return;
    }
    if (g.vol) {
      const prevOcc = g.vol.occHalf;
      recomputeClayOccBounds(g.vol);
      if (Math.abs((g.vol.occHalf || 0) - (prevOcc || 0)) > g.vol.voxelStep * 0.5) {
        g.vol.occDirty = true;
        this._syncClayOccIfNeeded(g.vol);
      }
      // Guarantee bit-exact full GPU 3D texture sync on stroke release after Grab/Stamp
      if (g.brush === 'grab' || g.stampSession) {
        this.renderer.updateClayRegion(g.vol.id, g.vol, null);
      }
      this._updateModeBanner();
    }
    if (g.expandedThisStroke && g.originalGrid) {
      const beforeBytes = encodeClayBinary(g.originalGrid);
      const afterBytes = encodeClayBinary(g.vol);
      this._recordBrushStep(g.vol, { kind: 'clay-full', clayId: g.vol.id, shapeId: g.shape?.id, beforeBytes, afterBytes });
    } else if (g.totalDirty && g.startData) {
      const beforeVol = { res: g.vol.res, half: [...g.vol.half], voxelStep: g.vol.voxelStep, data: g.startData };
      // Safety net expand on release if any edge voxel still came within 6 voxels of a wall
      if (isClayNearBoundary(g.vol, g.totalDirty, 6) && g.vol.half[0] < 7.8) {
        const beforeBytes = encodeClayBinary(beforeVol);
        if (expandClayVolume(g.vol, 1.45, 8.0)) {
          if (g.shape?.clay) g.shape.clay.half = [...g.vol.half];
          const afterBytes = encodeClayBinary(g.vol);
          this._recordBrushStep(g.vol, { kind: 'clay-full', clayId: g.vol.id, shapeId: g.shape?.id, beforeBytes, afterBytes });
          this._rebuildScene(CRISP_VOXEL, false);
        }
      } else {
        // Capture compact sub-box before & after patches (~50 KB each) for instant <0.3 ms Undo/Redo!
        const before = extractSubBoxFloat32(beforeVol, g.totalDirty);
        const after = extractSubBoxFloat32(g.vol, g.totalDirty);
        this._recordBrushStep(g.vol, { kind: 'clay-patch', clayId: g.vol.id, res: g.vol.res, half: g.vol.half[0], before, after });
      }
    }
    g.startData = null;
    g.originalGrid = null;
    g.grabSession = null;
    g.stampSession = null;
    this.gesture = null;
    if (clearCursor) this.sculptCursor = null;
  }

  // ---------- Project File & Synchronized Verified Export ----------
  async _saveProjectFile() {
    const shapes = this.shapes;
    const missing = () => shapes.some(s => s.type === 'clay' && !getClayVolume(s.clay?.id));
    if (missing()) {
      await this._hydrateProjectClays();
      if (shapes !== this.shapes) return;
      if (missing()) {
        document.getElementById('exportStatus').textContent = 'Missing clay data. Reopen the original .loam file before saving.';
        return;
      }
    }
    this._persistCurrentProject();
    const shapesForFile = this.shapes.map(s => {
      if (s.type !== 'clay' || !s.clay?.id) return s;
      const vol = getClayVolume(s.clay.id);
      return { ...s, clayDataB64: encodeClayBase64(vol) };
    });
    const payload = JSON.stringify({
      app: 'LOAM 3D',
      version: 2,
      projectKey: this.currentProjectKey,
      camera: { yaw: this.camera.yaw, pitch: this.camera.pitch, dist: this.camera.dist, target: this.camera.target },
      shapes: shapesForFile
    }, null, 2);
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = projectFileStem(this.currentProjectKey) + '.loam';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    document.getElementById('exportStatus').textContent = `Saved editable project ${a.download}`;
  }

  async _loadProjectFile(file) {
    const request = ++this._projectRequest;
    try {
      const text = await file.text();
      if (request !== this._projectRequest) return;
      const imported = parseProjectFile(text, file.name);
      for (const source of imported.claySources) {
        if (!source.bytes && !getClayVolume(source.id)) source.bytes = await readClayBytesFromIDB(source.id);
      }
      if (request !== this._projectRequest) return;
      const fields = decodeProjectClays(imported.claySources);
      if (!await saveImportedClayFields(fields)) throw new Error('The browser could not save the clay for this draft.');
      let key;
      try {
        if (request !== this._projectRequest) return;
        key = this._saveImportedDraft(imported);
        if (!key) throw new Error('The browser could not save the project for this draft.');
      } finally {
        // Only these newly inserted fields can be discarded if the draft was never published.
        if (!key) await Promise.all(fields.map(({ id }) => deleteClayFromIDB(id)));
      }
      for (const { volume } of fields) registerClayVolume(volume);
      this.switchProject(key, true);
      document.getElementById('exportModal').classList.add('hidden');
      this._toast(`Opened ${file.name} (${this.shapes.length} parts)`);
    } catch (err) {
      if (request === this._projectRequest) document.getElementById('exportStatus').textContent = `Could not open file: ${err.message}`;
    }
  }

  async _previewLowPoly() {
    if (this.exportInProgress) return;
    const status = document.getElementById('exportStatus');
    const previewBtn = document.getElementById('previewLowPolyBtn');
    const projectKey = this.currentProjectKey;
    const sourceShapes = this.shapes;
    this.exportInProgress = true;
    previewBtn.disabled = true;
    status.textContent = 'Building low-poly preview…';

    try {
      const { previewMesh, topology, triCount, sourceTriCount } = await prepareModelExport({
        shapes: JSON.parse(JSON.stringify(sourceShapes)),
        voxelSize: this.exportVoxel,
        targetTriangles: this.exportTargetTris,
        previewOnly: true
      });
      if (!previewMesh || triCount === 0) {
        status.textContent = 'Nothing visible to preview.';
        return;
      }
      if (this.currentProjectKey !== projectKey || this.shapes !== sourceShapes) return;
      this.renderer.setPreviewMesh(previewMesh);
      const pct = sourceTriCount > 0 ? Math.max(0, Math.round((1 - triCount / sourceTriCount) * 100)) : 0;
      document.getElementById('lowPolyBannerText').textContent =
        `Low-Poly Preview · ${triCount.toLocaleString()} tris (−${pct}%)`;
      document.getElementById('lowPolyBanner').classList.remove('hidden');
      document.getElementById('exportModal').classList.add('hidden');
      this._toast(`Previewing ${triCount.toLocaleString()} tris (${topology.watertight ? 'watertight' : 'check edges'})`);
    } catch (err) {
      status.textContent = `Preview failed: ${err.message}`;
    } finally {
      this.exportInProgress = false;
      previewBtn.disabled = false;
    }
  }

  _exitLowPolyPreview(showToast = false) {
    this.renderer.clearPreviewMesh(this.mesher);
    document.getElementById('lowPolyBanner').classList.add('hidden');
    if (showToast) this._toast('Returned to live studio view');
  }

  async _runExport(fmt) {
    if (this.exportInProgress) return;
    const status = document.getElementById('exportStatus');
    const buttons = document.querySelectorAll('.export-btn');
    const projectKey = this.currentProjectKey;
    const sourceShapes = this.shapes;
    const targetTris = this.exportLowPoly ? this.exportTargetTris : 0;
    this.exportInProgress = true;
    buttons.forEach(button => { button.disabled = true; });
    status.textContent = targetTris > 0 ? 'Optimizing low-poly mesh…' : 'Preparing your download…';

    try {
      const t0 = performance.now();
      const { bytes, topology: topo, triCount, sourceTriCount } = await prepareModelExport({
        shapes: JSON.parse(JSON.stringify(sourceShapes)),
        voxelSize: this.exportVoxel,
        targetTriangles: targetTris,
        format: fmt,
        name: projectKey.startsWith(FILE_PROJECT_PREFIX) ? projectFileStem(projectKey) : projectKey
      });
      if (triCount === 0) {
        if (this.currentProjectKey === projectKey) status.textContent = 'Nothing visible to export.';
        return;
      }

      const mime = { glb: 'model/gltf-binary', stl: 'model/stl', obj: 'text/plain' }[fmt];
      const suffix = targetTris > 0 ? '_lowpoly' : '';
      const filename = `${projectFileStem(projectKey)}${suffix}.${fmt}`;
      const blob = new Blob([bytes], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);

      if (this.currentProjectKey !== projectKey || this.shapes !== sourceShapes) return;
      const kb = (bytes.byteLength / 1024).toFixed(1);
      const ms = Math.round(performance.now() - t0);
      const badge = topo.watertight
        ? `Watertight ✓ (0 open · 0 invalid)`
        : `Warning: ${topo.openEdges} open · ${topo.nonManifoldEdges} non-manifold`;
      const savedPct = (targetTris > 0 && sourceTriCount > triCount)
        ? ` (−${Math.round((1 - triCount / sourceTriCount) * 100)}%)` : '';
      status.textContent =
        `Saved ${filename} · ${badge} · ${topo.widthMm}×${topo.depthMm}×${topo.heightMm} mm · ${triCount.toLocaleString()} tris${savedPct} · ${kb} KB (${ms}ms)`;
    } catch (err) {
      if (this.currentProjectKey === projectKey) status.textContent = `Export failed: ${err.message}`;
    } finally {
      this.exportInProgress = false;
      buttons.forEach(button => { button.disabled = false; });
      if (status.textContent === 'Preparing your download…' || status.textContent === 'Optimizing low-poly mesh…') status.textContent = '';
    }
  }

  // ---------- Telemetry & Loop ----------
  _updateTelemetry() {
    if (this.renderer.useRaymarch && !this.renderer.previewMeshActive && !this.renderer.showBricks) {
      const parts = this._gpuVisibleParts ?? this.shapes.filter(s => s.visible).length;
      const ms = this._lastGpuSyncMs ?? 0;
      const polyTris = (this.renderer.polyIdxCount / 3) | 0;
      const modeLbl = polyTris > 0
        ? (this.renderer.raymarcher.shapeCount > 0 ? `SDF + Poly ${polyTris}t` : `Poly ${polyTris}t`)
        : `Exact GPU SDF`;
      document.getElementById('telemetry').textContent =
        `${this._fps} FPS · ${modeLbl} · ${parts}p · ${ms}ms`;
      return;
    }
    const st = this.mesher.stats;
    const workers = this.meshPool && this.meshPool.workerCount > 0 ? ` · ${this.meshPool.workerCount}T` : '';
    if (st.totalTriangles === 0 && this.meshPool?.busy) {
      document.getElementById('telemetry').textContent = `${this._fps} FPS · Building…${workers}`;
      return;
    }
    const tris = st.totalTriangles >= 1000 ? `${(st.totalTriangles / 1000).toFixed(1)}k` : String(st.totalTriangles);
    document.getElementById('telemetry').textContent =
      `${this._fps} FPS · ${tris} tris · ${st.activeBricks}b${workers} · ${st.lastBuildMs}ms`;
  }

  _toast(msg) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => el.classList.add('hidden'), 1500);
  }

  _handleResize() {
    const qual = this.uiPrefs?.renderQuality || 'auto';
    const dprCap = qual === 'battery' ? 1.15 : (qual === 'sharp' ? 2.5 : 1.75);
    const dpr = Math.min(window.devicePixelRatio || 1, dprCap);
    this.renderer.resize(window.innerWidth, window.innerHeight, dpr);
  }

  _startLoop() {
    const tick = now => {
      this._frames++;
      if (now - this._lastFpsTime >= 500) {
        this._fps = Math.round((this._frames * 1000) / (now - this._lastFpsTime));
        this._frames = 0;
        this._lastFpsTime = now;
        this._updateTelemetry();
      }
      this._stepCameraAnim(now);
      this._flushPendingSculptMove();
      const drawPlane = this.tool === 'tube' ? this._currentDrawPlane() : null;
      if (drawPlane && drawPlane.label !== this._lastDrawPlaneLabel) {
        this._lastDrawPlaneLabel = drawPlane.label;
        this._updateModeBanner();
      } else if (!drawPlane) {
        this._lastDrawPlaneLabel = null;
      }
      const selList = this.getSelectedList();
      const polyOverlay = this.tool === 'poly' ? this._buildPolyEditOverlay() : null;
      let gizmo = null;
      if (this.editingPathId) {
        const ps = this.shapes.find(x => x.id === this.editingPathId);
        if (ps && ps.type === 'tube' && Array.isArray(ps.points)) {
          gizmo = {
            kind: 'path',
            points: tubeControlPointsWorld(ps),
            activeIdx: this.activePathPtIdx,
            beadSize: clamp(this.camera.dist * 0.017, 0.032, 0.095)
          };
        }
      } else if (this.tool === 'poly' && polyOverlay && this.polySel.size > 0 && !this.polyModal && this.gesture?.kind !== 'poly-extrude') {
        const info = getSelectionInfo(polyOverlay.mesh, this.polySelMode, this.polySel);
        if (info.center && info.vertIndices.length > 0) {
          const cw = polyLocalToWorld(polyOverlay.shape, info.center);
          const activeAxis = this.gesture?.kind === 'poly-xform' ? this.gesture.gizmoAxis : null;
          if (this.polyGizmoMode === 'rotate') {
            gizmo = { kind: 'rotate', ...buildRotateGizmo(cw, this.camera.dist), activeAxis };
          } else {
            gizmo = { kind: this.polyGizmoMode, ...buildMoveGizmo(cw, this.camera.dist), activeAxis };
          }
        }
      } else if ((this.tool === 'move' || this.tool === 'scale' || this.tool === 'rotate') && selList.length > 0) {
        let gcx = 0, gcy = 0, gcz = 0;
        for (const s of selList) { gcx += s.pos[0]; gcy += s.pos[1]; gcz += s.pos[2]; }
        gcx /= selList.length; gcy /= selList.length; gcz /= selList.length;
        const activeAxis = this.gesture?.kind === this.tool
          ? (this.gesture.gizmoAxis || (this.axis !== 'free' ? this.axis : null))
          : (this.axis !== 'free' ? this.axis : null);
        if (this.tool === 'rotate') {
          gizmo = { kind: 'rotate', ...buildRotateGizmo([gcx, gcy, gcz], this.camera.dist), activeAxis };
        } else {
          gizmo = { kind: this.tool, ...buildMoveGizmo([gcx, gcy, gcz], this.camera.dist), activeAxis };
        }
      }
      const isInteracting = !!(this.gesture || this.camAnim || this.activeTubePts);
      this.renderer.render(
        this.camera,
        this.tool === 'sculpt' ? [] : selList,
        this.mesher,
        this.activeTubePts,
        drawPlane,
        this.tubeMirror,
        this.activeGuides,
        gizmo,
        (this.tool === 'sculpt' && this.uiPrefs?.showBrushCursor !== false) ? this.sculptCursor : null,
        polyOverlay,
        isInteracting
      );
      this.viewCube?.render(this.camera.yaw, this.camera.pitch);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  if (window.__LOAM_DELEGATED_TO_PHONE_FRAME__) return;
  try {
    window.loam = new LoamApp();
  } catch (err) {
    const tel = document.getElementById('telemetry');
    if (tel) tel.textContent = `Error: ${err.message}`;
  }
});
