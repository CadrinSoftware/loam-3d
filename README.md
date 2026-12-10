# LOAM 3D

A free, mobile-first 3D sculpting and polygon modeling studio that runs directly in a phone or desktop browser — no install, no account, and zero external runtime dependencies.

**[Launch LOAM 3D in your browser →](https://cadrinsoftware.github.io/loam-3d/)**

![LOAM 3D mobile workflow: Poly/Sub-D, 128³ Clay Sculpt, Live WebGL2 Scene, and Watertight STL/GLB Export](www/og-preview.png)

## What It Does

- **Volumetric Clay Sculpting:** `Build`, `Carve`, `Smooth`, `Grab` (2-step inverse advection), `Flatten`, and `Crease` brushes with Mirror X symmetry, brush alphas, tangent surface ring, and `96³` / `128³` resolution.
- **Blocky Poly & Sub-D Modeling:** Quad-cage editing (`Extrude`, `Inset`, `Bevel`, `Loop Cut`, `Bridge`, `Merge`, edge-loop selection, Mirror X) with live Catmull-Clark subdivision (`Smooth 0–3`).
- **Exact SDF Primitives & Booleans:** Sphere, rounded box, cylinder, capsule, torus, cone, tube, extruded 2D outline + holes, lathe/spin, curved 3D text, warps (`Taper`, `Bend`, `Twist`), `Solid` / `Carve` / `Trim` booleans, and live cross-section slicing.
- **Watertight 3D Export:** Binary millimeter-scaled `.STL` (with edge-manifold & printability verification), `.GLB` (glTF 2.0 preserving per-part roughness/metallic finishes), `.OBJ`, `.loam` project files, plus a single-file offline HTML bundle (`www/LOAM-Studio.html`) and installable PWA.

## Under the Hood

LOAM 3D is written in ~21,000 lines of plain vanilla ES modules and raw WebGL2 (`#version 300 es`) with **no Three.js, no React, and no third-party runtime libraries**:

- **Hybrid WebGL2 Renderer (`www/js/sdf-raymarch.js`, `www/js/renderer.js`):** An exact GPU SDF raymarcher writes `gl_FragDepth` so analytical primitives, booleans, and volumetric clay depth-test cleanly against hardware PBR poly/Sub-D triangles, transform gizmos, and the floor grid. A single-call-site unified shader state machine with per-feature `#define` caching keeps compilation under 100 ms and avoids ANGLE/D3D11 shader blowups.
- **FP16 3D Texture Clay (`www/js/sculpt.js`):** Clay volumes live in core WebGL2 `R16F` `TEXTURE_3D` grids sampled with 8-tap Ruijters C² tricubic B-splines so curved clay stays smooth without voxel grid creases. Brush strokes stream only touched sub-boxes via `texSubImage3D` and store ~50 KB dirty-box deltas for fast undo/redo.
- **Watertight Meshing & Decimation (`www/js/mesher.js`, `www/js/decimate.js`):** Exports run in Web Workers using a custom sparse-brick connected-component Dual Surface Nets mesher (splitting ambiguous saddle/pinch cells to keep 0 open edges and 0 non-manifold pinch edges) and a 2-manifold Quadric Error Metric (QEM) decimator enforcing the topological link condition.

## Run Locally

Serve the `www/` directory with any static file server:

```bash
npx serve www
```

Or open `www/LOAM-Studio.html` directly for the self-contained offline build.
