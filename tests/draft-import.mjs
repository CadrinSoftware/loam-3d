// Run against the offline build with optional .loam fixtures:
// node tests/draft-import.mjs [first.loam second.loam]
// LOAM_TEST_URL selects another build. LOAM_TEST_MATCH filters checks by label.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createClayBallVolume, GrabSession } from '../www/js/sculpt.js';
import { decodeClayBase64, encodeClayBase64 } from '../www/js/sculpt-store.js';

const require = createRequire(import.meta.url);
let playwright = process.env.PLAYWRIGHT_PATH;
if (!playwright) {
  try { playwright = require.resolve('playwright'); }
  catch {
    playwright = path.join(process.env.USERPROFILE || '', '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
  }
}
const { chromium } = require(playwright);
const installedChrome = path.join(process.env.ProgramFiles || '', 'Google/Chrome/Application/chrome.exe');
const entry = process.env.LOAM_TEST_URL || new URL('../www/LOAM-Studio.html', import.meta.url).href;
const url = /^(https?|file):\/\//.test(entry) ? entry : pathToFileURL(path.resolve(entry)).href;

function fixture(file, index) {
  let model;
  if (file) {
    model = JSON.parse(readFileSync(file, 'utf8'));
  } else {
    const v = createClayBallVolume(0.4 + index * 0.1, 48);
    new GrabSession(v, [0, 0, 0.4], 0.18, 1).update([0.25, index * 0.2, 0.57]);
    model = { shapes: [{ type: 'clay', clay: { id: v.id, res: v.res, half: v.half }, clayDataB64: encodeClayBase64(v) }] };
  }
  const clay = model.shapes.find(s => s.type === 'clay');
  const vol = decodeClayBase64(clay.clayDataB64, clay.clay.id);
  const hash = createHash('sha256').update(new Uint8Array(vol.data.buffer)).digest('hex');
  return { model, clay, hash, name: file ? path.basename(file) : 'sculpt-' + index + '.loam' };
}

const files = process.argv.slice(2);
const a = fixture(files[0], 0), b = fixture(files[1], 1);
assert.notEqual(a.hash, b.hash, 'The fixtures must have distinct clay fields');
const revision = structuredClone(b.model);
revision.shapes.find(s => s.type === 'clay').clay.id = a.clay.clay.id;
const draft = model => ({ ...model, projectKey: undefined });

async function open(page, model, name, expectError = false) {
  await page.evaluate(() => {
    document.querySelector('#toast').textContent = '';
    document.querySelector('#exportStatus').textContent = '';
  });
  await page.locator('#loadProjInput').setInputFiles({
    name, mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(model))
  });
  await page.waitForFunction(name =>
    document.querySelector('#toast').textContent.startsWith('Opened ' + name + ' (') ||
    document.querySelector('#exportStatus').textContent.startsWith('Could not open file'), name);
  const error = await page.locator('#exportStatus').textContent();
  if (expectError) assert.match(error, /Could not open file/);
  else assert.doesNotMatch(error, /Could not open file/);
}

async function checkClay(page, expected) {
  await page.waitForFunction(() => window.loam?.mesher.compiledShapes.some(s => s.clayVol));
  const { hash, gpuCurrent } = await page.evaluate(async () => {
    const app = window.loam;
    const v = app.mesher.compiledShapes.find(s => s.clayVol).clayVol;
    const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', v.data));
    return {
      hash: Array.from(bytes, b => b.toString(16).padStart(2, '0')).join(''),
      gpuCurrent: !app.renderer.useRaymarch || app.renderer.raymarcher.claySlotMeta[0]?.data === v.data
    };
  });
  assert.equal(hash, expected, 'Decoded voxel data changed');
  assert.ok(gpuCurrent, 'Renderer kept a different voxel field');
}

function storedClayIds(page) {
  return page.evaluate(() => new Promise((resolve, reject) => {
    const request = indexedDB.open('loam3d_clay_v1', 1);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const keys = db.transaction('volumes').objectStore('volumes').getAllKeys();
      keys.onsuccess = () => { db.close(); resolve(keys.result); };
      keys.onerror = () => { db.close(); reject(keys.error); };
    };
  }));
}

async function check(label, fn) {
  if (process.env.LOAM_TEST_MATCH && !label.includes(process.env.LOAM_TEST_MATCH)) return;
  const context = await browser.newContext({ offline: url.startsWith('file:') });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    await page.goto(url);
    await page.waitForFunction(() => window.loam?.renderer);
    await fn(page);
    assert.deepEqual(errors, []);
    console.log('PASS ' + label);
  } catch (err) {
    process.exitCode = 1;
    console.error('FAIL ' + label + '\n' + err.message);
  } finally {
    await context.close();
  }
}

const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || (existsSync(installedChrome) ? installedChrome : undefined),
  args: ['--no-proxy-server']
});
try {
  for (const sculpt of [a, b]) {
    await check(sculpt.name + ' survives immediate refresh', async page => {
      await open(page, sculpt.model, sculpt.name);
      await page.reload();
      await checkClay(page, sculpt.hash);
    });
  }
  await check('Switching between two files with one original clay ID restores each revision', async page => {
    await open(page, draft(a.model), 'revision-a.loam');
    await open(page, draft(revision), 'revision-b.loam');
    await checkClay(page, b.hash);
    for (const [key, hash] of [['file:revision-a', a.hash], ['file:revision-b', b.hash]]) {
      await page.locator('#presetSelect').selectOption(key);
      await checkClay(page, hash);
      await page.reload();
      await checkClay(page, hash);
    }
  });
  await check('A rejected import preserves the current scene, history, draft and clay', async page => {
    await open(page, draft(a.model), 'current.loam');
    await checkClay(page, a.hash);
    const state = () => page.evaluate(() => {
      const app = window.loam;
      return [app.currentProjectKey, app._snapshot(), app.undoStack, app.redoStack, localStorage.getItem('loam3d_workspace_v1')];
    });
    const before = await state();
    const bad = structuredClone(revision);
    bad.shapes.find(s => s.type === 'clay').clay.id = await page.evaluate(() => window.loam.shapes.find(s => s.type === 'clay').clay.id);
    bad.shapes.push(null);
    await open(page, bad, 'invalid.loam', true);
    assert.deepEqual(await state(), before);
    await page.evaluate(() => window.loam._rebuildScene());
    await checkClay(page, a.hash);
    await page.reload();
    await checkClay(page, a.hash);
  });
  await check('Named revisions of one starter stay selectable and replacing a file supports Undo and Redo', async page => {
    await open(page, { ...a.model, projectKey: 'blank' }, 'first.loam');
    await open(page, { ...revision, projectKey: 'blank' }, 'second.loam');
    const second = await page.evaluate(() => window.loam.currentProjectKey);
    assert.notEqual(second, 'blank');
    await page.locator('#presetSelect').selectOption('blank');
    await checkClay(page, a.hash);
    await page.locator('#presetSelect').selectOption(second);
    await checkClay(page, b.hash);
    await open(page, { ...a.model, projectKey: 'blank' }, 'second.loam');
    await page.reload();
    await checkClay(page, a.hash);
    await page.evaluate(() => window.loam.undo());
    await checkClay(page, b.hash);
    await page.evaluate(() => window.loam.redo());
    await checkClay(page, a.hash);
  });
  await check('An aborted voxel transaction or full workspace storage rolls back the whole import', async page => {
    await open(page, draft(a.model), 'safe.loam');
    const keys = await storedClayIds(page);
    const workspace = () => page.evaluate(() => localStorage.getItem('loam3d_workspace_v1'));
    const before = await workspace();
    const twoFields = { shapes: [b.clay, { ...a.clay, clay: { ...a.clay.clay, id: 'second-volume' } }] };
    for (const store of ['voxels', 'workspace']) {
      await page.evaluate(store => {
        if (store === 'voxels') {
          const add = IDBObjectStore.prototype.add;
          let count = 0;
          IDBObjectStore.prototype.add = function (...args) {
            if (++count === 2) throw new DOMException('Test write failure', 'QuotaExceededError');
            return add.apply(this, args);
          };
        } else {
          const setItem = Storage.prototype.setItem;
          Storage.prototype.setItem = function (key, value) {
            if (key === 'loam3d_workspace_v1') throw new DOMException('Test quota', 'QuotaExceededError');
            return setItem.call(this, key, value);
          };
        }
      }, store);
      await open(page, twoFields, 'full.loam', true);
      assert.deepEqual(await storedClayIds(page), keys, 'Unpublished voxel records remain');
      assert.equal(await workspace(), before);
      await checkClay(page, a.hash);
      await page.reload();
      await checkClay(page, a.hash);
    }
  });
  await check('A late file read cannot replace a newer import', async page => {
    await page.evaluate(async ({ a, b }) => {
      let release;
      const delay = new Promise(resolve => { release = resolve; });
      const app = window.loam;
      const older = app._loadProjectFile({ name: 'late.loam', text: () => delay });
      await app._loadProjectFile(new File([JSON.stringify(b)], 'current.loam'));
      release(JSON.stringify(a));
      await older;
    }, { a: draft(a.model), b: draft(revision) });
    assert.equal(await page.evaluate(() => window.loam.currentProjectKey), 'file:current');
    await checkClay(page, b.hash);
    assert.equal((await storedClayIds(page)).length, 1);
  });
  await check('Navigating away during a voxel write discards the unpublished import', async page => {
    await open(page, draft(a.model), 'original.loam');
    const keys = await storedClayIds(page);
    await page.evaluate(async model => {
      const app = window.loam, add = IDBObjectStore.prototype.add;
      IDBObjectStore.prototype.add = function (...args) {
        const req = add.apply(this, args);
        req.addEventListener('success', () => app.switchProject('keytag'), { once: true });
        return req;
      };
      await app._loadProjectFile(new File([JSON.stringify(model)], 'interrupted.loam'));
    }, draft(revision));
    assert.equal(await page.evaluate(() => window.loam.currentProjectKey), 'keytag');
    assert.deepEqual(await storedClayIds(page), keys);
    await page.locator('#presetSelect').selectOption('file:original');
    await checkClay(page, a.hash);
  });
  await check('A refresh flushes a sculpt edit while its idle save is pending', async page => {
    await open(page, draft(a.model), 'edited.loam');
    const index = await page.evaluate(() => {
      const app = window.loam, v = app.mesher.compiledShapes.find(s => s.clayVol).clayVol;
      const mid = v.res >> 1;
      const i = (mid * v.res + mid) * v.res + mid;
      if (v.data[i] === 0) throw Error('The edit control point already has distance zero');
      window.requestIdleCallback = () => { window.queuedClaySave = true; return 1; };
      v.data[i] = 0;
      v.version++;
      app._scheduleClaySave(v);
      return i;
    });
    await page.waitForFunction(() => window.queuedClaySave);
    await page.reload();
    await page.waitForFunction(() => window.loam?.mesher.compiledShapes.some(s => s.clayVol));
    assert.equal(await page.evaluate(i => window.loam.mesher.compiledShapes.find(s => s.clayVol).clayVol.data[i], index), 0);
  });
  await check('Old drafts sharing one stored volume can be edited independently', async page => {
    await open(page, draft(a.model), 'legacy-a.loam');
    const sourceId = await page.evaluate(() => {
      const key = 'loam3d_workspace_v1';
      const store = JSON.parse(localStorage.getItem(key));
      const first = store.projects['file:legacy-a'];
      delete first.importFileKey;
      const copy = structuredClone(first);
      store.projects['file:legacy-b'] = copy;
      localStorage.setItem(key, JSON.stringify(store));
      return first.shapes.find(s => s.type === 'clay').clay.id;
    });
    await page.reload();
    await checkClay(page, a.hash);
    const id = () => page.evaluate(() => window.loam.shapes.find(s => s.type === 'clay').clay.id);
    const firstId = await id();
    assert.notEqual(firstId, sourceId);
    await page.evaluate(() => window.loam._upgradeClayHiRes());
    await page.locator('#presetSelect').selectOption('file:legacy-b');
    await checkClay(page, a.hash);
    assert.notEqual(await id(), firstId);
    await page.reload();
    await checkClay(page, a.hash);
    // Restore a legacy metadata-only file using the original IndexedDB record.
    const part = { ...a.clay, clay: { ...a.clay.clay, id: sourceId }, clayDataB64: undefined };
    await open(page, { shapes: [part] }, 'legacy-file.loam');
    await page.reload();
    await checkClay(page, a.hash);
  });
  await check('Missing legacy data is reported and the original file restores the sculpt', async page => {
    await open(page, draft(a.model), 'restore.loam');
    await page.evaluate(() => new Promise((resolve, reject) => {
      const id = window.loam.shapes.find(s => s.type === 'clay').clay.id;
      const req = indexedDB.open('loam3d_clay_v1', 1);
      req.onsuccess = () => {
        const db = req.result, tx = db.transaction('volumes', 'readwrite');
        tx.objectStore('volumes').delete(id);
        tx.oncomplete = () => { db.close(); resolve(); };
        tx.onabort = () => { db.close(); reject(tx.error); };
      };
    }));
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#toast')?.textContent.includes('missing clay data'));
    assert.equal(await page.evaluate(() => window.loam.mesher.compiledShapes.some(s => s.clayVol)), false);
    await page.evaluate(() => window.loam._saveProjectFile());
    assert.match(await page.locator('#exportStatus').textContent(), /Missing clay data/);
    await open(page, draft(a.model), 'restore.loam');
    await page.reload();
    await checkClay(page, a.hash);
  });

  await check('Brush history keeps 40 slots and safely reuses a discarded branch after a write abort', async page => {
    const ball = createClayBallVolume(0.4, 32);
    await open(page, { shapes: [{ type: 'clay', clay: { id: ball.id, res: ball.res, half: ball.half },
      clayDataB64: encodeClayBase64(ball) }] }, 'history-limit.loam');
    // One voxel isolates the history and database behavior from the brush falloff.
    await page.evaluate(() => {
      const app = window.loam, v = app.mesher.compiledShapes.find(s => s.clayVol).clayVol;
      const mid = Math.floor(v.res / 2), index = (mid * v.res + mid) * v.res + mid;
      const box = { minX: mid, maxX: mid, minY: mid, maxY: mid, minZ: mid, maxZ: mid };
      const patch = () => ({ box, w: 1, h: 1, d: 1, data: new Float32Array([v.data[index]]) });
      window.changeOneVoxel = value => {
        const before = patch();
        v.data[index] = value * (v.voxelStep * 8 / 32767);
        v.version++;
        app._recordBrushStep(v, { kind: 'clay-patch', clayId: v.id, res: v.res, half: v.half[0], before, after: patch() });
      };
      for (let value = 1; value <= 43; value++) window.changeOneVoxel(value);
    });
    await page.waitForFunction(() => !window.loam._pendingBrushSteps.size);
    const slots = keys => keys.filter(key => Array.isArray(key) && key[0] === 'brush');
    assert.equal(slots(await storedClayIds(page)).length, 40);
    await page.evaluate(async () => {
      const app = window.loam;
      if (app.undoStack.length !== 40) throw Error('Unexpected history limit');
      await app.undo();
      await app.undo();
      const put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function (record, key) {
        if (Array.isArray(key) && key[0] === 'brush') {
          IDBObjectStore.prototype.put = put;
          window.brushWriteAborted = true;
          throw new DOMException('Test interrupted history write', 'QuotaExceededError');
        }
        return put.call(this, record, key);
      };
      window.changeOneVoxel(-77);
    });
    await page.waitForFunction(() => window.brushWriteAborted);
    await page.reload();
    await page.waitForFunction(() => window.loam?.mesher.compiledShapes.some(s => s.clayVol));
    const values = await page.evaluate(async () => {
      const app = window.loam, v = app.mesher.compiledShapes.find(s => s.clayVol).clayVol;
      const mid = Math.floor(v.res / 2), index = (mid * v.res + mid) * v.res + mid;
      const value = () => Math.round(v.data[index] * 32767 / (v.voxelStep * 8));
      const result = [app.undoStack.length, app.redoStack.length, value()];
      await app.undo();
      result.push(value());
      await app.redo();
      result.push(value());
      return result;
    });
    assert.deepEqual(values, [39, 0, -77, 41, -77]);
    assert.equal(slots(await storedClayIds(page)).length, 40);
  });
} finally {
  await browser.close();
}
