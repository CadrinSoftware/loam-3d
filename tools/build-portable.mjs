// Usage: node tools/build-portable.mjs [output HTML] [path/to/esbuild]
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const www = new URL('../www/', import.meta.url);
const [output = fileURLToPath(new URL('LOAM-Studio.html', www)), esbuild = 'esbuild'] = process.argv.slice(2);
function bundle(entry, format) {
  const workerFlags = format === 'iife' ? ['--define:import.meta.url=self.location.href'] : [];
  const js = execFileSync(esbuild, [`js/${entry}`, '--bundle', `--format=${format}`, '--target=es2020',
    '--charset=utf8', '--minify', '--legal-comments=none', ...workerFlags], { cwd: fileURLToPath(www), encoding: 'utf8' });
  return js.replace(/<\/script/gi, '<\\/script');
}

const workerScripts = ['mesh-worker.js', 'export-worker.js'].map(name =>
  `<script type="text/plain" id="${name}">\n${bundle(name, 'iife')}</script>`);
const css = readFileSync(new URL('styles.css', www), 'utf8');
let html = readFileSync(new URL('index.html', www), 'utf8');
function replaceTag(tag, replacement) {
  if (!html.includes(tag)) throw new Error(`Missing HTML entry point ${tag}`);
  html = html.replace(tag, () => replacement);
}
replaceTag('<link rel="stylesheet" href="styles.css" />', `<style>\n${css}\n</style>`);
replaceTag('<script type="module" src="js/app.js"></script>',
  [...workerScripts, `<script type="module">\n${bundle('app.js', 'esm')}</script>`].join('\n'));
replaceTag('<script type="module" src="js/dev-iphone-frame.js"></script>', '');
html = html.replace(/\s*<link rel="(?:manifest|icon|apple-touch-icon)"[^>]*>/g, '');
html = html.replace(/<a id="downloadStudio"[^>]*>[^<]*<\/a>/, '');
writeFileSync(output, html);
