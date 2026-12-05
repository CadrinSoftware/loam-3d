// The portable HTML file embeds the same workers served as modules by the LAN app.
export function createStudioWorker(filename) {
  const embedded = globalThis.document?.getElementById(filename);
  if (!embedded) return new Worker(new URL(filename, import.meta.url), { type: 'module' });
  if (!embedded.dataset.url) {
    embedded.dataset.url = URL.createObjectURL(new Blob([embedded.textContent], { type: 'text/javascript' }));
  }
  return new Worker(embedded.dataset.url);
}
