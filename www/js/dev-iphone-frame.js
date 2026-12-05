// ============================================================================
// DEV ONLY — Desktop iPhone Proportion Preview Frame
//
// HOW TO REMOVE CLEANLY WHEN SHIPPING TO THE APP STORE:
//   1. Delete this file: www/js/dev-iphone-frame.js
//   2. Delete the single <script type="module" src="js/dev-iphone-frame.js">
//      line at the bottom of www/index.html.
//
// What it does:
//   - On an actual iPhone / narrow mobile viewport (< 560px) or inside the
//     preview iframe (?phoneframe=1), it does NOTHING at all.
//   - On a desktop browser, it detects your screen & window proportions,
//     renders an accurate iPhone 16 Pro (393x852, ~6.1" diagonal) outline
//     around the live app, shows the exact % of your screen it takes up, and
//     lets you switch between Fit Window, Real ~6.1" Size, and Full Desktop.
// ============================================================================

const IPHONE_W = 393; // iPhone 15/16 Pro logical width (px)
const IPHONE_H = 852; // iPhone 15/16 Pro logical height (px)
const IPHONE_PHYSICAL_HEIGHT_IN = 5.89; // ~149.6 mm physical iPhone 16 Pro height

const params = new URLSearchParams(window.location.search);
const isInsideFrame = params.get('phoneframe') === '1' || window.self !== window.top;
const isFullDesktopBypass = params.get('desktop') === '1';
const isMobileDevice = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent)
  || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  || window.innerWidth < 560;

if (!isInsideFrame && !isFullDesktopBypass && !isMobileDevice) {
  // Prevent outer page from initializing a duplicate WebGL2 context
  window.__LOAM_DELEGATED_TO_PHONE_FRAME__ = true;
  mountPhonePreviewShell();
}

function mountPhonePreviewShell() {
  let sizeMode = 'fit'; // 'fit' | 'actual'
  let landscape = false; // Portrait (Hotdog) vs Landscape (Hamburger)

  // Replace outer body cleanly with a dark studio backdrop + realistic iPhone shell
  document.documentElement.style.cssText = 'margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#0a0b0e;';
  document.body.innerHTML = '';
  document.body.style.cssText = `
    margin:0;padding:0;width:100%;height:100%;overflow:hidden;
    background: radial-gradient(circle at 50% 35%, #171a22 0%, #0a0b0e 72%);
    display:flex;flex-direction:column;align-items:center;justify-content:center;
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
    color:#eceae4;
  `;

  // Top dev toolbar (outside the phone outline)
  const devBar = document.createElement('div');
  devBar.style.cssText = `
    position:fixed;top:12px;left:50%;transform:translateX(-50%);
    display:flex;align-items:center;gap:6px;padding:5px 9px;
    background:rgba(20,25,38,0.86);border:1px solid rgba(255,255,255,0.16);
    border-radius:999px;z-index:100;font-size:12px;backdrop-filter:blur(18px);
    box-shadow:0 8px 24px rgba(0,0,0,0.45);white-space:nowrap;
  `;

  const infoSpan = document.createElement('span');
  infoSpan.style.cssText = 'font-family:ui-monospace,Consolas,monospace;font-size:11px;color:#9ea9be;padding:0 4px;';

  const makeDevBtn = (label, active = false) => {
    const b = document.createElement('button');
    b.textContent = label;
    b.style.cssText = `
      height:26px;padding:0 10px;border-radius:999px;cursor:pointer;font-weight:700;font-size:11px;
      border:1px solid ${active ? 'rgba(138,198,255,0.65)' : 'rgba(255,255,255,0.12)'};
      background:${active ? 'rgba(138,198,255,0.20)' : 'rgba(255,255,255,0.05)'};
      color:${active ? '#f4f8ff' : '#c6d0e2'};
    `;
    return b;
  };

  const rotateBtn = makeDevBtn('↻ Hamburger', false);
  const fitBtn = makeDevBtn('Fit Screen', true);
  const actualBtn = makeDevBtn('~6.1" Actual', false);
  const fullBtn = makeDevBtn('Full Desktop', false);

  devBar.append(infoSpan, rotateBtn, fitBtn, actualBtn, fullBtn);
  document.body.appendChild(devBar);

  // Outer scaled stage container
  const stage = document.createElement('div');
  stage.style.cssText = 'position:relative;display:grid;place-items:center;margin-top:34px;';
  document.body.appendChild(stage);

  // Realistic iPhone 16 Pro Titanium Bezel Outline
  const bezelPad = 12;
  const bezel = document.createElement('div');
  bezel.style.cssText = `
    position:relative;
    width:${IPHONE_W + bezelPad * 2}px;
    height:${IPHONE_H + bezelPad * 2}px;
    padding:${bezelPad}px;
    border-radius:54px;
    background:linear-gradient(145deg, #3c3e45 0%, #202227 50%, #34363d 100%);
    box-shadow:
      0 0 0 1.5px rgba(255,255,255,0.14),
      0 30px 90px rgba(0,0,0,0.75),
      inset 0 0 0 2px #0b0c0f;
    transform-origin:center center;
  `;

  // Screen cutout mask
  const screenMask = document.createElement('div');
  screenMask.style.cssText = `
    position:relative;width:${IPHONE_W}px;height:${IPHONE_H}px;
    border-radius:43px;overflow:hidden;background:#0c0f17;
    box-shadow:inset 0 0 0 1px rgba(255,255,255,0.06);
  `;

  // Inner app iframe running at genuine 393x852 (or 852x393 Hamburger) iPhone viewport!
  const innerUrl = new URL(window.location.href);
  innerUrl.searchParams.set('phoneframe', '1');
  const iframe = document.createElement('iframe');
  iframe.src = innerUrl.toString();
  iframe.title = 'LOAM 3D iPhone Preview';
  iframe.style.cssText = `width:${IPHONE_W}px;height:${IPHONE_H}px;border:none;display:block;background:#0c0f17;`;
  screenMask.appendChild(iframe);

  // Subtle Dynamic Island & Home Indicator overlays (pointer-events: none so they never block taps)
  const island = document.createElement('div');
  const homeBar = document.createElement('div');

  const applySafeAreas = () => {
    try {
      const root = iframe.contentDocument?.documentElement;
      if (!root) return;
      if (landscape) {
        root.style.setProperty('--sat', '6px');
        root.style.setProperty('--sab', '16px');
        root.style.setProperty('--sal', '42px');
        root.style.setProperty('--sar', '18px');
      } else {
        root.style.setProperty('--sat', '40px');
        root.style.setProperty('--sab', '18px');
        root.style.setProperty('--sal', '0px');
        root.style.setProperty('--sar', '0px');
      }
      iframe.contentWindow?.dispatchEvent(new Event('resize'));
    } catch {}
  };

  iframe.addEventListener('load', applySafeAreas);

  screenMask.append(island, homeBar);
  bezel.appendChild(screenMask);
  stage.appendChild(bezel);

  function updateScale() {
    const w = landscape ? IPHONE_H : IPHONE_W;
    const h = landscape ? IPHONE_W : IPHONE_H;
    bezel.style.width = `${w + bezelPad * 2}px`;
    bezel.style.height = `${h + bezelPad * 2}px`;
    screenMask.style.width = `${w}px`;
    screenMask.style.height = `${h}px`;
    iframe.style.width = `${w}px`;
    iframe.style.height = `${h}px`;

    if (landscape) {
      island.style.cssText = `
        position:absolute;left:10px;top:50%;transform:translateY(-50%);
        width:24px;height:96px;border-radius:16px;background:#050608;
        box-shadow:0 0 0 1px rgba(255,255,255,0.06);pointer-events:none;z-index:5;
      `;
      homeBar.style.cssText = `
        position:absolute;bottom:6px;left:50%;transform:translateX(-50%);
        width:180px;height:4.5px;border-radius:4px;background:rgba(255,255,255,0.34);
        pointer-events:none;z-index:5;
      `;
    } else {
      island.style.cssText = `
        position:absolute;top:10px;left:50%;transform:translateX(-50%);
        width:98px;height:26px;border-radius:16px;background:#050608;
        box-shadow:0 0 0 1px rgba(255,255,255,0.06);pointer-events:none;z-index:5;
      `;
      homeBar.style.cssText = `
        position:absolute;bottom:6px;left:50%;transform:translateX(-50%);
        width:132px;height:4.5px;border-radius:4px;background:rgba(255,255,255,0.34);
        pointer-events:none;z-index:5;
      `;
    }

    const availW = window.innerWidth - 40;
    const availH = window.innerHeight - 76;
    const totalW = w + bezelPad * 2;
    const totalH = h + bezelPad * 2;

    let scale;
    if (sizeMode === 'actual') {
      const approxActualPx = IPHONE_PHYSICAL_HEIGHT_IN * 96;
      scale = landscape
        ? Math.min(approxActualPx / totalW, availW / totalW, availH / totalH)
        : Math.min(approxActualPx / totalH, availW / totalW, availH / totalH);
    } else {
      scale = Math.min(availW / totalW, availH / totalH, 1.0);
    }
    scale = Math.max(0.35, scale);

    bezel.style.transform = `scale(${scale.toFixed(4)})`;

    const orientLbl = landscape ? 'Hamburger' : 'Portrait';
    infoSpan.textContent = `iPhone 16 Pro · ${orientLbl} (${w}×${h}) · ${Math.round(scale * 100)}%`;
    applySafeAreas();
  }

  const refreshButtons = () => {
    const setStyle = (b, on) => {
      b.style.borderColor = on ? 'rgba(138,198,255,0.65)' : 'rgba(255,255,255,0.12)';
      b.style.background = on ? 'rgba(138,198,255,0.20)' : 'rgba(255,255,255,0.05)';
      b.style.color = on ? '#f4f8ff' : '#c6d0e2';
    };
    rotateBtn.textContent = landscape ? '↻ Portrait' : '↻ Hamburger';
    setStyle(rotateBtn, landscape);
    setStyle(fitBtn, sizeMode === 'fit');
    setStyle(actualBtn, sizeMode === 'actual');
  };

  rotateBtn.addEventListener('click', () => { landscape = !landscape; refreshButtons(); updateScale(); });
  fitBtn.addEventListener('click', () => { sizeMode = 'fit'; refreshButtons(); updateScale(); });
  actualBtn.addEventListener('click', () => { sizeMode = 'actual'; refreshButtons(); updateScale(); });
  fullBtn.addEventListener('click', () => {
    const u = new URL(window.location.href);
    u.searchParams.set('desktop', '1');
    window.location.href = u.toString();
  });

  window.addEventListener('resize', updateScale);
  updateScale();
}
