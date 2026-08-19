import { ExpressionDisplay } from './expression-display.js';
import { PersistentExpressionSurface } from './persistent-expression-surface.js';
import './expression-page.css';

const STATE_POLL_INTERVAL_MS = 50;
const image = document.getElementById('expression-image');
const lottieContainer = document.getElementById('expression-lottie');
const retainedCanvas = document.getElementById('expression-retained');

function postDiagnostic(event, details = {}) {
  const payload = {
    event,
    details,
    client_time: new Date().toISOString(),
    performance_ms: Math.round(performance.now()),
  };
  console.info('[expression-diagnostic]', payload);
  void fetch('/api/expression-diagnostics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    keepalive: true,
  }).catch(() => {});
}

const retainedSurface = new PersistentExpressionSurface(retainedCanvas, {
  onDiagnostic: postDiagnostic,
});
let display;
display = new ExpressionDisplay({
  image,
  lottieContainer,
  faceProvider: () => retainedSurface,
  onError: (error) => {
    console.error('Fullscreen expression rendering failed', error);
    postDiagnostic('renderer_error', {
      name: error?.name ?? 'Error',
      message: error?.message ?? String(error),
      asset_key: display?.assetKey ?? null,
      pending_asset_key: display?.pendingAssetKey ?? null,
    });
  },
});

let running = true;
let lastActive = null;
let lastAssetVersion = null;
let lastCommittedAssetKey = null;
let pollingFailed = false;
const wait = (milliseconds) => new Promise(
  (resolve) => setTimeout(resolve, milliseconds),
);

async function pollState() {
  while (running) {
    const began = performance.now();
    try {
      const response = await fetch('/api/state', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const state = await response.json();
      const expression = state.expression;
      const active = Boolean(expression?.active);
      const assetVersion = expression?.asset_version ?? expression?.version ?? null;
      if (active !== lastActive || assetVersion !== lastAssetVersion) {
        postDiagnostic('expression_state_changed', {
          active,
          asset_version: assetVersion,
          type: expression?.type ?? null,
          name: expression?.name ?? null,
          frame: expression?.frame ?? null,
          previous_active: lastActive,
          previous_asset_version: lastAssetVersion,
        });
        lastActive = active;
        lastAssetVersion = assetVersion;
      }
      display.show(expression);
      if (display.assetKey !== lastCommittedAssetKey) {
        postDiagnostic('asset_committed', {
          asset_key: display.assetKey,
          previous_asset_key: lastCommittedAssetKey,
          surface: retainedSurface.snapshot(),
        });
        lastCommittedAssetKey = display.assetKey;
      }
      if (pollingFailed) {
        pollingFailed = false;
        postDiagnostic('state_poll_recovered');
      }
    } catch (error) {
      if (running) {
        console.error('Fullscreen expression state poll failed', error);
        if (!pollingFailed) {
          pollingFailed = true;
          postDiagnostic('state_poll_failed', {
            name: error?.name ?? 'Error',
            message: error?.message ?? String(error),
          });
        }
      }
    }
    await wait(Math.max(
      0,
      STATE_POLL_INTERVAL_MS - (performance.now() - began),
    ));
  }
}

window.addEventListener('pagehide', () => {
  running = false;
  const payload = JSON.stringify({
    event: 'page_hidden',
    details: { surface: retainedSurface.snapshot() },
    client_time: new Date().toISOString(),
    performance_ms: Math.round(performance.now()),
  });
  navigator.sendBeacon?.('/api/expression-diagnostics', new Blob(
    [payload], { type: 'application/json' },
  ));
  display.clear();
}, { once: true });

postDiagnostic('page_ready', { surface: retainedSurface.snapshot() });
void pollState();
