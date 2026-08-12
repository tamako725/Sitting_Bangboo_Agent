import { ExpressionDisplay } from './expression-display.js';
import './expression-page.css';

const STATE_POLL_INTERVAL_MS = 50;
const image = document.getElementById('expression-image');
const lottieContainer = document.getElementById('expression-lottie');
const display = new ExpressionDisplay({
  image,
  lottieContainer,
  faceProvider: () => null,
  onError: (error) => console.error('Fullscreen expression rendering failed', error),
});

let running = true;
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
      display.show(state.expression);
    } catch (error) {
      if (running) console.error('Fullscreen expression state poll failed', error);
    }
    await wait(Math.max(
      0,
      STATE_POLL_INTERVAL_MS - (performance.now() - began),
    ));
  }
}

window.addEventListener('pagehide', () => {
  running = false;
  display.clear();
}, { once: true });

void pollState();
