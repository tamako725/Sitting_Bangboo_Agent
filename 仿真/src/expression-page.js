import { ExpressionDisplay } from './expression-display.js';
import './expression-page.css';

const STATE_POLL_INTERVAL_MS = 1000 / 30;
const CAPTURE_ENABLED = new URLSearchParams(window.location.search).get('capture') === '1';

class IsaacExpressionRaster {
  constructor({ fetchImpl = (...args) => fetch(...args) } = {}) {
    this.fetchImpl = fetchImpl;
    this.canvas = document.createElement('canvas');
    this.canvas.width = 640;
    this.canvas.height = 262;
    this.context = this.canvas.getContext('2d', { alpha: false });
    this.generation = 0;
    this.sentGeneration = -1;
    this.key = 'clear';
    this.sending = false;
    this.clear();
  }

  showImage(image, key) {
    if (image?.naturalWidth) this.draw(image, key);
  }

  showCanvas(canvas, key) {
    if (canvas) this.draw(canvas, key);
  }

  draw(surface, key) {
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.context.drawImage(surface, 0, 0, this.canvas.width, this.canvas.height);
    this.key = String(key ?? 'frame').slice(0, 256);
    this.generation += 1;
    void this.flush();
  }

  clear() {
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.key = 'clear';
    this.generation += 1;
    void this.flush();
  }

  async flush() {
    if (this.sending || this.sentGeneration === this.generation) return;
    this.sending = true;
    const generation = this.generation;
    const key = this.key;
    try {
      const blob = await new Promise((resolve, reject) => {
        this.canvas.toBlob(
          (value) => (value ? resolve(value) : reject(new Error('PNG encoding failed'))),
          'image/png',
        );
      });
      const response = await this.fetchImpl('/api/expression-frame', {
        method: 'POST',
        headers: {
          'Content-Type': 'image/png',
          'X-Bangboo-Expression-Key': key,
        },
        body: blob,
        cache: 'no-store',
      });
      if (!response.ok) throw new Error(`expression raster HTTP ${response.status}`);
      this.sentGeneration = generation;
    } catch (error) {
      console.error('Isaac expression raster upload failed', error);
      // A later expression frame retries naturally. Avoid a tight retry loop
      // when the simulator server is still starting or has been stopped.
      this.sentGeneration = generation;
    } finally {
      this.sending = false;
      if (this.sentGeneration !== this.generation) void this.flush();
    }
  }
}

const image = document.getElementById('expression-image');
const lottieContainer = document.getElementById('expression-lottie');
const isaacRaster = CAPTURE_ENABLED ? new IsaacExpressionRaster() : null;
const display = new ExpressionDisplay({
  image,
  lottieContainer,
  faceProvider: () => isaacRaster,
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
