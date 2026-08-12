import lottie from 'lottie-web/build/player/lottie_light_canvas.js';

const expressionType = (expression) => expression?.type ?? 'image';
const expressionAssetKey = (expression) =>
  `${expressionType(expression)}:${expression?.asset_version ?? expression?.version ?? 0}`;

const TRANSITION_URL = '/api/expression-transition';
const TRANSITION_CLOSED_FRAME = 100;
const TRANSITION_FADE_MS = 120;
const TRANSITION_HOLD_MS = 40;
const CLEAR_GRACE_MS = 5000;

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const smoothStep = (value) => value * value * (3 - 2 * value);

export function relativeLottieFrame(absoluteFrame, inPoint) {
  if (!Number.isInteger(absoluteFrame) || !Number.isInteger(inPoint)) {
    throw new Error('Lottie absolute frame and in point must be integers');
  }
  return absoluteFrame - inPoint;
}

export class ExpressionDisplay {
  constructor({ image, lottieContainer, faceProvider, onError, onReady }) {
    this.image = image;
    this.lottieContainer = lottieContainer;
    this.faceProvider = faceProvider;
    this.onError = onError;
    this.onReady = onReady;

    this.assetKey = null;
    this.type = null;
    this.animation = null;
    this.animationReady = false;
    this.desiredFrame = 0;
    this.inPoint = 0;
    this.appliedFrame = null;
    this.currentCanvas = null;

    this.current = null;
    this.pending = null;
    this.loadingAssetKey = null;
    this.loadingType = null;
    this.loadingDesiredFrame = 0;
    this.transitionAsset = null;
    this.queuedExpression = null;
    this.loadingToken = 0;
    this.transitionToken = 0;
    this.transitioning = false;
    this.clearTimer = null;
    this.faceFrame = 0;
    this.faceBlendCanvas = document.createElement('canvas');
    this.faceBlendCanvas.width = 640;
    this.faceBlendCanvas.height = 262;
    this.faceBlendContext = this.faceBlendCanvas.getContext('2d', { alpha: false });

    this.image.classList.remove('visible');
    this.image.removeAttribute('src');
    this.lottieContainer.replaceChildren();
    void this.preloadTransition();
  }

  show(expression) {
    if (!expression?.active || !expression.url) {
      // Agent may briefly publish `clear` between two actions. Keep the last
      // rendered face during that gap instead of exposing the black surface.
      if ((this.current || this.loadingAssetKey) && this.clearTimer === null) {
        this.clearTimer = window.setTimeout(() => {
          this.clearTimer = null;
          this.clear();
        }, CLEAR_GRACE_MS);
      }
      return;
    }
    this.cancelDeferredClear();

    const type = expressionType(expression);
    if (!['image', 'lottie'].includes(type)) {
      this.fail(new Error(`不支持的表情资源类型：${type}`));
      return;
    }
    const assetKey = expressionAssetKey(expression);
    const desiredFrame = Number.isInteger(expression.frame) ? expression.frame : 0;

    if (this.current?.assetKey === assetKey && this.current.type === type) {
      this.current.desiredFrame = desiredFrame;
      this.renderRecordFrame(this.current);
      return;
    }
    if (this.pending?.assetKey === assetKey && this.pending.type === type) {
      this.pending.desiredFrame = desiredFrame;
      this.renderRecordFrame(this.pending);
      return;
    }
    if (this.loadingAssetKey === assetKey && this.loadingType === type) {
      this.loadingDesiredFrame = desiredFrame;
      return;
    }
    if (this.transitioning) {
      this.queuedExpression = { ...expression };
      return;
    }
    void this.load(expression, assetKey, type, desiredFrame);
  }

  async preloadTransition() {
    try {
      const record = await this.createLottieRecord({
        url: TRANSITION_URL,
        in_point: 0,
      }, 'transition:closed-eyes', TRANSITION_CLOSED_FRAME, true);
      if (this.transitionAsset) this.destroyRecord(this.transitionAsset);
      this.transitionAsset = record;
    } catch (error) {
      // The transition is optional: an atomic, old-frame-preserving swap is
      // still safe if an installation does not contain the shared asset.
      console.warn('Expression blink transition unavailable', error);
    }
  }

  async load(expression, assetKey, type, desiredFrame) {
    const token = ++this.loadingToken;
    this.loadingAssetKey = assetKey;
    this.loadingType = type;
    this.loadingDesiredFrame = desiredFrame;
    if (this.pending) {
      this.destroyRecord(this.pending);
      this.pending = null;
    }
    try {
      const record = type === 'lottie'
        ? await this.createLottieRecord(expression, assetKey, desiredFrame)
        : await this.createImageRecord(expression, assetKey);
      if (token !== this.loadingToken) {
        this.destroyRecord(record);
        return;
      }
      record.desiredFrame = this.loadingDesiredFrame;
      this.renderRecordFrame(record);
      await nextFrame();
      if (token !== this.loadingToken) {
        this.destroyRecord(record);
        return;
      }
      this.loadingAssetKey = null;
      this.loadingType = null;
      this.pending = record;
      await this.transitionTo(record, token);
    } catch (error) {
      if (token === this.loadingToken) {
        this.loadingAssetKey = null;
        this.loadingType = null;
        this.pending = null;
        // A failed or stale HTTP request must never remove the face that is
        // already on screen.
        this.fail(error);
      }
    }
  }

  async createLottieRecord(expression, assetKey, desiredFrame, cached = false) {
    const response = await fetch(expression.url, {
      cache: cached ? 'force-cache' : 'no-store',
    });
    if (!response.ok) throw new Error(`Lottie JSON HTTP ${response.status}`);
    const animationData = await response.json();
    const element = document.createElement('div');
    element.className = 'expression-asset-layer';
    this.lottieContainer.append(element);
    const animation = lottie.loadAnimation({
      container: element,
      renderer: 'canvas',
      loop: false,
      autoplay: false,
      animationData,
      rendererSettings: {
        clearCanvas: true,
        preserveAspectRatio: 'xMidYMid meet',
      },
    });
    animation.setSubframe(false);
    const record = {
      assetKey,
      type: 'lottie',
      element,
      animation,
      surface: null,
      ready: false,
      inPoint: Number.isInteger(expression.in_point) ? expression.in_point : 0,
      desiredFrame,
      appliedFrame: null,
      cached,
    };
    try {
      await new Promise((resolve, reject) => {
        animation.addEventListener('DOMLoaded', resolve);
        animation.addEventListener('data_failed', () => reject(
          new Error('Lottie 动画解析失败')));
        animation.addEventListener('error', () => reject(
          new Error('Lottie 动画解析失败')));
      });
      record.surface = element.querySelector('canvas');
      if (!record.surface) throw new Error('Lottie Canvas 未创建');
      record.ready = true;
      this.renderRecordFrame(record, true);
      await nextFrame();
      return record;
    } catch (error) {
      this.destroyRecord(record);
      throw error;
    }
  }

  async createImageRecord(expression, assetKey) {
    const element = document.createElement('img');
    element.className = 'expression-asset-layer';
    element.alt = '';
    element.setAttribute('aria-hidden', 'true');
    this.lottieContainer.append(element);
    const record = {
      assetKey,
      type: 'image',
      element,
      animation: null,
      surface: element,
      ready: false,
      desiredFrame: 0,
      appliedFrame: 0,
      cached: false,
    };
    try {
      await new Promise((resolve, reject) => {
        element.onload = resolve;
        element.onerror = () => reject(new Error('PNG 表情加载失败'));
        element.src = expression.url;
        if (element.complete && element.naturalWidth) resolve();
      });
      record.ready = true;
      return record;
    } catch (error) {
      this.destroyRecord(record);
      throw error;
    }
  }

  renderRecordFrame(record, force = false) {
    if (!record?.ready || record.type !== 'lottie' || !record.surface) return;
    if (!force && record.appliedFrame === record.desiredFrame) return;
    const relativeFrame = relativeLottieFrame(record.desiredFrame, record.inPoint);
    record.animation.goToAndStop(relativeFrame, true);
    record.appliedFrame = record.desiredFrame;
    if (record === this.current && !this.transitioning) {
      const key = `${record.assetKey}:${record.appliedFrame}`;
      requestAnimationFrame(() => {
        if (record === this.current && !this.transitioning) {
          this.faceProvider()?.showCanvas(record.surface, key);
        }
      });
    }
  }

  async transitionTo(target, loadingToken) {
    if (!this.current) {
      this.pending = null;
      this.activate(target);
      this.onReady?.();
      return;
    }
    if (!this.transitionAsset?.ready) {
      const previous = this.current;
      this.pending = null;
      this.activate(target);
      this.destroyRecord(previous);
      this.onReady?.();
      return;
    }

    const transitionToken = ++this.transitionToken;
    this.transitioning = true;
    const previous = this.current;
    const closed = this.transitionAsset;
    this.showLayer(previous, true, 1);
    this.showLayer(closed, true, 0);
    this.showLayer(target, true, 0);

    const firstHalf = await this.crossFade(
      previous, closed, TRANSITION_FADE_MS, transitionToken);
    if (!firstHalf || loadingToken !== this.loadingToken) return;
    this.showLayer(previous, false);
    this.destroyRecord(previous);
    if (TRANSITION_HOLD_MS > 0) {
      await new Promise((resolve) => window.setTimeout(resolve, TRANSITION_HOLD_MS));
    }
    if (transitionToken !== this.transitionToken) return;
    const secondHalf = await this.crossFade(
      closed, target, TRANSITION_FADE_MS, transitionToken);
    if (!secondHalf || loadingToken !== this.loadingToken) return;

    this.showLayer(closed, false);
    this.pending = null;
    this.transitioning = false;
    this.activate(target);
    this.onReady?.();
    const queued = this.queuedExpression;
    this.queuedExpression = null;
    if (queued) this.show(queued);
  }

  crossFade(from, to, duration, token) {
    return new Promise((resolve) => {
      const startedAt = performance.now();
      from.element.style.zIndex = '1';
      to.element.style.zIndex = '2';
      const step = (now) => {
        if (token !== this.transitionToken) {
          resolve(false);
          return;
        }
        const ratio = Math.min(1, Math.max(0, (now - startedAt) / duration));
        const opacity = smoothStep(ratio);
        this.showLayer(from, true, 1);
        this.showLayer(to, true, opacity);
        this.composeFace(from, to, opacity);
        if (ratio < 1) requestAnimationFrame(step);
        else resolve(true);
      };
      requestAnimationFrame(step);
    });
  }

  composeFace(from, to, opacity) {
    const context = this.faceBlendContext;
    if (!context || !from?.surface || !to?.surface) return;
    const { width, height } = this.faceBlendCanvas;
    context.globalAlpha = 1;
    context.fillStyle = '#000';
    context.fillRect(0, 0, width, height);
    context.drawImage(from.surface, 0, 0, width, height);
    context.globalAlpha = opacity;
    context.drawImage(to.surface, 0, 0, width, height);
    context.globalAlpha = 1;
    this.faceFrame += 1;
    this.faceProvider()?.showCanvas(
      this.faceBlendCanvas,
      `expression-transition:${this.faceFrame}`,
    );
  }

  activate(record) {
    this.current = record;
    this.assetKey = record.assetKey;
    this.type = record.type;
    this.animation = record.animation;
    this.animationReady = record.ready;
    this.desiredFrame = record.desiredFrame;
    this.inPoint = record.inPoint ?? 0;
    this.appliedFrame = record.appliedFrame;
    this.currentCanvas = record.type === 'lottie' ? record.surface : null;
    record.element.style.zIndex = '1';
    this.lottieContainer.classList.add('visible');
    this.showLayer(record, true, 1);
    this.refreshFace();
  }

  showLayer(record, visible, opacity = 1) {
    if (!record?.element) return;
    record.element.classList.toggle('visible', visible);
    record.element.style.opacity = String(opacity);
  }

  refreshFace() {
    if (!this.current?.surface || this.transitioning) return;
    const key = this.current.type === 'lottie'
      ? `${this.current.assetKey}:${this.current.appliedFrame ?? this.current.desiredFrame}`
      : this.current.assetKey;
    if (this.current.type === 'image') {
      this.faceProvider()?.showImage(this.current.surface, key);
    } else {
      this.faceProvider()?.showCanvas(this.current.surface, key);
    }
  }

  destroyRecord(record) {
    if (!record) return;
    if (record.animation) record.animation.destroy();
    record.element?.remove();
  }

  cancelDeferredClear() {
    if (this.clearTimer !== null) {
      window.clearTimeout(this.clearTimer);
      this.clearTimer = null;
    }
  }

  fail(error) {
    console.error('Expression rendering failed', error);
    this.onError?.(error);
  }

  clear() {
    this.cancelDeferredClear();
    this.loadingToken += 1;
    this.loadingAssetKey = null;
    this.loadingType = null;
    this.transitionToken += 1;
    this.transitioning = false;
    this.queuedExpression = null;
    if (this.pending && this.pending !== this.current) this.destroyRecord(this.pending);
    this.destroyRecord(this.current);
    this.pending = null;
    this.current = null;
    this.assetKey = null;
    this.type = null;
    this.animation = null;
    this.animationReady = false;
    this.currentCanvas = null;
    this.appliedFrame = null;
    this.image.removeAttribute('src');
    this.image.classList.remove('visible');
    for (const child of [...this.lottieContainer.children]) {
      if (child !== this.transitionAsset?.element) child.remove();
    }
    this.showLayer(this.transitionAsset, false);
    this.lottieContainer.classList.remove('visible');
    this.faceProvider()?.clear();
    this.onReady?.();
  }
}
