import lottie from 'lottie-web/build/player/lottie_light_canvas.js';

export const GAZE_LAYER_NAMES = Object.freeze({
  left: '常态左眼',
  right: '常态右眼',
});
export const GAZE_LIMITS = Object.freeze({
  left_x: 48,
  left_y: 22,
  right_x: 48,
  right_y: 22,
});

const expressionType = (expression) => expression?.type ?? 'image';
const expressionAssetKey = (expression) =>
  `${expressionType(expression)}:${expression?.asset_version ?? expression?.version ?? 0}`;
const finiteClamped = (value, limit) => {
  const number = Number(value);
  return Number.isFinite(number) ? Math.min(limit, Math.max(-limit, number)) : 0;
};

export function normalizeGaze(gaze) {
  return {
    left_x: finiteClamped(gaze?.left_x, GAZE_LIMITS.left_x),
    left_y: finiteClamped(gaze?.left_y, GAZE_LIMITS.left_y),
    right_x: finiteClamped(gaze?.right_x, GAZE_LIMITS.right_x),
    right_y: finiteClamped(gaze?.right_y, GAZE_LIMITS.right_y),
  };
}

export function relativeLottieFrame(absoluteFrame, inPoint) {
  if (!Number.isInteger(absoluteFrame) || !Number.isInteger(inPoint)) {
    throw new Error('Lottie absolute frame and in point must be integers');
  }
  return absoluteFrame - inPoint;
}

/*
 * Canvas Lottie does not expose a supported per-layer transform API. Build
 * independent transparent render passes in the original bottom-to-top order,
 * then offset only the two exact normal-eye layers as compositor-backed DOM
 * layers. This avoids repainting a full 640x262 composite for every gaze tick.
 * Grouping adjacent non-eye layers keeps the number of Lottie instances small.
 */
export function lottieLayerPasses(animationData) {
  if (!Array.isArray(animationData?.layers)) return [];
  const passes = [];
  let baseIndices = [];
  const flushBase = () => {
    if (!baseIndices.length) return;
    passes.push({ kind: 'base', indices: baseIndices });
    baseIndices = [];
  };
  for (let index = animationData.layers.length - 1; index >= 0; index -= 1) {
    const name = animationData.layers[index]?.nm;
    const eye = name === GAZE_LAYER_NAMES.left
      ? 'left'
      : name === GAZE_LAYER_NAMES.right ? 'right' : null;
    if (!eye) {
      baseIndices.push(index);
      continue;
    }
    flushBase();
    passes.push({ kind: 'eye', eye, name, indices: [index] });
  }
  flushBase();
  return passes;
}

export function animationDataForPass(animationData, pass) {
  const copy = JSON.parse(JSON.stringify(animationData));
  const visible = new Set(pass.indices);
  copy.layers.forEach((layer, index) => {
    layer.hd = Boolean(layer.hd) || !visible.has(index);
  });
  return copy;
}

function gazeKey(gaze) {
  return `${gaze.left_x},${gaze.left_y},${gaze.right_x},${gaze.right_y}`;
}

function gazeTransform(pass, gaze) {
  if (pass.kind !== 'eye') return 'translate3d(0, 0, 0)';
  const xPercent = (gaze[`${pass.eye}_x`] / 640) * 100;
  const yPercent = (gaze[`${pass.eye}_y`] / 262) * 100;
  return `translate3d(${xPercent.toFixed(4)}%, ${yPercent.toFixed(4)}%, 0)`;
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
    this.animations = [];
    this.animationReady = false;
    this.desiredFrame = 0;
    this.desiredGaze = normalizeGaze();
    this.inPoint = 0;
    this.appliedFrame = null;
    this.appliedGazeKey = null;
    this.currentRenderKey = null;
    this.token = 0;
  }

  show(expression) {
    if (!expression?.active || !expression.url) {
      if (this.assetKey !== null) this.clear();
      return;
    }
    const type = expressionType(expression);
    const assetKey = expressionAssetKey(expression);
    if (type === 'image') {
      if (assetKey !== this.assetKey || this.type !== 'image') {
        this.showImage(expression, assetKey);
      }
      return;
    }
    if (type !== 'lottie') {
      this.fail(new Error(`不支持的表情资源类型：${type}`));
      return;
    }

    this.desiredFrame = Number.isInteger(expression.frame) ? expression.frame : 0;
    this.desiredGaze = normalizeGaze(expression.gaze);
    if (assetKey !== this.assetKey || this.type !== 'lottie') {
      void this.loadLottie(expression, assetKey);
    } else {
      this.applyLottieFrame();
    }
  }

  showImage(expression, assetKey) {
    const token = this.beginAsset(assetKey, 'image');
    this.image.classList.add('visible');
    this.lottieContainer.classList.remove('visible');
    const draw = () => {
      if (token !== this.token || this.type !== 'image' || !this.image.naturalWidth) return;
      this.faceProvider()?.showImage(this.image, assetKey);
      this.onReady?.();
    };
    this.image.onload = draw;
    this.image.onerror = () => {
      if (token === this.token) this.fail(new Error('PNG 表情加载失败'));
    };
    this.image.src = expression.url;
    if (this.image.complete) draw();
  }

  async loadLottie(expression, assetKey) {
    const token = this.beginAsset(assetKey, 'lottie');
    this.inPoint = Number.isInteger(expression.in_point) ? expression.in_point : 0;
    this.image.classList.remove('visible');
    this.image.removeAttribute('src');
    this.lottieContainer.classList.add('visible');
    try {
      const response = await fetch(expression.url, { cache: 'no-store' });
      if (!response.ok) throw new Error(`Lottie JSON HTTP ${response.status}`);
      const animationData = await response.json();
      if (token !== this.token) return;

      const passes = lottieLayerPasses(animationData);
      if (!passes.length) throw new Error('Lottie 动画不包含顶层图层');
      let readyCount = 0;
      this.animations = passes.map((pass) => {
        const canvas = document.createElement('canvas');
        canvas.width = 640;
        canvas.height = 262;
        canvas.className = pass.kind === 'eye'
          ? 'expression-lottie-pass expression-lottie-eye'
          : 'expression-lottie-pass';
        canvas.setAttribute('aria-hidden', 'true');
        const animation = lottie.loadAnimation({
          renderer: 'canvas',
          loop: false,
          autoplay: false,
          animationData: animationDataForPass(animationData, pass),
          rendererSettings: {
            context: canvas.getContext('2d'),
            clearCanvas: true,
            preserveAspectRatio: 'xMidYMid meet',
            dpr: 1,
          },
        });
        animation.setSubframe(false);
        const item = { animation, canvas, pass, ready: false };
        const markReady = () => {
          if (token !== this.token || !this.animations.includes(item)) return;
          if (item.ready) return;
          item.ready = true;
          readyCount += 1;
          if (readyCount !== passes.length) return;
          this.animationReady = true;
          this.applyLottieFrame(true);
          this.onReady?.();
        };
        animation.addEventListener('DOMLoaded', markReady);
        // A context-backed Canvas renderer can finish synchronously before the
        // listener above is registered.
        if (animation.isLoaded) queueMicrotask(markReady);
        const failed = () => {
          if (token === this.token && this.animations.includes(item)) {
            this.fail(new Error('Lottie 动画解析失败'));
          }
        };
        animation.addEventListener('data_failed', failed);
        animation.addEventListener('error', failed);
        return item;
      });
      this.lottieContainer.replaceChildren(
        ...this.animations.map(({ canvas }) => canvas),
      );
    } catch (error) {
      if (token === this.token) this.fail(error);
    }
  }

  applyLottieFrame(force = false) {
    if (!this.animationReady || !this.animations.length) return;
    const nextGazeKey = gazeKey(this.desiredGaze);
    const frameChanged = force || this.appliedFrame !== this.desiredFrame;
    const gazeChanged = force || this.appliedGazeKey !== nextGazeKey;
    if (!frameChanged && !gazeChanged) return;
    const absoluteFrame = this.desiredFrame;
    if (frameChanged) {
      // lottie-web seeks relative to animationData.ip and adds firstFrame while rendering.
      const relativeFrame = relativeLottieFrame(absoluteFrame, this.inPoint);
      this.animations.forEach(
        ({ animation }) => animation.goToAndStop(relativeFrame, true),
      );
      this.appliedFrame = absoluteFrame;
    }
    this.appliedGazeKey = nextGazeKey;
    const renderKey = `${this.assetKey}:${absoluteFrame}:${nextGazeKey}`;
    this.currentRenderKey = renderKey;
    this.animations.forEach(({ canvas, pass }) => {
      if (gazeChanged) canvas.style.transform = gazeTransform(pass, this.desiredGaze);
    });
    this.faceProvider()?.showLottieLayers(
      this.animations,
      renderKey,
      this.desiredGaze,
      frameChanged,
    );
  }

  refreshFace() {
    if (this.type === 'image' && this.image.complete && this.image.naturalWidth) {
      this.faceProvider()?.showImage(this.image, this.assetKey);
    } else if (this.type === 'lottie' && this.animations.length && this.currentRenderKey) {
      this.faceProvider()?.showLottieLayers(
        this.animations,
        this.currentRenderKey,
        this.desiredGaze,
        true,
      );
    }
  }

  beginAsset(assetKey, type) {
    this.token += 1;
    this.destroyAnimations();
    this.assetKey = assetKey;
    this.type = type;
    this.inPoint = 0;
    this.appliedFrame = null;
    this.appliedGazeKey = null;
    this.currentRenderKey = null;
    this.lottieContainer.replaceChildren();
    return this.token;
  }

  destroyAnimations() {
    this.animations.forEach(({ animation }) => animation.destroy());
    this.animations = [];
    this.animationReady = false;
  }

  fail(error) {
    console.error('Expression rendering failed', error);
    this.onError?.(error);
  }

  clear() {
    this.token += 1;
    this.destroyAnimations();
    this.assetKey = null;
    this.type = null;
    this.currentRenderKey = null;
    this.appliedFrame = null;
    this.appliedGazeKey = null;
    this.image.onload = null;
    this.image.onerror = null;
    this.image.removeAttribute('src');
    this.image.classList.remove('visible');
    this.lottieContainer.replaceChildren();
    this.lottieContainer.classList.remove('visible');
    this.faceProvider()?.clear();
    this.onReady?.();
  }
}
