import lottie from 'lottie-web/build/player/lottie_light_canvas.js';

const expressionType = (expression) => expression?.type ?? 'image';
const expressionAssetKey = (expression) =>
  `${expressionType(expression)}:${expression?.asset_version ?? expression?.version ?? 0}`;

export function relativeLottieFrame(absoluteFrame, inPoint) {
  if (!Number.isInteger(absoluteFrame) || !Number.isInteger(inPoint)) {
    throw new Error('Lottie absolute frame and in point must be integers');
  }
  return absoluteFrame - inPoint;
}

export class ExpressionDisplay {
  constructor({
    image,
    lottieContainer,
    faceProvider,
    onError,
    onReady,
    lottiePlayer = lottie,
    fetchImpl = (...args) => fetch(...args),
    requestFrame = (callback) => requestAnimationFrame(callback),
  }) {
    this.image = image;
    this.lottieContainer = lottieContainer;
    this.faceProvider = faceProvider;
    this.onError = onError;
    this.onReady = onReady;
    this.lottiePlayer = lottiePlayer;
    this.fetchImpl = fetchImpl;
    this.requestFrame = requestFrame;
    this.assetKey = null;
    this.type = null;
    this.animation = null;
    this.currentLayer = null;
    this.animationReady = false;
    this.desiredFrame = 0;
    this.inPoint = 0;
    this.appliedFrame = null;
    this.currentCanvas = null;
    this.pendingAssetKey = null;
    this.pendingAnimation = null;
    this.pendingLayer = null;
    this.pendingFrame = 0;
    this.pendingInPoint = 0;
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
    if (assetKey === this.assetKey && this.type === 'lottie') {
      this.applyLottieFrame();
    } else if (assetKey === this.pendingAssetKey) {
      this.pendingFrame = this.desiredFrame;
    } else {
      void this.loadLottie(expression, assetKey);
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
    const token = this.beginPendingAsset(assetKey);
    this.pendingInPoint = Number.isInteger(expression.in_point) ? expression.in_point : 0;
    this.pendingFrame = this.desiredFrame;
    this.lottieContainer.classList.add('visible');
    try {
      const response = await this.fetchImpl(expression.url, { cache: 'no-store' });
      if (!response.ok) throw new Error(`Lottie JSON HTTP ${response.status}`);
      const animationData = await response.json();
      if (token !== this.token) return;
      const layer = this.lottieContainer.ownerDocument.createElement('div');
      layer.className = 'expression-lottie-layer';
      layer.style.visibility = 'hidden';
      this.lottieContainer.append(layer);
      const animation = this.lottiePlayer.loadAnimation({
        container: layer,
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
      this.pendingAnimation = animation;
      this.pendingLayer = layer;
      animation.addEventListener('DOMLoaded', () => {
        if (token !== this.token || animation !== this.pendingAnimation) return;
        const canvas = layer.querySelector('canvas');
        if (!canvas) {
          this.failPending(token, new Error('Lottie 动画没有生成Canvas'));
          return;
        }
        this.renderPendingFrame(token, animation, layer, canvas, assetKey);
      });
      const failed = () => {
        if (token === this.token && animation === this.pendingAnimation) {
          this.failPending(token, new Error('Lottie 动画解析失败'));
        }
      };
      animation.addEventListener('data_failed', failed);
      animation.addEventListener('error', failed);
    } catch (error) {
      if (token === this.token) this.failPending(token, error);
    }
  }

  renderPendingFrame(token, animation, layer, canvas, assetKey) {
    if (token !== this.token || animation !== this.pendingAnimation) return;
    const absoluteFrame = this.pendingFrame;
    animation.goToAndStop(
      relativeLottieFrame(absoluteFrame, this.pendingInPoint),
      true,
    );
    this.requestFrame(() => {
      if (token !== this.token || animation !== this.pendingAnimation) return;
      if (absoluteFrame !== this.pendingFrame) {
        this.renderPendingFrame(token, animation, layer, canvas, assetKey);
        return;
      }
      this.commitPendingLottie(animation, layer, canvas, assetKey, absoluteFrame);
    });
  }

  commitPendingLottie(animation, layer, canvas, assetKey, absoluteFrame) {
    const oldAnimation = this.animation;
    const oldLayer = this.currentLayer;
    layer.style.visibility = 'visible';
    this.animation = animation;
    this.currentLayer = layer;
    this.currentCanvas = canvas;
    this.assetKey = assetKey;
    this.type = 'lottie';
    this.inPoint = this.pendingInPoint;
    this.desiredFrame = absoluteFrame;
    this.appliedFrame = absoluteFrame;
    this.animationReady = true;
    this.pendingAssetKey = null;
    this.pendingAnimation = null;
    this.pendingLayer = null;
    this.image.classList.remove('visible');
    this.image.removeAttribute('src');
    if (oldAnimation) oldAnimation.destroy();
    if (oldLayer && oldLayer !== layer) oldLayer.remove();
    for (const child of [...this.lottieContainer.children]) {
      if (child !== layer) child.remove();
    }
    this.faceProvider()?.showCanvas(canvas, `${assetKey}:${absoluteFrame}`);
    this.onReady?.();
  }

  applyLottieFrame(force = false) {
    if (!this.animationReady || !this.animation || !this.currentCanvas) return;
    if (!force && this.appliedFrame === this.desiredFrame) return;
    const absoluteFrame = this.desiredFrame;
    // lottie-web seeks relative to animationData.ip and adds firstFrame while rendering.
    const relativeFrame = relativeLottieFrame(absoluteFrame, this.inPoint);
    this.animation.goToAndStop(relativeFrame, true);
    this.appliedFrame = absoluteFrame;
    const token = this.token;
    this.requestFrame(() => {
      if (token !== this.token
          || absoluteFrame !== this.appliedFrame
          || !this.currentCanvas) return;
      this.faceProvider()?.showCanvas(
        this.currentCanvas,
        `${this.assetKey}:${absoluteFrame}`,
      );
    });
  }

  refreshFace() {
    if (this.type === 'image' && this.image.complete && this.image.naturalWidth) {
      this.faceProvider()?.showImage(this.image, this.assetKey);
    } else if (this.type === 'lottie' && this.currentCanvas) {
      this.faceProvider()?.showCanvas(
        this.currentCanvas,
        `${this.assetKey}:${this.appliedFrame ?? this.desiredFrame}`,
      );
    }
  }

  beginAsset(assetKey, type) {
    this.token += 1;
    this.destroyPendingAnimation();
    this.destroyAnimation();
    this.assetKey = assetKey;
    this.type = type;
    this.inPoint = 0;
    this.appliedFrame = null;
    this.currentCanvas = null;
    this.lottieContainer.replaceChildren();
    return this.token;
  }

  beginPendingAsset(assetKey) {
    this.token += 1;
    this.destroyPendingAnimation();
    this.pendingAssetKey = assetKey;
    return this.token;
  }

  destroyAnimation() {
    if (this.animation) this.animation.destroy();
    if (this.currentLayer) this.currentLayer.remove();
    this.animation = null;
    this.currentLayer = null;
    this.animationReady = false;
  }

  destroyPendingAnimation() {
    if (this.pendingAnimation) this.pendingAnimation.destroy();
    if (this.pendingLayer) this.pendingLayer.remove();
    this.pendingAssetKey = null;
    this.pendingAnimation = null;
    this.pendingLayer = null;
  }

  failPending(token, error) {
    if (token !== this.token) return;
    this.destroyPendingAnimation();
    this.fail(error);
  }

  fail(error) {
    console.error('Expression rendering failed', error);
    this.onError?.(error);
  }

  clear() {
    this.token += 1;
    this.destroyPendingAnimation();
    this.destroyAnimation();
    this.assetKey = null;
    this.type = null;
    this.currentCanvas = null;
    this.appliedFrame = null;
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
