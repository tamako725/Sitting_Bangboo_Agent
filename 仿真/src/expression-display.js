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
      const animation = lottie.loadAnimation({
        container: this.lottieContainer,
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
      this.animation = animation;
      animation.addEventListener('DOMLoaded', () => {
        if (token !== this.token || animation !== this.animation) return;
        this.animationReady = true;
        this.currentCanvas = this.lottieContainer.querySelector('canvas');
        this.applyLottieFrame(true);
        this.onReady?.();
      });
      const failed = () => {
        if (token === this.token && animation === this.animation) {
          this.fail(new Error('Lottie 动画解析失败'));
        }
      };
      animation.addEventListener('data_failed', failed);
      animation.addEventListener('error', failed);
    } catch (error) {
      if (token === this.token) this.fail(error);
    }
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
    requestAnimationFrame(() => {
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
    this.destroyAnimation();
    this.assetKey = assetKey;
    this.type = type;
    this.inPoint = 0;
    this.appliedFrame = null;
    this.currentCanvas = null;
    this.lottieContainer.replaceChildren();
    return this.token;
  }

  destroyAnimation() {
    if (this.animation) this.animation.destroy();
    this.animation = null;
    this.animationReady = false;
  }

  fail(error) {
    console.error('Expression rendering failed', error);
    this.onError?.(error);
  }

  clear() {
    this.token += 1;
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
