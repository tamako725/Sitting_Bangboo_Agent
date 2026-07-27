import * as THREE from 'three';
import lottie from 'lottie-web/build/player/lottie_light_canvas';

const SCREEN_WIDTH = 0.148;
const SCREEN_HEIGHT = SCREEN_WIDTH * (262 / 640);
const CANVAS_WIDTH = 640;
const CANVAS_HEIGHT = 262;

function screenGeometry() {
  const halfWidth = SCREEN_WIDTH / 2;
  const halfHeight = SCREEN_HEIGHT / 2;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    0.0035, -halfWidth, -halfHeight,
    0.0035, halfWidth, -halfHeight,
    0.0035, halfWidth, halfHeight,
    0.0035, -halfWidth, halfHeight,
  ], 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute([
    0, 0, 1, 0, 1, 1, 0, 1,
  ], 2));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.computeVertexNormals();
  return geometry;
}

export class FaceDisplay {
  constructor(robot) {
    this.robot = robot;
    this.currentKey = null;
    this.imageCache = new Map();
    this.lottieAnimation = null;
    this.lottieAnimations = new Map();
    this.activeLottieSource = null;
    this.lottieReady = false;
    this.pendingLottieFrame = 0;
    this.canvas = document.createElement('canvas');
    this.resetDrawingContext();
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.drawBlack();
  }

  attach() {
    const yawLink = this.robot.getLink?.('yaw_link')?.threeObject
      ?? this.robot.links?.yaw_link;
    if (!yawLink) throw new Error('模型缺少 yaw_link，无法安装面屏');

    const mount = new THREE.Group();
    mount.name = 'BangbooFaceDisplay';
    mount.position.set(0.085, 0, 0.05 - SCREEN_WIDTH / 2 + 0.06);
    mount.rotation.y = THREE.MathUtils.degToRad(-25);

    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(0.006, SCREEN_WIDTH + 0.012, SCREEN_HEIGHT + 0.012),
      new THREE.MeshBasicMaterial({ color: 0x030303 }),
    );
    const screen = new THREE.Mesh(
      screenGeometry(),
      new THREE.MeshBasicMaterial({ map: this.texture, toneMapped: false, side: THREE.DoubleSide }),
    );
    mount.add(frame, screen);
    yawLink.add(mount);
  }

  show(frame) {
    if (this.lottieAnimation) return;
    if (!frame?.url || frame.key === this.currentKey) return;
    this.currentKey = frame.key;
    const image = this.imageFor(frame.url);
    const draw = () => {
      if (this.currentKey !== frame.key || !image.naturalWidth) return;
      this.context.fillStyle = '#000';
      this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
      this.context.drawImage(image, 0, 0, this.canvas.width, this.canvas.height);
      this.texture.needsUpdate = true;
    };
    if (image.complete) draw();
    else image.addEventListener('load', draw, { once: true });
  }

  preload(frames) {
    frames.forEach((frame) => { if (frame?.url) this.imageFor(frame.url); });
  }

  preparePngSequence() {
    this.destroyLottie();
    this.currentKey = null;
    this.resetDrawingContext();
    this.drawBlack();
  }

  loadLottie(animationData) {
    this.loadLottieSources([{
      id: 'direct',
      animationData,
    }]);
  }

  loadLottieSources(sources) {
    this.destroyLottie();
    this.currentKey = null;
    this.lottieReady = false;
    this.pendingLottieFrame = 0;
    this.resetDrawingContext();
    this.drawBlack();

    this.activeLottieSource = sources[0]?.id ?? null;
    sources.forEach(({ id, animationData }) => {
      const canvas = document.createElement('canvas');
      canvas.width = CANVAS_WIDTH;
      canvas.height = CANVAS_HEIGHT;
      const context = canvas.getContext('2d', { alpha: false });
      context.fillStyle = '#000';
      context.fillRect(0, 0, canvas.width, canvas.height);
      const surface = {
        id,
        canvas,
        context,
        player: null,
        ready: false,
        pendingFrame: 0,
        listeners: null,
      };
      const player = lottie.loadAnimation({
        renderer: 'canvas',
        loop: false,
        autoplay: false,
        animationData: structuredClone(animationData),
        rendererSettings: {
          context,
          clearCanvas: true,
          preserveAspectRatio: 'xMidYMid meet',
          dpr: 1,
        },
      });
      const drawActiveSurface = () => {
        if (this.activeLottieSource === id) this.drawLottieSurface(surface);
      };
      const showPendingFrame = () => {
        if (this.lottieAnimations.get(id) !== surface) return;
        surface.ready = true;
        player.goToAndStop(surface.pendingFrame, true);
        drawActiveSurface();
      };
      player.addEventListener('drawnFrame', drawActiveSurface);
      player.addEventListener('DOMLoaded', showPendingFrame);
      surface.player = player;
      surface.listeners = { drawActiveSurface, showPendingFrame };
      this.lottieAnimations.set(id, surface);
    });
    this.lottieAnimation = this.lottieAnimations.get('direct')?.player ?? null;
  }

  showLottie(frameIndex) {
    this.showLottieSource('direct', frameIndex);
  }

  showLottieSource(sourceId, frameIndex) {
    const surface = this.lottieAnimations.get(sourceId);
    if (!surface) return;
    const key = `lottie:${sourceId}:${frameIndex}`;
    if (key === this.currentKey) return;
    this.currentKey = key;
    this.activeLottieSource = sourceId;
    this.pendingLottieFrame = frameIndex;
    surface.pendingFrame = frameIndex;
    this.lottieReady = surface.ready;
    if (surface.ready) {
      surface.player.goToAndStop(frameIndex, true);
      this.drawLottieSurface(surface);
    }
  }

  drawLottieSurface(surface) {
    if (this.activeLottieSource !== surface.id) return;
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.context.drawImage(surface.canvas, 0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }

  clear() {
    this.destroyLottie();
    this.currentKey = null;
    this.resetDrawingContext();
    this.drawBlack();
  }

  drawBlack() {
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }

  imageFor(url) {
    if (!this.imageCache.has(url)) {
      const image = new Image();
      image.decoding = 'async';
      image.src = url;
      this.imageCache.set(url, image);
    }
    return this.imageCache.get(url);
  }

  destroyLottie() {
    for (const surface of this.lottieAnimations.values()) {
      const { drawActiveSurface, showPendingFrame } = surface.listeners ?? {};
      if (drawActiveSurface) {
        surface.player.removeEventListener('drawnFrame', drawActiveSurface);
      }
      if (showPendingFrame) {
        surface.player.removeEventListener('DOMLoaded', showPendingFrame);
      }
      surface.player.destroy();
    }
    this.lottieAnimations.clear();
    this.lottieAnimation = null;
    this.lottieListeners = null;
    this.activeLottieSource = null;
    this.lottieReady = false;
  }

  resetDrawingContext() {
    this.canvas.width = CANVAS_WIDTH;
    this.canvas.height = CANVAS_HEIGHT;
    this.context = this.canvas.getContext('2d', { alpha: false });
    this.context.imageSmoothingEnabled = true;
  }
}
