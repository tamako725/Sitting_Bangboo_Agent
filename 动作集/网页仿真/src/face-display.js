import * as THREE from 'three';

const SCREEN_WIDTH = 0.148;
const SCREEN_HEIGHT = SCREEN_WIDTH * (262 / 640);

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
    this.canvas = document.createElement('canvas');
    this.canvas.width = 640;
    this.canvas.height = 262;
    this.context = this.canvas.getContext('2d', { alpha: false });
    this.context.imageSmoothingEnabled = true;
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

  clear() {
    if (this.currentKey === null) return;
    this.currentKey = null;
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
}
