import * as THREE from 'three';

const WIDTH = 0.148;
const HEIGHT = WIDTH * (262 / 640);
const LAYER_DEPTH_STEP = 0.00001;

function createScreenGeometry() {
  const halfWidth = WIDTH / 2;
  const halfHeight = HEIGHT / 2;
  const geometry = new THREE.BufferGeometry();
  // The robot display faces along +X: image width belongs on Y and image
  // height belongs on Z. PlaneGeometry is an X/Y plane and caused a 90° turn.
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
    this.canvas = document.createElement('canvas');
    this.canvas.width = 640;
    this.canvas.height = 262;
    this.context = this.canvas.getContext('2d', { alpha: false });
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.currentKey = null;
    this.mode = 'clear';
    this.lottieLayers = [];
    this.fillBlack();

    const link = robot.getLink?.('yaw_link')?.threeObject ?? robot.links?.yaw_link;
    if (!link) throw new Error('模型中缺少 yaw_link');
    this.mount = new THREE.Group();
    this.mount.position.set(0.085, 0, 0.05 - WIDTH / 2 + 0.06);
    this.mount.rotation.y = THREE.MathUtils.degToRad(-25);
    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(0.006, WIDTH + 0.012, HEIGHT + 0.012),
      new THREE.MeshBasicMaterial({ color: 0x020304 }),
    );
    this.screen = new THREE.Mesh(
      createScreenGeometry(),
      new THREE.MeshBasicMaterial({ map: this.texture, toneMapped: false, side: THREE.DoubleSide }),
    );
    this.mount.add(frame, this.screen);
    link.add(this.mount);
  }

  showImage(image, key) {
    if (!image || (this.mode === 'image' && key === this.currentKey)) return;
    this.destroyLottieLayers();
    this.mode = 'image';
    this.currentKey = key;
    const draw = () => {
      if (key !== this.currentKey || !image.naturalWidth) return;
      this.drawSurface(image);
    };
    if (image.complete) draw();
    else image.addEventListener('load', draw, { once: true });
  }

  showCanvas(canvas, key) {
    if (!canvas || (this.mode === 'canvas' && key === this.currentKey)) return;
    this.destroyLottieLayers();
    this.mode = 'canvas';
    this.currentKey = key;
    this.drawSurface(canvas);
  }

  showLottieLayers(items, key, gaze, frameChanged = true) {
    if (!Array.isArray(items) || !items.length) return;
    const sameLayers = this.lottieLayers.length === items.length
      && this.lottieLayers.every(({ canvas }, index) => canvas === items[index].canvas);
    if (!sameLayers) this.createLottieLayers(items);
    if (this.mode !== 'lottie') this.fillBlack();
    this.mode = 'lottie';
    this.currentKey = key;
    this.lottieLayers.forEach((layer) => {
      const { pass, mesh, texture } = layer;
      const x = pass.kind === 'eye' ? Number(gaze?.[`${pass.eye}_x`]) || 0 : 0;
      const y = pass.kind === 'eye' ? Number(gaze?.[`${pass.eye}_y`]) || 0 : 0;
      mesh.position.y = (x / 640) * WIDTH;
      mesh.position.z = -(y / 262) * HEIGHT;
      if (frameChanged) texture.needsUpdate = true;
    });
  }

  createLottieLayers(items) {
    this.destroyLottieLayers();
    this.lottieLayers = items.map(({ canvas, pass }, index) => {
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.minFilter = THREE.LinearFilter;
      texture.generateMipmaps = false;
      const material = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(createScreenGeometry(), material);
      mesh.position.x = (index + 1) * LAYER_DEPTH_STEP;
      mesh.renderOrder = 100 + index;
      this.mount.add(mesh);
      return { canvas, pass, texture, material, mesh };
    });
  }

  destroyLottieLayers() {
    this.lottieLayers.forEach(({ texture, material, mesh }) => {
      this.mount?.remove(mesh);
      mesh.geometry.dispose();
      material.dispose();
      texture.dispose();
    });
    this.lottieLayers = [];
  }

  drawSurface(surface) {
    this.fillBlack();
    this.context.drawImage(surface, 0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }

  fillBlack() {
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }

  clear() {
    this.destroyLottieLayers();
    this.currentKey = null;
    this.mode = 'clear';
    this.fillBlack();
  }
}
