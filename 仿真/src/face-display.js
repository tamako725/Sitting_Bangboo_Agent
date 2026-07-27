import * as THREE from 'three';

const WIDTH = 0.148;
const HEIGHT = WIDTH * (262 / 640);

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
    this.currentKey = null;
    this.clear();

    const link = robot.getLink?.('yaw_link')?.threeObject ?? robot.links?.yaw_link;
    if (!link) throw new Error('模型中缺少 yaw_link');
    const mount = new THREE.Group();
    mount.position.set(0.085, 0, 0.05 - WIDTH / 2 + 0.06);
    mount.rotation.y = THREE.MathUtils.degToRad(-25);
    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(0.006, WIDTH + 0.012, HEIGHT + 0.012),
      new THREE.MeshBasicMaterial({ color: 0x020304 }),
    );
    const screen = new THREE.Mesh(
      createScreenGeometry(),
      new THREE.MeshBasicMaterial({ map: this.texture, toneMapped: false, side: THREE.DoubleSide }),
    );
    mount.add(frame, screen);
    link.add(mount);
  }

  showImage(image, key) {
    if (!image || key === this.currentKey) return;
    this.currentKey = key;
    const draw = () => {
      if (key !== this.currentKey || !image.naturalWidth) return;
      this.drawSurface(image);
    };
    if (image.complete) draw();
    else image.addEventListener('load', draw, { once: true });
  }

  showCanvas(canvas, key) {
    if (!canvas || key === this.currentKey) return;
    this.currentKey = key;
    this.drawSurface(canvas);
  }

  drawSurface(surface) {
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.context.drawImage(surface, 0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }

  clear() {
    this.currentKey = null;
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.texture.needsUpdate = true;
  }
}
