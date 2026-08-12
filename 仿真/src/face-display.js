import * as THREE from 'three';

const WIDTH = 0.148;
const HEIGHT = WIDTH * (262 / 640);

function createScreenGeometry() {
  const halfWidth = WIDTH / 2;
  const halfHeight = HEIGHT / 2;
  const geometry = new THREE.BufferGeometry();
  // The new assembly faces +Y: image width belongs on X and height on Z.
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    halfWidth, 0.0035, -halfHeight,
    -halfWidth, 0.0035, -halfHeight,
    -halfWidth, 0.0035, halfHeight,
    halfWidth, 0.0035, halfHeight,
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

    const link = robot.getLink?.('neck_yaw_3')?.threeObject ?? robot.links?.neck_yaw_3;
    if (!link) throw new Error('模型中缺少 neck_yaw_3');
    const mount = new THREE.Group();
    mount.position.set(0, 0.112, 0.005);
    mount.rotation.x = THREE.MathUtils.degToRad(20);
    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(WIDTH + 0.012, 0.006, HEIGHT + 0.012),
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
