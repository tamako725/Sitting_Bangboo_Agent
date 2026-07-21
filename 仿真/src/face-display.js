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
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 262;
    this.context = canvas.getContext('2d', { alpha: false });
    this.texture = new THREE.CanvasTexture(canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.version = -1;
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

  show(url, version) {
    if (!url || version === this.version) return;
    this.version = version;
    const image = new Image();
    image.decoding = 'async';
    image.onload = () => {
      if (version !== this.version) return;
      this.context.fillStyle = '#000';
      this.context.fillRect(0, 0, 640, 262);
      this.context.drawImage(image, 0, 0, 640, 262);
      this.texture.needsUpdate = true;
    };
    image.src = url;
  }

  clear() {
    this.version = -1;
    this.context.fillStyle = '#000';
    this.context.fillRect(0, 0, 640, 262);
    this.texture.needsUpdate = true;
  }
}
