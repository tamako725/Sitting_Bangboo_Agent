import * as THREE from 'three';

export const FACE_TARGET_DISTANCE_METERS = 0.65;
export const FACE_TARGET_LOST_TTL_MS = 500;
export const FACE_TARGET_SMOOTH_SECONDS = 0.15;
export const FACE_REFERENCE_ORIGIN = Object.freeze([0.095, -0.015, 0.161]);

// Agent coordinates are +X forward, +Y left, +Z up. The replacement URDF
// uses +Y forward, -X left, +Z up.
export function canonicalPointToUrdf([forward, left, up]) {
  return [-left, forward, up];
}

export function faceTargetPosition(
  observation,
  distance = FACE_TARGET_DISTANCE_METERS,
  origin = FACE_REFERENCE_ORIGIN,
  tracking = null,
) {
  const resolved = tracking?.target_point_robot_base_m;
  if (tracking?.spatial_anchor_valid
      && Array.isArray(resolved) && resolved.length === 3
      && resolved.every((value) => Number.isFinite(Number(value)))) {
    return resolved.map(Number);
  }
  const azimuth = Number(observation?.azimuth_degrees);
  const elevation = Number(observation?.elevation_degrees);
  if (!Number.isFinite(azimuth) || !Number.isFinite(elevation)
      || !Number.isFinite(distance) || distance <= 0
      || !Array.isArray(origin) || origin.length !== 3
      || origin.some((value) => !Number.isFinite(Number(value)))) {
    return null;
  }
  const azimuthRadians = THREE.MathUtils.degToRad(azimuth);
  const elevationRadians = THREE.MathUtils.degToRad(elevation);
  const horizontal = distance * Math.cos(elevationRadians);
  return [
    Number(origin[0]) + horizontal * Math.cos(azimuthRadians),
    Number(origin[1]) - horizontal * Math.sin(azimuthRadians),
    Number(origin[2]) + distance * Math.sin(elevationRadians),
  ];
}

export class FaceTargetOverlay {
  constructor({
    distance = FACE_TARGET_DISTANCE_METERS,
    lostTtlMs = FACE_TARGET_LOST_TTL_MS,
    smoothSeconds = FACE_TARGET_SMOOTH_SECONDS,
  } = {}) {
    this.distance = distance;
    this.lostTtlMs = lostTtlMs;
    this.smoothSeconds = smoothSeconds;
    this.group = null;
    this.target = new THREE.Vector3();
    this.lastSeenAt = Number.NEGATIVE_INFINITY;
  }

  attach(robot) {
    if (!robot || this.group) return;
    const group = new THREE.Group();
    group.name = 'BangbooCameraFaceTarget';
    group.visible = false;

    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.028, 24, 16),
      new THREE.MeshBasicMaterial({
        color: 0x55eaff,
        depthTest: false,
        depthWrite: false,
      }),
    );
    marker.name = 'camera-face-target-point';
    marker.renderOrder = 30;
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.047, 24, 16),
      new THREE.MeshBasicMaterial({
        color: 0x55eaff,
        transparent: true,
        opacity: 0.28,
        depthTest: false,
        depthWrite: false,
      }),
    );
    halo.name = 'camera-face-target-halo';
    halo.renderOrder = 29;
    group.add(halo, marker);
    robot.add(group);
    this.group = group;
  }

  observe(observation, tracking = null, now = performance.now()) {
    if (!this.group) return;
    const position = faceTargetPosition(
      observation,
      this.distance,
      FACE_REFERENCE_ORIGIN,
      tracking,
    );
    if (position === null) return;
    this.target.set(...canonicalPointToUrdf(position));
    if (!this.group.visible || now - this.lastSeenAt > this.lostTtlMs) {
      this.group.position.copy(this.target);
    }
    this.lastSeenAt = now;
    this.group.visible = true;
  }

  animate(now, dt) {
    if (!this.group?.visible) return;
    if (now - this.lastSeenAt > this.lostTtlMs) {
      this.group.visible = false;
      return;
    }
    const blend = 1 - Math.exp(-Math.max(0, dt) / this.smoothSeconds);
    this.group.position.lerp(this.target, blend);
  }
}
