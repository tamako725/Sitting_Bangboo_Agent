import * as THREE from 'three';

export const JOINT_NAMES = Object.freeze([
  'pitch_link',
  'roll_link',
  'yaw_link',
  'leftear_pitch_link',
  'leftear_roll_link',
  'rightear_pitch_link',
  'rightear_roll_link',
]);

export const URDF_JOINT_NAMES = Object.freeze({
  pitch_link: 'neck_pitch_1',
  roll_link: 'neck_row_2',
  yaw_link: 'neck_yaw_3',
  leftear_pitch_link: 'ear_left_pitch_7',
  leftear_roll_link: 'ear_left_row_6',
  rightear_pitch_link: 'ear_right_pitch4',
  rightear_roll_link: 'ear_right_row_5',
});

export const JOINT_LIMITS = Object.freeze({
  pitch_link: [-0.41887902047863906, 0.41887902047863906],
  roll_link: [-0.15707963267948966, 0.15707963267948966],
  yaw_link: [-0.7853981633974483, 0.7853981633974483],
  leftear_pitch_link: [-0.5235987755982988, 0.5235987755982988],
  leftear_roll_link: [-0.3490658503988659, 0.2617993877991494],
  rightear_pitch_link: [-0.5235987755982988, 0.5235987755982988],
  rightear_roll_link: [-0.3490658503988659, 0.2617993877991494],
});

const LEFT_EAR_BONE = 'Bone.002';
const RIGHT_EAR_BONE = 'Bone.003';
const DEG_TO_RAD = Math.PI / 180;

const COORDINATE_CHANGE = new THREE.Matrix3().set(
  0, 1, 0,
  -1, 0, 0,
  0, 0, 1,
);
const COORDINATE_CHANGE_T = COORDINATE_CHANGE.clone().transpose();

function rotationMatrix(channel, angle) {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  if (channel === 'Xrotation') {
    return new THREE.Matrix3().set(1, 0, 0, 0, cosine, -sine, 0, sine, cosine);
  }
  if (channel === 'Yrotation') {
    return new THREE.Matrix3().set(cosine, 0, sine, 0, 1, 0, -sine, 0, cosine);
  }
  if (channel === 'Zrotation') {
    return new THREE.Matrix3().set(cosine, -sine, 0, sine, cosine, 0, 0, 0, 1);
  }
  throw new Error(`不支持的旋转通道：${channel}`);
}

function localRotation(bvh, joint, frameIndex) {
  const result = new THREE.Matrix3().identity();
  const frameOffset = frameIndex * bvh.channelCount + joint.channelOffset;

  joint.channels.forEach((channel, channelIndex) => {
    if (!channel.endsWith('rotation')) return;
    const angle = bvh.values[frameOffset + channelIndex] * DEG_TO_RAD;
    result.multiply(rotationMatrix(channel, angle));
  });
  return result;
}

function rotationVector(matrix) {
  const elements = matrix.elements;
  const cosine = THREE.MathUtils.clamp(
    (elements[0] + elements[4] + elements[8] - 1) / 2,
    -1,
    1,
  );
  const angle = Math.acos(cosine);
  if (angle < 1e-9) return new THREE.Vector3();

  const axis = new THREE.Vector3(
    elements[5] - elements[7],
    elements[6] - elements[2],
    elements[1] - elements[3],
  );
  if (axis.lengthSq() < 1e-20) {
    axis.set(
      Math.sqrt(Math.max(0, (elements[0] + 1) / 2)),
      Math.sqrt(Math.max(0, (elements[4] + 1) / 2)),
      Math.sqrt(Math.max(0, (elements[8] + 1) / 2)),
    );
  }
  return axis.normalize().multiplyScalar(angle);
}

function relativeComponents(current, reference) {
  const currentConverted = COORDINATE_CHANGE.clone()
    .multiply(current)
    .multiply(COORDINATE_CHANGE_T);
  const referenceConverted = COORDINATE_CHANGE.clone()
    .multiply(reference)
    .multiply(COORDINATE_CHANGE_T);
  const relative = currentConverted.multiply(referenceConverted.transpose());

  const quarterTurn = rotationMatrix('Zrotation', Math.PI / 2);
  const adjusted = quarterTurn.clone().multiply(relative).multiply(quarterTurn.clone().transpose());
  const vector = rotationVector(adjusted);
  return { roll: vector.x, pitch: vector.y, yaw: vector.z };
}

export function parseBvh(text) {
  const tokens = text.trim().split(/\s+/);
  const joints = new Map();
  const stack = [];
  let channelCount = 0;
  let frameCount = null;

  for (let index = 0; index < tokens.length;) {
    const token = tokens[index];

    if (token === 'ROOT' || token === 'JOINT') {
      const parent = stack.at(-1) ?? null;
      const joint = {
        name: tokens[index + 1],
        parent: parent?.name ?? null,
        channels: [],
        channelOffset: 0,
      };
      joints.set(joint.name, joint);
      stack.push(joint);
      index += 2;
      continue;
    }

    if (token === 'End') {
      stack.push({ name: `${stack.at(-1)?.name ?? 'joint'}__EndSite`, channels: [] });
      index += 2;
      continue;
    }

    if (token === 'CHANNELS') {
      const count = Number(tokens[index + 1]);
      const joint = stack.at(-1);
      if (!joint || !Number.isInteger(count)) throw new Error('BVH CHANNELS 定义无效');
      joint.channels = tokens.slice(index + 2, index + 2 + count);
      joint.channelOffset = channelCount;
      channelCount += count;
      index += count + 2;
      continue;
    }

    if (token === '}') {
      stack.pop();
      index += 1;
      continue;
    }

    if (token === 'Frames:') {
      frameCount = Number(tokens[index + 1]);
      index += 2;
      continue;
    }

    if (token === 'Frame' && tokens[index + 1] === 'Time:') {
      const frameTime = Number(tokens[index + 2]);
      const rawValues = tokens.slice(index + 3).map(Number);
      if (!Number.isInteger(frameCount) || frameCount <= 0) throw new Error('BVH 帧数无效');
      if (!(frameTime > 0)) throw new Error('BVH 帧时间无效');
      if (rawValues.length !== frameCount * channelCount || rawValues.some((value) => !Number.isFinite(value))) {
        throw new Error(`BVH 数据长度无效：期望 ${frameCount * channelCount}，实际 ${rawValues.length}`);
      }
      const root = [...joints.values()].find((joint) => joint.parent === null);
      if (!root) throw new Error('BVH 缺少根骨骼');
      return {
        joints,
        root,
        frameCount,
        frameTime,
        fps: 1 / frameTime,
        channelCount,
        values: Float64Array.from(rawValues),
      };
    }
    index += 1;
  }

  throw new Error('BVH 缺少 MOTION 数据');
}

export function createReferencePose(bvh) {
  const leftEar = bvh.joints.get(LEFT_EAR_BONE);
  const rightEar = bvh.joints.get(RIGHT_EAR_BONE);
  return {
    root: localRotation(bvh, bvh.root, 0),
    leftEar: leftEar ? localRotation(bvh, leftEar, 0) : null,
    rightEar: rightEar ? localRotation(bvh, rightEar, 0) : null,
  };
}

function clampJoint(name, value) {
  const [lower, upper] = JOINT_LIMITS[name];
  return THREE.MathUtils.clamp(value, lower, upper);
}

export function convertBvhToMotion(bvh, sharedReference = null) {
  const leftEar = bvh.joints.get(LEFT_EAR_BONE);
  const rightEar = bvh.joints.get(RIGHT_EAR_BONE);
  const localReference = createReferencePose(bvh);
  const reference = sharedReference ?? localReference;
  const targets = [];
  let clippedFrames = 0;

  for (let frame = 0; frame < bvh.frameCount; frame += 1) {
    const neck = relativeComponents(localRotation(bvh, bvh.root, frame), reference.root);
    const values = [
      -neck.pitch,
      -neck.roll,
      neck.yaw,
      0,
      0,
      0,
      0,
    ];

    if (leftEar) {
      const components = relativeComponents(
        localRotation(bvh, leftEar, frame),
        reference.leftEar ?? localReference.leftEar,
      );
      values[3] = -components.pitch;
      // Ear roll uses the opposite direction from the BVH bone's local X axis.
      values[4] = -components.roll;
    }
    if (rightEar) {
      const components = relativeComponents(
        localRotation(bvh, rightEar, frame),
        reference.rightEar ?? localReference.rightEar,
      );
      values[5] = components.pitch;
      values[6] = -components.roll;
    }

    const clipped = Float32Array.from(values, (value, jointIndex) => (
      clampJoint(JOINT_NAMES[jointIndex], value)
    ));
    if (clipped.some((value, index) => Math.abs(value - values[index]) > 1e-9)) clippedFrames += 1;
    targets.push(clipped);
  }

  return {
    targets,
    frameCount: bvh.frameCount,
    fps: bvh.fps,
    duration: bvh.frameCount * bvh.frameTime,
    clippedFrames,
  };
}
