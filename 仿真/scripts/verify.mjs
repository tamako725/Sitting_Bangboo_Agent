import { readFile, readdir, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ExpressionDisplay, relativeLottieFrame } from '../src/expression-display.js';
import {
  FACE_TARGET_DISTANCE_METERS,
  FACE_TARGET_LOST_TTL_MS,
  FACE_TARGET_SMOOTH_SECONDS,
  FaceTargetOverlay,
  canonicalPointToUrdf,
  faceTargetPosition,
} from '../src/face-target-overlay.js';
import * as THREE from 'three';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const requiredIds = [
  'viewport', 'vision-image', 'asr-text', 'decision-code', 'channel-list',
  'expression-image', 'expression-lottie', 'audio-name', 'end-simulation', 'stopped-overlay',
  'ear-tracking-chart', 'ear-feedback-status', 'ear-command-value',
  'ear-actual-value', 'ear-error-value',
  'panel-b', 'panel-c', 'panel-d', 'panel-decision', 'panel-output',
  'touch-cheek-left', 'touch-cheek-right', 'touch-head-top',
  'touch-head-back-left', 'touch-head-back-right', 'touch-belly',
  'touch-butt-left', 'touch-butt-right',
  'touch-hand-left', 'touch-hand-right', 'touch-force', 'touch-agent-area', 'touch-imu',
  'decision-transcript', 'decision-audio-level',
  "identity-status", "identity-label", "identity-friendliness", "identity-familiarity",
  "identity-enrollment", "identity-revision", "evidence-identity", "decision-m-reason",
  "decision-identity-modulation", "decision-candidate", "decision-reason-summary",
  "decision-e-ambient", "decision-e-impulse", "decision-u-ambient", "decision-u-impulse",
  "decision-i-ambient", "decision-i-impulse", "decision-stimuli",
];
const html = await readFile(resolve(root, 'index.html'), 'utf8');
for (const id of requiredIds) {
  if (!html.includes(`id="${id}"`)) throw new Error(`页面缺少 #${id}`);
}
if ((html.match(/class="panel-toggle"/g) ?? []).length !== 5) throw new Error('五个监控窗均须提供缩小按钮');
const source = await readFile(resolve(root, 'src/main.js'), 'utf8');
if (!source.includes("localStorage.setItem(panelStateKey") || !source.includes("/api/vision-stream")) {
  throw new Error('缩小状态或持久视频流逻辑缺失');
}
if (!source.includes("/api/touch-input") || !source.includes("setInterval") || !source.includes("pointercancel")) {
  throw new Error('抚摸输入、心跳或异常释放逻辑缺失');
}
if (!source.includes('TOUCH_AREA_INFO') || !source.includes('Raycaster') || !source.includes('addTouchHotspots')) {
  throw new Error('3D模型触摸热点或射线点击逻辑缺失');
}
if (!source.includes('FaceTargetOverlay') || !source.includes('face_target_screen')) {
  throw new Error('摄像头人脸角度参考球未接入实时B线状态');
}
if (!source.includes('STATE_POLL_INTERVAL_MS = 20') || !source.includes('ExpressionDisplay')) {
  throw new Error('高频表情状态轮询或统一表情渲染器缺失');
}
if (!source.includes("state.target_source === 'agent_api_fallback'")) {
  throw new Error('ROS断链时的Agent API目标兜底标记缺失');
}
if (!source.includes('class EarTrackingChart')
    || !source.includes('state.ear_feedback')
    || !source.includes('this.targets')
    || !source.includes('this.rawTargets')
    || !source.includes('this.setpoints')
    || !source.includes('this.statuses')
    || !source.includes('earTrackingChart.consume')
    || !source.includes('/api/ear-history?')
    || !source.includes('since_target_sequence')
    || !source.includes('since_status_sequence')
    || !source.includes("drawSeries(this.targets")
    || !source.includes("drawSeries(this.rawTargets")
    || !source.includes("drawSeries(this.setpoints")
    || !source.includes("drawSeries(this.statuses")) {
  throw new Error('耳朵Agent命令与舵机实际位置同图对比逻辑缺失');
}
if (!source.includes("friendliness_score_used")
    || !source.includes("eui_reasons_by_dimension")
    || !source.includes("fired_stimuli")
    || !source.includes("renderIdentity(data.identity)")) {
  throw new Error("身份档案或详细决策解释渲染逻辑缺失");
}
if (html.includes('id="decision-vision-image"')) throw new Error('DECISION 不应重复显示 B 线视频');
const serverSource = await readFile(resolve(root, 'src/simulation_server.py'), 'utf8');
if (!serverSource.includes('multipart/x-mixed-replace') || !serverSource.includes('AgentVisionPoller')) {
  throw new Error('单路视频中继或 MJPEG 服务缺失');
}
if (!serverSource.includes('TOUCH_INPUT_TOPIC') || !serverSource.includes('TOUCH_HEARTBEAT_TTL_SECONDS')) {
  throw new Error('ROS2 触觉发布或失联释放逻辑缺失');
}
if (!serverSource.includes('RosReceiverWatchdog')
    || !serverSource.includes('Agent API live, ROS body/ears stale')
    || !serverSource.includes('agent_api_fallback')) {
  throw new Error('ROS接收看门狗或目标兜底缺失');
}
if (!serverSource.includes('EAR_STATUS_TOPIC = "/ear_servo/status"')
    || !serverSource.includes('parse_ear_status')
    || !serverSource.includes('state.update_ear_status(msg.data)')) {
  throw new Error('耳舵机实际位置ROS2状态接入缺失');
}
if (!serverSource.includes('/api/ear-history')
    || !serverSource.includes('since_target_sequence')
    || !serverSource.includes('since_status_sequence')
    || !serverSource.includes('ear_target_history')
    || !serverSource.includes('ear_status_history')) {
  throw new Error('耳朵目标/状态独立历史环形缓冲或增量接口缺失');
}
if (!serverSource.includes("argument.rpartition(\" \")")
    || !serverSource.includes('"application/json; charset=utf-8"')
    || !serverSource.includes('expression_asset_version')
    || !serverSource.includes('expression_frame_sequence')
    || !serverSource.includes('SHARED_LOTTIE_DIRECTORY')
    || !serverSource.includes('frame < metadata["in_point"]')
    || !serverSource.includes('frame >= metadata["out_point"]')) {
  throw new Error('Lottie路径解析、安全服务或独立资源/帧版本逻辑缺失');
}
const expressionSource = await readFile(resolve(root, 'src/expression-display.js'), 'utf8');
if (!expressionSource.includes("renderer: 'canvas'")
    || !expressionSource.includes('autoplay: false')
    || !expressionSource.includes('relativeLottieFrame(absoluteFrame, this.inPoint)')
    || !expressionSource.includes('goToAndStop(relativeFrame, true)')) {
  throw new Error('Lottie Canvas逐帧锁定渲染逻辑缺失');
}
assert.equal(relativeLottieFrame(0, 0), 0, 'M1 ip=0 的帧号必须保持不变');
assert.equal(relativeLottieFrame(10, 10), 0, '非零 ip 的起始绝对帧必须 seek 到相对帧0');
assert.equal(relativeLottieFrame(12, 10), 2, '非零 ip 的绝对帧必须正确转换');

const fakeClassList = () => ({
  values: new Set(),
  add(...names) { names.forEach((name) => this.values.add(name)); },
  remove(...names) { names.forEach((name) => this.values.delete(name)); },
});
const fakeDocument = {
  createElement(tagName) {
    const element = {
      tagName: tagName.toUpperCase(),
      children: [],
      classList: fakeClassList(),
      style: {},
      ownerDocument: fakeDocument,
      parentNode: null,
      append(...children) {
        children.forEach((child) => {
          child.parentNode = this;
          this.children.push(child);
        });
      },
      replaceChildren(...children) {
        this.children.forEach((child) => { child.parentNode = null; });
        this.children = [];
        this.append(...children);
      },
      remove() {
        if (!this.parentNode) return;
        this.parentNode.children = this.parentNode.children.filter((child) => child !== this);
        this.parentNode = null;
      },
      querySelector(selector) {
        if (selector !== 'canvas') return null;
        for (const child of this.children) {
          if (child.tagName === 'CANVAS') return child;
          const nested = child.querySelector?.(selector);
          if (nested) return nested;
        }
        return null;
      },
    };
    return element;
  },
};
const expressionRoot = fakeDocument.createElement('div');
const expressionImage = {
  classList: fakeClassList(),
  complete: false,
  naturalWidth: 0,
  removeAttribute() {},
};
const loadedAnimations = [];
const fakeLottiePlayer = {
  loadAnimation({ container }) {
    const canvas = fakeDocument.createElement('canvas');
    container.append(canvas);
    const listeners = new Map();
    const animation = {
      destroyed: false,
      frame: null,
      addEventListener(name, callback) { listeners.set(name, callback); },
      setSubframe() {},
      goToAndStop(frame) { this.frame = frame; },
      destroy() { this.destroyed = true; },
      emit(name) { listeners.get(name)?.(); },
    };
    loadedAnimations.push(animation);
    return animation;
  },
};
const renderFrames = [];
const displayForSwapTest = new ExpressionDisplay({
  image: expressionImage,
  lottieContainer: expressionRoot,
  faceProvider: () => null,
  lottiePlayer: fakeLottiePlayer,
  fetchImpl: async () => ({ ok: true, json: async () => ({}) }),
  requestFrame: (callback) => { renderFrames.push(callback); },
});
const flushPromises = async () => {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
};
displayForSwapTest.show({
  active: true, type: 'lottie', asset_version: 1,
  frame: 0, in_point: 0, url: '/expression-one.json',
});
await flushPromises();
loadedAnimations[0].emit('DOMLoaded');
renderFrames.shift()();
const firstSurface = expressionRoot.children[0];
displayForSwapTest.show({
  active: true, type: 'lottie', asset_version: 2,
  frame: 7, in_point: 0, url: '/expression-two.json',
});
assert.ok(expressionRoot.children.includes(firstSurface), '加载新Lottie时必须保留旧画面');
assert.equal(loadedAnimations[0].destroyed, false, '新Lottie首帧绘制前不能销毁旧动画');
await flushPromises();
loadedAnimations[1].emit('DOMLoaded');
assert.equal(loadedAnimations[0].destroyed, false, 'DOMLoaded后仍须等待新首帧实际绘制');
renderFrames.shift()();
assert.equal(loadedAnimations[0].destroyed, true, '新首帧绘制后应释放旧动画');
assert.equal(loadedAnimations[1].frame, 7, '切换时必须直接绘制最新目标帧');
assert.equal(expressionRoot.children.length, 1, '切换完成后只保留新Lottie画布');
assert.equal(FACE_TARGET_DISTANCE_METERS, 0.65, '人脸方向参考距离必须为0.65米');
assert.equal(FACE_TARGET_LOST_TTL_MS, 500, '丢失人脸0.5秒后必须隐藏参考球');
assert.equal(FACE_TARGET_SMOOTH_SECONDS, 0.15, '参考球平滑时间必须为0.15秒');
const faceTargetCenter = faceTargetPosition({
  azimuth_degrees: 0,
  elevation_degrees: 0,
});
assert.deepEqual(
  faceTargetCenter.map((value) => Number(value.toFixed(6))),
  [0.745, -0.015, 0.161],
  '画面中心应位于机器人正前方0.65米',
);
const faceTargetRight = faceTargetPosition({
  azimuth_degrees: 90,
  elevation_degrees: 0,
});
assert.ok(
  faceTargetRight[1] < -0.66 && Math.abs(faceTargetRight[0] - 0.095) < 1e-9,
  '镜像画面右侧必须映射到机器人右侧(-Y)',
);
assert.deepEqual(
  canonicalPointToUrdf([0.65, 0.2, 0.1]),
  [-0.2, 0.65, 0.1],
  'Agent坐标必须映射到新URDF的-X左侧/+Y前方坐标约定',
);
const faceOverlay = new FaceTargetOverlay();
const faceOverlayRoot = new THREE.Group();
faceOverlay.attach(faceOverlayRoot);
faceOverlay.observe({ azimuth_degrees: 0, elevation_degrees: 0 }, 1000);
assert.equal(faceOverlay.group.visible, true, '检测到人脸时参考球必须显示');
faceOverlay.animate(1501, 0.016);
assert.equal(faceOverlay.group.visible, false, '丢失人脸超过0.5秒时参考球必须隐藏');
const faceSource = await readFile(resolve(root, 'src/face-display.js'), 'utf8');
if (!faceSource.includes('showCanvas(canvas, key)') || !faceSource.includes('this.texture.needsUpdate = true')) {
  throw new Error('Three.js面屏的Lottie Canvas同步逻辑缺失');
}
const packageJson = JSON.parse(await readFile(resolve(root, 'package.json'), 'utf8'));
if (!packageJson.dependencies?.['lottie-web']) throw new Error('package.json 缺少 lottie-web');
const meshDir = resolve(root, 'public/model/meshes');
const meshes = (await readdir(meshDir)).filter((name) => name.endsWith('.STL'));
if (meshes.length !== 8) throw new Error(`预期 8 个独立 STL，实际 ${meshes.length}`);
const expectedMeshes = new Set([
  'base_link.STL', 'neck_pitch_1.STL', 'neck_row_2.STL', 'neck_yaw_3.STL',
  'ear_left_pitch_7.STL', 'ear_left_row_6.STL',
  'ear_right_pitch4.STL', 'ear_right_row_5.STL',
]);
for (const name of meshes) {
  if (!expectedMeshes.has(name)) throw new Error(`存在旧模型网格：${name}`);
  if ((await stat(resolve(meshDir, name))).size < 1000) throw new Error(`${name} 无效`);
}
if (!source.includes("pitch_link: 'neck_pitch_1'")
    || !source.includes("yaw_link: 'neck_yaw_3'")
    || !source.includes('URDF_JOINTS[name]')) {
  throw new Error('旧七轴协议到新URDF关节的兼容映射缺失');
}
const urdf = await readFile(resolve(root, 'public/model/small_head_ear.urdf'), 'utf8');
if (urdf.includes('package://')) throw new Error('浏览器URDF仍包含无法解析的package:// URI');
for (const jointName of [
  'neck_pitch_1', 'neck_row_2', 'neck_yaw_3',
  'ear_left_pitch_7', 'ear_left_row_6', 'ear_right_pitch4', 'ear_right_row_5',
]) {
  assert.match(urdf, new RegExp(`<joint\\s+name="${jointName}"`), `URDF缺少原生关节：${jointName}`);
}
for (const meshName of expectedMeshes) {
  assert.ok(urdf.includes(`filename="meshes/${meshName}"`), `URDF未引用新网格：${meshName}`);
}
const dist = await readFile(resolve(root, 'dist/index.html'), 'utf8');
if (!dist.includes('Bangboo 实际输出仿真')) throw new Error('生产构建不存在或页面标题错误');
console.log(`verify: 页面字段完整，${meshes.length} 个模型网格独立存在，生产构建有效`);
