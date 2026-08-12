import { readFile, readdir, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { relativeLottieFrame } from '../src/expression-display.js';
import { hasVisibleExpressionPixels } from '../src/persistent-expression-surface.js';
import {
  FACE_TARGET_DISTANCE_METERS,
  FACE_TARGET_LOST_TTL_MS,
  FACE_TARGET_SMOOTH_SECONDS,
  FaceTargetOverlay,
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
const expressionHtml = await readFile(resolve(root, 'expression.html'), 'utf8');
for (const id of requiredIds) {
  if (!html.includes(`id="${id}"`)) throw new Error(`页面缺少 #${id}`);
}
if ((html.match(/class="panel-toggle"/g) ?? []).length !== 5) throw new Error('五个监控窗均须提供缩小按钮');
if (!expressionHtml.includes('id="expression-front-buffer"')) {
  throw new Error('实机全屏页缺少持久表情前台Canvas');
}
if (!expressionHtml.includes('id="expression-front-buffer" width="640" height="262"')) {
  throw new Error('实机表情缓冲必须与640x262的面部合成分辨率一致');
}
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
    || !expressionSource.includes('relativeLottieFrame(record.desiredFrame, record.inPoint)')
    || !expressionSource.includes('record.animation.goToAndStop(relativeFrame, true)')
    || !expressionSource.includes('transition:closed-eyes')
    || !expressionSource.includes('this.current')
    || !expressionSource.includes('this.pending')) {
  throw new Error('Lottie Canvas逐帧锁定、闭眼过渡或双缓冲逻辑缺失');
}
const persistentSurfaceSource = await readFile(
  resolve(root, 'src/persistent-expression-surface.js'),
  'utf8',
);
if (!persistentSurfaceSource.includes("globalCompositeOperation = 'copy'")
    || !persistentSurfaceSource.includes('this.stagingCanvas')
    || !persistentSurfaceSource.includes('this.retainedCanvas')
    || !persistentSurfaceSource.includes("addEventListener('contextrestored'")) {
  throw new Error('实机前台Canvas缺少离屏校验、单次覆盖或上下文恢复逻辑');
}
assert.equal(relativeLottieFrame(0, 0), 0, 'M1 ip=0 的帧号必须保持不变');
assert.equal(relativeLottieFrame(10, 10), 0, '非零 ip 的起始绝对帧必须 seek 到相对帧0');
assert.equal(relativeLottieFrame(12, 10), 2, '非零 ip 的绝对帧必须正确转换');
const blackPixels = { data: new Uint8ClampedArray(12 * 4) };
assert.equal(hasVisibleExpressionPixels(blackPixels), false, '纯黑候选帧必须拒绝');
const sparsePixels = { data: new Uint8ClampedArray(12 * 4) };
for (let index = 0; index < 7; index += 1) {
  sparsePixels.data.set([0, 255, 0, 255], index * 4);
}
assert.equal(hasVisibleExpressionPixels(sparsePixels), false, '零星噪点不能覆盖有效表情');
const visiblePixels = { data: new Uint8ClampedArray(sparsePixels.data) };
visiblePixels.data.set([0, 255, 0, 255], 7 * 4);
assert.equal(hasVisibleExpressionPixels(visiblePixels), true, '完整候选表情必须允许提交');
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
for (const name of meshes) {
  if ((await stat(resolve(meshDir, name))).size < 1000) throw new Error(`${name} 无效`);
}
const dist = await readFile(resolve(root, 'dist/index.html'), 'utf8');
if (!dist.includes('Bangboo 实际输出仿真')) throw new Error('生产构建不存在或页面标题错误');
console.log(`verify: 页面字段完整，${meshes.length} 个模型网格独立存在，生产构建有效`);
