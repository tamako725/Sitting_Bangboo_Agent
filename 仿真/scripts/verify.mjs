import { readFile, readdir, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ExpressionDisplay,
  GAZE_LAYER_NAMES,
  animationDataForPass,
  lottieLayerPasses,
  normalizeGaze,
  relativeLottieFrame,
} from '../src/expression-display.js';
import {
  FACE_TARGET_DISTANCE_METERS,
  FACE_TARGET_LOST_TTL_MS,
  FACE_REFERENCE_ORIGIN,
  FACE_TARGET_SMOOTH_SECONDS,
  FaceTargetOverlay,
  faceTargetPosition,
} from '../src/face-target-overlay.js';
import * as THREE from 'three';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const requiredIds = [
  'viewport', 'vision-image', 'asr-text', 'decision-code', 'channel-list',
  'expression-image', 'expression-lottie', 'audio-name', 'end-simulation', 'stopped-overlay',
  'panel-b', 'panel-c', 'panel-d', 'panel-decision', 'panel-output',
  'touch-head-front', 'touch-cheek-left', 'touch-cheek-right', 'touch-head-top',
  'touch-head-back', 'touch-belly', 'touch-butt-left', 'touch-butt-right',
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
if (!source.includes("localStorage.setItem(panelStateKey") || !source.includes("/api/vision-frame")) {
  throw new Error('缩小状态或定频单帧视频逻辑缺失');
}
if (source.includes("/api/vision-stream")
    || !source.includes('VISION_FRAME_INTERVAL_MS = 100')
    || !source.includes('createImageBitmap')
    || !source.includes('bitmap.close()')
    || !source.includes('AbortController')) {
  throw new Error('视频必须使用10 FPS单帧拉取并显式释放ImageBitmap');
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
if (!source.includes('STATE_POLL_INTERVAL_MS = 50') || !source.includes('ExpressionDisplay')) {
  throw new Error('20 Hz表情状态轮询或统一表情渲染器缺失');
}
if (!source.includes("state.target_source === 'agent_api_fallback'")) {
  throw new Error('ROS断链时的Agent API目标兜底标记缺失');
}
if (!source.includes("friendliness_score_used")
    || !source.includes("eui_reasons_by_dimension")
    || !source.includes("fired_stimuli")
    || !source.includes("renderIdentity(data.identity)")) {
  throw new Error("身份档案或详细决策解释渲染逻辑缺失");
}
if (html.includes('id="decision-vision-image"')) throw new Error('DECISION 不应重复显示 B 线视频');
if (!html.includes('<canvas id="vision-image"')) throw new Error('B线视频必须绘制到可复用Canvas');
const expressionPage = await readFile(resolve(root, 'expression.html'), 'utf8');
if (!expressionPage.includes('id="expression-image"')
    || !expressionPage.includes('id="expression-lottie"')
    || !expressionPage.includes('/src/expression-page.js')
    || expressionPage.includes('<button')
    || expressionPage.includes('status')) {
  throw new Error('纯净全屏表情页结构、入口或无控件约束缺失');
}
const expressionPageSource = await readFile(resolve(root, 'src/expression-page.js'), 'utf8');
if (!expressionPageSource.includes('new ExpressionDisplay(')
    || !expressionPageSource.includes("faceProvider: () => null")
    || !expressionPageSource.includes("fetch('/api/state'")
    || !expressionPageSource.includes('display.show(state.expression)')
    || !expressionPageSource.includes('STATE_POLL_INTERVAL_MS = 50')) {
  throw new Error('全屏表情页未复用统一渲染器或20 Hz实时后端状态');
}
const expressionPageStyles = await readFile(resolve(root, 'src/expression-page.css'), 'utf8');
if (!expressionPageStyles.includes('aspect-ratio: 640 / 262')
    || !expressionPageStyles.includes('100vw')
    || !expressionPageStyles.includes('100vh')
    || !expressionPageStyles.includes('background: #000')) {
  throw new Error('全屏表情页未按640×262等比contain或黑色补边');
}
const viteSource = await readFile(resolve(root, 'vite.config.js'), 'utf8');
if (!viteSource.includes("expression: resolve(__dirname, 'expression.html')")) {
  throw new Error('Vite生产构建未包含expression.html多页面入口');
}
const serverSource = await readFile(resolve(root, 'src/simulation_server.py'), 'utf8');
if (serverSource.includes('multipart/x-mixed-replace')
    || serverSource.includes('"/api/vision-stream"')
    || !serverSource.includes('"/api/vision-frame"')
    || !serverSource.includes('AgentVisionPoller')) {
  throw new Error('后端必须只提供缓存单帧代理，不能保留MJPEG长连接');
}
if (!serverSource.includes('TOUCH_INPUT_TOPIC') || !serverSource.includes('TOUCH_HEARTBEAT_TTL_SECONDS')) {
  throw new Error('ROS2 触觉发布或失联释放逻辑缺失');
}
if (!serverSource.includes('"/esp32/gaze_command"')
    || !serverSource.includes('def update_gaze(')
    || !serverSource.includes('"gaze": {')
    || !serverSource.includes('"left_x": (-48.0, 48.0)')
    || !serverSource.includes('"left_y": (-22.0, 22.0)')
    || !serverSource.includes('"right_x": (-48.0, 48.0)')
    || !serverSource.includes('"right_y": (-22.0, 22.0)')
    || !serverSource.includes('GAZE_FRESH_SECONDS = 0.25')) {
  throw new Error('ROS2 gaze订阅、四轴限幅、TTL归中或expression.gaze状态快照缺失');
}
if (!serverSource.includes('RosReceiverWatchdog')
    || !serverSource.includes('Agent API live, ROS body/ears stale')
    || !serverSource.includes('agent_api_fallback')) {
  throw new Error('ROS接收看门狗或目标兜底缺失');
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
    || !expressionSource.includes('goToAndStop(relativeFrame, true)')
    || !expressionSource.includes('showLottieLayers(')
    || expressionSource.includes('this.currentContext.drawImage')) {
  throw new Error('Lottie Canvas逐帧锁定或无整帧重绘的注视分层逻辑缺失');
}
assert.equal(relativeLottieFrame(0, 0), 0, 'M1 ip=0 的帧号必须保持不变');
assert.equal(relativeLottieFrame(10, 10), 0, '非零 ip 的起始绝对帧必须 seek 到相对帧0');
assert.equal(relativeLottieFrame(12, 10), 2, '非零 ip 的绝对帧必须正确转换');
assert.deepEqual(
  normalizeGaze({ left_x: 60, left_y: -30, right_x: -70, right_y: 28 }),
  { left_x: 48, left_y: -22, right_x: -48, right_y: 22 },
  '浏览器必须对四轴注视偏移做防御性限幅',
);
const passFixture = {
  layers: [
    { nm: '开心右眼' },
    { nm: GAZE_LAYER_NAMES.right },
    { nm: GAZE_LAYER_NAMES.left },
    { nm: '黑底' },
  ],
};
const passes = lottieLayerPasses(passFixture);
assert.deepEqual(
  passes.map((pass) => [pass.kind, pass.eye ?? null, pass.indices]),
  [
    ['base', null, [3]],
    ['eye', 'left', [2]],
    ['eye', 'right', [1]],
    ['base', null, [0]],
  ],
  'Lottie图层通道必须维持原始由底到顶的合成顺序',
);
const leftPass = animationDataForPass(passFixture, passes[1]);
assert.equal(leftPass.layers[2].hd, false, '常态左眼通道必须保留精确命名图层');
assert.equal(leftPass.layers[1].hd, true, '常态左眼通道不能移动常态右眼');
assert.equal(leftPass.layers[0].hd, true, '其他眼型不能进入注视偏移通道');
const seekCalls = [];
const faceCalls = [];
const gazeOnlyDisplay = new ExpressionDisplay({
  image: {},
  lottieContainer: {},
  faceProvider: () => ({
    showLottieLayers: (...args) => faceCalls.push(args),
  }),
});
gazeOnlyDisplay.animationReady = true;
gazeOnlyDisplay.assetKey = 'lottie:fixture';
gazeOnlyDisplay.animations = passes.map((pass) => ({
  animation: {
    goToAndStop: (...args) => seekCalls.push(args),
  },
  canvas: { style: {} },
  pass,
}));
gazeOnlyDisplay.inPoint = 0;
gazeOnlyDisplay.desiredFrame = 30;
gazeOnlyDisplay.appliedFrame = 30;
gazeOnlyDisplay.appliedGazeKey = '0,0,0,0';
gazeOnlyDisplay.desiredGaze = normalizeGaze({
  left_x: 12,
  left_y: -3,
  right_x: 12,
  right_y: -3,
});
gazeOnlyDisplay.applyLottieFrame();
assert.equal(
  seekCalls.length,
  0,
  '仅 gaze 改变时不得重新 seek 所有 Lottie 通道',
);
assert.equal(
  faceCalls.length,
  1,
  '仅 gaze 改变时须通知 Three.js 移动现成眼层',
);
assert.equal(faceCalls[0][3], false, '仅 gaze 改变时不得上传新的 Three.js 纹理');
assert.equal(
  gazeOnlyDisplay.animations[1].canvas.style.transform,
  'translate3d(1.8750%, -1.1450%, 0)',
  '网页左眼层必须把源画布像素偏移换算为合成层百分比位移',
);
assert.equal(
  gazeOnlyDisplay.animations[0].canvas.style.transform,
  'translate3d(0, 0, 0)',
  '非眼睛图层不得随 gaze 移动',
);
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
  '正方位角必须映射到机器人右侧(-Y)',
);
const absoluteFaceTarget = faceTargetPosition(
  { azimuth_degrees: 45, elevation_degrees: -20 },
  FACE_TARGET_DISTANCE_METERS,
  FACE_REFERENCE_ORIGIN,
  {
    spatial_anchor_valid: true,
    target_point_robot_base_m: [0.71, -0.08, 0.23],
  },
);
assert.deepEqual(
  absoluteFaceTarget,
  [0.71, -0.08, 0.23],
  '蓝球必须优先使用Agent解算后的机器人基座三维目标，不能继续混用原始相机射线',
);
const faceOverlay = new FaceTargetOverlay();
const faceOverlayRoot = new THREE.Group();
faceOverlay.attach(faceOverlayRoot);
faceOverlay.observe({ azimuth_degrees: 0, elevation_degrees: 0 }, null, 1000);
assert.equal(faceOverlay.group.visible, true, '检测到人脸时参考球必须显示');
faceOverlay.animate(1501, 0.016);
assert.equal(faceOverlay.group.visible, false, '丢失人脸超过0.5秒时参考球必须隐藏');
const faceSource = await readFile(resolve(root, 'src/face-display.js'), 'utf8');
if (!faceSource.includes('showLottieLayers(items, key, gaze, frameChanged = true)')
    || !faceSource.includes('mesh.position.y = (x / 640) * WIDTH')
    || !faceSource.includes('if (frameChanged) texture.needsUpdate = true')) {
  throw new Error('Three.js面屏的Lottie分层位移或按帧纹理同步逻辑缺失');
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
const expressionDist = await readFile(resolve(root, 'dist/expression.html'), 'utf8');
if (!expressionDist.includes('Bangboo 纯净表情')) throw new Error('生产构建缺少纯净全屏表情页');
console.log(`verify: 页面字段完整，${meshes.length} 个模型网格独立存在，生产构建有效`);
