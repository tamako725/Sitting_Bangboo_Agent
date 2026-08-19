import { readFile, readdir, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ExpressionDisplay,
  relativeLottieFrame,
} from '../src/expression-display.js';
import { PersistentExpressionSurface } from '../src/persistent-expression-surface.js';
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
  'viewport', 'vision-image', 'vision-transport', 'asr-text', 'decision-code', 'channel-list',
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
  throw new Error('缩小状态或本机持久视频流逻辑缺失');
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
if (!source.includes('STATE_POLL_INTERVAL_MS = 100')
    || !source.includes('EAR_HISTORY_POLL_INTERVAL_MS = 100')
    || !source.includes('ExpressionDisplay')) {
  throw new Error('本机限频状态/耳朵历史轮询或统一表情渲染器缺失');
}
if (!source.includes("new URL('/api/v1/vision-stream', upstream)")
    || !source.includes("visionStreamMode = useDirect ? 'direct' : 'proxy'")
    || !source.includes('VISION_DIRECT_RETRY_MS = 30_000')) {
  throw new Error('Orin MJPEG 浏览器直连、Pi代理回退或直连重试逻辑缺失');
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
if (!html.includes('<img id="vision-image"')) throw new Error('B线视频流显示元素缺失');
const expressionPage = await readFile(resolve(root, 'expression.html'), 'utf8');
if (!expressionPage.includes('id="expression-image"')
    || !expressionPage.includes('id="expression-lottie"')
    || !expressionPage.includes('id="expression-retained"')
    || !expressionPage.includes('/src/expression-page.js')
    || expressionPage.includes('<button')
    || expressionPage.includes('status')) {
  throw new Error('纯净全屏表情页结构、入口或无控件约束缺失');
}
const expressionPageSource = await readFile(resolve(root, 'src/expression-page.js'), 'utf8');
if (!expressionPageSource.includes('new ExpressionDisplay(')
    || !expressionPageSource.includes('new PersistentExpressionSurface(')
    || !expressionPageSource.includes('faceProvider: () => retainedSurface')
    || !expressionPageSource.includes("postDiagnostic('page_ready'")
    || !expressionPageSource.includes("fetch('/api/state'")
    || !expressionPageSource.includes('display.show(expression)')
    || !expressionPageSource.includes('STATE_POLL_INTERVAL_MS = 50')) {
  throw new Error('全屏表情页未复用统一渲染器或20 Hz实时后端状态');
}
const expressionPageStyles = await readFile(resolve(root, 'src/expression-page.css'), 'utf8');
if (!expressionPageStyles.includes('width: min(150vw, calc(150vh * 2.13807))')
    || !expressionPageStyles.includes('aspect-ratio: 2.13807 / 1')
    || !expressionPageStyles.includes('scaleX(0.81)')
    || !expressionPageStyles.includes('background: #000')) {
  throw new Error('全屏表情页未保留远端真机屏幕像素比例校正或黑色补边');
}
const viteSource = await readFile(resolve(root, 'vite.config.js'), 'utf8');
if (!viteSource.includes("expression: resolve(__dirname, 'expression.html')")) {
  throw new Error('Vite生产构建未包含expression.html多页面入口');
}
const serverSource = await readFile(resolve(root, 'src/simulation_server.py'), 'utf8');
if (!serverSource.includes('multipart/x-mixed-replace')
    || !serverSource.includes('"/api/vision-stream"')
    || !serverSource.includes('"/api/vision-frame"')
    || !serverSource.includes('AgentVisionPoller')
    || !serverSource.includes('--vision-api')) {
  throw new Error('本机MJPEG优先、JPEG降级的视频中继缺失');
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
if (!serverSource.includes('"/api/expression-diagnostics"')
    || !serverSource.includes('"/api/expression-history"')
    || !serverSource.includes('[display-event]')
    || !serverSource.includes('[expression-browser]')) {
  throw new Error('真机表情命令或浏览器渲染诊断日志缺失');
}
const expressionSource = await readFile(resolve(root, 'src/expression-display.js'), 'utf8');
if (!expressionSource.includes("renderer: 'canvas'")
    || !expressionSource.includes('autoplay: false')
    || !expressionSource.includes('relativeLottieFrame(absoluteFrame, this.inPoint)')
    || !expressionSource.includes('goToAndStop(relativeFrame, true)')
    || !expressionSource.includes('beginPendingAsset(assetKey)')
    || !expressionSource.includes('commitPendingLottie(')
    || !expressionSource.includes("layer.style.visibility = 'hidden'")) {
  throw new Error('Lottie Canvas逐帧锁定或新资源就绪后再切换的防黑屏逻辑缺失');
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

const originalDocument = globalThis.document;
const canvasContexts = [];
const createDiagnosticCanvas = () => {
  const listeners = new Map();
  const context = {
    fillCount: 0,
    drawCount: 0,
    globalAlpha: 1,
    fillStyle: '#000',
    globalCompositeOperation: 'source-over',
    fillRect() { this.fillCount += 1; },
    drawImage() { this.drawCount += 1; },
    getImageData() {
      return { data: new Uint8ClampedArray(8 * 4).fill(255) };
    },
    save() {},
    restore() {},
    setTransform() {},
  };
  canvasContexts.push(context);
  return {
    width: 2200,
    height: 900,
    getContext: () => context,
    addEventListener: (name, callback) => listeners.set(name, callback),
  };
};
globalThis.document = { createElement: () => createDiagnosticCanvas() };
const retainedCanvas = createDiagnosticCanvas();
const surfaceDiagnostics = [];
const persistentSurface = new PersistentExpressionSurface(retainedCanvas, {
  validationWidth: 2,
  validationHeight: 1,
  onDiagnostic: (event) => surfaceDiagnostics.push(event),
});
assert.equal(persistentSurface.commit(createDiagnosticCanvas(), 'face:1'), true);
const frontFillsAfterCommit = retainedCanvas.getContext().fillCount;
persistentSurface.clear();
assert.equal(
  retainedCanvas.getContext().fillCount,
  frontFillsAfterCommit,
  '收到clear后必须保留最后一帧，不能重画黑屏',
);
assert.equal(persistentSurface.snapshot().hasValidFrame, true);
assert.ok(surfaceDiagnostics.includes('clear_retained'));
globalThis.document = originalDocument;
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

const validatedAssets = JSON.parse(await readFile(
  resolve(root, 'scripts/expression-assets.sha256.json'), 'utf8',
));
for (const [relativePath, expectedHash] of Object.entries(validatedAssets)) {
  const contents = await readFile(resolve(root, relativePath));
  const actualHash = createHash('sha256').update(contents).digest('hex');
  assert.equal(
    actualHash,
    expectedHash,
    `${relativePath} 已偏离像素级验收版本；更新指纹前必须重新执行黑帧渲染检查`,
  );
}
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
if (!faceSource.includes('showCanvas(canvas, key)')
    || !faceSource.includes('drawSurface(surface)')
    || !faceSource.includes('this.context.drawImage(surface')) {
  throw new Error('Three.js面屏的Canvas表情同步逻辑缺失');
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
console.log(
  `verify: 页面字段完整，${meshes.length} 个模型网格独立存在，` +
  `${Object.keys(validatedAssets).length} 个防黑帧资源指纹有效，生产构建有效`,
);
