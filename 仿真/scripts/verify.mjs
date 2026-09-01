import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ExpressionDisplay, relativeLottieFrame } from '../src/expression-display.js';
import { ActionSelectionDraft } from '../src/action-selection.js';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const requiredIds = [
  'viewport', 'vision-image', 'asr-text', 'decision-code', 'channel-list',
  'action-select', 'play-selected-action', 'hold-neutral', 'restore-automatic', 'action-control-status',
  'workspace-clip-alert', 'workspace-ranges',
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
if (!source.includes('TOUCH_AREA_INFO') || !source.includes('/api/touch-input')) {
  throw new Error('网页触摸按钮逻辑缺失');
}
for (const forbidden of ['from \'three\'', 'STLLoader', 'WebGLRenderer', 'requestAnimationFrame', 'COMPLETE_ROBOT_MESHES']) {
  if (source.includes(forbidden)) throw new Error(`网页机器人渲染未关闭：仍包含 ${forbidden}`);
}
if (!source.includes('renderIsaacStatus(state.robot_state)')
    || !html.includes('机器人仅在 Isaac Sim Viewer 中渲染')) {
  throw new Error('Isaac Viewer 主显示状态或网页占位提示缺失');
}
if (!source.includes('renderIsaacWorkspace')
    || !source.includes('controller.clipping')
    || !source.includes('workspace.ranges')) {
  throw new Error('Isaac工作空间范围或越界裁切提示缺失');
}
if (!source.includes("fetch('/api/actions'")
    || !source.includes("fetch('/api/action-override'")
    || !source.includes("fetch('/api/isaac-neutral'")
    || !source.includes("sendActionOverride(null)")) {
  throw new Error('手动动作清单、机构归零或恢复自动逻辑缺失');
}
if (!source.includes('STATE_POLL_INTERVAL_MS = 100') || !source.includes('ExpressionDisplay')) {
  throw new Error('低频遥测轮询或统一表情渲染器缺失');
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
if (!serverSource.includes('send_isaac_task_udp')
    || !serverSource.includes('state.isaac_task_packet(now)')
    || !serverSource.includes('--isaac-command-port')) {
  throw new Error('动画目标到Isaac闭链任务空间的命令链缺失');
}
const commandSource = await readFile(resolve(root, 'src/closed_chain_command.py'), 'utf8');
const controllerSource = await readFile(resolve(root, 'isaac/task_space_control.py'), 'utf8');
const bridgeSource = await readFile(resolve(root, 'isaac/closed_chain_ros_bridge.py'), 'utf8');
const launcherSource = await readFile(resolve(root, '../start_all.sh'), 'utf8');
const kinematicsSource = await readFile(
  resolve(root, 'isaac/kinematics/closed_chain_kinematics.py'), 'utf8',
);
if (!commandSource.includes('legacy_joints_to_tasks')
    || !commandSource.includes('"Left arm": [0.0, 0.0]')) {
  throw new Error('旧7轴BVH到新闭链任务坐标的安全映射缺失');
}
if (!controllerSource.includes('class TaskSpaceSolver')
    || !controllerSource.includes('seed_active_rad=self.previous_active.get(name)')
    || !bridgeSource.includes('closure_status(monitor_views)')
    || !bridgeSource.includes('rss_platform_face_tilt_deg')
    || !bridgeSource.includes('yaw_face_tilt_deg')
    || !bridgeSource.includes('validate_tasks(value["tasks"])')
    || !kinematicsSource.includes('class CompleteRobotKinematics')) {
  throw new Error('迁移的闭链IK、连续支路或PhysX闭合监测缺失');
}
if (!bridgeSource.includes('set_camera_view(')
    || !bridgeSource.includes('/OmniverseKit_Persp')
    || !launcherSource.includes('BANGBOO_ISAAC_HEADLESS')
    || !launcherSource.includes('Isaac Sim Viewer')) {
  throw new Error('Isaac Sim Viewer 默认可视化启动或相机布置缺失');
}
if (!bridgeSource.includes('GroundPlaneCfg(')
    || !bridgeSource.includes('/World/BangbooGround')
    || !bridgeSource.includes('GROUND_Z')) {
  throw new Error('Isaac Sim 可见碰撞地面缺失');
}
if (!bridgeSource.includes('create_face_screen(stage, yaw_body, YAW_MESH_NORMAL)')
    || !bridgeSource.includes('DynamicTextureProvider(SCREEN_TEXTURE_NAME)')
    || !bridgeSource.includes('ExpressionRasterizerProcess')
    || !bridgeSource.includes('expression_texture.update()')) {
  throw new Error('Isaac头部动态表情屏幕或逐帧纹理更新缺失');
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
const expressionPageSource = await readFile(resolve(root, 'src/expression-page.js'), 'utf8');
if (!expressionSource.includes("renderer: 'canvas'")
    || !expressionSource.includes('autoplay: false')
    || !expressionSource.includes('relativeLottieFrame(absoluteFrame, this.inPoint)')
    || !expressionSource.includes('goToAndStop(relativeFrame, true)')) {
  throw new Error('Lottie Canvas逐帧锁定渲染逻辑缺失');
}
if (!expressionPageSource.includes('class IsaacExpressionRaster')
    || !expressionPageSource.includes("fetchImpl('/api/expression-frame'")
    || !expressionPageSource.includes("'Content-Type': 'image/png'")
    || !expressionPageSource.includes('this.canvas.width = 640')
    || !expressionPageSource.includes('this.canvas.height = 262')) {
  throw new Error('Isaac屏幕的640x262离屏表情帧链路缺失');
}
assert.equal(relativeLottieFrame(0, 0), 0, 'M1 ip=0 的帧号必须保持不变');
assert.equal(relativeLottieFrame(10, 10), 0, '非零 ip 的起始绝对帧必须 seek 到相对帧0');

const actionSelection = new ActionSelectionDraft();
actionSelection.choose('M2U0I1E0');
assert.equal(
  actionSelection.displayedValue('M1U0I0E1'),
  'M2U0I1E0',
  'Agent 确认新动作前，轮询不得覆盖用户刚选择的动作',
);
actionSelection.clear();
assert.equal(
  actionSelection.displayedValue('M2U0I1E0'),
  'M2U0I1E0',
  '命令确认后应恢复跟随 Agent 实际状态',
);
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
const packageJson = JSON.parse(await readFile(resolve(root, 'package.json'), 'utf8'));
if (!packageJson.dependencies?.['lottie-web']) throw new Error('package.json 缺少 lottie-web');
const dist = await readFile(resolve(root, 'dist/index.html'), 'utf8');
if (!dist.includes('Bangboo 实际输出仿真')) throw new Error('生产构建不存在或页面标题错误');
console.log('verify: 页面字段完整，网页机器人 WebGL 渲染已禁用，生产构建有效');
