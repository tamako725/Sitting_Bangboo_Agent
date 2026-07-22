import { readFile, readdir, stat } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const requiredIds = [
  'viewport', 'vision-image', 'asr-text', 'decision-code', 'channel-list',
  'expression-image', 'audio-name', 'end-simulation', 'stopped-overlay',
  'panel-b', 'panel-c', 'panel-d', 'panel-decision', 'panel-output',
  'touch-head-front', 'touch-cheek-left', 'touch-cheek-right', 'touch-head-top',
  'touch-head-back', 'touch-belly', 'touch-butt-left', 'touch-butt-right',
  'touch-hand-left', 'touch-hand-right', 'touch-force', 'touch-agent-area', 'touch-imu',
  'decision-transcript', 'decision-audio-level',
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
if (html.includes('id="decision-vision-image"')) throw new Error('DECISION 不应重复显示 B 线视频');
const serverSource = await readFile(resolve(root, 'src/simulation_server.py'), 'utf8');
if (!serverSource.includes('multipart/x-mixed-replace') || !serverSource.includes('AgentVisionPoller')) {
  throw new Error('单路视频中继或 MJPEG 服务缺失');
}
if (!serverSource.includes('TOUCH_INPUT_TOPIC') || !serverSource.includes('TOUCH_HEARTBEAT_TTL_SECONDS')) {
  throw new Error('ROS2 触觉发布或失联释放逻辑缺失');
}
const meshDir = resolve(root, 'public/model/meshes');
const meshes = (await readdir(meshDir)).filter((name) => name.endsWith('.STL'));
if (meshes.length !== 8) throw new Error(`预期 8 个独立 STL，实际 ${meshes.length}`);
for (const name of meshes) {
  if ((await stat(resolve(meshDir, name))).size < 1000) throw new Error(`${name} 无效`);
}
const dist = await readFile(resolve(root, 'dist/index.html'), 'utf8');
if (!dist.includes('Bangboo 实际输出仿真')) throw new Error('生产构建不存在或页面标题错误');
console.log(`verify: 页面字段完整，${meshes.length} 个模型网格独立存在，生产构建有效`);
