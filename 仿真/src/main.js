import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import { FaceDisplay } from './face-display.js';
import './styles.css';

const JOINTS = ['pitch_link', 'roll_link', 'yaw_link', 'leftear_pitch_link', 'leftear_roll_link', 'rightear_pitch_link', 'rightear_roll_link'];
const LABELS = ['头俯仰', '头横滚', '头偏航', '左耳俯仰', '左耳横滚', '右耳俯仰', '右耳横滚'];
const $ = (id) => document.getElementById(id);
const yesNo = (value) => value == null ? '—' : value === 'unknown' ? '未知' : value ? '是' : '否';
const shown = (value, fallback = '—') => value == null || value === '' ? fallback : String(value);
const fixed = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '—';

class Viewer {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x081116);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.robot = null;
    this.face = null;
    this.targets = new Float64Array(7);
    this.current = new Float64Array(7);
    this.lastTime = performance.now();
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.4));
    $('viewport').append(this.renderer.domElement);
    this.camera.position.set(0.62, 0.34, 0.72);
    this.controls.target.set(0.08, 0.12, 0);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xe6f7ff, 0x1b2830, 2.5));
    const key = new THREE.DirectionalLight(0xffffff, 2.8);
    key.position.set(0.6, 0.8, 0.5);
    this.scene.add(key, new THREE.GridHelper(1.2, 24, 0x33515d, 0x17262d));
    new ResizeObserver(() => this.resize()).observe($('viewport'));
    this.animate();
  }

  load() {
    return new Promise((resolve, reject) => {
      new URDFLoader().load('/model/small_head_ear.urdf', (robot) => {
        robot.rotation.x = -Math.PI / 2;
        this.robot = robot;
        this.face = new FaceDisplay(robot);
        this.scene.add(robot);
        $('model-status').textContent = '模型就绪 · 仅响应 ROS2 实际输出';
        resolve();
      }, undefined, reject);
    });
  }

  setTargets(values) {
    if (Array.isArray(values) && values.length === 7) this.targets.set(values.map(Number));
  }

  resize() {
    const host = $('viewport');
    const width = Math.max(1, host.clientWidth);
    const height = Math.max(1, host.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  animate(now = performance.now()) {
    requestAnimationFrame((time) => this.animate(time));
    const dt = Math.min(0.05, Math.max(0, (now - this.lastTime) / 1000));
    this.lastTime = now;
    const blend = 1 - Math.exp(-dt / 0.045);
    if (this.robot) JOINTS.forEach((name, index) => {
      this.current[index] += (this.targets[index] - this.current[index]) * blend;
      this.robot.setJointValue(name, this.current[index]);
    });
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

let viewer;
try {
  viewer = new Viewer();
} catch (error) {
  console.error('3D renderer unavailable', error);
  viewer = {
    face: null,
    setTargets() {},
    load() { return Promise.reject(error); },
  };
}
const jointStrip = $('joint-strip');
LABELS.forEach((label, index) => {
  const item = document.createElement('div');
  item.innerHTML = `<span>${label}</span><strong id="joint-${index}">0.0°</strong>`;
  jointStrip.append(item);
});

let stopped = false;
let lastExpression = -1;
let lastAudio = -1;
let browserAudioEnabled = false;
let visionReconnectTimer = null;

const panelStateKey = 'bangboo-simulation-panels-v1';
let savedPanels = {};
try { savedPanels = JSON.parse(localStorage.getItem(panelStateKey) ?? '{}'); } catch { savedPanels = {}; }

function setPanelCollapsed(card, collapsed) {
  const button = card.querySelector('.panel-toggle');
  const label = card.querySelector('h2')?.textContent ?? card.dataset.panel;
  card.classList.toggle('is-collapsed', collapsed);
  button.setAttribute('aria-expanded', String(!collapsed));
  button.textContent = collapsed ? '+' : '−';
  button.title = `${collapsed ? '展开' : '缩小'} ${label} 窗口`;
}

document.querySelectorAll('.collapsible-card').forEach((card) => {
  setPanelCollapsed(card, Boolean(savedPanels[card.dataset.panel]));
  card.querySelector('.panel-toggle').addEventListener('click', () => {
    const collapsed = !card.classList.contains('is-collapsed');
    setPanelCollapsed(card, collapsed);
    savedPanels[card.dataset.panel] = collapsed;
    try { localStorage.setItem(panelStateKey, JSON.stringify(savedPanels)); } catch { /* optional */ }
  });
});

function lineData(perception, name) {
  return perception?.lines?.[name]?.data ?? {};
}

function setStatus(element, text, kind = 'ok') {
  element.textContent = text;
  element.className = `${element.classList.contains('status-pill') ? 'status-pill' : 'mini-status'} ${kind}`;
}

function renderVision(perception) {
  const line = perception?.lines?.B;
  const data = lineData(perception, 'B');
  const meta = data.meta ?? {};
  const kind = meta.status === 'ok' && line?.available ? 'ok' : meta.status === 'reconnecting' ? 'bad' : 'waiting';
  setStatus($('vision-status'), meta.status === 'ok' ? `设备 ${shown(data.device)}` : shown(meta.status, '等待输入'), kind);
  $('vision-person').textContent = yesNo(data.person_present);
  $('vision-primary').textContent = yesNo(data.primary_user_detected);
  $('vision-eye').textContent = yesNo(data.eye_contact);
  $('vision-gesture').textContent = shown(data.gesture);
  $('vision-distance').textContent = shown(data.distance_level);
  $('vision-confidence').textContent = fixed(data.confidence, 3);
  if (meta.status === 'ok' && line?.available) {
    $('vision-placeholder').hidden = true;
    $('vision-image').classList.add('visible');
  } else {
    $('vision-placeholder').hidden = false;
  }
}

function renderSpeech(perception) {
  const line = perception?.lines?.C;
  const data = lineData(perception, 'C');
  const speech = data.state ?? {};
  const meta = data.meta ?? {};
  const speaking = Boolean(speech.speech_detected);
  const kind = meta.status === 'degraded' || meta.status === 'reconnecting' ? 'bad' : line?.available ? 'ok' : 'waiting';
  setStatus($('speech-status'), speaking ? '正在识别' : shown(meta.status, '等待输入'), kind);
  $('asr-text').textContent = shown(speech.asr_text, speaking ? '检测到语音，暂无文本' : '尚未识别到语音');
  $('speech-emotion').textContent = shown(speech.speech_emotion);
  $('speech-keyword').textContent = shown(speech.keyword, '无');
  $('speech-intent').textContent = shown(speech.semantic_intent);
  $('intent-confidence').textContent = fixed(speech.semantic_intent_confidence, 3);
  $('speech-rms').textContent = fixed(speech.rms, 1);
  $('speech-directed').textContent = yesNo(speech.speech_directed_to_robot);
}

function setEvidence(id, label, value, active) {
  const element = $(id);
  element.textContent = `${label} ${value}`;
  element.classList.toggle('active', Boolean(active));
}

function renderDecision(decision, perception) {
  const bLine = perception?.lines?.B;
  const cLine = perception?.lines?.C;
  const vision = lineData(perception, 'B');
  const audio = lineData(perception, 'C');
  const speech = audio.state ?? {};
  const actionCode = shown(decision?.action_code);
  const actionName = shown(decision?.action_name, '未产生决策');
  const speaking = Boolean(speech.speech_detected);
  const transcript = shown(speech.asr_text, speaking ? '正在收集语音…' : '尚无语音证据');
  const intent = shown(speech.semantic_intent, 'none');
  const hasIntent = intent !== 'none' && intent !== '—';
  const hasSpeechEvidence = speaking || Boolean(speech.asr_text);

  $('decision-code').textContent = actionCode;
  $('decision-name').textContent = actionName;
  $('decision-e').textContent = `${fixed(decision?.E, 1)} · ${shown(decision?.E_bit)}`;
  $('decision-u').textContent = `${fixed(decision?.U, 1)} · ${shown(decision?.U_bit)}`;
  $('decision-i').textContent = `${fixed(decision?.I, 1)} · ${shown(decision?.I_bit)}`;
  $('decision-input-sequence').textContent = `SEQ ${shown(decision?.source_perception_sequence ?? perception?.sequence)}`;
  $('decision-transcript').textContent = transcript;
  $('decision-overlay-result').textContent = `${actionCode} · ${actionName}`;

  setEvidence('evidence-person', 'B 人员', yesNo(vision.person_present), vision.person_present);
  setEvidence('evidence-eye', 'B 对视', yesNo(vision.eye_contact), vision.eye_contact);
  setEvidence('evidence-speech', 'C 语音', speaking ? '活动' : hasSpeechEvidence ? '已识别' : '否', hasSpeechEvidence);
  setEvidence('evidence-intent', 'C 意图', intent, hasIntent);
  $('decision-audio-pulse').classList.toggle('active', speaking);
  const rms = Math.max(0, Number(speech.rms) || 0);
  $('decision-audio-level').style.width = `${Math.min(100, Math.sqrt(rms / 4000) * 100).toFixed(1)}%`;

  $('decision-flow-b').textContent = bLine?.available ? `${vision.person_present ? '有人' : '无人'} / ${vision.eye_contact ? '对视' : '未对视'}` : '不可用';
  $('decision-flow-c').textContent = cLine?.available ? speaking ? '语音活动' : hasSpeechEvidence ? '文本就绪' : '静音' : '不可用';
  $('decision-flow-rule').textContent = shown(decision?.channel);
  $('decision-flow-output').textContent = actionCode;

  const events = Object.entries(decision?.events ?? {}).filter(([, active]) => active).map(([name]) => name);
  $('decision-detail').textContent = `通道 ${shown(decision?.channel)} · 事件 ${events.length ? events.join('、') : '无'} · 输入${decision?.input_stale ? '已过期' : '有效'}`;
  if (!decision) setStatus($('decision-fresh'), '等待决策', 'waiting');
  else setStatus($('decision-fresh'), decision.input_stale ? '输入过期' : '实时', decision.input_stale ? 'bad' : 'ok');
}

function renderChannels(channels) {
  $('channel-list').replaceChildren(...Object.entries(channels ?? {}).map(([name, item]) => {
    const row = document.createElement('div');
    const state = item.error ? '格式错误' : item.fresh ? '实时' : item.received ? '已超时' : '未收到';
    row.className = item.error ? 'bad' : item.fresh ? 'ok' : 'waiting';
    row.innerHTML = `<span>${name.toUpperCase()}<small>${item.topic}</small></span><strong>${state}<small>${item.count ?? 0} 条</small></strong>`;
    return row;
  }));
}

function renderMedia(state) {
  const expression = state.expression ?? {};
  if (expression.version !== lastExpression) {
    lastExpression = expression.version;
    if (expression.active) {
      const url = `${expression.url}&t=${Date.now()}`;
      $('expression-image').src = url;
      $('expression-image').classList.add('visible');
      viewer.face?.show(url, expression.version);
    } else {
      $('expression-image').removeAttribute('src');
      $('expression-image').classList.remove('visible');
      viewer.face?.clear();
    }
  }
  $('expression-name').textContent = expression.active ? expression.name : '无表情输出';
  const audio = state.audio ?? {};
  $('audio-name').textContent = audio.active ? audio.name : '无音频输出';
  $('audio-mode').textContent = audio.error ? `播放错误：${audio.error}` : audio.host_playback ? '主机实际播放已启用' : '主机播放已关闭';
  if (browserAudioEnabled && audio.active && audio.version !== lastAudio) {
    lastAudio = audio.version;
    const player = $('browser-audio');
    player.src = `${audio.url}&t=${Date.now()}`;
    player.play().catch(() => {});
  }
}

function render(state) {
  viewer.setTargets(state.targets);
  (state.targets ?? []).forEach((value, index) => { const el = $(`joint-${index}`); if (el) el.textContent = `${(value * 180 / Math.PI).toFixed(1)}°`; });
  const agent = state.agent ?? {};
  renderVision(agent.perception);
  renderSpeech(agent.perception);
  renderDecision(agent.decision, agent.perception);
  renderChannels(state.channels);
  renderMedia(state);
  const output = agent.output ?? {};
  $('active-motion').textContent = `动作：${shown(output.active_action)} · ${shown(output.phase)} · 帧 ${shown(output.frame)}`;
  const essential = ['body', 'ears', 'display', 'speaker'];
  const fresh = essential.some((name) => state.channels?.[name]?.fresh);
  setStatus($('connection-status'), fresh ? 'ROS2 输出实时' : agent.error ? '等待 Agent' : '等待 ROS2 输出', fresh ? 'ok' : 'waiting');
}

async function pollState() {
  while (!stopped) {
    const began = performance.now();
    try {
      const response = await fetch('/api/state', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      render(await response.json());
    } catch (error) {
      if (!stopped) setStatus($('connection-status'), `连接异常：${error.message}`, 'bad');
    }
    await new Promise((resolve) => setTimeout(resolve, Math.max(0, 50 - (performance.now() - began))));
  }
}

function connectVisionStream() {
  if (stopped) return;
  const image = $('vision-image');
  image.src = `/api/vision-stream?t=${Date.now()}`;
  image.classList.add('visible');
}

$('vision-image').addEventListener('load', () => {
  $('vision-placeholder').hidden = true;
});

$('vision-image').addEventListener('error', () => {
  if (stopped) return;
  $('vision-image').classList.remove('visible');
  $('vision-placeholder').hidden = false;
  $('vision-placeholder').textContent = 'B 线标注画面尚未就绪，正在重新连接视频流';
  clearTimeout(visionReconnectTimer);
  visionReconnectTimer = setTimeout(connectVisionStream, 600);
});

$('browser-audio-toggle').addEventListener('click', () => {
  browserAudioEnabled = !browserAudioEnabled;
  $('browser-audio-toggle').textContent = `网页声音：${browserAudioEnabled ? '开' : '关'}`;
  if (!browserAudioEnabled) { $('browser-audio').pause(); $('browser-audio').removeAttribute('src'); }
  else lastAudio = -1;
});

$('end-simulation').addEventListener('click', async () => {
  if (!confirm('结束当前网页仿真？这不会停止 Agent。')) return;
  $('end-simulation').disabled = true;
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch { /* server may close first */ }
  stopped = true;
  $('stopped-overlay').hidden = false;
});

viewer.load().catch((error) => { $('model-status').textContent = `模型加载失败：${error.message}`; });
pollState();
connectVisionStream();
