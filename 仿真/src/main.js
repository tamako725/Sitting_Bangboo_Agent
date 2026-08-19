import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import { ExpressionDisplay } from './expression-display.js';
import { FaceDisplay } from './face-display.js';
import { FaceTargetOverlay } from './face-target-overlay.js';
import './styles.css';

const JOINTS = ['pitch_link', 'roll_link', 'yaw_link', 'leftear_pitch_link', 'leftear_roll_link', 'rightear_pitch_link', 'rightear_roll_link'];
const URDF_JOINTS = Object.freeze({
  pitch_link: 'neck_pitch_1',
  roll_link: 'neck_row_2',
  yaw_link: 'neck_yaw_3',
  leftear_pitch_link: 'ear_left_pitch_7',
  leftear_roll_link: 'ear_left_row_6',
  rightear_pitch_link: 'ear_right_pitch4',
  rightear_roll_link: 'ear_right_row_5',
});
const LABELS = ['头俯仰', '头横滚', '头偏航', '左耳俯仰', '左耳横滚', '右耳俯仰', '右耳横滚'];
const MODEL_GROUND_Y = -0.193;
const TOUCH_AREA_INFO = {
  cheek_left: { label: '左侧脸', link: 'neck_yaw_3', position: [-0.105, 0.040, 0.030], scale: [0.012, 0.020, 0.029] },
  cheek_right: { label: '右侧脸', link: 'neck_yaw_3', position: [0.105, 0.040, 0.030], scale: [0.012, 0.020, 0.029] },
  head_top: { label: '头顶', link: 'neck_yaw_3', position: [0, 0, 0.120], scale: [0.034, 0.034, 0.011] },
  head_back_left: { label: '左后脑勺', link: 'neck_yaw_3', position: [-0.030, -0.105, 0.035], scale: [0.020, 0.011, 0.035] },
  head_back_right: { label: '右后脑勺', link: 'neck_yaw_3', position: [0.030, -0.105, 0.035], scale: [0.020, 0.011, 0.035] },
  belly: { label: '肚子', force: true, link: 'base_link', position: [0, 0.130, -0.070], scale: [0.055, 0.010, 0.044] },
  butt_left: { label: '左屁股', link: 'base_link', position: [-0.055, -0.125, -0.110], scale: [0.033, 0.010, 0.026] },
  butt_right: { label: '右屁股', link: 'base_link', position: [0.055, -0.125, -0.110], scale: [0.033, 0.010, 0.026] },
  hand_left: { label: '左手', link: 'base_link', position: [-0.190, 0, -0.060], scale: [0.011, 0.029, 0.038] },
  hand_right: { label: '右手', link: 'base_link', position: [0.190, 0, -0.060], scale: [0.011, 0.029, 0.038] },
};
const FORCE_TOUCH_AREAS = new Set(Object.entries(TOUCH_AREA_INFO).filter(([, info]) => info.force).map(([area]) => area));
const touchAreaLabel = (area) => TOUCH_AREA_INFO[area]?.label ?? (area === 'none' ? '无' : String(area ?? '—'));
const $ = (id) => document.getElementById(id);
const yesNo = (value) => value == null ? '—' : value === 'unknown' ? '未知' : value ? '是' : '否';
const shown = (value, fallback = '—') => value == null || value === '' ? fallback : String(value);
const fixed = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '—';
const IDENTITY_STATUS_LABELS = {
  disabled: "身份库未启用",
  pending: "识别中",
  unknown: "未知用户",
  recognized: "已识别",
};
const ENROLLMENT_LABELS = {
  disabled: "未启用",
  no_primary: "等待主用户",
  waiting_duration: "等待互动时长",
  waiting_interaction: "等待有效互动",
  waiting_quality: "等待人脸质量",
  enrolled: "已注册",
  recognized: "已有档案",
  failed: "注册失败",
};
const M_REASON_LABELS = {
  primary_user_detected: "检测到主用户",
  "distance_trend=approaching": "用户正在靠近",
  loud_noise: "检测到巨响",
  "beat_detected(刚开始)": "检测到节拍开始",
  environmental_play_just_detected: "检测到环境播放事件",
  command_stop_just_detected: "检测到停止指令",
  "safety_state.is_triggered": "物理安全状态已触发",
  "无信号(默认兜底)": "当前没有有效交互信号，进入默认待机",
  M2: "检测到非接触互动信号",
};
const STATE_POLL_INTERVAL_MS = 100;
const EAR_HISTORY_POLL_INTERVAL_MS = 100;
const VISION_DIRECT_RETRY_MS = 30_000;
const EAR_AXES = {
  left_roll: '左耳横滚',
  left_pitch: '左耳俯仰',
  right_roll: '右耳横滚',
  right_pitch: '右耳俯仰',
};
let expressionDisplay = null;

class Viewer {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x081116);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.robot = null;
    this.face = null;
    this.faceTargetOverlay = new FaceTargetOverlay();
    this.targets = new Float64Array(7);
    this.current = new Float64Array(7);
    this.touchHotspots = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.lastTime = performance.now();
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.4));
    $('viewport').append(this.renderer.domElement);
    this.camera.position.set(0.50, 0.28, -0.72);
    this.controls.target.set(0, 0.07, 0);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xe6f7ff, 0x1b2830, 2.5));
    const key = new THREE.DirectionalLight(0xffffff, 2.8);
    key.position.set(0.6, 0.8, 0.5);
    const grid = new THREE.GridHelper(1.2, 24, 0x33515d, 0x17262d);
    grid.position.y = MODEL_GROUND_Y;
    this.scene.add(key, grid);
    new ResizeObserver(() => this.resize()).observe($('viewport'));
    this.animate();
  }

  load() {
    return new Promise((resolve, reject) => {
      new URDFLoader().load('/model/small_head_ear.urdf', (robot) => {
        robot.rotation.x = -Math.PI / 2;
        this.robot = robot;
        this.face = new FaceDisplay(robot);
        this.faceTargetOverlay.attach(robot);
        expressionDisplay?.refreshFace();
        this.scene.add(robot);
        this.addTouchHotspots();
        this.installTouchInteraction();
        $('model-status').textContent = '模型就绪 · 红色=位置/时间 · 橙色=含力度';
        resolve();
      }, undefined, reject);
    });
  }

  addTouchHotspots() {
    const geometry = new THREE.SphereGeometry(1, 24, 16);
    Object.entries(TOUCH_AREA_INFO).forEach(([area, info]) => {
      const parent = this.robot.links?.[info.link] ?? this.robot.getObjectByName(info.link);
      if (!parent) return;
      const color = info.force ? 0xffa34f : 0xff497f;
      const marker = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.34, depthWrite: false,
      }));
      marker.name = `touch_hotspot_${area}`;
      marker.position.set(...info.position);
      marker.scale.set(...info.scale);
      marker.renderOrder = 20;
      marker.userData.touchArea = area;
      marker.userData.baseColor = color;
      const outline = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.9, wireframe: true, depthWrite: false,
      }));
      marker.add(outline);
      parent.add(marker);
      this.touchHotspots.push(marker);
    });
  }

  hotspotAt(event) {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
      -((event.clientY - bounds.top) / bounds.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.intersectObjects(this.touchHotspots, false)[0]?.object ?? null;
  }

  installTouchInteraction() {
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointermove', (event) => {
      const marker = this.hotspotAt(event);
      canvas.style.cursor = marker ? 'pointer' : 'grab';
      $('touch-model-hint').textContent = marker
        ? `模型触摸点：${touchAreaLabel(marker.userData.touchArea)}${FORCE_TOUCH_AREAS.has(marker.userData.touchArea) ? ' · 支持力度' : ''}`
        : '旋转模型查看并按住彩色触摸点';
    });
    canvas.addEventListener('pointerdown', (event) => {
      const marker = this.hotspotAt(event);
      if (!marker) return;
      event.preventDefault();
      event.stopPropagation();
      this.controls.enabled = false;
      canvas.setPointerCapture?.(event.pointerId);
      startTouch(marker.userData.touchArea, null, event.pointerId);
    }, true);
    const release = () => { this.controls.enabled = true; stopTouch(); };
    canvas.addEventListener('pointerup', release, true);
    canvas.addEventListener('pointercancel', release, true);
  }

  setActiveTouch(area) {
    this.touchHotspots.forEach((marker) => {
      const active = marker.userData.touchArea === area;
      marker.material.opacity = active ? 0.82 : 0.34;
      marker.material.color.setHex(active ? 0xffffff : marker.userData.baseColor);
    });
  }

  setTargets(values) {
    if (Array.isArray(values) && values.length === 7) this.targets.set(values.map(Number));
  }

  setFaceTarget(observation, tracking) {
    this.faceTargetOverlay.observe(observation, tracking);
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
      this.robot.setJointValue(URDF_JOINTS[name], this.current[index]);
    });
    this.faceTargetOverlay.animate(now, dt);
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
    setFaceTarget() {},
    load() { return Promise.reject(error); },
  };
}

class EarTrackingChart {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d');
    this.axis = 'left_pitch';
    this.windowSeconds = 12;
    this.rawTargets = [];
    this.targets = [];
    this.setpoints = [];
    this.statuses = [];
    this.lastTargetSequence = 0;
    this.lastStatusSequence = 0;
    document.querySelectorAll('[data-ear-axis]').forEach((button) => {
      button.addEventListener('click', () => this.setAxis(button.dataset.earAxis));
    });
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement);
  }

  setAxis(axis) {
    if (!EAR_AXES[axis]) return;
    this.axis = axis;
    document.querySelectorAll('[data-ear-axis]').forEach((button) => {
      button.classList.toggle('active', button.dataset.earAxis === axis);
    });
    this.updateValues();
    this.draw();
  }

  update(state) {
    const feedback = state.ear_feedback ?? {};
    const command = state.physical_inputs?.ears_degree ?? {};
    const commandFresh = Boolean(state.channels?.ears?.fresh);
    if (feedback.error) {
      setStatus($('ear-feedback-status'), '反馈格式错误', 'bad');
    } else if (feedback.fresh && !commandFresh) {
      setStatus($('ear-feedback-status'), '反馈实时 · 命令超时', 'bad');
    } else if (feedback.fresh) {
      setStatus($('ear-feedback-status'), feedback.fault_latched ? '舵机故障锁定' : '实时反馈', feedback.fault_latched ? 'bad' : 'ok');
    } else {
      setStatus($('ear-feedback-status'), feedback.received ? '反馈已超时' : '等待舵机反馈', 'waiting');
    }
    this.updateValues(commandFresh ? command : {}, feedback.positions_degree ?? {});
    this.draw();
  }

  consume(batch) {
    const normalize = (record, field) => ({
      sequence: Number(record.sequence),
      timestamp: Number(record.steady_timestamp_ns) / 1e9,
      values: record[field] ?? {},
      segment: `${record.action ?? 'NONE'}:${record.phase ?? 'none'}`,
    });
    (batch.targets ?? []).forEach((record) => {
      if (Number(record.sequence) > this.lastTargetSequence) {
        this.rawTargets.push(normalize(record, 'raw_angles_degree'));
        this.targets.push(normalize(record, 'angles_degree'));
      }
    });
    (batch.statuses ?? []).forEach((record) => {
      if (Number(record.sequence) > this.lastStatusSequence) {
        this.setpoints.push(normalize(record, 'target_angles_degree'));
        this.statuses.push(normalize(record, 'angles_degree'));
      }
    });
    this.lastTargetSequence = Math.max(
      this.lastTargetSequence, Number(batch.latest_target_sequence) || 0,
    );
    this.lastStatusSequence = Math.max(
      this.lastStatusSequence, Number(batch.latest_status_sequence) || 0,
    );
    const latestTime = Math.max(
      this.targets.at(-1)?.timestamp ?? 0,
      this.rawTargets.at(-1)?.timestamp ?? 0,
      this.setpoints.at(-1)?.timestamp ?? 0,
      this.statuses.at(-1)?.timestamp ?? 0,
    );
    const cutoff = latestTime - this.windowSeconds - 1;
    [this.rawTargets, this.targets, this.setpoints, this.statuses].forEach((samples) => {
      while (samples.length > 1 && samples[0].timestamp < cutoff) samples.shift();
    });
    this.updateValues();
    this.draw();
  }

  updateValues(command = null, actual = null) {
    const commandValue = command
      ? Number(command[this.axis]) : Number(this.targets.at(-1)?.values[this.axis]);
    const actualValue = actual
      ? Number(actual[this.axis]) : Number(this.statuses.at(-1)?.values[this.axis]);
    const commandValid = Number.isFinite(commandValue);
    const actualValid = Number.isFinite(actualValue);
    $('ear-command-value').textContent = commandValid ? `${commandValue.toFixed(2)}°` : '—';
    $('ear-actual-value').textContent = actualValid ? `${actualValue.toFixed(2)}°` : '—';
    const error = commandValid && actualValid ? actualValue - commandValue : null;
    $('ear-error-value').textContent = error == null ? '—' : `${error >= 0 ? '+' : ''}${error.toFixed(2)}°`;
    $('ear-error-value').classList.toggle('tracking-bad', error != null && Math.abs(error) > 3);
    this.canvas.setAttribute('aria-label', `${EAR_AXES[this.axis]} Agent命令与舵机实际角度折线图`);
  }

  draw() {
    const host = this.canvas.parentElement;
    const width = Math.max(1, host.clientWidth);
    const height = Math.max(1, host.clientHeight);
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(width * ratio)
        || this.canvas.height !== Math.round(height * ratio)) {
      this.canvas.width = Math.round(width * ratio);
      this.canvas.height = Math.round(height * ratio);
    }
    const context = this.context;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const plot = { left: 43, right: width - 12, top: 13, bottom: height - 26 };
    const values = [...this.rawTargets, ...this.targets, ...this.setpoints, ...this.statuses]
      .map((sample) => Number(sample.values[this.axis])).filter(Number.isFinite);
    let minimum = values.length ? Math.min(...values) : -10;
    let maximum = values.length ? Math.max(...values) : 10;
    const padding = Math.max(3, (maximum - minimum) * 0.18);
    minimum = Math.floor((minimum - padding) / 5) * 5;
    maximum = Math.ceil((maximum + padding) / 5) * 5;
    if (maximum <= minimum) maximum = minimum + 10;
    const latestTime = Math.max(
      this.targets.at(-1)?.timestamp ?? 0,
      this.rawTargets.at(-1)?.timestamp ?? 0,
      this.setpoints.at(-1)?.timestamp ?? 0,
      this.statuses.at(-1)?.timestamp ?? 0,
    ) || performance.now() / 1000;
    const startTime = latestTime - this.windowSeconds;
    const x = (timestamp) => plot.left + (timestamp - startTime) / this.windowSeconds * (plot.right - plot.left);
    const y = (value) => plot.bottom - (value - minimum) / (maximum - minimum) * (plot.bottom - plot.top);

    context.font = '8px ui-monospace, monospace';
    context.textAlign = 'right';
    context.textBaseline = 'middle';
    for (let index = 0; index <= 4; index += 1) {
      const value = minimum + (maximum - minimum) * index / 4;
      const row = y(value);
      context.strokeStyle = index === 0 ? '#29414a' : '#172b32';
      context.lineWidth = 1;
      context.setLineDash([]);
      context.beginPath();
      context.moveTo(plot.left, row);
      context.lineTo(plot.right, row);
      context.stroke();
      context.fillStyle = '#6f8790';
      context.fillText(`${value.toFixed(0)}°`, plot.left - 6, row);
    }
    context.textBaseline = 'top';
    [-this.windowSeconds, -this.windowSeconds / 2, 0].forEach((offset, index) => {
      const column = x(latestTime + offset);
      context.strokeStyle = '#13262d';
      context.beginPath();
      context.moveTo(column, plot.top);
      context.lineTo(column, plot.bottom);
      context.stroke();
      context.fillStyle = '#607780';
      context.textAlign = index === 0 ? 'left' : index === 2 ? 'right' : 'center';
      context.fillText(offset === 0 ? '现在' : `${offset}秒`, column, plot.bottom + 8);
    });

    const extremaPreserving = (samples, maximumPoints) => {
      if (samples.length <= maximumPoints) return samples;
      const bucketSize = Math.ceil(samples.length / Math.max(1, maximumPoints / 2));
      const reduced = [];
      for (let offset = 0; offset < samples.length; offset += bucketSize) {
        const bucket = samples.slice(offset, offset + bucketSize);
        const finite = bucket.filter((sample) => Number.isFinite(Number(sample.values[this.axis])));
        if (!finite.length) continue;
        const minimumPoint = finite.reduce((a, b) => Number(a.values[this.axis]) <= Number(b.values[this.axis]) ? a : b);
        const maximumPoint = finite.reduce((a, b) => Number(a.values[this.axis]) >= Number(b.values[this.axis]) ? a : b);
        reduced.push(...(minimumPoint.timestamp <= maximumPoint.timestamp
          ? [minimumPoint, maximumPoint] : [maximumPoint, minimumPoint]));
      }
      return reduced;
    };
    const drawSeries = (samples, color, dash = []) => {
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.lineJoin = 'round';
      context.lineCap = 'round';
      context.setLineDash(dash);
      context.beginPath();
      let started = false;
      let previousSegment = null;
      extremaPreserving(samples, Math.max(100, Math.floor(width * 2))).forEach((sample) => {
        const value = Number(sample.values[this.axis]);
        if (!Number.isFinite(value) || sample.timestamp < startTime) return;
        const column = x(sample.timestamp);
        const row = y(value);
        if (!started || sample.segment !== previousSegment) {
          context.moveTo(column, row); started = true;
        }
        else context.lineTo(column, row);
        previousSegment = sample.segment;
      });
      if (started) context.stroke();
    };
    drawSeries(this.rawTargets, '#7f8b90', [2, 4]);
    drawSeries(this.targets, '#62d9ef');
    drawSeries(this.setpoints, '#70d68b');
    drawSeries(this.statuses, '#ffc86a', [6, 4]);
    context.setLineDash([]);
    if (!values.length) {
      context.fillStyle = '#6f8790';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.font = '10px system-ui, sans-serif';
      context.fillText('等待 /ear_servo/status 实际位置', (plot.left + plot.right) / 2, (plot.top + plot.bottom) / 2);
    }
  }
}

const earTrackingChart = new EarTrackingChart($('ear-tracking-chart'));
let expressionRenderError = null;
expressionDisplay = new ExpressionDisplay({
  image: $('expression-image'),
  lottieContainer: $('expression-lottie'),
  faceProvider: () => viewer.face,
  onError: (error) => { expressionRenderError = error.message; },
  onReady: () => { expressionRenderError = null; },
});
const jointStrip = $('joint-strip');
LABELS.forEach((label, index) => {
  const item = document.createElement('div');
  item.innerHTML = `<span>${label}</span><strong id="joint-${index}">0.0°</strong>`;
  jointStrip.append(item);
});

let stopped = false;
let lastAudio = -1;
let browserAudioEnabled = false;
let visionReconnectTimer = null;
let visionReconnectDelayMs = 500;
let visionDirectStreamUrl = null;
let visionDirectFailed = false;
let visionDirectRetryAt = 0;
let visionStreamMode = 'proxy';
let activeTouchArea = null;
let activeTouchForce = 0;
let touchHeartbeatTimer = null;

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

function identityPresentation(identity = {}) {
  const status = shown(identity.status, "unknown");
  const recognized = status === "recognized";
  const stale = Boolean(identity.stale);
  const statusLabel = stale ? "身份结果已过期" : (IDENTITY_STATUS_LABELS[status] ?? status);
  const label = recognized ? shown(identity.display_label, "已识别用户") : statusLabel;
  const friendliness = identity.friendliness ?? {};
  const familiarity = identity.familiarity ?? {};
  return {
    status,
    statusLabel,
    label,
    recognized,
    stale,
    friendliness: fixed(friendliness.score, 2) + " · " + shown(friendliness.tier),
    familiarity: fixed(familiarity.coefficient, 2) + " · " + shown(familiarity.tier),
    enrollment: ENROLLMENT_LABELS[identity.enrollment] ?? shown(identity.enrollment),
    revision: identity.profile_revision == null ? "—" : "r" + identity.profile_revision,
  };
}

function renderIdentity(identity) {
  const view = identityPresentation(identity);
  const kind = view.stale ? "bad" : view.recognized ? "ok" : "waiting";
  setStatus($("identity-status"), view.statusLabel, kind);
  $("identity-label").textContent = view.label;
  $("identity-friendliness").textContent = view.friendliness;
  $("identity-familiarity").textContent = view.familiarity;
  $("identity-enrollment").textContent = view.enrollment;
  $("identity-revision").textContent = view.revision;
  if (view.status === "disabled") {
    $("identity-note").textContent = "身份库当前未启用；决策按中立友好度 3.0 运行。";
  } else if (view.recognized) {
    $("identity-note").textContent = view.label + " 已匹配；仅展示脱敏标签和关系分数。";
  } else if (view.stale) {
    $("identity-note").textContent = "最近身份结果已过期；决策暂时按中立用户处理。";
  } else {
    $("identity-note").textContent = "尚未匹配已知档案；不会在界面暴露人脸特征或内部用户 ID。";
  }
}

function renderVision(perception, transport) {
  updateVisionStreamSource(transport?.upstream);
  const line = perception?.lines?.B;
  const data = lineData(perception, 'B');
  const meta = data.meta ?? {};
  const streamFresh = Boolean(transport?.fresh);
  const streamSource = transport?.source === 'mjpeg_stream'
    ? 'Orin MJPEG 实时流'
    : transport?.source === 'jpeg_frame' ? 'Orin 单帧回退' : '等待 Orin 视频';
  const kind = streamFresh ? 'ok' : transport?.error ? 'bad' : 'waiting';
  setStatus($('vision-status'), streamSource, kind);
  const age = Number.isFinite(Number(transport?.age_seconds))
    ? `${Number(transport.age_seconds).toFixed(2)}s`
    : '—';
  const deliveryMode = visionStreamMode === 'direct' ? '浏览器直连 Orin' : 'Pi 代理回退';
  $('vision-transport').textContent = `上源：${shown(transport?.upstream, '192.168.50.1:8878')} · ${streamSource} · ${deliveryMode} · 帧龄 ${age}`;
  $('vision-person').textContent = yesNo(data.person_present);
  $('vision-primary').textContent = yesNo(data.primary_user_detected);
  $('vision-eye').textContent = yesNo(data.eye_contact);
  $('vision-gesture').textContent = shown(data.gesture);
  $('vision-distance').textContent = shown(data.distance_level);
  $('vision-confidence').textContent = fixed(data.confidence, 3);
  renderIdentity(data.identity);
  if (streamFresh) {
    $('vision-placeholder').hidden = true;
    $('vision-image').classList.add('visible');
  } else {
    $('vision-placeholder').hidden = false;
    $('vision-placeholder').textContent = transport?.error
      ? 'Orin 视觉 API 不可用，正在重试 MJPEG 和单帧 JPEG'
      : '正在连接 Orin 视觉推理流…';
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

function renderTouch(simulationTouch, perception) {
  const dLine = perception?.lines?.D;
  const physical = lineData(perception, 'D');
  const touch = physical.touch_state ?? {};
  const meta = physical.meta ?? {};
  const active = Boolean(simulationTouch?.active);
  viewer.setActiveTouch?.(active ? simulationTouch.area : 'none');
  $('touch-active').textContent = active ? `正在抚摸${touchAreaLabel(simulationTouch.area)}` : '未触摸';
  $('touch-duration').textContent = `${simulationTouch?.duration_ms ?? 0} ms`;
  $('touch-agent-force').textContent = fixed(touch.force, 2);
  $('touch-imu').textContent = (simulationTouch?.imu ?? [0, 0, 0, 0, 0, 0]).join(' ');
  $('touch-agent-area').textContent = touch.touch_detected ? touchAreaLabel(touch.touch_area) : '无';
  document.querySelectorAll('.touch-button').forEach((button) => {
    button.classList.toggle('active', active && button.dataset.touchArea === simulationTouch.area);
  });
  if (touch.touch_detected && dLine?.available) {
    setStatus($('touch-status'), `Agent 已识别${touchAreaLabel(touch.touch_area)}`, 'ok');
  } else if (active && !dLine?.available) {
    setStatus($('touch-status'), `等待 Agent D 线 · ${shown(meta.status)}`, 'bad');
  } else {
    setStatus($('touch-status'), dLine?.available ? '已连接 · 未抚摸' : '未抚摸', dLine?.available ? 'ok' : 'waiting');
  }
}

function setEvidence(id, label, value, active) {
  const element = $(id);
  element.textContent = `${label} ${value}`;
  element.classList.toggle('active', Boolean(active));
}

function humanizeMReason(reason) {
  const raw = shown(reason);
  if (M_REASON_LABELS[raw]) return M_REASON_LABELS[raw];
  if (raw.startsWith("touch_detected(")) return "检测到触摸：" + raw.slice(15, -1);
  if (raw.startsWith("physical_state=")) return "物理状态：" + raw.split("=", 2)[1];
  if (raw.startsWith("keyword=")) return "检测到关键词：" + raw.split("=", 2)[1];
  if (raw.startsWith("semantic_intent=")) return "语义意图：" + raw.split("=", 2)[1];
  if (raw.startsWith("hand_gesture=")) return "检测到手势：" + raw.split("=", 2)[1];
  if (raw.startsWith("speech_detected")) return "检测到面向机器人的语音";
  if (raw.startsWith("cover_camera")) return "摄像头被持续遮挡";
  return raw;
}

function humanizeStimulus(value) {
  const raw = shown(value);
  const direct = {
    touch: "触摸",
    loud_noise: "巨响",
    keyword: "关键词",
    shaking_intense: "剧烈晃动",
  };
  if (direct[raw]) return direct[raw];
  if (raw.startsWith("gesture:")) return "手势：" + raw.slice(8);
  if (raw.startsWith("intent:")) return "语义意图：" + raw.slice(7);
  if (raw.startsWith("emotion:face:")) return "面部情绪：" + raw.slice(13);
  if (raw.startsWith("emotion:speech:")) return "语音情绪：" + raw.slice(15);
  if (raw.startsWith("physical_edge:")) return "物理状态：" + raw.slice(14);
  return raw;
}

function setReasonText(id, values) {
  const items = Array.isArray(values) ? values.filter(Boolean) : [];
  const text = items.length ? items.join("；") : "无";
  const element = $(id);
  element.textContent = text;
  element.title = text;
}

function renderStimuli(values) {
  const container = $("decision-stimuli");
  container.replaceChildren();
  container.removeAttribute("aria-label");
  const items = Array.isArray(values) ? values.filter(Boolean) : [];
  if (!items.length) {
    const empty = document.createElement("em");
    empty.textContent = "本帧无新增刺激";
    container.append(empty);
    return;
  }
  container.setAttribute("aria-label", items.map(humanizeStimulus).join("、"));
  items.forEach((value) => {
    const chip = document.createElement("span");
    chip.textContent = humanizeStimulus(value);
    chip.title = value;
    chip.setAttribute("role", "listitem");
    container.append(chip);
  });
}

function renderDecision(decision, perception) {
  const bLine = perception?.lines?.B;
  const cLine = perception?.lines?.C;
  const dLine = perception?.lines?.D;
  const vision = lineData(perception, 'B');
  const audio = lineData(perception, 'C');
  const speech = audio.state ?? {};
  const touch = lineData(perception, 'D').touch_state ?? {};
  const actionCode = shown(decision?.action_code);
  const actionName = shown(decision?.action_name, '未产生决策');
  const speaking = Boolean(speech.speech_detected);
  const transcript = shown(speech.asr_text, speaking ? '正在收集语音…' : '尚无语音证据');
  const intent = shown(speech.semantic_intent, 'none');
  const hasIntent = intent !== 'none' && intent !== '—';
  const hasSpeechEvidence = speaking || Boolean(speech.asr_text);
  const identity = { ...(vision.identity ?? {}), ...(decision?.identity ?? {}) };
  const identityView = identityPresentation(identity);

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
  setEvidence('evidence-touch', 'D 触摸', touch.touch_detected ? touchAreaLabel(touch.touch_area) : '否', touch.touch_detected);
  setEvidence("evidence-identity", "身份", identityView.label, identityView.recognized && !identityView.stale);
  $('decision-audio-pulse').classList.toggle('active', speaking);
  const rms = Math.max(0, Number(speech.rms) || 0);
  $('decision-audio-level').style.width = `${Math.min(100, Math.sqrt(rms / 4000) * 100).toFixed(1)}%`;

  $('decision-flow-b').textContent = bLine?.available ? `${vision.person_present ? '有人' : '无人'} / ${vision.eye_contact ? '对视' : '未对视'}` : '不可用';
  $('decision-flow-c').textContent = cLine?.available ? speaking ? '语音活动' : hasSpeechEvidence ? '文本就绪' : '静音' : '不可用';
  $('decision-flow-d').textContent = dLine?.available ? touch.touch_detected ? `抚摸${touchAreaLabel(touch.touch_area)}` : '静止' : '不可用';
  $('decision-flow-rule').textContent = shown(decision?.channel);
  $('decision-flow-output').textContent = actionCode;

  $("decision-engine-name").textContent = shown(decision?.decision_engine);
  $("decision-m-reason").textContent = humanizeMReason(decision?.m_reason);
  const friendlinessValue = decision?.friendliness_score_used;
  const friendlinessUsed = friendlinessValue == null ? Number.NaN : Number(friendlinessValue);
  $("decision-identity-modulation").textContent = Number.isFinite(friendlinessUsed)
    ? identityView.label + " · 友好度 " + friendlinessUsed.toFixed(2)
    : identityView.statusLabel + " · 按中立 3.00";
  $("decision-candidate").textContent = shown(decision?.candidate_action, "无");
  const summaryReasons = Array.isArray(decision?.eui_reasons) ? decision.eui_reasons.filter(Boolean) : [];
  $("decision-reason-summary").textContent = summaryReasons.length
    ? summaryReasons.slice(0, 4).join("；")
    : "当前没有持续影响 E/U/I 的原因";
  $("decision-reason-summary").title = summaryReasons.join("；");
  const byDimension = decision?.eui_reasons_by_dimension ?? {};
  ["E", "U", "I"].forEach((dimension) => {
    const reason = byDimension[dimension] ?? {};
    setReasonText("decision-" + dimension.toLowerCase() + "-ambient", reason.ambient);
    setReasonText("decision-" + dimension.toLowerCase() + "-impulse", reason.impulse);
  });
  renderStimuli(decision?.fired_stimuli);

  const events = Object.entries(decision?.events ?? {}).filter(([, active]) => active).map(([name]) => name);
  $('decision-detail').textContent = `通道 ${shown(decision?.channel)} · 触摸 ${touchAreaLabel(decision?.touch_area ?? 'none')} · 片段 ${shown(decision?.motion_variant, '无')} · 事件 ${events.length ? events.join('、') : '无'} · 输入${decision?.input_stale ? '已过期' : '有效'}`;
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
  expressionDisplay.show(expression);
  const frameDetail = expression.type === 'lottie'
    ? ` · 绝对帧 ${shown(expression.frame)}/${Math.max(
      Number(expression.in_point) || 0,
      (Number(expression.out_point) || 1) - 1,
    )}`
    : '';
  $('expression-name').textContent = expressionRenderError
    ? `渲染失败：${expressionRenderError}`
    : expression.active ? `${expression.name}${frameDetail}` : '无表情输出';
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
  const output = agent.output ?? {};
  const visionLine = agent.perception?.lines?.B;
  viewer.setFaceTarget(
    visionLine?.available && !visionLine?.stale
      ? visionLine.data?.face_target_screen
      : null,
    output.face_tracking,
  );
  renderVision(agent.perception, state.vision_proxy);
  renderSpeech(agent.perception);
  renderTouch(state.touch_input, agent.perception);
  renderDecision(agent.decision, agent.perception);
  renderChannels(state.channels);
  earTrackingChart.update(state);
  renderMedia(state);
  const targetSource = state.target_source === 'agent_api_fallback' ? 'Agent API兜底' : 'ROS2';
  const environmentMotion = output.environment_motion;
  const variation = environmentMotion?.active
    ? ` · 环境变体 ${environmentMotion.mirrored ? '镜像' : '原向'} ×${Number(environmentMotion.yaw_scale ?? 1).toFixed(2)} #${shown(environmentMotion.instance_id)}`
    : '';
  $('active-motion').textContent = `动作：${shown(output.active_action)} · ${shown(output.phase)} · 帧 ${shown(output.frame)}${variation} · 目标 ${targetSource}`;
  const essential = ['body', 'ears', 'display', 'speaker'];
  const fresh = essential.some((name) => state.channels?.[name]?.fresh);
  setStatus($('connection-status'), fresh ? 'ROS2 输出实时' : agent.error ? '等待 Agent' : '等待 ROS2 输出', fresh ? 'ok' : 'waiting');
}

async function sendTouch(active, area = 'none', force = 0, keepalive = false) {
  try {
    const response = await fetch('/api/touch-input', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active, area, force }),
      cache: 'no-store',
      keepalive,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
  } catch (error) {
    if (!stopped) setStatus($('touch-status'), `触摸发送失败：${error.message}`, 'bad');
  }
}

function stopTouch() {
  if (activeTouchArea === null) return;
  activeTouchArea = null;
  activeTouchForce = 0;
  clearInterval(touchHeartbeatTimer);
  touchHeartbeatTimer = null;
  document.querySelectorAll('.touch-button').forEach((button) => button.classList.remove('active'));
  void sendTouch(false);
}

function startTouch(area, button, pointerId) {
  if (activeTouchArea && activeTouchArea !== area) stopTouch();
  activeTouchArea = area;
  activeTouchForce = FORCE_TOUCH_AREAS.has(area) ? Number($('touch-force').value) : 0;
  button?.classList.add('active');
  if (pointerId != null) button?.setPointerCapture?.(pointerId);
  void sendTouch(true, area, activeTouchForce);
  clearInterval(touchHeartbeatTimer);
  touchHeartbeatTimer = setInterval(() => {
    if (activeTouchArea) void sendTouch(true, activeTouchArea, activeTouchForce);
  }, 100);
}

document.querySelectorAll('.touch-button').forEach((button) => {
  button.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    startTouch(button.dataset.touchArea, button, event.pointerId);
  });
  button.addEventListener('pointerup', stopTouch);
  button.addEventListener('pointercancel', stopTouch);
  button.addEventListener('lostpointercapture', stopTouch);
  button.addEventListener('contextmenu', (event) => event.preventDefault());
});

window.addEventListener('pointerup', stopTouch);
window.addEventListener('blur', stopTouch);
document.addEventListener('visibilitychange', () => { if (document.hidden) stopTouch(); });
window.addEventListener('pagehide', () => {
  clearInterval(touchHeartbeatTimer);
  const payload = new Blob([JSON.stringify({ active: false, area: 'none', force: 0 })], { type: 'application/json' });
  navigator.sendBeacon?.('/api/touch-input', payload);
});

$('touch-force').addEventListener('input', () => {
  $('touch-force-value').textContent = Number($('touch-force').value).toFixed(2);
  if (activeTouchArea && FORCE_TOUCH_AREAS.has(activeTouchArea)) {
    activeTouchForce = Number($('touch-force').value);
    void sendTouch(true, activeTouchArea, activeTouchForce);
  }
});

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
    await new Promise((resolve) => setTimeout(
      resolve,
      Math.max(0, STATE_POLL_INTERVAL_MS - (performance.now() - began)),
    ));
  }
}

async function pollEarHistory() {
  while (!stopped) {
    const began = performance.now();
    try {
      const query = new URLSearchParams({
        since_target_sequence: String(earTrackingChart.lastTargetSequence),
        since_status_sequence: String(earTrackingChart.lastStatusSequence),
      });
      const response = await fetch(`/api/ear-history?${query}`, { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      earTrackingChart.consume(await response.json());
    } catch { /* /api/state still drives connection health and latest values */ }
    await new Promise((resolve) => setTimeout(
      resolve,
      Math.max(0, EAR_HISTORY_POLL_INTERVAL_MS - (performance.now() - began)),
    ));
  }
}

function directVisionUrl(upstream) {
  if (!upstream) return null;
  try {
    const url = new URL('/api/v1/vision-stream', upstream);
    if (!['http:', 'https:'].includes(url.protocol)) return null;
    if (window.location.protocol === 'https:' && url.protocol !== 'https:') return null;
    url.username = '';
    url.password = '';
    return url.toString();
  } catch {
    return null;
  }
}

function updateVisionStreamSource(upstream) {
  const directUrl = directVisionUrl(upstream);
  if (directUrl !== visionDirectStreamUrl) {
    visionDirectStreamUrl = directUrl;
    visionDirectFailed = false;
    visionDirectRetryAt = 0;
    if (directUrl) connectVisionStream();
    return;
  }
  if (directUrl && visionDirectFailed && Date.now() >= visionDirectRetryAt) {
    visionDirectFailed = false;
    connectVisionStream();
  }
}

function connectVisionStream() {
  if (stopped) return;
  const image = $('vision-image');
  const useDirect = Boolean(visionDirectStreamUrl && !visionDirectFailed);
  visionStreamMode = useDirect ? 'direct' : 'proxy';
  const target = useDirect
    ? new URL(visionDirectStreamUrl)
    : new URL('/api/vision-stream', window.location.href);
  target.searchParams.set('t', String(Date.now()));
  image.dataset.streamMode = visionStreamMode;
  image.src = target.toString();
  image.classList.add('visible');
}

$('vision-image').addEventListener('load', () => {
  visionReconnectDelayMs = 500;
  $('vision-placeholder').hidden = true;
});

$('vision-image').addEventListener('error', () => {
  if (stopped) return;
  const directFailed = visionStreamMode === 'direct';
  if (directFailed) {
    visionDirectFailed = true;
    visionDirectRetryAt = Date.now() + VISION_DIRECT_RETRY_MS;
  }
  $('vision-image').classList.remove('visible');
  $('vision-placeholder').hidden = false;
  $('vision-placeholder').textContent = directFailed
    ? 'Orin 直连不可用，正在切换 Pi 代理视频流'
    : 'B 线标注画面尚未就绪，正在重新连接视频流';
  clearTimeout(visionReconnectTimer);
  const retryDelay = directFailed ? 0 : visionReconnectDelayMs;
  visionReconnectTimer = setTimeout(connectVisionStream, retryDelay);
  if (!directFailed) visionReconnectDelayMs = Math.min(4000, visionReconnectDelayMs * 2);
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
  stopTouch();
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch { /* server may close first */ }
  stopped = true;
  $('stopped-overlay').hidden = false;
});

viewer.load().catch((error) => { $('model-status').textContent = `模型加载失败：${error.message}`; });
pollState();
pollEarHistory();
connectVisionStream();
