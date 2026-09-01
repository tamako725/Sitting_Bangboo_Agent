import { ExpressionDisplay } from './expression-display.js';
import { ActionSelectionDraft } from './action-selection.js';
import './styles.css';

const JOINTS = ['pitch_link', 'roll_link', 'yaw_link', 'leftear_pitch_link', 'leftear_roll_link', 'rightear_pitch_link', 'rightear_roll_link'];
const LABELS = ['头俯仰', '头横滚', '头偏航', '左耳俯仰', '左耳横滚', '右耳俯仰', '右耳横滚'];
const TOUCH_AREA_INFO = {
  cheek_left: { label: '左侧脸' },
  cheek_right: { label: '右侧脸' },
  head_top: { label: '头顶' },
  head_back_left: { label: '左后脑勺' },
  head_back_right: { label: '右后脑勺' },
  belly: { label: '肚子', force: true },
  butt_left: { label: '左屁股' },
  butt_right: { label: '右屁股' },
  hand_left: { label: '左手' },
  hand_right: { label: '右手' },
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
const EAR_AXES = {
  left_roll: '左耳横滚',
  left_pitch: '左耳俯仰',
  right_roll: '右耳横滚',
  right_pitch: '右耳俯仰',
};
const WORKSPACE_MECHANISMS = {
  'Left arm': '左臂', 'Right arm': '右臂',
  'Left ear': '左耳', 'Right ear': '右耳', neck: '脖子',
};
const WORKSPACE_AXES = { roll: '横滚', pitch: '俯仰', yaw: '偏航', z: '升降' };
let expressionDisplay = null;

function workspaceValue(value, unit) {
  return unit === 'm'
    ? `${(Number(value) * 1000).toFixed(1)} mm`
    : `${(Number(value) * 180 / Math.PI).toFixed(1)}°`;
}

function renderIsaacWorkspace(controller) {
  const workspace = controller.workspace ?? {};
  const clipping = controller.clipping ?? {};
  const ranges = Array.isArray(workspace.ranges) ? workspace.ranges : [];
  const grouped = new Map();
  ranges.forEach((item) => {
    if (!grouped.has(item.mechanism)) grouped.set(item.mechanism, []);
    grouped.get(item.mechanism).push(
      `${WORKSPACE_AXES[item.axis] ?? item.axis} ${workspaceValue(item.minimum, item.unit)} ~ ${workspaceValue(item.maximum, item.unit)}`,
    );
  });
  const rangeRoot = $('workspace-ranges');
  rangeRoot.replaceChildren(...[...grouped].map(([mechanism, items]) => {
    const row = document.createElement('div');
    row.className = 'workspace-range-row';
    const label = document.createElement('strong');
    label.textContent = WORKSPACE_MECHANISMS[mechanism] ?? mechanism;
    const value = document.createElement('span');
    value.textContent = items.join(' · ');
    row.append(label, value);
    return row;
  }));
  if (!ranges.length) rangeRoot.textContent = '等待 Isaac 工作空间数据';

  const events = Array.isArray(clipping.events) ? clipping.events : [];
  const alert = $('workspace-clip-alert');
  if (!clipping.active || !events.length) {
    alert.textContent = '动画未发生工作空间裁切';
    alert.className = 'workspace-clip-alert ok';
    return;
  }
  const context = [clipping.action, clipping.phase, clipping.frame == null ? null : `#${clipping.frame}`]
    .filter(Boolean).join(' / ');
  const changes = events.map((event) => (
    `${WORKSPACE_MECHANISMS[event.mechanism] ?? event.mechanism}${WORKSPACE_AXES[event.axis] ?? event.axis} `
    + `${workspaceValue(event.requested, event.unit)} → ${workspaceValue(event.applied, event.unit)}`
  )).join('；');
  alert.textContent = `已裁切${context ? ` ${context}：` : '：'}${changes}`;
  alert.className = 'workspace-clip-alert bad';
}

function renderIsaacStatus(robotState) {
  const controller = robotState?.controller ?? {};
  renderIsaacWorkspace(controller);
  const neutral = Boolean(robotState?.task_command?.neutral_override);
  const closureMillimeters = Number(controller.closure_m) * 1000;
  const rssFaceTiltDegrees = Number(controller.rss_platform_face_tilt_deg);
  const yawFaceTiltDegrees = Number(controller.yaw_face_tilt_deg);
  if (controller.error) {
    $('model-status').textContent = `Isaac IK 拒绝：${controller.error}`;
    return;
  }
  if (robotState?.fresh) {
    const closure = Number.isFinite(closureMillimeters)
      ? ` · 闭链 ${closureMillimeters.toFixed(4)} mm`
      : '';
    const yawFaceTilt = Number.isFinite(yawFaceTiltDegrees)
      ? ` · Yaw面倾角 ${yawFaceTiltDegrees.toFixed(3)}°`
      : '';
    const rssFaceTilt = Number.isFinite(rssFaceTiltDegrees)
      ? ` · RSS面倾角 ${rssFaceTiltDegrees.toFixed(3)}°`
      : '';
    const mode = neutral ? '机构归零保持' : '高频轨迹';
    $('model-status').textContent = `Isaac Sim Viewer 实时 · ${mode}${closure}${rssFaceTilt}${yawFaceTilt}`;
    return;
  }
  $('model-status').textContent = '等待 Isaac Sim Viewer 状态';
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
  faceProvider: () => null,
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
let activeTouchArea = null;
let activeTouchForce = 0;
let touchHeartbeatTimer = null;
let actionCatalogLoaded = false;
let actionRequestInFlight = false;
let neutralRequestInFlight = false;
let pendingActionCommand = null;
const actionSelectionDraft = new ActionSelectionDraft();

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

function setActionControlStatus(text, kind = 'waiting') {
  const element = $('action-control-status');
  element.textContent = text;
  element.className = kind;
}

function updateActionControlDisabled() {
  const busy = actionRequestInFlight || neutralRequestInFlight || pendingActionCommand !== null;
  $('action-select').disabled = busy || !actionCatalogLoaded;
  $('play-selected-action').disabled = busy || !actionCatalogLoaded;
  $('hold-neutral').disabled = busy;
  $('restore-automatic').disabled = busy;
}

async function loadActions() {
  try {
    const response = await fetch('/api/actions', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    const actions = Object.entries(payload.actions ?? {})
      .filter(([, details]) => details?.playable)
      .sort(([left], [right]) => left.localeCompare(right));
    if (!actions.length) throw new Error('没有可播放动作');
    const select = $('action-select');
    select.replaceChildren();
    for (const [code, details] of actions) {
      const option = document.createElement('option');
      option.value = code;
      option.textContent = details.name ? `${code} · ${details.name}` : code;
      select.append(option);
    }
    actionCatalogLoaded = true;
    setActionControlStatus(`已加载 ${actions.length} 个动作 · 自动模式`, 'ok');
  } catch (error) {
    actionCatalogLoaded = false;
    setActionControlStatus(`动作库读取失败：${error.message}`, 'bad');
  }
  updateActionControlDisabled();
}

async function sendActionOverride(actionCode) {
  actionRequestInFlight = true;
  if (actionCode == null) actionSelectionDraft.clear();
  else actionSelectionDraft.choose(actionCode);
  pendingActionCommand = {
    mode: actionCode == null ? 'automatic' : 'manual',
    actionCode,
    expiresAt: performance.now() + 4000,
  };
  updateActionControlDisabled();
  setActionControlStatus(
    actionCode == null ? '正在恢复自动决策…' : `正在切换到 ${actionCode}…`,
    'waiting',
  );
  try {
    const response = await fetch('/api/action-override', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action_code: actionCode }),
      cache: 'no-store',
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error ?? `HTTP ${response.status}`);
  } catch (error) {
    pendingActionCommand = null;
    actionSelectionDraft.clear();
    setActionControlStatus(`动作切换失败：${error.message}`, 'bad');
  } finally {
    actionRequestInFlight = false;
    updateActionControlDisabled();
  }
}

$('action-select').addEventListener('change', () => {
  const actionCode = $('action-select').value;
  if (!actionCode) return;
  actionSelectionDraft.choose(actionCode);
  setActionControlStatus(`已选择 ${actionCode} · 点击播放/重播以切换`, 'waiting');
});

async function sendNeutralOverride(active) {
  neutralRequestInFlight = true;
  updateActionControlDisabled();
  setActionControlStatus(active ? '正在将机构移动到校准零位…' : '正在释放机构归零…', 'waiting');
  try {
    const response = await fetch('/api/isaac-neutral', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active }),
      cache: 'no-store',
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error ?? `HTTP ${response.status}`);
    return true;
  } catch (error) {
    setActionControlStatus(`机构归零失败：${error.message}`, 'bad');
    return false;
  } finally {
    neutralRequestInFlight = false;
    updateActionControlDisabled();
  }
}

$('play-selected-action').addEventListener('click', async () => {
  const actionCode = $('action-select').value;
  if (actionCode && await sendNeutralOverride(false)) void sendActionOverride(actionCode);
});

$('hold-neutral').addEventListener('click', () => {
  void sendNeutralOverride(true);
});

$('restore-automatic').addEventListener('click', async () => {
  if (await sendNeutralOverride(false)) void sendActionOverride(null);
});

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
  renderIdentity(data.identity);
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

function renderTouch(simulationTouch, perception) {
  const dLine = perception?.lines?.D;
  const physical = lineData(perception, 'D');
  const touch = physical.touch_state ?? {};
  const meta = physical.meta ?? {};
  const active = Boolean(simulationTouch?.active);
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

function renderActionControl(output, robotState) {
  const neutral = Boolean(robotState?.task_command?.neutral_override);
  const manual = output.control_mode === 'manual' && Boolean(output.manual_action);
  if (pendingActionCommand) {
    const applied = pendingActionCommand.mode === 'manual'
      ? manual && output.manual_action === pendingActionCommand.actionCode
      : !manual;
    if (applied) {
      pendingActionCommand = null;
      actionSelectionDraft.clear();
      updateActionControlDisabled();
    }
    else if (performance.now() < pendingActionCommand.expiresAt) return;
    else {
      pendingActionCommand = null;
      actionSelectionDraft.clear();
      updateActionControlDisabled();
    }
  }
  if (manual && actionCatalogLoaded) {
    const displayedAction = actionSelectionDraft.displayedValue(output.manual_action);
    const option = [...$('action-select').options]
      .find((candidate) => candidate.value === displayedAction);
    if (option) $('action-select').value = displayedAction;
  }
  if (neutral) {
    setActionControlStatus('机构归零 · RSS 平台保持水平', 'ok');
  } else if (manual) {
    setActionControlStatus(`手动模式 · ${output.manual_action} · 再次播放可重播`, 'ok');
  } else if (actionCatalogLoaded) {
    setActionControlStatus('自动模式 · 跟随 Agent 决策', 'waiting');
  }
}

function render(state) {
  renderIsaacStatus(state.robot_state);
  (state.targets ?? []).forEach((value, index) => { const el = $(`joint-${index}`); if (el) el.textContent = `${(value * 180 / Math.PI).toFixed(1)}°`; });
  const agent = state.agent ?? {};
  const output = agent.output ?? {};
  renderActionControl(output, state.robot_state);
  renderVision(agent.perception);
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
  const controlMode = output.control_mode === 'manual' ? ' · 手动覆盖' : '';
  $('active-motion').textContent = `动作：${shown(output.active_action)} · ${shown(output.phase)} · 帧 ${shown(output.frame)}${variation}${controlMode} · 目标 ${targetSource}`;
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
      Math.max(0, 50 - (performance.now() - began)),
    ));
  }
}

function connectVisionStream() {
  if (stopped) return;
  const image = $('vision-image');
  image.src = `/api/vision-stream?t=${Date.now()}`;
  image.classList.add('visible');
}

$('vision-image').addEventListener('load', () => {
  visionReconnectDelayMs = 500;
  $('vision-placeholder').hidden = true;
});

$('vision-image').addEventListener('error', () => {
  if (stopped) return;
  $('vision-image').classList.remove('visible');
  $('vision-placeholder').hidden = false;
  $('vision-placeholder').textContent = 'B 线标注画面尚未就绪，正在重新连接视频流';
  clearTimeout(visionReconnectTimer);
  visionReconnectTimer = setTimeout(connectVisionStream, visionReconnectDelayMs);
  visionReconnectDelayMs = Math.min(4000, visionReconnectDelayMs * 2);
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

pollState();
pollEarHistory();
connectVisionStream();
void loadActions();
