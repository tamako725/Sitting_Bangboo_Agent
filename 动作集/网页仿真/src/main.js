import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import { convertBvhToMotion, createReferencePose, JOINT_NAMES, parseBvh } from './bvh.js';
import { FaceDisplay } from './face-display.js';
import './styles.css';

const CAMERA_POSITION = new THREE.Vector3(0.62, 0.34, 0.72);
const CAMERA_TARGET = new THREE.Vector3(0.08, 0.12, 0);
const TARGET_RENDER_FPS = 60;

function formatTime(seconds) {
  const safeSeconds = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const minutes = Math.floor(safeSeconds / 60);
  const remainder = safeSeconds - minutes * 60;
  return `${String(minutes).padStart(2, '0')}:${remainder.toFixed(1).padStart(4, '0')}`;
}

function encodeAssetPath(path) {
  return path.split('/').map(encodeURIComponent).join('/');
}

class MotionViewer {
  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1115);
    this.camera = new THREE.PerspectiveCamera(42, innerWidth / innerHeight, 0.01, 50);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);

    this.robot = null;
    this.faceDisplay = null;
    this.library = null;
    this.referencePose = null;
    this.loadedAction = null;
    this.playlist = [];
    this.clipCache = new Map();
    this.emoteCache = new Map();
    this.playbackTime = 0;
    this.playing = true;
    this.speed = 1;
    this.loadVersion = 0;
    this.lastPoseKey = null;
    this.lastRenderTime = 0;

    this.elements = {
      viewport: document.querySelector('#viewport'),
      summary: document.querySelector('#library-summary'),
      action: document.querySelector('#action-select'),
      segment: document.querySelector('#segment-select'),
      clip: document.querySelector('#clip-name'),
      detail: document.querySelector('#frame-detail'),
      emote: document.querySelector('#emote-detail'),
      progress: document.querySelector('#progress'),
      currentTime: document.querySelector('#current-time'),
      totalTime: document.querySelector('#total-time'),
      restart: document.querySelector('#restart'),
      play: document.querySelector('#play-toggle'),
      speed: document.querySelector('#speed-select'),
      loop: document.querySelector('#loop'),
      status: document.querySelector('#status'),
    };

    this.setupScene();
    this.setupEvents();
  }

  setupScene() {
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.35));
    this.renderer.setSize(innerWidth, innerHeight);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.elements.viewport.append(this.renderer.domElement);

    this.controls.enableDamping = true;
    this.resetCamera();

    this.grid = new THREE.GridHelper(1.2, 24, 0x47616d, 0x26353d);
    this.axes = new THREE.AxesHelper(0.18);
    this.axes.visible = false;
    this.scene.add(this.grid, this.axes);

    this.scene.add(new THREE.HemisphereLight(0xe8f7ff, 0x26323b, 2.4));
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.8);
    keyLight.position.set(0.4, 0.8, 0.55);
    this.scene.add(keyLight);
  }

  setupEvents() {
    addEventListener('resize', () => this.resize());
    this.elements.action.addEventListener('change', () => this.selectAction(this.elements.action.value));
    this.elements.segment.addEventListener('change', () => this.selectSegment(this.elements.segment.value));
    this.elements.play.addEventListener('click', () => this.togglePlayback());
    this.elements.restart.addEventListener('click', () => this.restart());
    this.elements.speed.addEventListener('change', () => { this.speed = Number(this.elements.speed.value); });
    this.elements.progress.addEventListener('input', () => {
      this.playbackTime = (Number(this.elements.progress.value) / 1000) * this.totalDuration();
      this.lastPoseKey = null;
      this.updatePose();
    });

    this.bindVisibilityButton('#toggle-model', () => this.robot);
    this.bindVisibilityButton('#toggle-grid', () => this.grid);
    this.bindVisibilityButton('#toggle-axes', () => this.axes);
    document.querySelector('#reset-camera').addEventListener('click', () => this.resetCamera());
  }

  bindVisibilityButton(selector, getTarget) {
    const button = document.querySelector(selector);
    button.addEventListener('click', () => {
      const target = getTarget();
      if (!target) return;
      target.visible = !target.visible;
      button.classList.toggle('is-on', target.visible);
    });
  }

  async start() {
    this.animate();
    try {
      const [library] = await Promise.all([this.fetchJson('/api/actions'), this.loadRobot()]);
      if (!library.actions?.length) throw new Error('动作集中没有可播放的 BVH');
      this.library = library;
      await this.loadReferencePose(library.referenceUrl);
      this.populateActions();
      const firstWithEmote = library.actions.find((action) => action.emote) ?? library.actions[0];
      await this.selectAction(firstWithEmote.code);
      this.setStatus('动作、模型与表情已就绪。');
    } catch (error) {
      console.error(error);
      this.setStatus(`初始化失败：${error.message}`, true);
    }
  }

  loadRobot() {
    this.setStatus('正在加载模型…');
    return new Promise((resolve, reject) => {
      const loader = new URDFLoader();
      loader.load('/model/small_head_ear.urdf', (robot) => {
        robot.rotation.x = -Math.PI / 2;
        this.robot = robot;
        this.faceDisplay = new FaceDisplay(robot);
        this.faceDisplay.attach();
        this.scene.add(robot);
        resolve();
      }, undefined, reject);
    });
  }

  async loadReferencePose(url) {
    if (!url) return;
    const text = await this.fetchText(url);
    this.referencePose = createReferencePose(parseBvh(text));
  }

  populateActions() {
    this.elements.action.replaceChildren();
    this.library.actions.forEach((action) => {
      const emoteLabel = action.emote ? ' · 表情' : '';
      this.elements.action.add(new Option(`${action.code} · ${action.clips.length} 段${emoteLabel}`, action.code));
    });
    this.elements.action.disabled = false;
    const { actionCount, clipCount, emoteActionCount } = this.library.summary;
    this.elements.summary.textContent = `${actionCount} 个动作 · ${clipCount} 个 BVH · ${emoteActionCount} 套表情`;
  }

  async selectAction(code) {
    const action = this.library.actions.find((item) => item.code === code);
    if (!action) return;
    const version = ++this.loadVersion;
    this.setControlsEnabled(false);
    this.setStatus(`正在加载 ${code}…`);
    this.elements.action.value = code;

    try {
      const [clips, emote] = await Promise.all([
        Promise.all(action.clips.map((clip, actionIndex) => this.loadClip({ ...clip, actionIndex }))),
        this.loadEmote(action),
      ]);
      if (version !== this.loadVersion) return;
      this.loadedAction = { ...action, clips, emoteData: emote };
      if (emote) this.faceDisplay.preload([...emote.frames.values()]);
      else this.faceDisplay.clear();
      this.populateSegments();
      this.selectSegment('all');
      this.setStatus(`${code} 已加载${emote ? '，表情同步已启用' : '，该动作无表情数据'}。`);
    } catch (error) {
      if (version !== this.loadVersion) return;
      console.error(error);
      this.setStatus(`动作加载失败：${error.message}`, true);
    } finally {
      if (version === this.loadVersion) this.setControlsEnabled(true);
    }
  }

  loadClip(clip) {
    if (!this.clipCache.has(clip.url)) {
      this.clipCache.set(clip.url, this.fetchText(clip.url).then((text) => ({
        ...clip,
        motion: convertBvhToMotion(parseBvh(text), this.referencePose),
      })));
    }
    return this.clipCache.get(clip.url).then((loaded) => ({ ...loaded, actionIndex: clip.actionIndex }));
  }

  loadEmote(action) {
    if (!action.emote) return Promise.resolve(null);
    if (!this.emoteCache.has(action.emote.mappingUrl)) {
      this.emoteCache.set(action.emote.mappingUrl, this.fetchJson(action.emote.mappingUrl).then((mapping) => {
        if (mapping.action_code !== action.code) throw new Error(`${action.code} 的表情动作码不一致`);
        const frames = new Map(mapping.source_frames.map((frame) => [
          frame.key,
          {
            ...frame,
            url: `${action.emote.assetBaseUrl}${encodeAssetPath(frame.file)}`,
          },
        ]));
        return { mapping, frames };
      }));
    }
    return this.emoteCache.get(action.emote.mappingUrl);
  }

  populateSegments() {
    this.elements.segment.replaceChildren(new Option('完整动作（依次播放全部片段）', 'all'));
    this.loadedAction.clips.forEach((clip, index) => {
      this.elements.segment.add(new Option(`${index + 1}. ${clip.name}`, String(index)));
    });
    this.elements.segment.value = 'all';
  }

  selectSegment(value) {
    if (!this.loadedAction) return;
    this.playlist = value === 'all'
      ? [...this.loadedAction.clips]
      : [this.loadedAction.clips[Number(value)]].filter(Boolean);
    this.playbackTime = 0;
    this.playing = true;
    this.lastPoseKey = null;
    this.elements.play.textContent = '暂停';
    this.updatePose();
  }

  togglePlayback() {
    if (!this.playlist.length) return;
    if (!this.playing && this.playbackTime >= this.totalDuration() - 1e-6) this.playbackTime = 0;
    this.playing = !this.playing;
    this.elements.play.textContent = this.playing ? '暂停' : '继续';
  }

  restart() {
    this.playbackTime = 0;
    this.playing = true;
    this.lastPoseKey = null;
    this.elements.play.textContent = '暂停';
    this.updatePose();
  }

  totalDuration() {
    return this.playlist.reduce((total, clip) => total + clip.motion.duration, 0);
  }

  activeFrame() {
    let remaining = this.playbackTime;
    for (let index = 0; index < this.playlist.length; index += 1) {
      const clip = this.playlist[index];
      const isLast = index === this.playlist.length - 1;
      if (remaining < clip.motion.duration || isLast) {
        const localTime = Math.min(remaining, Math.max(0, clip.motion.duration - 1e-7));
        const frame = Math.min(Math.floor(localTime * clip.motion.fps), clip.motion.frameCount - 1);
        return { clip, frame, index };
      }
      remaining -= clip.motion.duration;
    }
    return null;
  }

  phaseFor(active, mapping) {
    const phases = mapping.phases;
    const mappedPhase = mapping.clip_phases?.[active.clip.file];
    if (mappedPhase && phases[mappedPhase]) return mappedPhase;
    if (phases.single) return 'single';
    if (this.loadedAction.clips.length >= 3) {
      return ['entry', 'loop', 'exit'][active.clip.actionIndex] ?? Object.keys(phases)[0];
    }
    return phases.entry ? 'entry' : Object.keys(phases)[0];
  }

  fallbackSequence(mapping) {
    const fallbackName = mapping.display?.fallback_sequence;
    for (const segments of Object.values(mapping.phases ?? {})) {
      const match = segments.find((segment) => segment.source_sequence === fallbackName);
      if (match) return match.source_frames;
    }
    return null;
  }

  updateFace(active) {
    const emote = this.loadedAction?.emoteData;
    if (!emote) {
      this.faceDisplay.clear();
      return null;
    }

    const { mapping, frames } = emote;
    const phase = this.phaseFor(active, mapping);
    const segments = mapping.phases[phase] ?? [];
    const segment = segments.find(({ local_bvh_frames: [start, end] }) => (
      active.frame >= start && (end === null || active.frame <= end)
    ));
    const sequence = segment?.source_frames ?? this.fallbackSequence(mapping);
    if (!sequence?.length) {
      this.faceDisplay.clear();
      return null;
    }

    const startFrame = segment?.local_bvh_frames[0] ?? 0;
    const expressionFps = Number(mapping.display?.bvh_expression_fps) || 2;
    const sequenceIndex = Math.floor(
      Math.max(0, active.frame - startFrame) * expressionFps / active.clip.motion.fps,
    ) % sequence.length;
    const frame = frames.get(sequence[sequenceIndex]);
    if (!frame) {
      this.faceDisplay.clear();
      return null;
    }
    this.faceDisplay.show(frame);
    return frame.key;
  }

  updatePose() {
    const active = this.activeFrame();
    if (!active || !this.robot) return;
    const poseKey = `${active.clip.url}:${active.frame}`;
    if (poseKey === this.lastPoseKey) return;
    this.lastPoseKey = poseKey;

    JOINT_NAMES.forEach((name, index) => {
      this.robot.joints[name]?.setJointValue(active.clip.motion.targets[active.frame][index]);
    });
    const emoteKey = this.updateFace(active);

    const total = this.totalDuration();
    this.elements.clip.textContent = active.clip.name;
    this.elements.detail.textContent = `片段 ${active.index + 1}/${this.playlist.length} · 帧 ${active.frame + 1}/${active.clip.motion.frameCount} · ${active.clip.motion.fps.toFixed(1)} FPS`;
    this.elements.emote.textContent = emoteKey ? `表情：${emoteKey}` : '表情：该动作无可用帧';
    this.elements.currentTime.textContent = formatTime(this.playbackTime);
    this.elements.totalTime.textContent = formatTime(total);
    this.elements.progress.value = total > 0 ? String(Math.round((this.playbackTime / total) * 1000)) : '0';
  }

  setControlsEnabled(enabled) {
    this.elements.segment.disabled = !enabled;
    this.elements.progress.disabled = !enabled;
    this.elements.restart.disabled = !enabled;
    this.elements.play.disabled = !enabled;
  }

  setStatus(message, isError = false) {
    this.elements.status.textContent = message;
    this.elements.status.classList.toggle('error', isError);
  }

  resetCamera() {
    this.camera.position.copy(CAMERA_POSITION);
    this.controls.target.copy(CAMERA_TARGET);
    this.controls.update();
  }

  resize() {
    this.camera.aspect = innerWidth / innerHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(innerWidth, innerHeight);
  }

  animate(timestamp = 0) {
    requestAnimationFrame((nextTimestamp) => this.animate(nextTimestamp));
    const minimumInterval = 1000 / TARGET_RENDER_FPS;
    if (timestamp - this.lastRenderTime < minimumInterval) return;
    const delta = Math.min((timestamp - this.lastRenderTime) / 1000, 0.1);
    this.lastRenderTime = timestamp;

    const duration = this.totalDuration();
    if (this.playing && duration > 0) {
      this.playbackTime += delta * this.speed;
      if (this.playbackTime >= duration) {
        if (this.elements.loop.checked) this.playbackTime %= duration;
        else {
          this.playbackTime = duration;
          this.playing = false;
          this.elements.play.textContent = '重新播放';
        }
      }
      this.updatePose();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  async fetchJson(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  async fetchText(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.text();
  }
}

new MotionViewer().start();
