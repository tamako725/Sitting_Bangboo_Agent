export const LOTTIE_SYNC_MODE = 'bvh_frame_index';
export const LOTTIE_END_BEHAVIOR = 'hold_last_frame';

function finiteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

export function validateLottieAnimationData(value) {
  const errors = [];
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return ['根节点必须是 JSON 对象'];
  }
  if (!(finiteNumber(value.fr) && value.fr > 0)) errors.push('fr 必须是大于 0 的数字');
  if (!Number.isInteger(value.ip)) errors.push('ip 必须是整数');
  if (!Number.isInteger(value.op)) errors.push('op 必须是整数');
  if (Number.isInteger(value.ip) && Number.isInteger(value.op) && value.op <= value.ip) {
    errors.push('op 必须大于 ip');
  }
  if (!(finiteNumber(value.w) && value.w > 0)) errors.push('w 必须是大于 0 的数字');
  if (!(finiteNumber(value.h) && value.h > 0)) errors.push('h 必须是大于 0 的数字');
  if (!Array.isArray(value.layers) || value.layers.length === 0) {
    errors.push('layers 必须是非空数组');
  }
  return errors;
}

export function lottieMetadata(animationData) {
  const errors = validateLottieAnimationData(animationData);
  if (errors.length) throw new Error(errors.join('；'));

  const frameCount = animationData.op - animationData.ip;
  return {
    sourceFps: animationData.fr,
    inPoint: animationData.ip,
    outPoint: animationData.op,
    frameCount,
    durationSeconds: frameCount / animationData.fr,
    width: animationData.w,
    height: animationData.h,
    syncMode: LOTTIE_SYNC_MODE,
    endBehavior: LOTTIE_END_BEHAVIOR,
  };
}

export function lottieFrameForBvhFrame(bvhFrame, frameCount, motionStartFrame = 0) {
  if (!Number.isInteger(bvhFrame) || bvhFrame < 0) {
    throw new Error(`BVH 帧必须是非负整数，收到 ${bvhFrame}`);
  }
  if (!Number.isInteger(frameCount) || frameCount <= 0) {
    throw new Error(`Lottie 帧数必须是正整数，收到 ${frameCount}`);
  }
  if (!Number.isInteger(motionStartFrame) || motionStartFrame < 0) {
    throw new Error(`BVH 全局起始帧必须是非负整数，收到 ${motionStartFrame}`);
  }
  return Math.min(motionStartFrame + bvhFrame, frameCount - 1);
}

function positiveInteger(value, label) {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${label} 必须是正整数，收到 ${value}`);
  }
  return value;
}

function clipBounds(source, clipName) {
  const clip = source?.clips?.[clipName];
  if (!Array.isArray(clip) || clip.length !== 2
      || !Number.isInteger(clip[0]) || !Number.isInteger(clip[1])
      || clip[0] < 0 || clip[1] < clip[0]
      || clip[1] >= source.metadata.frameCount) {
    throw new Error(`Lottie 片段 ${source?.id ?? 'unknown'}/${clipName} 无效`);
  }
  return clip;
}

function phaseAlias(phases, name) {
  if (name && phases[name]) return name;
  if (name === 'once' && phases.single) return 'single';
  if (name === 'single' && phases.once) return 'once';
  return null;
}

export function lottiePhaseForClip(profile, {
  clipFile,
  clipIndex = 0,
  clipCount = 1,
} = {}) {
  const phases = profile?.phases;
  if (!phases || typeof phases !== 'object' || Array.isArray(phases)) {
    throw new Error('Lottie profile 缺少 phases');
  }

  const mapped = phaseAlias(phases, profile.clip_phases?.[clipFile]);
  if (mapped) return mapped;

  const single = phaseAlias(phases, 'single');
  if (single) return single;

  if (clipCount >= 3) {
    const conventional = phaseAlias(phases, ['entry', 'loop', 'exit'][clipIndex]);
    if (conventional) return conventional;
  }

  return phaseAlias(phases, clipIndex === 0 ? 'entry' : null)
    ?? Object.keys(phases)[0]
    ?? null;
}

export function lottieSourceFrameForRule(rule, source, {
  bvhFrame,
  bvhFps,
  bvhFrameCount,
  sourceTimeFrame = bvhFrame,
} = {}) {
  if (!rule || typeof rule !== 'object') throw new Error('Lottie rule 无效');
  if (!Number.isInteger(bvhFrame) || bvhFrame < 0) {
    throw new Error(`BVH 帧必须是非负整数，收到 ${bvhFrame}`);
  }
  if (!Number.isInteger(sourceTimeFrame) || sourceTimeFrame < 0) {
    throw new Error(`Lottie 累计帧必须是非负整数，收到 ${sourceTimeFrame}`);
  }
  if (!(finiteNumber(bvhFps) && bvhFps > 0)) {
    throw new Error(`BVH 帧率无效：${bvhFps}`);
  }
  positiveInteger(bvhFrameCount, 'BVH 帧数');

  const [localStart, configuredEnd] = rule.local_bvh_frames ?? [];
  if (!Number.isInteger(localStart) || localStart < 0
      || !(configuredEnd === null || (Number.isInteger(configuredEnd) && configuredEnd >= localStart))) {
    throw new Error('Lottie rule 的 local_bvh_frames 无效');
  }

  const [sourceStart, sourceEnd] = clipBounds(source, rule.clip);
  const sourceLength = sourceEnd - sourceStart + 1;
  const elapsedFrames = Math.max(0, bvhFrame - localStart);

  if (rule.playback === 'hold') return sourceStart;
  if (rule.playback === 'source_time') {
    const sourceTimeOffset = Math.max(0, sourceTimeFrame - localStart);
    const sourceOffset = Math.floor(sourceTimeOffset * source.metadata.sourceFps / bvhFps);
    return sourceStart + (sourceOffset % sourceLength);
  }
  if (rule.playback === 'fit') {
    const localEnd = configuredEnd ?? bvhFrameCount - 1;
    if (localEnd <= localStart || sourceLength === 1) return sourceStart;
    const progress = Math.min(1, elapsedFrames / (localEnd - localStart));
    return sourceStart + Math.round(progress * (sourceLength - 1));
  }

  throw new Error(`未知 Lottie playback：${rule.playback}`);
}

export function resolveLottieProfileFrame(profile, sources, active) {
  const phase = lottiePhaseForClip(profile, {
    clipFile: active.clipFile,
    clipIndex: active.clipIndex,
    clipCount: active.clipCount,
  });
  const rules = profile.phases[phase] ?? [];
  const rule = rules.find(({ local_bvh_frames: frames }) => (
    Array.isArray(frames)
    && active.bvhFrame >= frames[0]
    && (frames[1] === null || active.bvhFrame <= frames[1])
  ));
  if (!rule) {
    throw new Error(`${phase ?? 'unknown'} 阶段第 ${active.bvhFrame} 帧没有 Lottie rule`);
  }

  const source = sources.get?.(rule.source) ?? sources[rule.source];
  if (!source) throw new Error(`Lottie profile 引用了未加载源 ${rule.source}`);

  return {
    phase,
    rule,
    source,
    sourceFrame: lottieSourceFrameForRule(rule, source, {
      bvhFrame: active.bvhFrame,
      bvhFps: active.bvhFps,
      bvhFrameCount: active.bvhFrameCount,
      sourceTimeFrame: active.sourceTimeFrame ?? active.bvhFrame,
    }),
  };
}

export function diagnoseLottieFrameRate(sourceFps, bvhFps) {
  if (!(finiteNumber(sourceFps) && sourceFps > 0)) {
    throw new Error(`Lottie 帧率无效：${sourceFps}`);
  }
  if (!(finiteNumber(bvhFps) && bvhFps > 0)) {
    throw new Error(`BVH 帧率无效：${bvhFps}`);
  }

  const deltaFps = sourceFps - bvhFps;
  return {
    matches: Math.abs(deltaFps) < 1e-6,
    sourceFps,
    bvhFps,
    deltaFps,
    deltaPercent: (deltaFps / bvhFps) * 100,
    effectiveFps: bvhFps,
    syncMode: LOTTIE_SYNC_MODE,
  };
}
