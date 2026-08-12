import assert from 'node:assert/strict';
import { lstat, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import {
  AUDIO_TIMING_PATH,
  ACTION_ROOT,
  findEmote,
  readActionLibrary,
  readLottieCatalog,
} from '../lib/action-library.js';
import { timeAtActionFrame } from '../src/audio-timing.js';
import {
  convertBvhToMotion,
  createReferencePose,
  JOINT_LIMITS,
  JOINT_NAMES,
  parseBvh,
  URDF_JOINT_NAMES,
} from '../src/bvh.js';
import {
  diagnoseLottieFrameRate,
  lottieFrameForBvhFrame,
  lottiePhaseForClip,
  lottieMetadata,
  lottieSourceFrameForRule,
  resolveLottieProfileFrame,
  validateLottieAnimationData,
} from '../src/emote-timing.js';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const library = await readActionLibrary();
const lottieCatalog = await readLottieCatalog();
const audioTiming = JSON.parse(await readFile(AUDIO_TIMING_PATH, 'utf8'));

const expectedUrdfJointNames = {
  pitch_link: 'neck_pitch_1',
  roll_link: 'neck_row_2',
  yaw_link: 'neck_yaw_3',
  leftear_pitch_link: 'ear_left_pitch_7',
  leftear_roll_link: 'ear_left_row_6',
  rightear_pitch_link: 'ear_right_pitch4',
  rightear_roll_link: 'ear_right_row_5',
};
assert.deepEqual(Object.keys(URDF_JOINT_NAMES), JOINT_NAMES, '每个 canonical 关节必须有 URDF 映射');
assert.deepEqual(URDF_JOINT_NAMES, expectedUrdfJointNames, 'URDF 关节映射与新模型不一致');
assert.equal(
  new Set(Object.values(URDF_JOINT_NAMES)).size,
  JOINT_NAMES.length,
  'URDF 原生关节名必须一一对应',
);

const earRollFixture = parseBvh(`
HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Bone.002
  {
    OFFSET 0 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site { OFFSET 0 0 0 }
  }
  JOINT Bone.003
  {
    OFFSET 0 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site { OFFSET 0 0 0 }
  }
}
MOTION
Frames: 2
Frame Time: 0.1
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 10 0 0 -10 0
`);
const earRollTargets = convertBvhToMotion(earRollFixture).targets[1];
assert.ok(earRollTargets[4] < 0, '左耳 ROLL 必须与 BVH 骨骼局部 X 旋转反向');
assert.ok(earRollTargets[6] > 0, '右耳 ROLL 必须与 BVH 骨骼局部 X 旋转反向');

assert.ok(library.summary.actionCount > 0, '动作集必须至少包含一个可播放标签');
assert.equal(library.summary.actionCount, library.actions.length, '动作标签统计不一致');
assert.equal(library.summary.clipCount, library.actions.reduce((total, action) => total + action.clips.length, 0), 'BVH 统计不一致');
assert.equal(library.summary.emoteActionCount, library.actions.filter((action) => action.emote).length, '表情统计不一致');
assert.equal(library.summary.audioActionCount, library.actions.filter((action) => action.audio).length, '音频统计不一致');
assert.equal(library.summary.timedAudioActionCount, library.actions.filter((action) => action.audio?.timingSpecified).length, '已定时音频统计不一致');
assert.equal(library.summary.documentedAudioRuleCount, Object.keys(audioTiming.rules).length, '文档声音规定统计不一致');
assert.equal(library.summary.lottieProfileActionCount, Object.keys(lottieCatalog.actions).length, 'Lottie profile 统计不一致');
assert.deepEqual(library.summary, {
  actionCount: 32,
  clipCount: 62,
  emoteActionCount: 32,
  audioActionCount: 27,
  timedAudioActionCount: 22,
  documentedAudioRuleCount: 26,
  lottieProfileActionCount: 22,
}, '动作库存基线不一致');
assert.equal(library.audioTimingSource, audioTiming.source, '声音规定来源不一致');
assert.deepEqual(library.lottieCatalog.timing, {
  authority: 'bvh_frame',
  autoplay: false,
  frame_ranges: 'inclusive',
});
assert.equal(library.lottieCatalog.sourceCount, lottieCatalog.sources.size);
assert.equal(library.lottieCatalog.profileCount, Object.keys(lottieCatalog.actions).length);
assert.ok(library.referenceUrl, '必须找到全局参考动作');
const playableDirectLottieCodes = new Set([
  'M1U0I1E0', 'M1U0I1E1', 'M2U0I1E0', 'M2U1I1E0',
  'M2U1I1E1', 'M3U1I1E0', 'M3U1I1E1', 'M4U0I0E0',
  'M4U0I0E1', 'M4U0I1E0',
]);
assert.deepEqual(
  new Set(library.actions
    .filter((action) => action.emote?.kind === 'lottie')
    .map((action) => action.code)),
  playableDirectLottieCodes,
  '10 个可播放动作专用 Lottie 必须替换旧 profile',
);
assert.ok(
  library.actions
    .filter((action) => !playableDirectLottieCodes.has(action.code))
    .every((action) => action.emote?.kind === 'lottie-profile'),
  '非专用动作必须继续使用共享 Lottie profile',
);

const timingFixtureSource = {
  id: 'fixture',
  metadata: { sourceFps: 25, frameCount: 100 },
  clips: { still: [3, 3], active: [10, 20] },
};
assert.equal(lottieSourceFrameForRule({
  local_bvh_frames: [5, null],
  clip: 'still',
  playback: 'hold',
}, timingFixtureSource, {
  bvhFrame: 99,
  bvhFps: 25,
  bvhFrameCount: 100,
}), 3);
assert.equal(lottieSourceFrameForRule({
  local_bvh_frames: [5, null],
  clip: 'active',
  playback: 'source_time',
}, timingFixtureSource, {
  bvhFrame: 15,
  bvhFps: 25,
  bvhFrameCount: 100,
}), 20);
assert.equal(lottieSourceFrameForRule({
  local_bvh_frames: [5, null],
  clip: 'active',
  playback: 'source_time',
}, timingFixtureSource, {
  bvhFrame: 16,
  bvhFps: 25,
  bvhFrameCount: 100,
}), 10);
assert.equal(lottieSourceFrameForRule({
  local_bvh_frames: [5, 15],
  clip: 'active',
  playback: 'fit',
}, timingFixtureSource, {
  bvhFrame: 10,
  bvhFps: 25,
  bvhFrameCount: 100,
}), 15);
assert.equal(lottieSourceFrameForRule({
  local_bvh_frames: [5, 15],
  clip: 'active',
  playback: 'fit',
}, timingFixtureSource, {
  bvhFrame: 15,
  bvhFps: 25,
  bvhFrameCount: 100,
}), 20);
assert.equal(lottiePhaseForClip({
  clip_phases: { 'once.bvh': 'once' },
  phases: { single: [{}] },
}, {
  clipFile: 'once.bvh',
}), 'single', 'clip phase once 必须兼容 profile phase single');
assert.equal(lottiePhaseForClip({
  clip_phases: { 'single.bvh': 'single' },
  phases: { once: [{}] },
}, {
  clipFile: 'single.bvh',
}), 'once', 'clip phase single 必须兼容 profile phase once');

const knownActionCodes = new Set(library.actions.map((action) => action.code));
for (const [code, rule] of Object.entries(audioTiming.rules)) {
  assert.ok(knownActionCodes.has(code), `声音规定引用了未知动作 ${code}`);
  if (rule.trigger_action !== undefined) {
    assert.ok(
      knownActionCodes.has(rule.trigger_action),
      `${code} 的声音触发动作 ${rule.trigger_action} 不存在`,
    );
  }
  if (rule.enabled === false) {
    assert.equal(rule.start_frame, undefined, `${code} 已规定无音频，不应再配置起声帧`);
  } else {
    assert.ok(Number.isInteger(rule.start_frame) && rule.start_frame >= 0, `${code} 的起声帧无效`);
  }
}

function assetLocation(url) {
  const [code, file] = url.slice('/action-assets/'.length).split('/').map(decodeURIComponent);
  return resolve(ACTION_ROOT, code, 'MOTION', file);
}

const referenceBvh = parseBvh(await readFile(assetLocation(library.referenceUrl), 'utf8'));
const referencePose = createReferencePose(referenceBvh);
let checkedMotionFrames = 0;
let checkedPngFrames = 0;
let checkedLottieFrames = 0;
let checkedProfileFrames = 0;
let checkedSharedLottieFrames = 0;

for (const source of lottieCatalog.sources.values()) {
  const info = await lstat(source.filePath);
  assert.ok(info.isFile() && !info.isSymbolicLink(), `${source.id} 必须是本地共享 Lottie JSON`);
  const animationData = JSON.parse(await readFile(source.filePath, 'utf8'));
  assert.deepEqual(validateLottieAnimationData(animationData), [], `${source.id} 的 Lottie 结构无效`);
  assert.deepEqual(source.metadata, lottieMetadata(animationData), `${source.id} 的 metadata 不一致`);
  checkedSharedLottieFrames += source.metadata.frameCount;
}

for (const action of library.actions) {
  assert.match(action.code, /^M\d+U[01]I[01]E[01]$/);
  assert.ok(action.clips.length > 0, `${action.code} 必须至少包含一个 BVH`);

  if (action.audio) {
    assert.match(action.audio.file, /\.mp3$/i, `${action.code} 的音频必须是 MP3`);
    const info = await lstat(resolve(ACTION_ROOT, action.code, 'MUSIC', action.audio.file));
    assert.ok(info.isFile() && !info.isSymbolicLink(), `${action.code}/${action.audio.file} 必须是本地 MP3`);
  }

  const loadedClips = [];
  for (const [actionIndex, clip] of action.clips.entries()) {
    const bvh = parseBvh(await readFile(assetLocation(clip.url), 'utf8'));
    const motion = convertBvhToMotion(bvh, referencePose);
    loadedClips.push({ ...clip, actionIndex, motion });
    assert.equal(motion.targets.length, bvh.frameCount, `${clip.file} 输出帧数错误`);
    assert.ok(motion.fps > 0 && Number.isFinite(motion.fps), `${clip.file} 帧率无效`);

    motion.targets.forEach((targets) => {
      assert.equal(targets.length, JOINT_NAMES.length);
      targets.forEach((value, index) => {
        const name = JOINT_NAMES[index];
        const [lower, upper] = JOINT_LIMITS[name];
        assert.ok(Number.isFinite(value), `${clip.file}/${name} 出现非有限值`);
        assert.ok(value >= lower - 1e-6 && value <= upper + 1e-6, `${clip.file}/${name} 超出 URDF 限位`);
      });
    });
    checkedMotionFrames += bvh.frameCount;
  }

  if (Number.isInteger(action.audioRule?.start_frame)) {
    const triggerActionCode = action.audioRule.trigger_action ?? action.code;
    const triggerAction = library.actions.find((item) => item.code === triggerActionCode);
    const timingClips = triggerActionCode === action.code
      ? loadedClips
      : await Promise.all(triggerAction.clips.map(async (clip, actionIndex) => {
        const bvh = parseBvh(await readFile(assetLocation(clip.url), 'utf8'));
        return {
          ...clip,
          actionIndex,
          motion: convertBvhToMotion(bvh, referencePose),
        };
      }));
    const startTime = timeAtActionFrame(timingClips, action.audioRule.start_frame);
    assert.ok(
      Number.isFinite(startTime),
      `${action.code} 的起声帧 ${action.audioRule.start_frame} 超出触发动作 ${triggerActionCode} 范围`,
    );
    if (action.audio) {
      assert.equal(
        action.audio.startFrame,
        action.audioRule.start_frame,
        `${action.code} 未使用规定的起声帧`,
      );
      assert.equal(
        action.audio.triggerAction,
        triggerActionCode,
        `${action.code} 未使用规定的声音触发动作`,
      );
    }
  }

  if (action.emote) {
    if (action.emote.kind === 'lottie-profile') {
      const expectedProfile = lottieCatalog.actions[action.code];
      assert.ok(expectedProfile, `${action.code} 缺少 catalog profile`);
      assert.deepEqual(action.emote.profile, expectedProfile, `${action.code} 未返回完整 profile`);
      assert.deepEqual(action.emote.timing, lottieCatalog.timing, `${action.code} timing 不一致`);
      assert.ok(action.emote.sources.length > 0, `${action.code} 未返回所需共享 Lottie 源`);

      const sourceMap = new Map(action.emote.sources.map((source) => {
        const catalogSource = lottieCatalog.sources.get(source.id);
        assert.ok(catalogSource, `${action.code} 返回未知 Lottie 源 ${source.id}`);
        assert.deepEqual(source.metadata, catalogSource.metadata, `${action.code}/${source.id} metadata 不一致`);
        assert.deepEqual(source.clips, catalogSource.clips, `${action.code}/${source.id} clips 不一致`);
        assert.match(source.url, new RegExp(`^/lottie-assets/${source.id}$`));
        return [source.id, source];
      }));
      const requiredSourceIds = new Set(
        Object.values(expectedProfile.phases)
          .flat()
          .map((rule) => rule.source),
      );
      assert.deepEqual(
        new Set(sourceMap.keys()),
        requiredSourceIds,
        `${action.code} 应只返回 profile 实际需要的共享 Lottie 源`,
      );

      for (const clip of loadedClips) {
        const phase = lottiePhaseForClip(expectedProfile, {
          clipFile: clip.file,
          clipIndex: clip.actionIndex,
          clipCount: loadedClips.length,
        });
        assert.ok(expectedProfile.phases[phase], `${action.code}/${clip.file} 无法解析 Lottie phase`);
        for (let frame = 0; frame < clip.motion.frameCount; frame += 1) {
          const resolved = resolveLottieProfileFrame(expectedProfile, sourceMap, {
            clipFile: clip.file,
            clipIndex: clip.actionIndex,
            clipCount: loadedClips.length,
            bvhFrame: frame,
            bvhFps: clip.motion.fps,
            bvhFrameCount: clip.motion.frameCount,
          });
          const [sourceStart, sourceEnd] = resolved.source.clips[resolved.rule.clip];
          assert.ok(
            resolved.sourceFrame >= sourceStart && resolved.sourceFrame <= sourceEnd,
            `${action.code}/${clip.file}/${frame} 的 Lottie 源帧越界`,
          );
          checkedProfileFrames += 1;
        }
      }
      continue;
    }

    const emoteRoot = resolve(ACTION_ROOT, action.code, 'EMOTE');
    const emoteInfo = await lstat(resolve(emoteRoot, action.emote.file));
    assert.ok(
      emoteInfo.isFile() && !emoteInfo.isSymbolicLink(),
      `${action.code}/${action.emote.file} 必须是本地表情文件`,
    );

    if (action.emote.kind === 'lottie') {
      const animationData = JSON.parse(
        await readFile(resolve(emoteRoot, action.emote.file), 'utf8'),
      );
      assert.deepEqual(
        validateLottieAnimationData(animationData),
        [],
        `${action.code} 的 Lottie 结构无效`,
      );
      assert.deepEqual(action.emote.metadata, lottieMetadata(animationData));
      checkedLottieFrames += action.emote.metadata.frameCount;

      for (const clip of loadedClips) {
        for (let frame = 0; frame < clip.motion.frameCount; frame += 1) {
          const lottieFrame = lottieFrameForBvhFrame(
            frame,
            action.emote.metadata.frameCount,
            clip.startFrame,
          );
          assert.ok(
            lottieFrame >= 0 && lottieFrame < action.emote.metadata.frameCount,
            `${action.code}/${clip.file}/${frame} 的专用 Lottie 帧越界`,
          );
        }
        assert.equal(
          lottieFrameForBvhFrame(0, action.emote.metadata.frameCount, clip.startFrame),
          Math.min(clip.startFrame, action.emote.metadata.frameCount - 1),
          `${action.code}/${clip.file} 必须从 BVH 文件名声明的全局帧开始`,
        );
      }

      if (action.code === 'M1U0I1E0') {
        assert.equal(loadedClips.length, 1);
        const motion = loadedClips[0].motion;
        assert.equal(motion.frameCount, 251);
        const diagnostic = diagnoseLottieFrameRate(
          action.emote.metadata.sourceFps,
          motion.fps,
        );
        assert.equal(diagnostic.matches, false, 'Lottie 25 FPS 与 BVH 约 24 FPS 不应误判为匹配');
        assert.equal(diagnostic.sourceFps, 25);
        assert.ok(Math.abs(diagnostic.bvhFps - 23.999808) < 1e-6);
        assert.ok(Math.abs(diagnostic.deltaPercent - 4.1675) < 1e-3);
        assert.equal(diagnostic.effectiveFps, motion.fps, 'Lottie 必须由 BVH 帧率驱动');
        assert.equal(lottieFrameForBvhFrame(0, 141), 0);
        assert.equal(lottieFrameForBvhFrame(140, 141), 140);
        assert.equal(lottieFrameForBvhFrame(141, 141), 140);
        assert.equal(lottieFrameForBvhFrame(250, 141), 140);
        for (let frame = 142; frame < motion.frameCount; frame += 1) {
          assert.deepEqual(
            motion.targets[frame],
            motion.targets[141],
            `M1U0I1E0 BVH 第 ${frame} 帧应保持第 141 帧姿态`,
          );
        }
      }
      continue;
    }

    assert.equal(action.emote.kind, 'png-sequence', `${action.code} 的表情类型未知`);
    const mapping = JSON.parse(await readFile(resolve(emoteRoot, action.emote.file), 'utf8'));
    assert.equal(mapping.action_code, action.code, `${action.code} 的表情动作码错误`);
    const knownFrames = new Map(mapping.source_frames.map((frame) => [frame.key, frame]));

    if (mapping.clip_phases) {
      const knownClips = new Set(action.clips.map((clip) => clip.file));
      for (const [clipFile, phase] of Object.entries(mapping.clip_phases)) {
        assert.ok(knownClips.has(clipFile), `${action.code} 的表情映射引用了未知 BVH ${clipFile}`);
        assert.ok(mapping.phases[phase], `${action.code}/${clipFile} 引用了未知表情阶段 ${phase}`);
      }
      for (const clip of action.clips) {
        assert.ok(mapping.clip_phases[clip.file], `${action.code}/${clip.file} 缺少独立表情阶段`);
      }
    }

    for (const segments of Object.values(mapping.phases)) {
      for (const segment of segments) {
        segment.source_frames.forEach((key) => {
          assert.ok(knownFrames.has(key), `${action.code} 引用了未知表情帧 ${key}`);
        });
      }
    }
    for (const frame of mapping.source_frames) {
      const info = await lstat(resolve(emoteRoot, frame.file));
      assert.ok(info.isFile() && !info.isSymbolicLink(), `${action.code}/${frame.file} 必须是本地 PNG`);
    }
    checkedPngFrames += mapping.source_frames.length;
  }
}

assert.equal(checkedPngFrames, 0, 'catalog 动作不得再加载 PNG mapping');
assert.equal(checkedLottieFrames, 1976, '应验证 10 个可播放动作专用 Lottie 的全部帧');
assert.ok(checkedProfileFrames > 0, '必须逐帧验证共享 Lottie profile');
assert.ok(checkedSharedLottieFrames > 0, '必须验证共享 Lottie 源码 metadata');

const temporaryActionRoot = await mkdtemp(join(tmpdir(), 'bangboo-emote-verify-'));
const minimalLottie = JSON.stringify({
  v: '5.12.2',
  fr: 25,
  ip: 0,
  op: 2,
  w: 640,
  h: 262,
  layers: [{ ind: 1, ty: 4, ip: 0, op: 2 }],
});
try {
  const coexistCode = 'M8U0I0E0';
  const coexistRoot = resolve(temporaryActionRoot, coexistCode, 'EMOTE');
  await mkdir(coexistRoot, { recursive: true });
  await writeFile(resolve(coexistRoot, 'expression_mapping.json'), '{}');
  await writeFile(resolve(coexistRoot, 'face.json'), minimalLottie);
  await assert.rejects(
    findEmote(temporaryActionRoot, coexistCode),
    /不能同时包含 expression_mapping\.json 与顶层 Lottie JSON/,
  );

  const multipleCode = 'M9U0I0E0';
  const multipleRoot = resolve(temporaryActionRoot, multipleCode, 'EMOTE');
  await mkdir(multipleRoot, { recursive: true });
  await writeFile(resolve(multipleRoot, 'face-a.json'), minimalLottie);
  await writeFile(resolve(multipleRoot, 'face-b.json'), minimalLottie);
  await assert.rejects(
    findEmote(temporaryActionRoot, multipleCode),
    /存在多个顶层 Lottie JSON/,
  );

  const invalidCode = 'M7U0I0E0';
  const invalidRoot = resolve(temporaryActionRoot, invalidCode, 'EMOTE');
  await mkdir(invalidRoot, { recursive: true });
  await writeFile(resolve(invalidRoot, 'face.json'), JSON.stringify({ fr: 25, layers: [] }));
  await assert.rejects(
    findEmote(temporaryActionRoot, invalidCode),
    /不是有效 Lottie/,
  );
} finally {
  await rm(temporaryActionRoot, { recursive: true, force: true });
}

const modelFiles = [
  'small_head_ear.urdf',
  'meshes/base_link.STL',
  'meshes/neck_pitch_1.STL',
  'meshes/neck_row_2.STL',
  'meshes/neck_yaw_3.STL',
  'meshes/ear_left_pitch_7.STL',
  'meshes/ear_left_row_6.STL',
  'meshes/ear_right_pitch4.STL',
  'meshes/ear_right_row_5.STL',
];

for (const relativePath of modelFiles) {
  const info = await lstat(resolve(webRoot, 'public/model', relativePath));
  assert.ok(info.isFile(), `缺少模型文件：${relativePath}`);
  assert.ok(!info.isSymbolicLink(), `模型文件不能是外部符号链接：${relativePath}`);
}

const urdf = await readFile(resolve(webRoot, 'public/model/small_head_ear.urdf'), 'utf8');
assert.ok(!urdf.includes('package://'), '浏览器URDF不能包含无法解析的package:// URI');
for (const jointName of Object.values(expectedUrdfJointNames)) {
  assert.match(urdf, new RegExp(`<joint\\s+name="${jointName}"`), `URDF缺少原生关节：${jointName}`);
}
for (const relativePath of modelFiles.slice(1)) {
  const meshName = relativePath.replace('meshes/', '');
  assert.ok(urdf.includes(`filename="meshes/${meshName}"`), `URDF未引用新网格：${meshName}`);
}

console.log(
  `验证完成：${library.summary.actionCount} 个标签，${library.summary.clipCount} 个 BVH，`
  + `${checkedMotionFrames} 个动作帧，${library.summary.lottieProfileActionCount} 个共享 Lottie profile，`
  + `${checkedProfileFrames} 次 profile 帧解析，${checkedSharedLottieFrames} 个共享源码帧，`
  + `${checkedLottieFrames} 个动作专用 Lottie 帧，${checkedPngFrames} 张运行时 PNG，`
  + `${library.summary.audioActionCount} 段音频，${library.summary.documentedAudioRuleCount} 条文档声音规定。`,
);
