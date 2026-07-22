import assert from 'node:assert/strict';
import { lstat, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AUDIO_TIMING_PATH, ACTION_ROOT, readActionLibrary } from '../lib/action-library.js';
import { timeAtActionFrame } from '../src/audio-timing.js';
import {
  convertBvhToMotion,
  createReferencePose,
  JOINT_LIMITS,
  JOINT_NAMES,
  parseBvh,
} from '../src/bvh.js';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const library = await readActionLibrary();
const audioTiming = JSON.parse(await readFile(AUDIO_TIMING_PATH, 'utf8'));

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
assert.equal(library.audioTimingSource, audioTiming.source, '声音规定来源不一致');
assert.ok(library.referenceUrl, '必须找到全局参考动作');

const knownActionCodes = new Set(library.actions.map((action) => action.code));
for (const [code, rule] of Object.entries(audioTiming.rules)) {
  assert.ok(knownActionCodes.has(code), `声音规定引用了未知动作 ${code}`);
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
let checkedEmoteFrames = 0;

for (const action of library.actions) {
  assert.match(action.code, /^M\d+U[01]I[01]E[01]$/);
  assert.ok(action.clips.length > 0, `${action.code} 必须至少包含一个 BVH`);

  if (action.audio) {
    assert.match(action.audio.file, /\.mp3$/i, `${action.code} 的音频必须是 MP3`);
    const info = await lstat(resolve(ACTION_ROOT, action.code, 'MUSIC', action.audio.file));
    assert.ok(info.isFile() && !info.isSymbolicLink(), `${action.code}/${action.audio.file} 必须是本地 MP3`);
  }

  const loadedClips = [];
  for (const clip of action.clips) {
    const bvh = parseBvh(await readFile(assetLocation(clip.url), 'utf8'));
    const motion = convertBvhToMotion(bvh, referencePose);
    loadedClips.push({ ...clip, motion });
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
    const startTime = timeAtActionFrame(loadedClips, action.audioRule.start_frame);
    assert.ok(Number.isFinite(startTime), `${action.code} 的起声帧 ${action.audioRule.start_frame} 超出动作范围`);
    if (action.audio) assert.equal(action.audio.startFrame, action.audioRule.start_frame, `${action.code} 未使用规定的起声帧`);
  }

  if (action.emote) {
    const emoteRoot = resolve(ACTION_ROOT, action.code, 'EMOTE');
    const mapping = JSON.parse(await readFile(resolve(emoteRoot, 'expression_mapping.json'), 'utf8'));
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
    checkedEmoteFrames += mapping.source_frames.length;
  }
}

assert.ok(checkedEmoteFrames > 0, '至少应验证一张表情 PNG');

const modelFiles = [
  'small_head_ear.urdf',
  'meshes/base_link.STL',
  'meshes/pitch_link.STL',
  'meshes/roll_link.STL',
  'meshes/yaw_link.STL',
  'meshes/leftear_pitch_link.STL',
  'meshes/leftear_roll_link.STL',
  'meshes/rightear_pitch_link.STL',
  'meshes/rightear_roll_link.STL',
];

for (const relativePath of modelFiles) {
  const info = await lstat(resolve(webRoot, 'public/model', relativePath));
  assert.ok(info.isFile(), `缺少模型文件：${relativePath}`);
  assert.ok(!info.isSymbolicLink(), `模型文件不能是外部符号链接：${relativePath}`);
}

console.log(`验证完成：${library.summary.actionCount} 个标签，${library.summary.clipCount} 个 BVH，${checkedMotionFrames} 个动作帧，${library.summary.emoteActionCount} 套表情，${checkedEmoteFrames} 张 PNG，${library.summary.audioActionCount} 段音频，${library.summary.documentedAudioRuleCount} 条文档声音规定。`);
