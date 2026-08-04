import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { after, before, test } from 'node:test';
import {
  createActionMiddleware,
  readActionLibrary,
} from '../lib/action-library.js';
import {
  lottieFrameForBvhFrame,
  lottiePhaseForClip,
  lottieSourceFrameForRule,
  resolveLottieProfileFrame,
} from '../src/emote-timing.js';

const source = {
  id: 'normal',
  label: '常态',
  clips: {
    still: [0, 0],
    cycle: [10, 20],
  },
  metadata: {
    sourceFps: 25,
    frameCount: 100,
  },
};

test('direct Lottie uses the clip global offset and holds its final frame', () => {
  assert.equal(lottieFrameForBvhFrame(0, 141), 0);
  assert.equal(lottieFrameForBvhFrame(140, 141), 140);
  assert.equal(lottieFrameForBvhFrame(250, 141), 140);
  assert.equal(lottieFrameForBvhFrame(0, 203, 113), 113);
  assert.equal(lottieFrameForBvhFrame(60, 203, 113), 173);
  assert.equal(lottieFrameForBvhFrame(30, 203, 173), 202);
});

test('profile playback supports hold, source_time and fit', () => {
  const active = {
    bvhFps: 25,
    bvhFrameCount: 21,
  };
  assert.equal(lottieSourceFrameForRule({
    local_bvh_frames: [0, null],
    clip: 'still',
    playback: 'hold',
  }, source, { ...active, bvhFrame: 20 }), 0);
  assert.equal(lottieSourceFrameForRule({
    local_bvh_frames: [0, null],
    clip: 'cycle',
    playback: 'source_time',
  }, source, { ...active, bvhFrame: 11 }), 10);
  assert.equal(lottieSourceFrameForRule({
    local_bvh_frames: [0, 20],
    clip: 'cycle',
    playback: 'fit',
  }, source, { ...active, bvhFrame: 10 }), 15);
  assert.equal(lottieSourceFrameForRule({
    local_bvh_frames: [0, 20],
    clip: 'cycle',
    playback: 'fit',
  }, source, { ...active, bvhFrame: 20 }), 20);
});

test('source_time can continue while a looped BVH frame wraps to zero', () => {
  const serious = {
    ...source,
    id: 'serious',
    clips: { active: [28, 62] },
  };
  const rule = {
    local_bvh_frames: [0, null],
    clip: 'active',
    playback: 'source_time',
  };

  assert.equal(lottieSourceFrameForRule(rule, serious, {
    bvhFrame: 32,
    sourceTimeFrame: 32,
    bvhFps: 24,
    bvhFrameCount: 33,
  }), 61);
  assert.equal(lottieSourceFrameForRule(rule, serious, {
    bvhFrame: 0,
    sourceTimeFrame: 33,
    bvhFps: 24,
    bvhFrameCount: 33,
  }), 62);
});

test('phase resolution supports once/single aliases and explicit clip phases', () => {
  assert.equal(lottiePhaseForClip({
    clip_phases: { 'once.bvh': 'once' },
    phases: { single: [{}] },
  }, {
    clipFile: 'once.bvh',
  }), 'single');
  assert.equal(lottiePhaseForClip({
    clip_phases: { 'single.bvh': 'single' },
    phases: { once: [{}] },
  }, {
    clipFile: 'single.bvh',
  }), 'once');
  assert.equal(lottiePhaseForClip({
    clip_phases: { 'back.bvh': 'back' },
    phases: { front: [{}], back: [{}] },
  }, {
    clipFile: 'back.bvh',
  }), 'back');
});

test('profile frame resolution switches source by the active rule', () => {
  const happy = {
    ...source,
    id: 'happy',
    label: '开心',
    clips: { active: [38, 58] },
  };
  const profile = {
    phases: {
      single: [
        {
          local_bvh_frames: [0, 4],
          source: 'normal',
          clip: 'still',
          playback: 'hold',
        },
        {
          local_bvh_frames: [5, null],
          source: 'happy',
          clip: 'active',
          playback: 'source_time',
        },
      ],
    },
  };
  const sources = new Map([
    ['normal', source],
    ['happy', happy],
  ]);
  assert.equal(resolveLottieProfileFrame(profile, sources, {
    clipFile: 'single.bvh',
    clipIndex: 0,
    clipCount: 1,
    bvhFrame: 4,
    bvhFps: 25,
    bvhFrameCount: 10,
  }).source.id, 'normal');
  const switched = resolveLottieProfileFrame(profile, sources, {
    clipFile: 'single.bvh',
    clipIndex: 0,
    clipCount: 1,
    bvhFrame: 5,
    bvhFps: 25,
    bvhFrameCount: 10,
  });
  assert.equal(switched.source.id, 'happy');
  assert.equal(switched.sourceFrame, 38);
});

let server;
let baseUrl;

before(async () => {
  const middleware = createActionMiddleware();
  server = createServer((request, response) => {
    middleware(request, response, () => {
      response.writeHead(404);
      response.end();
    });
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  baseUrl = `http://127.0.0.1:${port}`;
});

after(async () => {
  await new Promise((resolve, reject) => server.close((error) => (
    error ? reject(error) : resolve()
  )));
});

test('action API returns catalog profiles with only their required shared sources', async () => {
  const library = await readActionLibrary();
  const action = library.actions.find(({ code }) => code === 'M2U0I0E0');
  assert.equal(action.emote.kind, 'lottie-profile');
  assert.deepEqual(
    new Set(action.emote.sources.map(({ id }) => id)),
    new Set(['normal']),
  );
  assert.equal(action.emote.timing.authority, 'bvh_frame');
  assert.equal(action.emote.timing.autoplay, false);
  assert.equal(action.emote.timing.frame_ranges, 'inclusive');
});

test('M1U1I1E1 is a silent single motion with the shared normal profile', async () => {
  const library = await readActionLibrary();
  const action = library.actions.find(({ code }) => code === 'M1U1I1E1');
  assert.equal(action.label, '害羞主动发起');
  assert.deepEqual(
    action.clips.map(({ file }) => file),
    ['邦布M1-U1-I1-E1(害羞主动发起)动画.bvh'],
  );
  assert.equal(action.emote.kind, 'lottie-profile');
  assert.deepEqual(action.emote.sources.map(({ id }) => id), ['normal']);
  assert.equal(action.audio, null);
  assert.deepEqual(action.audioRule, { enabled: false });
});

test('action API exposes the ten replacement animations as direct Lottie', async () => {
  const library = await readActionLibrary();
  const direct = library.actions.filter(({ emote }) => emote?.kind === 'lottie');
  assert.deepEqual(
    direct.map(({ code }) => code),
    [
      'M1U0I1E0', 'M1U0I1E1', 'M2U0I1E0', 'M2U1I1E0',
      'M2U1I1E1', 'M3U1I1E0', 'M3U1I1E1', 'M4U0I0E0',
      'M4U0I0E1', 'M4U0I1E0',
    ],
  );
  assert.deepEqual(
    direct.map(({ label }) => label),
    [
      '温和找人', '主动邀请关注', '温柔回应', '戒备偷看', '慌张害羞',
      '害羞接受', '慌张被摸', '睡觉', '常态循环', '半梦半醒',
    ],
  );
});

test('shared Lottie endpoint serves only catalog-whitelisted source IDs', async () => {
  const valid = await fetch(`${baseUrl}/lottie-assets/normal`);
  assert.equal(valid.status, 200);
  assert.match(valid.headers.get('content-type'), /^application\/json/);
  assert.equal((await valid.json()).fr, 25);

  assert.equal((await fetch(`${baseUrl}/lottie-assets/unknown`)).status, 404);
  assert.equal(
    (await fetch(`${baseUrl}/lottie-assets/%2e%2e%2fsecret.json`)).status,
    400,
  );
});
