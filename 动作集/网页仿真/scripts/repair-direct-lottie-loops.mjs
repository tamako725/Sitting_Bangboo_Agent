import { readFile, readdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT_ROOT = dirname(fileURLToPath(import.meta.url));
const ACTION_ROOT = resolve(SCRIPT_ROOT, '..', '..');
const writeChanges = process.argv.includes('--write');

function opacityKeyframe([time, opacity]) {
  return { t: time, s: [opacity], h: 1 };
}

function replaceOpacityRange(animation, layerName, start, end, points) {
  const matches = animation.layers.filter(({ nm }) => nm === layerName);
  if (matches.length !== 1) {
    throw new Error(`${layerName} 图层数量应为 1，实际为 ${matches.length}`);
  }
  const opacity = matches[0]?.ks?.o;
  if (!opacity || opacity.a !== 1 || !Array.isArray(opacity.k)) {
    throw new Error(`${layerName} 不是可编辑的透明度时间轴`);
  }
  const kept = opacity.k.filter(({ t }) => t < start || t > end);
  opacity.k = [...kept, ...points.map(opacityKeyframe)]
    .sort((left, right) => left.t - right.t);
}

function freezeLayerPositionAcrossLoop(layer, start, end, exitEnd) {
  const position = layer?.ks?.p;
  if (!position || position.a !== 1 || !Array.isArray(position.k)) {
    throw new Error(`${layer?.nm ?? '未知图层'} 不是可编辑的位置时间轴`);
  }
  const before = [...position.k].reverse().find(({ t }) => t <= start);
  const final = [...position.k].reverse().find(({ t }) => t <= exitEnd);
  if (!before?.s || !final?.s) throw new Error(`${layer.nm} 缺少位置关键帧`);
  const point = (time, value) => ({
    i: { x: 0.833, y: 0.833 },
    o: { x: 0.167, y: 0.167 },
    t: time,
    s: [...value],
    to: [0, 0, 0],
    ti: [0, 0, 0],
  });
  const kept = position.k.filter(({ t }) => t < start || t > exitEnd);
  position.k = [
    ...kept,
    point(start, before.s),
    point(end, before.s),
    point(exitEnd - 20, final.s),
    { t: exitEnd, s: [...final.s] },
  ].sort((left, right) => left.t - right.t);
}

const repairs = {
  M2U1I1E0(animation) {
    const closed = [
      [113, 0], [143, 0], [144, 100], [146, 100],
      [147, 0], [173, 0], [203, 0],
    ];
    const serious = [
      [113, 100], [143, 100], [144, 0], [146, 0],
      [147, 100], [173, 100], [178, 100], [179, 0], [203, 0],
    ];
    const normal = [
      [113, 0], [173, 0], [178, 0], [179, 100], [203, 100],
    ];
    for (const side of ['左眼', '右眼']) {
      replaceOpacityRange(animation, `闭眼${side}`, 113, 203, closed);
      replaceOpacityRange(animation, `认真${side}`, 113, 203, serious);
      replaceOpacityRange(animation, `常态${side}`, 113, 203, normal);
      const seriousLayer = animation.layers.find(({ nm }) => nm === `认真${side}`);
      freezeLayerPositionAcrossLoop(seriousLayer, 113, 173, 203);
    }
  },

  M3U1I1E0(animation) {
    const happy = [
      [108, 100], [173, 100], [174, 0], [192, 0],
    ];
    const normal = [
      [108, 0], [173, 0], [174, 100], [192, 100],
    ];
    for (const side of ['左眼', '右眼']) {
      replaceOpacityRange(animation, `开心${side}`, 108, 192, happy);
      replaceOpacityRange(animation, `常态${side}`, 108, 192, normal);
    }
  },

  M4U0I0E1(animation) {
    const closed = [
      [5, 0], [41, 0], [42, 100], [44, 100], [45, 0],
      [83, 0], [84, 100], [86, 100], [87, 0],
      [117, 0], [122, 0],
    ];
    const normal = closed.map(([time, opacity]) => [time, 100 - opacity]);
    for (const side of ['左眼', '右眼']) {
      replaceOpacityRange(animation, `闭眼${side}`, 5, 122, closed);
      replaceOpacityRange(animation, `常态${side}`, 5, 122, normal);
    }
  },
};

for (const [code, repair] of Object.entries(repairs)) {
  const emoteRoot = resolve(ACTION_ROOT, code, 'EMOTE');
  const files = (await readdir(emoteRoot)).filter(
    (name) => name.endsWith('.json') && name !== 'expression_mapping.json',
  );
  if (files.length !== 1) {
    throw new Error(`${code}/EMOTE 应有且仅有一个 direct Lottie`);
  }
  const path = resolve(emoteRoot, files[0]);
  const animation = JSON.parse(await readFile(path, 'utf8'));
  repair(animation);
  if (writeChanges) {
    await writeFile(path, `${JSON.stringify(animation)}\n`, 'utf8');
  }
  console.log(`${writeChanges ? '已修复' : '已验证'} ${code}: ${files[0]}`);
}

if (!writeChanges) {
  console.log('未写入文件；使用 --write 应用修复。');
}
