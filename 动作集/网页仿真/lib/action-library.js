import { createReadStream } from 'node:fs';
import {
  lstat,
  readFile,
  readdir,
  realpath,
  stat,
} from 'node:fs/promises';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { lottieMetadata, validateLottieAnimationData } from '../src/emote-timing.js';

const WEB_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const ACTION_ROOT = resolve(WEB_ROOT, '..');
export const AUDIO_TIMING_PATH = resolve(WEB_ROOT, 'audio-timing.json');
export const LOTTIE_CATALOG_PATH = resolve(ACTION_ROOT, 'lottie-expression-mapping.json');
export const SHARED_LOTTIE_ROOT = resolve(ACTION_ROOT, '..', '邦布面部表情Lottie动画');

const ACTION_CODE = /^M\d+U[01]I[01]E[01]$/;

function frameStart(fileName) {
  const match = fileName.match(/(?:第)?(\d+)\s*[~～]/);
  return match ? Number(match[1]) : 0;
}

function byPlaybackOrder(left, right) {
  return frameStart(left) - frameStart(right)
    || left.localeCompare(right, 'zh-CN', { numeric: true });
}

function labelFromLottieFile(file) {
  const label = file
    .replace(/\.json$/i, '')
    .replace(/^M\d+-U[01]-I[01]-E[01]\s*/i, '')
    .replace(/(?:表情动画|动画表情)/g, '')
    .trim()
    .replace(/^[（(]\s*/, '')
    .replace(/\s*[）)]$/, '')
    .trim();
  return label || null;
}

async function readJson(path, label) {
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch (error) {
    throw new Error(`${label} 读取失败：${error.message}`);
  }
}

function assertCatalogTiming(timing) {
  if (timing?.authority !== 'bvh_frame'
      || timing.autoplay !== false
      || timing.frame_ranges !== 'inclusive') {
    throw new Error(
      'Lottie catalog timing 必须为 authority=bvh_frame、autoplay=false、frame_ranges=inclusive',
    );
  }
}

function assertClip(sourceId, clipName, clip, frameCount) {
  if (!Array.isArray(clip) || clip.length !== 2
      || !Number.isInteger(clip[0]) || !Number.isInteger(clip[1])
      || clip[0] < 0 || clip[1] < clip[0] || clip[1] >= frameCount) {
    throw new Error(`Lottie catalog 的 ${sourceId}/${clipName} 帧区间无效`);
  }
}

function assertRule(code, phase, rule, sources) {
  const [start, end] = rule?.local_bvh_frames ?? [];
  if (!Number.isInteger(start) || start < 0
      || !(end === null || (Number.isInteger(end) && end >= start))) {
    throw new Error(`${code}/${phase} 的 local_bvh_frames 无效`);
  }
  if (!['hold', 'source_time', 'fit'].includes(rule.playback)) {
    throw new Error(`${code}/${phase} 的 playback 无效：${rule.playback}`);
  }
  const source = sources.get(rule.source);
  if (!source) throw new Error(`${code}/${phase} 引用了未知 Lottie 源 ${rule.source}`);
  if (!source.clips[rule.clip]) {
    throw new Error(`${code}/${phase} 引用了未知 Lottie 片段 ${rule.source}/${rule.clip}`);
  }
}

export async function readLottieCatalog(actionRoot = ACTION_ROOT) {
  const catalogPath = resolve(actionRoot, 'lottie-expression-mapping.json');
  const catalog = await readJson(catalogPath, 'Lottie catalog');
  if (catalog.schema_version !== 1) {
    throw new Error(`不支持的 Lottie catalog schema_version：${catalog.schema_version}`);
  }
  assertCatalogTiming(catalog.timing);
  if (!catalog.sources || typeof catalog.sources !== 'object' || Array.isArray(catalog.sources)) {
    throw new Error('Lottie catalog 缺少 sources');
  }
  if (!catalog.actions || typeof catalog.actions !== 'object' || Array.isArray(catalog.actions)) {
    throw new Error('Lottie catalog 缺少 actions');
  }

  const configuredRoot = resolve(actionRoot, catalog.source_root ?? '');
  const allowedRoot = resolve(actionRoot, '..', '邦布面部表情Lottie动画');
  if (configuredRoot !== allowedRoot) {
    throw new Error('Lottie catalog source_root 必须指向动作集同级的邦布面部表情Lottie动画');
  }
  const sourceRoot = await realpath(configuredRoot);
  if (sourceRoot !== await realpath(allowedRoot)) {
    throw new Error('Lottie catalog source_root 解析后越界');
  }

  const sources = new Map();
  for (const [id, configured] of Object.entries(catalog.sources)) {
    if (!/^[a-z][a-z0-9_-]*$/.test(id)) throw new Error(`Lottie 源 ID 无效：${id}`);
    if (typeof configured?.file !== 'string' || extname(configured.file).toLowerCase() !== '.json') {
      throw new Error(`Lottie 源 ${id} 必须引用 JSON`);
    }

    const filePath = resolve(sourceRoot, configured.file);
    if (!filePath.startsWith(`${sourceRoot}${sep}`)) {
      throw new Error(`Lottie 源 ${id} 路径越界`);
    }
    const info = await lstat(filePath);
    if (!info.isFile() || info.isSymbolicLink()) {
      throw new Error(`Lottie 源 ${id} 必须是普通本地 JSON`);
    }
    const resolvedFile = await realpath(filePath);
    if (!resolvedFile.startsWith(`${sourceRoot}${sep}`)) {
      throw new Error(`Lottie 源 ${id} 解析后越界`);
    }

    const animationData = await readJson(resolvedFile, `Lottie 源 ${id}`);
    const errors = validateLottieAnimationData(animationData);
    if (errors.length) throw new Error(`Lottie 源 ${id} 无效：${errors.join('；')}`);
    if ((animationData.assets ?? []).some((asset) => asset?.p || asset?.u)) {
      throw new Error(`Lottie 源 ${id} 含外部资源，审阅器只允许自包含 JSON`);
    }

    const metadata = lottieMetadata(animationData);
    const clips = configured.clips ?? {};
    for (const [clipName, clip] of Object.entries(clips)) {
      assertClip(id, clipName, clip, metadata.frameCount);
    }
    sources.set(id, {
      id,
      label: configured.label ?? id,
      file: configured.file,
      filePath: resolvedFile,
      clips,
      metadata,
      url: `/lottie-assets/${encodeURIComponent(id)}`,
    });
  }

  for (const [code, profile] of Object.entries(catalog.actions)) {
    if (!ACTION_CODE.test(code)) throw new Error(`Lottie catalog 动作码无效：${code}`);
    if (!profile?.phases || typeof profile.phases !== 'object' || Array.isArray(profile.phases)) {
      throw new Error(`${code} 的 Lottie profile 缺少 phases`);
    }
    for (const [phase, rules] of Object.entries(profile.phases)) {
      if (!Array.isArray(rules) || rules.length === 0) {
        throw new Error(`${code}/${phase} 必须至少包含一条 Lottie rule`);
      }
      rules.forEach((rule) => assertRule(code, phase, rule, sources));
    }
    for (const phase of Object.values(profile.clip_phases ?? {})) {
      const normalized = phase === 'once' && profile.phases.single ? 'single'
        : phase === 'single' && profile.phases.once ? 'once'
          : phase;
      if (!profile.phases[normalized]) {
        throw new Error(`${code} 的 clip_phases 引用了未知阶段 ${phase}`);
      }
    }
  }

  return {
    schemaVersion: catalog.schema_version,
    timing: catalog.timing,
    sourceRoot,
    sources,
    actions: catalog.actions,
  };
}

function catalogEmote(catalog, code) {
  const profile = catalog.actions[code];
  if (!profile) return null;
  const sourceIds = new Set();
  for (const rules of Object.values(profile.phases)) {
    rules.forEach((rule) => sourceIds.add(rule.source));
  }
  return {
    kind: 'lottie-profile',
    profile,
    timing: catalog.timing,
    sources: [...sourceIds].map((id) => {
      const {
        filePath,
        ...source
      } = catalog.sources.get(id);
      return source;
    }),
  };
}

function assertRepeatingLoopProfiles(code, emote, clipFiles) {
  if (emote?.kind !== 'lottie-profile' || code === 'M3U0I0E0') return;
  const loopIndexes = clipFiles.length === 2
    ? [1]
    : clipFiles.slice(1, -1).map((_, index) => index + 1);
  for (const index of loopIndexes) {
    const clipFile = clipFiles[index];
    const phase = emote.profile.clip_phases?.[clipFile] ?? 'loop';
    const rules = emote.profile.phases[phase];
    const rule = rules?.[0];
    if (rules?.length !== 1
        || rule?.local_bvh_frames?.[0] !== 0
        || rule?.local_bvh_frames?.[1] !== null
        || rule?.playback !== 'source_time'
        || ['enter', 'exit', 'end'].includes(rule?.clip)) {
      throw new Error(
        `${code}/${phase} 必须用单一 source_time 规则覆盖整个循环，且不得播放边界 clip`,
      );
    }
  }
}

export async function findEmote(actionRoot, code) {
  const emoteDirectory = resolve(actionRoot, code, 'EMOTE');
  let entries;
  try {
    entries = await readdir(emoteDirectory, { withFileTypes: true });
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }

  const jsonFiles = entries
    .filter((item) => item.isFile() && extname(item.name).toLowerCase() === '.json')
    .map((item) => item.name)
    .sort((left, right) => left.localeCompare(right, 'zh-CN', { numeric: true }));
  const hasMapping = jsonFiles.includes('expression_mapping.json');
  const lottieFiles = jsonFiles.filter((file) => file !== 'expression_mapping.json');

  if (hasMapping && lottieFiles.length) {
    throw new Error(
      `${code}/EMOTE 不能同时包含 expression_mapping.json 与顶层 Lottie JSON：${lottieFiles.join('、')}`,
    );
  }
  if (lottieFiles.length > 1) {
    throw new Error(`${code}/EMOTE 存在多个顶层 Lottie JSON：${lottieFiles.join('、')}`);
  }

  const assetBaseUrl = `/emote-assets/${encodeURIComponent(code)}/`;
  if (hasMapping) {
    const file = 'expression_mapping.json';
    return {
      kind: 'png-sequence',
      file,
      url: `${assetBaseUrl}${file}`,
      mappingUrl: `${assetBaseUrl}${file}`,
      assetBaseUrl,
      metadata: null,
    };
  }
  if (!lottieFiles.length) return null;

  const file = lottieFiles[0];
  const animationData = await readJson(
    resolve(emoteDirectory, file),
    `${code}/EMOTE/${file}`,
  );
  const errors = validateLottieAnimationData(animationData);
  if (errors.length) {
    throw new Error(`${code}/EMOTE/${file} 不是有效 Lottie：${errors.join('；')}`);
  }

  return {
    kind: 'lottie',
    file,
    label: labelFromLottieFile(file),
    url: `${assetBaseUrl}${encodeURIComponent(file)}`,
    assetBaseUrl,
    metadata: lottieMetadata(animationData),
  };
}

async function findAudio(actionRoot, code, rule) {
  const musicDirectory = resolve(actionRoot, code, 'MUSIC');
  try {
    const fileNames = (await readdir(musicDirectory, { withFileTypes: true }))
      .filter((item) => item.isFile() && extname(item.name).toLowerCase() === '.mp3')
      .map((item) => item.name)
      .sort((left, right) => left.localeCompare(right, 'zh-CN', { numeric: true }));
    if (fileNames.length > 1) {
      throw new Error(`${code}/MUSIC 中存在多个 MP3，无法确定动作对应音频`);
    }
    if (rule?.enabled === false) {
      if (fileNames.length) throw new Error(`${code} 的文档规定为无音频，但 MUSIC 中存在 MP3`);
      return null;
    }
    const file = fileNames[0];
    return file ? {
      file,
      name: file.replace(/\.mp3$/i, ''),
      url: `/audio-assets/${encodeURIComponent(code)}/${encodeURIComponent(file)}`,
      startFrame: rule?.start_frame ?? 0,
      timingSpecified: Number.isInteger(rule?.start_frame),
      triggerAction: rule?.trigger_action ?? code,
    } : null;
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

export async function readActionLibrary(actionRoot = ACTION_ROOT) {
  const entries = await readdir(actionRoot, { withFileTypes: true });
  const audioTiming = JSON.parse(await readFile(AUDIO_TIMING_PATH, 'utf8'));
  const lottieCatalog = await readLottieCatalog(actionRoot);
  const actions = [];

  for (const entry of entries) {
    if (!entry.isDirectory() || !ACTION_CODE.test(entry.name)) continue;

    const motionDirectory = resolve(actionRoot, entry.name, 'MOTION');
    let fileNames = [];
    try {
      fileNames = (await readdir(motionDirectory, { withFileTypes: true }))
        .filter((item) => item.isFile() && extname(item.name).toLowerCase() === '.bvh')
        .map((item) => item.name)
        .sort(byPlaybackOrder);
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }

    if (fileNames.length === 0) continue;
    const audioRule = audioTiming.rules?.[entry.name] ?? null;
    const emote = catalogEmote(lottieCatalog, entry.name)
      ?? await findEmote(actionRoot, entry.name);
    assertRepeatingLoopProfiles(entry.name, emote, fileNames);
    actions.push({
      code: entry.name,
      label: lottieCatalog.actions[entry.name]?.label ?? emote?.label ?? null,
      emote,
      audio: await findAudio(actionRoot, entry.name, audioRule),
      audioRule,
      clips: fileNames.map((file) => ({
        file,
        name: file.replace(/\.bvh$/i, ''),
        url: `/action-assets/${encodeURIComponent(entry.name)}/${encodeURIComponent(file)}`,
        startFrame: frameStart(file),
      })),
    });
  }

  actions.sort((left, right) => left.code.localeCompare(right.code, 'en', { numeric: true }));
  const missingProfiles = actions.filter(
    (action) => !['lottie-profile', 'lottie'].includes(action.emote?.kind),
  );
  if (missingProfiles.length) {
    throw new Error(
      `以下可播放动作缺少 Lottie 表情：${missingProfiles.map(({ code }) => code).join('、')}`,
    );
  }
  const referenceAction = actions.find((action) => action.code === 'M4U0I0E1');
  const referenceClip = referenceAction?.clips.find((clip) => /渐入/.test(clip.file))
    ?? referenceAction?.clips[0]
    ?? actions[0]?.clips[0]
    ?? null;

  return {
    actions,
    audioTimingSource: audioTiming.source,
    lottieCatalog: {
      schemaVersion: lottieCatalog.schemaVersion,
      timing: lottieCatalog.timing,
      sourceCount: lottieCatalog.sources.size,
      profileCount: Object.keys(lottieCatalog.actions).length,
    },
    referenceUrl: referenceClip?.url ?? null,
    summary: {
      actionCount: actions.length,
      clipCount: actions.reduce((total, action) => total + action.clips.length, 0),
      emoteActionCount: actions.filter((action) => action.emote).length,
      audioActionCount: actions.filter((action) => action.audio).length,
      timedAudioActionCount: actions.filter((action) => action.audio?.timingSpecified).length,
      documentedAudioRuleCount: actions.filter((action) => action.audioRule).length,
      lottieProfileActionCount: actions.filter((action) => action.emote?.kind === 'lottie-profile').length,
    },
  };
}

function sendJson(response, statusCode, payload) {
  const body = `${JSON.stringify(payload)}\n`;
  response.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  response.end(body);
}

async function serveFile(request, response, filePath, contentType, cacheControl) {
  try {
    const info = await stat(filePath);
    if (!info.isFile()) throw new Error('not a file');
    response.writeHead(200, {
      'Content-Type': contentType,
      'Content-Length': info.size,
      'Cache-Control': cacheControl,
      'X-Content-Type-Options': 'nosniff',
    });
    if (request.method === 'HEAD') response.end();
    else createReadStream(filePath).pipe(response);
  } catch {
    sendJson(response, 404, { error: '找不到资源' });
  }
}

async function serveBvh(request, response, pathname, actionRoot) {
  const encodedParts = pathname.slice('/action-assets/'.length).split('/');
  if (encodedParts.length !== 2) return false;

  let code;
  let fileName;
  try {
    [code, fileName] = encodedParts.map(decodeURIComponent);
  } catch {
    sendJson(response, 400, { error: '资源路径编码无效' });
    return true;
  }

  if (!ACTION_CODE.test(code) || fileName.includes('/') || fileName.includes('\\')
      || extname(fileName).toLowerCase() !== '.bvh') {
    sendJson(response, 400, { error: '资源路径无效' });
    return true;
  }

  const motionDirectory = resolve(actionRoot, code, 'MOTION');
  const filePath = resolve(motionDirectory, fileName);
  if (!filePath.startsWith(`${motionDirectory}${sep}`)) {
    sendJson(response, 400, { error: '资源路径越界' });
    return true;
  }

  await serveFile(request, response, filePath, 'text/plain; charset=utf-8', 'no-store');
  return true;
}

async function serveAudio(request, response, pathname, actionRoot) {
  const encodedParts = pathname.slice('/audio-assets/'.length).split('/');
  if (encodedParts.length !== 2) return false;

  let code;
  let fileName;
  try {
    [code, fileName] = encodedParts.map(decodeURIComponent);
  } catch {
    sendJson(response, 400, { error: '音频资源路径编码无效' });
    return true;
  }

  if (!ACTION_CODE.test(code) || fileName.includes('/') || fileName.includes('\\')
      || extname(fileName).toLowerCase() !== '.mp3') {
    sendJson(response, 400, { error: '音频资源路径无效' });
    return true;
  }

  const musicDirectory = resolve(actionRoot, code, 'MUSIC');
  const filePath = resolve(musicDirectory, fileName);
  if (!filePath.startsWith(`${musicDirectory}${sep}`)) {
    sendJson(response, 400, { error: '音频资源路径越界' });
    return true;
  }

  try {
    const info = await stat(filePath);
    if (!info.isFile()) throw new Error('not a file');
    const rangeMatch = request.headers.range?.match(/^bytes=(\d*)-(\d*)$/);
    let start = 0;
    let end = info.size - 1;
    let statusCode = 200;

    if (request.headers.range && !rangeMatch) {
      response.writeHead(416, { 'Content-Range': `bytes */${info.size}` });
      response.end();
      return true;
    }
    if (rangeMatch) {
      if (!rangeMatch[1] && rangeMatch[2]) {
        const suffixLength = Number(rangeMatch[2]);
        start = Math.max(0, info.size - suffixLength);
      } else {
        start = Number(rangeMatch[1]);
        end = rangeMatch[2] ? Number(rangeMatch[2]) : end;
      }
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)
          || start < 0 || end < start || start >= info.size) {
        response.writeHead(416, { 'Content-Range': `bytes */${info.size}` });
        response.end();
        return true;
      }
      end = Math.min(end, info.size - 1);
      statusCode = 206;
    }

    const headers = {
      'Content-Type': 'audio/mpeg',
      'Content-Length': end - start + 1,
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'public, max-age=3600',
      'X-Content-Type-Options': 'nosniff',
    };
    if (statusCode === 206) headers['Content-Range'] = `bytes ${start}-${end}/${info.size}`;
    response.writeHead(statusCode, headers);
    if (request.method === 'HEAD') response.end();
    else createReadStream(filePath, { start, end }).pipe(response);
  } catch {
    sendJson(response, 404, { error: '找不到音频资源' });
  }
  return true;
}

async function serveEmote(request, response, pathname, actionRoot) {
  const encodedParts = pathname.slice('/emote-assets/'.length).split('/');
  let parts;
  try {
    parts = encodedParts.map(decodeURIComponent);
  } catch {
    sendJson(response, 400, { error: '表情资源路径编码无效' });
    return true;
  }

  const [code, directoryOrFile, nestedFile] = parts;
  if (!ACTION_CODE.test(code ?? '')) {
    sendJson(response, 400, { error: '表情资源路径无效' });
    return true;
  }

  const emote = await findEmote(actionRoot, code);
  const isLottie = emote?.kind === 'lottie'
    && parts.length === 2
    && directoryOrFile === emote.file;
  const isMapping = emote?.kind === 'png-sequence'
    && parts.length === 2
    && directoryOrFile === emote.file;
  const isFrame = emote?.kind === 'png-sequence'
    && parts.length === 3
    && directoryOrFile === 'source_frames'
    && nestedFile
    && !nestedFile.includes('/')
    && !nestedFile.includes('\\')
    && extname(nestedFile).toLowerCase() === '.png';
  if (!isLottie && !isMapping && !isFrame) {
    sendJson(response, 400, { error: '表情资源路径无效' });
    return true;
  }

  const emoteDirectory = resolve(actionRoot, code, 'EMOTE');
  const filePath = isLottie || isMapping
    ? resolve(emoteDirectory, emote.file)
    : resolve(emoteDirectory, 'source_frames', nestedFile);
  if (!filePath.startsWith(`${emoteDirectory}${sep}`)) {
    sendJson(response, 400, { error: '表情资源路径越界' });
    return true;
  }

  await serveFile(
    request,
    response,
    filePath,
    isLottie || isMapping ? 'application/json; charset=utf-8' : 'image/png',
    isLottie || isMapping ? 'no-store' : 'public, max-age=3600',
  );
  return true;
}

async function serveSharedLottie(request, response, pathname, actionRoot) {
  const encodedId = pathname.slice('/lottie-assets/'.length);
  let id;
  try {
    id = decodeURIComponent(encodedId);
  } catch {
    sendJson(response, 400, { error: '共享 Lottie 资源路径编码无效' });
    return true;
  }
  if (!/^[a-z][a-z0-9_-]*$/.test(id) || encodedId.includes('/')) {
    sendJson(response, 400, { error: '共享 Lottie 资源路径无效' });
    return true;
  }

  const catalog = await readLottieCatalog(actionRoot);
  const source = catalog.sources.get(id);
  if (!source) {
    sendJson(response, 404, { error: '找不到共享 Lottie 资源' });
    return true;
  }
  await serveFile(
    request,
    response,
    source.filePath,
    'application/json; charset=utf-8',
    'no-store',
  );
  return true;
}

export function createActionMiddleware(actionRoot = ACTION_ROOT) {
  return async function actionMiddleware(request, response, next) {
    if (!['GET', 'HEAD'].includes(request.method ?? 'GET')) return next();

    const pathname = new URL(request.url ?? '/', 'http://localhost').pathname;
    try {
      if (pathname === '/api/actions') {
        sendJson(response, 200, await readActionLibrary(actionRoot));
        return;
      }
      if (pathname.startsWith('/action-assets/')) {
        if (await serveBvh(request, response, pathname, actionRoot)) return;
      }
      if (pathname.startsWith('/audio-assets/')) {
        if (await serveAudio(request, response, pathname, actionRoot)) return;
      }
      if (pathname.startsWith('/emote-assets/')) {
        if (await serveEmote(request, response, pathname, actionRoot)) return;
      }
      if (pathname.startsWith('/lottie-assets/')) {
        if (await serveSharedLottie(request, response, pathname, actionRoot)) return;
      }
    } catch (error) {
      sendJson(response, 500, { error: `动作库读取失败：${error.message}` });
      return;
    }
    next();
  };
}
