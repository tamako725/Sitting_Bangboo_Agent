import { createReadStream } from 'node:fs';
import { readFile, readdir, stat } from 'node:fs/promises';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const WEB_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const ACTION_ROOT = resolve(WEB_ROOT, '..');
export const AUDIO_TIMING_PATH = resolve(WEB_ROOT, 'audio-timing.json');

const ACTION_CODE = /^M\d+U[01]I[01]E[01]$/;

function frameStart(fileName) {
  const match = fileName.match(/(?:第)?(\d+)\s*[~～]/);
  return match ? Number(match[1]) : 0;
}

function byPlaybackOrder(left, right) {
  return frameStart(left) - frameStart(right)
    || left.localeCompare(right, 'zh-CN', { numeric: true });
}

async function findEmote(actionRoot, code) {
  const mappingPath = resolve(actionRoot, code, 'EMOTE', 'expression_mapping.json');
  try {
    if (!(await stat(mappingPath)).isFile()) return null;
    return {
      mappingUrl: `/emote-assets/${encodeURIComponent(code)}/expression_mapping.json`,
      assetBaseUrl: `/emote-assets/${encodeURIComponent(code)}/`,
    };
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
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
    } : null;
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

export async function readActionLibrary(actionRoot = ACTION_ROOT) {
  const entries = await readdir(actionRoot, { withFileTypes: true });
  const audioTiming = JSON.parse(await readFile(AUDIO_TIMING_PATH, 'utf8'));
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
    actions.push({
      code: entry.name,
      emote: await findEmote(actionRoot, entry.name),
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
  const referenceAction = actions.find((action) => action.code === 'M4U0I0E1');
  const referenceClip = referenceAction?.clips.find((clip) => /渐入/.test(clip.file))
    ?? referenceAction?.clips[0]
    ?? actions[0]?.clips[0]
    ?? null;

  return {
    actions,
    audioTimingSource: audioTiming.source,
    referenceUrl: referenceClip?.url ?? null,
    summary: {
      actionCount: actions.length,
      clipCount: actions.reduce((total, action) => total + action.clips.length, 0),
      emoteActionCount: actions.filter((action) => action.emote).length,
      audioActionCount: actions.filter((action) => action.audio).length,
      timedAudioActionCount: actions.filter((action) => action.audio?.timingSpecified).length,
      documentedAudioRuleCount: actions.filter((action) => action.audioRule).length,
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
  const isMapping = parts.length === 2 && directoryOrFile === 'expression_mapping.json';
  const isFrame = parts.length === 3
    && directoryOrFile === 'source_frames'
    && nestedFile
    && !nestedFile.includes('/')
    && !nestedFile.includes('\\')
    && extname(nestedFile).toLowerCase() === '.png';
  if (!ACTION_CODE.test(code ?? '') || (!isMapping && !isFrame)) {
    sendJson(response, 400, { error: '表情资源路径无效' });
    return true;
  }

  const emoteDirectory = resolve(actionRoot, code, 'EMOTE');
  const filePath = isMapping
    ? resolve(emoteDirectory, 'expression_mapping.json')
    : resolve(emoteDirectory, 'source_frames', nestedFile);
  if (!filePath.startsWith(`${emoteDirectory}${sep}`)) {
    sendJson(response, 400, { error: '表情资源路径越界' });
    return true;
  }

  await serveFile(
    request,
    response,
    filePath,
    isMapping ? 'application/json; charset=utf-8' : 'image/png',
    isMapping ? 'no-store' : 'public, max-age=3600',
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
    } catch (error) {
      sendJson(response, 500, { error: `动作库读取失败：${error.message}` });
      return;
    }
    next();
  };
}
