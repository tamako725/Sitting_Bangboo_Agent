export function timeAtActionFrame(clips, targetFrame) {
  let elapsed = 0;
  for (const clip of clips) {
    const localFrame = targetFrame - clip.startFrame;
    if (localFrame >= 0 && localFrame < clip.motion.frameCount) {
      return elapsed + localFrame / clip.motion.fps;
    }
    elapsed += clip.motion.duration;
  }
  return Number.POSITIVE_INFINITY;
}
