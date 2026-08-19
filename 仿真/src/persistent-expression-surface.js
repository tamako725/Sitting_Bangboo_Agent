const DEFAULT_VALIDATION_WIDTH = 160;
const DEFAULT_VALIDATION_HEIGHT = 66;
const DEFAULT_MIN_RGB_SUM = 48;
const DEFAULT_MIN_VISIBLE_PIXELS = 8;
const SLOW_COMMIT_MS = 16;

export function hasVisibleExpressionPixels(
  pixels,
  {
    minRgbSum = DEFAULT_MIN_RGB_SUM,
    minVisiblePixels = DEFAULT_MIN_VISIBLE_PIXELS,
  } = {},
) {
  if (!pixels?.data || pixels.data.length < 4) return false;
  let visiblePixels = 0;
  for (let index = 0; index < pixels.data.length; index += 4) {
    const rgb = pixels.data[index]
      + pixels.data[index + 1]
      + pixels.data[index + 2];
    if (pixels.data[index + 3] > 0 && rgb >= minRgbSum) {
      visiblePixels += 1;
      if (visiblePixels >= minVisiblePixels) return true;
    }
  }
  return false;
}

export class PersistentExpressionSurface {
  constructor(canvas, {
    validationWidth = DEFAULT_VALIDATION_WIDTH,
    validationHeight = DEFAULT_VALIDATION_HEIGHT,
    onDiagnostic = null,
  } = {}) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d', { alpha: false });
    this.stagingCanvas = document.createElement('canvas');
    this.stagingCanvas.width = canvas.width;
    this.stagingCanvas.height = canvas.height;
    this.stagingContext = this.stagingCanvas.getContext('2d', { alpha: false });
    this.retainedCanvas = document.createElement('canvas');
    this.retainedCanvas.width = canvas.width;
    this.retainedCanvas.height = canvas.height;
    this.retainedContext = this.retainedCanvas.getContext('2d', { alpha: false });
    this.validationCanvas = document.createElement('canvas');
    this.validationCanvas.width = validationWidth;
    this.validationCanvas.height = validationHeight;
    this.validationContext = this.validationCanvas.getContext('2d', {
      alpha: false,
      willReadFrequently: true,
    });
    this.currentKey = null;
    this.lastAcceptedKey = null;
    this.lastRejectedKey = null;
    this.acceptedFrames = 0;
    this.rejectedFrames = 0;
    this.hasValidFrame = false;
    this.lastCommitMs = null;
    this.maximumCommitMs = 0;
    this.slowCommits = 0;
    this.lastCommitError = null;
    this.contextLost = false;
    this.contextLosses = 0;
    this.contextRestores = 0;
    this.onDiagnostic = onDiagnostic;
    this._paintBlack(this.stagingContext, this.canvas.width, this.canvas.height);
    this._paintBlack(this.retainedContext, this.canvas.width, this.canvas.height);
    this._paintBlack(this.context, this.canvas.width, this.canvas.height);
    this.canvas.addEventListener('contextlost', (event) => {
      event.preventDefault();
      this.contextLost = true;
      this.contextLosses += 1;
      this.currentKey = null;
      this._diagnose('canvas_context_lost', this.snapshot());
    });
    this.canvas.addEventListener('contextrestored', () => {
      this.contextRestores += 1;
      this.contextLost = false;
      this.context = this.canvas.getContext('2d', { alpha: false });
      this.currentKey = null;
      if (this.hasValidFrame) this._restoreRetainedFrame();
      this._diagnose('canvas_context_restored', this.snapshot());
    });
  }

  showCanvas(surface, key) {
    return this.commit(surface, key);
  }

  showImage(image, key) {
    if (!image) return false;
    if (image.complete && image.naturalWidth) return this.commit(image, key);
    image.addEventListener('load', () => this.commit(image, key), { once: true });
    return false;
  }

  commit(surface, key) {
    if (!surface || key === this.currentKey) return key === this.currentKey;
    if (this.contextLost) return false;
    const began = performance.now();
    try {
      // Compose the complete candidate away from the visible panel. The
      // retained canvas is never touched until the candidate has passed the
      // pixel check and reached the front buffer successfully.
      this._paintBlack(
        this.stagingContext,
        this.stagingCanvas.width,
        this.stagingCanvas.height,
      );
      this.stagingContext.drawImage(
        surface,
        0,
        0,
        this.stagingCanvas.width,
        this.stagingCanvas.height,
      );
    } catch (error) {
      this._reject(key, error, began);
      return false;
    }
    if (!this.isValid(this.stagingCanvas)) {
      this.lastRejectedKey = key;
      this.rejectedFrames += 1;
      this.lastCommitError = null;
      this._recordCommitDuration(began);
      this._diagnose('black_frame_rejected', this.snapshot());
      return false;
    }

    try {
      // This is the only write to the visible canvas. `copy` replaces the
      // complete frame in one draw without exposing an intermediate clear.
      this._copyToFront(this.stagingCanvas);
    } catch (error) {
      this._reject(key, error, began);
      return false;
    }

    // Keep the accepted offscreen frame intact for Canvas context recovery;
    // the previous retained frame becomes the next disposable staging buffer.
    [this.stagingCanvas, this.retainedCanvas] = [
      this.retainedCanvas,
      this.stagingCanvas,
    ];
    [this.stagingContext, this.retainedContext] = [
      this.retainedContext,
      this.stagingContext,
    ];
    this.currentKey = key;
    this.lastAcceptedKey = key;
    this.acceptedFrames += 1;
    this.hasValidFrame = true;
    this.lastCommitError = null;
    this._recordCommitDuration(began);
    return true;
  }

  isValid(surface) {
    const { width, height } = this.validationCanvas;
    try {
      this._paintBlack(this.validationContext, width, height);
      this.validationContext.drawImage(surface, 0, 0, width, height);
      const valid = hasVisibleExpressionPixels(
        this.validationContext.getImageData(0, 0, width, height),
      );
      this.lastValidationError = null;
      return valid;
    } catch (error) {
      // A transient Firefox Canvas/GPU readback failure must not replace the
      // last valid face. The next independently clocked frame will retry.
      this.lastValidationError = `${error.name}: ${error.message}`;
      return false;
    }
  }

  clear() {
    // Deliberately retain the front buffer. Agent gaps, failed loads and page
    // renderer stalls must never expose the black physical panel after the
    // first valid expression has been committed.
    if (!this.hasValidFrame) {
      this._paintBlack(this.context, this.canvas.width, this.canvas.height);
    }
    this._diagnose(
      'clear_retained',
      { ...this.snapshot(), retained: this.hasValidFrame },
    );
  }

  snapshot() {
    return {
      hasValidFrame: this.hasValidFrame,
      currentKey: this.currentKey,
      lastAcceptedKey: this.lastAcceptedKey,
      lastRejectedKey: this.lastRejectedKey,
      acceptedFrames: this.acceptedFrames,
      rejectedFrames: this.rejectedFrames,
      lastValidationError: this.lastValidationError ?? null,
      lastCommitError: this.lastCommitError,
      lastCommitMs: this.lastCommitMs,
      maximumCommitMs: this.maximumCommitMs,
      slowCommits: this.slowCommits,
      contextLost: this.contextLost,
      contextLosses: this.contextLosses,
      contextRestores: this.contextRestores,
      bufferSize: `${this.canvas.width}x${this.canvas.height}`,
    };
  }

  _copyToFront(surface) {
    this.context.save();
    try {
      this.context.setTransform(1, 0, 0, 1, 0, 0);
      this.context.globalAlpha = 1;
      this.context.globalCompositeOperation = 'copy';
      this.context.drawImage(surface, 0, 0, this.canvas.width, this.canvas.height);
    } finally {
      this.context.restore();
    }
  }

  _restoreRetainedFrame() {
    try {
      this._copyToFront(this.retainedCanvas);
      this.currentKey = this.lastAcceptedKey;
      this.lastCommitError = null;
    } catch (error) {
      this.currentKey = null;
      this.lastCommitError = `${error.name}: ${error.message}`;
    }
  }

  _reject(key, error, began) {
    this.lastRejectedKey = key;
    this.rejectedFrames += 1;
    this.lastCommitError = `${error.name}: ${error.message}`;
    this._recordCommitDuration(began);
    this._diagnose('frame_commit_failed', this.snapshot());
  }

  _diagnose(event, details) {
    try {
      this.onDiagnostic?.(event, details);
    } catch (error) {
      console.error('Expression diagnostic callback failed', error);
    }
  }

  _recordCommitDuration(began) {
    const duration = performance.now() - began;
    this.lastCommitMs = Number(duration.toFixed(3));
    this.maximumCommitMs = Math.max(this.maximumCommitMs, this.lastCommitMs);
    if (duration >= SLOW_COMMIT_MS) this.slowCommits += 1;
  }

  _paintBlack(context, width, height) {
    context.globalAlpha = 1;
    context.fillStyle = '#000';
    context.fillRect(0, 0, width, height);
  }
}
