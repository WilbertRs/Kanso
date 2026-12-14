// SegFormer-B0 ADE20K inference glue (Milestones 5–6): aspect-preserving
// letterbox-preprocess to 512×512 (ImageNet-mean padding), ImageNet-
// normalize to CHW float32, run the session, argmax the class logits, then
// inverse-crop the label grid back to the active region (e.g. 128×72 for a
// 16:9 photo). Output dims are always read from the tensor at runtime —
// never hardcoded.
//
// Determinism boundary: canvas scaling may differ by browser engine, and
// argmax ties resolve first-max-wins. The letterbox rect/crop math itself
// is pure integer geometry (see letterbox.ts, unit-tested). These maps are
// *inputs* to the deterministic Rust core, so the core invariant
// (identical image + config + maps ⇒ bit-identical output, native and
// WASM) still holds. Square inputs take the identity rect — pixel-identical
// to the pre-M6 stretch path.

import type { AiSession } from './onnx';
import {
  LETTERBOX_FILL_RGB,
  cropLabels,
  cropRectForOutput,
  letterboxRect,
} from './letterbox';

/** SegFormer-B0 ADE20K canonical input edge (model card: 512×512). */
export const SEG_INPUT_SIZE = 512;
// ImageNet normalization used by the HF SegformerImageProcessor.
const IMAGE_MEAN = [0.485, 0.456, 0.406];
const IMAGE_STD = [0.229, 0.224, 0.225];

/**
 * Aspect-preserving letterbox of RGBA into 512×512 (canvas bilinear,
 * ImageNet-mean centred padding), packed as normalized CHW float32.
 * See `letterbox.ts` for the rect geometry; the padding is cropped away
 * after inference (`runSegformer`), so its exact value only needs to be
 * in-distribution (≈0 after normalization).
 */
export function preprocessSegformer(
  rgba: Uint8Array,
  width: number,
  height: number,
): Float32Array {
  if (width <= 0 || height <= 0) {
    throw new Error(`cannot preprocess a ${width}x${height} image`);
  }
  const canvas = new OffscreenCanvas(SEG_INPUT_SIZE, SEG_INPUT_SIZE);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d context unavailable for AI preprocessing');
  ctx.imageSmoothingEnabled = true; // bilinear stretch
  // drawImage from raw pixels: wrap the source in ImageData at native res.
  // Copy into a fresh ArrayBuffer so the ImageData typing (concrete
  // ArrayBuffer, not ArrayBufferLike/SharedArrayBuffer) is satisfied.
  const srcBytes = new Uint8ClampedArray(width * height * 4);
  srcBytes.set(rgba.subarray(0, width * height * 4));
  const src = new ImageData(srcBytes, width, height);
  ctx.putImageData(src, 0, 0);
  // Letterbox into the 512×512 target via a temp canvas so smoothing
  // applies (putImageData itself never smooths). The native canvas is
  // `width×height` of source content anchored at (0,0) of a 512 canvas —
  // the 9-arg drawImage below uses the explicit native source rect.
  const stretched = new OffscreenCanvas(SEG_INPUT_SIZE, SEG_INPUT_SIZE);
  const sctx = stretched.getContext('2d');
  if (!sctx) throw new Error('2d context unavailable for AI preprocessing');
  sctx.imageSmoothingEnabled = true;
  const [fr, fg, fb] = LETTERBOX_FILL_RGB;
  sctx.fillStyle = `rgb(${fr},${fg},${fb})`;
  sctx.fillRect(0, 0, SEG_INPUT_SIZE, SEG_INPUT_SIZE);
  const rect = letterboxRect(width, height, SEG_INPUT_SIZE);
  sctx.drawImage(canvas, 0, 0, width, height, rect.x, rect.y, rect.w, rect.h);
  const px = sctx.getImageData(0, 0, SEG_INPUT_SIZE, SEG_INPUT_SIZE).data;

  const plane = SEG_INPUT_SIZE * SEG_INPUT_SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const r = px[i * 4] / 255;
    const g = px[i * 4 + 1] / 255;
    const b = px[i * 4 + 2] / 255;
    out[i] = (r - IMAGE_MEAN[0]) / IMAGE_STD[0];
    out[plane + i] = (g - IMAGE_MEAN[1]) / IMAGE_STD[1];
    out[2 * plane + i] = (b - IMAGE_MEAN[2]) / IMAGE_STD[2];
  }
  return out;
}

export interface SegformerResult {
  /** Per-pixel ADE20K class index (length outW*outH). */
  labels: Int32Array;
  outW: number;
  outH: number;
  /** Inference wall time of session.run only (ms). */
  ms: number;
}

/**
 * Run SegFormer and argmax class axis → letterbox-cropped label map.
 * Input/output tensor names come from `session.inputNames[0]` /
 * `outputNames[0]` (never hardcoded), and the output geometry is derived
 * from `out.dims` at runtime (tolerates `[1,150,128,128]` and `[150,H,W]`
 * layouts). The crop factor is derived per-axis from those dims.
 */
export async function runSegformer(
  ai: AiSession,
  rgba: Uint8Array,
  width: number,
  height: number,
): Promise<SegformerResult> {
  const { session, ort } = ai;
  const inputName: string = session.inputNames[0];
  const outputName: string = session.outputNames[0];
  const data = preprocessSegformer(rgba, width, height);
  const tensor = new ort.Tensor('float32', data, [
    1,
    3,
    SEG_INPUT_SIZE,
    SEG_INPUT_SIZE,
  ]);
  const t0 = performance.now();
  const outputs = await session.run({ [inputName]: tensor });
  const ms = performance.now() - t0;
  const logits = outputs[outputName];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const dims: number[] = (logits as any).dims;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const values: Float32Array = (logits as any).data;
  let numClasses: number;
  let outH: number;
  let outW: number;
  if (dims.length === 4) {
    // [batch, classes, H, W]
    [, numClasses, outH, outW] = dims;
  } else if (dims.length === 3) {
    // [classes, H, W]
    [numClasses, outH, outW] = dims;
  } else {
    throw new Error(`unexpected SegFormer output dims [${dims.join(', ')}]`);
  }
  const hw = outH * outW;
  const labels = new Int32Array(hw);
  for (let p = 0; p < hw; p++) {
    let best = -Infinity;
    let bestClass = 0;
    for (let c = 0; c < numClasses; c++) {
      const v = values[c * hw + p];
      if (v > best) {
        best = v;
        bestClass = c;
      }
    }
    labels[p] = bestClass;
  }
  // Inverse-crop the letterbox padding: map the input rect onto the
  // output grid (factors from the runtime dims) and row-copy it out.
  // Square inputs crop identically (full grid).
  const crop = cropRectForOutput(
    letterboxRect(width, height, SEG_INPUT_SIZE),
    outW,
    outH,
    SEG_INPUT_SIZE,
  );
  const cropped = cropLabels(labels, outW, outH, crop);
  return { labels: cropped.labels, outW: cropped.outW, outH: cropped.outH, ms };
}
