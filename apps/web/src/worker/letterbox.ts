// Aspect-preserving letterbox geometry for SegFormer preprocessing
// (Milestone 6). Pure integer math, zero imports — unit-tested in
// `letterbox.test.ts` without any canvas/DOM mocking.
//
// The model consumes a 512×512 tensor but was trained on aspect-true
// crops. Stretching a 16:9 photo into a square (the Milestone 5 behaviour)
// distorts every object; instead the source is scaled uniformly into the
// square canvas (centered, ImageNet-mean padded), inferred, and the
// 128×128-class-grid logits are inverse-cropped back to the active region.
// `kanso-core` then bilinearly resizes the cropped (e.g. 128×72) maps to
// working resolution natively — no Rust changes needed.

/** Axis-aligned rectangle in pixels (top-left origin, y down). */
export interface LetterboxRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * ImageNet-mean fill colour (rounded `mean × 255` per channel: 0.485,
 * 0.456, 0.406 → 124, 116, 104). After the CHW normalization in
 * `segformer.ts` the padded region lands at ≈0 per channel (residual
 * ≤0.006 from 8-bit rounding) — and it is cropped away before map
 * synthesis regardless.
 */
export const LETTERBOX_FILL_RGB: readonly [number, number, number] = [124, 116, 104];

/**
 * Centered letterbox rect for `srcW×srcH` inside a `box×box` canvas:
 * uniform `scale = min(box/srcW, box/srcH)`, destination size rounded and
 * clamped to `[1, box]`, offsets floored so the rect always fits.
 * Throws on non-positive source dims (mirrors the preprocess guard).
 */
export function letterboxRect(srcW: number, srcH: number, box = 512): LetterboxRect {
  if (srcW <= 0 || srcH <= 0) {
    throw new Error(`cannot letterbox a ${srcW}x${srcH} image`);
  }
  const scale = Math.min(box / srcW, box / srcH);
  const w = Math.min(box, Math.max(1, Math.round(srcW * scale)));
  const h = Math.min(box, Math.max(1, Math.round(srcH * scale)));
  return { x: Math.floor((box - w) / 2), y: Math.floor((box - h) / 2), w, h };
}

/**
 * Map a letterbox rect from the `box×box` input grid onto the model
 * output grid (`outW×outH`, typically 128×128 for a 512 input — always
 * derived from the runtime tensor dims, never hardcoded). Per-axis
 * factors tolerate non-square outputs. Rounding is clamped so the crop
 * always lies inside the output with `w,h >= 1`, for any positive
 * output size (including odd ones like 7×5).
 */
export function cropRectForOutput(
  rect: LetterboxRect,
  outW: number,
  outH: number,
  box = 512,
): LetterboxRect {
  const fX = outW / box;
  const fY = outH / box;
  const x = Math.min(outW - 1, Math.max(0, Math.round(rect.x * fX)));
  const y = Math.min(outH - 1, Math.max(0, Math.round(rect.y * fY)));
  const w = Math.min(outW - x, Math.max(1, Math.round(rect.w * fX)));
  const h = Math.min(outH - y, Math.max(1, Math.round(rect.h * fY)));
  return { x, y, w, h };
}

/**
 * Row-copy the `crop` region out of a full `outW×outH` label grid into a
 * fresh `crop.w×crop.h` grid (the returned grid is the cropped map the
 * rest of the pipeline consumes).
 */
export function cropLabels(
  labels: Int32Array,
  outW: number,
  _outH: number,
  crop: LetterboxRect,
): { labels: Int32Array; outW: number; outH: number } {
  const { x, y, w, h } = crop;
  const out = new Int32Array(w * h);
  for (let row = 0; row < h; row++) {
    const srcStart = (y + row) * outW + x;
    out.set(labels.subarray(srcStart, srcStart + w), row * w);
  }
  return { labels: out, outW: w, outH: h };
}
