// Pure-geometry tests for the SegFormer letterbox (Milestone 6). No
// canvas/DOM involved: `letterbox.ts` is import-free integer math, so
// these run in plain Node under vitest.

import { describe, expect, it } from 'vitest';
import {
  LETTERBOX_FILL_RGB,
  cropLabels,
  cropRectForOutput,
  letterboxRect,
} from './letterbox';

describe('letterboxRect', () => {
  it('landscape 16:9 letterboxes to 512x288 centered', () => {
    expect(letterboxRect(1920, 1080)).toEqual({ x: 0, y: 112, w: 512, h: 288 });
  });

  it('portrait 9:16 letterboxes to 288x512 centered', () => {
    expect(letterboxRect(1080, 1920)).toEqual({ x: 112, y: 0, w: 288, h: 512 });
  });

  it('square is the identity rect (pixel-identical to pre-M6 stretch)', () => {
    expect(letterboxRect(512, 512)).toEqual({ x: 0, y: 0, w: 512, h: 512 });
    expect(letterboxRect(100, 100)).toEqual({ x: 0, y: 0, w: 512, h: 512 });
  });

  it('small inputs upscale to fill the box long edge', () => {
    expect(letterboxRect(64, 64)).toEqual({ x: 0, y: 0, w: 512, h: 512 });
    expect(letterboxRect(1, 1)).toEqual({ x: 0, y: 0, w: 512, h: 512 });
  });

  it('extreme aspect ratios clamp to a 1px strip', () => {
    expect(letterboxRect(1, 512)).toEqual({ x: 255, y: 0, w: 1, h: 512 });
    expect(letterboxRect(512, 1)).toEqual({ x: 0, y: 255, w: 512, h: 1 });
  });

  it('odd sizes follow round/floor semantics', () => {
    // scale = 512/7 ≈ 73.14; w = round(3*73.14) = 219, x = floor(293/2) = 146.
    expect(letterboxRect(3, 7)).toEqual({ x: 146, y: 0, w: 219, h: 512 });
    // scale = 512/333 ≈ 1.538; h = round(222*1.538) = 341, y = floor(171/2) = 85.
    expect(letterboxRect(333, 222)).toEqual({ x: 0, y: 85, w: 512, h: 341 });
  });

  it('4:3 letterboxes to 512x384', () => {
    expect(letterboxRect(640, 480)).toEqual({ x: 0, y: 64, w: 512, h: 384 });
  });

  it('rejects non-positive dims', () => {
    expect(() => letterboxRect(0, 10)).toThrow();
    expect(() => letterboxRect(10, -1)).toThrow();
  });
});

describe('cropRectForOutput', () => {
  it('16:9 crops the 128-grid to 128x72 at y=28', () => {
    const crop = cropRectForOutput(letterboxRect(1920, 1080), 128, 128);
    expect(crop).toEqual({ x: 0, y: 28, w: 128, h: 72 });
  });

  it('9:16 crops the 128-grid to 72x128 at x=28', () => {
    const crop = cropRectForOutput(letterboxRect(1080, 1920), 128, 128);
    expect(crop).toEqual({ x: 28, y: 0, w: 72, h: 128 });
  });

  it('square crops identically', () => {
    expect(cropRectForOutput(letterboxRect(512, 512), 128, 128)).toEqual({
      x: 0,
      y: 0,
      w: 128,
      h: 128,
    });
  });

  it('4:3 crops to 128x96 at y=16', () => {
    const crop = cropRectForOutput(letterboxRect(640, 480), 128, 128);
    expect(crop).toEqual({ x: 0, y: 16, w: 128, h: 96 });
  });

  it('non-square outputs use per-axis factors', () => {
    const crop = cropRectForOutput(letterboxRect(1920, 1080), 64, 64);
    expect(crop).toEqual({ x: 0, y: 14, w: 64, h: 36 });
  });

  it('clamps inside odd output sizes', () => {
    const crop = cropRectForOutput(letterboxRect(1920, 1080), 7, 5);
    expect(crop.x).toBeGreaterThanOrEqual(0);
    expect(crop.y).toBeGreaterThanOrEqual(0);
    expect(crop.x + crop.w).toBeLessThanOrEqual(7);
    expect(crop.y + crop.h).toBeLessThanOrEqual(5);
    expect(crop.w).toBeGreaterThanOrEqual(1);
    expect(crop.h).toBeGreaterThanOrEqual(1);
  });

  it('invariant sweep: rects and crops always fit their grids', () => {
    const sizes: Array<[number, number]> = [
      [1920, 1080],
      [1080, 1920],
      [512, 512],
      [1, 1],
      [1, 512],
      [512, 1],
      [3, 7],
      [333, 222],
      [640, 480],
      [17, 12345],
      [12345, 17],
    ];
    const outputs: Array<[number, number]> = [
      [128, 128],
      [72, 128],
      [7, 5],
      [1, 1],
    ];
    for (const [w, h] of sizes) {
      const rect = letterboxRect(w, h);
      expect(rect.x + rect.w).toBeLessThanOrEqual(512);
      expect(rect.y + rect.h).toBeLessThanOrEqual(512);
      expect(rect.w).toBeGreaterThanOrEqual(1);
      expect(rect.h).toBeGreaterThanOrEqual(1);
      for (const [ow, oh] of outputs) {
        const crop = cropRectForOutput(rect, ow, oh);
        expect(crop.x + crop.w).toBeLessThanOrEqual(ow);
        expect(crop.y + crop.h).toBeLessThanOrEqual(oh);
        expect(crop.w).toBeGreaterThanOrEqual(1);
        expect(crop.h).toBeGreaterThanOrEqual(1);
      }
    }
  });
});

describe('cropLabels', () => {
  it('extracts the center 2x2 of a 4x4 grid', () => {
    const labels = Int32Array.from({ length: 16 }, (_, i) => i);
    const cropped = cropLabels(labels, 4, 4, { x: 1, y: 1, w: 2, h: 2 });
    expect(cropped.outW).toBe(2);
    expect(cropped.outH).toBe(2);
    expect(Array.from(cropped.labels)).toEqual([5, 6, 9, 10]);
  });

  it('identity crop returns an equal copy (not the same buffer)', () => {
    const labels = Int32Array.from({ length: 9 }, (_, i) => i * 7);
    const cropped = cropLabels(labels, 3, 3, { x: 0, y: 0, w: 3, h: 3 });
    expect(cropped.labels).toEqual(labels);
    expect(cropped.labels).not.toBe(labels);
  });
});

describe('LETTERBOX_FILL_RGB', () => {
  it('is the rounded ImageNet mean', () => {
    expect(LETTERBOX_FILL_RGB).toEqual([124, 116, 104]);
  });
});
