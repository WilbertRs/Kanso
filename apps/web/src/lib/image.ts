// Image IO helpers: decode any browser-supported image (PNG/JPG/WebP/…)
// to RGBA, build ImageData previews, NN-upscale for export, and format
// palette downloads. All rendering uses nearest-neighbour (no smoothing).

import type { SourceImage } from './types';

let sourceCounter = 0;

/** Fresh per-load identity (worker semantic-cache key + debug-cache scoping). */
function nextSourceId(): string {
  sourceCounter += 1;
  const uuid =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.floor(Math.random() * 1e9)}`;
  return `src-${sourceCounter}-${uuid}`;
}

/** Decode a Blob/File/URL into RGBA pixels via createImageBitmap. */
export async function decodeImage(
  source: Blob | string,
  name: string,
): Promise<SourceImage> {
  let blob: Blob;
  if (typeof source === 'string') {
    const res = await fetch(source);
    if (!res.ok) throw new Error(`failed to load ${source}: ${res.status}`);
    // Guard against SPA-fallback / wrong-path URLs returning HTML with 200:
    // decoding that as an image fails opaquely ("could not be decoded").
    const ct = res.headers.get('content-type') ?? '';
    if (!ct.startsWith('image/')) {
      throw new Error(
        `failed to load ${source}: expected an image but server returned ${ct || 'unknown content type'} (check the path — samples live under samples/)`,
      );
    }
    blob = await res.blob();
  } else {
    blob = source;
  }
  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d context unavailable');
  ctx.drawImage(bitmap, 0, 0);
  const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  bitmap.close();
  return {
    id: nextSourceId(),
    rgba: data.data,
    width: data.width,
    height: data.height,
    displayUrl: source instanceof Blob ? URL.createObjectURL(source) : source,
    name,
  };
}

/** Build an ImageData from raw RGBA bytes (copies into a fresh buffer). */
export function toImageData(rgba: ArrayBuffer, w: number, h: number): ImageData {
  const bytes = new Uint8ClampedArray(rgba.slice(0));
  return new ImageData(bytes, w, h);
}

/** Nearest-neighbour integer upscale of raw RGBA (crisp export). */
export function upscaleNN(rgba: Uint8Array, w: number, h: number, scale: number): Uint8ClampedArray {
  const ow = w * scale;
  const oh = h * scale;
  const out = new Uint8ClampedArray(ow * oh * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const si = (y * w + x) * 4;
      for (let dy = 0; dy < scale; dy++) {
        const row = ((y * scale + dy) * ow + x * scale) * 4;
        for (let dx = 0; dx < scale; dx++) {
          const di = row + dx * 4;
          out[di] = rgba[si];
          out[di + 1] = rgba[si + 1];
          out[di + 2] = rgba[si + 2];
          out[di + 3] = rgba[si + 3];
        }
      }
    }
  }
  return out;
}

/** Encode raw RGBA as a PNG blob (native 1× export). */
export async function encodePng(rgba: Uint8Array | Uint8ClampedArray, w: number, h: number): Promise<Blob> {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d context unavailable');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  return await canvas.convertToBlob({ type: 'image/png' });
}

/** Trigger a browser download for a blob. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Palette as plain `.hex` text (one colour per line, Lospec-style). */
export function paletteHexText(colors: string[]): string {
  return colors.join('\n') + '\n';
}

/** Palette as GIMP/Aseprite `.gpl` text. */
export function paletteGplText(colors: string[], name = 'Kanso palette'): string {
  const lines = ['GIMP Palette', `Name: ${name}`, 'Columns: 16', '#'];
  for (const hex of colors) {
    const v = parseInt(hex.slice(1), 16);
    const r = (v >> 16) & 0xff;
    const g = (v >> 8) & 0xff;
    const b = v & 0xff;
    lines.push(`${r} ${g} ${b} ${hex}`);
  }
  return lines.join('\n') + '\n';
}

/** Parse a free-form palette paste (commas/newlines/whitespace separated
 *  `#RRGGBB` or `RRGGBB` tokens). Returns valid colours + rejection count. */
export function parseHexPaste(text: string): { colors: string[]; rejected: number } {
  const tokens = text.split(/[\s,;]+/).filter((t) => t.length > 0);
  const colors: string[] = [];
  let rejected = 0;
  for (const tok of tokens) {
    const m = /^#?([0-9a-fA-F]{6})$/.exec(tok);
    if (m) {
      colors.push('#' + m[1].toUpperCase());
    } else {
      rejected++;
    }
  }
  return { colors, rejected };
}
