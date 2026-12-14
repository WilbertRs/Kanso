// onnxruntime-web session management for SegFormer (Milestone 5).
//
// GitHub-Pages-safe by construction: the deployment host cannot send
// COOP/COEP headers, so `SharedArrayBuffer` may be unavailable. We never
// require it — when `crossOriginIsolated` is false we pin
// `numThreads = 1` (SIMD is still on, which needs no extra headers).
// Execution providers are attempted WebGPU-first with an automatic WASM
// fallback, because quantized-op coverage on the WebGPU EP is the weakest
// link (the WASM EP is verified against this exact model).
//
// ORT is loaded via dynamic `import('onnxruntime-web')` so pure-math users
// never download the ORT runtime chunk. Wasm binaries are served from
// `public/ort/` (see ortAsset below), which works unchanged in dev,
// production build, and subpath (GitHub Pages) deployments.

import { MODEL_URL } from './segformerModel';
import { downloadModel, getCachedModel, putCachedModel } from './modelCache';

export type ProviderName = 'WebGPU' | 'WASM SIMD';

export interface AiSession {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  session: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  ort: any;
  provider: ProviderName;
  /** True when the bytes came from IndexedDB (offline-capable). */
  fromCache: boolean;
}

export type OrtModule = Awaited<ReturnType<typeof loadOrt>>;

let ortPromise: Promise<unknown> | null = null;

/** Dynamically load onnxruntime-web exactly once (worker singleton). */
export function loadOrt(): Promise<unknown> {
  if (!ortPromise) {
    ortPromise = import('onnxruntime-web').catch((e: unknown) => {
      ortPromise = null; // allow retry on next enable
      throw e instanceof Error ? e : new Error(String(e));
    });
  }
  return ortPromise;
}

// ORT runtime files live in `public/ort/` (copied from the installed
// onnxruntime-web dist at M5 implementation time — deep `?url` imports
// into the package are rejected by Vite's exports-map resolution).
// `import.meta.env.BASE_URL` keeps subpath (GitHub Pages) deployments
// correct in both dev and build. Files are fetched lazily by ORT only
// when AI Assist is first enabled.
function ortAsset(name: string): string {
  const base = import.meta.env.BASE_URL ?? './';
  return `${base}ort/${name}`;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function configureWasm(ort: any): void {
  const wasm = ort.env.wasm;
  wasm.wasmPaths = {
    'ort-wasm-simd-threaded.wasm': ortAsset('ort-wasm-simd-threaded.wasm'),
    'ort-wasm-simd-threaded.jsep.wasm': ortAsset('ort-wasm-simd-threaded.jsep.wasm'),
    'ort-wasm-simd-threaded.mjs': ortAsset('ort-wasm-simd-threaded.mjs'),
    'ort-wasm-simd-threaded.jsep.mjs': ortAsset('ort-wasm-simd-threaded.jsep.mjs'),
  };
  wasm.simd = true;
  // SharedArrayBuffer (threaded WASM) requires cross-origin isolation;
  // GitHub Pages cannot provide COOP/COEP, so fall back to 1 thread —
  // SIMD alone still gives most of the speed for a 4 MB model.
  wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency ?? 1)
    : 1;
}

/**
 * Create an inference session from model bytes. Tries WebGPU when the
 * browser exposes it, always falling back to WASM on any failure.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function createSession(
  bytes: ArrayBuffer,
  fromCache: boolean,
): Promise<AiSession> {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ort: any = await loadOrt();
  configureWasm(ort);
  const options = { graphOptimizationLevel: 'all' };
  const hasWebGpu =
    typeof navigator !== 'undefined' && 'gpu' in navigator;
  if (hasWebGpu) {
    try {
      const session = await ort.InferenceSession.create(bytes.slice(0), {
        ...options,
        executionProviders: ['webgpu'],
      });
      return { session, ort, provider: 'WebGPU', fromCache };
    } catch {
      // Quantized-op coverage gaps etc. — fall through to WASM.
    }
  }
  const session = await ort.InferenceSession.create(bytes.slice(0), {
    ...options,
    executionProviders: ['wasm'],
  });
  return { session, ort, provider: 'WASM SIMD', fromCache };
}

export interface EnsureSessionCallbacks {
  onDownloading?: (received: number, total: number | null) => void;
  onLoading?: () => void;
}

/**
 * Load the model (IndexedDB hit → memory bytes; miss → stream download
 * with progress + cache write) and create a session. `cachedBytes`, when
 * supplied (user picked a local .onnx file), skips the network entirely
 * and overwrites the cache best-effort.
 */
export async function ensureSession(
  cb: EnsureSessionCallbacks = {},
  cachedBytes?: ArrayBuffer,
): Promise<AiSession> {
  let bytes: ArrayBuffer | undefined = cachedBytes;
  let fromCache = false;
  if (!bytes) {
    const hit = await getCachedModel();
    if (hit && hit.byteLength > 0) {
      bytes = hit;
      fromCache = true;
    }
  }
  if (!bytes) {
    bytes = await downloadModel(MODEL_URL, (received, total) => {
      cb.onDownloading?.(received, total);
    });
    if (bytes.byteLength === 0) {
      throw new Error('model download produced 0 bytes');
    }
    void putCachedModel(bytes.slice(0));
  }
  cb.onLoading?.();
  return createSession(bytes, fromCache);
}

/** Release a session if the runtime supports it (best-effort). */
export async function releaseSession(ai: AiSession | null): Promise<void> {
  try {
    await ai?.session?.release?.();
  } catch {
    /* best-effort */
  }
}
