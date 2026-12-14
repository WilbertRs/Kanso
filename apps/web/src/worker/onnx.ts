// onnxruntime-web session management for SegFormer (Milestone 5).
//
// GitHub-Pages-safe by construction: the deployment host cannot send
// COOP/COEP headers, so `SharedArrayBuffer` may be unavailable. We never
// require it — when `crossOriginIsolated` is false we pin
// `numThreads = 1` (SIMD is still on, which needs no extra headers).
// The WASM EP is the primary (verified against this exact model); WebGPU
// is not attempted — its init shares ORT's one-shot `initWasm()` state, so
// a WebGPU failure would poison the WASM fallback in the same worker.
//
// ORT is loaded via dynamic `import('onnxruntime-web/wasm')`. Without the
// `onnxruntime-web-use-extern-wasm` resolve condition this resolves to the
// bundle entry (`ort.wasm.bundle.min.mjs`, ~73 KB lazy chunk); the extern
// entry would save ~23 KB but needs optimizeDeps exclusion — deferred
// (Milestone 6 note). Explicit `wasmPaths` below selects the threaded
// runtime files regardless of entry, so behaviour is identical. The default
// `onnxruntime-web` entry resolves to the WebGL/WebGPU bundle, which looks
// for its .wasm next to the Vite-prebundled chunk and gets the SPA-fallback
// HTML instead ("expected magic word …, found <!do").
// Pure-math users never download the runtime chunk. Runtime binaries are
// resolved from the installed package (see ORT_PKG_DIST below) so Vite
// serves them through its module/import pipeline in dev, and copies them
// as build assets in production — including subpath (GitHub Pages) deploys.
// The jsep (WebGPU/JSPI) runtime files are intentionally unused: session
// creation is WASM-EP-only (see createSession).

import { MODEL_URL } from './segformerModel';
import { downloadModel, getCachedModel, putCachedModel } from './modelCache';

/** Only the WASM SIMD provider is ever used (see createSession). */
export type ProviderName = 'WASM SIMD';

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

/** Dynamically load onnxruntime-web (bundle entry) exactly once. */
export function loadOrt(): Promise<unknown> {
  if (!ortPromise) {
    ortPromise = import('onnxruntime-web/wasm').catch((e: unknown) => {
      ortPromise = null; // allow retry on next enable
      throw e instanceof Error ? e : new Error(String(e));
    });
  }
  return ortPromise;
}

// ORT runtime dir, resolved through Vite's asset pipeline (`?url` imports
// of package-exported files — see package.json exports for
// `./ort-wasm-simd-threaded.*`). Vite serves these in dev and emits them in
// build; deriving the prefix from a sibling asset URL keeps subpath deploys
// correct. Do NOT point wasmPaths at `public/ort/`: in dev, ORT appends
// `?import` to the .mjs URL and Vite 500s on `?import` for public files
// ("should not be imported from source code"), failing backend init with
// "Failed to fetch dynamically imported module: …/ort/…mjs?import".
import ortThreadedWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortThreadedMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';

/**
 * ORT 1.24 `wasmPaths` object form: explicit URLs for the threaded runtime.
 * (A plain string prefix fails in production builds — Vite emits hashed
 * filenames like `ort-wasm-simd-threaded-<hash>.wasm` while ORT appends the
 * canonical name to a prefix. Explicit URLs sidestep hashing in dev+build.)
 */
function ortWasmPaths(): { wasm: string; mjs: string } {
  return { wasm: ortThreadedWasmUrl, mjs: ortThreadedMjsUrl };
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function configureWasm(ort: any): void {
  const wasm = ort.env.wasm;
  // ORT 1.24 `wasmPaths`: explicit {wasm, mjs} URLs (see ortWasmPaths).
  // A filename→URL map keyed by canonical names is misinterpreted.
  wasm.wasmPaths = ortWasmPaths();
  wasm.simd = true;
  // SharedArrayBuffer (threaded WASM) requires cross-origin isolation;
  // GitHub Pages cannot provide COOP/COEP, so fall back to 1 thread —
  // SIMD alone still gives most of the speed for a 4 MB model.
  wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency ?? 1)
    : 1;
}

/**
 * Create an inference session from model bytes on the WASM EP.
 *
 * WASM-first (only): ORT's backend init is one-shot per module instance —
 * `initWasm()` latches on first failure ("previous call to 'initWasm()'
 * failed"), so attempting WebGPU (weaker quantized-op coverage) first
 * would poison the verified WASM path. Surface the FIRST error verbatim:
 * later retries only report the latched poison, hiding the real cause.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function createSession(
  bytes: ArrayBuffer,
  fromCache: boolean,
): Promise<AiSession> {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ort: any = await loadOrt();
  configureWasm(ort);
  try {
    const session = await ort.InferenceSession.create(bytes.slice(0), {
      graphOptimizationLevel: 'all',
      executionProviders: ['wasm'],
    });
    return { session, ort, provider: 'WASM SIMD', fromCache };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    throw new Error(`[wasm] ${msg} (wasm=${ortThreadedWasmUrl})`);
  }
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
