/// Kanso Web Worker: owns the WASM module + optional SegFormer semantic AI
/// so the main thread never blocks.
///
/// Latest-wins coalescing for converts: at most one *pending* request is
/// queued; a new request replaces the pending one. A request already
/// running (WASM convert is synchronous) always finishes; its result is
/// still posted but the main thread discards stale ids.
///
/// Milestone 5 semantic AI: when enabled, the worker lazily downloads the
/// quantized SegFormer model (IndexedDB-cached after first success),
/// runs it ONCE per source image, and caches the synthesized
/// edge/importance/flatten maps (model-output sized, letterbox-cropped —
/// e.g. 128×72 for 16:9) keyed by `imageId`. Every later
/// convert for that image reuses them (AI Strength scaling applied at
/// call time) — zero re-inference on slider drags. Converts never block
/// on inference: if maps are not ready yet, the convert runs mapless and
/// the later `ai-maps` message triggers a main-thread reconvert.

import type {
  AiStatus,
  ExternalMap,
  WorkerRequest,
  WorkerResponse,
} from '../lib/types';
import { synthesizeMaps, type SemanticMaps } from './ade20k';
import { runSegformer } from './segformer';
import {
  clearModelCache,
} from './modelCache';
import {
  ensureSession,
  releaseSession,
  type AiSession,
} from './onnx';

// The generated pkg is copied to src/wasm-pkg by `npm run build:wasm`
// (wasm-pack build crates/wasm --out-dir apps/web/src/wasm-pkg).
import init, {
  convert_image,
  default_config_for_profile,
  list_palette_presets,
  version,
} from '../wasm-pkg/kanso_wasm.js';
// Resolve the .wasm asset explicitly through Vite instead of relying on
// the generated loader's default `new URL('kanso_wasm_bg.wasm',
// import.meta.url)` sibling lookup. In dev, Vite transforms the loader
// module, so the sibling .wasm can resolve to a URL the dev server does
// not serve (404 → worker init fails → no conversion ever runs, and the
// UI silently falls back to showing the original). `?url` gives a URL
// Vite itself serves/emits in both dev and build.
import wasmUrl from '../wasm-pkg/kanso_wasm_bg.wasm?url';

let wasmReady = false;
let pending: Extract<WorkerRequest, { type: 'convert' }> | null = null;
let running = false;

// --- AI state -------------------------------------------------------------
let aiEnabled = false;
let aiSession: AiSession | null = null;
let aiSessionPromise: Promise<AiSession> | null = null;
/** Per-image semantic maps (LRU, insertion-ordered, capped). */
const semanticCache = new Map<string, SemanticMaps>();
const SEMANTIC_CACHE_CAP = 4;
/** Latest image awaiting maps (session not ready yet). */
interface AiImage {
  imageId: string;
  rgba: Uint8Array;
  width: number;
  height: number;
}
let pendingAiImage: AiImage | null = null;
/** Most recent image seen (so enabling AI later segments it). */
let currentAiImage: AiImage | null = null;

function postAiStatus(status: AiStatus): void {
  const response: WorkerResponse = { type: 'ai-status', status };
  postMessage(response);
}

function cachePut(imageId: string, maps: SemanticMaps): void {
  semanticCache.delete(imageId); // refresh LRU position
  semanticCache.set(imageId, maps);
  while (semanticCache.size > SEMANTIC_CACHE_CAP) {
    const oldest = semanticCache.keys().next().value as string | undefined;
    if (oldest === undefined) break;
    semanticCache.delete(oldest);
  }
}

async function ensureAiSession(cachedBytes?: ArrayBuffer): Promise<AiSession> {
  if (aiSession && !cachedBytes) return aiSession;
  if (aiSessionPromise && !cachedBytes) return aiSessionPromise;
  aiSessionPromise = ensureSession(
    {
      onDownloading: (received, total) =>
        postAiStatus({ state: 'downloading', received, total }),
      onLoading: () => postAiStatus({ state: 'loading' }),
    },
    cachedBytes,
  )
    .then(async (s) => {
      await releaseSession(aiSession); // replace any previous (local file)
      aiSession = s;
      postAiStatus({
        state: 'ready',
        provider: s.provider,
        message: s.fromCache ? 'Cached offline' : undefined,
      });
      return s;
    })
    .catch((e: unknown) => {
      aiSessionPromise = null;
      const message = e instanceof Error ? e.message : String(e);
      postAiStatus({ state: 'error', message });
      throw e;
    });
  return aiSessionPromise;
}

async function runAiForImage(image: AiImage): Promise<void> {
  if (semanticCache.has(image.imageId)) return;
  let session: AiSession;
  try {
    session = await ensureAiSession();
  } catch {
    return; // status already posted; converts continue mapless
  }
  if (semanticCache.has(image.imageId)) return;
  try {
    const { labels, outW, outH, ms } = await runSegformer(
      session,
      image.rgba,
      image.width,
      image.height,
    );
    const maps = synthesizeMaps(labels, outW, outH);
    cachePut(image.imageId, maps);
    const response: WorkerResponse = {
      type: 'ai-maps',
      imageId: image.imageId,
      overlay: maps.overlayRgba.buffer.slice(0) as ArrayBuffer,
      overlayW: outW,
      overlayH: outH,
      chips: maps.chips,
      ms,
      cached: false,
    };
    postMessage(response, [response.overlay]);
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    postAiStatus({ state: 'error', message });
  }
}

/** Scale cached semantic maps by AI Strength into fresh Float32Arrays. */
function scaledMaps(
  maps: SemanticMaps,
  strength: number,
): { edge: ExternalMap; imp: ExternalMap; flatten: ExternalMap } {
  const s = Math.min(1, Math.max(0, strength));
  const scale = (src: Float32Array, f: (v: number) => number): ExternalMap => ({
    data: src.map(f),
    w: maps.outW,
    h: maps.outH,
  });
  return {
    edge: scale(maps.edge, (v) => v * s),
    imp: scale(maps.importance, (v) => 0.5 + (v - 0.5) * s),
    flatten: scale(maps.flatten, (v) => v * s),
  };
}

// --- WASM convert ---------------------------------------------------------

let wasmReadyPromise: Promise<void> | null = null;
async function ensureWasm(): Promise<void> {
  if (wasmReady) return;
  if (!wasmReadyPromise) {
    wasmReadyPromise = init({ module_or_path: wasmUrl }).then(() => {
      wasmReady = true;
    });
  }
  await wasmReadyPromise;
}

function runConvert(req: Extract<WorkerRequest, { type: 'convert' }>): void {
  running = true;
  const t0 = performance.now();
  try {
    const rgba = new Uint8Array(req.rgba);
    // Semantic maps: explicit request maps win; otherwise the cached AI
    // maps for this image (strength-scaled). Absent ⇒ empty slices/0 dims.
    let edge: ExternalMap | null = req.extEdge;
    let imp: ExternalMap | null = req.extImp;
    let flatten: ExternalMap | null = req.extFlatten;
    if (!edge && !imp && !flatten && aiEnabled) {
      const cached = semanticCache.get(req.imageId);
      if (cached) {
        const scaled = scaledMaps(cached, req.aiStrength);
        edge = scaled.edge;
        imp = scaled.imp;
        flatten = scaled.flatten;
      }
    }
    const empty = new Float32Array(0);
    const out = convert_image(
      rgba,
      req.width,
      req.height,
      req.configJson,
      edge ? edge.data : empty,
      edge?.w ?? 0,
      edge?.h ?? 0,
      imp ? imp.data : empty,
      imp?.w ?? 0,
      imp?.h ?? 0,
      flatten ? flatten.data : empty,
      flatten?.w ?? 0,
      flatten?.h ?? 0,
    );
    const resultBytes = out.rgba;
    const response: WorkerResponse = {
      type: 'result',
      id: req.id,
      rgba: resultBytes.buffer.slice(0) as ArrayBuffer,
      width: out.width,
      height: out.height,
      paletteHex: out.palette_hex,
      // Rust bridge cannot use std::time::Instant on wasm32 (it aborts);
      // measure wall time here instead.
      elapsedMs: performance.now() - t0,
    };
    const transfer: ArrayBuffer[] = [response.rgba as ArrayBuffer];
    if (out.has_debug) {
      const flat = out.debug_flattened_rgba;
      const edgeBuf = out.debug_edge_rgba;
      const impBuf = out.debug_importance_rgba;
      const prot = out.debug_protection_rgba;
      const pre = out.debug_pre_cleanup_rgba;
      if (flat && edgeBuf && impBuf && prot && pre) {
        const toBuf = (v: Uint8Array): ArrayBuffer => v.buffer.slice(0) as ArrayBuffer;
        response.debug = {
          workW: out.debug_work_width,
          workH: out.debug_work_height,
          targetW: out.debug_width,
          targetH: out.debug_height,
          flattened: toBuf(new Uint8Array(flat)),
          edge: toBuf(new Uint8Array(edgeBuf)),
          importance: toBuf(new Uint8Array(impBuf)),
          protection: toBuf(new Uint8Array(prot)),
          preCleanup: toBuf(new Uint8Array(pre)),
        };
        transfer.push(
          response.debug.flattened,
          response.debug.edge,
          response.debug.importance,
          response.debug.protection,
          response.debug.preCleanup,
        );
      }
    }
    out.free();
    postMessage(response, transfer);
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    const response: WorkerResponse = { type: 'error', id: req.id, message };
    postMessage(response);
  } finally {
    running = false;
    if (pending) {
      const next = pending;
      pending = null;
      void ensureWasm()
        .then(() => runConvert(next))
        .catch((e: unknown) => {
          const message = e instanceof Error ? e.message : String(e);
          postMessage({ type: 'error', id: next.id, message } satisfies WorkerResponse);
        });
    }
  }
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data as WorkerRequest & {
    type: string;
    profile?: string;
  };
  if (msg.type === 'meta') {
    try {
      await ensureWasm();
      postMessage({
        type: 'meta',
        configJson: default_config_for_profile('photo-abstract'),
        presetsJson: list_palette_presets(),
      });
    } catch (e) {
      postMessage({
        type: 'error',
        message: e instanceof Error ? e.message : String(e),
      });
    }
    return;
  }
  if (msg.type === 'config-for-profile') {
    try {
      await ensureWasm();
      postMessage({
        type: 'config',
        forProfile: msg.profile,
        configJson: default_config_for_profile(msg.profile ?? 'photo-abstract'),
      });
    } catch (e) {
      postMessage({
        type: 'error',
        message: e instanceof Error ? e.message : String(e),
      });
    }
    return;
  }
  if (msg.type === 'init') {
    try {
      await ensureWasm();
      const response: WorkerResponse = { type: 'ready', version: version() };
      postMessage(response);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      postMessage({ type: 'error', message } satisfies WorkerResponse);
    }
    return;
  }
  // --- Milestone 5 AI control messages ---
  if (msg.type === 'ai-set-enabled') {
    const req = msg as Extract<WorkerRequest, { type: 'ai-set-enabled' }>;
    aiEnabled = req.enabled;
    if (aiEnabled) {
      void ensureAiSession()
        .then(() => {
          const target = pendingAiImage ?? currentAiImage;
          if (target) void runAiForImage(target);
        })
        .catch(() => undefined); // status already posted
    } else {
      postAiStatus({ state: 'idle' });
    }
    return;
  }
  if (msg.type === 'ai-image') {
    const req = msg as Extract<WorkerRequest, { type: 'ai-image' }>;
    const image = {
      imageId: req.imageId,
      rgba: new Uint8Array(req.rgba),
      width: req.width,
      height: req.height,
    };
    currentAiImage = image;
    if (aiEnabled) {
      if (semanticCache.has(req.imageId)) {
        const maps = semanticCache.get(req.imageId) as SemanticMaps;
        const response: WorkerResponse = {
          type: 'ai-maps',
          imageId: req.imageId,
          overlay: maps.overlayRgba.buffer.slice(0) as ArrayBuffer,
          overlayW: maps.outW,
          overlayH: maps.outH,
          chips: maps.chips,
          ms: 0,
          cached: true,
        };
        postMessage(response, [response.overlay]);
      } else {
        pendingAiImage = image;
        void runAiForImage(image);
      }
    }
    return;
  }
  if (msg.type === 'ai-load-local-model') {
    const req = msg as Extract<WorkerRequest, { type: 'ai-load-local-model' }>;
    aiEnabled = true;
    void ensureAiSession(req.bytes)
      .then(() => {
        const target = pendingAiImage ?? currentAiImage;
        if (target) void runAiForImage(target);
      })
      .catch(() => undefined);
    return;
  }
  if (msg.type === 'ai-clear-cache') {
    aiSessionPromise = null;
    void releaseSession(aiSession).then(() => {
      aiSession = null;
    });
    void clearModelCache();
    postAiStatus({ state: 'idle' });
    return;
  }
  // convert: latest-wins — replace any queued (not yet running) request.
  if (running) {
    pending = msg;
    return;
  }
  try {
    await ensureWasm();
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    postMessage({ type: 'error', id: msg.id, message } satisfies WorkerResponse);
    return;
  }
  runConvert(msg);
};
