/// Kanso Web Worker: owns the WASM module so the main thread never blocks.
///
/// Latest-wins coalescing: at most one *pending* request is queued; a new
/// request replaces the pending one (the replaced rgba buffer is simply
/// dropped — it was transferred, so no copy cost). A request already
/// running (WASM convert is synchronous) always finishes; its result is
/// still posted but the main thread discards stale ids.
///
/// M5 plug-in point: `extEdge`/`extImp` in convert requests are forwarded
/// verbatim to `convert_image` (null throughout M4).

import type { WorkerRequest, WorkerResponse } from '../lib/types';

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

async function ensureWasm(): Promise<void> {
  if (wasmReady) return;
  await init({ module_or_path: wasmUrl });
  wasmReady = true;
}

function runConvert(req: Extract<WorkerRequest, { type: 'convert' }>): void {
  running = true;
  try {
    const rgba = new Uint8Array(req.rgba);
    const out = convert_image(
      rgba,
      req.width,
      req.height,
      req.configJson,
      req.extEdge ? Array.from(req.extEdge.data) : null,
      req.extEdge?.w ?? 0,
      req.extEdge?.h ?? 0,
      req.extImp ? Array.from(req.extImp.data) : null,
      req.extImp?.w ?? 0,
      req.extImp?.h ?? 0,
    );
    const resultBytes = out.rgba;
    const response: WorkerResponse = {
      type: 'result',
      id: req.id,
      rgba: resultBytes.buffer.slice(0) as ArrayBuffer,
      width: out.width,
      height: out.height,
      paletteHex: out.palette_hex,
      elapsedMs: out.elapsed_ms,
    };
    const transfer: ArrayBuffer[] = [response.rgba as ArrayBuffer];
    if (out.has_debug) {
      const flat = out.debug_flattened_rgba;
      const edge = out.debug_edge_rgba;
      const imp = out.debug_importance_rgba;
      const prot = out.debug_protection_rgba;
      const pre = out.debug_pre_cleanup_rgba;
      if (flat && edge && imp && prot && pre) {
        const toBuf = (v: Uint8Array): ArrayBuffer => v.buffer.slice(0) as ArrayBuffer;
        response.debug = {
          workW: out.debug_work_width,
          workH: out.debug_work_height,
          targetW: out.debug_width,
          targetH: out.debug_height,
          flattened: toBuf(new Uint8Array(flat)),
          edge: toBuf(new Uint8Array(edge)),
          importance: toBuf(new Uint8Array(imp)),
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
