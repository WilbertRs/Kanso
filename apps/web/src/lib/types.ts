// Shared types mirroring the Rust `PipelineConfig` JSON contract
// (kanso-core `config.rs`, serde feature) and the worker protocol.

/** Palette source, tagged-object encoding matching Rust serde. */
export type PaletteMode =
  | { mode: 'synthesized' }
  | { mode: 'preset'; preset: string }
  | { mode: 'custom'; colors: string[] };

/** Full pipeline configuration as exchanged JSON (field names = Rust). */
export interface PipelineConfig {
  target_width: number | null;
  target_height: number | null;
  palette_size: number;
  profile: string;
  debug: boolean;
  dither: string; // "none" | "bayer"
  dither_strength: number;
  w_smooth: number;
  w_contour: number;
  repair_outline_gaps: boolean;
  orphan_prune: boolean;
  aa_snap: boolean;
  alpha_strict: boolean;
  kuwahara_radius: number;
  /** Milestone 5 texture clumping strength 0..=1 (0 = crisp). */
  texture_suppress: number;
  importance_weight: number;
  palette_merge_tau: number;
  refine_iterations: number;
  anti_jaggies: boolean;
  sel_out: boolean;
  max_working_long_edge: number;
  edge_tau: number;
  strong_edge_tau: number;
  hue_shift: boolean;
  palette_mode: PaletteMode;
}

/** One built-in palette preset (from `list_palette_presets()`). */
export interface PalettePreset {
  name: string;
  label: string;
  colors: string[];
}

/** Optional external map (Milestone 5/6 semantic-AI output, model-grid sized). */
export interface ExternalMap {
  data: Float32Array;
  w: number;
  h: number;
}

/**
 * Semantic buckets (Milestone 5): every ADE20K class maps to exactly one
 * bucket, each with fixed flatten/importance guidance for the core plus a
 * Debug Inspector overlay colour. Defined here (main-thread side) so the
 * worker's `ade20k.ts` and the viewport legend can never drift apart.
 */
export type SemanticBucket = 'hero' | 'foliage' | 'architecture' | 'background';

export const BUCKET_INFO: Record<
  SemanticBucket,
  { label: string; flatten: number; importance: number; color: string; rgb: [number, number, number] }
> = {
  hero: {
    label: 'Subject',
    flatten: 0.08,
    importance: 0.98,
    color: '#f472b6',
    rgb: [244, 114, 182],
  },
  foliage: {
    label: 'Foliage / Plants',
    flatten: 0.85,
    importance: 0.6,
    color: '#34d399',
    rgb: [52, 211, 153],
  },
  architecture: {
    label: 'Architecture',
    flatten: 0.35,
    importance: 0.65,
    color: '#fbbf24',
    rgb: [251, 191, 36],
  },
  background: {
    label: 'Sky / Background',
    flatten: 0.95,
    importance: 0.18,
    color: '#38bdf8',
    rgb: [56, 189, 248],
  },
};

/** One detected-scene chip (coverage ≥ 1.5% of the image). */
export interface SceneChip {
  label: string;
  bucket: SemanticBucket;
  coverage: number; // 0..1 fraction of pixels
}

/** AI session/download status pushed from the worker (Milestone 5). */
export interface AiStatus {
  state: 'idle' | 'downloading' | 'loading' | 'ready' | 'error';
  /** Bytes received so far (download progress). */
  received?: number;
  /** Total model bytes, when the server reports content-length. */
  total?: number | null;
  /** Active execution provider once a session exists (WASM-only by design). */
  provider?: 'WASM SIMD';
  message?: string;
}

export type WorkerRequest =
  | { type: 'init' }
  | { type: 'meta' }
  | { type: 'config-for-profile'; profile: string }
  | { type: 'ai-set-enabled'; enabled: boolean }
  | {
      type: 'ai-image';
      imageId: string;
      rgba: ArrayBuffer;
      width: number;
      height: number;
    }
  | { type: 'ai-load-local-model'; bytes: ArrayBuffer }
  | { type: 'ai-clear-cache' }
  | {
      type: 'convert';
      id: number;
      /** Source identity for the worker-side semantic map cache. */
      imageId: string;
      rgba: ArrayBuffer;
      width: number;
      height: number;
      configJson: string;
      extEdge: ExternalMap | null;
      extImp: ExternalMap | null;
      extFlatten: ExternalMap | null;
      /** 0..1 semantic-map influence scaling (applied worker-side). */
      aiStrength: number;
    };

export interface DebugBuffers {
  workW: number;
  workH: number;
  targetW: number;
  targetH: number;
  flattened: ArrayBuffer;
  edge: ArrayBuffer;
  importance: ArrayBuffer;
  protection: ArrayBuffer;
  preCleanup: ArrayBuffer;
}

export type WorkerResponse =
  | { type: 'ready'; version: string }
  | {
      type: 'result';
      id: number;
      rgba: ArrayBuffer;
      width: number;
      height: number;
      paletteHex: string[];
      elapsedMs: number;
      debug?: DebugBuffers;
    }
  | { type: 'ai-status'; status: AiStatus }
  | {
      type: 'ai-maps';
      imageId: string;
      /** Bucket-colour overlay at cropped model-output size (e.g. 128×72), RGBA bytes. */
      overlay: ArrayBuffer;
      overlayW: number;
      overlayH: number;
      chips: SceneChip[];
      /** Inference wall time in ms (0 if served from cache). */
      ms: number;
      cached: boolean;
    }
  | { type: 'error'; id?: number; message: string };

/** Decoded source image held by the main thread. */
export interface SourceImage {
  /** Stable identity assigned at decode time (semantic-cache key). */
  id: string;
  /** Row-major RGBA bytes (length w*h*4). */
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  /** Object URL / data URL for <img> display + split-view original pane. */
  displayUrl: string;
  name: string;
}
