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

/** Optional external map (M5 ONNX injection point; always null in M4). */
export interface ExternalMap {
  data: Float32Array;
  w: number;
  h: number;
}

export type WorkerRequest =
  | { type: 'init' }
  | { type: 'meta' }
  | { type: 'config-for-profile'; profile: string }
  | {
      type: 'convert';
      id: number;
      rgba: ArrayBuffer;
      width: number;
      height: number;
      configJson: string;
      extEdge: ExternalMap | null;
      extImp: ExternalMap | null;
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
  | { type: 'error'; id?: number; message: string };

/** Decoded source image held by the main thread. */
export interface SourceImage {
  /** Row-major RGBA bytes (length w*h*4). */
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  /** Object URL / data URL for <img> display + split-view original pane. */
  displayUrl: string;
  name: string;
}
