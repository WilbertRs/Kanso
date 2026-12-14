import { useCallback, useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { Viewport, type DebugLayer, type ViewMode } from './components/Viewport';
import { ControlPanel } from './components/ControlPanel';
import { decodeImage, downloadBlob, encodePng, paletteGplText, paletteHexText, upscaleNN } from './lib/image';
import type {
  AiStatus,
  DebugBuffers,
  PalettePreset,
  PipelineConfig,
  SceneChip,
  SourceImage,
  WorkerResponse,
} from './lib/types';

const SAMPLES = [
  { file: 'foliage_landscape.png', label: 'Leafy landscape' },
  { file: 'gradient_silhouette.png', label: 'Sunset portrait' },
  { file: 'alpha_sprite_star.png', label: 'Alpha sprite' },
  { file: 'concentric_rings.png', label: 'Rings & badges' },
  { file: 'diag_lines.png', label: 'Diagonal lines' },
];

const DEBUG_LAYER_KEYS: Record<
  Exclude<DebugLayer, 'final' | 'semantic'>,
  'flattened' | 'edge' | 'importance' | 'protection' | 'preCleanup'
> = {
  flattened: 'flattened',
  edge: 'edge',
  importance: 'importance',
  protection: 'protection',
  precleanup: 'preCleanup',
};

export function App() {
  const workerRef = useRef<Worker | null>(null);
  const nextIdRef = useRef(1);
  const latestIdRef = useRef(0);
  const configRef = useRef<PipelineConfig | null>(null);
  const sourceRef = useRef<SourceImage | null>(null);

  const [source, setSource] = useState<SourceImage | null>(null);
  const [config, setConfig] = useState<PipelineConfig | null>(null);
  const [presets, setPresets] = useState<PalettePreset[]>([]);
  const [resultRgba, setResultRgba] = useState<ArrayBuffer | null>(null);
  const [resultSize, setResultSize] = useState({ w: 0, h: 0 });
  const [paletteHex, setPaletteHex] = useState<string[]>([]);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [debug, setDebug] = useState<DebugBuffers | null>(null);
  const [debugLayer, setDebugLayer] = useState<DebugLayer>('final');
  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [showGrid, setShowGrid] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  // Milestone 5 AI Scene Assist state.
  const [aiEnabled, setAiEnabled] = useState(false);
  const [aiStrength, setAiStrength] = useState(0.7);
  const [aiStatus, setAiStatus] = useState<AiStatus>({ state: 'idle' });
  const [sceneChips, setSceneChips] = useState<SceneChip[]>([]);
  const [aiMs, setAiMs] = useState<number | null>(null);
  const [aiCached, setAiCached] = useState(false);
  const [semanticImage, setSemanticImage] = useState<ImageData | null>(null);
  const semanticOverlaysRef = useRef(new Map<string, ImageData>());
  const aiEnabledRef = useRef(false);
  const aiStrengthRef = useRef(0.7);
  const debugCacheRef = useRef<{ key: string; buffers: DebugBuffers } | null>(null);

  // Boot: spawn worker, fetch default config + presets (via worker init +
  // direct fetch of config through worker round-trip? The bridge exposes
  // sync fns only inside the worker; main thread asks via messages below).
  useEffect(() => {
    const worker = new Worker(new URL('./worker/kanso.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = worker;
    worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      if (msg.type === 'ready') {
        // Configs/presets come from Rust helpers exposed through the
        // worker module's init path (see requestMeta below).
        requestMeta();
        return;
      }
      // Milestone 5 AI channels (checked before stale-id filtering).
      if (msg.type === 'ai-status') {
        setAiStatus(msg.status);
        return;
      }
      if (msg.type === 'ai-maps') {
        const current = sourceRef.current;
        if (!current || msg.imageId !== current.id) return;
        const overlay = new ImageData(
          new Uint8ClampedArray(msg.overlay.slice(0)),
          msg.overlayW,
          msg.overlayH,
        );
        semanticOverlaysRef.current.set(msg.imageId, overlay);
        setSemanticImage(overlay);
        setSceneChips(msg.chips);
        setAiMs(msg.ms);
        setAiCached(msg.cached);
        // Maps are now available worker-side: reconvert so the effect
        // picks them up (worker substitutes cached maps by imageId).
        const cfg = configRef.current;
        if (cfg && current) runConvert(current, cfg, debugLayer !== 'final' && debugLayer !== 'semantic');
        return;
      }
      if (msg.type === 'error') {
        if (msg.id !== undefined && msg.id !== latestIdRef.current) return;
        setBusy(false);
        setError(msg.message);
        return;
      }
      // result: drop stale (a newer request superseded this one)
      if (msg.id !== latestIdRef.current) return;
      setBusy(false);
      setError(null);
      setResultRgba(msg.rgba);
      setResultSize({ w: msg.width, h: msg.height });
      setPaletteHex(msg.paletteHex);
      setElapsedMs(msg.elapsedMs);
      if (msg.debug) {
        setDebug(msg.debug);
        const cfg = configRef.current;
        if (cfg) {
          debugCacheRef.current = { key: configKey(cfg), buffers: msg.debug };
        }
      }
    };
    worker.onerror = (e) => {
      setBusy(false);
      setError(`worker error: ${e.message}`);
    };
    worker.postMessage({ type: 'init' } satisfies { type: 'init' });
    return () => worker.terminate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const requestMeta = useCallback(async () => {
    // Pull default config + presets by asking the worker through a
    // lightweight side channel: the worker module re-exports them via
    // its init response in M4+ (worker handles 'meta' internally).
    const w = workerRef.current;
    if (!w) return;
    const onMsg = (ev: MessageEvent) => {
      const m = ev.data as { type?: string; configJson?: string; presetsJson?: string };
      if (m.type === 'meta') {
        w.removeEventListener('message', onMsg);
        try {
          if (m.configJson) {
            const cfg = JSON.parse(m.configJson) as PipelineConfig;
            setConfig(cfg);
            configRef.current = cfg;
          } else {
            setError('engine returned no default config');
          }
          if (m.presetsJson) {
            setPresets(JSON.parse(m.presetsJson) as PalettePreset[]);
          }
        } catch (e) {
          setError(`invalid engine metadata: ${e instanceof Error ? e.message : String(e)}`);
        }
      }
    };
    w.addEventListener('message', onMsg);
    w.postMessage({ type: 'meta' });
    // Auto-load the first sample so the studio is alive on first paint.
    // NOTE: must use the `samples/` prefix like the header buttons —
    // a bare filename hits Vite's SPA fallback (200 text/html), which
    // createImageBitmap cannot decode.
    void loadSource(`samples/${SAMPLES[0].file}`, SAMPLES[0].label, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const configKey = (cfg: PipelineConfig) =>
    JSON.stringify({ ...cfg, debug: true });

  const runConvert = useCallback(
    (src: SourceImage, cfg: PipelineConfig, wantDebug: boolean) => {
      const w = workerRef.current;
      if (!w) return;
      const id = nextIdRef.current++;
      latestIdRef.current = id;
      setBusy(true);
      const effective: PipelineConfig = { ...cfg, debug: wantDebug };
      const rgbaCopy = src.rgba.buffer.slice(0) as ArrayBuffer;
      w.postMessage(
        {
          type: 'convert',
          id,
          imageId: src.id,
          rgba: rgbaCopy,
          width: src.width,
          height: src.height,
          configJson: JSON.stringify(effective),
          // Worker substitutes cached semantic maps by imageId when AI is
          // on; explicit maps stay null on the main thread (Milestone 5).
          extEdge: null,
          extImp: null,
          extFlatten: null,
          aiStrength: aiStrengthRef.current,
        },
        [rgbaCopy],
      );
    },
    [],
  );

  // Re-convert whenever config/source changes (latest-wins in worker).
  useEffect(() => {
    if (!source || !config) return;
    sourceRef.current = source;
    configRef.current = config;
    // Semantic layer is served from App state (worker overlay), never
    // from Rust debug buffers.
    const wantDebug = debugLayer !== 'final' && debugLayer !== 'semantic';
    if (wantDebug) {
      const cached = debugCacheRef.current;
      if (cached && cached.key === configKey(config)) {
        setDebug(cached.buffers);
        // Still need final pixels for this config if result is stale.
        const fresh =
          resultSize.w > 0 &&
          resultRgba !== null &&
          lastKeyRef.current === configKey({ ...config, debug: false });
        if (fresh) return;
      }
    }
    lastKeyRef.current = configKey({ ...config, debug: false });
    runConvert(source, config, wantDebug);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, config, debugLayer, aiStrength]);

  const lastKeyRef = useRef('');

  const loadSource = useCallback(async (blobOrUrl: Blob | string, name: string, _isSample = false) => {
    try {
      const src = await decodeImage(blobOrUrl, name);
      setSource(src);
      sourceRef.current = src;
      setDebug(null);
      debugCacheRef.current = null;
      setDebugLayer('final');
      // Milestone 5: fresh identity ⇒ fresh semantic overlay/chips; if AI
      // is on, segment this image once (worker side-channel, copy sent).
      setSceneChips([]);
      setAiMs(null);
      setAiCached(false);
      setSemanticImage(semanticOverlaysRef.current.get(src.id) ?? null);
      if (aiEnabledRef.current) {
        const copy = src.rgba.buffer.slice(0) as ArrayBuffer;
        workerRef.current?.postMessage(
          { type: 'ai-image', imageId: src.id, rgba: copy, width: src.width, height: src.height },
          [copy],
        );
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  // --- Milestone 5 AI handlers ---
  const onAiToggle = useCallback((enabled: boolean) => {
    setAiEnabled(enabled);
    aiEnabledRef.current = enabled;
    const w = workerRef.current;
    if (!w) return;
    w.postMessage({ type: 'ai-set-enabled', enabled });
    if (enabled && sourceRef.current) {
      const src = sourceRef.current;
      const copy = src.rgba.buffer.slice(0) as ArrayBuffer;
      w.postMessage(
        { type: 'ai-image', imageId: src.id, rgba: copy, width: src.width, height: src.height },
        [copy],
      );
    }
  }, []);

  const onAiStrength = useCallback((v: number) => {
    setAiStrength(v);
    aiStrengthRef.current = v;
  }, []);

  const onAiClearCache = useCallback(() => {
    workerRef.current?.postMessage({ type: 'ai-clear-cache' });
    setSceneChips([]);
    setAiMs(null);
    setAiCached(false);
    setSemanticImage(null);
    semanticOverlaysRef.current.clear();
  }, []);

  const onAiLoadLocal = useCallback(
    async (file: File) => {
      const bytes = await file.arrayBuffer();
      setAiEnabled(true);
      aiEnabledRef.current = true;
      workerRef.current?.postMessage({ type: 'ai-load-local-model', bytes }, [bytes]);
    },
    [],
  );

  const onProfile = useCallback(
    (profile: string) => {
      const w = workerRef.current;
      if (!w) return;
      const onMsg = (ev: MessageEvent) => {
        const m = ev.data as { type?: string; configJson?: string; forProfile?: string };
        if (m.type === 'config' && m.forProfile === profile && m.configJson) {
          w.removeEventListener('message', onMsg);
          try {
            const cfg = JSON.parse(m.configJson) as PipelineConfig;
            // Preserve canvas size choices across profile switches.
            setConfig((prev) =>
              prev
                ? { ...cfg, target_width: prev.target_width, target_height: prev.target_height }
                : cfg,
            );
          } catch {
            /* ignore */
          }
        }
      };
      w.addEventListener('message', onMsg);
      w.postMessage({ type: 'config-for-profile', profile });
    },
    [],
  );

  const patchConfig = useCallback((patch: Partial<PipelineConfig>) => {
    setConfig((prev) => (prev ? { ...prev, ...patch } : prev));
  }, []);

  // --- right-pane image (final or debug layer) ---
  const rightImage = useMemo<ImageData | null>(() => {
    // Semantic (AI) layer: worker overlay from App state, NN-upscaled by
    // the viewport renderer (chunky blocks are desired at 128×128).
    if (debugLayer === 'semantic') {
      return semanticImage;
    }
    if (debugLayer !== 'final' && debug) {
      const key = DEBUG_LAYER_KEYS[debugLayer];
      const buf = debug[key];
      const isWork = key === 'flattened' || key === 'edge' || key === 'importance';
      const w = isWork ? debug.workW : debug.targetW;
      const h = isWork ? debug.workH : debug.targetH;
      if (buf && w > 0 && h > 0) {
        return new ImageData(new Uint8ClampedArray(buf.slice(0)), w, h);
      }
      return null;
    }
    if (resultRgba && resultSize.w > 0) {
      return new ImageData(new Uint8ClampedArray(resultRgba.slice(0)), resultSize.w, resultSize.h);
    }
    return null;
  }, [debugLayer, debug, resultRgba, resultSize, semanticImage]);

  const rightLabel = useMemo(() => {
    if (!rightImage) return '';
    return `${rightImage.width}×${rightImage.height}`;
  }, [rightImage]);

  const derivedHeight = useMemo(() => {
    if (!config?.target_width || !source) return 0;
    return Math.max(1, Math.round((config.target_width * source.height) / source.width));
  }, [config?.target_width, source]);

  // --- exports ---
  const exportPng = async (scale: number) => {
    if (!resultRgba || resultSize.w === 0) return;
    const base = source?.name.replace(/\.[^.]+$/, '') ?? 'kanso';
    const raw = new Uint8Array(resultRgba);
    const bytes = scale === 1 ? raw : upscaleNN(raw, resultSize.w, resultSize.h, scale);
    const blob = await encodePng(bytes, resultSize.w * scale, resultSize.h * scale);
    downloadBlob(blob, `${base}_kanso_${resultSize.w * scale}x${resultSize.h * scale}.png`);
  };

  const exportPalette = (kind: 'hex' | 'gpl') => {
    if (paletteHex.length === 0) return;
    const text = kind === 'hex' ? paletteHexText(paletteHex) : paletteGplText(paletteHex);
    downloadBlob(new Blob([text], { type: 'text/plain' }), `kanso_palette.${kind}`);
  };

  // --- input handlers ---
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer?.files?.[0];
    if (f) void loadSource(f, f.name);
  };
  const onPaste = (e: ClipboardEvent) => {
    const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith('image/'));
    const file = item?.getAsFile();
    if (file) {
      e.preventDefault();
      void loadSource(file, 'pasted-image');
    }
  };
  useEffect(() => {
    window.addEventListener('paste', onPaste as EventListener);
    return () => window.removeEventListener('paste', onPaste as EventListener);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      class="flex h-screen flex-col bg-[#0b0e13] text-neutral-200"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
    >
      {/* header */}
      <header class="flex items-center gap-3 border-b border-white/10 px-4 py-2.5">
        <div class="flex items-center gap-2">
          <span class="flex h-7 w-7 items-center justify-center rounded-md bg-amber-400 text-sm font-black text-neutral-900">
            K
          </span>
          <div>
            <div class="text-sm font-bold leading-none tracking-wide">KANSO</div>
            <div class="text-[10px] leading-none text-neutral-500">deterministic pixel-art studio</div>
          </div>
        </div>
        <div class="mx-auto flex items-center gap-1 rounded-lg bg-white/5 p-1">
          {(
            [
              ['split', 'Split'],
              ['output', 'Output'],
              ['side-by-side', 'Side-by-side'],
            ] as [ViewMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              onClick={() => setViewMode(m)}
              class={`rounded px-2.5 py-1 text-xs font-medium ${
                viewMode === m ? 'bg-amber-400/90 text-neutral-900' : 'text-neutral-300 hover:bg-white/10'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <label class="cursor-pointer rounded bg-white/10 px-3 py-1.5 text-xs font-medium hover:bg-white/15">
          Open image…
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif,image/avif"
            class="hidden"
            onChange={(e) => {
              const f = (e.target as HTMLInputElement).files?.[0];
              if (f) void loadSource(f, f.name);
            }}
          />
        </label>
        <div class="hidden items-center gap-1 md:flex">
          {SAMPLES.map((s) => (
            <button
              key={s.file}
              title={s.label}
              onClick={() => void loadSource(`samples/${s.file}`, s.label, true)}
              class="rounded bg-white/5 px-2 py-1.5 text-[11px] text-neutral-300 hover:bg-white/10"
            >
              {s.label}
            </button>
          ))}
        </div>
      </header>

      {error && (
        <div class="border-b border-red-400/30 bg-red-400/10 px-4 py-1.5 text-xs text-red-200">
          {error}
        </div>
      )}

      <div class="flex min-h-0 flex-1">
        {/* viewport */}
        <main class="relative min-w-0 flex-1">
          <Viewport
            source={source}
            rightImage={rightImage}
            rightLabel={rightLabel}
            mode={viewMode}
            debugLayer={debugLayer}
            onDebugLayer={setDebugLayer}
            showGrid={showGrid}
            onToggleGrid={() => setShowGrid((g) => !g)}
            busy={busy}
            aiEnabled={aiEnabled}
          />
          {dragOver && (
            <div class="pointer-events-none absolute inset-0 flex items-center justify-center bg-amber-400/10 text-lg font-semibold text-amber-200">
              Drop to convert
            </div>
          )}
        </main>
        {/* sidebar */}
        <aside class="w-[320px] shrink-0 border-l border-white/10 bg-[#0e1117]">
          {config ? (
            <ControlPanel
              config={config}
              onChange={patchConfig}
              onProfile={onProfile}
              presets={presets}
              sourceW={source?.width ?? 0}
              sourceH={source?.height ?? 0}
              paletteHex={paletteHex}
              elapsedMs={elapsedMs}
              derivedHeight={derivedHeight}
              onExport1x={() => void exportPng(1)}
              onExportUpscaled={(s) => void exportPng(s)}
              onExportPalette={exportPalette}
              aiEnabled={aiEnabled}
              onAiToggle={onAiToggle}
              aiStrength={aiStrength}
              onAiStrength={onAiStrength}
              aiStatus={aiStatus}
              sceneChips={sceneChips}
              aiMs={aiMs}
              aiCached={aiCached}
              onAiClearCache={onAiClearCache}
              onAiLoadLocal={(f) => void onAiLoadLocal(f)}
            />
          ) : (
            <div class="p-4 text-sm text-neutral-500">Loading engine…</div>
          )}
        </aside>
      </div>
    </div>
  );
}
