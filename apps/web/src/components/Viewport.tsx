import { useEffect, useRef, useState } from 'preact/hooks';
import type { SourceImage } from '../lib/types';
import { BUCKET_INFO, type SemanticBucket } from '../lib/types';

export type ViewMode = 'split' | 'output' | 'side-by-side';
export type DebugLayer =
  | 'final'
  | 'flattened'
  | 'edge'
  | 'importance'
  | 'protection'
  | 'precleanup'
  | 'semantic';

interface Props {
  source: SourceImage | null;
  /** Right-pane image: the final output, or the selected debug layer. */
  rightImage: ImageData | null;
  rightLabel: string;
  mode: ViewMode;
  debugLayer: DebugLayer;
  onDebugLayer: (l: DebugLayer) => void;
  showGrid: boolean;
  onToggleGrid: () => void;
  busy: boolean;
  /** Whether AI Assist is on (gates the Semantic tab + legend). */
  aiEnabled: boolean;
}

const DEBUG_TABS: { id: DebugLayer; label: string; aiOnly?: boolean }[] = [
  { id: 'final', label: 'Final' },
  { id: 'flattened', label: 'Flattened (S1)' },
  { id: 'edge', label: 'Edge (S2)' },
  { id: 'importance', label: 'Importance (S2)' },
  { id: 'protection', label: 'Mask (S6)' },
  { id: 'precleanup', label: 'Pre-Cleanup (S5)' },
  { id: 'semantic', label: 'Semantic (AI)', aiOnly: true },
];

const LEGEND_ORDER: SemanticBucket[] = ['hero', 'foliage', 'architecture', 'background'];

/**
 * Studio viewport: original (left) vs result (right) with a draggable
 * split divider, wheel zoom (1–16×), drag pan, fit-to-screen, and an
 * optional 1px pixel-grid overlay (auto-shown at zoom ≥ 4× when enabled).
 * All scaling is nearest-neighbour (`imageSmoothingEnabled = false`).
 */
export function Viewport({
  source,
  rightImage,
  rightLabel,
  mode,
  debugLayer,
  onDebugLayer,
  showGrid,
  onToggleGrid,
  busy,
  aiEnabled,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [split, setSplit] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [fitScale, setFitScale] = useState(1);
  const dragRef = useRef<{ kind: 'pan' | 'split'; startX: number; startY: number; panX: number; panY: number } | null>(null);
  const [origBitmap, setOrigBitmap] = useState<CanvasImageSource | null>(null);
  const [rightBitmap, setRightBitmap] = useState<ImageBitmap | null>(null);

  // Decode source display image once per source change.
  useEffect(() => {
    let cancelled = false;
    if (!source) {
      setOrigBitmap(null);
      return;
    }
    const img = new Image();
    img.src = source.displayUrl;
    img.onload = () => {
      if (!cancelled) setOrigBitmap(img);
    };
    // HTMLImageElement is itself a valid drawImage source.
    if (img.complete && img.naturalWidth > 0) {
      setOrigBitmap(img);
    }
    return () => {
      cancelled = true;
    };
  }, [source]);

  useEffect(() => {
    let cancelled = false;
    if (!rightImage) {
      setRightBitmap(null);
      return;
    }
    createImageBitmap(rightImage).then((b) => {
      if (!cancelled) setRightBitmap(b);
    }).catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [rightImage]);

  // Fit scale: largest scale that fits content into the wrapper.
  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || !source) return;
    const ro = new ResizeObserver(() => {
      const rect = wrap.getBoundingClientRect();
      const s = Math.min(rect.width / source.width, rect.height / source.height);
      setFitScale(Math.max(0.01, s));
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [source]);

  // Reset view when a new source arrives.
  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSplit(0.5);
  }, [source]);

  const scale = fitScale * zoom;
  const gridVisible = showGrid && zoom >= 4;

  // --- render ---
  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap || !source) return;
    const rect = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#101318';
    ctx.fillRect(0, 0, rect.width, rect.height);

    const iw = source.width * scale;
    const ih = source.height * scale;
    const ox = (rect.width - iw) / 2 + pan.x;
    const oy = (rect.height - ih) / 2 + pan.y;

    // Checkerboard behind transparent areas of the source pane.
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, iw, ih);
    ctx.clip();
    const cs = 16;
    ctx.fillStyle = '#2a2f38';
    ctx.fillRect(ox, oy, iw, ih);
    ctx.fillStyle = '#1b1f26';
    for (let y = 0; y < ih / cs; y++) {
      for (let x = 0; x < iw / cs; x++) {
        if ((x + y) % 2 === 0) ctx.fillRect(ox + x * cs, oy + y * cs, cs, cs);
      }
    }
    ctx.restore();

    const drawOrig = () => {
      if (origBitmap) {
        ctx.drawImage(origBitmap, ox, oy, iw, ih);
      }
    };
    // Result/debug image fills the SAME display frame as the original
    // (ox, oy, iw×ih), regardless of its pixel dimensions. Drawing it at
    // native-proportional size (iw * outW/srcW) made a 128px result float
    // small in the middle of a 1024px input frame — the "output inside the
    // input" bug. Frame-fill keeps split-view aligned pixel-for-pixel.
    const drawRight = () => {
      if (rightBitmap) {
        ctx.drawImage(rightBitmap, ox, oy, iw, ih);
        return { rx: ox, ry: oy, rw: iw, rh: ih };
      }
      return null;
    };
    // Side-by-side panes: fit (preserve aspect) into a half-width frame so
    // neither pane is horizontally squished.
    const drawFit = (
      bmp: CanvasImageSource | null,
      bw: number,
      bh: number,
      fx: number,
      fy: number,
      fw: number,
      fh: number,
    ) => {
      if (!bmp || bw <= 0 || bh <= 0) return;
      const s = Math.min(fw / bw, fh / bh);
      const w = bw * s;
      const h = bh * s;
      ctx.drawImage(bmp, fx + (fw - w) / 2, fy + (fh - h) / 2, w, h);
    };

    if (mode === 'split') {
      // Original full, output clipped to the right of the divider.
      // If no result has arrived yet (engine still loading or failed), the
      // right side must NOT show the original — that made a dead worker look
      // like "input = output, success". Paint the checkerboard there instead
      // (same rule as Output mode below); the banner/toolbar explains why.
      drawOrig();
      const divX = ox + iw * split;
      const hasResult = rightBitmap !== null;
      if (!hasResult) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(divX, oy, ox + iw - divX, ih);
        ctx.clip();
        ctx.fillStyle = '#2a2f38';
        ctx.fillRect(divX, oy, ox + iw - divX, ih);
        ctx.fillStyle = '#1b1f26';
        for (let y = 0; y < ih / cs; y++) {
          for (let x = 0; x < divX + (ox + iw - divX) / cs; x++) {
            if ((x + y) % 2 === 0) ctx.fillRect(divX + x * cs, oy + y * cs, cs, cs);
          }
        }
        ctx.restore();
      } else {
        ctx.save();
        ctx.beginPath();
        ctx.rect(divX, oy, ox + iw - divX, ih);
        ctx.clip();
        drawRight();
        ctx.restore();
      }
      // Divider line + handle.
      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(divX, oy);
      ctx.lineTo(divX, oy + ih);
      ctx.stroke();
      ctx.fillStyle = '#e8b64c';
      ctx.beginPath();
      ctx.arc(divX, oy + ih / 2, 10, 0, Math.PI * 2);
      ctx.fill();
    } else if (mode === 'output') {
      // No fallback to the original: if no result has arrived (engine
      // still loading or failed), the pane stays on the checkerboard and
      // the toolbar shows "converting…" / the error banner explains why.
      // Silently echoing the input here masked a dead worker as success.
      drawRight();
    } else {
      // side-by-side: original left half, result right half, same frame height.
      // Each fitted (aspect preserved) into its half — with matching aspect
      // ratios (debug work-res layers aside) both fill their frame exactly.
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, iw / 2, ih);
      ctx.clip();
      drawFit(origBitmap, source.width, source.height, ox, oy, iw / 2, ih);
      ctx.restore();
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox + iw / 2, oy, iw / 2, ih);
      ctx.clip();
      // No result yet (engine loading/failed): leave checkerboard — never
      // echo the original into the output pane (masks a dead worker).
      if (rightBitmap && rightImage) {
        drawFit(rightBitmap, rightImage.width, rightImage.height, ox + iw / 2, oy, iw / 2, ih);
      }
      ctx.restore();
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox + iw / 2, oy);
      ctx.lineTo(ox + iw / 2, oy + ih);
      ctx.stroke();
    }

    // Pixel grid overlay on the right pane (frame-filled: result spans the
    // full iw×ih frame at ox,oy, so cells are iw/outW × ih/outH display px).
    if (gridVisible && rightImage && (mode === 'split' || mode === 'output')) {
      const cellW = iw / rightImage.width;
      const cellH = ih / rightImage.height;
      if (cellW >= 4 && cellH >= 4) {
        ctx.strokeStyle = 'rgba(0,0,0,0.28)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let gx = 0; gx <= rightImage.width; gx++) {
          const px = ox + gx * cellW + 0.5;
          ctx.moveTo(px, oy);
          ctx.lineTo(px, oy + ih);
        }
        for (let gy = 0; gy <= rightImage.height; gy++) {
          const py = oy + gy * cellH + 0.5;
          ctx.moveTo(ox, py);
          ctx.lineTo(ox + iw, py);
        }
        ctx.stroke();
      }
    }
  }, [source, origBitmap, rightBitmap, rightImage, mode, split, zoom, pan, fitScale, gridVisible, scale]);

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const factor = Math.exp(-e.deltaY * 0.0015);
    setZoom((z) => Math.min(16, Math.max(1, z * factor)));
  };

  const onPointerDown = (e: PointerEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture(e.pointerId);
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const iw = source ? source.width * scale : 0;
    const ox = source ? (rect.width - iw) / 2 + pan.x : 0;
    const divX = ox + iw * split;
    const nearDivider = mode === 'split' && Math.abs(x - divX) < 10;
    dragRef.current = {
      kind: nearDivider ? 'split' : 'pan',
      startX: e.clientX,
      startY: e.clientY,
      panX: pan.x,
      panY: pan.y,
    };
  };

  const onPointerMove = (e: PointerEvent) => {
    const d = dragRef.current;
    const canvas = canvasRef.current;
    if (!d || !canvas || !source) return;
    if (d.kind === 'pan') {
      setPan({ x: d.panX + (e.clientX - d.startX), y: d.panY + (e.clientY - d.startY) });
    } else {
      const rect = canvas.getBoundingClientRect();
      const iw = source.width * scale;
      const ox = (rect.width - iw) / 2 + pan.x;
      const x = e.clientX - rect.left;
      setSplit(Math.min(0.98, Math.max(0.02, (x - ox) / iw)));
    }
  };

  const endDrag = () => {
    dragRef.current = null;
  };

  const fit = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  return (
    <div class="flex h-full flex-col">
      {/* toolbar */}
      <div class="flex items-center gap-2 border-b border-white/10 px-3 py-2">
        <div class="flex gap-1" role="tablist" aria-label="Debug layers">
          {DEBUG_TABS.filter((t) => !t.aiOnly || aiEnabled).map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={debugLayer === t.id}
              onClick={() => onDebugLayer(t.id)}
              class={`rounded px-2 py-1 text-xs font-medium transition-colors ${
                debugLayer === t.id
                  ? 'bg-amber-400/90 text-neutral-900'
                  : 'bg-white/5 text-neutral-300 hover:bg-white/10'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div class="ml-auto flex items-center gap-2 text-xs text-neutral-400">
          {busy && <span class="animate-pulse text-amber-300">converting…</span>}
          <span>{rightLabel}</span>
          <button
            onClick={() => setZoom((z) => Math.max(1, z / 1.5))}
            class="rounded bg-white/5 px-2 py-1 hover:bg-white/10"
            title="Zoom out"
          >
            −
          </button>
          <span class="w-10 text-center tabular-nums">{zoom.toFixed(1)}×</span>
          <button
            onClick={() => setZoom((z) => Math.min(16, z * 1.5))}
            class="rounded bg-white/5 px-2 py-1 hover:bg-white/10"
            title="Zoom in"
          >
            +
          </button>
          <button onClick={fit} class="rounded bg-white/5 px-2 py-1 hover:bg-white/10">
            Fit
          </button>
          <label class="flex items-center gap-1" title="Show 1px grid at zoom ≥ 4×">
            <input type="checkbox" checked={showGrid} onChange={() => onToggleGrid()} class="accent-amber-400" />
            Grid
          </label>
        </div>
      </div>
      {/* canvas */}
      <div
        ref={wrapRef}
        class="relative flex-1 touch-none overflow-hidden bg-[#101318]"
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        {source ? (
          <canvas ref={canvasRef} class="absolute inset-0 h-full w-full cursor-move" />
        ) : (
          <div class="flex h-full items-center justify-center text-center text-sm text-neutral-500">
            Drop an image, click Open, or paste (Ctrl+V)
          </div>
        )}
        {aiEnabled && debugLayer === 'semantic' && (
          <div
            class="pointer-events-none absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-3 rounded-full bg-black/60 px-3 py-1.5 backdrop-blur"
            aria-label="Semantic bucket legend"
          >
            {LEGEND_ORDER.map((b) => (
              <span key={b} class="flex items-center gap-1.5 text-[11px] text-neutral-200">
                <span
                  class="h-2.5 w-2.5 rounded-sm"
                  style={{ background: BUCKET_INFO[b].color }}
                />
                {BUCKET_INFO[b].label}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
