import type { AiStatus, SceneChip } from '../lib/types';
import { BUCKET_INFO } from '../lib/types';

interface Props {
  enabled: boolean;
  onToggle: (v: boolean) => void;
  strength: number; // 0..1
  onStrength: (v: number) => void;
  status: AiStatus;
  chips: SceneChip[];
  aiMs: number | null;
  aiCached: boolean;
  onClearCache: () => void;
  onLoadLocal: (file: File) => void;
}

/**
 * Milestone 5 "AI Scene Assist" card, top of the control panel. One-click
 * toggle between pure-math and semantic-AI modes; first enable downloads
 * the ~4.4 MB quantized SegFormer once (IndexedDB-cached forever after).
 * Extracted from ControlPanel so that file stays under the size guideline.
 */
export function AiPanel(props: Props) {
  const { status, chips } = props;
  const downloading = status.state === 'downloading';
  const progress =
    downloading && status.total && status.total > 0
      ? Math.min(1, (status.received ?? 0) / status.total)
      : null;
  const mb = (n: number) => `${(n / 1_048_576).toFixed(1)} MB`;

  return (
    <section class="rounded-lg border border-white/10 bg-white/[0.03] p-3">
      <div class="flex items-center justify-between">
        <h2 class="text-[11px] font-semibold uppercase tracking-widest text-neutral-400">
          AI Scene Assist
        </h2>
        <label class="flex cursor-pointer items-center gap-2 text-xs text-neutral-200">
          <input
            type="checkbox"
            checked={props.enabled}
            onChange={(e) => props.onToggle((e.target as HTMLInputElement).checked)}
            class="h-4 w-4 accent-amber-400"
          />
          {props.enabled ? 'Semantic AI' : 'Pure Math'}
        </label>
      </div>
      <p class="mt-1 text-[11px] leading-snug text-neutral-500">
        {props.enabled
          ? 'SegFormer segments the photo once; foliage clumps, subjects stay crisp.'
          : 'Auto-downloads a ~4.4 MB model once, then works offline.'}
      </p>

      {props.enabled && (
        <div class="mt-2">
          {status.state === 'downloading' && (
            <div>
              <div class="mb-1 text-[11px] text-neutral-400">
                Downloading SegFormer AI…{' '}
                <span class="tabular-nums text-amber-300">
                  {mb(status.received ?? 0)}
                  {status.total ? ` / ${mb(status.total)}` : ''}
                </span>
              </div>
              <div class="h-1.5 overflow-hidden rounded bg-white/10">
                <div
                  class="h-full rounded bg-amber-400 transition-all"
                  style={{ width: progress !== null ? `${Math.round(progress * 100)}%` : '15%' }}
                />
              </div>
            </div>
          )}
          {status.state === 'loading' && (
            <div class="text-[11px] text-neutral-400">Loading model…</div>
          )}
          {status.state === 'ready' && (
            <div class="flex items-center gap-2 text-[11px]">
              <span class="rounded bg-emerald-400/15 px-1.5 py-0.5 font-semibold text-emerald-300">
                Ready • {status.provider ?? 'WASM SIMD'}
              </span>
              {status.message && <span class="text-neutral-500">{status.message}</span>}
              {props.aiMs !== null && (
                <span class="tabular-nums text-neutral-500">
                  AI: {props.aiCached ? 'cached' : `${props.aiMs.toFixed(0)} ms`}
                </span>
              )}
            </div>
          )}
          {status.state === 'error' && (
            <div class="rounded bg-red-400/10 px-2 py-1 text-[11px] text-red-200">
              {status.message ?? 'AI unavailable — pure-math mode continues.'}
            </div>
          )}

          <div class="mt-2.5 flex items-center justify-between gap-3">
            <span class="text-xs text-neutral-300">
              AI strength{' '}
              <span class="tabular-nums text-neutral-500">
                {Math.round(props.strength * 100)}%
              </span>
            </span>
            <input
              type="range"
              min={0}
              max={100}
              value={Math.round(props.strength * 100)}
              onInput={(e) =>
                props.onStrength(Number((e.target as HTMLInputElement).value) / 100)
              }
              class="w-36 accent-amber-400"
            />
          </div>

          {chips.length > 0 && (
            <div class="mt-2 flex flex-wrap gap-1">
              {chips.map((c) => (
                <span
                  key={c.label}
                  title={`${BUCKET_INFO[c.bucket].label} · ${Math.round(c.coverage * 100)}%`}
                  class="inline-flex items-center gap-1 rounded-full bg-white/5 px-2 py-0.5 text-[10px] text-neutral-300"
                >
                  <span
                    class="h-2 w-2 rounded-full"
                    style={{ background: BUCKET_INFO[c.bucket].color }}
                  />
                  {c.label}
                  <span class="text-neutral-500">{Math.round(c.coverage * 100)}%</span>
                </span>
              ))}
            </div>
          )}

          <div class="mt-2.5 flex items-center gap-2">
            <button
              onClick={props.onClearCache}
              class="rounded bg-white/10 px-2 py-1 text-[11px] text-neutral-300 hover:bg-white/15"
            >
              Clear cache
            </button>
            <label class="cursor-pointer rounded bg-white/10 px-2 py-1 text-[11px] text-neutral-300 hover:bg-white/15">
              Load local .onnx
              <input
                type="file"
                accept=".onnx"
                class="hidden"
                onChange={(e) => {
                  const f = (e.target as HTMLInputElement).files?.[0];
                  if (f) props.onLoadLocal(f);
                }}
              />
            </label>
          </div>
        </div>
      )}
    </section>
  );
}
