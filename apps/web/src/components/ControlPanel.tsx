import { useMemo, useState } from 'preact/hooks';
import type { JSX } from 'preact';
import type { AiStatus, PalettePreset, PipelineConfig, SceneChip } from '../lib/types';
import { parseHexPaste } from '../lib/image';
import { AiPanel } from './AiPanel';

export const PROFILES: { id: string; label: string; blurb: string }[] = [
  { id: 'photo-abstract', label: 'Photo Abstract', blurb: 'Photos & paintings — strong flattening' },
  { id: 'illustration-crisp', label: 'Illustration Crisp', blurb: 'Line art & flat colour — crisp edges' },
  { id: 'retro-console', label: 'Retro Console', blurb: 'PICO-8 snap + edge-gated dither' },
  { id: 'sprite-sheet', label: 'Sprite Sheet', blurb: 'Strict alpha sprites, gap repair' },
];

interface Props {
  config: PipelineConfig;
  onChange: (patch: Partial<PipelineConfig>) => void;
  onProfile: (profile: string) => void;
  presets: PalettePreset[];
  sourceW: number;
  sourceH: number;
  paletteHex: string[];
  elapsedMs: number | null;
  /** Output target height derived from width + aspect (display only). */
  derivedHeight: number;
  onExport1x: () => void;
  onExportUpscaled: (scale: number) => void;
  onExportPalette: (kind: 'hex' | 'gpl') => void;
  // --- Milestone 5 AI Scene Assist ---
  aiEnabled: boolean;
  onAiToggle: (v: boolean) => void;
  aiStrength: number;
  onAiStrength: (v: number) => void;
  aiStatus: AiStatus;
  sceneChips: SceneChip[];
  aiMs: number | null;
  aiCached: boolean;
  onAiClearCache: () => void;
  onAiLoadLocal: (file: File) => void;
}

function Row({ label, children, hint }: { label: string; children: JSX.Element | JSX.Element[]; hint?: string }) {
  return (
    <div class="flex items-center justify-between gap-3 py-1.5">
      <span class="text-xs text-neutral-300">
        {label}
        {hint && <span class="ml-1 text-neutral-500">({hint})</span>}
      </span>
      <span class="flex items-center gap-2">{children}</span>
    </div>
  );
}

function Toggle({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <label class="flex cursor-pointer items-center gap-2 text-xs text-neutral-300">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange((e.target as HTMLInputElement).checked)}
        class="h-4 w-4 accent-amber-400"
      />
      {label}
    </label>
  );
}

export function ControlPanel(props: Props) {
  const { config, onChange, presets, paletteHex } = props;
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [customText, setCustomText] = useState('');
  const [customError, setCustomError] = useState<string | null>(null);
  const [upscale, setUpscale] = useState(4);

  const isPresetPalette = config.palette_mode.mode === 'preset';
  const isCustom = config.palette_mode.mode === 'custom';

  const applyCustom = () => {
    const { colors, rejected } = parseHexPaste(customText);
    if (colors.length === 0) {
      setCustomError('No valid #RRGGBB colours found.');
      return;
    }
    if (rejected > 0) {
      setCustomError(`${rejected} token(s) ignored — expected #RRGGBB.`);
    } else {
      setCustomError(null);
    }
    onChange({ palette_mode: { mode: 'custom', colors: colors.slice(0, 256) } });
  };

  const paletteSourceValue = useMemo(() => {
    const m = config.palette_mode;
    if (m.mode === 'preset') return `preset:${m.preset}`;
    if (m.mode === 'custom') return 'custom';
    return 'auto';
  }, [config.palette_mode]);

  const onPaletteSource = (v: string) => {
    if (v === 'auto') onChange({ palette_mode: { mode: 'synthesized' } });
    else if (v === 'custom') onChange({ palette_mode: { mode: 'custom', colors: ['#000000', '#FFFFFF'] } });
    else onChange({ palette_mode: { mode: 'preset', preset: v.slice('preset:'.length) } });
  };

  return (
    <div class="flex h-full flex-col gap-4 overflow-y-auto p-4">
      {/* Profiles */}
      <section>
        <h2 class="mb-2 text-[11px] font-semibold uppercase tracking-widest text-neutral-500">Profile</h2>
        <div class="grid grid-cols-2 gap-2">
          {PROFILES.map((p) => (
            <button
              key={p.id}
              onClick={() => props.onProfile(p.id)}
              class={`rounded-lg border p-2.5 text-left transition-colors ${
                config.profile === p.id
                  ? 'border-amber-400/70 bg-amber-400/10'
                  : 'border-white/10 bg-white/[0.03] hover:border-white/25'
              }`}
            >
              <div class="text-[13px] font-semibold text-neutral-100">{p.label}</div>
              <div class="mt-0.5 text-[11px] leading-snug text-neutral-400">{p.blurb}</div>
            </button>
          ))}
        </div>
      </section>

      {/* AI Scene Assist (Milestone 5) */}
      <AiPanel
        enabled={props.aiEnabled}
        onToggle={props.onAiToggle}
        strength={props.aiStrength}
        onStrength={props.onAiStrength}
        status={props.aiStatus}
        chips={props.sceneChips}
        aiMs={props.aiMs}
        aiCached={props.aiCached}
        onClearCache={props.onAiClearCache}
        onLoadLocal={props.onAiLoadLocal}
      />

      {/* Primary controls */}
      <section>
        <h2 class="mb-1 text-[11px] font-semibold uppercase tracking-widest text-neutral-500">Output</h2>
        <Row label="Target width" hint={`${props.derivedHeight}px tall`}>
          <input
            type="range"
            min={24}
            max={256}
            value={config.target_width ?? 128}
            disabled={false}
            onInput={(e) => onChange({ target_width: Number((e.target as HTMLInputElement).value), target_height: null })}
            class="w-36 accent-amber-400"
          />
          <input
            type="number"
            min={24}
            max={256}
            value={config.target_width ?? 128}
            onChange={(e) => onChange({ target_width: Number((e.target as HTMLInputElement).value), target_height: null })}
            class="w-14 rounded bg-white/5 px-1.5 py-1 text-xs tabular-nums"
          />
        </Row>
        {!isPresetPalette && !isCustom && (
          <Row label="Palette size" hint={`${config.palette_size} colours`}>
            <input
              type="range"
              min={4}
              max={64}
              value={config.palette_size}
              onInput={(e) => onChange({ palette_size: Number((e.target as HTMLInputElement).value) })}
              class="w-36 accent-amber-400"
            />
            <input
              type="number"
              min={4}
              max={64}
              value={config.palette_size}
              onChange={(e) => onChange({ palette_size: Number((e.target as HTMLInputElement).value) })}
              class="w-14 rounded bg-white/5 px-1.5 py-1 text-xs tabular-nums"
            />
          </Row>
        )}
        <Row
          label="Texture clumping"
          hint={`${Math.round(config.texture_suppress * 100)}%`}
        >
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(config.texture_suppress * 100)}
            onInput={(e) =>
              onChange({ texture_suppress: Number((e.target as HTMLInputElement).value) / 100 })
            }
            class="w-36 accent-amber-400"
          />
          <input
            type="number"
            min={0}
            max={100}
            value={Math.round(config.texture_suppress * 100)}
            onChange={(e) =>
              onChange({
                texture_suppress:
                  Math.min(100, Math.max(0, Number((e.target as HTMLInputElement).value))) / 100,
              })
            }
            class="w-14 rounded bg-white/5 px-1.5 py-1 text-xs tabular-nums"
          />
        </Row>
        <Row label="Palette source">
          <select
            value={paletteSourceValue}
            onChange={(e) => onPaletteSource((e.target as HTMLSelectElement).value)}
            class="w-44 rounded bg-white/5 px-2 py-1.5 text-xs"
          >
            <option value="auto">Auto (Wu-Oklab)</option>
            {presets.map((p) => (
              <option key={p.name} value={`preset:${p.name}`}>
                {p.label} ({p.colors.length})
              </option>
            ))}
            <option value="custom">Custom hex…</option>
          </select>
        </Row>
        {isCustom && (
          <div class="mt-1 rounded-lg border border-white/10 bg-white/[0.03] p-2">
            <textarea
              value={customText}
              onInput={(e) => setCustomText((e.target as HTMLTextAreaElement).value)}
              placeholder={'Paste colours, e.g.\n#1A1C2C, #5D275D\n#B13E53 #EF7D57'}
              rows={4}
              class="w-full resize-none rounded bg-black/30 p-2 font-mono text-[11px] text-neutral-200 placeholder:text-neutral-600"
            />
            <div class="mt-1 flex items-center gap-2">
              <button
                onClick={applyCustom}
                class="rounded bg-amber-400/90 px-2.5 py-1 text-xs font-semibold text-neutral-900 hover:bg-amber-300"
              >
                Apply palette
              </button>
              {customError && <span class="text-[11px] text-red-300">{customError}</span>}
            </div>
          </div>
        )}
        <Row label="Base">
          <span class="text-xs tabular-nums text-neutral-400">
            {props.sourceW}×{props.sourceH}
            {props.elapsedMs !== null && (
              <>
                {' · '}
                <span class="text-amber-300">{props.elapsedMs.toFixed(1)} ms</span>
              </>
            )}
          </span>
        </Row>
      </section>

      {/* Live palette */}
      <section>
        <h2 class="mb-1.5 text-[11px] font-semibold uppercase tracking-widest text-neutral-500">
          Palette ({paletteHex.length})
        </h2>
        {paletteHex.length === 0 ? (
          <p class="text-xs text-neutral-500">No conversion yet.</p>
        ) : (
          <div class="flex flex-wrap gap-1">
            {paletteHex.map((hex) => (
              <button
                key={hex}
                title={`${hex} — click to copy`}
                onClick={() => navigator.clipboard?.writeText(hex).catch(() => undefined)}
                class="h-6 w-6 rounded-sm border border-white/15 transition-transform hover:scale-110"
                style={{ background: hex }}
              />
            ))}
          </div>
        )}
      </section>

      {/* Advanced accordion */}
      <section class="rounded-lg border border-white/10">
        <button
          onClick={() => setAdvancedOpen((o) => !o)}
          class="flex w-full items-center justify-between px-3 py-2 text-left text-[11px] font-semibold uppercase tracking-widest text-neutral-400 hover:text-neutral-200"
        >
          Advanced engine tuning
          <span>{advancedOpen ? '▾' : '▸'}</span>
        </button>
        {advancedOpen && (
          <div class="border-t border-white/10 px-3 py-2">
            <Row label="Kuwahara radius" hint={`${config.kuwahara_radius}`}>
              <input
                type="range" min={0} max={5} step={1} value={config.kuwahara_radius}
                onInput={(e) => onChange({ kuwahara_radius: Number((e.target as HTMLInputElement).value) })}
                class="w-32 accent-amber-400"
              />
            </Row>
            <Row label="Edge sensitivity" hint={config.edge_tau.toFixed(2)}>
              <input
                type="range" min={0} max={1} step={0.01} value={config.edge_tau}
                onInput={(e) => onChange({ edge_tau: Number((e.target as HTMLInputElement).value) })}
                class="w-32 accent-amber-400"
              />
            </Row>
            <Row label="Refinement passes" hint={`${config.refine_iterations}`}>
              <input
                type="range" min={0} max={5} step={1} value={config.refine_iterations}
                onInput={(e) => onChange({ refine_iterations: Number((e.target as HTMLInputElement).value) })}
                class="w-32 accent-amber-400"
              />
            </Row>
            <div class="mt-2 grid grid-cols-1 gap-1.5">
              <Toggle label="Orphan pruning (6a)" checked={config.orphan_prune} onChange={(v) => onChange({ orphan_prune: v })} />
              <Toggle label="Anti-AA snap (6b)" checked={config.aa_snap} onChange={(v) => onChange({ aa_snap: v })} />
              <Toggle label="Anti-jaggies 1px thinning (6c)" checked={config.anti_jaggies} onChange={(v) => onChange({ anti_jaggies: v })} />
              <Toggle label="Outline gap repair (6d)" checked={config.repair_outline_gaps} onChange={(v) => onChange({ repair_outline_gaps: v })} />
              <Toggle label="Selective outlining (6d)" checked={config.sel_out} onChange={(v) => onChange({ sel_out: v })} />
              <Toggle label="OKLCh hue shifting (S4)" checked={config.hue_shift} onChange={(v) => onChange({ hue_shift: v })} />
            </div>
            <Row label="Dithering">
              <select
                value={config.dither}
                onChange={(e) => onChange({ dither: (e.target as HTMLSelectElement).value })}
                class="w-36 rounded bg-white/5 px-2 py-1.5 text-xs"
              >
                <option value="none">Off</option>
                <option value="bayer">Edge-gated Bayer 4×4</option>
              </select>
            </Row>
            {config.dither !== 'none' && (
              <Row label="Dither strength" hint={config.dither_strength.toFixed(2)}>
                <input
                  type="range" min={0} max={1} step={0.05} value={config.dither_strength}
                  onInput={(e) => onChange({ dither_strength: Number((e.target as HTMLInputElement).value) })}
                  class="w-32 accent-amber-400"
                />
              </Row>
            )}
          </div>
        )}
      </section>

      {/* Export */}
      <section class="mt-auto">
        <h2 class="mb-2 text-[11px] font-semibold uppercase tracking-widest text-neutral-500">Export</h2>
        <div class="flex flex-wrap items-center gap-2">
          <button
            onClick={props.onExport1x}
            class="rounded bg-amber-400/90 px-3 py-1.5 text-xs font-semibold text-neutral-900 hover:bg-amber-300"
          >
            PNG 1×
          </button>
          <span class="flex items-center gap-1">
            <select
              value={upscale}
              onChange={(e) => setUpscale(Number((e.target as HTMLSelectElement).value))}
              class="rounded bg-white/5 px-1.5 py-1.5 text-xs"
            >
              <option value={4}>4×</option>
              <option value={8}>8×</option>
              <option value={16}>16×</option>
            </select>
            <button
              onClick={() => props.onExportUpscaled(upscale)}
              class="rounded bg-white/10 px-3 py-1.5 text-xs font-medium hover:bg-white/15"
            >
              PNG upscale
            </button>
          </span>
          <button
            onClick={() => props.onExportPalette('hex')}
            class="rounded bg-white/10 px-3 py-1.5 text-xs font-medium hover:bg-white/15"
          >
            Palette .hex
          </button>
          <button
            onClick={() => props.onExportPalette('gpl')}
            class="rounded bg-white/10 px-3 py-1.5 text-xs font-medium hover:bg-white/15"
          >
            Palette .gpl
          </button>
        </div>
      </section>
    </div>
  );
}
