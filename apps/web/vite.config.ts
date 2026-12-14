import { defineConfig } from 'vitest/config';
import preact from '@preact/preset-vite';
import tailwindcss from '@tailwindcss/vite';

// base is configurable for subpath deployments (e.g. GitHub Pages in M6):
//   VITE_BASE_PATH=/Kanso/ npm run build
// NOTE: the extern-wasm resolve condition (`onnxruntime-web-use-extern-wasm`)
// is deliberately NOT set — it would save only ~23 KB on the lazy ORT chunk
// (Milestone 6 measurement) at the cost of dev prebundling complexity.
export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? './',
  plugins: [preact(), tailwindcss()],
  worker: {
    format: 'es',
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
  server: {
    // Milestone 5: deliberately NO COOP/COEP headers. GitHub Pages (the M6
    // target) cannot send them, so the studio must work without
    // SharedArrayBuffer — onnxruntime-web runs single-threaded SIMD WASM
    // (see worker/onnx.ts, `crossOriginIsolated` check) and the Kanso WASM
    // core is single-threaded by design.
    headers: {},
  },
});
