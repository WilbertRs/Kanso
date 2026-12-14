import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';
import tailwindcss from '@tailwindcss/vite';

// base is configurable for subpath deployments (e.g. GitHub Pages in M6):
//   VITE_BASE_PATH=/Kanso/ npm run build
export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? './',
  plugins: [preact(), tailwindcss()],
  worker: {
    format: 'es',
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
