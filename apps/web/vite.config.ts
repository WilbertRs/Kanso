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
    // No SharedArrayBuffer in M4 (no ONNX threads yet — M5 will add COOP/COEP).
    headers: {},
  },
});
