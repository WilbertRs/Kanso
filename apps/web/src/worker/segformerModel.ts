// SegFormer model reference (Milestone 5).
//
// Primary model: SegFormer-B0 finetuned on ADE20K (150 classes), dynamic-
// INT8 quantized export (~4.4 MB, Apache-2.0) from the Xenova HF Hub repo.
// Verified live during M5 development: HTTP 200 after redirect,
// `x-linked-size: 4,418,863` bytes, `access-control-allow-origin: *`
// (CORS-open for browser fetch), and end-to-end inference under
// onnxruntime-web's WASM EP: input `pixel_values [1,3,512,512]`, output
// `logits [1,150,128,128]` (names/shapes still read dynamically at
// runtime — see segformer.ts — so an export-path change cannot silently
// break the studio).
//
// The fp32 `model.onnx` in the same repo is the "Load local .onnx"
// fallback for locked-down environments (no network to HF).
export const MODEL_URL =
  'https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/main/onnx/model_quantized.onnx';
