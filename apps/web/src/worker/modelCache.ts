// IndexedDB persistence + streaming download for the SegFormer ONNX model
// (Milestone 5). The ~4.4 MB quantized model downloads ONCE from Hugging
// Face Hub, is cached in IndexedDB (`kanso-model-cache`), and thereafter
// works 100% offline. Every cache operation is best-effort: private-mode
// browsers, quota errors, or a missing IndexedDB degrade to "download
// again next session" — session creation from in-memory bytes never
// depends on the cache succeeding.

const DB_NAME = 'kanso-model-cache';
const STORE = 'models';
/** Versioned key: bump when MODEL_URL or the expected weights change. */
export const CACHE_KEY = 'segformer-b0-ade512-quantized-v1';

type ProgressCb = (received: number, total: number | null) => void;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function promisify<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

/** Cached model bytes, or null on miss / any IndexedDB failure. */
export async function getCachedModel(): Promise<ArrayBuffer | null> {
  try {
    const db = await openDb();
    const tx = db.transaction(STORE, 'readonly');
    const value = (await promisify(tx.objectStore(STORE).get(CACHE_KEY))) as
      | ArrayBuffer
      | undefined;
    db.close();
    return value ?? null;
  } catch {
    return null;
  }
}

/** Best-effort cache write; failures are silent (quota, private mode). */
export async function putCachedModel(bytes: ArrayBuffer): Promise<void> {
  try {
    const db = await openDb();
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put(bytes.slice(0), CACHE_KEY);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    /* cache is an optimization, never a hard dependency */
  }
}

/** Drop the cached model (AI panel "Clear Cache"). */
export async function clearModelCache(): Promise<void> {
  try {
    const db = await openDb();
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).delete(CACHE_KEY);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    /* silent */
  }
}

/**
 * Stream-download `url`, reporting cumulative progress. Falls back to a
 * plain `arrayBuffer()` read when the response body is not a readable
 * stream (older engines). Total bytes come from `content-length` and may
 * be null (unknown) — callers render "received MB" in that case.
 */
export async function downloadModel(
  url: string,
  onProgress: ProgressCb,
): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`model download failed: HTTP ${res.status} from ${url}`);
  }
  const totalHeader = res.headers.get('content-length');
  const total = totalHeader ? Number(totalHeader) : null;

  const body = res.body as ReadableStream<Uint8Array> | null;
  if (!body || typeof body.getReader !== 'function') {
    const buf = await res.arrayBuffer();
    onProgress(buf.byteLength, total ?? buf.byteLength);
    return buf;
  }

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      onProgress(received, total);
    }
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out.buffer;
}
