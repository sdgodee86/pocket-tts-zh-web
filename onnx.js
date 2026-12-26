// 模型下載（存進瀏覽器，下次不必重新下載）與 ONNX Runtime 的共用設定。
import * as ort from "./vendor/ort.wasm.min.mjs";

export { ort };
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.logLevel = "error";

const CACHE = "pocket-models-1";     // 模型檔有變更時改這個名稱
const at = (name) => new URL(`./models/${name}`, import.meta.url).href;

/** GitHub 單一檔案上限 100 MB，語音辨識模型因此分成三份。 */
export const PARTS = { "asr.onnx": ["asr.onnx.0", "asr.onnx.1", "asr.onnx.2"] };
export const GROUPS = {
  speech: { files: ["main.onnx", "flow.onnx", "encoder.onnx", "embedding.f16", "bos.f32", "config.json", "vocab.tsv", "decoder.onnx"], bytes: 214_352_616 },
  ears: { files: ["asr.onnx", "asr.json", "asr_tokens.txt", "vad.onnx"], bytes: 240_807_108 },
  speaker: { files: ["speaker.onnx"], bytes: 28_281_165 },
};

export async function cached(group) {
  const cache = await globalThis.caches?.open(CACHE);
  if (!cache) return false;
  const names = GROUPS[group].files.flatMap((name) => PARTS[name] ?? [name]);
  return (await Promise.all(names.map((name) => cache.match(at(name))))).every(Boolean);
}

async function* chunks(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`下載 ${url.split("/").at(-1)} 失敗（${response.status}）`);
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    onBytes(value.length);
    yield value;
  }
}

/** 取得一個檔案的 Blob。邊下載邊存進瀏覽器，不佔記憶體；存不進去（例如空間不足）時改放在記憶體。 */
async function fetchPart(url, onBytes) {
  const cache = await globalThis.caches?.open(CACHE);
  const hit = await cache?.match(url);
  if (hit) {
    const blob = await hit.blob();
    onBytes(blob.size);
    return blob;
  }
  if (cache) {
    let received = 0;
    const source = chunks(url, (bytes) => {
      received += bytes;
      onBytes(bytes);
    });
    const body = new ReadableStream({
      async pull(controller) {
        const { done, value } = await source.next();
        if (done) controller.close();
        else controller.enqueue(value);
      },
    });
    try {
      await cache.put(url, new Response(body));
      const saved = await cache.match(url);
      if (saved) return await saved.blob();
    } catch (error) {
      console.warn("無法存進瀏覽器", error);
    }
    onBytes(-received);
  }
  const all = [];
  for await (const chunk of chunks(url, onBytes)) all.push(chunk);
  return new Blob(all);
}

/** 先下載存好，還不載入。 */
export async function download(name, onBytes = () => {}) {
  for (const part of PARTS[name] ?? [name]) await fetchPart(at(part), onBytes);
}

/** 讀取檔案，每收到一塊就呼叫 onBytes(位元組數)。只配置一份剛好大小的記憶體。 */
export async function read(name, onBytes = () => {}) {
  const blobs = [];
  for (const part of PARTS[name] ?? [name]) blobs.push(await fetchPart(at(part), onBytes));
  const all = new Uint8Array(blobs.reduce((n, blob) => n + blob.size, 0));
  let offset = 0;
  for (const blob of blobs) {
    const reader = blob.stream().getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      all.set(value, offset);
      offset += value.length;
    }
  }
  return all;
}

export const readText = async (name, onBytes) => new TextDecoder().decode(await read(name, onBytes));

export async function session(name, threads, onBytes) {
  ort.env.wasm.numThreads = threads;
  return ort.InferenceSession.create(await read(name, onBytes), {
    executionProviders: ["wasm"], graphOptimizationLevel: "all",
    extra: { session: { intra_op: { allow_spinning: "0" } } },     // 等待時不要空轉，否則幾個模型會互相搶 CPU
  });
}

export const tensor = (values, shape) => new ort.Tensor("float32", values, shape);
export const zeros = (shape) => tensor(new Float32Array(shape.reduce((a, b) => a * b, 1)), shape);

/** 各執行緒共用的時鐘（毫秒）。 */
export const clock = () => performance.timeOrigin + performance.now();

/** 在 Worker 內依序處理要求：handlers[type](data, reply)；reply 送出途中的資料。 */
export function serve(handlers, urgent = {}) {
  let chain = Promise.resolve();
  self.onmessage = ({ data }) => {
    if (urgent[data.type]) return urgent[data.type](data);
    chain = chain.then(async () => {
      const send = (part) => postMessage({ id: data.id, part });
      try {
        postMessage({ id: data.id, done: true, result: await handlers[data.type](data, send) });
      } catch (error) {
        postMessage({ id: data.id, done: true, error: String(error?.message ?? error) });
      }
    });
  };
}

/** 呼叫 serve 的另一端。 */
export class Remote {
  constructor(file) {
    this.worker = new Worker(new URL(file, import.meta.url), { type: "module" });
    this.calls = new Map();
    this.next = 0;
    this.worker.onmessage = ({ data }) => {
      const call = this.calls.get(data.id);
      if (!call) return;
      if (!data.done) return call.onPart?.(data.part);
      this.calls.delete(data.id);
      if (data.error) call.reject(Object.assign(new Error(data.error), { worker: true }));
      else call.resolve(data.result);
    };
    this.worker.onerror = (event) => {
      const error = Object.assign(new Error(event.message || `無法啟動 ${file}`), { worker: true });
      for (const call of this.calls.values()) call.reject(error);
      this.calls.clear();
    };
  }

  call(type, data = {}, onPart) {
    return new Promise((resolve, reject) => {
      const id = ++this.next;
      this.calls.set(id, { resolve, reject, onPart });
      this.worker.postMessage({ id, type, ...data });
    });
  }

  tell(type, data = {}) { this.worker.postMessage({ type, ...data }); }

  close() {
    this.worker.terminate();
    for (const call of this.calls.values()) call.reject(new Error("已停止"));
    this.calls.clear();
  }
}
