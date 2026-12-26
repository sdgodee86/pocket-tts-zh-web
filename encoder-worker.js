// 分析參考聲音。用掉的記憶體在 Worker 結束前不會歸還，所以獨立執行，分析完就關掉。
import { session, tensor, serve } from "./onnx.js";

let encoder;

serve({
  async init({ threads }) { encoder = await session("encoder.onnx", threads); },
  async encode({ pcm }) {
    const { embeddings } = await encoder.run({ audio: tensor(pcm, [1, 1, pcm.length]) });
    return { data: embeddings.data, dims: embeddings.dims };
  },
});
