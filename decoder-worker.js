// Pocket TTS 的聲音解碼。和語言模型分開執行，兩邊才能同時運算。
import { ort, session, tensor, zeros, serve } from "./onnx.js";

let model, config, first;
let states = [];      // 每格之後的狀態；不會再退回的會清掉

serve({
  async init({ threads, settings }, send) {
    config = settings;
    model = await session("decoder.onnx", threads, send);
    first = { past: zeros(config.decoder_past) };
    config.states.forEach((shape, i) => { first[`state${i}`] = zeros(shape); });
  },
  /** 解碼第 index 格（80 毫秒）；之後的格子作廢。 */
  async decode({ index, latent }) {
    states.length = index;
    const result = await model.run({
      ...(index ? states[index - 1] : first), latent: tensor(latent, [1, 1, 32]),
      offset: new ort.Tensor("int64", BigInt64Array.of(BigInt(index * config.steps_per_frame)), []),
    });
    const next = { past: result.present };
    config.states.forEach((_, i) => { next[`state${i}`] = result[`next_state${i}`]; });
    states.push(next);
    return result.audio.data;
  },
}, {
  free({ before }) { for (let i = before - 1; i >= 0 && states[i]; i--) states[i] = undefined; },
});
