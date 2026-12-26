// Pocket TTS 中文版。文字可以邊來邊唸：每次把「目前為止的整段文字」和「已經唸出的聲音」一起交給模型往下生成，
// 所以沒有接縫；最後一兩個字先不播，等後面的字到了再決定怎麼唸。做法和電腦版的 flow_worker.py 相同。
import { download, read, readText, session, tensor, zeros, serve, Remote } from "./onnx.js";
import { repeatReference } from "./sound.js";
import { Tokenizer, weight, trimMarks } from "./text.js";
import { join, rms } from "./sound.js";

const WIDTH = 1024, LATENT = 32;
const FRAME = 0.08;     // 一格的秒數
const SAFE = 6;         // 生成途中最後幾格先不播（和扣住的字差不多長）
const HOLD = 1.5;       // 還有後續時，最後幾個字先不播

let encoder = null;     // 只在分析參考聲音時存在
let main, flow, decoder, table, bos, config, tokenizer;
let voice = null, reading = null, halted = 0;

function half(value) {                     // float16 → float32
  const sign = value & 0x8000 ? -1 : 1, exponent = (value >> 10) & 31, fraction = value & 1023;
  if (!exponent) return sign * fraction * 2 ** -24;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function gaussian() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

/** 依序嘗試的寫法。不加標點或用逗號容易多唸參考聲音的內容，只在句號唸不出來時才用。 */
function prompts(text) {
  const capital = text[0].toUpperCase() + text.slice(1), bare = trimMarks(capital);
  return [/[。！？]$/.test(capital) ? capital : bare + "。", bare, bare + "，"];
}

class Reading {
  steps = [];           // 每格的模型輸入、聲音與音量
  audio = [];
  levels = [];
  sent = 0;

  constructor(stopped, onAudio) { Object.assign(this, { stopped, onAudio }); }

  /** 從已決定的聲音往下生成。每生成一格就呼叫 check(模型是否認為唸完)，傳回 true 時停止。 */
  async generate(text, longest, check, retried = false) {
    const fresh = !this.steps.length, tokens = tokenizer.encode(text);
    const embedded = new Float32Array((tokens.length + 1 + this.steps.length) * WIDTH);
    tokens.forEach((token, i) => {
      for (let k = 0; k < WIDTH; k++) embedded[i * WIDTH + k] = half(table[token * WIDTH + k]);
    });
    embedded.set(bos, tokens.length * WIDTH);
    this.steps.forEach((step, i) => embedded.set(step, (tokens.length + 1 + i) * WIDTH));
    let state = await main.run({ embeddings: tensor(embedded, [1, embedded.length / WIDTH, WIDTH]), past: voice });
    while (this.steps.length < longest && !this.stopped()) {
      const noise = Float32Array.from({ length: LATENT }, () => gaussian() * Math.sqrt(config.temperature));
      const { latent, embedding, eos } = await flow.run({ hidden: state.hidden, noise: tensor(noise, [1, LATENT]) });
      const decoding = decoder.call("decode", { index: this.audio.length, latent: latent.data });
      decoding.catch(() => {});            // 錯誤在下面 await 時處理
      // 解碼的同時先算下一格；如果這格就唸完了，只是白算一次
      state = await main.run({ embeddings: embedding, past: state.present });
      const pcm = await decoding;
      this.steps.push(embedding.data);
      this.audio.push(pcm);
      this.levels.push(rms(pcm));
      if (fresh && !retried && this.steps.length === 8 && Math.max(...this.levels) < 0.01) {
        this.keep(0);   // 有時會先產生一兩秒靜音才開口，換亂數重來比等它快
        return this.generate(text, longest, check, true);
      }
      if (check(eos.data[0] > 0)) return;
    }
  }

  /** 有聲音的範圍 [第一格, 最後一格 + 1]，還沒有聲音時是 null。 */
  voiced() {
    const peak = Math.max(0, ...this.levels), loud = (level) => level > Math.max(0.1 * peak, 3e-3);
    return peak <= 0.01 ? null : [this.levels.findIndex(loud), this.levels.findLastIndex(loud) + 1];
  }

  get length() {
    const range = this.voiced();
    return range ? (range[1] - range[0]) * FRAME : 0;
  }

  /** 是否已經唸完。careful：這次的結尾會直接播出，太早停會少唸後半句，所以標點的停頓等久一點。 */
  finished(text, ended, careful) {
    const range = this.voiced();
    if (!range) return false;
    const seconds = this.length, total = weight(text);
    if (seconds > 0.45 * total + 0.5) return true;        // 太長了，是在多唸別的內容
    const quiet = this.levels.length - range[1];
    const patience = /[，。！？；：、].*[\p{L}\p{N}]/u.test(text) || total > 14 ? (careful ? 12 : 6) : 4;   // 句中有標點或句子長時，中間的停頓較長
    return (ended && quiet >= 1) || (quiet >= patience && seconds >= 0.13 * total);
  }

  keep(count) {
    for (const list of [this.steps, this.audio, this.levels]) list.length = Math.min(list.length, count);
  }

  send(count) {
    if (count <= this.sent) return;
    this.onAudio(join(this.audio.slice(this.sent, count)));
    this.sent = count;
    decoder.tell("free", { before: count - 1 });      // 不會再退回到這之前
  }

  /** text 是這段目前為止的全部文字；final 表示這段已完整；release 表示說話的人停頓了，不必扣住最後的字。 */
  async extend(text, final, release) {
    const choices = prompts(text), bare = choices[1], total = weight(bare);
    const limit = this.steps.length + Math.trunc(5 * total + 12);
    if (!final) {
      await this.generate(bare + "。", limit, (ended) => {
        if (this.finished(bare, ended, release)) return true;
        const range = this.voiced();
        if (range) this.send(range[1] - SAFE);            // 離結尾夠遠的聲音不會再改，先播
        return false;
      });
      const range = this.voiced();
      if (!range) return this.keep(this.sent);            // 只有靜音，等更多字再試
      const [first, last] = range;
      const count = release ? last : Math.round(first + ((last - first) * Math.max(0, total - HOLD)) / total);
      this.keep(Math.max(this.sent, Math.min(last, count)));
      return this.send(this.steps.length);
    }
    // 很短的文字常常唸不出來，換句尾標點才有用；句號以外的寫法可能多唸別的內容，要檢查完整段才播
    const started = this.sent, needed = Math.min(0.18, 0.06 * total);
    for (const [attempt, prompt] of choices.entries()) {
      this.keep(started);
      let opened = started > 0;
      await this.generate(prompt, limit, (ended) => {
        opened ||= attempt === 0 && this.length >= needed;
        if (opened) this.send(this.steps.length);
        return this.finished(bare, ended, true);
      });
      if (this.stopped()) return;
      if (opened || (this.length >= needed && this.length <= 0.25 * total + 0.25)) return this.send(this.steps.length);
    }
  }
}

serve({
  async init({ threads }, send) {
    config = JSON.parse(await readText("config.json", send));
    decoder = new Remote("./decoder-worker.js");
    const decoding = decoder.call("init", { threads: Math.min(2, threads), settings: config }, send);
    main = await session("main.onnx", threads, send);
    flow = await session("flow.onnx", threads, send);
    await download("encoder.onnx", send);      // 分析參考聲音時才載入
    table = new Uint16Array((await read("embedding.f16", send)).buffer);
    bos = new Float32Array((await read("bos.f32", send)).buffer);
    tokenizer = new Tokenizer(await readText("vocab.tsv", send), await readText("homophones.tsv"));
    await decoding;
  },
  async reference({ pcm: once, threads }) {
    const pcm = repeatReference(once, config.sample_rate);
    const padded = new Float32Array(Math.ceil(pcm.length / config.frame) * config.frame);
    padded.set(pcm);
    encoder = new Remote("./encoder-worker.js");
    let heard;
    try {
      await encoder.call("init", { threads });
      heard = await encoder.call("encode", { pcm: padded });
    } finally {
      encoder.close();
      encoder = null;
    }
    voice = (await main.run({ embeddings: tensor(heard.data, heard.dims), past: zeros(config.main_past) })).present;
  },
  async extend({ id, text, fresh, final, release }, send) {
    const stopped = () => id <= halted;
    if (fresh || !reading) reading = new Reading();
    Object.assign(reading, { stopped, onAudio: send });
    await reading.extend(text, final, release);
  },
}, {
  stop({ before }) {
    halted = before;
    encoder?.close();
  },
});
