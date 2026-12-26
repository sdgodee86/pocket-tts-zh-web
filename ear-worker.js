// 聽的部分：停頓偵測（Silero）、語音辨識（SenseVoice）、聲紋相似度（CAM++）。聲音都是 16 kHz。
import { ort, session, readText, tensor, zeros, serve, clock } from "./onnx.js";
import { BINS, EAR_RATE, fbank, join, voicedSeconds } from "./sound.js";
import { commonPrefix, count, fixCount, likelihood, trimMarks, unspoken } from "./text.js";

const WIDTH = BINS * 7;
let asr, vad, tokens, norm, speaker;
let live = null;

/** itn 為真時有標點，但會把「兩個」寫成「2個」。 */
async function recognize(pcm, itn, counting = false) {
  const frames = fbank(pcm), total = frames.length / BINS;
  if (total < 7) return "";
  const length = Math.floor((total - 7) / 6) + 1, features = new Float32Array(length * WIDTH);   // 每 7 格合併、每次前進 6 格
  for (let i = 0; i < length; i++) features.set(frames.subarray(i * 6 * BINS, (i * 6 + 7) * BINS), i * WIDTH);
  for (let i = 0; i < features.length; i++) features[i] = (features[i] + norm.mean[i % WIDTH]) * norm.scale[i % WIDTH];
  const number = (value) => new ort.Tensor("int32", Int32Array.of(value), [1]);
  const { logits } = await asr.run({
    x: tensor(features, [1, length, WIDTH]), x_length: number(length), language: number(3), text_norm: number(itn ? 14 : 15),
  });
  const [, steps, size] = logits.dims;
  let text = "", previous = 0;
  for (let step = 0; step < steps; step++) {
    let best = 0;
    const row = logits.data.subarray(step * size, (step + 1) * size);
    for (let i = 1; i < size; i++) if (row[i] > row[best]) best = i;
    // 前四格是語言、情緒等標記
    if (step >= 4 && best && best !== previous && !tokens[best].startsWith("<|")) text += tokens[best];
    previous = best;
  }
  text = text.replaceAll("▁", " ").trim();
  // 單獨說「六」常被聽成「没有」。真的說「没有」時，兩者的分數差很多（實測 16 以上）；數到五之後再放寬一點
  if (trimMarks(text) !== "没有") return text;
  const score = (t, id) => logits.data[(t + 4) * size + id];
  const [none, six] = ["没有", "六"].map((word) => likelihood(steps - 4, [...word].map((c) => tokens.indexOf(c)), score));
  return none - six < (counting ? 18 : 14) ? text.replace("没有", "六") : text;
}

/** 有標點的結果；遇到數字就改用保留原字的版本。超過 25 秒時，在最安靜的地方切開。counting 表示上一句剛數到五。 */
async function dictate(pcm, counting = false) {
  let text = "";
  while (pcm.length) {
    let end = pcm.length;
    if (end > 25 * EAR_RATE) {
      let quietest = Infinity;
      for (let at = 15 * EAR_RATE; at < 25 * EAR_RATE; at += 1600) {
        const level = pcm.subarray(at, at + 1600).reduce((sum, v) => sum + Math.abs(v), 0);
        if (level < quietest) [quietest, end] = [level, at + 800];
      }
    }
    const part = pcm.subarray(0, end), marked = await recognize(part, true, counting);
    text += /\d/.test(marked) ? await recognize(part, false, counting) : marked;
    pcm = pcm.subarray(end);
  }
  return fixCount(text, counting);
}

async function embed(pcm) {
  const features = fbank(pcm, true), frames = features.length / BINS;
  for (let bin = 0; bin < BINS; bin++) {              // 減去整段的平均
    let mean = 0;
    for (let f = 0; f < frames; f++) mean += features[f * BINS + bin] / frames;
    for (let f = 0; f < frames; f++) features[f * BINS + bin] -= mean;
  }
  const { embedding } = await speaker.run({ x: tensor(features, [1, frames, BINS]) });
  const size = Math.hypot(...embedding.data);
  return embedding.data.map((v) => v / size);
}

const BLOCK = 512, BLOCK_SECONDS = BLOCK / EAR_RATE;
const LEAD = 10, TAIL = 10, LEAST = 5;

/** 從連續的聲音中，依說話停頓切出一句一句。 */
class PauseDetector {
  blocks = [];
  speaking = false;
  voiced = 0;         // 這句中有說話的塊數
  span = 0;           // 開口之後的塊數
  quiet = 0;          // 最後一次說話之後的塊數
  input = new Float32Array(64 + BLOCK);     // 開頭 64 個是前一塊的尾端
  h = zeros([1, 1, 128]);
  c = zeros([1, 1, 128]);

  constructor(pause) { this.pause = pause; }

  get talking() { return this.speaking && this.voiced >= LEAST; }
  get current() { return this.talking ? join(this.blocks) : null; }
  get pausing() { return this.talking && this.quiet * BLOCK_SECONDS >= 0.25; }

  /** 加入一塊聲音；一句話結束時傳回 {pcm, late: 說完後已過的秒數, seconds: 說了幾秒}。 */
  async add(block) {
    this.input.copyWithin(0, BLOCK);
    this.input.set(block, 64);
    const result = await vad.run({ input: tensor(this.input.slice(), [1, 64 + BLOCK]), h: this.h, c: this.c });
    [this.h, this.c] = [result.hn, result.cn];
    this.blocks.push(block);
    if (result.speech_probs.data[0] >= (this.speaking ? 0.35 : 0.5)) {
      this.speaking = true;
      this.voiced++;
      this.quiet = 0;
    } else {
      this.quiet++;
    }
    if (!this.speaking) {     // 只留最後 0.3 秒，保住下一句的開頭
      this.blocks.splice(0, this.blocks.length - LEAD);
      return null;
    }
    this.span++;
    return this.quiet * BLOCK_SECONDS >= this.pause || this.blocks.length * BLOCK_SECONDS >= 12 ? this.cut() : null;
  }

  cut() {
    const { blocks, quiet, span } = this;
    const done = this.talking ? {
      pcm: join(blocks.slice(0, blocks.length - Math.max(0, quiet - TAIL))),
      late: quiet * BLOCK_SECONDS, seconds: (span - quiet) * BLOCK_SECONDS,
    } : null;
    this.blocks = quiet ? blocks.slice(-Math.min(quiet, LEAD)) : [];
    this.speaking = false;
    this.voiced = this.span = this.quiet = 0;
    return done;
  }
}

/** 一直收音並辨識，送出 {preview}、{heard}、{clause}。instant：連續兩次辨識相同的字就先送出，不等整句說完。 */
async function listen({ pause, instant }, send) {
  const detector = new PauseDetector(pause), state = live = { queue: [], ending: false, stopped: false, wake: null };
  let rest = new Float32Array(0), at = clock();
  let spoken = "", previous = "", previousAt = 0, nextPreview = 0, wasPausing = false;
  let counting = false;      // 上一句剛數到五，下一個很可能是六
  while (!state.stopped) {
    if (!state.queue.length && !state.ending) await new Promise((resolve) => { state.wake = resolve; });
    if (state.stopped) break;
    const closing = state.ending && !state.queue.length;
    if (state.queue.length) at = state.queue.at(-1).at;
    let pcm = join([rest, ...state.queue.splice(0).map((item) => item.pcm)]), utterance = null;
    while (!utterance && pcm.length >= BLOCK) {
      utterance = await detector.add(pcm.slice(0, BLOCK));
      pcm = pcm.slice(BLOCK);
    }
    rest = pcm;
    if (closing) utterance ??= detector.cut();
    if (utterance) {
      const text = await dictate(utterance.pcm, counting);
      if (count(text)) counting = trimMarks(text).endsWith("五");
      send({ preview: "" });
      if (count(text)) send({ heard: text, count: count(text), seconds: utterance.seconds });
      // 就算沒有新字，也要通知這句說完了
      if (count(text) || spoken) send({ clause: { text: unspoken(spoken, text), at: at - utterance.late * 1000, last: true } });
      spoken = previous = "";
      wasPausing = false;
    } else if (closing) {
      break;
    } else {
      const paused = detector.pausing && !wasPausing;
      wasPausing = detector.pausing;
      const current = detector.current;
      if (!current || (clock() < nextPreview && !paused)) continue;
      const begin = clock(), text = await dictate(current, counting), done = clock();
      send({ preview: text });
      if (instant) {
        // 停下來時，這個子句已經說完，不必等下一次辨識確認；結尾的標點還會變，等後面有字才算
        const fresh = trimMarks(unspoken(spoken, paused ? text : commonPrefix(previous, text)));
        if (count(fresh) || (paused && spoken)) {
          send({ clause: { text: fresh, at: paused ? at : previousAt, paused } });
          spoken += fresh;
        }
        previous = text;
        previousAt = at;
      }
      nextPreview = done + Math.max(100, (done - begin) / 4);     // 留一點空檔給合成
    }
  }
  live = null;
}

const change = (action) => (data) => {
  if (!live) return;
  action(live, data);
  live.wake?.();
};

serve({
  async init({ threads }, send) {
    norm = JSON.parse(await readText("asr.json", send));
    tokens = (await readText("asr_tokens.txt", send)).split("\n").filter(Boolean).map((line) => line.slice(0, line.lastIndexOf(" ")));
    vad = await session("vad.onnx", threads, send);
    asr = await session("asr.onnx", threads, send);
    await recognize(new Float32Array(EAR_RATE), false);      // 暖機，避免第一句特別慢
  },
  async initSpeaker({ threads }, send) { speaker = await session("speaker.onnx", threads, send); },
  dictate: ({ pcm }) => dictate(pcm),
  listen,
  /** 餘弦相似度，最高 1；有聲音的部分不到 1 秒時分數不可靠，傳回 null。 */
  async similarity({ reference, pcm }) {
    if (Math.min(voicedSeconds(reference, EAR_RATE), voicedSeconds(pcm, EAR_RATE)) < 1) return null;
    const [a, b] = [await embed(reference), await embed(pcm)];
    return a.reduce((sum, v, i) => sum + v * b[i], 0);
  },
}, {
  sound: change((state, { pcm, at }) => { state.queue.push({ pcm, at }); }),
  end: change((state) => { state.ending = true; }),
  halt: change((state) => { state.stopped = true; }),
});
