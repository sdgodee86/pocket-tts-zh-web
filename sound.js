// 訊號處理：剪靜音、放慢聲音、語速調整，以及語音模型用的頻譜特徵。
export const RATE = 24000;       // 合成與播放
export const EAR_RATE = 16000;   // 語音辨識

export function join(blocks) {
  const all = new Float32Array(blocks.reduce((n, block) => n + block.length, 0));
  let at = 0;
  for (const block of blocks) {
    all.set(block, at);
    at += block.length;
  }
  return all;
}

export function rms(pcm, from = 0, to = pcm.length) {
  let sum = 0;
  for (let i = from; i < to; i++) sum += pcm[i] * pcm[i];
  return Math.sqrt(sum / Math.max(1, to - from));
}

/** 每 20 毫秒的音量。 */
function levels(pcm, rate) {
  const size = rate / 50;
  return Array.from({ length: Math.floor(pcm.length / size) }, (_, i) => rms(pcm, i * size, (i + 1) * size));
}

export function voicedSeconds(pcm, rate) {
  const level = levels(pcm, rate), loud = Math.max(0.1 * level.reduce((a, b) => Math.max(a, b), 0), 1e-3);
  return level.filter((v) => v > loud).length * 0.02;
}

/** 參考聲音太短時合成的聲音不太像，直接接著重複一遍會改善；總長超過 longest 秒（例如重複三遍）時，長句會唸錯或少唸。 */
export function repeatReference(pcm, rate, longest = 11) {
  return 2 * pcm.length <= longest * rate ? join([pcm, pcm]) : pcm;
}

/** 剪掉錄音頭尾的靜音和微弱的背景聲；尾端只要留下約一秒，模型就會先產生一兩秒靜音才開口。 */
export function trimReference(pcm, rate = RATE) {
  const level = levels(pcm, rate), size = rate / 50;
  if (!level.length) return new Float32Array(0);
  const threshold = Math.max(0.2 * level.toSorted((a, b) => a - b)[Math.floor(level.length * 0.9)], 1e-3);
  const first = level.findIndex((v) => v > threshold);
  if (first < 0) return new Float32Array(0);
  const last = level.findLastIndex((v) => v > threshold);
  return pcm.slice(Math.max(0, first - 2) * size, Math.min(level.length, last + 3) * size);
}

/** 參考聲音超過 longest 秒時，在後段最安靜的地方剪斷：更長不會更像，分析卻要用很多記憶體。 */
export function shorten(pcm, rate = RATE, longest = 12) {
  if (pcm.length <= longest * rate) return pcm;
  const level = levels(pcm, rate).slice(0, longest * 50);
  let best = level.length - 5, quietest = Infinity;
  for (let i = Math.floor(level.length * 0.6); i + 5 <= level.length; i++) {
    const sum = level.slice(i, i + 5).reduce((a, b) => a + b, 0);
    if (sum < quietest) [quietest, best] = [sum, i];
  }
  return pcm.slice(0, (best + 3) * (rate / 50));
}

/** 太小聲的錄音放大到一般說話的音量，最多 30 倍。以說話時的音量為準，不受碰撞聲影響。 */
export function amplify(pcm, rate = RATE) {
  const level = levels(pcm, rate), loud = level.toSorted((a, b) => a - b)[Math.floor(level.length * 0.9)] ?? 0;
  const gain = loud ? Math.min(30, 0.1 / loud) : 1;
  return gain > 1.25 ? pcm.map((v) => Math.max(-0.95, Math.min(0.95, v * gain))) : pcm;
}

/** 邊寫入邊去掉頭尾的靜音。 */
export class SilenceTrimmer {
  constructor(rate, write) {
    this.keep = Math.round(rate * 0.06);
    this.write = write;
    this.held = new Float32Array(0);
    this.started = false;
  }

  add(pcm) {
    const all = join([this.held, pcm]), loud = (v) => Math.abs(v) > 0.01;
    const last = all.findLastIndex(loud);
    if (last < 0) {
      this.held = all;
      return;
    }
    const first = this.started ? 0 : Math.max(0, all.findIndex(loud) - this.keep);
    this.started = true;
    this.write(all.slice(first, last + 1));
    this.held = all.slice(last + 1);
  }

  finish() {
    if (this.started) this.write(this.held.slice(0, this.keep));
  }
}

/** 邊寫入邊放慢聲音，音高不變（WSOLA）：每次找波形最吻合的位置接上。speed 可以隨時改變。 */
export class Stretcher {
  constructor(rate, write) {
    this.write = write;
    this.speed = 1;
    this.hop = rate / 50;
    this.search = rate / 100;
    this.fade = Float32Array.from({ length: this.hop }, (_, i) => 0.5 - 0.5 * Math.cos((Math.PI * i) / this.hop));
    this.input = new Float32Array(0);
    this.start = -1;       // 上一塊在 input 的位置；-1 表示還沒開始
    this.target = 0;       // 理想的下一塊位置
  }

  add(pcm) {
    const { hop, search, fade } = this;
    this.input = join([this.input, pcm]);
    if (this.start < 0) {
      if (this.input.length < hop) return;
      this.write(this.input.slice(0, hop));
      this.start = 0;
    }
    while (this.input.length >= Math.max(this.start + 2 * hop, Math.trunc(this.target + hop * this.speed) + search + hop)) {
      this.target += hop * this.speed;
      const from = this.start + hop, next = this.best(from, Math.trunc(this.target));
      this.write(Float32Array.from({ length: hop }, (_, i) =>
        this.input[from + i] * (1 - fade[i]) + this.input[next + i] * fade[i]));
      this.start = next;
      const drop = Math.min(next, Math.trunc(this.target) - search);   // 丟掉不會再用到的部分
      if (drop > 0) {
        this.input = this.input.slice(drop);
        this.start -= drop;
        this.target -= drop;
      }
    }
  }

  best(reference, around) {
    const { input, hop, search } = this;
    let best = around, highest = -Infinity;
    for (let candidate = Math.max(0, around - search); candidate <= around + search; candidate += 2) {
      let product = 0, energy = 1e-6;
      for (let i = 0; i < hop; i += 2) {
        product += input[reference + i] * input[candidate + i];
        energy += input[candidate + i] ** 2;
      }
      const score = product / Math.sqrt(energy);
      if (score > highest) {
        highest = score;
        best = candidate;
      }
    }
    return best;
  }

  finish() {
    const rest = this.input.slice(this.start < 0 ? 0 : this.start + this.hop);
    if (rest.length) this.write(rest);
    this.input = new Float32Array(0);
  }
}

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const blend = (old, now) => (old ? 0.7 * old + 0.3 * now : now);

/** 依使用者的語速和模型唸的速度，決定播放速度和一句開頭先等多久，讓字與字的間隔一致、不會等字。 */
export class Pace {
  speaker = 0;       // 每秒幾個字；0 表示還沒量到
  voice = 0;
  quick = false;     // 快出聲：句首不多等，中途較容易停下來等字
  extra = 0.8;       // 辨識約一秒才更新一次，先留一點餘裕，之後依實際情況調整（瀏覽器較慢，所以比電腦版多）
  last = 0;

  get natural() { return this.voice || 4.5; }

  heard(characters, seconds) {
    if (characters >= 3 && seconds > 0.6) this.speaker = blend(this.speaker, clamp(characters / seconds, 1, 8));
  }

  /** 唸完一段：characters 個字以原速唸了 seconds 秒；stall 是中間等字的秒數。 */
  spoke(characters, seconds, stall) {
    if (characters >= 3 && seconds > 0) this.voice = blend(this.voice, clamp(characters / seconds, 1, 10));
    if (!this.quick) this.extra = stall > 0.1 ? Math.min(1.6, this.extra + 0.7 * stall) : Math.max(0.15, 0.8 * this.extra);
  }

  /** 播放速度；stock 是已經收到、還沒唸到的字數。積太多字時加快，慢慢改變才不會忽快忽慢。 */
  speed(stock) {
    const target = clamp(stock > 8 ? 1 : (0.95 * (this.speaker || 3.8)) / this.natural, 0.7, 1);
    this.last = this.last ? 0.6 * this.last + 0.4 * target : target;
    return this.last;
  }

  /** 一句開頭先等幾秒。放慢後仍追不上的部分，以 8 個字估計。 */
  get delay() {
    if (this.quick) return 0.1;
    const shortage = this.speaker ? Math.max(0, 1 / this.speaker - 1 / (this.natural * 0.7)) : 0;
    return Math.min(1.8, 0.15 + 8 * shortage + this.extra);
  }
}

// ---- Kaldi 格式的 80 維頻譜特徵，與 sherpa-onnx 相同 ----
export const BINS = 80;
const SIZE = 512, LENGTH = 400, SHIFT = 160;
const hamming = Float64Array.from({ length: LENGTH }, (_, i) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (LENGTH - 1)));
const povey = Float64Array.from({ length: LENGTH }, (_, i) => (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (LENGTH - 1))) ** 0.85);
const mel = (hz) => 1127 * Math.log(1 + hz / 700);
const filterBank = (high) => Array.from({ length: BINS }, (_, bin) => {
  const low = mel(20), step = (mel(high) - low) / (BINS + 1), left = low + bin * step, list = [];
  for (let k = 0; k < SIZE / 2; k++) {
    const distance = (mel((k * EAR_RATE) / SIZE) - left) / step;
    if (distance > 0 && distance < 2) list.push([k, distance <= 1 ? distance : 2 - distance]);
  }
  return list;
});
const FULL_BAND = { window: hamming, filters: filterBank(8000), scale: 32768 };   // SenseVoice
const VOICE_BAND = { window: povey, filters: filterBank(7600), scale: 1 };        // 聲紋模型
const cosine = Float64Array.from({ length: SIZE / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / SIZE));
const sine = Float64Array.from({ length: SIZE / 2 }, (_, i) => -Math.sin((2 * Math.PI * i) / SIZE));

function transform(real, imaginary) {
  for (let i = 1, j = 0; i < SIZE; i++) {
    let bit = SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j |= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imaginary[i], imaginary[j]] = [imaginary[j], imaginary[i]];
    }
  }
  for (let half = 1; half < SIZE; half *= 2) {
    const stride = SIZE / 2 / half;
    for (let k = 0; k < half; k++) {
      const c = cosine[k * stride], s = sine[k * stride];
      for (let a = k; a < SIZE; a += 2 * half) {
        const b = a + half, x = real[b] * c - imaginary[b] * s, y = real[b] * s + imaginary[b] * c;
        real[b] = real[a] - x;
        imaginary[b] = imaginary[a] - y;
        real[a] += x;
        imaginary[a] += y;
      }
    }
  }
}

/** pcm 是 16 kHz；forVoice 為真時用聲紋模型的設定。 */
export function fbank(pcm, forVoice = false) {
  const { window, filters, scale } = forVoice ? VOICE_BAND : FULL_BAND;
  const frames = Math.max(0, 1 + Math.floor((pcm.length - LENGTH) / SHIFT));
  const out = new Float32Array(frames * BINS), real = new Float64Array(SIZE), imaginary = new Float64Array(SIZE);
  for (let f = 0; f < frames; f++) {
    real.fill(0);
    imaginary.fill(0);
    let mean = 0;
    for (let i = 0; i < LENGTH; i++) mean += pcm[f * SHIFT + i] * scale;
    mean /= LENGTH;
    for (let i = 0; i < LENGTH; i++) real[i] = pcm[f * SHIFT + i] * scale - mean;
    for (let i = LENGTH - 1; i >= 0; i--) real[i] = (real[i] - 0.97 * real[Math.max(0, i - 1)]) * window[i];
    transform(real, imaginary);
    for (let bin = 0; bin < BINS; bin++) {
      let sum = 0;
      for (const [k, w] of filters[bin]) sum += w * (real[k] * real[k] + imaginary[k] * imaginary[k]);
      out[f * BINS + bin] = Math.log(Math.max(sum, 1.1920929e-7));
    }
  }
  return out;
}
