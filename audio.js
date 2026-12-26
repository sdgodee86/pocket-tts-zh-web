// 麥克風與喇叭。時間都是 clock() 的毫秒。
import { clock } from "./onnx.js";
import { RATE } from "./sound.js";

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** 關閉時不必等太久：藍牙耳機切換模式時，瀏覽器可能一直不回應。 */
const close = (context) => Promise.race([context.close().catch(() => {}), wait(1000)]);

async function open(rate, sink) {
  const context = new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
  const ready = (async () => {
    if (sink && context.setSinkId) await context.setSinkId(sink);
    await context.audioWorklet.addModule(new URL("./audio-worklet.js", import.meta.url));
    await context.resume();
    return true;
  })();
  try {
    if (await Promise.race([ready, wait(8000)])) return context;
    throw new Error("音訊裝置沒有回應，請確認耳機或喇叭已連線，再試一次");
  } catch (error) {
    ready.catch(() => {});
    close(context);
    throw error;
  }
}

export async function openMicrophone({ rate, device, denoise, gain, echo = false, onSound }) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: {
    deviceId: device ? { exact: device } : undefined, channelCount: 1,
    noiseSuppression: denoise, echoCancellation: echo, autoGainControl: gain,
  } });
  const stop = () => stream.getTracks().forEach((track) => track.stop());
  const context = await open(rate).catch((error) => {
    stop();
    throw error;
  });
  const node = new AudioWorkletNode(context, "microphone", { numberOfOutputs: 0 });
  node.port.onmessage = ({ data }) => onSound(data);
  context.createMediaStreamSource(stream).connect(node);
  return {
    close() {
      stop();
      return close(context);
    },
  };
}

/** 邊寫入邊播放。每段聲音先累積一點才開始，避免唸到一半中斷；前一段還在播時會直接接上。 */
export class Player {
  static HOLD = 0.12;

  static async open(sink) {
    const player = new Player();
    player.context = await open(RATE, sink);
    player.node = new AudioWorkletNode(player.context, "speaker", { numberOfInputs: 0, outputChannelCount: [1] });
    player.node.port.onmessage = ({ data }) => {
      if (player.written > data) player.endsAt = clock() + (player.written - data) / RATE * 1000;
    };
    player.node.connect(player.context.destination);
    return player;
  }

  written = 0;
  endsAt = 0;             // 已寫入的聲音預計播完的時間
  held = [];              // 這段還沒開始播的聲音
  passage = { startedAt: 0, stall: 0 };

  marks = [];             // [到第幾個取樣為止, 這小段的最大音量]

  /** 正在播的聲音大小（0～1），給畫面用。 */
  get level() {
    const left = this.endsAt - clock(), at = this.written - (left / 1000) * RATE;
    while (this.marks.length && this.marks[0][0] < at) this.marks.shift();
    return left > 0 && !this.closed ? this.marks[0]?.[1] ?? 0 : 0;
  }

  /** 從送出到真正出聲的延遲（毫秒），由瀏覽器估計；剛開始播放時偶爾會回報離譜的數值，所以限制上限。 */
  get latency() { return Math.min(500, ((this.context.baseLatency || 0) + (this.context.outputLatency || 0)) * 1000); }

  /** 開始新的一段。 */
  begin() {
    this.flush();
    this.passage = { startedAt: 0, stall: 0 };
    return this.passage;
  }

  write(pcm) {
    if (!pcm.length || this.closed) return;
    const now = clock();
    if (!this.passage.startedAt) {
      this.held.push(pcm);
      if (this.endsAt > now || this.held.reduce((n, part) => n + part.length, 0) >= Player.HOLD * RATE) this.flush();
      return;
    }
    if (now > this.endsAt) {      // 上一塊已播完，中間出現空檔
      this.passage.stall += now - this.endsAt;
      this.endsAt = now;
    }
    this.push(pcm);
  }

  /** 這段沒有後續了，不必再等。 */
  flush() {
    if (!this.held.length) return;
    this.endsAt = Math.max(this.endsAt, clock());
    this.passage.startedAt = this.endsAt;
    for (const pcm of this.held.splice(0)) this.push(pcm);
  }

  /** 播一段靜音，延後之後的聲音。 */
  delay(seconds) {
    this.endsAt = Math.max(this.endsAt, clock());
    this.push(new Float32Array(Math.max(1, Math.round(seconds * RATE))));
  }

  push(pcm) {
    this.node.port.postMessage(pcm);
    for (let from = 0; from < pcm.length; from += 1200) {
      const part = pcm.subarray(from, from + 1200);
      this.marks.push([this.written + from + part.length, part.reduce((most, v) => Math.max(most, Math.abs(v)), 0)]);
    }
    this.written += pcm.length;
    this.endsAt += (pcm.length / RATE) * 1000;
  }

  /** 播完剩下的聲音後關閉；stopped() 為真時立刻安靜。 */
  async finish(stopped = () => false) {
    this.flush();
    while (!stopped() && clock() < this.endsAt + this.latency + 50) await wait(20);
    this.closed = true;
    this.node.port.postMessage("clear");
    this.node.port.postMessage("close");
    await close(this.context);
  }
}

export async function resample(pcm, from, to) {
  if (from === to) return pcm;
  const context = new OfflineAudioContext(1, Math.max(1, Math.round((pcm.length * to) / from)), to);
  const buffer = context.createBuffer(1, pcm.length, from);
  buffer.copyToChannel(pcm, 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.start();
  return (await context.startRendering()).getChannelData(0);
}

/** 音檔 → 24 kHz 單聲道。 */
export async function decodeFile(file) {
  const buffer = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
  const mixed = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    buffer.getChannelData(c).forEach((v, i) => { mixed[i] += v / buffer.numberOfChannels; });
  }
  return mixed;
}
