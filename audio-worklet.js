// 音訊執行緒：麥克風收音與喇叭播放。
class Microphone extends AudioWorkletProcessor {
  block = new Float32Array(Math.round(sampleRate / 20));
  fill = 0;

  process([input]) {
    for (const value of input[0] ?? []) {
      this.block[this.fill++] = value;
      if (this.fill === this.block.length) {
        this.port.postMessage(this.block.slice());
        this.fill = 0;
      }
    }
    return true;
  }
}

/** 依序播放收到的聲音，並定期回報已播放的取樣數。 */
class Speaker extends AudioWorkletProcessor {
  queue = [];
  offset = 0;
  played = 0;
  tick = 0;
  open = true;

  constructor() {
    super();
    this.port.onmessage = ({ data }) => {
      if (data === "close") this.open = false;
      else if (data === "clear") this.queue = [];
      else this.queue.push(data);
    };
  }

  process(_, [output]) {
    const out = output[0];
    let at = 0;
    while (at < out.length && this.queue.length) {
      const pcm = this.queue[0], size = Math.min(out.length - at, pcm.length - this.offset);
      out.set(pcm.subarray(this.offset, this.offset + size), at);
      at += size;
      this.offset += size;
      this.played += size;
      if (this.offset === pcm.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    // 聽不到的雜訊（約 -80 dB），避免藍牙耳機休眠後切掉第一個字
    for (let i = 0; i < out.length; i++) out[i] += (Math.random() - 0.5) * 2e-4;
    for (const channel of output.slice(1)) channel.set(out);
    if (++this.tick % 8 === 0 && at) this.port.postMessage(this.played);
    return this.open;
  }
}

registerProcessor("microphone", Microphone);
registerProcessor("speaker", Speaker);
