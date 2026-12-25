// 最小的 ZIP 與 WAV 寫入 (不壓縮)，讓結果可以一次下載。
import { RATE } from "./sound.js";

const TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n;
});

function crc32(bytes) {
  let crc = ~0;
  for (const b of bytes) crc = TABLE[(crc ^ b) & 255] ^ (crc >>> 8);
  return ~crc >>> 0;
}

function pack(fields) {         // [[位元組數, 數值], ...]，小端序
  const out = new Uint8Array(fields.reduce((n, [size]) => n + size, 0));
  let at = 0;
  for (const [size, value] of fields) for (let i = 0; i < size; i++) out[at++] = (value / 2 ** (8 * i)) & 255;
  return out;
}

export function zip(files) {
  const parts = [], directory = [];
  let offset = 0;
  for (const [name, bytes] of files) {
    const title = new TextEncoder().encode(name);
    const shared = [[2, 20], [2, 0x800], [2, 0], [2, 0], [2, 0x21], [4, crc32(bytes)], [4, bytes.length], [4, bytes.length], [2, title.length], [2, 0]];
    const head = pack([[4, 0x04034b50], ...shared]);
    directory.push(pack([[4, 0x02014b50], [2, 20], ...shared, [2, 0], [2, 0], [2, 0], [4, 0], [4, offset]]), title);
    parts.push(head, title, bytes);
    offset += head.length + title.length + bytes.length;
  }
  const size = directory.reduce((n, p) => n + p.length, 0);
  const end = pack([[4, 0x06054b50], [2, 0], [2, 0], [2, files.length], [2, files.length], [4, size], [4, offset], [2, 0]]);
  return new Blob([...parts, ...directory, end], { type: "application/zip" });
}

export function wav(audio) {
  const pcm = Int16Array.from(audio, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32767))));
  const text = (s) => [4, [...s].reduce((n, c, i) => n + c.charCodeAt(0) * 256 ** i, 0)];
  const head = pack([text("RIFF"), [4, 36 + pcm.byteLength], text("WAVE"), text("fmt "), [4, 16], [2, 1], [2, 1],
    [4, RATE], [4, RATE * 2], [2, 2], [2, 16], text("data"), [4, pcm.byteLength]]);
  const out = new Uint8Array(head.length + pcm.byteLength);
  out.set(head);
  out.set(new Uint8Array(pcm.buffer), head.length);
  return out;
}
