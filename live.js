// 合成流程：整段文字合成，以及文字陸續到來時的連續唸。
import { clock } from "./onnx.js";
import { RATE, SilenceTrimmer, Stretcher, join } from "./sound.js";
import * as text from "./text.js";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** 整段文字已經有了：切成模型一次能唸的長度，依序合成並接著播。 */
export async function speak({ tts, player, input, stopped }) {
  const start = clock(), passage = player.begin(), audio = [], missed = [];
  let first = 0, busy = 0;
  for (const piece of text.split(text.normalize(input))) {
    if (stopped()) break;
    const begin = clock(), before = audio.length;
    const trimmer = new SilenceTrimmer(RATE, (pcm) => {
      audio.push(pcm);
      player.write(pcm);
    });
    await tts.call("extend", { text: piece, fresh: true, final: true }, (pcm) => {
      first ||= clock();
      trimmer.add(pcm);
    });
    trimmer.finish();
    busy += clock() - begin;
    if (stopped()) break;
    if (audio.length === before) missed.push(piece);
    else player.write(new Float32Array(RATE * (/[。！？]$/.test(piece) ? 0.3 : 0.12)));
  }
  player.flush();
  const pcm = join(audio);
  return { missed, take: pcm.length ? { text: input.trim(), pcm, passage, start, first: first - start, busy, speed: 1 } : null };
}

/**
 * 連續唸：湊滿幾個字就開始，新的字接著已經唸出的聲音往下唸，只有標點才停頓。
 * clauses 是陸續收到的 {text, at, last: 這句說完了, paused: 說話的人停了一下, end: 不會再有了}。
 */
export async function flow({ tts, player, pace, clauses, typing, stopped, onTake }) {
  const missed = [];
  let pending = "", heardAt = 0, arrived = 0, ended = false, release = false, planned = 0, current = null;
  while (!stopped()) {
    while (!ended && clauses.length) {
      const clause = clauses.shift();
      if (clause.end) {
        ended = true;
        break;
      }
      if (!pending) heardAt = clause.at;
      release = Boolean(clause.paused || clause.last);
      pending += text.readable(clause.text);
      arrived = clock();
      if (clause.last) {
        pending = pending.replace(/[^\p{L}\p{N}。！？]+$/u, "");
        if (pending && !/[。！？]$/.test(pending)) pending += "。";
      }
    }
    if (!current) pending = text.clean(pending);
    if (!pending) {
      if (ended) break;
      await sleep(15);
      continue;
    }
    const now = clock(), left = (player.endsAt - now) / 1000;
    // 打字停下來、聲音也快唸完時，把扣住的最後幾個字唸完
    const idle = typing && now - arrived > 1000 && left < 0.1;
    const { text: part, complete, rest } = text.nextPassage(pending, ended || idle), count = text.count(part);
    const fresh = !current || count !== current.count || (release && !current.released);
    const early = current ? left > 1.4 * planned + 0.15 && !release : count < (pace.quick ? 2 : 3) && !release;
    if (!complete && (!fresh || early)) {
      await sleep(15);
      continue;
    }
    const isNew = !current;
    if (isNew) {
      if (!complete) player.delay(pace.delay);      // 先等一下，之後才有餘裕等後面的字
      const audio = [], passage = player.begin();
      const stretcher = new Stretcher(RATE, (pcm) => {
        audio.push(pcm);
        player.write(pcm);
      });
      current = { audio, passage, stretcher, trimmer: new SilenceTrimmer(RATE, (pcm) => stretcher.add(pcm)),
        heardAt, start: now, first: 0, busy: 0, length: 0, count: 0, released: false };
    }
    const active = current;
    active.stretcher.speed = pace.speed(count - (active.length / RATE) * pace.natural);
    if (fresh || !active.released) {
      await tts.call("extend", { text: part, fresh: isNew, final: complete, release }, (pcm) => {
        if (stopped()) return;
        active.first ||= clock() - active.start;
        active.length += pcm.length;
        active.trimmer.add(pcm);
      });
    }
    active.count = count;
    active.released = release;
    active.busy += clock() - now;
    if (!complete) {
      planned = Math.max((clock() - now) / 1000, 0.8 * planned);
      continue;
    }
    if (stopped()) break;
    active.trimmer.finish();
    active.stretcher.finish();
    player.flush();
    if (!active.audio.length) {
      if (text.speaks(part)) missed.push(part);
    } else {
      const { passage, start, first, busy, stretcher } = active;
      pace.spoke(count, active.length / RATE, passage.stall / 1000);
      onTake({ text: part, pcm: join(active.audio), passage, start, first, busy, heardAt: active.heardAt, speed: stretcher.speed });
      player.write(new Float32Array(RATE * (/[。！？]$/.test(part) ? 0.3 : 0.12)));
    }
    current = null;
    pending = rest;
    heardAt = clock();
  }
  return { missed };
}
