// 介面與流程。模型都在 Worker 裡執行。
import { GROUPS, Remote, cached, clock, readText } from "./onnx.js";
import { EAR_RATE, Pace, RATE, amplify, join, rms, shorten, trimReference, voicedSeconds } from "./sound.js";
import { Player, decodeFile, openMicrophone, resample } from "./audio.js";
import { Converter, errorRate, readable, speaks } from "./text.js";
import { flow, speak } from "./live.js";
import { wav, zip } from "./zip.js";
import { attach } from "./phone.js";

const $ = (id) => document.getElementById(id);
const buttons = { record: "錄音", dictate: "用說的", typing: "邊打字邊合成", talking: "邊講邊合成" };
const megabytes = (bytes) => `${Math.round(bytes / 1e6)} MB`;
const cores = navigator.hardwareConcurrency || 4;

let ready = false;
let simplify, restore, dictionary = null;
let tts = null, ears = null, hasSpeaker = false;
let reference = null;           // {pcm, id}；pcm 是 24 kHz
let encoded = null;             // 已交給模型的參考聲音
let job = null;                 // 進行中的工作 {name, stopped, finish}
let paces = {};
let sound = { mic: 0, player: null, muted: false };      // 給畫面看的音量，以及靜音
const takes = [];

function say(text, bad = false) {
  $("status").textContent = text;
  $("status").classList.toggle("bad", bad);
}

function refresh() {
  for (const [name, label] of Object.entries(buttons)) {
    const mine = job?.name === name && job.finish;
    $(name).textContent = mine ? { record: "停止錄音", dictate: "說完了" }[name] ?? "結束輸入" : label;
    $(name).classList.toggle("active", Boolean(mine));
    $(name).disabled = !ready || (job && !mine);
  }
  for (const id of ["speak", "open", "input", "output", "opening", "pause", "threads", "denoise", "gain", "headphones"]) $(id).disabled = !ready || Boolean(job);
  $("hear").disabled = Boolean(job) || !reference;
  $("stop").disabled = !job;
  $("score").disabled = Boolean(job) || !takes.some((take) => take.error === undefined);
  $("save").disabled = Boolean(job) || !takes.length;
  for (const button of document.querySelectorAll("#results button")) button.disabled = Boolean(job);
}

/** 執行一件工作；同一時間只有一件。work 傳回結束時要顯示的文字。 */
async function run(name, work) {
  if (job) return;
  const mine = job = { name, stopped: false, finish: null };
  mine.cancelled = new Promise((resolve) => { mine.cancel = resolve; });
  refresh();
  try {
    const message = await work(mine);
    say(mine.stopped ? "已停止" : message ?? "完成");
  } catch (error) {
    console.error(error);
    if (mine.stopped) say("已停止");
    else say(explain(error), true);
    if (error.worker) unload();        // 模型出錯後不能再用，下次重新啟動
  }
  $("progress").hidden = true;
  $("preview").textContent = "";
  job = null;
  refresh();
}

/** 等待 opening，但按下停止就不等了；之後才開好的裝置會用 dispose 關掉。 */
async function unlessStopped(mine, opening, dispose) {
  const opened = await Promise.race([opening, mine.cancelled]);
  if (opened) return opened;
  opening.then(dispose, () => {});
  throw new Error("已停止");
}

function explain(error) {
  if (error.name === "NotAllowedError") return "瀏覽器沒有麥克風權限，請在網址列旁允許後再試";
  if (error.name === "NotFoundError" || error.name === "OverconstrainedError") return "找不到麥克風";
  if (/memory|allocation/i.test(error.message)) return "記憶體不足，請關閉其他分頁再試";
  return "發生錯誤：" + error.message;
}

// ---- 模型 ----

async function load(mine, worker, label, group, start) {
  if (mine.stopped) throw new Error("已停止");
  mine.abort = () => {
    worker.close();
    if (worker === ears) ears = null;
  };
  const total = GROUPS[group].bytes, stored = await cached(group);
  let received = 0;
  $("progress").hidden = false;
  await start((bytes) => {
    received += bytes;
    $("progress").value = received / total;
    say(received < total * 0.999 ? `${stored ? "讀取" : "下載"}${label}… ${megabytes(received)} / ${megabytes(total)}${stored ? "" : "（只需一次）"}` : `啟動${label}…`);
  });
  mine.abort = null;
  $("progress").hidden = true;
}

const threads = () => Number($("threads").value);

/** 繁簡字典有 1 MB，在背景下載，要用到時才等它。 */
const needDictionary = () => dictionary ??= readText("chinese.json").then((text) => {
  const table = JSON.parse(text);
  simplify = new Converter(table.simplify);
  restore = new Converter(table.restore);
}).catch((error) => {
  dictionary = null;
  throw error;
});

async function needSpeech(mine) {
  await needDictionary();
  if (!tts) {
    const worker = new Remote("./tts-worker.js");
    try {
      await load(mine, worker, "合成模型", "speech", (onBytes) => worker.call("init", { threads: threads() }, onBytes));
    } catch (error) {
      worker.close();
      throw error;
    }
    tts = worker;
    encoded = null;
  }
  if (mine.stopped) return;
  if (!reference) throw new Error("請先錄製或載入參考聲音");
  if (encoded !== reference) {
    // 這時沒有別的運算，可以多用幾條執行緒
    const analysing = tts.call("reference", { pcm: reference.pcm, threads: threads() > 1 ? Math.max(threads(), Math.min(4, cores - 1)) : 1 });
    const begun = clock(), show = () => say(`分析參考聲音…（約 5～15 秒，已過 ${Math.floor((clock() - begun) / 1000)} 秒）`), timer = setInterval(show, 500);
    show();
    try {
      await unlessStopped(mine, analysing.then(() => true), () => {});
    } finally {
      clearInterval(timer);
    }
    encoded = reference;
  }
}

async function needEars(mine) {
  await needDictionary();
  if (ears) return;
  const worker = new Remote("./ear-worker.js");
  try {
    await load(mine, worker, "語音辨識模型", "ears", (onBytes) => worker.call("init", { threads: threads() > 1 ? threads() + 1 : 1 }, onBytes));
  } catch (error) {
    worker.close();
    throw error;
  }
  ears = worker;
  hasSpeaker = false;
}

function unload() {       // 執行緒數改變時重新載入
  tts?.close();
  ears?.close();
  tts = ears = encoded = null;
}

// ---- 錄音 ----

const microphone = (mine, rate, onSound) =>
  unlessStopped(mine, openMicrophone({ rate, device: $("input").value, denoise: $("denoise").checked, gain: $("gain").checked, onSound }), (source) => source.close());
const speaker = async (mine) => sound.player = await unlessStopped(mine, Player.open($("output").value), (player) => player.finish(() => true));
const peak = (pcm) => pcm.reduce((most, v) => Math.max(most, Math.abs(v)), 0);

/** 錄到按下結束為止。 */
async function record(mine, rate, longest, message) {
  const blocks = [];
  let seconds = 0, finish;
  const finished = new Promise((resolve) => { finish = resolve; });
  const source = await microphone(mine, rate, (pcm) => {
    blocks.push(pcm);
    seconds += pcm.length / rate;
    sound.mic = peak(pcm);
    mine.seconds = seconds;
    say(`${message} ${seconds.toFixed(1)} 秒　音量 ${"▮".repeat(Math.min(10, Math.ceil(rms(pcm) * 60)))}`);
    if (seconds >= longest) finish();
  });
  mine.finish = finish;
  mine.abort = finish;
  refresh();
  await finished;
  mine.finish = null;
  refresh();
  await source.close();
  listDevices();
  return join(blocks);
}

function useReference(pcm) {
  const whole = trimReference(pcm), trimmed = shorten(whole), seconds = trimmed.length / RATE;
  if (seconds < 1 || voicedSeconds(trimmed, RATE) < 1) throw new Error("聲音太短或太小聲，請至少錄 3 秒，並檢查麥克風");
  const burst = trimmed.filter((v) => Math.abs(v) > 0.99).length > trimmed.length / 1000, louder = amplify(trimmed), quiet = louder !== trimmed;
  reference = { pcm: louder, volume: burst ? "太大聲，有爆音" : quiet ? "偏小，已自動放大" : "正常" };
  const notes = [trimmed !== whole && "只取前面這一段", seconds < 3 && "建議錄 3～10 秒", burst && "音量爆音，請離麥克風遠一點", quiet && "音量偏小，已自動放大"].filter(Boolean);
  $("reference").textContent = `參考聲音 ${seconds.toFixed(1)} 秒${notes.length ? "，" + notes.join("，") : ""}`;
  return "參考聲音準備好了" + (notes.length ? "（" + notes.join("，") + "）" : "");
}

async function play(mine, pcm) {
  const player = await speaker(mine);
  player.delay(0.2);          // 先喚醒藍牙耳機
  player.write(pcm);
  await player.finish(() => mine.stopped);
}

// ---- 合成 ----

function pace() {
  const own = paces[threads()] ??= new Pace();
  own.quick = $("opening").value === "quick";
  return own;
}

function keep(take, mode, latency) {
  take.mode = mode;
  take.seconds = take.pcm.length / RATE;
  take.rtf = take.busy / 1000 / take.seconds;
  take.heard = take.passage.startedAt ? take.passage.startedAt + latency - (take.heardAt ?? take.start) : null;
  take.threads = threads();
  take.reference = reference;
  if (mode !== "整段") take.text = restore.convert(take.text);
  takes.push(take);
  show(take);
}

function show(take) {
  $("results").querySelector(".empty")?.remove();
  const row = document.createElement("tr"), cell = (content) => {
    const td = document.createElement("td");
    td.append(content);
    row.append(td);
    return td;
  };
  const listen = document.createElement("button");
  listen.textContent = "播放";
  listen.onclick = () => run("play", (mine) => play(mine, take.pcm));
  cell(listen);
  cell(take.text);
  const number = (value, digits = 0) => (value === null || value === undefined ? "—" : value.toFixed(digits));
  for (const [value, digits] of [[take.first], [take.heard], [take.rtf, 2], [take.seconds, 1], [take.passage.stall]]) cell(number(value, digits));
  const error = cell("—"), similarity = cell("—"), rating = document.createElement("select");
  rating.setAttribute("aria-label", "自然度");
  rating.append(new Option("—", ""), ...[5, 4, 3, 2, 1].map((v) => new Option(v, v)));
  rating.onchange = () => { take.mos = rating.value; };
  cell(rating);
  take.update = () => {
    error.textContent = take.error === null ? "—" : (take.error * 100).toFixed(0) + "%";
    if (take.error) error.append(Object.assign(document.createElement("small"), { textContent: "聽成：" + take.asr }));
    similarity.textContent = number(take.similarity, 2);
  };
  $("results").append(row);
}

const missedNote = (missed) => (missed.length ? `，模型唸不出：${restore.convert(missed.join("、"))}` : "");

async function synthesize(mine) {
  const input = $("text").value;
  if (!speaks(input)) throw new Error("請輸入要合成的文字");
  await needSpeech(mine);
  if (mine.stopped) return;
  say("合成中…");
  const player = await speaker(mine);
  try {
    const { take, missed } = await speak({ tts, player, input: simplify.convert(input), stopped: () => mine.stopped });
    await player.finish(() => mine.stopped);
    if (mine.stopped) return null;
    if (take) keep({ ...take, text: input.trim() }, "整段", player.latency);
    return take ? "完成" + missedNote(missed) : "模型沒有唸出聲音，請換一段文字或參考聲音";
  } finally {
    if (!player.closed) await player.finish(() => true);
  }
}

/** 邊打字邊合成：可能還沒打完的英文單字或數字先保留，停 1 秒才送出。 */
function watchTyping(clauses) {
  const box = $("text");
  let sent = box.value.length, composing = false, last = box.value, changed = clock();
  const check = (flush) => {
    const value = box.value, now = clock();
    if (value !== last) {
      last = value;
      changed = now;
      sent = Math.min(sent, value.length);
    }
    if (composing && !flush) return;      // 注音還沒選完字
    const fresh = value.slice(sent), idle = now - changed > 1000;
    const size = flush || idle ? fresh.length : fresh.search(/[A-Za-z0-9][A-Za-z0-9.,:'’]*$|$/);
    if (!size) return;
    clauses.push({ text: simplify.convert(fresh.slice(0, size)), at: changed });
    sent += size;
  };
  const start = () => { composing = true; }, end = () => { composing = false; };
  box.addEventListener("compositionstart", start);
  box.addEventListener("compositionend", end);
  const timer = setInterval(check, 30);
  box.focus();
  box.setSelectionRange(sent, sent);
  return () => {
    clearInterval(timer);
    box.removeEventListener("compositionstart", start);
    box.removeEventListener("compositionend", end);
    check(true);
    clauses.push({ end: true });
  };
}

async function live(mine, talking) {
  await needSpeech(mine);
  if (talking && !mine.stopped) await needEars(mine);
  if (mine.stopped) return;
  if (talking) $("text").value = "";
  sound.muted = false;
  const missed = [];
  do {
    mine.again = false;
    missed.push(...await converse(mine, talking));
  } while (mine.again && !mine.stopped);
  return "完成" + missedNote(missed);
}

/** 一次收音（或打字）到唸完為止，傳回唸不出的文字。說話中換了唸法或裝置時，live 會用新的設定再開始一次。 */
async function converse(mine, talking) {
  const follow = $("headphones").checked, own = pace(), clauses = [], waiting = [];
  const stopped = () => mine.stopped;
  let player = null, source = null, listening = null, failure = null, muted = null, heardAt = 0, leaving = false;
  const settle = (all) => {        // 播完的段落才有完整的卡頓數據
    while (waiting.length && (all || waiting.length > 1 || player.endsAt < clock())) keep(waiting.shift(), talking ? "邊講" : "打字", player.latency);
  };
  try {
    if (talking) {
      listening = ears.call("listen", { pause: Number($("pause").value), instant: follow }, (part) => {
        if (part.preview !== undefined) $("preview").textContent = restore.convert(part.preview);
        if (part.heard) {
          own.heard(part.count, part.seconds);
          $("text").value = ($("text").value + "\n" + restore.convert(part.heard)).trim();
          $("text").scrollTop = $("text").scrollHeight;
        }
        if (part.clause) clauses.push(part.clause);
      }).catch((error) => { failure = error; }).finally(() => clauses.push({ end: true }));
      if (!mine.switching) say("開啟麥克風…");
      // 先開麥克風再開喇叭：藍牙耳機會在開麥克風時切換模式
      source = await microphone(mine, EAR_RATE, (pcm) => {
        heardAt = clock();
        const mute = !follow && player?.endsAt && clock() < player.endsAt + player.latency + 300;
        sound.mic = sound.muted ? 0 : peak(pcm);
        if (mute || sound.muted) pcm = new Float32Array(pcm.length);       // mute 是避免把喇叭的聲音當成你說的話
        if (mute !== muted && mine.finish && !leaving) {
          muted = mute;
          say(mute ? "播放中，暫停收音…" : follow ? "請說話，會跟著你唸" : "請說話，停頓後就會唸出來");
        }
        ears.tell("sound", { pcm, at: clock() });
      });
      heardAt = clock();
      player = await speaker(mine);
      const leave = async () => {      // 不再收音，已經說的會唸完
        if (leaving) return;
        leaving = true;
        await source.close();
        ears.tell("end");
      };
      mine.finish = () => {
        mine.finish = null;
        mine.again = false;
        mine.closing = true;
        refresh();
        say("唸完剩下的內容…");
        leave();
      };
      mine.restart = () => {
        if (mine.closing) return;
        mine.again = mine.switching = true;
        say("切換中，先把剛才說的唸完…");
        leave();
      };
      mine.listening = true;
      mine.switching = false;
      if (mine.closing) mine.finish();   // 切換途中就按了結束
      mine.abort = () => ears.tell("halt");
    } else {
      player = await speaker(mine);
      const finish = watchTyping(clauses);
      say("請在文字框繼續打字，會跟著唸；打完按「結束輸入」");
      mine.finish = () => {
        mine.finish = null;
        refresh();
        say("唸完剩下的內容…");
        finish();
      };
      mine.abort = () => mine.finish?.();
    }
    refresh();
    const timer = setInterval(() => {
      settle(false);
      if (talking && mine.finish && !leaving && !failure && clock() - heardAt > 5000) {
        failure = new Error("麥克風沒有聲音傳來，請確認已連線，再試一次");
        ears.tell("halt");
      }
    }, 200);
    let missed;
    try {
      ({ missed } = await flow({ tts, player, pace: own, clauses, typing: !talking, stopped, onTake: (take) => waiting.push(take) }));
    } finally {
      clearInterval(timer);
    }
    if (failure) throw failure;
    await player.finish(stopped);
    settle(true);
    return missed;
  } finally {
    if (talking) {
      ears.tell("halt");
      await source?.close().catch(() => {});
      await listening;
    } else {
      mine.finish?.();
    }
    if (player && !player.closed) await player.finish(() => true);
  }
}

// ---- 評分與下載 ----

async function score(mine) {
  await needEars(mine);
  if (!hasSpeaker) {
    await load(mine, ears, "聲紋模型", "speaker", (onBytes) => ears.call("initSpeaker", { threads: threads() }, onBytes));
    hasSpeaker = true;
  }
  const todo = takes.filter((take) => take.error === undefined);
  for (const [i, take] of todo.entries()) {
    if (mine.stopped) return;
    say(`評分中… ${i + 1} / ${todo.length}`);
    const pcm = await resample(take.pcm, RATE, EAR_RATE), voice = await resample(take.reference.pcm, RATE, EAR_RATE);
    const asr = await ears.call("dictate", { pcm });
    take.asr = restore.convert(asr);
    take.similarity = await ears.call("similarity", { reference: voice, pcm });
    take.error = errorRate(readable(simplify.convert(take.text)), readable(asr))      // 數字都換成國字再比;
    take.update();
  }
  return "評分完成";
}

function save() {
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const lines = [["檔案", "模式", "文字", "執行緒", "首塊ms", "出聲ms", "RTF", "長度s", "卡頓ms", "播放速度", "聽寫", "字錯率", "相似度", "自然度"]];
  const files = takes.map((take, i) => {
    const name = `${String(i + 1).padStart(3, "0")}.wav`;
    lines.push([name, take.mode, take.text, take.threads, take.first.toFixed(0), take.heard?.toFixed(0), take.rtf.toFixed(3), take.seconds.toFixed(2),
      take.passage.stall.toFixed(0), take.speed.toFixed(2), take.asr, take.error?.toFixed(3), take.similarity?.toFixed(3), take.mos]);
    return [name, wav(take.pcm)];
  });
  const csv = new TextEncoder().encode("\ufeff" + lines.map((line) => line.map(quote).join(",")).join("\r\n"));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(zip([["results.csv", csv], ...files]));
  link.download = `tts-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.zip`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

// ---- 啟動 ----

async function listDevices() {
  const devices = await navigator.mediaDevices?.enumerateDevices().catch(() => []) ?? [];
  for (const [id, kind] of [["input", "audioinput"], ["output", "audiooutput"]]) {
    const chosen = $(id).value, found = devices.filter((device) => device.kind === kind && device.deviceId && device.deviceId !== "default");
    $(id).replaceChildren(new Option("系統預設", ""), ...found.map((device) => new Option(device.label || "未命名裝置", device.deviceId)));
    $(id).value = found.some((device) => device.deviceId === chosen) ? chosen : "";
  }
  $("input").dispatchEvent(new Event("listed"));
  $("output-row").hidden = !("setSinkId" in AudioContext.prototype);
}

function remember() {        // 設定留在這台裝置
  for (const id of ["opening", "pause", "threads", "denoise", "gain", "headphones"]) {
    const key = $(id).type === "checkbox" ? "checked" : "value", stored = localStorage.getItem(id);
    if (stored !== null) $(id)[key] = key === "checked" ? stored === "true" : stored;
    if ($(id).selectedIndex === -1) $(id).selectedIndex = 0;
    $(id).addEventListener("change", () => localStorage.setItem(id, $(id)[key]));
  }
}

async function start() {
  if (await self.isolating) return;
  const most = crossOriginIsolated ? Math.min(8, cores) : 1;
  const usual = cores >= 6 ? 2 : 1;       // 合成和辨識會同時跑，再多反而互相搶 CPU
  $("threads").replaceChildren(...Array.from({ length: most }, (_, i) => new Option(i + 1, i + 1)));
  $("threads").value = Math.min(most, usual);
  // 手機麥克風的原始音量很小，要開自動增益；電腦通常已經夠大聲，再放大容易爆音
  $("gain").checked = /Android|iPhone|iPad|Harmony|Mobile/i.test(navigator.userAgent) || matchMedia("(pointer: coarse)").matches;
  remember();
  $("threads").addEventListener("change", unload);
  $("opening").addEventListener("change", pace);                                                       // 立刻生效
  for (const id of ["headphones", "output"]) $(id).addEventListener("change", () => job?.restart?.());  // 說話中要重新開始收音
  navigator.mediaDevices?.addEventListener("devicechange", listDevices);
  listDevices();                // 不必等：藍牙耳機切換時，瀏覽器可能很久才回應
  needDictionary().catch(() => {});
  ready = self.started = true;
  sessionStorage.removeItem("repaired");
  refresh();
  const first = await cached("speech") ? "" : `第一次合成要下載約 ${megabytes(GROUPS.speech.bytes)}；用說的或評分再下載約 ${megabytes(GROUPS.ears.bytes)}，建議使用 Wi-Fi。`;
  say(`請先錄參考聲音。${first}${crossOriginIsolated ? "" : "這個瀏覽器只能用單一執行緒，會比較慢。"}`);
}

const recordReference = () => run("record", async (mine) => {
  const pcm = await record(mine, RATE, 25, "錄音中，請唸上面的句子…");
  return mine.stopped ? null : useReference(pcm);
});
$("record").onclick = () => job ? job.finish?.() : recordReference();
$("open").onclick = () => $("file").click();
$("file").onchange = () => {
  const [file] = $("file").files;
  $("file").value = "";
  if (file) return run("open", async () => useReference(await decodeFile(file).catch(() => { throw new Error("無法讀取這個音檔"); })));
};
$("hear").onclick = () => run("hear", (mine) => play(mine, reference.pcm));
$("speak").onclick = () => run("speak", synthesize);
$("dictate").onclick = () => job ? job.finish?.() : run("dictate", async (mine) => {
  await needEars(mine);
  const pcm = mine.stopped ? null : await record(mine, EAR_RATE, 120, "請說話…");
  if (mine.stopped) return null;
  say("辨識中…");
  const heard = await ears.call("dictate", { pcm });
  if (!speaks(heard)) return "沒有聽到說話，請再試一次";
  $("text").value = restore.convert(heard);
  return reference ? synthesize(mine) : "已辨識成文字；錄好參考聲音後就能合成";
});
$("typing").onclick = () => job ? job.finish?.() : run("typing", (mine) => live(mine, false));
$("talking").onclick = () => job ? job.finish?.() : run("talking", (mine) => live(mine, true));
const stop = () => {
  if (!job) return;
  job.stopped = true;
  job.cancel();
  tts?.tell("stop", { before: tts.next });
  job.abort?.();
};
$("stop").onclick = stop;
$("score").onclick = () => run("score", score);
$("save").onclick = save;
refresh();
attach({
  get ready() { return ready; },
  get job() { return job; },
  get reference() { return reference; },
  get takes() { return takes; },
  get level() { return Math.max(job?.finish ? sound.mic : 0, sound.player?.level ?? 0); },
  get muted() { return sound.muted; },
  mute(on) { sound.muted = on; },
  status: () => ({ text: $("status").textContent, bad: $("status").classList.contains("bad") }),
  record: recordReference, stop,
  speak: () => run("speak", synthesize),
  talk: () => run("talking", (mine) => live(mine, true)),
  play: (pcm) => run("play", (mine) => play(mine, pcm)),
});
start().catch((error) => say(explain(error), true));
