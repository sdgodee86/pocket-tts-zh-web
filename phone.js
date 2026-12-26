// 主要畫面，和手機 APP 相同，仿 SNAC Codec 的通話介面。疊在完整的設定與評估頁上，錄音、合成與辨識都由 app.js 負責（由 attach 接上）。
import { RATE } from "./sound.js";

const $ = (id) => document.getElementById("ph-" + id);
const field = (id) => document.getElementById(id);      // 設定與評估頁的欄位
const STYLES = {
  smooth: ["較順", "少停頓", "句首多等一下，中途較少停下來。要戴耳機"],
  quick: ["快出聲", "少等待", "兩個字就開始唸，中途較常停頓。要戴耳機"],
  whole: ["說完再唸", "免耳機", "每次停頓後才唸出那一句，唸的時候暫停收音"],
};
const HEADSET = "M4 14v-2a8 8 0 0 1 16 0v2M4 14h3v6H5.5A1.5 1.5 0 0 1 4 18.5zM20 14h-3v6h1.5a1.5 1.5 0 0 0 1.5-1.5z";
const SPEAKER = "M4 9.5v5h3.5L12 19V5L7.5 9.5zM15.5 9a4 4 0 0 1 0 6M18 6.5a8 8 0 0 1 0 11";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let app = null, screen = "home", tool = false, sheet = "";
let wearing = false;            // 戴著耳機；戴著時也可以選「說完再唸」
let playing = "";               // 正在試聽 "voice" 或 "result"
let session = null;             // 這次說話或打字 {typed, first: 之前有幾筆結果, began, seconds, over, problem}
let loudest = 0;                // 這次錄音到目前為止的最大音量
let problem = "";               // 錄音或載入參考聲音失敗的原因

const style = () => (field("headphones").checked ? field("opening").value : "whole");

function set(id, value) {
  const box = field(id), key = box.type === "checkbox" ? "checked" : "value";
  if (box[key] === value) return;
  box[key] = value;
  box.dispatchEvent(new Event("change"));
}

function choose(name) {
  if (name !== "whole") {
    wearing = true;
    set("opening", name);
  }
  set("headphones", name !== "whole");
}

/** 用喇叭時只能說完再唸，不然會聽到自己唸的聲音。 */
function wear(on) {
  if (on === wearing) return;
  wearing = on;
  set("headphones", on);
}

// ---------- 動作 ----------

/** 停止試聽。其他工作進行中時傳回 false。 */
async function quiet() {
  if (playing) app.stop();
  while (playing) await sleep(20);
  return !app.job;
}

async function listen(which) {
  const again = playing === which;
  if (!await quiet() || again) return;
  playing = which;
  draw();
  if (which === "voice") await app.play(app.reference.pcm);
  else {
    const gap = new Float32Array(RATE / 5), parts = mine().flatMap((take) => [take.pcm, gap]);
    const all = new Float32Array(parts.reduce((n, part) => n + part.length, 0));
    let at = 0;
    for (const part of parts) {
      all.set(part, at);
      at += part.length;
    }
    await app.play(all);
  }
  playing = "";
  draw();
}

const mine = () => app.takes.slice(session.first, session.last);

/** 上一件工作的結果。 */
function report() {
  const { text, bad } = app.status();
  return { text: text.replace(/^發生錯誤：/, ""), bad };
}

async function perform(typed) {
  if (!await quiet()) return;
  if (!app.reference) return open("home");
  const own = session = { typed, first: app.takes.length, last: undefined, began: 0, seconds: 0, over: false, problem: "" };
  if (typed) field("text").value = $("text").value;     // 說話時這個欄位會換成逐字稿
  app.mute(false);
  screen = "live";
  draw();
  await (typed ? app.speak() : app.talk());
  own.last = app.takes.length;
  own.over = true;
  const { text, bad } = report();
  if (bad || (typed && !mine().length && text !== "已停止")) own.problem = text;
  sheet = "";
  screen = mine().length || own.problem ? "ended" : typed ? "type" : "home";
  draw();
}

/** 紅色按鈕：先是說完了，再按一次立刻停止。 */
function finish() {
  const { job } = app;
  if (!session.typed && job?.listening && job.finish) job.finish();
  else app.stop();
  draw();
}

async function record() {
  if (!await quiet()) return;
  problem = "";
  loudest = 0;
  screen = "record";
  draw();
  await app.record();
  settled();
}

/** 錄音或載入音檔結束。 */
function settled() {
  const { text, bad } = report();
  problem = bad ? text : "";
  screen = app.reference || problem ? "voice" : "home";
  draw();
}

async function choosefile() {
  if (!await quiet()) return;
  field("open").click();
}

async function open(next) {
  if (!await quiet()) return;
  if (next !== "voice") problem = "";
  screen = next === "home" && !app.reference ? "first" : next;
  if (next === "type") setTimeout(() => $("text").focus());
  draw();
}

function setTool(on) {
  tool = on;
  draw();
  scrollTo(0, 0);
}

// ---------- 顯示 ----------

const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const text = (id, value) => { if ($(id).textContent !== value) $(id).textContent = value; };
const seconds = (ms) => (ms / 1000).toFixed(1) + " 秒";
const median = (list) => list.sort((a, b) => a - b)[Math.floor(list.length / 2)];

function note(id, value, bad = false) {
  text(id, value);
  $(id).classList.toggle("bad", bad);
}

function pick(name, about, on, act) {
  const button = Object.assign(document.createElement("button"), { className: "ph-pick", onclick: act });
  button.setAttribute("aria-pressed", on);
  button.append(Object.assign(document.createElement("b"), { textContent: name }), Object.assign(document.createElement("span"), { textContent: about }));
  return button;
}

function facts(id, rows) {
  $(id).replaceChildren(...rows.map(([title, value]) => {
    const row = document.createElement("div");
    row.append(Object.assign(document.createElement("dt"), { textContent: title }), Object.assign(document.createElement("dd"), { textContent: value }));
    return row;
  }));
}

function drawSheet() {
  $("sheet").hidden = !sheet;
  if (!sheet) return;
  const close = (act) => () => {
    sheet = "";
    act();
    draw();
  };
  if (sheet === "style") {
    text("sheet-title", "唸法");
    $("choices").replaceChildren(...Object.entries(STYLES).map(([id, [name, , about]]) => pick(name, about, id === style(), close(() => choose(id)))));
  } else {
    text("sheet-title", "聲音從哪裡出來");
    $("choices").replaceChildren(pick("耳機", "可以邊講邊唸", wearing, close(() => wear(true))),
      pick("喇叭", "會等你說完一句再唸", !wearing, close(() => wear(false))));
    // 瀏覽器有提供裝置清單時，也可以指定要用哪一個
    const list = [...field("output").options];
    if (!field("output-row").hidden && list.length > 1) {
      const select = Object.assign(document.createElement("select"), { onchange: () => close(() => set("output", select.value))() });
      select.replaceChildren(...list.map((option) => new Option(option.text, option.value, false, option.selected)));
      const label = Object.assign(document.createElement("label"), { className: "ph-devices", textContent: "播放裝置" });
      label.append(select);
      $("choices").append(label);
    }
  }
}

/** 畫面有變動時重畫；一直在變的部分在 tick。 */
function draw() {
  document.body.classList.toggle("phone", !tool);
  if (tool || !app) return;
  if (screen === "home" && !app.reference) screen = "first";
  if (screen === "first" && app.reference) screen = "home";
  for (const name of ["first", "home", "record", "voice", "type", "live", "ended"]) $(name).hidden = name !== screen;
  const mineVoice = playing === "voice" || ["first", "record", "voice"].includes(screen);
  field("phone").classList.toggle("ph-voice", mineVoice);
  if (screen === "home") {
    $("styles").replaceChildren(...Object.entries(STYLES).map(([id, [name, short]]) => pick(name, short, id === style(), () => {
      choose(id);
      draw();
    })));
    text("hint", style() === "whole" ? "不必戴耳機，會等你說完一句再唸" : "請戴上耳機，不然會把自己唸的聲音又聽進去");
  }
  if (screen === "voice") {
    const pcm = app.reference?.pcm;
    $("voice-facts").hidden = $("try").hidden = !pcm;
    if (pcm) facts("voice-facts", [["長度", (pcm.length / RATE).toFixed(1) + " 秒"], ["音量", app.reference.volume]]);
    const mics = [...field("input").options];
    $("mic-row").hidden = mics.length < 3;        // 只有一個麥克風時不必選
    if (mics.length > 2) {
      $("mic").replaceChildren(...mics.map((option) => new Option(option.text, option.value)));
      $("mic").value = field("input").value;
    }
    text("voice-problem", problem ? problem + (pcm ? "。原本的錄音還在，可以繼續用。" : "") : "");
    $("try").setAttribute("aria-pressed", playing === "voice");
    text("try-about", playing === "voice" ? "播放中，再點一次停止" : "聽錄下的聲音");
    $("voice-done").disabled = !pcm;
  }
  if (screen === "live") {
    $("controls").hidden = session.typed;
    text("output-name", wearing ? "耳機" : "喇叭");
    $("output-icon").setAttribute("d", wearing ? HEADSET : SPEAKER);
    text("style-name", STYLES[style()][0]);
    $("mute").setAttribute("aria-pressed", app.muted);
  }
  if (screen === "ended") {
    const takes = mine(), { typed } = session;
    text("result", takes.length ? (typed ? "唸完了" : "說完了") : "沒有唸出來");
    text("total", clock(session.seconds));
    text("reason", session.problem);
    for (const id of ["facts", "compare", "details"]) $(id).hidden = !takes.length;
    if (takes.length) {
      const heard = takes.map((take) => take.heard).filter((value) => value !== null), stall = Math.max(...takes.map((take) => take.passage.stall));
      const delay = heard.length ? seconds(median(heard)) : "–", gap = stall < 50 ? "沒有" : "最多 " + seconds(stall);
      facts("facts", typed ? [["按下到出聲", delay], ["聲音中斷", gap], ["長度", takes[0].seconds.toFixed(1) + " 秒"]]
        : [["說話到出聲", "約 " + delay], ["唸法", STYLES[style()][0]], ["中途停頓", gap]]);
      for (const [id, about] of [["voice", "錄下的原音"], ["result", "剛才唸的"]]) {
        $("hear-" + id).setAttribute("aria-pressed", playing === id);
        text(`hear-${id}-about`, playing === id ? "播放中" : about);
      }
    }
    text("again", typed ? "再打一段" : "再說一次");
  }
  drawSheet();
  tick();
}

function tick() {
  if (tool || !app) return;
  const { job, ready } = app, status = app.status(), progress = field("progress");
  if (screen === "first" || screen === "home") {
    const label = ready ? (screen === "home" ? "開始說話" : "開始錄音") : status.bad ? "無法啟動" : "準備中…";
    for (const id of screen === "home" ? ["talk", "go-type", "go-voice"] : ["start", "load"]) $(id).disabled = !ready || Boolean(job);
    text(screen === "home" ? "talk-label" : "start-label", label);
    const box = screen === "home" ? "home-problem" : "first-problem";
    text(box, status.bad && !job ? status.text : "");
  }
  let level = app.level;
  if (screen === "record") {
    const passed = job?.seconds ?? 0;
    text("record-time", clock(passed));
    if (job?.finish) loudest = Math.max(loudest, level);
    const faint = passed > 2 && loudest < 0.08;
    note("record-note", !job?.finish ? "正在開啟麥克風…" : passed < 5 ? "至少唸 5 秒" : "可以了，想多說幾句也行（最長 25 秒）", faint);
    if (faint) text("record-note", "聲音很小，請靠近麥克風一點");
    text("record-label", job?.finish ? "錄好了" : "取消");
  }
  if (screen === "live" && !session.over) {
    const { typed } = session, takes = app.takes.slice(session.first), last = takes.at(-1);
    const started = typed ? status.text === "合成中…" || session.began : job?.listening;
    if (started && !session.began) session.began = performance.now();
    if (session.began) session.seconds = (performance.now() - session.began) / 1000;
    text("time", clock(session.seconds));
    const closing = job?.closing, switching = job?.switching;
    text("title", !started ? "準備中" : typed || closing ? "正在唸" : "請說話");
    if (!started) note("note", status.text);
    else if (typed) note("note", "用你的聲音唸出這段文字");
    else if (closing) note("note", "把剩下的唸完…");
    else if (switching) note("note", "切換中，先把剛才說的唸完…");
    else if (app.muted) note("note", "已靜音，不會聽你說話", true);
    else if (status.text.startsWith("播放中")) note("note", "正在唸，先不聽你說話");
    else if (!last) note("note", "正在聽…");
    else if (last.passage.stall > 500) note("note", `跟得有點吃力，中途停了 ${seconds(last.passage.stall)}`, true);
    else note("note", last.heard === null ? "正在聽…" : `順暢，說話到出聲約 ${seconds(last.heard)}`);
    $("progress").hidden = progress.hidden;
    $("progress").value = progress.value;
    const said = typed || started ? field("text").value : "", next = typed ? "" : field("preview").textContent;
    if ($("said").textContent !== said || $("next").textContent !== next) {
      text("said", said);
      text("next", next && said ? "\n" + next : next);
      if (!typed) $("words").scrollTop = $("words").scrollHeight;
    }
    $("mute").disabled = !started || closing;
    $("output").disabled = $("style").disabled = !started || closing || switching;
    const name = !typed && started && !closing ? "說完了" : "立刻停止";
    text("finish-label", name);
    if (!started) level = 0;
  }
  const loud = level > 1e-4 ? Math.min(1, Math.max(0, (20 * Math.log10(level) + 50) / 42)) : 0;
  for (const ring of field("phone").querySelectorAll("section:not([hidden]) .ph-ring")) {
    ring.style.transform = ring.classList.contains("ph-inner") ? `scale(${0.75 + loud * 0.25})` : `scale(${0.6 + loud * 0.4})`;
  }
}

/** 由 app.js 在準備好時呼叫。 */
export function attach(host) {
  app = host;
  const on = (id, act) => { $(id).onclick = act; };
  on("talk", () => perform(false));
  on("go-type", () => open("type"));
  on("go-voice", () => open("voice"));
  on("start", record);
  on("load", choosefile);
  on("record-stop", () => app.job?.finish ? app.job.finish() : app.stop());
  on("try", () => listen("voice"));
  on("voice-again", record);
  on("voice-load", choosefile);
  on("voice-done", () => open("home"));
  on("speak", () => perform(true));
  on("finish", finish);
  on("mute", () => {
    app.mute(!app.muted);
    draw();
  });
  on("output", () => { sheet = "output"; draw(); });
  on("style", () => { sheet = "style"; draw(); });
  on("shade", () => { sheet = ""; draw(); });
  on("hear-voice", () => listen("voice"));
  on("hear-result", () => listen("result"));
  on("details", async () => await quiet() && setTool(true));
  on("done", () => open("home"));
  on("again", () => session.typed ? open("type") : perform(false));
  for (const button of field("phone").querySelectorAll(".ph-back")) button.onclick = () => open("home");
  for (const button of field("phone").querySelectorAll(".ph-gear")) button.onclick = async () => await quiet() && setTool(true);
  field("tool-back").onclick = () => {
    if (app.job) app.stop();
    wearing ||= field("headphones").checked;
    setTool(false);
  };
  // 打字框和設定頁的文字框是同一份內容
  $("text").value = field("text").value;
  $("text").oninput = () => { field("text").value = $("text").value; };
  $("mic").onchange = () => set("input", $("mic").value);
  field("input").addEventListener("listed", () => screen === "voice" && draw());
  field("file").addEventListener("change", async () => {
    if (tool) return;
    await sleep(0);
    while (app.job) await sleep(50);
    settled();
  });
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !sheet) return;
    sheet = "";
    draw();
  });
  setTimeout(() => {
    wearing = field("headphones").checked;
    draw();
    setInterval(tick, 100);
  });
}
