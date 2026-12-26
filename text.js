// 文字處理：繁簡轉換、數字唸法、斷詞，以及邊講邊唸時決定哪些字可以唸。
const DIGITS = "零一二三四五六七八九";
const HALF = ",.!?;:()", FULL = "，。！？；：（）";

export const speaks = (text) => /[\p{L}\p{N}]/u.test(text);
export const trimMarks = (text) => text.replace(/[^\p{L}\p{N}]+$/u, "");
export const clean = (text) => text.replace(/^[，。！？、；：,.!?;:\s]+/, "");
const words = (text) => text.match(/[\u3400-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z]+)*/g) ?? [];
/** 中文以字、英文以詞計算。 */
export const count = (text) => words(text).length;
/** 唸多久的估計，以中文字為單位；英文一個詞算 1.5 個字。 */
export const weight = (text) =>
  (text.match(/[\u3400-\u9fff]/g)?.length ?? 0) + 1.5 * (text.match(/[A-Za-z0-9']+/g)?.length ?? 0);

/** 以 OpenCC 字典轉換繁簡；詞優先，其次單字。 */
export class Converter {
  constructor({ chars, phrases = "" }) {
    this.map = new Map();
    const [from, to] = chars.map((list) => [...list]);
    from.forEach((char, i) => this.map.set(char, to[i]));
    this.longest = 1;
    for (const line of phrases.split("\n")) {
      const [key, value] = line.split("\t");
      if (!value) continue;
      this.map.set(key, value);
      this.longest = Math.max(this.longest, key.length);
    }
  }

  convert(text) {
    let out = "";
    for (let i = 0; i < text.length;) {
      let size = Math.min(this.longest, text.length - i);
      while (size > 1 && !this.map.has(text.slice(i, i + size))) size--;
      const part = text.slice(i, i + size);
      out += this.map.get(part) ?? part;
      i += size;
    }
    return out;
  }
}

const digits = (value) => [...value].map((d) => DIGITS[d]).join("");

function section(value) {
  let text = "", zero = false;
  for (const [unit, name] of [[1000, "千"], [100, "百"], [10, "十"], [1, ""]]) {
    const digit = Math.floor(value / unit) % 10;
    if (digit) text += (zero ? "零" : "") + DIGITS[digit] + name;
    zero = !digit && text !== "";
  }
  return text;
}

/** 編號、電話（0 開頭或超過 8 位）逐字唸，其他唸成數量。 */
function integer(value) {
  if (value.length > 8 || (value.length > 1 && value[0] === "0")) return digits(value);
  const high = Math.floor(value / 10000), low = value % 10000;
  const text = (high ? section(high) + "万" + (low > 0 && low < 1000 ? "零" : "") : "") + section(low);
  return (text.startsWith("一十") ? text.slice(1) : text) || "零";
}

function number(value) {
  const [whole, decimal] = value.split(".");
  return integer(whole) + (decimal ? "点" + digits(decimal) : "");
}

/** 整理成模型看得懂的樣子：數字寫成國字、全形標點。輸入應該已經是簡體字；保留開頭的標點。 */
export function readable(text) {
  return text.replace(/\s*[\r\n]+\s*/g, "。")
    .replace(/\d{2,4}(?=年)/g, digits)
    .replace(/(\d{1,2}):(\d{2})(?!\d)/g, (_, hour, minute) =>
      integer(hour) + "点" + (minute === "00" ? "" : (minute[0] === "0" ? digits(minute) : integer(minute)) + "分"))
    .replace(/(?<=\d),(?=\d{3}(?!\d))/g, "")
    .replace(/(\d+(?:\.\d+)?)\s*[%％]/g, (_, value) => "百分之" + number(value))
    .replace(/\d+(?:\.\d+)?/g, number)
    .replace(/[,.!?;:()]/g, (mark) => FULL[HALF.indexOf(mark)])   // 半形標點會讓中文模型唸錯或停不下來
    .replace(/(?<=[\u4e00-\u9fff，。！？；：、])\s+|\s+(?=[\u4e00-\u9fff，。！？；：、])/g, "")
    .replace(/。{2,}/g, "。");
}

export const normalize = (text) => clean(readable(text.trim()));

/** 在標點處切成不超過 limit 個字的段落。 */
export function split(text, limit = 40) {
  const pieces = [];
  for (const clause of text.match(/[^，。！？；：、]+[，。！？；：、]*/g) ?? []) {
    for (let i = 0; i < clause.length; i += limit) {
      const part = clause.slice(i, i + limit), last = pieces.at(-1);
      if (last && last.length + part.length <= limit && (!/[。！？]$/.test(last) || last.length < 12)) {
        pieces[pieces.length - 1] = last + part;
      } else {
        pieces.push(part);
      }
    }
  }
  return pieces.filter(speaks);
}

/** 連續兩次辨識都相同的開頭才算穩定；結尾未完的英文單字不算。 */
export function commonPrefix(a, b) {
  let n = 0;
  while (n < Math.min(a.length, b.length) && a[n].toLowerCase() === b[n].toLowerCase()) n++;
  return b.slice(0, n).replace(/[A-Za-z0-9'’]+$/, "");
}

/** 數數時的「六」常被聽成「没有」。counting 表示上一句剛數到五。 */
export function fixCount(text, counting) {
  text = text.replace(/(四五|四，五，)没有/g, "$1六").replace(/(五)没有(?=七)|(五，)没有(?=，七)/g, "$1$2六");
  return counting ? text.replace(/^没有(?=，?七)/, "六") : text;
}

/** CTC 模型把整段聲音聽成 ids 這幾個字的對數分數；只能用來比較同一段聲音。0 是空白，score(t, id) 是各格的分數。 */
export function likelihood(frames, ids, score) {
  const labels = [0, ...ids.flatMap((id) => [id, 0])];
  const add = (a, b) => {
    const most = Math.max(a, b);
    return most === -Infinity ? most : most + Math.log(Math.exp(a - most) + Math.exp(b - most));
  };
  let row = labels.map((id, i) => (i < 2 && frames ? score(0, id) : -Infinity));
  for (let t = 1; t < frames; t++) {
    row = labels.map((id, i) => {
      let sum = row[i];
      if (i > 0) sum = add(sum, row[i - 1]);
      if (i > 1 && i % 2 && id !== labels[i - 2]) sum = add(sum, row[i - 2]);
      return sum + score(t, id);
    });
  }
  return add(row.at(-1), row.at(-2));
}

/**
 * 從還沒唸完的文字取出一段。句末標點一定換段；逗號要累積到 14 個字才換，前面的字才能連續唸；
 * 太長時（模型上限約 48 個 token）強制換段。
 */
export function nextPassage(text, final) {
  for (const match of text.matchAll(/[。！？；]+|[，、：]/g)) {
    const end = match.index + match[0].length, part = text.slice(0, end);
    if (/[，、：]/.test(match[0]) && count(part) < 14) continue;
    return { text: part, complete: true, rest: text.slice(end) };
  }
  return { text, complete: final || count(text) >= 32, rest: "" };
}

/** a 與 b 各種長度開頭的編輯距離。 */
function distances(a, b) {
  const row = Array.from({ length: b.length + 1 }, (_, i) => i);
  a.forEach((x, i) => {
    let previous = row[0];
    row[0] = i + 1;
    b.forEach((y, j) => {
      const cost = previous + (x === y ? 0 : 1);
      previous = row[j + 1];
      row[j + 1] = Math.min(row[j + 1] + 1, row[j] + 1, cost);
    });
  });
  return row;
}

/** text 中還沒唸過的部分，連同前面的標點。spoken 可能和 text 開頭略有出入（辨識結果後來修正）。 */
export function unspoken(spoken, text) {
  const plain = (value) => [...value.matchAll(/[\p{L}\p{N}]/gu)];
  const done = plain(spoken).map((m) => m[0].toLowerCase()), chars = plain(text);
  if (!done.length) return text;
  const row = distances(done, chars.map((m) => m[0].toLowerCase()));
  let used = 0;
  row.forEach((cost, i) => {
    const gap = Math.abs(i - done.length) - Math.abs(used - done.length);
    if (cost < row[used] || (cost === row[used] && gap < 0)) used = i;
  });
  if (used) return text.slice(chars[used - 1].index + chars[used - 1][0].length);
  return chars.length ? text.slice(chars[0].index) : "";
}

/** 編輯距離 ÷ 標準答案長度。兩邊都要先轉成簡體。 */
export function errorRate(expected, actual) {
  const [a, b] = [expected, actual].map((text) => words(text.toLowerCase().replace(/’/g, "'")));
  return a.length ? distances(a, b).at(-1) / a.length : null;
}

/** SentencePiece unigram 斷詞。vocab.tsv 的行號就是編號；4～259 是單一位元組。homophones 是「詞表裡沒有的字\t同音字」。 */
export class Tokenizer {
  constructor(table, homophones = "") {
    this.pieces = new Map();
    this.longest = 1;
    table.split("\n").forEach((line, id) => {
      const tab = line.lastIndexOf("\t");
      if (id < 260 || tab < 0) return;
      this.pieces.set(line.slice(0, tab), [id, Number(line.slice(tab + 1))]);
      this.longest = Math.max(this.longest, tab);
    });
    for (const line of homophones.split("\n")) {     // 借用同音字，否則會唸成亂音
      const [char, same] = line.trim().split("\t");
      if (same && !this.pieces.has(char)) this.pieces.set(char, this.pieces.get(same));
    }
  }

  encode(text) {
    const chars = [..."\u2581" + text.replaceAll(" ", "\u2581")];
    const best = [{ score: 0 }];
    for (let end = 1; end <= chars.length; end++) {
      best[end] = { score: -Infinity };
      for (let start = Math.max(0, end - this.longest); start < end; start++) {
        const known = this.pieces.get(chars.slice(start, end).join(""));
        if (!known && end !== start + 1) continue;   // 不在詞表裡的字拆成位元組
        const score = best[start].score + (known ? known[1] : -30);
        if (score > best[end].score) best[end] = { score, start, id: known?.[0] };
      }
    }
    const ids = [];
    for (let end = chars.length; end; end = best[end].start) {
      const { start, id } = best[end];
      if (id !== undefined) ids.push(id);
      else ids.push(...[...new TextEncoder().encode(chars.slice(start, end).join(""))].reverse().map((byte) => 4 + byte));
    }
    return ids.reverse();
  }
}
