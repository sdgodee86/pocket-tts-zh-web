"""由 OpenCC 字典產生 models/chinese.json（需要 opencc-python-reimplemented）。

用法：python build_dict.py ../models/chinese.json
"""
import json
import sys
from pathlib import Path

import opencc

FOLDER = Path(opencc.__file__).parent / "dictionary"


def read(name):
    lines = (line.split("\t") for line in (FOLDER / f"{name}.txt").read_text(encoding="utf-8").splitlines() if "\t" in line)
    return {key: value.split(" ")[0] for key, value in lines}


def pack(table):
    table = {key: value for key, value in table.items() if key != value and len(key) == len(value) == 1}
    return ["".join(table), "".join(table.values())]


taiwan = read("TWVariants")
to_taiwan = lambda text: "".join(taiwan.get(char, char) for char in text)
characters = {key: to_taiwan(value) for key, value in {**taiwan, **read("STCharacters")}.items()}
phrases = {key: to_taiwan(value) for key, value in read("STPhrases").items()}
# 只收錄含有多種寫法的字（例如「干」：乾、幹）的詞，其他逐字轉換就正確
ambiguous = {a for key, value in phrases.items() for a, b in zip(key, value) if b != characters.get(a, a)}
phrases = {key: value for key, value in phrases.items() if ambiguous & set(key)}
# 臺灣的「著」在簡體分成「着」（助詞）和「著」（著作）
written = "著名 著作 著述 著称 著者 著录 名著 原著 显著 编著 论著 卓著 巨著 专著 土著 拙著 译著 合著 昭著 遗著".split()
simple = read("TSCharacters")
simplify = {"chars": pack({**simple, "著": "着"}),
            "phrases": "\n".join(f"{''.join(form)}\t{word}" for word in written for form in {tuple(word), tuple(word.replace("称", "稱").replace("录", "錄").replace("显", "顯").replace("编", "編").replace("论", "論").replace("专", "專").replace("译", "譯").replace("遗", "遺"))})}
result = {"simplify": simplify,
          "restore": {"chars": pack(characters), "phrases": "\n".join(f"{k}\t{v}" for k, v in phrases.items())}}
Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
print(len(phrases), "個詞")
