"""產生 models/homophones.tsv：Pocket TTS 字表裡沒有的字 → 同音同聲調、字表裡有的字。

字表外的字會被拆成位元組，模型會唸出無意義的聲音。
用法：python build_homophones.py 拼音表（每行「字<Tab>拼音」，由 Android ICU 的 Han-Latin 產生） ../models
"""
import sys
import unicodedata
from pathlib import Path

# 意思相同或慣用的寫法優先，語氣較自然
VARIANTS = dict("牠它 祂他 痲麻 痺痹 瘉愈 矽细 帧真 幀真 蚵科 拚拼 廿念 吋寸 呎尺 浬里 揹背 瞇眯 砲炮 箝钳 籐藤 鎗枪 隄堤 餽馈 搾榨 撚捻 倣仿 傚效 伕夫 勦剿 諮咨 谘咨 "
                "醣糖 煖暖 燐磷 銲焊 閤合 瞭了 糢模 祇只 衹只 貍狸 踫碰 暱昵 姪侄 濬浚 燄焰 甦苏 嶽岳 彫雕 枴拐 毬球 簷檐 薹苔 啣衔 珪圭 逕径 蔆菱 觔斤 菴庵 鞦秋 韆千 硃朱 囌苏 矇蒙 脩修 麴曲".split())
# 常用但有多種讀音的字不拿來代替
AMBIGUOUS = set("的了着地得都还行长重乐好为中只种发数教调相将少分当应几便看空处间难传转量降强觉解差称藏曾朝弹倒倾冠和假角结禁卡壳可落没磨宁泡铺奇且切曲塞散沙扇舍什盛石识似宿踏吐系吓鲜血咽一不要殷与予载扎占涨折正挣症只著作坐大说谁那哪上个把被参单的干给更哈号荷哄哗晃会混尽劲俊看拉累俩笼率抹闷蒙模呢粘胖片漂撇屏朴铺强悄圈嚷撒丧色煞稍舍省胜刷挑通同吐瓦歪喂兴许旋熏压哑轧要掖应涌晕咋炸粘爪转钻")


def tone(pinyin):
    marks = {"\u0304": 1, "\u0301": 2, "\u030c": 3, "\u0300": 4}
    letters, number = "", 5
    for char in unicodedata.normalize("NFD", pinyin):
        if char in marks:
            number = marks[char]
        else:
            letters += char
    return letters, number


def main():
    sounds = {}
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        char, pinyin = line.split("\t")
        sounds[char] = tone(pinyin)
    folder = Path(sys.argv[2])
    rows = [line.rsplit("\t", 1) for line in (folder / "vocab.tsv").read_text(encoding="utf-8").split("\n") if "\t" in line]
    known = {piece for piece, _ in rows}
    # 簡體字表沒有字頻，改以 GB2312 一級常用字優先
    def common(char):
        try:
            return 0xB0A1 <= int.from_bytes(char.encode("gb2312"), "big") <= 0xD7F9
        except UnicodeEncodeError:
            return False
    same, near = {}, {}
    for char in sorted(known & set(sounds), key=lambda c: (c in AMBIGUOUS, not common(c))):
        same.setdefault(sounds[char], char)
        near.setdefault(sounds[char][0], char)
    lines = []
    for char, sound in sounds.items():
        if char in known:
            continue
        chosen = VARIANTS.get(char)
        if chosen not in known:
            chosen = same.get(sound) or near.get(sound[0])
        if chosen:
            lines.append(f"{char}\t{chosen}")
    (folder / "homophones.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(len(lines), "個字")


if __name__ == "__main__":
    main()
