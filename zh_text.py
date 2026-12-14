# 副本：正本在 media-toolkit 的 lexicon/zh_text.py，請改正本後執行 sync，不要在這裡改。
"""中文文字的小工具（共用一份）：整數的中文讀法、繁轉簡、「著」的 zhù 詞表與「著→着」。

正本在 media-toolkit 的 lexicon/，同步到各專案，跟 poly_core.py、hear_lines.py、voxcpm_batch.py、voice_pick.py 放同一個資料夾；
這四支與各專案的本地工具都從這裡匯入，不要各自再抄一份。要加「著」的詞只改這裡的正本。
只用標準函式庫；opencc 選用（沒裝時 t2s() 回傳 None、make_t2s() 丟錯）。

整數讀法有兩種，都是給「配音稿」與「聽寫比對」用的（歌詞照位值念的寫法在各專案自己的歌詞工具裡，念法不同，不在這裡）：
  int_zh(n)       0–999 照位值念；1000 以上逐字念（1637 → 一六三七，年份不會被念成一千六百…）
  int_zh_full(n)  1000–9999 念「千」（1800 → 一千八百、1050 → 一千零五十）；其他同 int_zh

「著」：OpenCC 繁轉簡會把「活著、看著、睡著、著急」的「著」原樣留下，可是簡體的「著」只念 zhù（著作），
念 zhe／zháo／zhuó 的在簡體寫「着」。ZHU_WORDS（簡體）與 ZHU_WORDS_TW（繁體）是念 zhù、要保留「著」的詞；
fix_zhe() 把其餘的「著」改成「着」，模型才念得對、pypinyin 才猜得對。
"""
import re

DIG = "零一二三四五六七八九"


def int_zh(n):
    if n < 10:
        return DIG[n]
    if n < 100:
        t, o = divmod(n, 10)
        return ("" if t == 1 else DIG[t]) + "十" + (DIG[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return DIG[h] + "百" + ("" if r == 0 else ("零" + DIG[r] if r < 10 else ("一" + int_zh(r) if r < 20 else int_zh(r))))
    return "".join(DIG[int(c)] for c in str(n))      # 年份等大數：逐字念


def int_zh_full(n):
    """1000～9999 的「千」讀法（1800→一千八百、1050→一千零五十）；int_zh 對四位數逐字念（1637→一六三七）。"""
    if not 1000 <= n < 10000:
        return int_zh(n)
    q, r = divmod(n, 1000)
    s = DIG[q] + "千"
    if r == 0:
        return s
    if r < 100:
        return s + "零" + ("一" + int_zh(r) if 10 <= r < 20 else int_zh(r))
    return s + int_zh(r)


def t2s():
    """opencc 繁轉簡函式；沒裝或載不到設定回傳 None。"""
    try:
        import opencc
    except ImportError:
        return None
    for cfg in ("t2s", "t2s.json"):                   # opencc（官方）與 opencc-python-reimplemented 的設定名寫法不同
        try:
            return opencc.OpenCC(cfg).convert
        except Exception:  # noqa: BLE001
            pass
    return None


def make_t2s():
    """opencc 繁轉簡函式；沒有就丟錯（給一定要轉簡體才能送模型的路線用）。"""
    import opencc  # noqa: F401  沒裝時讓 ImportError 原樣丟出去
    fn = t2s()
    if fn is None:
        raise RuntimeError("opencc 無法載入 t2s 設定")
    return fn


ZHU_WORDS = (
    "著作", "著名", "著称", "著述", "著录", "著者", "著书", "著有",
    "名著", "原著", "巨著", "专著", "论著", "编著", "合著", "译著",
    "遗著", "新著", "拙著", "大著", "土著", "显著", "卓著", "昭著",
    "彰著", "撰著",
)
ZHU_WORDS_TW = ("著稱", "著錄", "著書", "專著", "論著", "編著", "譯著", "遺著", "顯著")
ZHU_ALL = tuple(dict.fromkeys(ZHU_WORDS + ZHU_WORDS_TW))


def fix_zhe(s, zhu_words=ZHU_ALL):
    """「著」屬於 zhù 詞（著作、顯著…）的保留，其餘改「着」。
    zhu_words 預設簡繁都認（ZHU_ALL）；已經轉成簡體、要送模型的文字傳 ZHU_WORDS。"""
    if "著" not in s:
        return s
    keep = {i for w in zhu_words for m in re.finditer(w, s) for i in range(m.start(), m.end())}
    return "".join("着" if c == "著" and i not in keep else c for i, c in enumerate(s))
