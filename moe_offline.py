# 副本：正本在 media-toolkit 的 lexicon/moe_offline.py，請改正本後執行 sync，不要在這裡改。
"""教育部國語辭典離線查詢。XLSX 轉檔與索引格式沿用 media-math-rap（MIT）。"""
import argparse
import re
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path

MOE_DIR = Path.home() / ".math-rap-video" / "moe"
INDEX = MOE_DIR.parent / "moe_index.sqlite"
EDITIONS = ("concised", "revised")
_online = ContextVar("moe_online", default=False)
_db = None
_editions = None


@contextmanager
def online_only(enabled=True):
    token = _online.set(enabled)
    try:
        yield
    finally:
        _online.reset(token)


def close_index():
    global _db, _editions
    if _db is not None:
        _db.close()
    _db = _editions = None


ZHUYIN_SYL = re.compile(r"˙?[ㄅ-ㄯ]+[ˊˇˋ]?")
_XNS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _xlsx_rows(fobj):
    """只用標準函式庫讀 xlsx 第一張工作表：逐列回傳 {欄字母: 字串}（不裝 openpyxl）。"""
    import xml.etree.ElementTree as ET
    import zipfile
    with zipfile.ZipFile(fobj) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            for _, el in ET.iterparse(z.open("xl/sharedStrings.xml")):
                if el.tag == _XNS + "si":
                    ss.append("".join(t.text or "" for t in el.iter(_XNS + "t")))
                    el.clear()
        for _, el in ET.iterparse(z.open("xl/worksheets/sheet1.xml")):
            if el.tag != _XNS + "row":
                continue
            d = {}
            for c in el.findall(_XNS + "c"):
                v, t = c.find(_XNS + "v"), c.get("t")
                if t == "s":
                    val = ss[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(_XNS + "t"))
                else:
                    val = v.text if v is not None else ""
                d[re.match(r"[A-Z]+", c.get("r")).group()] = val or ""
            el.clear()
            yield d


def _find_source(src, site):
    """src 裡最新的 dict_<site>_*.xlsx（或原封不動的 .zip）；沒有回傳 None。"""
    pat = {"concised": "dict_concised_2014_", "revised": "dict_revised_2015_"}[site]
    cands = [p for p in Path(src).glob(pat + "*") if p.suffix.lower() in (".xlsx", ".zip") and "說明" not in p.name]
    return max(cands, key=lambda p: (p.stem, p.suffix.lower() == ".xlsx"), default=None)


def _open_xlsx(path):
    import io
    import zipfile
    if path.suffix.lower() == ".xlsx":
        return open(path, "rb")
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx") and "說明" not in n)
        return io.BytesIO(z.read(name))


def dict_entries(fobj):
    """離線資料的一列 → [詞條, [每字注音], 多音排序]（只轉格式，不改內容）。
    變體類型「又音」：主音一條、又音另一條標（又音）（沒有變體注音的那列本身就是又音）；
    語音／讀音／變（變調）／或讀：只取主音（跟網路版查詢頁的取法一樣）。"""
    rows = _xlsx_rows(fobj)
    head = {v.split()[0]: k for k, v in next(rows).items() if v.strip()}
    W, Z, T, V, O = head["字詞名"], head["注音一式"], head["變體類型"], head["變體注音"], head["多音排序"]
    for r in rows:
        w = r.get(W, "").strip()
        main = ZHUYIN_SYL.findall(r.get(Z, ""))
        if not w or not main:
            continue
        kind, var = r.get(T, "").strip(), ZHUYIN_SYL.findall(r.get(V, ""))
        o = int(r.get(O, "0").strip() or 0)        # 多音排序：同一個字的第幾個音（網站也照這個排）
        if kind == "又音":
            if var:
                yield [w, main, o]
                yield [w + "（又音）", var, o]
            else:
                yield [w + "（又音）", main, o]
        else:
            yield [w, main, o]


def build_index(src=None, dest=None):
    """將教育部簡編本、修訂本原檔轉為與 media-math-rap 相容的 SQLite 索引。"""
    src, dest = Path(src or MOE_DIR), Path(dest or INDEX)
    sources = {site: path for site in EDITIONS if (path := _find_source(src, site))}
    if not sources:
        raise SystemExit(f"{src} 找不到簡編本或修訂本的 ZIP／XLSX，請從教育部國語辭典公眾授權網下載")
    dest.parent.mkdir(parents=True, exist_ok=True)
    close_index()
    with tempfile.NamedTemporaryFile(prefix="moe-index-", suffix=".tmp", dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            db.execute("CREATE TABLE e (site TEXT, word TEXT, ent TEXT, syl TEXT, ord INTEGER)")
            db.execute("CREATE TABLE meta (site TEXT PRIMARY KEY, source TEXT, n INTEGER)")
            for site, path in sources.items():
                with _open_xlsx(path) as f:
                    rows = db.executemany(
                        "INSERT INTO e VALUES (?,?,?,?,?)",
                        ((site, ent.removesuffix("（又音）"), ent, " ".join(ph), order)
                         for ent, ph, order in dict_entries(f)),
                    )
                db.execute("INSERT INTO meta VALUES (?,?,?)", (site, path.name, rows.rowcount))
            db.execute("CREATE INDEX ix ON e (site, word)")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _available_editions():
    global _db, _editions
    if _editions is None:
        if not INDEX.exists() and any(_find_source(MOE_DIR, site) for site in EDITIONS):
            print("第一次使用教育部離線辭典，正在建立 SQLite 索引…", flush=True)
            try:
                build_index()
            except PermissionError:
                # Windows 上若另一個程序已建好並開啟索引，沿用其索引。
                if not INDEX.is_file():
                    raise
        if INDEX.is_file():
            with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as db:
                _editions = {site for site, in db.execute("SELECT site FROM meta")}
        else:
            _editions = set()
    return _editions


def lookup(word, site="revised"):
    """回傳詞條和注音。空清單代表無此詞，None 代表該版無法離線查詢。"""
    global _db
    if _online.get() or site not in _available_editions():
        return None
    if _db is None:
        _db = sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)
    return [[entry, syllables.split()] for entry, syllables in _db.execute(
        "SELECT ent, syl FROM e WHERE site=? AND word=? ORDER BY ord, rowid", (site, word)
    )]


def lookup_word(word, site="revised"):
    """查詞時補用辭典常見的異體字標準寫法，例如「窗台」查「窗臺」。"""
    entries = lookup(word, site)
    if entries is None or "台" not in word or (entries and len(word) > 1):
        return entries
    standard = word.replace("台", "臺")
    alternate = lookup(standard, site) or []
    return entries + [
        [word + ("（又音）" if entry.endswith("（又音）") else ""), sounds]
        for entry, sounds in alternate if entry.removesuffix("（又音）") == standard
    ]


def char_readings(char):
    """使用簡編本的單字音，缺詞時用修訂本補；只查本機。"""
    for site in EDITIONS:
        entries = lookup_word(char, site) or []
        readings = list(dict.fromkeys(
            sounds[0] for entry, sounds in entries if entry.removesuffix("（又音）") == char and sounds
        ))
        if readings:
            return readings
    return []


def word_readings(text, i):
    """找含該字的 2–4 字詞，回傳最長且有主音的候選詞與該字注音。"""
    for length in (4, 3, 2):
        hits = []
        for start in range(max(0, i - length + 1), min(i + 1, len(text) - length + 1)):
            word = text[start:start + length]
            entries = (lookup_word(word, "concised") or []) + (lookup_word(word) or [])
            hits.extend((word, sounds[i - start]) for entry, sounds in entries
                        if entry == word and len(sounds) == length)
        if hits:
            return list(dict.fromkeys(hits))
    return []


def add_lookup_flags(parser):
    parser.add_argument("--online", action="store_true", help="略過本機索引，查網站或其快取（供比對）")
    parser.add_argument("--build-index", nargs="?", const=str(MOE_DIR), metavar="資料夾",
                        help="重建共用教育部離線辭典索引（預設 ~/.math-rap-video/moe/）")


def main():
    parser = argparse.ArgumentParser(description="教育部離線辭典索引")
    parser.add_argument("--build-index", nargs="?", const=str(MOE_DIR), required=True, metavar="資料夾")
    args = parser.parse_args()
    print(f"索引寫好：{build_index(args.build_index)}")


if __name__ == "__main__":
    main()
