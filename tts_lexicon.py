# 副本：正本在 media-toolkit 的 lexicon/tts_lexicon.py，請改正本後執行 sync，不要在這裡改。
"""讀音替換表（tts-lexicon.md）：送進 TTS 或歌曲模型前，把念錯／唱錯的詞換成念得對的寫法；字幕、劇本、畫面上的字照原文。

正本在 media-toolkit 的 lexicon/（本檔與 tts-lexicon.md），用 sync/sync.py 單向同步到各專案；各份副本內容相同，
所以**不再合併其他 repo 的表**，只讀本專案自己那份＋作品資料夾的局部表。改表或改程式一律改正本。

找表的順序（遠的在前，近的覆蓋遠的；同一個原文以近的為準）：
  1. 本專案的表：設了環境變數 TTS_LEXICON 就用它指的檔；否則從本檔所在資料夾往上找第一個 tts-lexicon.md
     （找到含 .git 的資料夾為止，例如 tools/mv/ → repo 根目錄；裝成全域技能時就是技能資料夾裡那份）
  2. 從起點（作品或片子資料夾，例如 output/<作品名>/work/）往上每一層的 tts-lexicon.md（放在作品資料夾只對該作品生效）

用法：
  python tts_lexicon.py "要念的句子"
  python tts_lexicon.py <起點資料夾> "要念的句子"
  python tts_lexicon.py -                       從標準輸入讀句子
  python tts_lexicon.py --where [起點資料夾]     列出會讀哪幾份表
  python tts_lexicon.py ... --json               輸出純 ASCII 的 JSON（給 PowerShell 等讀，避開主控台編碼）
  python tts_lexicon.py --selftest

給程式用：
  load_lexicon(start=None, quiet=False, *, strict=True, with_files=False) → {原文: 改寫}（with_files=True 時回傳 (表, 檔案清單)）
  lexicon_files(start=None) → 會讀的表（遠的在前）
  speakable(text, table=None) → 套用後的文字（table 省略時讀本專案的表，結果會快取）
  apply_lexicon(text, table) → (套用後的文字, 實際套用的 [(原文, 改寫)], 替換範圍 [(起, 迄)])
  load(skill_dir=None, home=None) → (最近那份的路徑或 None, 表, 讀到的檔案)：容錯版，任何錯誤都不丟例外（speak 技能用）
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

NAME = "tts-lexicon.md"
HEAD = ("原文", "改寫")
HERE = Path(__file__).resolve().parent
SIBLINGS = ()   # 舊版會合併其他 repo 的表；改由 media-toolkit 單向同步後各份相同，不再合併（保留名稱給舊程式）


def _warn(msg):
    print(f"[lexicon] {msg}", file=sys.stderr, flush=True)


def default_table(script_dir=None):
    """本專案那份表的預設位置：從 script_dir（預設本檔所在資料夾）往上找第一個 tts-lexicon.md，到含 .git 的資料夾為止。"""
    d = Path(script_dir).resolve() if script_dir else HERE
    for p in (d, *d.parents):
        if (p / NAME).is_file():
            return p / NAME
        if (p / ".git").exists():
            break
    return None


def own_table(script_dir=None, repo_root=None):
    """回傳 (本專案的表, 是否來自 TTS_LEXICON)；repo_root 指定時直接用 repo_root/tts-lexicon.md（測試用）。"""
    env = os.environ.get("TTS_LEXICON")
    if env:
        return Path(env).expanduser(), True
    if repo_root:
        return Path(repo_root) / NAME, False
    return default_table(script_dir), False


def lexicon_files(start=None, *, repo_root=None, script_dir=None):
    """回傳要讀的表（存在的），遠的在前、近的在後。"""
    own, from_env = own_table(script_dir, repo_root)
    default = default_table(script_dir) if not repo_root else Path(repo_root) / NAME
    files = [own]
    if start:
        s = Path(start).resolve()
        s = s.parent if s.is_file() else s
        ancestors = [d / NAME for d in (s, *s.parents)]
        if from_env and default:                       # 用 TTS_LEXICON 取代本專案的表時，往上找也不要再把它讀回來
            ancestors = [f for f in ancestors if f.resolve() != default.resolve()]
        files += reversed(ancestors)
    seen, out = set(), []
    for f in files:
        if f and f.is_file():
            rf = f.resolve()
            if rf not in seen:
                seen.add(rf)
                out.append(f)
    return out


def cells(line):
    s = line.strip()[1:]                                 # 去掉開頭的 |
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    out = []
    for c in re.split(r"(?<!\\)\|", s):
        c = c.strip().replace("\\|", "|")
        if len(c) >= 2 and c[0] == c[-1] == "`":         # `GPT four` 這種用反引號標出空白的寫法
            c = c[1:-1]
        out.append(c)
    return out


def parse(path, strict=True):
    """只讀表頭是「原文｜改寫」的 Markdown 表格；其他段落、表格都當說明。
    格式不對的列：strict 時中止（SystemExit），否則警告後跳過。"""
    table, inside = {}, False
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.lstrip().startswith("|"):
            inside = False
            continue
        c = cells(line)
        if tuple(c[:2]) == HEAD:
            inside = True
            continue
        if not inside or all(re.fullmatch(r":?-+:?", x) for x in c if x):
            continue
        if len(c) < 2 or not c[0] or not c[1]:
            msg = f"{path}:{n} 格式不對（| 原文 | 改寫 | 說明 |，原文、改寫都不能空）：{line}"
            if strict:
                raise SystemExit(msg)
            _warn(msg + "，跳過")
            continue
        table[c[0]] = c[1]
    return table


def load_lexicon(start=None, quiet=False, *, strict=True, with_files=False, repo_root=None, script_dir=None):
    """載入並合併讀音替換表（近的覆蓋遠的）。訊息印在 stderr。"""
    table = {}
    files = lexicon_files(start, repo_root=repo_root, script_dir=script_dir)
    used = []
    for f in files:
        if strict:
            table.update(parse(f, strict=True))
            used.append(f)
            continue
        try:
            table.update(parse(f, strict=False))
            used.append(f)
        except Exception as e:  # noqa: BLE001 —— 容錯模式：一份壞掉不影響其他份
            _warn(f"讀表失敗，跳過 {f}：{e}")
    if not quiet:
        _warn(f"讀音替換表 {len(table)} 條：" + "、".join(str(f) for f in used) if used
              else f"找不到 {NAME}（可設環境變數 TTS_LEXICON），不做替換")
    return (table, used) if with_files else table


def apply_lexicon(text, table):
    """長的原文先比對，一次掃完：回傳 (替換後文字, 實際套用條目 [(原文, 改寫)], 替換範圍 [(start, end)])。"""
    if not table:
        return text, [], []
    pat = re.compile("|".join(re.escape(k) for k in sorted(table, key=len, reverse=True)))
    out, hits, seen_hits, spans, last, pos = [], [], set(), [], 0, 0
    for m in pat.finditer(text):
        if m.start() > last:
            seg = text[last:m.start()]
            out.append(seg)
            pos += len(seg)
        orig = m.group(0)
        rep = table[orig]
        out.append(rep)
        spans.append((pos, pos + len(rep)))
        pos += len(rep)
        last = m.end()
        if orig not in seen_hits:
            seen_hits.add(orig)
            hits.append((orig, rep))
    if last < len(text):
        out.append(text[last:])
    return "".join(out), hits, spans


def speakable(text, table=None):
    """長的原文先比對，一次掃完：換過的結果不會再被其他條目換。table 省略時讀本專案的表（容錯、快取）。"""
    if table is None:
        table = load()[1]
    return apply_lexicon(text, table)[0]


# ── 容錯版（speak 技能：語音回覆不能因為表壞掉而失敗） ──────────────────────────
_cache = None


def find_all(skill_dir=None, home=None):  # noqa: ARG001 —— home 保留給舊呼叫
    """存在的表（字串路徑），遠的在前。"""
    try:
        return [str(f) for f in lexicon_files(script_dir=skill_dir)]
    except Exception as e:  # noqa: BLE001
        _warn(f"找表失敗，不做替換：{e}")
        return []


def find(skill_dir=None, home=None):
    files = find_all(skill_dir, home)
    return files[-1] if files else None


def load(skill_dir=None, home=None):
    """回傳 (最近那份表的路徑或 None, 表, 實際讀到的表清單)；同一個行程只讀一次，任何錯誤都不丟例外。"""
    global _cache
    if _cache is None:
        table, used = {}, []
        for p in find_all(skill_dir, home):
            try:
                table.update(parse(p, strict=False))
                used.append(p)
            except Exception as e:  # noqa: BLE001
                _warn(f"讀表失敗，跳過 {p}：{e}")
        _cache = (used[-1] if used else None, table, used)
    return _cache


# ── 自我測試與命令列 ───────────────────────────────────────────────────────
def _selftest():
    sample = r"""# 測試表

| 欄位 | 說明 |
|---|---|
| 奇數 | 說明表不該被讀取 |

## 替換表

| 原文 | 改寫 | 說明 |
|:---|---:|---|
| 奇數 | 基數 | 奇讀 jī |
| 十一少一 | 十一少了一 | 少讀 shǎo |
| 少一 | 少壹 | 較短，不應搶先取代 |
| GPT-4 | `GPT four` | 反引號空白 |
| A\|B | A or B | 跳脫直線 |
| 基數 | 不該再換 | 單次掃描不重複換 |
"""
    old_env = os.environ.pop("TTS_LEXICON", None)
    try:
        with tempfile.TemporaryDirectory(prefix="tts_lex_test_") as td:
            repo = Path(td) / "repo"
            (repo / ".git").mkdir(parents=True)
            (repo / NAME).write_text(sample, encoding="utf-8")
            tools = repo / "tools" / "mv"
            tools.mkdir(parents=True)
            work = repo / "output" / "作品" / "work"
            work.mkdir(parents=True)
            (work.parent / NAME).write_text("| 原文 | 改寫 | 說明 |\n|---|---|---|\n| 奇數 | 作品版 | 局部 |\n", encoding="utf-8")

            assert default_table(tools) == repo / NAME
            files = lexicon_files(work, script_dir=tools)
            assert files == [repo / NAME, work.parent / NAME], files
            tbl = load_lexicon(work, quiet=True, script_dir=tools)
            assert tbl["奇數"] == "作品版" and tbl["GPT-4"] == "GPT four" and tbl["A|B"] == "A or B"
            tbl = load_lexicon(quiet=True, script_dir=tools)
            txt, hits, spans = apply_lexicon("奇數與十一少一，GPT-4 算 A|B", tbl)
            assert txt == "基數與十一少了一，GPT four 算 A or B", txt
            assert [k for k, _ in hits] == ["奇數", "十一少一", "GPT-4", "A|B"], hits
            assert all(txt[a:b] == tbl[k] for (a, b), (k, _) in zip(spans, hits))

            env_p = Path(td) / "env.md"
            env_p.write_text("| 原文 | 改寫 | 說明 |\n|---|---|---|\n| 奇數 | 環境版 | env |\n", encoding="utf-8")
            os.environ["TTS_LEXICON"] = str(env_p)
            assert lexicon_files(repo / "output", script_dir=tools) == [env_p], "TTS_LEXICON 取代本專案的表"
    finally:
        if old_env is None:
            os.environ.pop("TTS_LEXICON", None)
        else:
            os.environ["TTS_LEXICON"] = old_env
    print("tts_lexicon.py selftest OK")


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    if not argv:
        print(__doc__)
        return 0
    if argv[0] == "--selftest":
        _selftest()
        return 0
    if argv[0] == "--where":
        start = argv[1] if len(argv) > 1 else None
        table, used = load_lexicon(start, quiet=True, strict=False, with_files=True)
        used = [str(f) for f in used]
        if as_json:
            print(json.dumps({"path": used[-1] if used else None, "paths": used, "count": len(table)}))
        else:
            print("、".join(used) + f"（共 {len(table)} 條）" if used else "none")
        return 0
    start, text = (argv[0], argv[1]) if len(argv) > 1 else (None, argv[0])
    if text == "-":
        text = sys.stdin.buffer.read().decode("utf-8")
    table = load_lexicon(start, quiet=as_json, strict=False)
    out = speakable(text, table)
    print(json.dumps(out) if as_json else out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
