# 副本：正本在 media-toolkit 的 sync/shared_check.py，請改正本後執行 sync，不要在這裡改。
"""檢查本專案的共用工具副本有沒有被就地修改（不需要 media-toolkit 也能跑）。

用法（在專案根目錄）：python shared_check.py
比對每份副本與 shared-tools.lock.json 記錄的雜湊；不一致代表有人在這裡改了副本，
請把改動回寫到 media-toolkit 的正本，再執行 media-toolkit 的 sync/sync.py。
是否落後正本要在 media-toolkit 跑 `python sync/sync.py --check` 才看得到。
"""
import hashlib
import json
import sys
from pathlib import Path

LOCK_NAME = "shared-tools.lock.json"


def norm_hash(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parent
    lock_path = root / LOCK_NAME
    if not lock_path.exists():
        print(f"找不到 {LOCK_NAME}，本專案還沒有納管的共用工具。")
        return 0
    files = json.loads(lock_path.read_text(encoding="utf-8")).get("files", {})
    bad = []
    for dst, rec in sorted(files.items()):
        p = root / dst
        if not p.exists():
            bad.append(f"[不見了] {dst}")
        elif norm_hash(p.read_bytes()) != rec["sha256"]:
            bad.append(f"[被就地修改] {dst}（正本：media-toolkit/{rec['source']}）")
    for line in bad:
        print(line)
    print(f"共 {len(files)} 份副本，{len(bad)} 份有問題。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
