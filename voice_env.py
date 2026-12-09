# 副本：正本在 media-toolkit 的 env/voice_env.py，請改正本後執行 sync，不要在這裡改。
"""共用語音環境（Voice venv）：找、檢查、建立。

需要 torch 的工具（聽寫、對齊、分人聲、VoxCPM2 配音）每台電腦共用一份環境，放在 %AI_ROOT%\\Voice\\venv
（AI_ROOT 沒設時 Windows 是 C:\\AI，其他系統是 ~/AI），模型放旁邊的 %AI_ROOT%\\Voice\\models。
套件清單只有一份：本檔旁邊的 requirements_voice_venv.txt（media-short-film 的副本在 setup/env/）。
任何專案發現沒有環境，建出來的都是這同一份完整環境，不會有半套。

找 Python 的順序（ensure）：
  1. 環境變數 PY_VOICE 指的 python
  2. %AI_ROOT%\\Voice\\venv
  3. 目前的 Python 剛好已有需要的套件
  4. 都沒有 → 自己建在 %AI_ROOT%\\Voice\\venv（只在 Windows x64＋NVIDIA 顯示卡自動建；要 uv）
     Windows on ARM、macOS、沒有 NVIDIA 的電腦不自動建：清單是照 x64＋CUDA 鎖的，照印出的說明手動處理

用法：
  python voice_env.py --print [--modules torch,transformers]   印出可用的 python（最後一行），沒有就建
  python voice_env.py --check                                   只看現況，不建
  python voice_env.py --build                                   建立（已存在就只驗證、補記號檔）
程式裡：
  from voice_env import ensure, reexec
  py = ensure(["torch", "transformers"])    # 回傳 python 路徑（Path），找不到又建不了就結束並說明原因
  reexec(["torch", "transformers"])         # 放在 main() 最前面：目前的 Python 缺套件就換環境重跑自己

環境變數：
  AI_ROOT               環境與模型的根目錄
  PY_VOICE              直接指定語音環境的 python
  VOICE_ENV_NO_BUILD=1  不自動建（找不到就報錯）

建好後在 venv 裡寫 voice-env.json（清單雜湊、日期、torch 版本）；清單更新後 ensure 會提醒環境較舊。
本檔只用標準函式庫（Python 3.9+）。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REQ_NAME = "requirements_voice_venv.txt"
STAMP_NAME = "voice-env.json"
PYTHON_VERSION = "3.12"     # 清單是照 3.12 鎖的
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
_GUARD = "VOICE_ENV_REEXEC"
ARM_DOC = "media-short-film 的 docs/hardware_rtxspark.md〈第一次上機〉第 7 步"

# 建好後實際跑一次：只 import 不夠（cuDNN 的子程式庫用到卷積才載入）
VERIFY = r"""
import torch, torchaudio, transformers, soundfile, librosa, numpy, scipy.signal
import voxcpm, faster_whisper, audio_separator, stable_whisper, edge_tts, pypinyin, opencc
assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
a = torch.randn(256, 256, device='cuda')
(a @ a).sum().item()
torch.nn.Conv1d(1, 4, 3).cuda()(torch.randn(1, 1, 64, device='cuda')).sum().item()
print(torch.__version__)
"""


class BuildError(RuntimeError):
    pass


# ---------- 路徑 ----------

def ai_root() -> Path:
    env = os.environ.get("AI_ROOT")
    if env:
        return Path(env)
    return Path(r"C:\AI") if os.name == "nt" else Path.home() / "AI"


def venv_dir() -> Path:
    return ai_root() / "Voice" / "venv"


def models_dir() -> Path:
    return ai_root() / "Voice" / "models"


def _bin(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def shared_python() -> Path:
    """%AI_ROOT%/Voice/venv 的 python（不保證存在）。"""
    return _bin(venv_dir())


def voice_python() -> Path:
    """PY_VOICE，沒設就是共用環境的 python（不保證存在）。"""
    p = os.environ.get("PY_VOICE")
    return Path(p) if p else shared_python()


def requirements_file() -> Path | None:
    """套件清單：本檔旁邊，或所在專案的 setup/env/（media-short-film 的放法）。"""
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        for cand in (d / REQ_NAME, d / "setup" / "env" / REQ_NAME):
            if cand.is_file():
                return cand
        if (d / ".git").exists():
            break
    return None


def req_hash(path: Path | None = None) -> str | None:
    path = path or requirements_file()
    if not path:
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---------- 檢查 ----------

def has(py, modules) -> bool:
    """這個 python 是不是都有這些模組（import 名）。"""
    if not modules:
        return Path(py).is_file()
    code = "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in sys.argv[1:]) else 1)"
    try:
        return subprocess.run([str(py), "-c", code, *modules], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _has_here(modules) -> bool:
    import importlib.util
    try:
        return all(importlib.util.find_spec(m) for m in modules)
    except (ImportError, ValueError):
        return False


def stamp_path(py) -> Path:
    return Path(py).resolve().parent.parent / STAMP_NAME


def read_stamp(py) -> dict | None:
    try:
        return json.loads(stamp_path(py).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def status(py) -> str:
    """current：照目前的清單建的；outdated：清單改過了；unknown：沒有記號檔（手動裝的）。"""
    st = read_stamp(py)
    if not st:
        return "unknown"
    h = req_hash()
    return "current" if h and st.get("requirements_sha256") == h else "outdated"


def is_windows_arm() -> bool:
    # 不能只看 platform.machine()：x64 的 Python 在 ARM 上模擬執行時，各種回報不一致
    vals = [os.environ.get("PROCESSOR_ARCHITECTURE", ""), os.environ.get("PROCESSOR_ARCHITEW6432", ""), platform.machine()]
    return os.name == "nt" and any(v.upper() in ("ARM64", "AARCH64") for v in vals)


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.is_file() else None
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def can_build() -> tuple[bool, str]:
    """(能不能自動建, 不能的原因)。"""
    if os.environ.get("VOICE_ENV_NO_BUILD"):
        return False, "設了 VOICE_ENV_NO_BUILD，不自動建"
    if os.name != "nt":
        return False, "套件清單是照 Windows x64＋CUDA 鎖的，這個系統不自動建；請自己裝一個有需要套件的 Python，用 PY_VOICE 指過去"
    if is_windows_arm():
        return False, f"Windows on ARM 要用 NVIDIA 的預覽版 PyTorch 與多項手動修正，不自動建；照 {ARM_DOC} 安裝"
    if not has_nvidia():
        return False, "找不到 NVIDIA 顯示卡（nvidia-smi），清單裡的 PyTorch 是 CUDA 版，不自動建；請自己裝一個有需要套件的 Python，用 PY_VOICE 指過去"
    if not shutil.which("uv"):
        return False, "找不到 uv（先安裝：https://docs.astral.sh/uv/ ，或 python -m pip install uv）"
    if not requirements_file():
        return False, f"找不到套件清單 {REQ_NAME}（應該在 voice_env.py 旁邊）"
    return True, ""


# ---------- 建立 ----------

def _run(cmd, **kw):
    print("  > " + " ".join(str(c) for c in cmd), file=sys.stderr, flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def verify(py) -> str:
    """實際跑一次 torch＋CUDA＋cuDNN 與主要套件，回傳 torch 版本；失敗丟 BuildError。"""
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([str(py), "-W", "ignore", "-c", VERIFY], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["（沒有輸出）"]
        raise BuildError(f"驗證失敗：{tail[0]}")
    return r.stdout.strip().splitlines()[-1]


def write_stamp(py, torch_version: str) -> None:
    data = {
        "requirements_sha256": req_hash(),
        "built": datetime.date.today().isoformat(),
        "python": PYTHON_VERSION,
        "platform": platform.platform(),
        "torch": torch_version,
        "builder": "media-toolkit env/voice_env.py",
    }
    stamp_path(py).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def build() -> Path:
    """在 %AI_ROOT%/Voice/venv 建完整環境並驗證。已存在且能跑就只驗證、補記號檔。失敗丟 BuildError。"""
    ok, why = can_build()
    if not ok:
        raise BuildError(why)
    venv, py, req = venv_dir(), shared_python(), requirements_file()
    created = False
    if py.is_file():
        print(f"語音環境已存在：{venv}，只做驗證。", file=sys.stderr)
    else:
        if venv.exists() and any(venv.iterdir()):
            raise BuildError(f"{venv} 已有內容但沒有可用的 python；確認後手動移除這個資料夾再重跑")
        print(f"建立語音環境：{venv}\n  約 146 個套件，下載約 5 GB、裝好約 8 GB；第一次幾分鐘到幾十分鐘（看網路）。", file=sys.stderr, flush=True)
        venv.parent.mkdir(parents=True, exist_ok=True)
        created = True
        env = dict(os.environ, UV_HTTP_TIMEOUT="600")
        try:
            if _run(["uv", "venv", "--python", PYTHON_VERSION, venv], env=env).returncode != 0:
                raise BuildError("uv venv 失敗")
            # 清單是 pip freeze 的完整結果：照清單裝、不重新解依賴（voxcpm 的依賴會跟鎖定的 fsspec 衝突）
            cmd = ["uv", "pip", "install", "--python", py, "--no-deps", "-r", req,
                   "--extra-index-url", TORCH_INDEX, "--index-strategy", "unsafe-best-match"]
            if _run(cmd, env=env).returncode != 0:
                raise BuildError("套件安裝失敗（uv pip install）")
        except BaseException:
            shutil.rmtree(venv, ignore_errors=True)    # 不留半套環境讓別的專案誤用
            raise
    try:
        tv = verify(py)
    except BuildError:
        if created:
            shutil.rmtree(venv, ignore_errors=True)
        raise
    write_stamp(py, tv)
    print(f"語音環境可用（torch {tv}）：{py}", file=sys.stderr)
    return py


# ---------- 給工具用 ----------

def find(modules=()) -> Path | None:
    """PY_VOICE → 共用環境，回傳第一個存在而且有這些模組的 python；不看目前的 Python、不建。"""
    seen = []
    for py in (voice_python(), shared_python()):
        if py in seen:
            continue
        seen.append(py)
        if py.is_file() and has(py, modules):
            return py
    return None


def ensure(modules=(), build_ok=True) -> Path:
    """回傳有這些模組的 python。順序：PY_VOICE → 共用環境 → 目前的 Python → 自己建。都不行就結束並說明。"""
    modules = list(modules)
    py = find(modules)
    if py:
        if status(py) == "outdated":
            print(f"提醒：{py} 是照舊的套件清單建的（清單已更新）；要更新就照 media-short-film 的 AGENT_SETUP.md §2b 重裝。", file=sys.stderr)
        return py
    if modules and _has_here(modules):
        return Path(sys.executable)
    shared = shared_python()
    if shared.is_file():
        raise SystemExit(f"語音環境 {shared} 缺少套件（需要 {'、'.join(modules)}）。"
                         f"這份環境不是照清單建的就不會自動補裝；補裝後再跑，或用 PY_VOICE 指到另一個有這些套件的 python。")
    if not build_ok:
        raise SystemExit(f"找不到語音環境（{shared}）。執行 python {Path(__file__).name} --build 建立，或設 PY_VOICE。")
    try:
        return build()
    except BuildError as e:
        raise SystemExit(f"找不到語音環境（{shared}），也無法自動建立：{e}")


def reexec(modules) -> None:
    """放在 main() 最前面：目前的 Python 缺這些模組就換到語音環境重跑自己，不會回來。"""
    modules = list(modules)
    if _has_here(modules) or os.environ.get(_GUARD):
        return
    py = ensure(modules)
    if Path(py).resolve() == Path(sys.executable).resolve():
        return
    print(f"目前的 Python 缺 {'、'.join(modules)}，改用語音環境（{py}）執行\n", file=sys.stderr, flush=True)
    env = dict(os.environ, **{_GUARD: "1", "PYTHONUTF8": "1"})
    sys.exit(subprocess.run([str(py), *sys.argv], env=env).returncode)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="共用語音環境：找、檢查、建立")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--print", action="store_true", dest="show", help="印出可用的 python（最後一行）；沒有就建")
    g.add_argument("--check", action="store_true", help="只看現況，不建")
    g.add_argument("--build", action="store_true", help="建立；已存在就只驗證、補記號檔")
    ap.add_argument("--modules", default="torch", help="需要的模組（import 名，逗號分隔；預設 torch）")
    a = ap.parse_args(argv)
    modules = [m for m in a.modules.split(",") if m]

    if a.check:
        py = voice_python()
        print(f"AI_ROOT   ：{ai_root()}")
        print(f"python    ：{py}（{'存在' if py.is_file() else '不存在'}）")
        print(f"套件清單  ：{requirements_file() or '找不到'}")
        if py.is_file():
            st = read_stamp(py)
            label = {"current": "與清單相符", "outdated": "清單已更新，環境較舊", "unknown": "沒有記號檔（手動安裝）"}[status(py)]
            print(f"記號檔    ：{label}" + (f"，{st.get('built')} 建立，torch {st.get('torch')}" if st else ""))
            print(f"模組      ：{'、'.join(modules)} {'都有' if has(py, modules) else '有缺'}")
            return 0 if has(py, modules) else 1
        ok, why = can_build()
        print(f"自動建立  ：{'可以（python voice_env.py --build）' if ok else '不行：' + why}")
        return 1
    if a.build:
        try:
            print(build())
        except BuildError as e:
            print(f"無法建立：{e}", file=sys.stderr)
            return 1
        return 0
    print(ensure(modules))
    return 0


if __name__ == "__main__":
    sys.exit(main())
