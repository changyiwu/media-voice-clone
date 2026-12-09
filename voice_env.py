# 副本：正本在 media-toolkit 的 env/voice_env.py，請改正本後執行 sync，不要在這裡改。
"""共用語音環境（Voice venv）：找、檢查、建立。

需要聽寫、對齊、分人聲、VoxCPM2 配音的工具，每台電腦共用一份 Python 環境，放在 %AI_ROOT%\\Voice\\venv
（AI_ROOT 沒設時 Windows 是 C:\\AI，其他系統是 ~/AI），模型放旁邊的 %AI_ROOT%\\Voice\\models。
套件清單在本檔旁邊，任何專案發現沒有環境，建出來的都是同一份，不會各建各的：
  完整版  requirements_voice_venv.txt   torch＋CUDA、transformers、VoxCPM2、faster-whisper、audio-separator 等約 146 個套件
                                        （Windows x64＋NVIDIA 顯示卡，Python 3.12；下載約 5 GB）
  輕量版  requirements_voice_lite.txt   只有 CPU 聽寫（faster-whisper）與讀音工具，給沒有 NVIDIA 顯示卡的電腦
                                        （Windows x64、macOS、Linux；約 300 MB）。配音、對齊、分人聲不能用

找 Python 的順序（ensure）：
  1. 環境變數 PY_VOICE 指的 python
  2. %AI_ROOT%\\Voice\\venv
  3. 目前的 Python 剛好已有需要的套件
  4. 都沒有 → 自己建在 %AI_ROOT%\\Voice\\venv（要 uv）：有 NVIDIA 顯示卡的 Windows x64 建完整版；
     其他電腦若工具只需要聽寫（profile="asr"）就建輕量版，否則說明這台缺什麼、該怎麼準備

用法：
  python voice_env.py --print [--modules torch,transformers]   印出可用的 python（最後一行），沒有就建
  python voice_env.py --print --profile asr                    只要能聽寫就好（沒有 NVIDIA 時會建輕量版）
  python voice_env.py --check                                   只看現況，不建
  python voice_env.py --build [--profile asr]                   建立（已存在就只驗證、補記號檔）；不加 --profile 只建完整版
程式裡：
  from voice_env import ensure, reexec
  py = ensure(["torch", "transformers"])    # 回傳 python 路徑（Path），找不到又建不了就結束並說明原因
  py = ensure(profile="asr")                # 能聽寫的 python（faster-whisper、openai-whisper 或 torch＋transformers 任一）
  reexec(["torch", "transformers"])         # 放在 main() 最前面：目前的 Python 缺套件就換環境重跑自己

環境變數：
  AI_ROOT               環境與模型的根目錄
  PY_VOICE              直接指定語音環境的 python（自己另外裝的環境用這個指過來）
  VOICE_ENV_NO_BUILD=1  不自動建（找不到就報錯）

建好後在 venv 裡寫 voice-env.json（版本、清單雜湊、日期）；清單更新後 ensure 會提醒環境較舊。
本檔只用標準函式庫（Python 3.9+），不依賴其他專案。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REQ_NAME = "requirements_voice_venv.txt"
LITE_REQ_NAME = "requirements_voice_lite.txt"
STAMP_NAME = "voice-env.json"
PYTHON_VERSION = "3.12"     # 兩份清單都照 3.12
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
_GUARD = "VOICE_ENV_REEXEC"

# 用途 → 幾組可互換的模組（任一組齊全就算可用）
PROFILES = {
    "asr": (("faster_whisper",), ("whisper",), ("torch", "transformers")),
}
# 輕量版裝得到的模組（import 名）：工具只需要這些時，沒有 NVIDIA 的電腦也能自動建
LITE_MODULES = frozenset({"faster_whisper", "ctranslate2", "opencc", "pypinyin", "soundfile", "numpy"})
PROFILE_LABEL = {"full": "完整版", "lite": "輕量版（只有 CPU 聽寫）"}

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
VERIFY_LITE = r"""
import faster_whisper, ctranslate2, opencc, pypinyin, soundfile, numpy
opencc.OpenCC('t2s').convert('測試')
# 真的解一個音檔：av 版本跟 faster-whisper 對不上時，要到讀音檔才會出錯
import os, tempfile, wave
from faster_whisper.audio import decode_audio
fd, p = tempfile.mkstemp(suffix='.wav'); os.close(fd)
with wave.open(p, 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\0\0' * 16000)
try:
    assert len(decode_audio(p)) == 16000
finally:
    os.remove(p)
print(faster_whisper.__version__)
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


def requirements_file(name: str = REQ_NAME) -> Path | None:
    """套件清單：本檔旁邊，或所在專案的 setup/env/。"""
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        for cand in (d / name, d / "setup" / "env" / name):
            if cand.is_file():
                return cand
        if (d / ".git").exists():
            break
    return None


def _req_name(profile: str) -> str:
    return LITE_REQ_NAME if profile == "lite" else REQ_NAME


def req_hash(path: Path | None = None, profile: str = "full") -> str | None:
    path = path or requirements_file(_req_name(profile))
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
    try:
        return all(importlib.util.find_spec(m) for m in modules)
    except (ImportError, ValueError):
        return False


def _alts(modules, profile) -> tuple:
    """需求 → 幾組可互換的模組。給 profile 用它的定義，否則就是 modules 這一組。"""
    if profile:
        if profile not in PROFILES:
            raise ValueError(f"沒有這個 profile：{profile}（有 {', '.join(PROFILES)}）")
        return PROFILES[profile]
    return (tuple(modules),)


def _describe(alts) -> str:
    return " 或 ".join("＋".join(a) for a in alts if a) or "（任何套件）"


def stamp_path(py) -> Path:
    return Path(py).resolve().parent.parent / STAMP_NAME


def read_stamp(py) -> dict | None:
    try:
        return json.loads(stamp_path(py).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def env_profile(py) -> str | None:
    """記號檔記的版本：full／lite；沒有記號檔（手動安裝）回 None。"""
    st = read_stamp(py)
    return (st.get("profile") or "full") if st else None


def status(py) -> str:
    """current：照目前的清單建的；outdated：清單改過了；unknown：沒有記號檔（手動裝的）。"""
    st = read_stamp(py)
    if not st:
        return "unknown"
    h = req_hash(profile=st.get("profile") or "full")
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


UV_HINT = "找不到 uv（先安裝：https://docs.astral.sh/uv/ ，或 python -m pip install uv）"


def _own_env_hint() -> str:
    return (f"要用這些工具，請自己建一個 Python 環境、裝好需要的套件（版本可參考 {REQ_NAME}），"
            "再把環境變數 PY_VOICE 設成它的 python")


def can_build() -> tuple[bool, str]:
    """(能不能自動建完整版, 不能的原因)。"""
    if os.environ.get("VOICE_ENV_NO_BUILD"):
        return False, "設了 VOICE_ENV_NO_BUILD，不自動建"
    if os.name != "nt":
        return False, f"完整版的套件清單是照 Windows x64＋NVIDIA（CUDA）鎖的，這個系統不自動建。{_own_env_hint()}"
    if is_windows_arm():
        return False, ("Windows on ARM 不自動建：清單裡的 CUDA 版 PyTorch、ctranslate2 等沒有對應的 ARM64 套件。"
                       "有 NVIDIA 顯示卡（例如 RTX Spark）時可以裝原生 ARM64＋CUDA 的環境：Python 3.13 ARM64，torch 與 torchaudio 用 NVIDIA 的 "
                       "Windows on ARM 版（https://github.com/NVIDIA/pytorch-windows-ci/releases ，兩個要同一批；"
                       "pypi.nvidia.com 上同樣的檔下載很慢），voxcpm 加 --no-deps 裝。"
                       + _own_env_hint())
    if not has_nvidia():
        return False, f"找不到 NVIDIA 顯示卡（nvidia-smi），完整版的 PyTorch 是 CUDA 版，不自動建。{_own_env_hint()}"
    if not shutil.which("uv"):
        return False, UV_HINT
    if not requirements_file():
        return False, f"找不到套件清單 {REQ_NAME}（應該在 voice_env.py 旁邊）"
    return True, ""


def can_build_lite() -> tuple[bool, str]:
    """(能不能自動建輕量版, 不能的原因)。"""
    if os.environ.get("VOICE_ENV_NO_BUILD"):
        return False, "設了 VOICE_ENV_NO_BUILD，不自動建"
    if is_windows_arm():
        return False, ("輕量版用的 faster-whisper（ctranslate2）沒有 Windows on ARM 的套件，不自動建。"
                       "可以自己裝一個 x64 的 Python（模擬執行，較慢）再 pip install faster-whisper，把 PY_VOICE 設成它的 python")
    if not shutil.which("uv"):
        return False, UV_HINT
    if not requirements_file(LITE_REQ_NAME):
        return False, f"找不到套件清單 {LITE_REQ_NAME}（應該在 voice_env.py 旁邊）"
    return True, ""


def lite_covers(alts) -> bool:
    """輕量版裝的套件夠不夠這個需求用。"""
    return any(a and set(a) <= LITE_MODULES for a in alts)


# ---------- 建立 ----------

def _run(cmd, **kw):
    print("  > " + " ".join(str(c) for c in cmd), file=sys.stderr, flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def verify(py, profile: str = "full") -> str:
    """實際跑一次主要套件（完整版含 CUDA＋cuDNN），回傳版本字串；失敗丟 BuildError。"""
    env = dict(os.environ, PYTHONUTF8="1")
    code = VERIFY_LITE if profile == "lite" else VERIFY
    r = subprocess.run([str(py), "-W", "ignore", "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["（沒有輸出）"]
        raise BuildError(f"驗證失敗：{tail[0]}")
    return r.stdout.strip().splitlines()[-1]


def write_stamp(py, version: str, profile: str = "full") -> None:
    data = {
        "profile": profile,
        "requirements_sha256": req_hash(profile=profile),
        "built": datetime.date.today().isoformat(),
        "python": PYTHON_VERSION,
        "platform": platform.platform(),
        ("faster_whisper" if profile == "lite" else "torch"): version,
        "builder": "voice_env.py",
    }
    stamp_path(py).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def build(profile: str = "full") -> Path:
    """在 %AI_ROOT%/Voice/venv 建環境並驗證（full 完整版／lite 輕量版）。
    已存在且能跑就只驗證、補記號檔，不重裝、不換版本。失敗丟 BuildError。"""
    if profile not in ("full", "lite"):
        raise ValueError(profile)
    venv, py = venv_dir(), shared_python()
    if py.is_file():
        have = env_profile(py)
        if have and have != profile:
            raise BuildError(f"{venv} 已經是{PROFILE_LABEL[have]}；要換成{PROFILE_LABEL[profile]}，先確認沒有工具在用，移除這個資料夾再重跑")
        print(f"語音環境已存在：{venv}，只做驗證。", file=sys.stderr)
        ver = verify(py, have or profile)
        write_stamp(py, ver, have or profile)
        print(f"語音環境可用：{py}", file=sys.stderr)
        return py

    ok, why = can_build_lite() if profile == "lite" else can_build()
    if not ok:
        raise BuildError(why)
    if venv.exists() and any(venv.iterdir()):
        raise BuildError(f"{venv} 已有內容但沒有可用的 python；確認後手動移除這個資料夾再重跑")
    req = requirements_file(_req_name(profile))
    size = ("只裝 CPU 聽寫與讀音工具，約 300 MB。" if profile == "lite"
            else "約 146 個套件，下載約 5 GB、裝好約 7 GB；第一次幾分鐘到幾十分鐘（看網路）。")
    print(f"建立語音環境（{PROFILE_LABEL[profile]}）：{venv}\n  {size}", file=sys.stderr, flush=True)
    venv.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UV_HTTP_TIMEOUT="600")
    try:
        if _run(["uv", "venv", "--python", PYTHON_VERSION, venv], env=env).returncode != 0:
            raise BuildError("uv venv 失敗")
        if profile == "lite":
            cmd = ["uv", "pip", "install", "--python", py, "-r", req]
        else:
            # 完整版清單是 pip freeze 的完整結果：照清單裝、不重新解依賴（voxcpm 的依賴會跟鎖定的 fsspec 衝突）
            cmd = ["uv", "pip", "install", "--python", py, "--no-deps", "-r", req,
                   "--extra-index-url", TORCH_INDEX, "--index-strategy", "unsafe-best-match"]
        if _run(cmd, env=env).returncode != 0:
            raise BuildError("套件安裝失敗（uv pip install）")
        ver = verify(py, profile)
    except BaseException:
        shutil.rmtree(venv, ignore_errors=True)    # 不留半套環境讓別的專案誤用
        raise
    write_stamp(py, ver, profile)
    print(f"語音環境可用（{PROFILE_LABEL[profile]}）：{py}", file=sys.stderr)
    return py


def build_for(modules=(), profile=None) -> Path:
    """照這台電腦與需求挑版本來建：能建完整版就建完整版；不能而輕量版夠用就建輕量版。失敗丟 BuildError。"""
    alts = _alts(modules, profile)
    ok, why = can_build()
    if ok:
        return build("full")
    if not lite_covers(alts):
        raise BuildError(why)
    ok2, why2 = can_build_lite()
    if not ok2:
        raise BuildError(f"{why}\n輕量版（只有 CPU 聽寫）也建不了：{why2}")
    return build("lite")


# ---------- 給工具用 ----------

def find(modules=(), profile=None) -> Path | None:
    """PY_VOICE → 共用環境，回傳第一個存在而且符合需求的 python；不看目前的 Python、不建。"""
    alts = _alts(modules, profile)
    seen = []
    for py in (voice_python(), shared_python()):
        if py in seen:
            continue
        seen.append(py)
        if py.is_file() and any(has(py, a) for a in alts):
            return py
    return None


def ensure(modules=(), build_ok=True, profile=None) -> Path:
    """回傳符合需求的 python。順序：PY_VOICE → 共用環境 → 目前的 Python → 自己建。都不行就結束並說明。"""
    modules = list(modules)
    alts = _alts(modules, profile)
    py = find(modules, profile)
    if py:
        if status(py) == "outdated":
            print(f"提醒：{py} 是照舊的套件清單建的（清單已更新）。要更新：確認沒有工具在用，移除 {py.parent.parent} 後跑 "
                  f"python {Path(__file__).name} --build 重建。", file=sys.stderr)
        return py
    if any(a and _has_here(a) for a in alts):
        return Path(sys.executable)
    shared = shared_python()
    need = _describe(alts)
    if shared.is_file():
        if env_profile(shared) == "lite":
            raise SystemExit(f"這台的語音環境 {shared.parent.parent} 是輕量版（只有 CPU 聽寫），這個工具需要 {need}，"
                             f"要有 NVIDIA 顯示卡的完整版才行。{_own_env_hint()}")
        raise SystemExit(f"語音環境 {shared} 缺少套件（需要 {need}）。這份環境不是照清單自動建的，不會自動補裝；"
                         "補裝後再跑，或用 PY_VOICE 指到另一個有這些套件的 python。")
    if not build_ok:
        raise SystemExit(f"找不到語音環境（{shared}）。執行 python {Path(__file__).name} --build 建立，或設 PY_VOICE。")
    try:
        return build_for(modules, profile)
    except BuildError as e:
        raise SystemExit(f"找不到語音環境（{shared}），需要 {need}，也無法自動建立：{e}")


def reexec(modules=(), profile=None) -> None:
    """放在 main() 最前面：目前的 Python 不符需求就換到語音環境重跑自己，不會回來。"""
    modules = list(modules)
    alts = _alts(modules, profile)
    if any(_has_here(a) for a in alts) or os.environ.get(_GUARD):
        return
    py = ensure(modules, profile=profile)
    if Path(py).resolve() == Path(sys.executable).resolve():
        return
    print(f"目前的 Python 缺 {_describe(alts)}，改用語音環境（{py}）執行\n", file=sys.stderr, flush=True)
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
    g.add_argument("--build", action="store_true", help="建立；已存在就只驗證、補記號檔。不加 --profile 只建完整版")
    ap.add_argument("--modules", default=None, help="需要的模組（import 名，逗號分隔；預設 torch）")
    ap.add_argument("--profile", choices=sorted(PROFILES), help="用途：asr＝只要能聽寫（沒有 NVIDIA 顯示卡時建輕量版）")
    a = ap.parse_args(argv)
    if a.modules and a.profile:
        ap.error("--modules 和 --profile 擇一")
    modules = [] if a.profile else [m for m in (a.modules or "torch").split(",") if m]
    alts = _alts(modules, a.profile)

    if a.check:
        py = voice_python()
        print(f"AI_ROOT   ：{ai_root()}")
        print(f"python    ：{py}（{'存在' if py.is_file() else '不存在'}）")
        print(f"套件清單  ：{requirements_file() or '找不到'}")
        if py.is_file():
            st = read_stamp(py)
            label = {"current": "與清單相符", "outdated": "清單已更新，環境較舊", "unknown": "沒有記號檔（手動安裝）"}[status(py)]
            extra = f"，{PROFILE_LABEL[st.get('profile') or 'full']}，{st.get('built')} 建立" if st else ""
            print(f"記號檔    ：{label}{extra}")
            good = any(has(py, x) for x in alts)
            print(f"需求      ：{_describe(alts)} {'可用' if good else '有缺'}")
            return 0 if good else 1
        ok, why = can_build()
        print(f"完整版    ：{'可以自動建（python voice_env.py --build）' if ok else '不能自動建：' + why}")
        ok2, why2 = can_build_lite()
        print(f"輕量版    ：{'可以自動建（python voice_env.py --build --profile asr），只有 CPU 聽寫' if ok2 else '不能自動建：' + why2}")
        return 1
    if a.build:
        try:
            print(build_for(profile=a.profile) if a.profile else build("full"))
        except BuildError as e:
            print(f"無法建立：{e}", file=sys.stderr)
            return 1
        return 0
    print(ensure(modules, profile=a.profile))
    return 0


if __name__ == "__main__":
    sys.exit(main())
