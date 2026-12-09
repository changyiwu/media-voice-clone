# 副本：正本在 media-toolkit 的 asr/asr_core.py，請改正本後執行 sync，不要在這裡改。
"""本機聽寫（ASR）共用核心：faster-whisper → openai-whisper → transformers Whisper → Qwen3-ASR 四層退路。

合併自 media-short-film 的 tools/stt.py（三層退路、Qwen 逐字對齊、Linux 預載 CUDA 函式庫）、
media-voice-clone 的 voice_prep.py 與 media-video-specs 的 tools/*_narration.py（GPU 轉不動時退回 CPU），
以及 media-youtube-publish 的 audio-to-srt（Qwen 權重路徑可用環境變數覆寫、套件與權重檢查）。

為什麼要四層：faster-whisper 的核心 ctranslate2 沒有 Windows ARM64 版；openai-whisper 依賴的 tiktoken 在 ARM64
也要自己編 Rust。兩者都裝不起來時先用 transformers 跑同一個 Whisper（仍吃 initial_prompt，專有名詞較準），
再不行才用 Qwen3-ASR（transformers，權重放 %AI_ROOT%\\Voice\\models\\；不吃提示詞）。
transformers Whisper 層在 auto 模式只用「已在本機 Hugging Face 快取」的權重，沒有就跳到 Qwen，不會自己下載；
要用它先跑一次 ASR_BACKEND=hf（會下載到 Hugging Face 預設快取，例如 large-v3-turbo 約 1.6 GB）。

主要介面：
  load_asr(model, device="auto", ...)   回傳有 faster-whisper 介面的物件：transcribe() -> (segments, info)，另有 .backend
  try_load_asr(...)                     同上，但載不起來時回傳 (None, 原因)，給「聽寫是選用功能」的呼叫端
  backend_status() / available_backends()   檢查四層各自的套件能不能用（給環境檢查腳本；不檢查 hf 層權重）
  load_song_asr() / load_song_aligner() Qwen3-ASR 聽寫與 Qwen3-ForcedAligner 對齊（歌曲、饒舌用）
  add_cuda_dll_dirs() / model_cache() / qwen_model_paths()

環境變數：
  ASR_BACKEND=faster|openai|hf|qwen   強制只用某一層（預設 auto，依序嘗試；hf = transformers Whisper）
  AI_ROOT                          模型根目錄（預設 Windows 是 C:\\AI，其他系統是 ~/AI）
  QWEN_ASR_MODEL / QWEN_ALIGNER_MODEL   Qwen 權重資料夾（預設 %AI_ROOT%\\Voice\\models\\Qwen3-*-hf）

注意：Qwen 層 60 秒以內整段聽、更長的切成不超過 30 秒的段、不分句、忽略 initial_prompt 與 beam_size，輸出可能是簡體，呼叫端自行轉換。
需要 torch 的部分一律在函式裡才 import；本檔只用標準函式庫就能載入（Python 3.9+）。
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

BACKENDS = ("faster", "openai", "hf", "qwen")
# hf 層：faster-whisper 的模型名稱 → Hugging Face 上的 transformers 版（名稱含 / 時原樣使用）
HF_MODELS = {
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
    "turbo": "openai/whisper-large-v3-turbo",
    "large-v2": "openai/whisper-large-v2",
}
HF_SENT_END = "。！？!?"
QWEN_CHUNK = 30.0   # Qwen 層超過 60 秒的音檔才切段，每段不超過這個秒數（沿用 stt.py 的切法）
_DLL_DONE = False


# ---------- 路徑 ----------

def ai_root() -> Path:
    """模型根目錄：AI_ROOT，沒設時 Windows 用 C:\\AI、其他系統用 ~/AI。"""
    env = os.environ.get("AI_ROOT")
    if env:
        return Path(env)
    return Path(r"C:\AI") if os.name == "nt" else Path.home() / "AI"


def model_cache() -> Path:
    """Whisper 模型快取（faster-whisper 直接放這裡，openai-whisper 放 openai/ 子資料夾）。"""
    return ai_root() / "Voice" / "models" / "whisper"


def qwen_model_paths() -> tuple[Path, Path]:
    """(Qwen3-ASR 權重資料夾, Qwen3-ForcedAligner 權重資料夾)。"""
    models = ai_root() / "Voice" / "models"
    asr = Path(os.environ.get("QWEN_ASR_MODEL") or (models / "Qwen3-ASR-1.7B-hf"))
    aligner = Path(os.environ.get("QWEN_ALIGNER_MODEL") or (models / "Qwen3-ForcedAligner-0.6B-hf"))
    return asr, aligner


# ---------- CUDA 函式庫 ----------

def _nvidia_roots() -> list[Path]:
    roots = []
    try:
        import site
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            roots.append(Path(sp) / "nvidia")
    except Exception:
        pass
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            roots += [Path(p) for p in spec.submodule_search_locations]
    except (ImportError, ValueError):
        pass
    seen, out = set(), []
    for r in roots:
        key = str(r).lower()
        if key not in seen and r.is_dir():
            seen.add(key)
            out.append(r)
    return out


def add_cuda_dll_dirs() -> None:
    """讓 ctranslate2 找得到 pip 裝的 CUDA 12 函式庫（cublas／cudnn）。只做一次。

    Windows：把 nvidia/*/bin 加進 PATH 與 DLL 搜尋路徑（不加的話 GPU 會在第一次推論才報 cublas64_12.dll not found）。
    Linux：LD_LIBRARY_PATH 只在程式啟動時讀，所以直接預載 .so（cudnn 子函式庫互相依賴，重試到沒有進展為止）。
    """
    global _DLL_DONE
    if _DLL_DONE:
        return
    _DLL_DONE = True
    roots = _nvidia_roots()
    if os.name != "nt":
        if sys.platform == "darwin":
            return
        import ctypes
        libs = [so for root in roots
                for pat in ("cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*",
                            "cuda_nvrtc/lib/libnvrtc.so.*", "cudnn/lib/libcudnn*.so.*")
                for so in sorted(root.glob(pat))]
        for _ in range(3):
            left = []
            for so in libs:
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    left.append(so)
            if len(left) in (0, len(libs)):
                break
            libs = left
        return
    for root in roots:
        for bindir in sorted(root.glob("*/bin")):
            os.environ["PATH"] = str(bindir) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(bindir))
            except Exception:
                pass


# ---------- 檢查 ----------

def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def qwen_ready(need_aligner: bool = False) -> tuple[bool, str]:
    """Qwen3-ASR 層需要的套件與本機權重是否齊備。"""
    if not (_has("torch") and _has("transformers")):
        return False, "未安裝 torch 或 transformers"
    try:
        import transformers
        names = ["Qwen3ASRForConditionalGeneration"] + (["Qwen3ASRForTokenClassification"] if need_aligner else [])
        if not all(hasattr(transformers, n) for n in names):
            return False, "transformers 版本不含 Qwen3ASR 類別"
    except Exception as e:  # noqa: BLE001  transformers 本身載入失敗也算不能用
        return False, f"無法載入 transformers：{e}"
    asr, aligner = qwen_model_paths()
    if not (asr / "model.safetensors").is_file():
        return False, f"找不到 Qwen3-ASR 權重：{asr}"
    if need_aligner and not (aligner / "model.safetensors").is_file():
        return False, f"找不到 Qwen3-ForcedAligner 權重：{aligner}"
    return True, ""


def backend_status() -> dict[str, tuple[bool, str]]:
    """四層各自能不能用：{"faster": (True, ""), "openai": (False, "未安裝 openai-whisper"), ...}。只檢查套件、不載模型。"""
    return {
        "faster": (True, "") if _has("faster_whisper") else (False, "未安裝 faster-whisper"),
        "openai": (True, "") if _has("whisper") else (False, "未安裝 openai-whisper"),
        "hf": (True, "") if _has("torch") and _has("transformers") else (False, "未安裝 torch 或 transformers"),
        "qwen": qwen_ready(),
    }


def available_backends() -> list[str]:
    return [b for b, (ok, _) in backend_status().items() if ok]


def cuda_available() -> bool:
    try:
        if _has("torch"):
            import torch
            return bool(torch.cuda.is_available())
        if _has("ctranslate2"):
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        pass
    return False


def _devices(device: str) -> list[str]:
    if device == "auto":
        return ["cuda", "cpu"] if cuda_available() else ["cpu"]
    return [device]


# ---------- 四層後端（都包成 faster-whisper 介面） ----------

class _FasterWhisper:
    """faster-whisper；device="auto" 時 GPU 在轉錄當下才失敗（cuBLAS 用到才載入）就換 CPU 重轉，之後都用 CPU。

    transcribe() 回傳的 segments 是 list（不是 generator），失敗才能在這裡就接住。其他屬性轉給原本的 WhisperModel。
    """
    backend = "faster"

    def __init__(self, model, device, compute_type, local_files_only):
        self._args = (model, compute_type, local_files_only)
        self._auto = device == "auto"
        last = None
        for dev in _devices(device):
            try:
                self._load(dev)
                return
            except ImportError:
                raise
            except Exception as e:  # noqa: BLE001  GPU 載不起來就試下一個裝置
                last = e
                if not self._auto:
                    raise
                print(f"[asr] faster-whisper 無法用 {dev} 載入（{type(e).__name__}: {e}）", file=sys.stderr, flush=True)
        raise last

    def _load(self, dev):
        from faster_whisper import WhisperModel
        model, compute_type, local_files_only = self._args
        ct = compute_type or ("float16" if dev == "cuda" else "int8")
        kw = {"device": dev, "compute_type": ct, "local_files_only": local_files_only}
        cache = model_cache()
        if cache.is_dir() or not local_files_only:
            kw["download_root"] = str(cache)
        self.model_obj = WhisperModel(model, **kw)
        self.device = dev

    def transcribe(self, audio, **kw):
        try:
            segs, info = self.model_obj.transcribe(audio if not isinstance(audio, Path) else str(audio), **kw)
            return list(segs), info
        except Exception as e:  # noqa: BLE001
            if not (self._auto and self.device == "cuda"):
                raise
            print(f"[asr] GPU 轉錄失敗（{str(e)[:200]}），改用 CPU 重轉", file=sys.stderr, flush=True)
            self._load("cpu")
            segs, info = self.model_obj.transcribe(audio if not isinstance(audio, Path) else str(audio), **kw)
            return list(segs), info

    def __getattr__(self, name):
        if "model_obj" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["model_obj"], name)


class _OpenAIWhisper:
    """openai-whisper 包成 faster-whisper 介面。"""
    backend = "openai"

    def __init__(self, model, device):
        import whisper
        self.device = "cuda" if device == "auto" and cuda_available() else ("cpu" if device == "auto" else device)
        self.m = whisper.load_model(model, device=self.device, download_root=str(model_cache() / "openai"))
        self.fp16 = self.device == "cuda"

    def transcribe(self, audio, language=None, beam_size=5, initial_prompt=None,
                   condition_on_previous_text=False, word_timestamps=False, **_ignored):
        import whisper
        src = audio if not isinstance(audio, Path) else str(audio)
        r = self.m.transcribe(src, language=language, beam_size=beam_size, initial_prompt=initial_prompt,
                              condition_on_previous_text=condition_on_previous_text,
                              word_timestamps=word_timestamps, fp16=self.fp16)
        segs = []
        for s in r["segments"]:
            words = [SimpleNamespace(word=w["word"], start=w["start"], end=w["end"]) for w in s.get("words", [])]
            segs.append(SimpleNamespace(start=s["start"], end=s["end"], text=s["text"], words=words))
        n = len(whisper.load_audio(src)) if isinstance(src, str) else len(src)
        dur = n / whisper.audio.SAMPLE_RATE
        return segs, SimpleNamespace(language=r.get("language", language), language_probability=None, duration=dur)


def _read_mono(audio):
    """路徑或 16 kHz 陣列 → (float32 單聲道陣列, 取樣率)。"""
    import numpy as np
    if not isinstance(audio, (str, Path)):
        return np.asarray(audio, dtype="float32"), 16000
    import soundfile as sf
    try:
        x, sr = sf.read(str(audio), dtype="float32")
    except Exception:  # noqa: BLE001  mp3 等 soundfile 讀不了的格式交給 librosa（ffmpeg／audioread）
        import librosa
        x, sr = librosa.load(str(audio), sr=16000, mono=True)
        return x.astype("float32"), 16000
    return (x.mean(axis=1) if x.ndim > 1 else x), sr


def hf_model_id(model: str) -> str:
    """faster-whisper 的模型名稱 → Hugging Face 的 transformers Whisper（"large-v3-turbo" → "openai/whisper-large-v3-turbo"）。"""
    if "/" in model:
        return model
    return HF_MODELS.get(model, f"openai/whisper-{model}")


def _decode_16k(audio):
    """路徑或陣列 → 16 kHz 單聲道 float32。路徑先用 ffmpeg 解（m4a 也行），沒有 ffmpeg 再用 soundfile／librosa。"""
    import numpy as np
    if not isinstance(audio, (str, Path)):
        return np.asarray(audio, dtype="float32")
    try:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(audio), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            check=True, capture_output=True,
        ).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()
    except (OSError, subprocess.CalledProcessError):
        x, sr = _read_mono(audio)
        if sr != 16000:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        return np.asarray(x, dtype="float32")


def hf_chunks(chunks, prompt=None):
    """transformers pipeline 的 chunks → [(start, end, text)]：補空的時間戳、去掉空字串與被原樣吐回的提示詞。"""
    out, last = [], 0.0
    head = (prompt or "").strip()[:10]
    for ch in chunks:
        start, end = ch.get("timestamp") or (None, None)
        start = last if start is None else start
        end = start if end is None or end < start else end
        text = ch.get("text", "").strip()
        if not text or (head and text.startswith(head)):
            continue
        out.append((start, end, text))
        last = end
    return out


def group_words(words, gap=1.0, max_len=30.0):
    """逐字時間 [(start, end, 字)] 依句末標點、超過 gap 秒的停頓或 max_len 秒分段 → faster-whisper 介面的 segments。"""
    segs, cur = [], []

    def flush():
        if cur:
            segs.append(SimpleNamespace(start=cur[0][0], end=cur[-1][1], text="".join(w for _, _, w in cur).strip(),
                                        words=[SimpleNamespace(word=w, start=s, end=e) for s, e, w in cur]))
            cur.clear()
    for s, e, w in words:
        if cur and (s - cur[-1][1] > gap or e - cur[0][0] > max_len):
            flush()
        cur.append((s, e, w))
        if w.strip() and w.strip()[-1] in HF_SENT_END:
            flush()
    flush()
    return segs


class _HFWhisper:
    """transformers 跑 Whisper，包成 faster-whisper 介面：30 秒一塊、吃 initial_prompt。輸出可能夾簡體，呼叫端自行轉換；
    vad_*、beam_size 等 faster-whisper 參數忽略。

    word_timestamps=True：文字照樣用 Whisper 分段聽（保留提示詞），逐字時間交給 Qwen3-ForcedAligner 對齊（與 Qwen 層同一套）。
    沒有對齊器權重時才退回 transformers 的逐字模式——它靠空白斷詞，中文一個「字」常是一整句，時間很粗，會印警告。"""
    backend = "hf"

    def __init__(self, model, device, local_files_only=False, batch_size=8):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        self._torch = torch
        self.device = "cuda" if device == "auto" and cuda_available() else ("cpu" if device == "auto" else device)
        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self.model_id = hf_model_id(model)
        m = AutoModelForSpeechSeq2Seq.from_pretrained(self.model_id, dtype=dtype, local_files_only=local_files_only)
        self.proc = AutoProcessor.from_pretrained(self.model_id, local_files_only=local_files_only)
        self.pipe = pipeline("automatic-speech-recognition", model=m.to(self.device), tokenizer=self.proc.tokenizer,
                             feature_extractor=self.proc.feature_extractor, device=self.device, dtype=dtype)
        self.batch_size = batch_size
        self._align = None

    def _run(self, x, gen, timestamps):
        r = self.pipe({"raw": x, "sampling_rate": 16000}, chunk_length_s=30, batch_size=self.batch_size,
                      return_timestamps=timestamps, generate_kwargs=gen)
        return r.get("chunks", [])

    def transcribe(self, audio, language=None, initial_prompt=None, word_timestamps=False, **_ignored):
        x = _decode_16k(audio)
        info = SimpleNamespace(language=language, language_probability=None, duration=len(x) / 16000)
        gen = {"task": "transcribe"}
        if language:
            gen["language"] = language
        if word_timestamps and not qwen_ready(need_aligner=True)[0]:
            print("[asr] 沒有 Qwen3-ForcedAligner，transformers Whisper 改用自己的逐字模式（中文時間很粗、不吃提示詞）",
                  file=sys.stderr, flush=True)
            return group_words(hf_chunks(self._run(x, gen, "word"))), info
        if initial_prompt:
            gen["prompt_ids"] = self._torch.tensor(self.proc.get_prompt_ids(initial_prompt)).to(self.device)
        segs = [SimpleNamespace(start=s, end=e, text=t, words=[])
                for s, e, t in hf_chunks(self._run(x, gen, True), initial_prompt)]
        if word_timestamps:
            if self._align is None:
                self._align = load_song_aligner(self.device, snap=False)
            for seg in segs:
                part = x[int(seg.start * 16000):int(seg.end * 16000)]
                if len(part) == 0:
                    continue
                ws = [w for row in self._align(part, 16000, [seg.text]) for w in row["words"]]
                clamp = lambda t, s=seg: min(max(s.start + t, s.start), s.end)  # noqa: E731  對齊器 80 ms 格線可能超出段尾
                seg.words = [SimpleNamespace(word=w["w"], start=clamp(w["s"]), end=clamp(w["e"])) for w in ws]
        return segs, info


class _QwenASR:
    """Qwen3-ASR 1.7B 包成 faster-whisper 介面：不做 VAD、不分句；60 秒以內整段一次聽，更長的平均切成每段不超過 30 秒；
    word_timestamps=True 時用 Qwen3-ForcedAligner 逐字補 .words。initial_prompt、beam_size、vad_* 都忽略。"""
    backend = "qwen"

    def __init__(self, device):
        self.device = "cuda" if device == "auto" and cuda_available() else ("cpu" if device == "auto" else device)
        self.hear = load_song_asr(self.device)
        self._align = None

    def transcribe(self, audio, language=None, word_timestamps=False, **_ignored):
        import numpy as np
        x, sr = _read_mono(audio)
        dur = len(x) / sr
        n = max(1, int(np.ceil(dur / QWEN_CHUNK))) if dur > 2 * QWEN_CHUNK else 1
        segs = []
        for i in range(n):
            a, b = dur * i / n, dur * (i + 1) / n
            part = x[int(a * sr):int(b * sr)]
            if len(part) == 0:
                continue
            text = self.hear(part, sr).strip()
            seg = SimpleNamespace(start=a, end=b, text=text, words=[])
            if word_timestamps and text:
                if self._align is None:
                    self._align = load_song_aligner(self.device, snap=False)
                ws = [w for row in self._align(part, sr, [text]) for w in row["words"]]
                seg.words = [SimpleNamespace(word=w["w"], start=a + w["s"], end=a + w["e"]) for w in ws]
                if ws:
                    seg.start, seg.end = a + ws[0]["s"], a + ws[-1]["e"]
            segs.append(seg)
        return segs, SimpleNamespace(language=language or "zh", language_probability=None, duration=dur)


# ---------- 對外 ----------

def load_asr(model="large-v3", device="auto", compute_type=None, local_files_only=False, backend=None):
    """依序試 faster-whisper → openai-whisper → transformers Whisper → Qwen3-ASR，回傳有 transcribe() 與 .backend 的物件。

    backend（或環境變數 ASR_BACKEND）= faster|openai|hf|qwen 時只用那一層，載不起來就照實拋錯。
    hf 層在 auto 模式只用本機 Hugging Face 快取裡已有的權重（local_files_only），沒有就換 Qwen；強制 hf 時才會下載。
    device="auto"：有 CUDA 先用 GPU，不行退 CPU；compute_type 預設 GPU float16、CPU int8。
    faster 層只有「套件沒裝」才換下一層；模型找不到等錯誤照樣拋出（例如 local_files_only=True 而本機沒模型）。
    """
    want = backend or os.environ.get("ASR_BACKEND") or "auto"
    if want not in ("auto",) + BACKENDS:
        raise ValueError(f"ASR_BACKEND 只能是 auto、faster、openai、hf、qwen：{want}")
    if want in ("auto", "faster"):
        try:
            add_cuda_dll_dirs()
            return _FasterWhisper(model, device, compute_type, local_files_only)
        except ImportError as e:
            if want == "faster":
                raise
            print(f"[asr] faster-whisper unavailable ({e}); falling back to openai-whisper", file=sys.stderr, flush=True)
    if want in ("auto", "openai"):
        try:
            return _OpenAIWhisper(model, device)
        except ImportError as e:
            if want == "openai":
                raise
            print(f"[asr] openai-whisper unavailable ({e}); falling back to transformers Whisper", file=sys.stderr, flush=True)
    if want == "hf" or (want == "auto" and _has("torch") and _has("transformers")):
        try:
            return _HFWhisper(model, device, local_files_only=local_files_only or want == "auto")
        except (ImportError, OSError) as e:
            if want == "hf":
                raise
            print(f"[asr] transformers Whisper 不能用（{hf_model_id(model)}：{str(e)[:160]}）；"
                  "權重不在本機的話先跑一次 ASR_BACKEND=hf 下載。改用 Qwen3-ASR", file=sys.stderr, flush=True)
    ok, why = qwen_ready()
    if not ok:
        raise ImportError(f"faster-whisper、openai-whisper、transformers Whisper 都不能用，Qwen3-ASR 也不能用：{why}")
    return _QwenASR(device)


def try_load_asr(model="large-v3", device="auto", compute_type=None, local_files_only=False, backend=None):
    """同 load_asr，但載不起來時回傳 (None, 原因)，不拋例外。成功回傳 (物件, "")。"""
    try:
        return load_asr(model, device=device, compute_type=compute_type,
                        local_files_only=local_files_only, backend=backend), ""
    except ImportError as e:
        return None, f"沒有可用的本機聽寫引擎：{e}"
    except SystemExit as e:
        return None, str(e)
    except Exception as e:  # noqa: BLE001
        return None, f"聽寫模型載入失敗（{type(e).__name__}: {e}）"


def _qwen_dtype(torch, device):
    if str(device).startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_song_asr(device="cuda"):
    """Qwen3-ASR 1.7B 聽寫：回傳 hear(audio, sr) -> 文字（沒有時間碼；對齊用 load_song_aligner）。"""
    asr_dir = qwen_model_paths()[0]
    if not (asr_dir / "model.safetensors").exists():
        raise SystemExit(f"找不到 Qwen3-ASR 權重：{asr_dir}（照各專案的下載說明放到 %AI_ROOT%\\Voice\\models\\，或設 QWEN_ASR_MODEL）")
    import librosa
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(asr_dir)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(asr_dir, dtype=_qwen_dtype(torch, device), device_map=device)

    def hear(audio, sr=16000):
        x = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
        inp = proc.apply_transcription_request(audio=[x], language="zh").to(model.device, model.dtype)
        with torch.inference_mode():
            ids = model.generate(**inp, max_new_tokens=1024, do_sample=False)
        return proc.decode(ids[0][inp.input_ids.shape[1]:], return_format="transcription_only")
    return hear


def spread_zero(words):
    """對齊器的格線約 80 ms，有些字長度是 0：跟下一個有時間的字（句尾則前一個）平分那段時間。words: [{w, s, e}]。"""
    i = 0
    while i < len(words):
        if words[i]["e"] > words[i]["s"]:
            i += 1
            continue
        j = i
        while j < len(words) and words[j]["e"] <= words[j]["s"]:
            j += 1
        a, b = (i, j + 1) if j < len(words) else (max(i - 1, 0), j)
        s, e = words[a]["s"], words[b - 1]["e"]
        for k in range(a, b):
            words[k]["s"] = round(s + (e - s) * (k - a) / (b - a), 3)
            words[k]["e"] = round(s + (e - s) * (k - a + 1) / (b - a), 3)
        i = j
    return words


def snap_head(words):
    """前奏的即興會把第一句開頭幾個字往前拉（看過提早 14 秒）：前半段有超過 1 秒的跳躍，就當成真正從那之後才開始。
    只處理第一句：它決定下拍；後面的句子同樣的跳躍可能是長音。"""
    k = 0
    for i in range(len(words) // 2):
        if words[i]["e"] - words[i]["s"] > 1 or words[i + 1]["s"] - words[i]["e"] > 1:
            k = i + 1
    if k:
        step = sorted(x["e"] - x["s"] for x in words)[len(words) // 2]
        t = words[k]["s"]
        for x in reversed(words[:k]):
            x["e"] = round(t, 3); t = max(t - step, 0); x["s"] = round(t, 3)
    return words


def load_song_aligner(device="cuda", snap=True):
    """Qwen3-ForcedAligner 強制對齊：回傳 align(audio, sr, lines) -> 每句一個 {start, end, words: [{w, s, e}]}。
    snap=True（歌曲預設）時第一句套 snap_head()；一般說話的聽寫不需要。"""
    aligner_dir = qwen_model_paths()[1]
    if not (aligner_dir / "model.safetensors").exists():
        raise SystemExit(f"找不到 Qwen3-ForcedAligner 權重：{aligner_dir}（或設 QWEN_ALIGNER_MODEL）")
    import librosa
    import torch
    from transformers import AutoProcessor, Qwen3ASRForTokenClassification
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(aligner_dir)
    model = Qwen3ASRForTokenClassification.from_pretrained(aligner_dir, dtype=_qwen_dtype(torch, device), device_map=device)

    def align(audio, sr, lines):
        x = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
        counts = [len(proc.split_words_for_alignment(line, "zh")) for line in lines]
        if 0 in counts:
            raise SystemExit(f"第 {counts.index(0) + 1} 句歌詞沒有可對齊的字")
        inp, wl = proc.prepare_forced_aligner_inputs(audio=[x], transcript=" ".join(lines), language="zh",
                                                     return_tensors="pt", padding=True)
        inp = inp.to(model.device, model.dtype)
        with torch.inference_mode():
            logits = model(**inp).logits
        items = proc.decode_forced_alignment(logits, inp["input_ids"], wl, model.config.timestamp_token_id)[0]
        rows, i = [], 0
        for c in counts:
            words = spread_zero([{"w": t["text"], "s": float(t["start_time"]), "e": float(t["end_time"])}
                                 for t in items[i:i + c]])
            if i == 0 and snap:
                words = snap_head(words)
            rows.append({"start": words[0]["s"], "end": words[-1]["e"], "words": words})
            i += c
        return rows
    return align
