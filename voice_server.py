#!/usr/bin/env python3
"""
voice_server.py - 常駐生成服務：模型只載入一次，之後每次 clone.py 都不必再等 10～25 秒載入。

  python voice_server.py                    啟動（載入模型後在 127.0.0.1:7861 等待），閒置 30 分鐘自動結束、釋放 VRAM
  python voice_server.py --idle-minutes 0   不自動結束
  python voice_server.py --stop             停掉正在跑的服務

clone.py 啟動時會先問這個服務在不在（只連本機，連不上立刻放棄）：在就把整條命令列交給它執行、
把輸出原樣印回來；不在、或服務的程式碼比現在的舊，就照舊自己載模型。clone.py --no-server 一律自己載。
一次只跑一個請求（GPU 只有一張），同時送來的會排隊。dialogue.py 本來就只載一次模型，不經過這裡。

只綁 127.0.0.1，並檢查 Host 與 Content-Type（擋 DNS rebinding 與其他網站在背景送請求）。
"""
import argparse
import contextlib
import hashlib
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORT = 7861
EXIT_MARK = '\x00EXIT '
# 這些檔案改過，正在跑的服務就算「舊版」，clone.py 會改成自己載模型，免得跑到舊程式
CODE_FILES = ('clone.py', 'voice_prep.py', 'audition.py', 'tts_lexicon.py', 'voice_server.py')


def port():
    try:
        return int(os.environ.get('VOXCPM_SERVER_PORT') or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def code_id():
    """專案位置＋程式檔修改時間的雜湊：分辨「同一個專案、同一版程式」的服務。"""
    h = hashlib.sha256(os.fsencode(os.path.normcase(os.path.realpath(REPO_DIR))))
    for name in CODE_FILES:
        try:
            h.update(f'{name}:{os.path.getmtime(os.path.join(REPO_DIR, name))}'.encode())
        except OSError:
            pass
    return h.hexdigest()


# ---------------------------------------------------------------- 用戶端（clone.py 呼叫）

def _status(timeout=0.5):
    """回傳服務的 code_id；沒在跑回 None。"""
    conn = http.client.HTTPConnection('127.0.0.1', port(), timeout=timeout)
    try:
        conn.request('GET', '/api/status')
        r = conn.getresponse()
        return r.read(200).decode('ascii', 'replace') if r.status == 200 else None
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def forward(argv):
    """把 clone.py 的命令列交給常駐服務。回傳結束碼；服務不在（或是舊版）回 None，由呼叫端自己跑。"""
    sid = _status()
    if sid is None:
        return None
    if sid == 'loading':
        print('[server] 常駐服務還在載入模型，這次改在本機載入（同時會佔兩份 VRAM；不急的話等它就緒再跑）', flush=True)
        return None
    if sid != code_id():
        print('[server] 常駐服務跑的是舊版程式，這次改在本機載入模型（重啟 voice_server.py 即可再用）', flush=True)
        return None
    body = json.dumps({
        'argv': argv,
        'cwd': os.getcwd(),
        'env': {k: os.environ[k] for k in ('TTS_LEXICON',) if k in os.environ},
    }, ensure_ascii=False).encode('utf-8')
    conn = http.client.HTTPConnection('127.0.0.1', port(), timeout=None)
    try:
        conn.request('POST', '/api/run', body, {'Content-Type': 'application/json'})
        r = conn.getresponse()
        if r.status != 200:
            print(f'[server] 常駐服務拒絕請求（HTTP {r.status}），改在本機載入模型', flush=True)
            return None
        print('[server] 交給常駐服務生成（不必重新載入模型）', flush=True)
        code = 1
        for raw in r:
            line = raw.decode('utf-8', 'replace')
            if line.startswith(EXIT_MARK):
                code = int(line[len(EXIT_MARK):].strip() or 1)
                break
            sys.stdout.write(line)
            sys.stdout.flush()
        return code
    except (OSError, http.client.HTTPException) as e:
        print(f'[server] 和常駐服務的連線中斷：{e}', flush=True)
        return 1
    finally:
        conn.close()


# ---------------------------------------------------------------- 伺服器

class _Stream(io.TextIOBase):
    """把 print 的內容即時寫回 HTTP 回應（逐行送出）。"""

    def __init__(self, wfile):
        self.wfile = wfile
        self.broken = False

    def writable(self):
        return True

    def write(self, s):
        if not self.broken:
            try:
                self.wfile.write(s.encode('utf-8', 'replace'))
                self.wfile.flush()
            except OSError:
                self.broken = True                       # 用戶端斷線：照樣跑完，只是不再回傳輸出
        return len(s)


class State:
    model = None
    device = None
    prompt_caches = {}
    lock = threading.Lock()
    last_active = time.time()
    code = None


class Handler(BaseHTTPRequestHandler):
    server_version = 'VoxCPM2VoiceServer/1.0'

    def log_message(self, fmt, *args):
        pass

    def _trusted(self):
        p = self.server.server_port
        return (self.headers.get('Host') or '').lower() in {f'127.0.0.1:{p}', f'localhost:{p}'}

    def _plain(self, code, text):
        body = text.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._trusted():
            return self._plain(403, 'forbidden')
        if self.path == '/api/status':
            return self._plain(200, State.code)
        self._plain(404, 'not found')

    def do_POST(self):
        ctype = (self.headers.get('Content-Type') or '').split(';')[0].strip().lower()
        if not self._trusted() or ctype != 'application/json':
            return self._plain(403, 'forbidden')
        if self.path == '/api/stop':
            self._plain(200, 'stopping')
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != '/api/run':
            return self._plain(404, 'not found')
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)))
            argv, cwd, env = list(map(str, req['argv'])), str(req['cwd']), dict(req.get('env') or {})
        except (ValueError, KeyError, TypeError):
            return self._plain(400, 'bad request')
        if not os.path.isdir(cwd):
            return self._plain(400, 'bad cwd')

        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Connection', 'close')
        self.end_headers()
        out = _Stream(self.wfile)
        with State.lock:                                 # 一次一個；chdir、環境變數、stdout 都是整個行程共用的
            State.last_active = time.time()
            code = run_clone(argv, cwd, env, out)
            State.last_active = time.time()
        out.write(f'{EXIT_MARK}{code}\n')


def run_clone(argv, cwd, env, out):
    import clone

    old_cwd, old_env = os.getcwd(), {k: os.environ.get(k) for k in ('TTS_LEXICON',)}
    print(f'[{time.strftime("%H:%M:%S")}] clone.py {" ".join(argv)}', flush=True)
    try:
        os.chdir(cwd)
        for k in old_env:
            if k in env:
                os.environ[k] = env[k]
            else:
                os.environ.pop(k, None)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                return clone.main(argv, model_provider=provide_model, prompt_caches=State.prompt_caches) or 0
            except SystemExit as e:
                if isinstance(e.code, str):
                    print(e.code)
                return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            except BaseException as e:                   # 不讓單一請求的錯誤把服務整個帶走
                import traceback
                traceback.print_exc()
                return 1
    finally:
        os.chdir(old_cwd)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def provide_model(device):
    if device and device != State.device:
        print(f'[server] 常駐服務的模型在 {State.device}，忽略 --device {device}（要換裝置請用 --no-server）')
    return State.model


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def stop():
    if _status() is None:
        print('常駐服務沒有在跑。')
        return 0
    conn = http.client.HTTPConnection('127.0.0.1', port(), timeout=5)
    try:
        conn.request('POST', '/api/stop', b'{}', {'Content-Type': 'application/json'})
        conn.getresponse().read()
        print('已請常駐服務結束（正在生成的請求會先跑完）。')
        return 0
    except (OSError, http.client.HTTPException) as e:
        print(f'無法停止：{e}')
        return 1
    finally:
        conn.close()


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description='VoxCPM2 常駐生成服務（clone.py 自動使用）')
    ap.add_argument('--idle-minutes', type=float, default=30,
                    help='閒置幾分鐘後自動結束、釋放 VRAM（0＝不自動結束，預設 30）')
    ap.add_argument('--device', '-d', help='強制指定裝置 (cuda/mps/cpu)')
    ap.add_argument('--stop', action='store_true', help='停掉正在跑的服務')
    args = ap.parse_args()
    if args.stop:
        return stop()

    sid = _status()
    if sid is not None:
        print(f'127.0.0.1:{port()} 已經有常駐服務在跑' + ('。' if sid == code_id() else '（舊版程式，先用 --stop 停掉再啟動）。'))
        return 0 if sid == code_id() else 1
    try:
        httpd = Server(('127.0.0.1', port()), Handler)   # 先佔住連接埠再花時間載模型
    except OSError as e:
        print(f'無法在 port {port()} 啟動：{e}（可設環境變數 VOXCPM_SERVER_PORT 換一個，clone.py 也會跟著用）')
        return 1

    sys.path.insert(0, REPO_DIR)
    import voice_prep as vp
    State.code = 'loading'                               # 載入中回報的 id 對不上，clone.py 會自己跑，不會卡住等
    State.device = args.device or vp.detect_device()
    loader = threading.Thread(target=httpd.serve_forever, daemon=True)
    loader.start()
    State.model = vp.load_model(State.device)
    State.code = code_id()
    State.last_active = time.time()
    print(f'常駐服務就緒：http://127.0.0.1:{port()}（Ctrl+C 或 voice_server.py --stop 結束'
          + (f'，閒置 {args.idle_minutes:g} 分鐘自動結束）' if args.idle_minutes > 0 else '）'), flush=True)

    try:
        while loader.is_alive():
            loader.join(timeout=5)
            idle = time.time() - State.last_active
            if args.idle_minutes > 0 and idle > args.idle_minutes * 60 and not State.lock.locked():
                print(f'閒置 {args.idle_minutes:g} 分鐘，自動結束。', flush=True)
                httpd.shutdown()
                break
    except KeyboardInterrupt:
        print('\n已停止。')
        httpd.shutdown()
    finally:
        httpd.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
