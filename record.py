#!/usr/bin/env python3
"""
record.py - 麥克風錄音，取得 Ultimate Cloning 所需的參考音與逐字稿。

流程：
  1. 螢幕顯示一段固定文字（texts/sample_text.txt 或自訂）
  2. 使用者對著麥克風朗讀
  3. 存成 voices/<voice>/ref_voice.wav（16kHz 單聲道）
  4. 文字內容同時存成 voices/<voice>/prompt.txt（逐字稿）

用法：
  python record.py                          # 預設聲音「小吳」+ 預設文字
  python record.py --voice 我的聲音         # 指定聲音名稱
  python record.py --text-file my_text.txt  # 自訂朗讀文字
  python record.py --seconds 30             # 錄滿 30 秒自動停止（不加就按 Enter 停止）

存檔前會去直流偏移、切掉頭尾空白、峰值正規化到 0.95（voice_prep.prep_reference，與 record_ui.py 相同）。
"""

import os
import sys
import time
import wave
import argparse
import numpy as np

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RATE = 16000


def load_text(filepath=None):
    """載入要朗讀的文字。"""
    if filepath is None:
        filepath = os.path.join(REPO_DIR, 'texts', 'sample_text.txt')
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read().strip()


def record_audio(sr=SAMPLE_RATE, seconds=None):
    """從系統麥克風錄音，按 Enter 開始；按 Enter 停止，或錄滿 seconds 秒自動停止。"""
    import sounddevice as sd
    import threading

    print('\n準備好後按 Enter 開始錄音...')
    input()

    audio_chunks = []
    stop_flag = threading.Event()

    def callback(indata, frames, time_info, status):
        audio_chunks.append(indata.copy())

    def wait_for_enter():
        input()
        stop_flag.set()

    print(f'錄音中... 錄滿 {seconds:g} 秒自動停止（也可以按 Enter 提早停）' if seconds else '錄音中... 念完後按 Enter 停止')

    enter_thread = threading.Thread(target=wait_for_enter, daemon=True)
    enter_thread.start()

    with sd.InputStream(samplerate=sr, channels=1, dtype=np.float32, callback=callback):
        t0 = time.time()
        while not stop_flag.is_set() and not (seconds and time.time() - t0 >= seconds):
            time.sleep(0.1)

    print('\r錄音完成！                    ')
    if not audio_chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(audio_chunks).flatten()


def save_wav(audio, filepath, sr=SAMPLE_RATE):
    """存成 WAV 檔。"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(filepath, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())
    duration = len(audio) / sr
    print(f'已存檔: {filepath} ({duration:.1f}s, {sr}Hz)')


def main():
    parser = argparse.ArgumentParser(description='VoxCPM2 參考音錄製')
    parser.add_argument('--voice', '-v', default='小吳',
                        help='聲音名稱，存到 voices/<name>/（預設: 小吳）')
    parser.add_argument('--text-file', '-t',
                        help='朗讀文字檔（預設: texts/sample_text.txt）')
    parser.add_argument('--seconds', '-s', type=float,
                        help='錄滿幾秒自動停止（預設按 Enter 停止）')
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error('--seconds 必須大於 0')

    text = load_text(args.text_file)

    voice_dir = os.path.join(REPO_DIR, 'voices', args.voice)
    wav_path = os.path.join(voice_dir, 'ref_voice.wav')
    prompt_path = os.path.join(voice_dir, 'prompt.txt')

    print('=' * 60)
    print(f'  VoxCPM2 Voice Cloner - 參考音錄製 [{args.voice}]')
    print('=' * 60)
    print()
    print('請朗讀以下文字（這段文字會作為逐字稿，請盡量自然地念）：')
    print()
    print('-' * 60)
    print(text)
    print('-' * 60)
    print()
    print(f'字數: {len(text.replace(" ", "").replace(",", "").replace("。", ""))} 字')
    print(f'預計朗讀時間: 約 {len(text) // 5} 秒')

    from voice_prep import prep_reference
    audio = record_audio(seconds=args.seconds)
    if audio.size == 0 or float(np.abs(audio).max()) < 0.01:
        sys.exit('幾乎沒有錄到聲音，請確認麥克風後再錄一次。')
    audio = prep_reference(audio, SAMPLE_RATE)
    if audio is None or len(audio) / SAMPLE_RATE < 2.0:
        sys.exit('錄音太短（去掉頭尾空白後不到 2 秒），請完整念完整段文字再停止。')
    save_wav(audio, wav_path)

    # 同時存逐字稿
    os.makedirs(voice_dir, exist_ok=True)
    with open(prompt_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'逐字稿已存: {prompt_path}')

    print()
    print(f'「{args.voice}」聲音錄製完成！')
    print(f'  音檔: {wav_path}')
    print(f'  逐字稿: {prompt_path}')
    print()
    print(f'下一步：python clone.py "你想說的文字" --voice {args.voice}')


if __name__ == '__main__':
    main()
