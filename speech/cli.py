# 单独语音识别的命令行入口。选择来源和时间范围后，把任务交给 recognize 模块。
"""识别实验视频、录音或 Windows 麦克风中的语音。"""
from lab_config import config
import argparse
import math
from pathlib import Path
import sys

from .audio import microphones
from .recognize import TERMS, transcribe


def choose():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(
            parent=root, title="选择实验视频或录音",
            filetypes=[("视频与音频", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wav *.mp3 *.m4a *.aac *.flac *.ogg"),
                       ("所有文件", "*.*")])
        return Path(path) if path else None
    finally:
        root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_pipeline.py speech", description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--video", "--audio", type=Path, help="视频或录音路径，省略时弹窗选择")
    inputs.add_argument("--list-mics", action="store_true", help="列出 Windows 麦克风编号")
    inputs.add_argument("--mic", type=int, help="按编号使用麦克风，按 Ctrl+C 结束并保存")
    parser.add_argument("--start", type=float, default=0.0, help="文件起始秒数，默认 0")
    parser.add_argument("--end", type=float, help="结束秒数，麦克风模式下为录音时长")
    parser.add_argument("--out", type=Path, help="输出目录，已有同名文件时拒绝覆盖")
    parser.add_argument("--threads", type=int, default=config.performance.speech_threads, help="CPU 线程数，默认 %(default)s")
    words = parser.add_mutually_exclusive_group()
    words.add_argument("--hotwords", type=Path, default=TERMS, help="自定义中文热词文件，每行一个")
    words.add_argument("--no-hotwords", action="store_true", help="关闭滴定热词")
    args = parser.parse_args(argv)
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start 必须是非负秒数")
    if args.end is not None and (not math.isfinite(args.end) or args.end <= args.start):
        parser.error("--end 必须大于 --start")
    if args.threads < 1:
        parser.error("--threads 必须为正整数")
    try:
        source = args.video
        mic = None
        if args.list_mics or args.mic is not None:
            devices = microphones()
            if not devices:
                raise ValueError("没有发现 Windows 音频输入设备，请检查麦克风连接和权限。")
            if args.list_mics:
                for i, name in enumerate(devices):
                    print(i, name)
                return
            if args.mic < 0 or args.mic >= len(devices) or args.start:
                parser.error("请用 --list-mics 查看设备编号，麦克风模式不支持 --start")
            mic = devices[args.mic]
            print(f"麦克风 {mic}。按 Ctrl+C 结束并保存转写。")
        elif source is None:
            source = choose()
            if not source:
                print("已取消选择。")
                return
        transcribe(source, args.start, args.end, args.out, args.threads,
                   None if args.no_hotwords else args.hotwords, mic)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"语音识别失败。{exc}", file=sys.stderr)
        raise SystemExit(1) from None

