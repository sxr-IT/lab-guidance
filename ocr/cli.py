# 单独识别教学视频文字的入口。选择视频与输出目录后，进入 timeline 提取带时间范围的文字。
"""从教学视频中提取画面操作文字、原片时间与对应帧。"""
import argparse
import math
from pathlib import Path
from . import ROOT


def choose():
    import tkinter as tk
    from tkinter.filedialog import askopenfilenames
    root = tk.Tk()
    root.withdraw()
    try:
        return [Path(p) for p in askopenfilenames(parent=root,title="选择实验教学视频，可多选",
            filetypes=[("视频文件","*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),("所有文件","*.*")])]
    finally:
        root.destroy()


def directory(base, stem):
    base.mkdir(exist_ok=True, parents=True)
    number = 1
    while True:
        suffix = "" if number==1 else f"_{number}"
        folder = base / (stem + "_画面文字" + suffix)
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def main(argv=None):
    p=argparse.ArgumentParser(prog="run_pipeline.py ocr",description=__doc__)
    p.add_argument("--video",nargs="+",type=Path,help="一个或多个视频文件。省略时弹窗多选")
    p.add_argument("--start",type=float,default=0,help="原片起始秒数")
    p.add_argument("--end",type=float,help="原片结束秒数，不包含该时刻")
    p.add_argument("--out",type=Path,default=ROOT/"output",help="结果父目录，自动为每个视频建独立目录")
    p.add_argument("--detections",type=Path,help="可选的同一视频 detections.json，仅适用于单个视频")
    args=p.parse_args(argv)
    if not math.isfinite(args.start) or args.start<0 or (
            args.end is not None and (not math.isfinite(args.end) or args.end<=args.start)):
        p.error("请检查起止秒数")
    paths=args.video or choose()
    if not paths:
        print("已取消选取视频。")
        return
    if len(paths)>1 and args.detections:
        p.error("关联检测文件时只能选一个视频")
    from .timeline import extract
    errors=[]
    for path in paths:
        try:
            extract(path,directory(args.out.resolve(),path.stem),args.start,args.end,args.detections)
        except (OSError,ValueError,RuntimeError,KeyError) as exc:
            errors.append(f"{path.name}  {exc}")
    if errors:
        raise SystemExit("\n".join(errors))

