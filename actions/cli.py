# 单独运行动作识别的入口。先根据源视频时间取帧，再调用 engine，最后保存每段实验的结果。
"""视频动作识别。常规版与谨慎版同时输出，只用于画面复核。"""

import argparse
from collections import deque
from contextlib import closing, ExitStack
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path

from . import FPS, WINDOW, ROOT

VIDEOS = Path.home() / "Desktop" / "化学实验引导" / "实验操作视频"
CHECKS = (
    ("pour", "酸碱滴定.mp4", 365, 368, "倾倒"),
    ("shake", "酸碱滴定.mp4", 733, 736, "摇瓶"),
    ("wash", "酸碱滴定法测定未知碱浓度.mp4", 46, 49, "避免误报"),
)


def parse(argv):
    parser = argparse.ArgumentParser(prog="run_pipeline.py actions", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--video", type=Path, help="待识别的原视频，省略时弹窗选取")
    group.add_argument(
        "--verify", action="store_true", help="从本机两部教学视频检查倾倒、摇瓶和冲洗干扰"
    )
    parser.add_argument(
        "--video-dir", type=Path, help="验证用原片目录，默认桌面的化学实验引导下的实验操作视频"
    )
    parser.add_argument("--start", type=float, help="起点秒数，默认 0")
    parser.add_argument("--end", type=float, help="终点秒数，不含终点。默认读到视频末尾")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "output" / "actions", help="结果父目录，每次运行创建新子目录"
    )
    parser.add_argument("--no-video", action="store_true", help="只导出逐帧 CSV 和汇总 JSON")
    parser.add_argument("--no-preview", action="store_true", help="关闭识别过程中的画面预览")
    a = parser.parse_args(argv)
    if a.verify and (a.start is not None or a.end is not None):
        parser.error("--verify 使用固定区间，请勿同时设置 --start 或 --end")
    if a.video_dir and not a.verify:
        parser.error("--video-dir 只与 --verify 一起使用")
    a.start = 0.0 if a.start is None else a.start
    if (
        not math.isfinite(a.start)
        or a.start < 0
        or (a.end is not None and (not math.isfinite(a.end) or a.end - a.start < WINDOW / FPS - 1e-7))
    ):
        parser.error(f"起点必须非负，指定区间必须至少 {WINDOW / FPS:g} 秒")
    return a


# 用采样序号计算目标时间，再按原片帧率换算帧号，避免逐次累加四舍五入造成漂移。
def video_frames(path, start, end):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"无法打开视频 {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < FPS:
            raise ValueError(f"需要原视频帧率至少为 {FPS} 帧每秒")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if count > 0 and start * fps >= count:
            raise ValueError("起点超出了视频长度")
        cur = round(start * fps)
        if cur and not cap.set(cv2.CAP_PROP_POS_FRAMES, cur):
            raise OSError("视频无法定位到指定起点")
        j = 0
        while end is None or start + j / FPS < end - 1e-8:
            t = start + j / FPS
            # 例如原片每秒 30 帧，采样每秒 12 帧，相邻两个样本通常跨 2 或 3 个原片帧。
            target = round(t * fps)
            while cur < target:
                if not cap.grab():
                    return
                cur += 1
            ok, frame = cap.read()
            if not ok:
                return
            cur += 1
            yield t, cv2.resize(
                frame, (800, round(frame.shape[0] * 800 / frame.shape[1])), interpolation=cv2.INTER_AREA
            )
            j += 1
    finally:
        cap.release()


# 把实际结果与检查要求对照。没有足够观测时不能仅凭一个标签判定通过。
def passed(expectation, last):
    if expectation == "避免误报":
        return (
            last["regular"] in ("持稳", "待确认")
            and last["strict"] in ("持稳", "待确认")
            and last.get("wash", 0) >= 8
        )
    if expectation == "倾倒":
        return last["regular"] == last["strict"] == "倾倒" and last.get("line", 0) >= 8
    if expectation == "摇瓶":
        return (
            last["regular"] == last["strict"] == "摇瓶"
            and last.get("paired", 0) >= 6
            and last.get("rev", 0) >= 3
        )
    return None


# job 描述要分析的录像区间。看这一层可以找到识别结果、画面和文件之间的对应关系。
def analyze(engine, folder, job, save_video, preview=None):
    name, path, start, end, expected = job
    csv_path = folder / (name + ".csv")
    movie = folder / (name + ".mp4")
    trail = deque(maxlen=WINDOW)
    n = 0
    last = None
    print(f"读取 {path.name}  {start:g} 秒至 {end if end is not None else '结尾'}", flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(closing(video_frames(path, start, end)))
        results = stack.enter_context(closing(engine.stream(stream)))
        out = stack.enter_context(csv_path.open("x", encoding="utf-8-sig", newline=""))
        w = csv.writer(out)
        w.writerow(
            [
                "原片秒数",
                "手物交互基线",
                "常规版",
                "谨慎版",
                "常规依据",
                "谨慎依据",
                "识别手数",
                "关联器材",
                "轨迹候选",
                "手物配对帧",
                "速度相似度",
                "器材换向次数",
                "斜管帧数",
            ]
        )
        encoder = None
        for t, frame, sample, result in results:
            n += 1
            last = result
            track = sample["track"]
            trail.append(track)
            links = " / ".join(f"H{b['tid']}→{b['name']}" for b in sample["links"])
            w.writerow(
                [
                    round(t, 3),
                    result["baseline"],
                    result["regular"],
                    result["strict"],
                    result["reason"],
                    result["strict_reason"],
                    len(track["hands"]),
                    links,
                    track["kind"],
                    *[result.get(key, "") for key in ("paired", "sync", "rev", "line")],
                ]
            )
            if save_video or (preview is not None and preview.active):
                from .view import render, writer

                pixels = render(frame, sample, result, t, trail)
                if save_video:
                    if encoder is None:
                        encoder = stack.enter_context(closing(writer(movie)))
                    encoder.send(pixels)
                if preview is not None and preview.active:
                    preview.show(pixels)
            if n % (FPS * 10) == 0:
                print(f"原片 {t:.2f} 秒  常规版 {last['regular']}  谨慎版 {last['strict']}", flush=True)
    if n < WINDOW:
        raise ValueError(f"区间仅取到 {n} 帧，至少需要 {WINDOW} 帧。请检查起止时间和原片长度")
    if end is not None and n < math.ceil((end - start) * FPS - 1e-7):
        raise ValueError("解码提前结束，请检查视频长度和 --end 参数")
    if save_video:
        import cv2

        check = cv2.VideoCapture(str(movie))
        try:
            if (
                not check.isOpened()
                or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != n
                or not check.read()[0]
            ):
                raise OSError(f"导出视频校验失败 {movie}")
        finally:
            check.release()
    ok = passed(expected, last)
    print(
        f"{name}  {n} 帧  末帧常规版 {last['regular']}  谨慎版 {last['strict']}  {last['strict_reason']}",
        flush=True,
    )
    if expected:
        print(f"预期 {expected}  {'通过' if ok else '未通过，请复核原视频和输出'}", flush=True)
    return dict(
        clip=name,
        source=str(path),
        start=start,
        end=end,
        frames=n,
        valid=n - WINDOW + 1,
        csv=csv_path.name,
        video=movie.name if save_video else None,
        last=last,
        expected=expected,
        passed=ok,
    )


def run(args):
    if args.verify:
        videos = (args.video_dir or VIDEOS).resolve()
        jobs = [(name, videos / file, s, e, expected) for name, file, s, e, expected in CHECKS]
    else:
        source = args.video
        if source is None:
            from detection.video import choose_video

            source = choose_video(title="选择需要做动作识别的视频", initialdir=VIDEOS if VIDEOS.is_dir() else None)
            if source is None:
                print("已取消选取视频。")
                return
        jobs = [("actions", source.resolve(), args.start, args.end, None)]
    for _, path, *_ in jobs:
        if not path.is_file():
            raise FileNotFoundError(f"找不到原片 {path}。请检查视频路径。")
    # 使用单独的模型设置目录，不改实时联动的 YOLO 配置。
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.out.resolve() / ".yolo"))
    from .engine import ActionEngine

    print("正在加载手部关键点、YOLO11n-OBB 和动作分类器。", flush=True)
    engine = ActionEngine()
    folder = args.out.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"结果目录 {folder}", flush=True)
    with ExitStack() as stack:
        preview = None
        if not args.no_preview:
            from .view import ActionPreview

            preview = stack.enter_context(closing(ActionPreview()))
            print("首帧识别完成后打开预览。按 Q、Esc 或关闭窗口可继续后台导出。", flush=True)
        clips = [analyze(engine, folder, job, not args.no_video, preview) for job in jobs]
    ok = all(c["passed"] for c in clips) if args.verify else None
    report = dict(fps=FPS, window=WINDOW, ensemble="six cross-fold checkpoints", passed=ok, clips=clips)
    (folder / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(f"结果已保存到 {folder}", flush=True)
    if args.verify:
        print(f"动作验证通过 {sum(c['passed'] for c in clips)}/{len(clips)}")
        if not ok:
            raise SystemExit(1)


def main(argv=None):
    args = parse(argv)
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise SystemExit(f"动作识别失败。{exc}") from None
