# 单独目标检测的视频入口。读入原片、选择推理时刻、绘制并编码，另存检测数据便于复查。
"""选择本地视频，检测器材与刻度线，导出 MP4 和原片坐标。"""
from lab_config import config
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from .instruments import add_options

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="摄像头、关键帧和短片演示请运行 run_pipeline.py demo --help。",
    )
    parser.add_argument("--video", type=Path, help="输入文件。省略时弹出文件选择框")
    parser.add_argument("--output", type=Path, help="指定输出 MP4 路径，检测 JSON 保存到同一位置")
    parser.add_argument("--start", type=float, default=0, help="开始时间，单位为秒")
    parser.add_argument("--end", type=float, help="结束时间，单位为秒，默认处理到视频末尾")
    parser.add_argument("--detect-fps", type=float, default=config.detection.video_fps, help="每秒推理次数，默认 %(default)s")
    parser.add_argument("--every-frame", action="store_true", help="逐帧推理")
    add_options(parser)
    parser.add_argument("--threshold", type=float, help=f"检测阈值，YOLO 默认 {config.detection.confidence}，DINO 默认 0.30")
    parser.add_argument("--scale-only", action="store_true", help="仅分析刻度线，按采样频率生成复核视频")
    parser.add_argument("--ocr", action="store_true", help="导出后识别画面操作文字并关联原片检测帧")
    parser.add_argument("--speech", action="store_true", help="视频导出后识别同一时间范围的语音")
    parser.add_argument("--no-preview", action="store_true", help="仅导出视频，不打开过程预览")
    args = parser.parse_args(argv)
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start 必须为非负数")
    if args.end is not None and (not math.isfinite(args.end) or args.end <= args.start):
        parser.error("--end 必须大于 --start")
    if not math.isfinite(args.detect_fps) or args.detect_fps <= 0:
        parser.error("--detect-fps 必须大于 0")
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold 必须在 0 和 1 之间")
    return args


def choose_video(title="选择需要做目标检测的视频", initialdir=None):
    import tkinter as tk
    from tkinter import filedialog

    window = tk.Tk()
    window.withdraw()
    window.attributes("-topmost", True)
    try:
        picked = filedialog.askopenfilename(
            parent=window,
            title=title,
            initialdir=initialdir,
            filetypes=[("视频文件", "*.mp4 *.mov *.avi *.mkv *.m4v *.webm"), ("所有文件", "*.*")],
        )
    finally:
        window.destroy()
    return Path(picked) if picked else None


# 由输入文件和运行模式确定输出位置，视频负责展示，报告用于后续程序读取。
def output_paths(requested, source, scale_only=False):
    if requested is not None:
        video = requested.expanduser().resolve()
        if video.suffix.lower() != ".mp4":
            raise ValueError("输出文件应使用 .mp4 扩展名")
        report = video.with_suffix(".json")
        for path in (video, report):
            if path.exists():
                raise FileExistsError(f"输出文件已存在，请更换文件名。{path}")
        return video, report, None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "刻度识别" if scale_only else "目标检测"
    stem = f"{source.stem}_{suffix}"
    number = 1
    while True:
        name = stem if number == 1 else f"{stem}_{number}"
        directory = OUTPUT_DIR / name
        try:
            directory.mkdir()
        except FileExistsError:
            number += 1
            continue
        return directory / f"{stem}.mp4", directory / "detections.json", directory


# detect_fps 决定每秒重新检测几次。阅读循环时区分需要推理的帧和只需要写入视频的帧。
def export_video(source, output, report, args, publish_frame=None):
    import cv2
    from PIL import Image
    from .scale import detect_scales
    from .scale_view import annotate_scales, show_unavailable
    from imageio_ffmpeg import get_ffmpeg_exe

    cap = cv2.VideoCapture(str(source))
    temporary = None
    temporary_report = None
    encoder = None
    try:
        if not cap.isOpened():
            raise OSError(f"无法打开视频 {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise OSError("无法读取输入视频帧率")

        first = math.ceil(args.start * fps)
        stop = math.ceil(args.end * fps) if args.end is not None else None
        if total > 0:
            stop = min(stop, total) if stop is not None else total
        if stop is not None and first >= stop:
            raise ValueError("选择的时间范围内没有视频帧")
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise OSError("视频无法定位到指定开始时间")

        detector = None
        if not args.scale_only:
            from .detector import create_detector, analyze_frame, annotate, torch

            torch.set_num_threads(config.performance.detection_threads)
            detector = create_detector(args)
            print(f"检测模型 {detector.name}", flush=True)
        interval = 1 if args.every_frame else max(1, round(fps / args.detect_fps))
        export_fps = fps / interval if args.scale_only else fps
        device = "OpenCV CPU" if args.scale_only else detector.device
        print(f"输入 {source}\n输出 {output}\n设备 {device}，每 {interval} 帧分析一次", flush=True)

        ffmpeg = get_ffmpeg_exe()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".encoding-", suffix=".mp4", delete=False) as file:
            temporary = Path(file.name)

        count = 0
        records = []
        items = []
        last_sample = None
        panel = None
        exported = 0
        while stop is None or first + count < stop:
            if args.scale_only and count % interval:
                if not cap.grab():
                    if stop is not None and first + count + 1 < stop:
                        raise OSError(f"第 {first + count} 帧无法解码")
                    break
                count += 1
                continue

            ok, frame = cap.read()
            if not ok:
                if count == 0 or (stop is not None and first + count + 1 < stop):
                    raise OSError(f"第 {first + count} 帧无法解码，请检查源文件")
                break

            source_frame_index = first + count
            source_time_seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(source_time_seconds) or (
                source_time_seconds <= 0 and source_frame_index > 0
            ):
                source_time_seconds = source_frame_index / fps

            sampled = count % interval == 0
            if sampled:
                if detector is None:
                    scales = detect_scales(frame)
                else:
                    items, scales = analyze_frame(detector, frame)
                frame_height, frame_width = frame.shape[:2]
                records.append({
                    "source_frame_index": source_frame_index,
                    "source_time_seconds": round(source_time_seconds, 6),
                    "detections": items,
                    "scales": scales,
                })
                last_sample = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA) if interval > 1 and not args.scale_only else None
            elif (items or panel) and last_sample is not None:
                small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
                if cv2.absdiff(last_sample, small).mean() > 32:
                    items = []
                    panel = None

            if args.scale_only:
                width = min(1280, frame_width)
                height = max(1, round(frame_height * width / frame_width))
                view = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                image = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            else:
                image = annotate(frame, items, None, max_width=1280)
            if sampled:
                panel = annotate_scales(image, frame, scales, source_time_seconds)
                if args.scale_only and not scales:
                    show_unavailable(image, source_time_seconds)
            elif panel:
                # 两次采样间仅显示带时间戳的原始局部，避免将旧刻线画到移动的管身上。
                image.paste(*panel)
            if encoder is None:
                width, height = image.size
                command = [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
                    "-framerate", str(export_fps), "-i", "pipe:0",
                    "-ss", f"{first / fps:.9f}", "-i", str(source),
                    "-map", "0:v:0", "-map", "1:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-af", "apad", "-shortest", "-movflags", "+faststart", str(temporary),
                ]
                encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
            encoder.stdin.write(image.tobytes())# 把带框画面送给视频编码器
            count += 1
            exported += 1
            if publish_frame is not None:
                total_frames = stop - first if stop is not None else None
                publish_frame((image, source_time_seconds, count, total_frames, len(items), len(scales) if panel or sampled else 0))

            if exported == 1 or exported % max(1, round(export_fps * 5)) == 0 or first + count == stop:
                total_display = str(stop - first) if stop is not None else "未知"
                print(f"原片进度 {count}/{total_display} 帧，已分析 {len(records)} 帧", flush=True)

        if encoder is None:
            raise OSError("视频没有可导出的画面")
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise OSError("FFmpeg 编码失败")
        if not temporary.stat().st_size:
            raise OSError("未生成可用的视频")
        evidence = {
            "schema_version": 3,
            "source_video": str(source),
            "time_origin": "source_video_start",
            "source_fps": fps,
            "source_width": frame_width,
            "source_height": frame_height,
            "model": None if args.scale_only else detector.name,
            "score_threshold": None if args.scale_only else args.threshold,
            "scale_method": "OpenCV periodic strokes",
            "scale_coordinates": "source_pixels_xyxy",
            "export_fps": export_fps,
            "inference_interval_frames": interval,
            "exported_frame_count": exported,
            "frames": records,
        }
        if detector is not None and hasattr(detector, "weights"):
            evidence.update(weights=str(detector.weights), imgsz=detector.size, tracker="ByteTrack",
                            scale_threshold=detector.candidate_threshold, refinement=detector.refinement is not None)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=report.parent,
            prefix=".detections-", suffix=".json", delete=False,
        ) as file:
            temporary_report = Path(file.name)
            json.dump(evidence, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary_report.rename(report)
        try:
            temporary.rename(output)
        except OSError:
            report.unlink()
            raise
        print(f"\n导出完成，共 {exported} 帧。\n视频 {output}\n检测记录 {report}", flush=True)
    finally:
        cap.release()
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if encoder is not None and encoder.stdin is not None and not encoder.stdin.closed:
            try:
                encoder.stdin.close()
            except BrokenPipeError:
                pass
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if temporary_report is not None:
            temporary_report.unlink(missing_ok=True)


# 耗时的检测和编码放到后台，前台使用最新可用帧刷新窗口。
def export_with_preview(source, output, report, args):
    import tkinter as tk
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from tkinter import ttk

    from PIL import ImageTk

    try:
        window = tk.Tk()
    except tk.TclError as error:
        print(f"无法打开预览窗口，继续导出。{error}", flush=True)
        export_video(source, output, report, args)
        return

    window.title("器材与刻度识别 · 过程预览")
    width = min(1120, window.winfo_screenwidth() - 100)
    height = min(650, window.winfo_screenheight() - 180)
    window.geometry(f"{width}x{height + 90}")
    window.minsize(480, 360)
    panel = ttk.Frame(window, padding=12)
    panel.pack(fill="both", expand=True)
    status = ttk.Label(panel, text="正在分析首帧，完成后开始显示。", font=("Microsoft YaHei UI", 11))
    status.pack(fill="x", pady=(0, 8))
    ttk.Button(panel, text="关闭预览，继续导出", command=window.destroy).pack(side="bottom", pady=(8, 0))
    canvas = tk.Canvas(panel, bg="#182432", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas_image = canvas.create_image(0, 0, anchor="center")
    window.bind("<Escape>", lambda event: window.destroy())

    # 预览只取最新一帧。窗口缩放或关闭都不会阻塞后台推理与编码。
    frames = deque(maxlen=1)
    shown = None
    photo = None
    preview_size = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(export_video, source, output, report, args, frames.append)

        def refresh():
            nonlocal shown, photo, preview_size
            if task.done():
                window.destroy()
                return
            size = (canvas.winfo_width(), canvas.winfo_height())
            if frames and min(size) > 1:
                latest = frames[-1]
                if latest is not shown or size != preview_size:
                    frame, seconds, count, total, boxes, scale_count = latest
                    image = frame.copy()
                    image.thumbnail(size)
                    photo = ImageTk.PhotoImage(image, master=window)
                    canvas.itemconfigure(canvas_image, image=photo)
                    canvas.coords(canvas_image, size[0] // 2, size[1] // 2)
                    timestamp = f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"
                    position = f"{count}/{total}" if total is not None else str(count)
                    status.configure(text=f"原片 {timestamp}    已处理 {position} 帧    器材框 {boxes}    刻度组 {scale_count}")
                    shown = latest
                    preview_size = size
            window.after(33, refresh)

        window.after(0, refresh)
        window.mainloop()
        task.result()


def main(argv=None):
    args = parse_args(argv)
    source = args.video if args.video is not None else choose_video()
    if source is None:
        print("已取消选取视频。")
        return
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入文件 {source}")
    output, report, reserved_dir = output_paths(args.output, source, args.scale_only)
    export = export_video if args.no_preview else export_with_preview
    try:
        export(source, output, report, args)
        if args.ocr:
            from ocr.timeline import extract

            text_out = reserved_dir / "ocr" if reserved_dir else output.with_name(output.stem + "_画面文字")
            try:
                extract(source, text_out, args.start, args.end, report)
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"视觉结果已保留，画面文字识别失败。{exc}") from exc
        if args.speech:
            from speech.recognize import transcribe

            try:
                transcribe(source, args.start, args.end, out=reserved_dir or output.with_name(output.stem + "_语音识别"))
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                raise ValueError(f"视觉结果已保留，语音识别失败。{exc}") from exc
    except BaseException:
        if reserved_dir is not None and not any(reserved_dir.iterdir()):
            reserved_dir.rmdir()
        raise


def cli(argv=None):
    try:
        main(argv)
    except (OSError, ValueError) as exc:
        print(f"处理失败。{exc}", file=sys.stderr)
        raise SystemExit(1)
