# 综合录像入口。原片用于检测和输出，缩小的帧用于动作分析。用视频时间把画面、语音和文字合到一起。
"""在同一原片时间轴上显示器材、动作、语音和教学文字。"""
from lab_config import config
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from datetime import datetime
import json
import math
import os
from pathlib import Path

from actions import FPS, ROOT, WINDOW
from actions.cli import VIDEOS


def parse(argv):
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py all", description=__doc__,
        epilog="单独运行可用 detect、actions、speech、ocr、live、demo 或 train。",
    )
    parser.add_argument("--video", type=Path, help="原视频，省略时弹窗选择")
    parser.add_argument("--start", type=float, default=0, help="起点秒数")
    parser.add_argument("--end", type=float, help="终点秒数，默认到视频末尾")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "综合识别", help="结果父目录")
    parser.add_argument("--no-preview", action="store_true", help="仅导出结果")
    args = parser.parse_args(argv)
    if not math.isfinite(args.start) or args.start < 0 or (
        args.end is not None and (not math.isfinite(args.end) or args.end <= args.start)
    ):
        parser.error("起止秒数无效")
    return args


# 保存上一次画面文字的识别状态，避免每帧都运行一次文字模型。
class ScreenText:
    def __init__(self):
        from ocr.reader import Reader

        self.reader = Reader()
        self.kind = self.signature = None
        self.value = ""

    def read(self, frame):
        from ocr.reader import read_frame
        from ocr.regions import layout, signature, similar
        from ocr.timeline import join_lines, normalize

        kind, mask = layout(frame)
        if not kind:
            self.kind = self.signature = None
            self.value = ""
        else:
            sig = signature(mask)
            if kind != self.kind or not self.value or not similar(self.signature, sig):
                self.value = normalize(join_lines(read_frame(self.reader, frame, kind)))
                self.kind, self.signature = kind, sig
        return self.value


# publish 用于向预览端交付画面。按处理顺序读内部函数时，先看 parallel_frames，再看 draw_group。
def run(args, source, publish=None, keep_alive=None):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.out.resolve() / ".yolo"))
    from actions.engine import ActionEngine
    from combined_view import SIZE, Source, encoder, render, interpolate, panel
    from combined_tracking import CombinedDetector, DisplayTracks
    from alignment.match import observation
    import cv2
    from live import Session
    from speech.listen import Listener
    from speech.audio import RATE

    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    cap = cv2.VideoCapture(str(source))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(rate) or rate < FPS or not (0 < count < math.inf):
            raise ValueError(f"无法读取视频时长或帧率，动作模型需要每秒至少 {FPS} 帧")
        end = min(args.end if args.end is not None else count / rate, count / rate)
    finally:
        cap.release()
    if args.start >= end:
        raise ValueError("起点超出了原片范围")

    print("正在加载器材、动作、语音和文字模型。首帧完成后显示综合画面。", flush=True)
    engine = ActionEngine()
    detector = CombinedDetector(ROOT / "detection" / "weights" / "burette-reference.pt")
    display = DisplayTracks()
    ocr = ScreenText()
    listener = Listener(source, args.start, end)
    if keep_alive is not None:
        # 让最后一批画面先显示完，避免释放模型时阻塞预览线程。
        keep_alive.extend((engine, detector, ocr, listener))
    folder = args.out.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"综合识别结果目录 {folder}", flush=True)
    trail = deque(maxlen=WINDOW)
    audio_elapsed = 0.0
    audio_done = False
    audio_error = None
    total = 0
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(source))
        stack.callback(cap.release)
        video = Source(cap, args.start, end, rate)
        frames = stack.enter_context(closing(video.samples()))
        analysis = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        prediction = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        jobs = deque()

        def analyze_original(original, cut):
            objects, scales = detector.analyze(original, cut)
            return objects, scales, ocr.read(original)

        def prepared_frames():
            last = None
            for t, frame in frames:
                small = frame[::6, ::6]
                cut = last is None or cv2.absdiff(small, last).mean() > 30
                last = small.copy()
                # submit 立刻返回待完成的任务。原片检测和动作特征提取可以同时进行，取结果时再等待。
                job = analysis.submit(analyze_original, video.original, cut)
                group, video.pending = video.pending, []
                yield t, frame, job, group

        def parallel_frames():
            # 预读一个采样间隔，使下一次原图检测可以与本轮动作推理并行。
            prepared = prepared_frames()
            current = next(prepared, None)
            while current is not None:
                t, frame, job, group = current
                current = next(prepared, None)
                jobs.append((job, group))
                yield t, frame

        # stream 是逐帧生成器。这里只建立处理链，后面迭代时才会按需计算下一帧。
        results = stack.enter_context(closing(engine.stream(parallel_frames(), predict_pool=prediction)))
        audio = stack.enter_context(closing(listener.updates()))
        sink = stack.enter_context(encoder(folder / "combined.mp4", rate))
        drawing = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        log = stack.enter_context((folder / "timeline.jsonl").open("x", encoding="utf-8"))
        session = Session(log)
        session.record("start", source=str(source), start=args.start, end=end, fps=FPS,
                       time_origin="source_video_start", coordinate_width=video.width, export_fps=rate)
        previous = None
        exported = 0

        def draw_group(group, prior, following):
            background = panel(prior)
            for offset, (i, main) in enumerate(group):
                state = interpolate(prior, following, offset / len(group))
                pixels = render(main, i/rate, state, video.width, background)
                sink.write(pixels)
                if publish is not None:
                    publish(pixels, rate)

        writing = None
        pending = []

        for t, frame, sample, action in results:
            total += 1
            final = video.first + round(total * rate / FPS) >= video.stop
            # 使用已经到达该帧时刻的音频块。片尾读完选定范围，以便提交最后一句。
            while not audio_done and (final or audio_elapsed + 512 / RATE <= t - args.start):
                try:
                    audio_elapsed = next(audio)
                except StopIteration:
                    audio_done = True
                except (OSError, ValueError) as exc:
                    audio_error = str(exc)
                    audio_done = True
                    print(f"语音不可用，继续处理画面。{exc}", flush=True)
                    session.record("audio_error", seconds=t, reason=audio_error)

            job, decoded = jobs.popleft()
            pending.extend(decoded)
            objects, scales, screen_text = job.result()
            obs = observation(t, objects, scales)
            for item, original in zip(obs["objects"], objects):
                if "tube_review" in original:
                    item["tube_review"] = original["tube_review"]
                    item["review_size"] = original["review_size"]
            obs.update(hand_visible=bool(sample["hands"].any()), cut=bool(sample["track"]["cut"]), action=action["regular"], strict_action=action["strict"],
                       model_action=action["raw"], model_scores=action["model_scores"],
                       action_reason=action["strict_reason"], ocr=screen_text, scales=scales)
            session.see(obs)
            session.update(listener, end if final else t, finish=final)
            voice = session.draft or session.screen[0]
            if audio_error:
                voice = "音轨不可用"
            hint = session.screen[3] if session.screen[3] != "—" else session.screen[1]
            labels = [("临时语音" if session.draft else "最近语音", voice),
                      ("画面文字", screen_text or "未检测到教学文字"), ("实验引导", hint)]
            trail.append(sample["track"])
            boxes = display.update(objects, sample["track"]["cut"], frame, video.width)
            current = sample, boxes, scales, action, tuple(trail), labels
            if previous is not None:
                if writing is not None:
                    writing.result()
                group, pending = pending[:-1], pending[-1:]
                # 绘制一组帧需要前后两次分析结果，这样可以在两次检测之间平滑移动显示框。
                writing = drawing.submit(draw_group, group, previous, current)
                exported += len(group)
            previous = current
            if total % (FPS * 10) == 0:
                print(f"原片 {t:.2f} 秒  动作 {action['regular']}", flush=True)
        if not total:
            raise OSError("所选范围内没有完整视频帧")
        if writing is not None:
            writing.result()
        pending.extend(video.pending)
        draw_group(pending, previous, None)
        exported += len(pending)
    summary = dict(source=str(source), start=args.start, end=end, frames=exported,
                   fps=rate, analysis_frames=total, analysis_fps=FPS, size=SIZE,
                   audio_error=audio_error, video="combined.mp4", timeline="timeline.jsonl")
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"识别完成，共导出 {exported} 帧。结果保存在 {folder}", flush=True)


# 预览时钟和推理时钟分开。预览落后时允许跳过屏幕更新，文件导出仍按原流程写帧。
def preview_export(args, source):
    import detection
    import cv2
    import time
    from actions.view import ActionPreview

    # 小缓冲将每轮推理后集中到达的两三帧均匀显示，预览关闭后后台继续写入全部帧。
    pending = deque(maxlen=config.performance.preview_buffer)
    size = (1280, 720)
    with ThreadPoolExecutor(max_workers=1) as pool, closing(ActionPreview(size)) as preview:
        preview.title = "Lab Guidance - Combined Recognition"

        def publish(pixels, rate):
            if preview.active:
                import numpy as np
                rgb = np.frombuffer(pixels, np.uint8).reshape(1080, 1920, 3)
                small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                pending.append((small.tobytes(), rate, time.monotonic()))

        models = []
        task = pool.submit(run, args, source, publish, models)
        arrivals = deque(maxlen=config.performance.preview_buffer)
        started = False
        next_show = 0
        while preview.active and (not task.done() or pending):
            now = time.monotonic()
            if not started and (len(pending) >= config.performance.preview_start or task.done()):
                started = True
            if started and pending and now >= next_show:
                pixels, rate, arrived = pending.popleft()
                arrivals.append(arrived)
                latest = pending[-1][2] if pending else arrived
                interval = (latest-arrivals[0]) / max(1, len(arrivals)+len(pending)-1)
                delay = interval * max(0.7, min(1.25, 1 + (config.performance.preview_start * 0.75 - len(pending))*0.035))
                next_show = now + (1/rate if task.done() else max(1/rate, min(0.16, delay)))
                preview.show(pixels)
            elif preview.opened:
                if (cv2.waitKey(5) & 255 in (27, ord("q"), ord("Q"))
                        or cv2.getWindowProperty(preview.title, cv2.WND_PROP_VISIBLE) < 1):
                    preview.close()
            else:
                time.sleep(0.01)
        task.result()


def main(argv=None):
    args = parse(argv)
    from detection.video import choose_video

    source = args.video or choose_video("选择需要综合识别的实验视频", VIDEOS if VIDEOS.is_dir() else None)
    if source is None:
        print("已取消选取视频。")
        return
    try:
        if args.no_preview:
            run(args, source)
        else:
            preview_export(args, source)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"综合识别失败。{exc}") from None
