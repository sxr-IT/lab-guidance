# 实时会话的中心。视觉和麦克风各有时间戳，Session 保存近期证据、核对话语并控制提示。
"""摄像头与麦克风同步采集，实时核对滴定话语和器材证据。"""
from lab_config import config
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
from queue import Empty
import sys
import time

ROOT = Path(__file__).resolve().parent
WINDOW = "Lab Guidance - Live"


def parse(argv):
    p = argparse.ArgumentParser(prog="run_pipeline.py live", description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    group.add_argument("--replay", type=Path, help="以原速模拟现场，使用视频原片的画面和音轨")
    p.add_argument("--mic", type=int, help="麦克风编号，现场默认 0，编号见 speech --list-mics")
    p.add_argument("--start", type=float, default=0, help="录像回放起点，单位秒")
    p.add_argument("--end", type=float, help="录像回放终点，单位秒")
    p.add_argument("--detect-fps", type=float, default=config.detection.live_fps, help="每秒最多推理帧数，默认 %(default)s")
    p.add_argument("--out", type=Path, default=ROOT / "output" / "实时核对", help="事件记录目录")
    p.add_argument("--headless", action="store_true", help="仅在终端显示，Ctrl+C 结束")
    p.add_argument("--full", action="store_true", help="同时识别手部动作、轨迹和教学画面文字")
    p.add_argument("--no-refine", action="store_true", help="关闭背景过滤、结构验证和四类容器复判")
    p.add_argument("--speak", action="store_true", help="用 Windows 中文语音播报现场核对提醒")
    args = p.parse_args(argv)
    if args.replay is None and (args.start or args.end is not None):
        p.error("--start 与 --end 仅用于录像回放")
    if args.replay is not None and args.mic is not None:
        p.error("回放使用原片音轨，不能同时指定 --mic")
    if args.camera < 0 or (args.mic is not None and args.mic < 0):
        p.error("设备编号必须为非负整数")
    if not 1.5 <= args.detect_fps <= 15:
        p.error("--detect-fps 请设在 1.5 到 15 之间")
    if not math.isfinite(args.start) or args.start < 0 or (
            args.end is not None and (not math.isfinite(args.end) or args.end <= args.start)):
        p.error("回放的起止秒数无效")
    return args


# self 表示当前这一次运行。历史帧、待核对话语、实验阶段及预测候选都跟随这次会话。
class Session:
    def __init__(self, log, speak=False):
        from guidance.sequence import Procedure
        self.procedure = Procedure()
        from guidance.navigation import Navigation
        self.nav = Navigation()
        self.candidate = None
        self.question = None
        self.voice = None
        if speak:
            from guidance.voice import Voice
            try:
                self.voice = Voice()
            except Exception as exc:
                print(f"语音播报不可用，继续屏幕提示。{exc}", flush=True)
        self.log = log
        self.history = deque(maxlen=480)
        self.pending = deque()
        self.screen = ("等待说话", "等待语音和画面", "—", "—")
        self.draft = ""
        self.draft_until = 0
        self.expire = 0

    # 日志每行是一条独立 JSON 记录，可按 event 字段区分原始输入和推断结果。
    def record(self, kind, **fields):
        self.log.write(json.dumps(dict(event=kind, **fields), ensure_ascii=False) + "\n")
        self.log.flush()

    # 先存画面再处理动作，让本帧的动作判断能取到同一时刻的器材证据。
    def see(self, obs):
        self.history.append(obs)
        self.record("frame", **obs)
        if "strict_action" in obs:
            self.action(obs)

    # 从连续帧形成稳定动作事件，再交给导航模块预测。切镜、时间倒退或长时间中断需要处理旧状态。
    def action(self, row):
        from guidance.sequence import ACTIONS
        t = row["seconds"]
        proc = self.procedure
        if proc.last is not None and (t-proc.last > 300 or t < proc.last-1):
            proc.stage, proc.last = 0, None
            self.nav.issued.clear()
            self.nav.network.boundary()
            self.candidate = None
        proc.observe(row)
        segment = self.nav.observe(row,self.history,proc.stage,ACTIONS)
        if row.get("cut") or (self.candidate and "distribution" in self.candidate
                              and (not self.nav.active or row.get("strict_action") != self.nav.active or (segment and self.candidate["seconds"] < t))):
            self.candidate = None
        if not segment:
            return
        candidate = self.nav.anticipate(segment)
        self.record("video_event", **segment)
        if candidate:
            self.record("prediction", **candidate)
            self.candidate = candidate
    # 根据已识别的步骤查找下一步候选。ready 传递当前证据是否充分，最终播报还要经过验证。
    def forecast(self, key, t, ready):
        item = self.nav.predict(key,t,ready)
        if item:
            self.record("prediction", **item)
            self.candidate = item

    # 决定当前候选是否还适合展示或播报，重点看候选的生效时间和失效条件。
    def present(self, now, finish):
        from guidance.navigation import HINTS
        p = self.candidate
        if not p:
            if self.screen[3].startswith("下一步候选"):
                self.screen = (*self.screen[:3], "—")
            return
        if finish or now-p["seconds"] > 5:
            self.candidate = None
            return
        if now < p["seconds"] or self.pending or self.draft or self.question or (self.screen[3].startswith("请") and now < self.expire):
            return
        title = "下一步候选 " + p["predicted"]
        if not p["eligible"]:
            title += "（待验证）"
        self.screen = (*self.screen[:3], title)
        self.expire = p["seconds"] + 5
        if not self.voice or not p["eligible"] or p.get("sent") or now-p["seconds"]>1.5:
            return
        hint = HINTS[p["predicted"]]
        try:
            if self.voice.say(hint):
                p["sent"] = True
                self.record("prediction_spoken", seconds=now, hint=hint, context=p["context"])
        except Exception as exc:
            self.record("voice_error", reason=str(exc))
            self.voice = None

    # 读取语音队列，把话语的起止时间与画面历史对应。语音到达程序的时刻可能晚于实际说话时刻。
    def update(self, listener, now, finish=False):
        from alignment.match import AFTER, match
        while True:
            try:
                speech = listener.events.get_nowait()
            except Empty:
                break
            if speech["partial"]:
                self.draft = speech["text"]
                self.draft_until = now + 2
                print(f"临时字幕  {speech['text']}", flush=True)
            else:
                self.draft = ""
                self.candidate = None
                self.screen = (speech["text"], "正在核对同期画面", "—", "—")
                self.expire = now + 6
                self.pending.append(speech)
        while self.pending:
            speech = self.pending[0]
            end = speech["end_seconds"]
            # Wait for visual inference that may still be running at the endpoint.
            if not finish and now < end + AFTER + 0.55 and (
                    not self.history or self.history[-1]["seconds"] < end + AFTER):
                break
            self.pending.popleft()
            if self.question and not speech.get("incomplete"):
                import re
                asked,verb = self.question
                self.question = None
                answer = re.sub(r"[，。！!\s]", "", speech["text"])
                if asked <= speech["start_seconds"] <= asked+8 and answer in ("是","确认","对","不是","否","不对"):
                    accepted = answer in ("是","确认","对")
                    self.record("feedback", seconds=end, action=verb, confirmed=accepted)
                    self.screen = (speech["text"], "人工确认" if accepted else "人工否认", verb, "—")
                    self.expire = now+6
                    continue
            self.nav.network.hear(speech,now)
            event = match(speech, self.history)
            meaning = self.procedure.align(speech, self.history)
            if meaning:
                self.record("semantic", **meaning)
                self.candidate = None
                if meaning["status"] == "口述与器材顺序相符":
                    key = meaning["terms"][0]
                    if key == "初读":
                        self.nav.issued.clear()
                    self.nav.network.boundary()
                    self.forecast(key,now,now-end <= 2.5)
                if meaning["reminder"]:
                    event.update(hint=meaning["reminder"], reason=meaning["status"])
                elif meaning["status"] == "证据冲突，请核对动作":
                    self.question = (now,meaning["terms"][0])
                    event.update(status="unconfirmed",reason=meaning["status"],intent=None,
                                 hint="请确认当前动作是否为"+meaning["terms"][0]+"，回答是或否。")
                elif meaning["status"] in ("动作与话语一致", "口述与器材顺序相符"):
                    event.update(status="matched", reason=meaning["status"], intent=meaning["terms"][0])
                    if self.candidate:
                        event["hint"] = None
                else:
                    event.update(status="unconfirmed", reason=meaning["status"], intent=None, hint=None)
            if self.voice and not finish and not self.question and event["hint"] and "请" not in speech["text"]:
                try:
                    if self.voice.say(event["hint"]):
                        self.record("spoken", seconds=round(now, 3), hint=event["hint"])
                except Exception as exc:
                    print(f"播报中断，继续屏幕提示。{exc}", flush=True)
                    self.voice = None
            self.record("decision", decided_seconds=round(now, 3), **event)
            summary = event["reason"]
            if event["intent"]:
                summary += "  " + event["intent"] + "  " + (event["hint"] or "")
            print(f"[{end:.2f}s] {speech['text']}  |  {summary}", flush=True)
            if not self.pending:
                self.screen = (speech["text"], event["reason"], event["intent"] or "—", event["hint"] or "—")
                self.expire = now + 6
        if self.question and now-self.question[0] > 8:
            self.question = None
        self.present(now, finish)
        if now >= self.draft_until:
            self.draft = ""
        if self.expire and now >= self.expire:
            self.screen = ("等待说话", "等待新证据", "—", "—")
            self.expire = 0


# 这条路径负责设备和任务调度。需要完整的动作轨迹时，继续看 live_full.run_full。
def run(args):
    from detection import detector
    import cv2
    from detection.scale_view import annotate_scales
    from alignment.match import observation
    from speech.listen import Listener
    from speech.audio import microphones
    from live_view import panel, fit
    import numpy as np

    replay = args.replay is not None
    mic = None
    if replay:
        args.replay = args.replay.resolve()
        if not args.replay.is_file():
            raise FileNotFoundError(args.replay)
    else:
        devices = microphones()
        idx = args.mic or 0
        if idx >= len(devices):
            raise ValueError("麦克风不可用，请用 speech --list-mics 检查编号和权限。")
        mic = devices[idx]
        print(f"摄像头 {args.camera}，麦克风 {mic}。请使用实验者的近讲麦克风。")
    print("正在加载器材模型、刻度检测和语音识别。", flush=True)
    detector.torch.set_num_threads(config.performance.vision_threads)
    cv2.setNumThreads(1)
    vision_options = detector.options(["--no-refine"] if args.no_refine else [])
    vision = detector.create_detector(vision_options, tracking=True)
    listener = Listener(args.replay, args.start, args.end, mic)

    def detect(t, frame):
        items, scales = detector.analyze_frame(vision, frame)
        obs = observation(t, items, scales)
        marked = None
        if not args.headless:
            image = detector.annotate(frame, items, None, max_width=640)
            annotate_scales(image, frame, scales, t)
            marked = fit(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        return obs, marked

    cap = (cv2.VideoCapture(str(args.replay)) if replay else
           cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY))
    try:
        if not cap.isOpened():
            raise OSError("无法打开录像或摄像头，请检查编号或设备占用。")
        if replay:
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("录像帧率不可用")
            index = math.ceil(rate * args.start)
            if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise OSError("无法跳转到指定时间")
        elif not args.full:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = cap.read()
        if not ok:
            raise OSError("没有可用画面，请检查摄像头或回放起点。")
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jsonl")
        print(f"记录 {path}。按 Q 或 Esc 退出，终端模式按 Ctrl+C。", flush=True)
        with path.open("x", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=2) as pool:
            session = Session(log, speak=args.speak)
            session.record("start", video=str(args.replay) if replay else None,
                           camera=None if replay else args.camera, microphone=mic,
                           time_origin="source_video_start" if replay else "session_start",
                           model=vision.name, detect_fps=args.detect_fps, refinement=vision.refinement is not None,
                           full=args.full)
            if args.full:
                from live_full import run_full
                run_full(args, cap, frame, index if replay else 0, rate if replay else None,
                         session, listener, detect)
                return
            latest = future = None
            next_detect = next_show = 0
            zero = time.monotonic()
            sound = pool.submit(listener.listen, zero)
            try:
                while True:
                    now = time.monotonic() - zero + args.start
                    t = index / rate if replay else now
                    if replay and args.end is not None and t >= args.end:
                        break
                    if replay and t > now:
                        time.sleep(t - now)
                        now = t
                    if sound.done():
                        sound.result()
                    if future is not None and future.done():
                        latest = future.result()
                        session.see(latest[0])
                        future = None
                    if future is None and t + 1e-6 >= next_detect:
                        # 将耗时检测放到工作线程，主循环可以继续处理界面和输入。
                        future = pool.submit(detect, t, frame)
                        next_detect = t + 1 / args.detect_fps
                    session.update(listener, now)
                    if not args.headless and now >= next_show:
                        cv2.imshow(WINDOW, panel(frame, latest, t, session.screen, replay, session.draft))
                        next_show = now + 1 / 25
                        if (cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q"))
                                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                            listener.stop()
                            break
                    ok, frame = cap.read()
                    if not ok:
                        if not replay:
                            raise OSError("摄像头读取中断。")
                        break
                    if replay:
                        index += 1
                if replay and not listener.stopped.is_set():
                    sound.result(timeout=5)
            except KeyboardInterrupt:
                print("正在结束实时核对。")
            finally:
                listener.stop()
                if future is not None:
                    session.see(future.result()[0])
                session.update(listener, args.start + time.monotonic() - zero, finish=True)
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


def main(argv=None):
    args = parse(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"实时核对失败。{exc}") from None

