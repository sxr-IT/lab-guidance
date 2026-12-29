# 完整现场模式。采集、语音、器材和动作分别运行，主循环通过队列收集结果。
"""摄像头、器材和动作各用自己的采集时间，推理繁忙时只保留最近的动作窗口。"""
from lab_config import config
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, SimpleQueue
from threading import Condition, Event
import time

from actions import FPS, WINDOW


# 共享的采集状态提供两种读法。预览关心最新帧，动作识别关心连续的一段帧。
class Capture:
    def __init__(self):
        self.lock = Condition()
        self.stop = Event()
        self.latest = None
        self.samples = deque()
        self.epoch = 0
        self.finished = False
        self.motion = None
        self.next_sample = None

    # 新帧带着采集时间一起发布。消费速度跟不上时要限制积压，防止窗口一直播放旧动作。
    def publish(self, t, frame):
        import cv2

        with self.lock:
            if self.finished:
                return
            self.latest = (t, frame)
            if self.next_sample is None:
                self.next_sample = t
            if t + 1e-6 < self.next_sample:
                return
            gap = t - self.next_sample >= 1 / FPS - 1e-6
            if gap or len(self.samples) >= 6:
                # 漏了一个采样点，不能把不连续的帧当作连续动作。
                self.samples.clear()
                self.epoch += 1
                self.motion = None
            if gap:
                self.next_sample = t
            self.next_sample += 1 / FPS
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (800, round(h * 800 / w)), interpolation=cv2.INTER_AREA)
            self.samples.append((t, small))
            self.lock.notify_all()

    # 读取当前最新状态，调用方无需把前面每一帧都处理完。
    def snapshot(self):
        with self.lock:
            return self.latest, self.motion

    # epoch 标记一段连续输入。换段后旧帧不应再参与新动作窗口。
    def segment(self, epoch):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.samples or self.finished or self.epoch != epoch)
                if epoch != self.epoch or not self.samples:
                    return
                frame = self.samples.popleft()
            yield frame

    # 通知等待画面的线程结束。drain 决定退出前是否继续处理剩余样本。
    def finish(self, drain):
        with self.lock:
            self.finished = True
            if not drain:
                self.samples.clear()
            self.lock.notify_all()

    def read(self, cap, first, index, rate, args, zero):
        frame = first
        while not self.stop.is_set():
            if rate is None:
                t = time.monotonic() - zero
            else:
                t = index / rate
                if args.end is not None and t >= args.end:
                    break
                if self.stop.wait(max(0, zero + t - args.start - time.monotonic())):
                    break
            self.publish(t, frame)
            ok, frame = cap.read()
            if not ok:
                if rate is None and not self.stop.is_set():
                    raise OSError("摄像头读取中断")
                break
            index += 1


# 保留一段手部位置、时间和可见性历史。轨迹更新频率与分类器调用频率可以不同。
def track_actions(engine, capture, events, preview, zero, start):
    from actions.view import tracking_view

    with ThreadPoolExecutor(max_workers=1) as predict_pool:
        while True:
            with capture.lock:
                capture.lock.wait_for(lambda: capture.samples or capture.finished)
                if not capture.samples:
                    return
                epoch = capture.epoch
            trail, times, hands = (deque(maxlen=WINDOW) for _ in range(3))
            decision = None
            interrupted = True
            frames = capture.segment(epoch)
            for t, frame, sample, action in engine.stream(frames, predict_pool=predict_pool, classify_every=config.actions.live_stride):
                times.append(t)
                hands.append(bool(sample["hands"].any()))
                trail.append(sample["track"])
                interrupted |= bool(sample["track"]["cut"])
                decided = action is not None and action["model_scores"] is not None
                if decided:
                    decision = dict(start_seconds=round(times[0], 3), seconds=round(t, 3),
                                    cut=interrupted, frames=len(times), hand_frames=sum(hands), baseline=action["baseline"],
                                    action=action["regular"], strict_action=action["strict"],
                                    model_action=action["raw"], model_scores=action["model_scores"],
                                    reason=action["strict_reason"])
                marked = tracking_view(frame, sample, trail, 478, 300) if preview else None
                with capture.lock:
                    if capture.epoch != epoch:
                        continue
                    capture.motion = (t, marked, len(times), decision)
                delivered = round(start + time.monotonic() - zero, 3)
                events.put(("track", dict(seconds=round(t, 3), delivered_seconds=delivered)))
                if decided:
                    events.put(("action", dict(delivered_seconds=delivered, **decision)))
                    interrupted = False


# zero 是多个任务共用的时间基准，方便把同一时刻的语音、动作和器材放在一起比较。
def run_full(args, cap, first, index, rate, session, listener, detect):
    import cv2
    from actions.engine import ActionEngine
    from combined import ScreenText
    from live import WINDOW as TITLE
    from live_view import full_panel

    print("正在加载手部、动作和教学文字模型。", flush=True)
    engine = ActionEngine()
    reader = ScreenText()

    def read_instruments(t, frame):
        obs, marked = detect(t, frame)
        obs["ocr"] = reader.read(frame)
        return obs, marked

    capture = Capture()
    recent = instrument_job = None
    # 生产者把结果放入队列，主循环取出后统一更新会话，减少多个线程同时修改状态的机会。
    events = SimpleQueue()

    def log_updates():
        while True:
            try:
                kind, fields = events.get_nowait()
            except Empty:
                return
            if kind == "action":
                session.action(fields)
            session.record(kind, **fields)

    # 完成两种尺寸的首次 YOLO 初始化，再让采集时钟和麦克风同时起步。
    import numpy as np
    engine.full.predict(np.zeros((round(first.shape[0] * 800 / first.shape[1]), 800, 3), np.uint8))
    engine.small.predict(np.zeros((320, 320, 3), np.uint8))
    next_detect = next_show = 0.
    if not args.headless:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 1200, 650)
    with ThreadPoolExecutor(max_workers=4) as pool:
        # 模型初始化可能耗时，摄像头的首帧应在启动时钟前重新读取。
        if rate is None:
            ok, first = cap.read()
            if not ok:
                raise OSError("没有收到摄像头画面")
        zero = time.monotonic()
        video = pool.submit(capture.read, cap, first, index, rate, args, zero)
        sound = pool.submit(listener.listen, zero)
        tracker = pool.submit(track_actions, engine, capture, events, not args.headless, zero, args.start)
        ended = False
        try:
            while True:
                latest, motion = capture.snapshot()
                now = args.start + time.monotonic() - zero
                if sound.done():
                    sound.result()
                if instrument_job is not None and instrument_job.done():
                    recent = instrument_job.result()
                    session.see(recent[0])
                    instrument_job = None
                if tracker.done():
                    tracker.result()
                log_updates()
                if latest is not None:
                    t, frame = latest
                    if instrument_job is None and t >= next_detect:
                        instrument_job = pool.submit(read_instruments, t, frame)
                        next_detect = t + 1 / args.detect_fps
                    session.update(listener, now)
                    if not args.headless and now >= next_show:
                        pixels = full_panel(frame, t, recent, motion, session)
                        cv2.imshow(TITLE, pixels)
                        next_show = now + config.performance.live_refresh_ms / 1000
                        if (cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q"))
                                or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1):
                            break
                if video.done():
                    video.result()
                    ended = True
                    if rate is not None:
                        sound.result(timeout=10)
                    break
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            capture.stop.set()
            capture.finish(drain=ended)
            listener.stop()
            if not args.headless:
                cv2.destroyAllWindows()
            if instrument_job is not None:
                session.see(instrument_job.result()[0])
            tracker.result()
            log_updates()
            sound.result()
            session.update(listener, args.start + time.monotonic() - zero, finish=True)
