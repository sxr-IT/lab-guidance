# 实时语音与视频时间对齐。识别在后台进行，主会话通过事件队列接收结果。
"""从麦克风持续收取音频。在停顿前发临时字幕，停顿后才提交整句话。"""
from lab_config import config
import re
from queue import Queue
from threading import Event
from time import monotonic

import numpy as np

from .audio import RATE, pcm_reader
from .recognize import TERMS, engines


class Listener:
    def __init__(self, source=None, start=0, end=None, mic=None):
        self.vad, self.asr, self.fixes = engines(config.performance.listening_threads, TERMS, live=True)
        self.source, self.start, self.end, self.mic = source, start, end, mic
        self.events = Queue()
        self.stopped = Event()
        self.process = None

    def connect(self, proc):
        self.process = proc
        if self.stopped.is_set():
            proc.terminate()

    def stop(self):
        self.stopped.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    # 区分预览文本、完整定稿和被中断的片段。只有语义完整的内容才适合触发步骤判断。
    def emit(self, speech, base, count, partial, incomplete=False):
        samples = np.asarray(speech.samples, dtype=np.float32)
        if samples.size < 0.15 * RATE:
            return
        stream = self.asr.create_stream()
        stream.accept_waveform(RATE, samples)
        self.asr.decode_stream(stream)
        raw = stream.result.text.strip()
        if not re.search(r"\w", raw):
            return
        text = raw
        for src, dst in self.fixes.items():
            text = text.replace(src, dst)
        self.events.put(dict(start_seconds=round(base + speech.start / RATE, 3),
                             end_seconds=round(base + min(count, speech.start + len(samples)) / RATE, 3),
                             raw_text=raw, text=text, partial=partial, incomplete=incomplete))

    def listen(self, zero):
        for _ in self.updates(zero):
            pass

    # 每处理一块声音就交还进度，录像回放可以据此让音频进度跟随视频时间。
    def updates(self, zero=None):
        """逐块识别音频。传入时钟时按墙钟回放，否则由调用者按原片时间推进。"""
        count, last_partial = 0, 0
        base = self.start
        try:
            with pcm_reader(self.source, self.start, self.end, self.mic, on_open=self.connect) as audio:
                while not self.stopped.is_set():
                    buf = audio.read(1024)
                    if not buf:
                        break
                    wave = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
                    if self.source is None and not count:
                        # Estimate the first audio sample's capture time on the camera clock.
                        base = max(0.0, monotonic() - zero - len(wave) / RATE)
                    count += len(wave)
                    if self.source is not None and zero is not None:
                        self.stopped.wait(max(0, zero + count / RATE - monotonic()))
                    if self.stopped.is_set():
                        break
                    self.vad.accept_waveform(wave)
                    while not self.vad.empty():
                        self.emit(self.vad.front, base, count, False)
                        self.vad.pop()
                        last_partial = count
                    if self.vad.is_speech_detected() and count - last_partial >= RATE * config.speech.partial_interval:
                        part = self.vad.current_segment
                        if count - part.start >= RATE * 0.38:
                            self.emit(part, base, count, True)
                            last_partial = count
                    yield count / RATE
        except (OSError, ValueError):
            if self.stopped.is_set():
                return
            raise
        if self.stopped.is_set():
            return
        if not count:
            raise ValueError("没有收到音频，请检查麦克风或原视频音轨。")
        # 输入结束时取出缓冲区剩余的人声。末尾可能只说了一半，所以要标记未完成。
        self.vad.flush()
        while not self.vad.empty():
            self.emit(self.vad.front, base, count, False, incomplete=True)
            self.vad.pop()
        if self.source is None:
            raise ValueError("麦克风连接中断，请重新检查输入设备。")

