# 读片、画框和编码独立于分类。分析每秒运行多少次和导出每秒显示多少帧可以分别设置。
"""综合回放按原片逐帧合成。器材坐标来自原图，动作坐标来自宽 800 的模型输入。"""
from contextlib import contextmanager
import math
import subprocess

from actions import FPS
from actions.view import DARK, MINT, BLUE, GOLD, GRAY, text, font, draw_tracking, instrument_labels
from detection.detector import COLORS, CLASSES
from imageio_ffmpeg import get_ffmpeg_exe
import cv2
import numpy as np
from PIL import Image, ImageDraw

SIZE = (1920, 1080)
PALETTE = dict(zip(CLASSES, COLORS))


# 把渲染后的像素依次写给编码器。退出上下文时关闭输入，让编码器写完文件尾部。
@contextmanager
def encoder(path, rate):
    cmd = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(rate), "-i", "pipe:0",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise OSError("综合视频编码失败")


class Source:
    def __init__(self, cap, start, end, rate):
        self.cap = cap
        self.rate = rate
        self.first = math.ceil(start * rate - 1e-7)
        self.stop = math.ceil(end * rate - 1e-7)
        self.pending = []
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1536 / self.width, 864 / height)
        self.size = round(self.width * scale), round(height * scale)
        if self.first and not cap.set(cv2.CAP_PROP_POS_FRAMES, self.first):
            raise OSError("无法定位原片")

    # 每次 yield 暂停在一帧。动作模型接收宽度为 800 的画面，原片仍可用于高清输出。
    def samples(self):
        j = 0
        for i in range(self.first, self.stop):
            ok, frame = self.cap.read()
            if not ok:
                raise OSError(f"原片第 {i} 帧解码失败")
            main = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            self.pending.append((i, main))
            if i == self.first + round(j * self.rate / FPS):
                self.original = frame
                h = round(frame.shape[0] * 800 / self.width)
                yield i / self.rate, cv2.resize(frame, (800, h), interpolation=cv2.INTER_AREA)
                j += 1


# fraction 表示两次检测之间走过的比例。取值为一半时，位置在两个对应框的中间。
def interpolate(previous, following, fraction):
    # 仅在同一镜头且跟踪编号一致时移动器材框。评分、刻度与动作标签始终取实测结果。
    sample, boxes, scales, action, trail, labels = previous
    if following is None or fraction == 0:
        return previous
    other, next_boxes, *_ = following
    if other["track"]["cut"]:
        return None, [], [], action, trail, labels
    matches = {b["track_id"]: b for b in next_boxes if b.get("track_id") is not None}
    moved = []
    for b in boxes:
        n = matches.get(b.get("track_id"))
        if n and n["label"] == b["label"]:
            poly = np.asarray(b["polygon"])
            target = np.asarray(n["polygon"])
            target = min((np.roll(target, k, axis=0) for k in range(4)),
                         key=lambda p: np.linalg.norm(p - poly))
            poly = poly + fraction * (target - poly)
            b = dict(b, polygon=poly, xyxy=np.r_[poly.min(0), poly.max(0)])
        moved.append(b)
    hands = sample["hands"].copy()
    for hand, goal in zip(hands, other["hands"]):
        if hand.any() and goal.any() and np.linalg.norm(hand[0] - goal[0]) < 0.14:
            hand += fraction * (goal - hand)
    return dict(sample, hands=hands), moved, scales, action, trail, labels


# 把模型状态转换成人能读懂的文字和颜色，修改界面文案可从这里入手。
def panel(state):
    out = Image.new("RGB", SIZE, DARK)
    d = ImageDraw.Draw(out)
    d.rectangle((1536, 0, 1919, 863), fill="#142E44")
    text(d, 1564, 48, "酸碱滴定  /  综合识别", 30, MINT)
    if state:
        _, _, _, action, _, labels = state
        for idx, (label, key) in enumerate([("手物交互基线","baseline"),("常规版","regular"),("谨慎版","strict")]):
            y = 171 + idx * 112
            text(d, 1564, y, label, 25, GRAY)
            text(d, 1564, y+49, action[key], 40, GOLD if action[key]=="待确认" else MINT)
        text(d, 1564, 516, "动作模型置信度", 25, GRAY)
        scores = action["model_scores"]
        for idx, key in enumerate(("持稳","倾倒","摇瓶")):
            y = 572 + 47 * idx
            text(d, 1564, y, key, 28)
            text(d, 1744, y, f"{scores[key]:.1%}" if scores else "—", 29, MINT if key==action["raw"] else GRAY)
        text(d, 1564, 750, "手物配对帧    " + str(action.get("paired","—")), 26)
        text(d, 1564, 804, "器材换向次数    " + str(action.get("rev","—")), 26)
        for i, (label, value) in enumerate(labels):
            y = 902 + i * 68
            text(d, 28, y, label, 30, BLUE)
            value = " ".join(value.split())
            if d.textlength(value, font=font(31)) > 1680:
                value = value[:100]
                while value and d.textlength(value+"…", font=font(31)) > 1680:
                    value = value[:-1]
                value += "…"
            text(d, 202, y, value, 31)
    return out


# 注意绘制坐标与原图大小的对应关系。画框后还要把主画面和信息区域拼到一起。
def render(frame, seconds, state, source_width, background):
    out = background.copy()
    d = ImageDraw.Draw(out)
    text(d, 1564, 103, f"原片  {int(seconds//60):02d}:{seconds%60:05.2f}", 28)
    view = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if state:
        sample, boxes, scales, action, trail, labels = state
        if sample:
            draw_tracking(view, sample, trail, view.width / 800)
        ratio = view.width / source_width
        draw = ImageDraw.Draw(view)
        for box in boxes:
            poly = np.rint(np.asarray(box["polygon"]) * ratio).astype(int)
            draw.polygon(list(map(tuple, poly)), outline=PALETTE[box["label"]], width=3)
        for scale in scales:
            for tick in scale["reference_lines"]:
                draw.line(np.rint(np.asarray(tick).ravel() * ratio).astype(int).tolist(), fill=MINT, width=2)
        instrument_labels(view, boxes, ratio, PALETTE)
    out.paste(view, ((1536-view.width)//2, (864-view.height)//2))
    return out.tobytes()
