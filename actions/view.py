# 把算法中间量画出来，便于逐帧检查手部关键点、器材框和运动轨迹是否匹配。
"""生成当前时刻的动作回放，画面始终只使用已观察到的帧。"""

from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import write_frames
from . import FPS

DARK = "#091E30"
MINT = "#52E7C1"
GOLD = "#FFBA64"
BLUE = "#8BC5FF"
WHITE = "#F2F8FF"
GRAY = "#B6CBDD"
FRAME_SIZE = (1280, 720)


# 管理预览窗口的更新和关闭，将显示逻辑从动作分类器中分离。
class ActionPreview:
    title = "Lab Guidance - Action Recognition"

    def __init__(self, size=FRAME_SIZE):
        self.size = size
        self.active = True
        self.opened = False

    def show(self, pixels):
        import cv2

        if not self.active:
            return
        try:
            if not self.opened:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
                self.opened = True
                cv2.resizeWindow(self.title, self.size[0] * 3 // 4, self.size[1] * 3 // 4)
            elif cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self.close()
                return
            width, height = self.size
            rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
            cv2.imshow(self.title, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                self.close()
        except cv2.error as exc:
            print(f"预览已关闭，识别与导出继续。窗口信息：{exc}", flush=True)
            self.close()

    def close(self):
        import cv2

        self.active = False
        if self.opened:
            self.opened = False
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass  # 用户可能已点击窗口上的关闭按钮。


@lru_cache(None)
def font(size):
    return ImageFont.truetype("msyhbd.ttc", size)


def text(draw, x, y, title, size, color=WHITE):
    draw.text((x, y), title, font=font(size), anchor="lm", fill=color)


def line(draw, points, color, width=3):
    pts = list(map(tuple, np.rint(points).astype(int)))
    if len(pts) > 1:
        draw.line(pts, fill=DARK, width=width + 2, joint="curve")
        draw.line(pts, fill=color, width=width, joint="curve")


# 整理器材名称等显示信息，可与手部配对结果交叉检查。
def instrument_labels(view, boxes, ratio, colors=None):
    draw = ImageDraw.Draw(view)
    face = font(23 if colors else 19)
    height = 34 if colors else 27
    placed = []
    labels = []
    for box in sorted(boxes, key=lambda b: b["xyxy"][0]):
        name = box["name"]
        original = box.get("vessel", {}).get("original_name", name)
        caption = f"{original} {box['score']:.2f}"
        if box.get("gap"):
            caption = f"{original} 跟踪"
        if original != name:
            caption += f" → {name}"
        if colors and box.get("track_id") is not None:
            caption += f"  #{box['track_id']}"
        width = int(np.ceil(draw.textlength(caption, font=face))) + 10
        x1, y1, x2, y2 = np.rint(np.array(box["xyxy"]) * ratio).astype(int)
        cx = (x1 + x2) // 2
        left = max(0, min(cx - width // 2, view.width - width))
        # 比较框上方和下方的位置，优先就近放置，密集时向外错行。
        best_overlap = None
        for row in range(view.height // height + 1):
            offset = 5 + row * (height + 3)
            for above in (True, False):
                y = y1 - offset - height if above else y2 + offset
                top = max(0, min(y, view.height - height))
                right, bottom = left + width, top + height
                overlap = sum(max(0, min(right, r) - max(left, l)) *
                              max(0, min(bottom, b) - max(top, t))
                              for l, t, r, b in placed)
                if best_overlap is None or overlap < best_overlap:
                    best_overlap = overlap
                    rect = (left, top, right, bottom)
                    leader = (cx, y1 if above else y2, cx, bottom if above else top)
                if best_overlap == 0:
                    break
            if best_overlap == 0:
                break
        placed.append(rect)
        labels.append((rect, caption, colors[box["label"]] if colors else BLUE))
        draw.line(leader, fill=DARK, width=3)
        draw.line(leader, fill=BLUE, width=1)
    for rect, caption, color in labels:
        draw.rounded_rectangle(rect, radius=4, fill=color if colors else DARK, outline=color)
        draw.text((rect[0] + 5, rect[1] + height // 2), caption,
                  font=face, anchor="lm", fill=DARK if colors else WHITE)


# 准备轨迹视图，重点检查切镜后旧轨迹是否还残留。
def tracking_view(frame, sample, trail, w, h):
    ratio = min(w / 800, h / frame.shape[0])
    view = Image.fromarray(frame[:, :, ::-1]).resize((round(800 * ratio), round(frame.shape[0] * ratio)))
    draw_tracking(view, sample, trail, ratio)
    return view


# 在画面上绘制追踪线索。绘制前要把手的坐标与当前显示尺寸对应。
def draw_tracking(view, sample, trail, ratio):
    o = ImageDraw.Draw(view)
    track = sample["track"]
    for box in sample.get("instruments", []):
        poly = np.array(box["polygon"]) * ratio
        line(o, np.vstack([poly, poly[0]]), BLUE, 2)
    for scale in sample.get("scales", []):
        for tick in scale["reference_lines"]:
            line(o, np.array(tick).reshape(2, 2) * ratio, MINT, 2)
    for hand in sample["hands"]:
        if not hand.any():
            continue
        pts = hand * 800 * ratio
        for chain in [
            [0, 1, 2, 3, 4],
            [0, 5, 6, 7, 8],
            [5, 9, 10, 11, 12],
            [9, 13, 14, 15, 16],
            [13, 17, 18, 19, 20],
            [17, 0],
        ]:
            line(o, pts[chain], MINT, 2)
        for x, y in pts:
            o.ellipse((x - 2, y - 2, x + 2, y + 2), fill=MINT, outline=DARK)
    if track["line"]:
        line(o, np.array(track["line"]) * ratio, BLUE, 5)
    if track["box"]:
        poly = np.array(track["box"]) * ratio
        line(o, np.vstack([poly, poly[0]]), GOLD)
        path = [poly.mean(0)]
        for t in reversed(trail):
            if t["v"] is None:
                break
            path.append(path[-1] - ratio * np.array(t["v"]))
        line(o, path, GOLD, 4)
    if track["palm"]:
        path = []
        for t in reversed(trail):
            if not t["palm"]:
                break
            p = np.array(t["palm"]) * ratio
            if path and np.linalg.norm(path[-1] - p) > 0.7 * t["size"] * ratio:
                break
            path.append(p)
            if t["cut"]:
                break
        line(o, path, MINT, 4)
    if sample.get("instruments"):
        instrument_labels(view, sample["instruments"], ratio)


# 将单帧图像、动作判断与辅助信息组成预览或输出帧。
def render(frame, sample, result, seconds, trail, captions=None):
    out = Image.new("RGB", FRAME_SIZE, DARK)
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, 1279, 6), fill=MINT)
    heading = "酸碱滴定   /   综合识别" if captions is not None else "酸碱滴定   /   手物交互与运动轨迹"
    text(d, 26, 49, heading, 35)
    text(d, 937, 49, f"原片   {int(seconds//60):02d}:{seconds%60:05.2f}", 28, MINT)
    w, h = 896, 504
    view = tracking_view(frame, sample, trail, w, h)
    out.paste(view, ((w - view.width) // 2, 92 + (h - view.height) // 2))
    d.rectangle((896, 92, 1280, 595), fill="#142E44")
    for idx, (label, key) in enumerate(
        [("手物交互基线", "baseline"), ("常规版", "regular"), ("谨慎版", "strict")]
    ):
        y = 116 + idx * 90 if captions is not None else 127 + idx * 128
        value_y = y + (36 if captions is not None else 56)
        rule_y = y + (66 if captions is not None else 90)
        text(d, 922, y, label, 23, GRAY)
        text(d, 922, value_y, result[key], 39, GOLD if result[key] == "待确认" else MINT)
        d.line((920, rule_y, 1250, rule_y), fill="#36516A")
    if captions is not None:
        text(d, 920, 390, "动作模型置信度", 23, GRAY)
        scores = result.get("model_scores")
        for idx, name in enumerate(("持稳", "倾倒", "摇瓶")):
            x = 920 + idx * 116
            text(d, x, 430, name, 22)
            value = f"{scores[name]:.1%}" if scores is not None else "—"
            color = MINT if name == result["raw"] else WHITE
            text(d, x, 467, value, 26, color)
        d.line((920, 491, 1250, 491), fill="#36516A")
    text(d, 920, 519, "手物配对帧    " + str(result.get("paired", "—")), 22)
    text(d, 920, 562, "器材换向次数    " + str(result.get("rev", "—")), 22)
    if captions is not None:
        for row, (label, value) in enumerate(captions):
            y = 615 + row * 40
            text(d, 22, y, label, 22, BLUE)
            value = " ".join(value.split())
            if d.textlength(value, font=font(23)) > 1100:
                while value and d.textlength(value + "…", font=font(23)) > 1100:
                    value = value[:-1]
                value += "…"
            text(d, 154, y, value, 23)
        return out.tobytes()
    text(d, 25, 631, "掌心", 23, MINT)
    text(d, 116, 631, "器材", 23, GOLD)
    text(d, 205, 631, "斜管候选", 23, BLUE)
    links = "   ".join(f"H{b['tid']} {b['name']}" for b in sample["links"])
    text(d, 396, 631, links or "当前无手物配对", 23, GRAY)
    why = result["strict_reason"] if result["regular"] != result["strict"] else result["reason"]
    text(d, 25, 684, why, 25)
    return out.tobytes()


# 集中处理视频写入格式、尺寸和播放速度。
def writer(path):
    encoder = write_frames(
        str(path),
        FRAME_SIZE,
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-preset", "veryfast", "-crf", "19", "-movflags", "+faststart"],
        ffmpeg_log_level="error",
    )
    encoder.send(None)
    return encoder
