# 将现场状态画到预览窗口。界面刷新使用已有结果，识别阈值在算法和配置模块中设置。
"""实时预览。最新画面和推理帧分别显示，避免把旧框叠加在新画面上。"""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from detection.scale_view import font
from speech.recognize import clock


# 将画面适配显示尺寸，注意图像数组通常按高、宽排列，而缩放函数接收宽、高。
def fit(frame):
    h, w = frame.shape[:2]
    ratio = min(640 / w, 360 / h)
    small = cv2.resize(frame, (round(w*ratio), round(h*ratio)))
    top, left = (360-small.shape[0])//2, (640-small.shape[1])//2
    canvas = np.zeros((360, 640, 3), np.uint8)
    canvas[top:top+small.shape[0], left:left+small.shape[1]] = small
    return canvas


# 组合基础现场模式的器材、话语和提醒内容。
def panel(frame, result, now, status, replay, draft=""):
    view = Image.new("RGB", (1280, 648), "#101d30")
    draw = ImageDraw.Draw(view)
    view.paste(Image.fromarray(cv2.cvtColor(fit(frame), cv2.COLOR_BGR2RGB)), (0, 46))
    draw.text((18, 8), ("录像回放" if replay else "摄像头") + "   " + clock(now),
              font=font(22), fill="#e7effc")
    caption = "正在检测"
    if result:
        obs, marked = result
        view.paste(Image.fromarray(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)), (640, 46))
        caption = "最近检测   " + clock(obs["seconds"])
    draw.text((660, 8), caption, font=font(22), fill="#74dbd4")
    draw.text((1100, 10), "Q / Esc  结束", font=font(18), fill="#bcc9da")
    speech, check, intent, hint = status
    for i, (title, desc, color) in enumerate([
            ("听写", draft or "等待人声", "#a9ceff"), ("上句", speech, "#f4f7ff"),
            ("核对", check, "#ffcf82"),
            ("意图", intent, "#75e0cc"), ("提示", hint, "#e0eaff")]):
        if draw.textlength(desc, font=font(24)) > 1130:
            desc = "…" + desc[-44:]
        y = 420 + i * 44
        draw.text((22, y), title, font=font(22), fill="#92abc9")
        draw.text((110, y), desc, font=font(24), fill=color)
    return cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2BGR)


# 额外展示手部轨迹和动作判断，便于核对视频与识别结果是否同步。
def full_panel(frame, t, recent, motion, session):
    from actions import WINDOW

    view = Image.new("RGB", (1440, 780), "#101d30")
    draw = ImageDraw.Draw(view)

    def pane(x, title, image):
        draw.text((x + 15, 12), title, font=font(23), fill="#85e3d3")
        if image is not None:
            image.thumbnail((478, 300))
            view.paste(image, (x + (480 - image.width) // 2, 54 + (300 - image.height) // 2))

    def rgb(bgr):
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def row(y, label, value):
        draw.text((20, y), label, font=font(23), fill="#9cbce2")
        value = " ".join(value.split())
        face = font(24)
        if draw.textlength(value, font=face) > 1260:
            while value and draw.textlength(value + "…", font=face) > 1260:
                value = value[:-1]
            value += "…"
        draw.text((150, y), value, font=face, fill="#f5f8ff")

    pane(0, f"实时画面   {t:.1f} 秒", rgb(frame))
    label = f"器材与刻度   {recent[0]['seconds']:.1f} 秒" if recent else "器材与刻度   识别中"
    pane(480, label, rgb(recent[1]) if recent else None)
    label = f"手部轨迹   {motion[0]:.1f} 秒" if motion else "手部轨迹   正在取帧"
    pane(960, label, motion[1] if motion else None)
    a = motion[3] if motion else None
    if a:
        row(360, "动作判断", f"常规  {a['action']}     谨慎  {a['strict_action']}     "
            f"手部可见 {a['hand_frames']}/{a['frames']} 帧     结果距当前画面 {max(0,t-a['seconds']):.1f} 秒")
        row(406, "模型分数", "      ".join(f"{key}  {val:.1%}" for key, val in a["model_scores"].items()))
    else:
        collected = motion[2] if motion else 0
        row(360, "动作判断", f"正在采集连续画面  {collected}/{WINDOW} 帧" if collected < WINDOW
            else "已采到完整连续画面，正在识别动作")
        row(406, "模型分数", "等待首个动作结果")
    row(460, "听写", session.draft or "等待人声")
    for y, label, value in zip((505, 550, 595, 640), ("上句", "语画核对", "意图", "实验提示"), session.screen):
        row(y, label, value)
    row(693, "画面文字", (recent[0]["ocr"] or "未识别到教学字幕或说明页") if recent else "识别中")
    draw.text((20, 743), "Q / Esc  结束", font=font(19), fill="#9cbce2")
    return cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2BGR)

