# 在原图上标出刻线并显示局部细节，方便人工核对细管方向和读数依据。
"""把原图局部与同一位置的刻度检测结果并排显示。"""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#10243a"
REFERENCE = "#1ddfd2"
FINE = "#ffaf38"


@lru_cache(maxsize=8)
def font(size):
    try:
        return ImageFont.truetype("msyh.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


def line_overlay(draw, scale, transform, width):
    for key, color, weight in (("reference_lines", REFERENCE, width), ("fine_lines", FINE, 1)):
        lines = np.asarray(scale[key]).reshape(-1, 2)
        if not len(lines):
            continue
        points = lines @ transform[:, :2].T + transform[:, 2]
        for line in points.round().astype(int).reshape(-1, 4):
            draw.line(line.tolist(), fill=INK, width=weight + 2)
            draw.line(line.tolist(), fill=color, width=weight)


# 局部放大用于查看细节。显示的像素间距会随放大倍率改变。
def detail_panel(frame, scale, seconds, size):
    # 以刻线最密集的一段为中心，沿管轴旋转。两侧图像应用相同的变换。
    centers = np.array(scale["reference_lines"]).reshape(-1, 2, 2).mean(axis=1)
    axis = centers[-1] - centers[0]
    axis /= np.linalg.norm(axis)
    across = np.array([axis[1], -axis[0]])
    step = scale["pitch_px"]
    marks = np.array(scale["fine_lines"]).reshape(-1, 2, 2).mean(axis=1)
    evidence = np.vstack([centers, marks])
    distances = abs((centers @ axis)[:, None] - evidence @ axis)
    center = centers[(distances < 2.45 * step).sum(axis=1).argmax()]
    if scale.get("reading_ml") is not None:
        center = np.asarray(scale["meniscus_xy"])
    zoom = size / (1.95 * step)
    height = round(5.1 * step * zoom)
    rotation = zoom * np.vstack([across, axis])
    offset = np.array([size / 2, height / 2]) - rotation @ center
    transform = np.column_stack([rotation, offset])
    crop = cv2.warpAffine(frame, transform, (size, height), flags=cv2.INTER_CUBIC)
    native = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    marked = native.copy()
    line_overlay(ImageDraw.Draw(marked), scale, transform, max(2, size // 44))
    text_size = max(12, size // 7)
    header = round(text_size * 2.1)
    panel = Image.new("RGB", (2 * size + 12, height + 3 * header + 4), INK)
    panel.paste(native, (4, header))
    panel.paste(marked, (8 + size, header))
    draw = ImageDraw.Draw(panel)
    timestamp = f"{int(seconds // 60):02d}:{seconds % 60:04.1f}" if seconds is not None else "LIVE"
    draw.text((9, header // 2), "原图  /  刻度", font=font(text_size), fill="white", anchor="lm")
    draw.text((panel.width - 9, header // 2), timestamp, font=font(text_size), fill="white", anchor="rm")
    bottom = height + header + header // 2
    draw.text((9, bottom), f"参考线 {len(centers)}", font=font(text_size), fill=REFERENCE, anchor="lm")
    draw.text((size + 10, bottom), f"细刻线 {len(marks)}", font=font(text_size), fill=FINE, anchor="lm")
    reading = scale.get("reading_ml")
    if reading is not None:
        mid = (size + 8 + size // 2, header + height // 2)
        draw.line([mid[0] - size // 3, mid[1], mid[0] + size // 3, mid[1]], fill="#ff3d72", width=3)
        label = f"液面估读  {reading:.2f} mL"
    else:
        label = "刻度或液面证据不足"
    draw.text((panel.width // 2, bottom + header), label, font=font(text_size), fill="white", anchor="mm")
    return panel


# 把刻线检测结果画回画面，查看线段是否贴合真实刻线。
def annotate_scales(image, frame, scales, seconds):
    draw = ImageDraw.Draw(image)
    transform = np.diag([image.width / frame.shape[1], image.height / frame.shape[0]])
    transform = np.column_stack([transform, [0, 0]])
    for scale in scales:
        line_overlay(draw, scale, transform, 2)
    if not scales or image.width < 460 or image.height < 250:
        return None
    # 显示证据最多的一组，其他组仍保留在全图和 JSON 中。
    scale = scales[0]
    size = min(146, image.width // 7, (image.height - 48) // 4)
    if size < 86:
        return None
    panel = detail_panel(frame, scale, seconds, size)
    midpoint = np.mean(np.array(scale["reference_lines"])[:, [0, 2]])
    left = 12 if midpoint >= frame.shape[1] / 2 else image.width - panel.width - 12
    position = (left, (image.height - panel.height) // 2)
    image.paste(panel, position)
    return panel, position


def show_unavailable(image, seconds):
    draw = ImageDraw.Draw(image)
    label = f"{int(seconds // 60):02d}:{seconds % 60:04.1f}    未检出连续刻度"
    face = font(20)
    draw.rectangle((12, 12, 36 + draw.textlength(label, font=face), 52), fill=INK)
    draw.text((24, 32), label, font=face, fill="white", anchor="lm")

