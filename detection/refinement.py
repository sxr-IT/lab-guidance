# 对初步检测做二次检查，利用器材轮廓和背景类别排除墙面、衣物等干扰。
"""在刻线匹配和跟踪之间检查背景、管壁及四类容器轮廓。"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .vessels import VesselVerifier

WEIGHTS = Path(__file__).parent / "weights"

TUBES = {"burette", "pipette", "graduated cylinder"}


def straighten(gray, polygon, tube):
    """将框的长轴转到竖直方向。近正方形瓶框以更接近竖直的边为准。"""
    rect = cv2.minAreaRect(np.asarray(polygon, dtype=np.float32))
    corners = cv2.boxPoints(rect)
    sides = np.diff(corners[:3], axis=0)
    lengths = np.linalg.norm(sides, axis=1)
    if tube or max(lengths) > 1.45 * min(lengths):
        axis = int(lengths.argmax())
    else:
        axis = int(np.abs(sides[:, 1]).argmax())
    along, across = sides[axis], sides[1 - axis]
    if along[1] < 0:
        along = -along
    if across[0] < 0:
        across = -across
    width, height = (64, 384) if tube else (96, 144)
    origin = np.array(rect[0]) - (along + across) * 0.5
    transform = np.column_stack((across / (width - 1), along / (height - 1), origin))
    return cv2.warpAffine(
        gray,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


# Sobel 分别计算横向、纵向灰度变化，便于区分管壁与瓶口等边缘。
def measure(gray, polygon, tube):
    crop = straighten(gray, polygon, tube)
    smoothed = cv2.GaussianBlur(crop, (5, 5), 1.0)
    dx = np.abs(cv2.Sobel(smoothed, cv2.CV_32F, 1, 0))
    dy = np.abs(cv2.Sobel(smoothed, cv2.CV_32F, 0, 1))
    # 水平边缘可来自瓶口、标签或瓶底，两侧纵向边缘对应管壁或瓶身。
    horizontal = ((dy > 90) & (dy > 1.5 * dx)).astype(np.uint8)
    vertical = ((dx > 28) & (dx > 1.5 * dy)).astype(np.uint8)
    rim = cv2.dilate(horizontal, np.ones((5, 1), np.uint8)).mean(axis=1)
    walls = cv2.dilate(vertical, np.ones((1, 5), np.uint8)).mean(axis=0)
    third = crop.shape[1] // 3
    pair = min(walls[:third].max(), walls[-third:].max())
    low, high = np.percentile(crop, [10, 90])
    return dict(
        rim=round(float(rim.max()), 4),
        walls=round(float(pair), 4),
        contrast=round(float(high - low), 1),
        axis=axis_support(crop) if tube else None,
    )


# 检查是否存在方向合适的长直边，为细长管身提供额外证据。
def axis_support(crop):
    """校正后，找与框长轴平行的最长连续边，长度按框高归一化。"""
    lines = cv2.HoughLinesP(cv2.Canny(crop, 30, 80), 1, np.pi / 360, 30, minLineLength=55, maxLineGap=10)
    if lines is None:
        return 0.0
    lengths = [abs(int(y2 - y1)) for x1, y1, x2, y2 in lines[:, 0] if abs(x2 - x1) <= 0.055 * abs(y2 - y1)]
    return round(max(lengths, default=0) / crop.shape[0], 4)


def competing_tube(box, items):
    """仅将缺少轴向边缘、与有刻线的强框重叠的偏斜管框交给背景检查。"""
    if box["axis"] >= 0.30 or box["score"] >= 0.65:
        return False
    polygon = np.array(box["polygon"], np.float32)
    for other in items:
        if other["label"] != box["label"] or not other["scale_verified"]:
            continue
        if other["score"] < box["score"] + 0.10 or other["axis"] < 0.50:
            continue
        angle = abs((other["tilt_deg"] - box["tilt_deg"] + 90) % 180 - 90)
        target = np.array(other["polygon"], np.float32)
        smaller = min(cv2.contourArea(polygon), cv2.contourArea(target))
        if angle > 5 and smaller > 0 and cv2.intersectConvexConvex(polygon, target)[0] > 0.55 * smaller:
            return True
    return False


# 先根据候选判断是否值得运行分割，避免每个框都付出同样的计算开销。
def needs_background(box, items):
    if box["scale_verified"]:
        return False
    if box["label"] in TUBES:
        return competing_tube(box, items)
    return box["score"] < 0.70 and box["rim"] < 0.50 and box["walls"] < 0.50 and box["contrast"] < 70


def background_overlap(box, labels, ids, scale):
    corners = np.rint(np.asarray(box["polygon"]) * scale).astype(np.int32)
    mask = np.zeros_like(labels)
    cv2.fillConvexPoly(mask, corners, 1)
    pixels = labels[mask > 0]
    person = float(np.mean(pixels == ids["person"])) if pixels.size else 0.0
    wall = float(np.mean(pixels == ids["wall"])) if pixels.size else 0.0
    box["background"] = dict(person=round(person, 4), wall=round(wall, 4))
    if box["label"] in TUBES:
        return person + wall >= 0.40
    return person >= 0.65


class Refinement:
    def __init__(self, device, labels, names):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.device = device
        self.vessels = VesselVerifier(WEIGHTS / "vessels.npz", labels, names)
        path = WEIGHTS / "segformer-b0"
        config = json.loads((path / "preprocessor_config.json").read_text(encoding="utf8"))
        self.processor = SegformerImageProcessor(
            size=config["size"],
            resample=config["resample"],
            image_mean=config["image_mean"],
            image_std=config["image_std"],
        )
        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(path, local_files_only=True).eval().to(device)
        )
        self.ids = {name: self.model.config.label2id[name] for name in ("person", "wall")}

    # 为画面位置分配语义类别，供候选框检查与人物、墙面重叠的程度。
    @torch.inference_mode()
    def segment(self, frame):
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        scores = torch.nn.functional.interpolate(
            logits, size=(512, 512), mode="bilinear", align_corners=False
        )
        return scores[0].argmax(0).byte().cpu().numpy()

    # 汇总几何和背景证据，决定哪些候选应保留。
    def apply(self, frame, items):
        """返回待移除框的索引。分割只在可能改变取舍时运行，每帧最多一次。"""
        if not items:
            return set()
        h, w = frame.shape[:2]
        size = (1440, max(1, round(1440 * h / w)))
        preview = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        scale = np.array([size[0] / w, size[1] / h])
        for box in items:
            polygon = np.asarray(box["polygon"]) * scale
            box.update(measure(gray, polygon, box["label"] in TUBES))
        rejected = set()
        labels = None
        for index, box in enumerate(items):
            if needs_background(box, items):
                if labels is None:
                    labels = self.segment(frame)
                if background_overlap(box, labels, self.ids, [labels.shape[1] / w, labels.shape[0] / h]):
                    rejected.add(index)
                    continue
            rect = np.asarray(box["xyxy"]) * np.tile(scale, 2)
            self.vessels.verify(gray, rect, box)
        return rejected
