# YOLO 旋转框检测。四个角点可描述倾斜的细管，外接矩形则方便裁剪、跟踪和界面布局。
"""化学仪器旋转框检测与短时跟踪。模型及依赖均从本地加载。"""
from lab_config import config
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "detection" / "weights" / "instruments-obb.pt"


def configure_yolo():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime" / "yolo_settings"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")


def add_options(parser):
    parser.add_argument("--no-refine", action="store_true", help="关闭 YOLO 背景过滤、结构验证和四类容器复判")
    parser.add_argument("--backend", choices=["auto", "yolo", "dino"], default="auto",
                        help="默认加载化学仪器 YOLO11n-OBB，dino 用于对照")
    parser.add_argument("--weights", type=Path, help="自定义化学仪器 YOLO-OBB 权重 .pt")
    parser.add_argument("--imgsz", type=int, default=config.detection.image_size, help="YOLO 推理尺寸，默认 %(default)s")


class InstrumentDetector:
    name = "YOLO11n-OBB"

    def __init__(self, args, names, tracking=True):
        import torch

        configure_yolo()
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.weights = (args.weights or WEIGHTS).resolve()
        if not self.weights.is_file() or self.weights.suffix.lower() != ".pt":
            raise ValueError(f"找不到本地仪器权重 {self.weights}，可使用 --backend dino")
        self.model = YOLO(str(self.weights))
        if self.model.task != "obb":
            raise ValueError("需要带旋转框的 OBB 权重")
        self.labels = list(self.model.names.values())
        if not self.labels or set(self.labels) - names.keys():
            raise ValueError(f"权重的类别与化学仪器词表不匹配。支持的英文类别为 {list(names)}")
        self.names = names
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.threshold = args.threshold
        self.candidate_threshold = getattr(args, "scale_threshold", args.threshold)
        self.size = args.imgsz
        if not 128 <= self.size <= 2048:
            raise ValueError("--imgsz 必须在 128 至 2048 之间")
        settings = SimpleNamespace(track_high_thresh=self.candidate_threshold, track_low_thresh=self.candidate_threshold / 2,
                                   new_track_thresh=self.candidate_threshold, track_buffer=config.tracking.buffer_frames,
                                   match_thresh=config.tracking.match_threshold,
                                   fuse_score=False)
        self.tracker = BYTETracker(settings, frame_rate=30) if tracking else None
        self.previous = None
        self.refinement = None
        if not getattr(args, "no_refine", False):
            from .refinement import Refinement

            self.refinement = Refinement(self.device, self.labels, self.names)

    # 预缩放时保留长宽关系，读取检测结果时要按相同的缩放比例还原坐标。
    def prepare_image(self, frame):
        # 对大图先用面积插值抗混叠，细玻璃边缘在直接缩放时容易丢失。
        height, width = frame.shape[:2]
        ratio = min(1.0, max(1024, self.size) / max(height, width))
        image = frame
        if ratio < 1:
            image = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        return image

    # 直接读取模型候选。conf 控制最低分数，iou 控制相互重叠的框保留多少。
    def predict(self, frame, *, prepared=None):
        height, width = frame.shape[:2]
        image = self.prepare_image(frame) if prepared is None else prepared
        result = self.model.predict(image, conf=self.candidate_threshold, imgsz=self.size, iou=config.detection.iou,
                                    device=self.device, verbose=False, agnostic_nms=True)[0]
        boxes = result.obb.cpu().numpy()#yolo识别核心代码块
        restore = np.array([width / image.shape[1], height / image.shape[0]])
        items = []
        for corners, value, category in zip(boxes.xyxyxyxy, boxes.conf, boxes.cls):
            if value < self.candidate_threshold:
                continue
            label = self.model.names[int(category)]
            corners = corners * restore
            sides = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(sides, axis=1)
            ratio = lengths.max() / max(1.0, lengths.min())
            if (label == "burette" and ratio < 5) or (label == "pipette" and ratio < 3):
                continue
            if value < self.threshold and label not in {"burette", "graduated cylinder", "pipette"}:
                continue
            if label in {"beaker", "reagent bottle", "erlenmeyer flask", "wash bottle"} and ratio > 5:
                continue
            direction = sides[lengths.argmax()]
            angle = float(np.degrees(np.arctan2(direction[0], direction[1])))
            polygon = np.clip(corners, 0, [width - 1, height - 1]).round().astype(int)
            if cv2.contourArea(polygon) < 8:
                continue
            bounds = np.concatenate([polygon.min(axis=0), polygon.max(axis=0)])
            items.append(dict(label=label, name=self.names[label], score=round(float(value), 4),
                              xyxy=bounds.tolist(), polygon=polygon.tolist(), track_id=None,
                              tilt_deg=round((angle + 90) % 180 - 90, 2)))
        return items

    # 给连续出现的同一器材分配编号。用于跟踪的区域可以与实际绘制的旋转框不同。
    def track(self, frame, items, scales):
        if self.tracker is None:
            return
        sample = cv2.resize(frame, (40, 24), interpolation=cv2.INTER_AREA)
        if self.previous is not None and cv2.absdiff(sample, self.previous).mean() > 32:
            self.tracker.tracked_stracks.clear()
            self.tracker.lost_stracks.clear()
            self.tracker.frame_id = 0
        self.previous = sample

        # 细长旋转框的角度略有变化就会丢失交集。跟踪用刻线的包围区，
        # 给横向运动留余量，原始旋转框仍用于显示及记录。
        areas = np.array([i["xyxy"] for i in items], np.float32).reshape(-1, 4)
        for scale in scales:
            if "detection_index" not in scale:
                continue
            points = np.array(scale["reference_lines"]).reshape(-1, 2)
            padding = scale["pitch_px"]
            index = scale["detection_index"]
            areas[index, :2] = points.min(axis=0) - padding
            areas[index, 2:] = points.max(axis=0) + padding
        sizes = areas[:, 2:] - areas[:, :2]
        observations = SimpleNamespace(
            xywh=np.column_stack([areas[:, :2] + sizes / 2, sizes]),
            conf=np.array([item["score"] for item in items], np.float32),
            cls=np.array([self.labels.index(item["label"]) for item in items], np.float32),
        )
        for row in self.tracker.update(observations):
            items[int(row[-1])]["track_id"] = int(row[-4])
        for group in scales:
            if "detection_index" in group:
                group["track_id"] = items[group["detection_index"]]["track_id"]

