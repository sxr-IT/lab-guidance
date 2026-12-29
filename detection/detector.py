# 检测总入口。先选模型得到候选框，再看刻度、器材复核和跟踪结果，最后绘制。
"""滴定器材检测。视频模式输出可复核的逐帧记录，摄像头模式显示实时取帧的预测。"""
from lab_config import config
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "model"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from .scale import detect_scales
from .scale_view import annotate_scales
from torchvision.ops import nms
from .instruments import InstrumentDetector, add_options

CLASSES = {"beaker": "烧杯", "erlenmeyer flask": "锥形瓶", "volumetric flask": "容量瓶",
           "pipette": "移液管", "burette": "滴定管", "reagent bottle": "试剂瓶",
           "graduated cylinder": "量筒", "wash bottle": "洗瓶"}
VIDEO = Path.home() / "Desktop/化学实验引导/实验操作视频/酸碱滴定法测定未知碱浓度.mp4"
TIMES = [16, 34, 50, 86, 98, 112, 137, 153, 161, 169, 178, 215]
COLORS = ["#54ecff", "#ffbf58", "#66f8ab", "#fd9bfe", "#ff807a", "#ffe46b", "#aec3ff", "#9bef69"]

def options(argv=None):
    p = argparse.ArgumentParser(prog="run_pipeline.py demo", description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--video", type=Path, default=VIDEO)
    g.add_argument("--camera", type=int, help="摄像头编号，通常为 0 或 1")
    p.add_argument("--times", type=float, nargs="+", default=TIMES, help="视频采样时间，单位秒")
    p.add_argument("--clip", nargs=2, type=float, metavar=("START", "END"), help="输出指定秒段的带框回放")
    p.add_argument("--sample-fps", type=int, default=3, help="片段模式每秒独立推理的帧数")
    add_options(p)
    p.add_argument("--threshold", type=float, help=f"检测分数下限，YOLO 默认 {config.detection.confidence}，DINO 默认 0.30")
    p.add_argument("--out", type=Path, help="默认保存在 output/detection 下的 results 或 comparison")
    p.add_argument("--profile", choices=["standard", "shape"], default="standard", help="使用基础词表或形状词表")
    p.add_argument("--short-side", type=int, help="模型输入短边，基础配置默认 480，形状配置默认 640")
    p.add_argument("--threads", type=int, default=config.performance.detection_threads)
    p.add_argument("--model", type=Path, default=MODEL_DIR)
    args = p.parse_args(argv)
    options_used = {arg.split("=")[0] for arg in (sys.argv[1:] if argv is None else argv)}
    if args.backend == "auto" and options_used & {"--profile", "--short-side", "--model"}:
        args.backend = "dino"
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error("--threshold 必须在 0 和 1 之间")
    return args

# 按参数创建检测后端。阅读具体模型时，先确认当前命令选中了哪个分支。
def create_detector(args, tracking=True):
    legacy = getattr(args, "profile", "standard") == "shape" or getattr(args, "model", MODEL_DIR) != MODEL_DIR
    if legacy and args.backend == "yolo":
        raise ValueError("--profile shape 和 --model 仅适用于 DINO")
    if args.backend == "dino" or legacy:
        if args.weights:
            raise ValueError("--weights 仅用于 YOLO 旋转框权重")
        args.threshold = 0.30 if args.threshold is None else args.threshold
        args.model = getattr(args, "model", MODEL_DIR)
        args.short_side = getattr(args, "short_side", 480)
        return Detector(args)
    args.scale_threshold = min(config.detection.tube_candidate, config.detection.confidence) if args.threshold is None else args.threshold
    args.threshold = config.detection.confidence if args.threshold is None else args.threshold
    return InstrumentDetector(args, CLASSES, tracking=tracking)


# 单帧统一入口，输入是图像，输出分为器材列表和刻度列表。
def analyze_frame(detector, frame):
    if detector is None:
        return [], detect_scales(frame)
    return analyze_candidates(detector, frame, detector.predict(frame), detector.threshold)


# 候选阈值负责保留可疑细管，最终阈值决定哪些框直接通过。弱候选需要额外刻线证据。
def analyze_candidates(detector, frame, items, threshold, *, search_background=True):
    scales = detect_scales(frame, items, search_background=search_background)
    if not isinstance(detector, InstrumentDetector):
        return items, scales

    # 较低分的细管框必须有同位置、同方向的成排刻线支持。
    supported = {group["detection_index"] for group in scales if "detection_index" in group}
    candidates = []
    original_indices = []
    for index, item in enumerate(items):
        if index in supported or item["score"] >= threshold or item.get("tube_review") == "temporal":
            item["scale_verified"] = index in supported
            original_indices.append(index)
            candidates.append(item)

    # 复判前保留原索引。被过滤的框可能排在有刻线的器材之前。
    rejected = detector.refinement.apply(frame, candidates) if detector.refinement else set()
    retained = []
    indices = {}
    for position, item in enumerate(candidates):
        if position not in rejected:
            indices[original_indices[position]] = len(retained)
            retained.append(item)
    for group in scales:
        if "detection_index" in group:
            group["detection_index"] = indices[group["detection_index"]]
    detector.track(frame, retained, scales)
    return retained, scales


# 这个后端把图像和类别描述一起送入模型，旋转框 YOLO 的实现在 instruments.py。
class Detector:
    name = "Grounding DINO Tiny"

    def __init__(self, args):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        self.processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)#加载本地与训练
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model, local_files_only=True).eval().to(self.device)
        self.labels = list(CLASSES)
        self.text = ". ".join(self.labels) + "."
        self.short_side = args.short_side
        self.threshold = args.threshold
        encoded = self.processor.tokenizer(self.text, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        self.groups = []
        start = 0
        for label in self.labels:
            end = start + len(label)
            self.groups.append([i for i, (a, b) in enumerate(offsets) if start <= a < b <= end])
            start = end + 2

    @torch.inference_mode()
    def predict(self, bgr):
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        w, h = image.size
        data = self.processor(images=image, text=self.text, return_tensors="pt",
                              size={"shortest_edge": self.short_side, "longest_edge": 1333}).to(self.device)
        pred = self.model(**data)
        probs = pred.logits[0].sigmoid()
        scores, ids = torch.stack([probs[:, ix].mean(1) for ix in self.groups], dim=1).max(1)
        chosen = scores >= self.threshold
        scores, ids, boxes = scores[chosen].cpu(), ids[chosen].cpu(), pred.pred_boxes[0, chosen].cpu()
        if not len(scores):
            return []
        centers, sizes = boxes[:, :2], boxes[:, 2:]
        corners = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=1).clamp(0, 1)
        # 非极大值抑制先保留高分框，再去掉与它重叠过多的低分框，减少一件器材出现多个框。
        keep = nms(corners, scores, 0.50)
        pixels = (corners * torch.tensor([w, h, w, h])).round().int()
        return [dict(label=self.labels[ids[i]], name=CLASSES[self.labels[ids[i]]],
                     score=round(scores[i].item(), 3), xyxy=pixels[i].tolist()) for i in keep]

# 把检测数据转换成框和文字，调节颜色或字号可以从这里找绘制代码。
def annotate(frame, items, title, *, max_width=1024):
    src = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    w = min(max_width, src.width)
    scale = w / src.width
    img = src.resize((w, round(src.height * scale)))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("msyh.ttc", 20)
        chinese = True
    except OSError:
        font, chinese = ImageFont.load_default(size=18), False
    for obj in items:
        color = COLORS[list(CLASSES).index(obj["label"])]
        x, y, r, b = [round(v * scale) for v in obj["xyxy"]]
        if "polygon" in obj:
            polygon = [(round(u * scale), round(v * scale)) for u, v in obj["polygon"]]
            draw.polygon(polygon, outline=color, width=3)
        else:
            draw.rectangle((x, y, r, b), outline=color, width=3)
        caption = f"{obj['name'] if chinese else obj['label']} {obj['score']:.2f}"
        if "vessel" in obj and obj["vessel"]["original_name"] != obj["name"]:
            caption = f"{obj['name']} 复判" if chinese else f"{obj['label']} revised"
        if obj.get("track_id") is not None:
            caption += f"  #{obj['track_id']}"
        left = max(0, min(x, w - int(draw.textlength(caption, font=font)) - 10))
        top = max(0, y - 28)
        draw.rectangle((left, top, left + draw.textlength(caption, font=font) + 8, top + 27), fill=color)
        draw.text((left + 4, top + 1), caption, font=font, fill="#122133")
    if title is not None:
        draw.rectangle((0, img.height - 28, 295, img.height), fill="#142235")
        draw.text((6, img.height - 26), title, font=font, fill="white")
    return img

def sample_video(args, det):
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频 {args.video}")
    args.out.mkdir(parents=True, exist_ok=True)
    records, cards = [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for t in args.times:
            idx = round(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"第 {idx} 帧读取失败")
            begin = time.perf_counter()
            items, scales = analyze_frame(det, img)
            elapsed = round(time.perf_counter() - begin, 3)
            actual = idx / fps
            stamp = f"{int(actual // 60):02d}:{actual % 60:05.2f}"
            name = f"frame_{idx:06d}.jpg"
            image = annotate(img, items, f"{stamp}   |   {len(items)} {'box' if len(items) == 1 else 'boxes'}")
            annotate_scales(image, img, scales, actual)
            image.save(args.out / name, quality=91)
            desc = "、".join(i["name"] for i in items) or "未检出器材框"
            desc += f" · {len(scales)} 组刻度"
            cards.append(f'<article><img src="{name}"><p><b>{stamp}</b>　{desc}</p></article>')
            records.append(dict(frame=idx, seconds=actual, width=img.shape[1], height=img.shape[0],
                                inference_seconds=elapsed, image=name, detections=items, scales=scales))
            print(stamp, elapsed, desc, flush=True)
    finally:
        cap.release()
    report = dict(source=str(args.video), model=det.name, device=det.device,
                  threshold=args.threshold, frames=records)
    if isinstance(det, InstrumentDetector):
        report.update(weights=str(det.weights), imgsz=det.size, classes=det.labels,
                      scale_threshold=det.candidate_threshold, refinement=det.refinement is not None)
    else:
        report.update(short_side=args.short_side, prompts=det.labels)
    (args.out / "detections.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>滴定器材检测回放</title>
<style>body{margin:3vw;background:#f4f6f8;color:#172e41;font:17px 'Microsoft YaHei',sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:1.3rem}article{background:white;border:1px solid #d9e1e8}img{width:100%;display:block}p{padding:0 .8rem;line-height:1.6}header p{padding:0}</style>"""
    page += f"<header><h1>滴定器材目标检测</h1><p>{det.name} · {len(records)} 个采样画面 · 得分阈值 {args.threshold} · 自动预测，供人工核对</p></header><main>"
    (args.out / "index.html").write_text(page + "".join(cards) + "</main>", encoding="utf-8")

def save_clip(args, det):
    begin, end = args.clip
    if not 0 <= begin < end or args.sample_fps < 1:
        raise ValueError("请检查起止时间和采样帧率")
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    records = []
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / f"clip_{begin:g}-{end:g}s"
    try:
        if not cap.isOpened():
            raise OSError(f"无法打开 {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if end > cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps or args.sample_fps > fps:
            raise ValueError("采样范围超出视频时长或帧率")
        for t in np.arange(begin, end, 1 / args.sample_fps):
            idx = round(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"无法解码第 {idx} 帧")
            items, scales = analyze_frame(det, frame)
            actual = idx / fps
            img = annotate(frame, items, f"{int(actual // 60):02d}:{actual % 60:05.2f}  |  {len(items)} boxes")
            annotate_scales(img, frame, scales, actual)
            if writer is None:
                writer = cv2.VideoWriter(str(base) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), args.sample_fps, img.size)
                if not writer.isOpened():
                    raise OSError("无法创建 MP4")
            writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
            records.append(dict(frame=idx, seconds=actual, detections=items, scales=scales))
    finally:
        if writer is not None:
            writer.release()
        cap.release()
    Path(str(base) + ".json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{base}.mp4 · {len(records)} frames")

# 从摄像头获取画面并调用检测器，完整的语音和动作联动入口在 live.py。
def camera(args, det):
    from concurrent.futures import ThreadPoolExecutor

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    window = "Titration detection"
    panel_width = 640

    def detect_snapshot(snapshot):
        started = time.perf_counter()
        items, scales = analyze_frame(det, snapshot)
        elapsed = time.perf_counter() - started
        image = annotate(snapshot, items, f"{elapsed:.2f} s / inference", max_width=panel_width)
        annotate_scales(image, snapshot, scales, None)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    worker = ThreadPoolExecutor(max_workers=1)
    pending = None
    latest_result = None
    try:
        if not cap.isOpened():
            raise SystemExit(f"无法打开摄像头 {args.camera}，请检查设备编号和 Webcam 模式")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("左侧为实时画面，右侧为最近一次检测。按 Q 或 Esc 退出。", flush=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("摄像头读帧失败")

            if pending is not None and pending.done():
                latest_result = pending.result()
                pending = None
            # 检测器空闲时取最新一帧，避免积压旧画面。
            if pending is None:
                pending = worker.submit(detect_snapshot, frame.copy())

            h, w = frame.shape[:2]
            width = min(panel_width, w)
            size = (width, max(1, round(h * width / w)))
            live = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if latest_result is None:
                latest_result = np.zeros_like(live)
                cv2.putText(latest_result, "Detecting...", (12, max(25, size[1] // 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
            result = latest_result
            if result.shape != live.shape:
                result = cv2.resize(result, size)
            view = cv2.hconcat([live, result])
            for x, label in ((0, "LIVE"), (width, "LAST DETECTION")):
                cv2.rectangle(view, (x, 0), (x + 175, 26), (35, 29, 22), -1)
                cv2.putText(view, label, (x + 6, 19), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, view)
            if cv2.waitKey(1) & 255 in (27, ord("q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        worker.shutdown(wait=True, cancel_futures=True)

def main(argv=None):
    global CLASSES
    args = options(argv)
    if args.profile == "shape":
        CLASSES = {"beaker":"烧杯", "conical flask":"锥形瓶", "volumetric flask":"容量瓶", "pipette":"移液管",
                   "burette":"滴定管", "bottle":"瓶", "measuring cylinder":"量筒", "squeeze bottle":"挤压瓶"}
    if args.out is None:
        args.out = ROOT / "output" / "detection" / ("comparison" if args.profile == "shape" else "results")
    if args.short_side is None:
        args.short_side = 640 if args.profile == "shape" else 480
    torch.set_num_threads(args.threads)
    detector = create_detector(args, tracking=args.camera is not None or bool(args.clip))
    print(f"检测模型 {detector.name}，设备 {detector.device}", flush=True)
    if args.camera is not None:
        camera(args, detector)
    elif args.clip:
        save_clip(args, detector)
    else:
        sample_video(args, detector)
