# 训练入口。先核对数据集路径与类别，再设置 epochs 训练轮数、imgsz 输入尺寸及 batch 每批图像数。
"""在已有化学仪器权重上继续训练，输出独立的权重目录。"""
import argparse
import os
from pathlib import Path

from .instruments import ROOT, WEIGHTS, configure_yolo


def main(argv):
    parser = argparse.ArgumentParser(prog="run_pipeline.py train", description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="YOLO 旋转框数据集 data.yaml")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="初始权重 .pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "training")
    args = parser.parse_args(argv)
    if not args.data.is_file() or not args.weights.is_file():
        parser.error("请检查数据集配置和初始权重路径")
    if min(args.epochs, args.batch) < 1 or not 128 <= args.imgsz <= 2048:
        parser.error("轮数和批量需为正数，输入尺寸需在 128 至 2048 之间")

    configure_yolo()
    import torch
    import yaml
    from ultralytics import YOLO
    from .detector import CLASSES

    data = yaml.safe_load(args.data.read_text(encoding="utf-8-sig"))
    names = data.get("names", [])
    if isinstance(names, dict):
        names = list(names.values())
    if not names or set(names) - CLASSES.keys():
        parser.error(f"请使用项目的英文类别名 {list(CLASSES)}")
    model = YOLO(str(args.weights.resolve()))
    if model.task != "obb":
        parser.error("初始权重须为 OBB 模型")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=str(args.out.resolve()), name="instruments", exist_ok=False,
                device=0 if torch.cuda.is_available() else "cpu", workers=0, optimizer="AdamW",
                lr0=0.00045, freeze=8, mosaic=0.25, degrees=14, scale=0.35,
                close_mosaic=min(5, args.epochs // 4), plots=False, amp=False)
    print(f"训练完成，最佳权重 {model.trainer.best}")

