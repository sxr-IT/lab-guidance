"""滴定动作识别。只在调用 actions 时加载视觉模型和私有依赖。"""
from lab_config import config

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
WEIGHTS = PACKAGE / "weights"
FPS = config.actions.fps
WINDOW = config.actions.window_frames
NAMES = ("持稳", "倾倒", "摇瓶", "其他", "待确认", "观察中")
