"""滴定动作识别。只在调用 actions 时加载视觉模型和私有依赖。"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
WEIGHTS = PACKAGE / "weights"
FPS = 12
WINDOW = 24
NAMES = ("持稳", "倾倒", "摇瓶", "其他", "待确认", "观察中")
