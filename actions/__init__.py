# 导入 actions 时先执行这里。FPS 是每秒采样帧数，WINDOW 是一轮分类使用的帧数，两者相除得到窗口秒数。
"""滴定动作识别。只在调用 actions 时加载视觉模型和私有依赖。"""
from lab_config import config

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
WEIGHTS = PACKAGE / "weights"
FPS = config.actions.fps
WINDOW = config.actions.window_frames
# 动作编号从零开始。模型给出前三类分数，其他状态由处理流程和规则补充。
NAMES = ("持稳", "倾倒", "摇瓶", "其他", "待确认", "观察中")
