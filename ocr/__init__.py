# 画面文字识别包。导入时准备本地模型依赖路径，识别流程从 cli 或综合模式的 ScreenText 进入。
"""教学视频画面文字识别与帧级时间索引。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runtime = str(ROOT / "runtime")
if runtime not in sys.path:
    sys.path.insert(0, runtime)

