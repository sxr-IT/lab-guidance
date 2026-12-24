"""教学视频画面文字识别与帧级时间索引。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runtime = str(ROOT / "runtime")
if runtime not in sys.path:
    sys.path.insert(0, runtime)

