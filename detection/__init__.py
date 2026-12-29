# 导入检测包时先配置数学库和本地依赖路径。导入顺序会影响后面加载的运行库。
"""滴定器材检测与视频导出。"""
import os
import sys
from pathlib import Path

# 本机 Anaconda 的 MKL 与 PyTorch 自带的 OpenMP 不能在同一进程重复初始化。
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
runtime = Path(__file__).resolve().parents[1] / "runtime"
if runtime.is_dir():
    sys.path.insert(0, str(runtime))

