# 动作规则测试。先看 window 如何构造一段模拟轨迹，再看每个断言希望规则输出哪个动作。
"""动作接入回归测试，不打开设备或加载模型。"""
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import detection  # 先加载项目的本地 OpenCV 搜索路径
from actions.cli import parse, passed
from actions.rules import decide, guard, summarize


def window(kind, wash=False, moving=False):
    frames = []
    rows = []
    for i in range(24):
        x = i % 2
        frames.append(dict(kind=kind, hands=[], line=[], palm=[x, 0] if moving else None,
                           cut=False, size=30, v=[2*x-1, 0] if moving else [0, 0]))
        rows.append({"boxes": [{"name": "烧杯"}, {"name": "洗瓶"}] if wash else []})
    return frames, summarize(frames, rows)


class ActionTests(unittest.TestCase):
    def test_cli(self):
        a = parse(["--video", "example.mp4", "--start", "7", "--end", "9"])
        self.assertEqual((a.video, a.start, a.end), (Path("example.mp4"), 7, 9))
        for args in [["--verify","--start","1"],["--video","x","--end","1"],
                     ["--video","x","--start","nan"],["--verify","--video","x"]]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse(args)

    def test_both_wash_targets(self):
        for obj in ["洗瓶", "烧杯"]:
            _,f = window(obj, wash=True)
            self.assertEqual(decide(2, f)[0], 4)
            self.assertEqual(decide(1, f)[0], 4)
            self.assertEqual(decide(0, f)[0], 0)

    def test_no_false_wash_veto(self):
        _,f = window("洗瓶", wash=False)
        self.assertEqual(decide(1, f)[0], 1)
        _,f = window("锥形瓶", wash=True, moving=True)
        self.assertEqual(decide(0, f)[0], 2)
        self.assertGreater(f["sync"], 0.99)

    def test_pouring_geometry(self):
        _,f = window("试剂瓶")
        f.update(line=18, dual=20, drift=0.05)
        self.assertEqual(decide(0, f)[0], 1)
        f["drift"] = .4
        self.assertEqual(decide(0, f)[0], 0)

    def test_strict_mode(self):
        frames,f = window("锥形瓶")
        self.assertEqual(guard(dict(f, final=2, why="摇瓶"), frames)[0], 4)

    def test_check_cannot_pass_without_evidence(self):
        self.assertFalse(passed("摇瓶", dict(regular="摇瓶",strict="摇瓶")))
        self.assertFalse(passed("倾倒", dict(regular="倾倒",strict="倾倒")))
        self.assertFalse(passed("避免误报", dict(regular="摇瓶",strict="待确认",wash=24)))
        self.assertFalse(passed("避免误报", dict(regular="观察中",strict="观察中",wash=24)))


if __name__=="__main__":
    unittest.main()
