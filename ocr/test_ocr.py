# 文字识别测试。通过模拟字幕变化验证帧号、并列文字和跨视频关联边界。
"""在项目根目录执行 python -m unittest ocr.test_ocr。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .cli import directory
from .report import export, stamp
from .regions import scan
from .timeline import detection_links, normalize, join_lines
import numpy as np


class TestOCR(unittest.TestCase):
    def test_caption_changes_keep_absolute_frames(self):
        left = np.zeros((360, 640), np.uint8)
        left[300:330, 100:300] = 255
        seq = iter([None] + [left]*9 + [np.fliplr(left)]*10 + [None]*2)
        class Clip:
            def read(self):
                return True, next(seq)
        with patch("ocr.regions.layout", lambda m: (None,None) if m is None else ("caption",m)):
            self.assertEqual(list(scan(Clip(), 200, 222, 25)),
                             [("caption",201,210), ("caption",210,220)])

    def test_parallel_labels_and_normalization(self):
        rows = [{"text":"比较","xyxy":[0,0,20,10]},
                {"text":"滴定前","xyxy":[0,15,10,30]},
                {"text":"终点","xyxy":[20,15,30,30]}]
        self.assertEqual(join_lines(rows), "比较\n滴定前  |  终点")
        self.assertEqual(normalize("O.1 M HCI"), "0.1 M HCl")
        self.assertEqual(normalize("CHCI 1.2 g"), "CHCI 1.2 g")

    def test_detections_same_video_only(self):
        with TemporaryDirectory() as tmp:
            meta = dict(source_video=str(Path(tmp)/"原片.mp4"),
                        source_fps=25, time_origin="source_video_start")
            report = dict(meta, segments=[dict(start_frame=50,end_frame_exclusive=75)])
            path = Path(tmp)/"d.json"
            data = dict(meta, frames=[dict(source_frame_index=n) for n in [49,50,74,75]])
            path.write_text(json.dumps(data),encoding="utf8")
            detection_links(report,path)
            self.assertEqual(report["segments"][0]["detection_frame_indices"],[50,74])
            report["source_video"]="other.mp4"
            with self.assertRaises(ValueError):
                detection_links(report,path)

    def test_output_and_clock(self):
        self.assertEqual(stamp(59.9999),"00:01:00.000")
        with TemporaryDirectory() as tmp:
            out=directory(Path(tmp),"视频")
            self.assertNotEqual(out,directory(Path(tmp),"视频"))
            segment=dict(start_seconds=78,end_seconds=79,source_frame_index=1962,
                         text="过量半滴</script>")
            export(dict(segments=[segment],source_video=str(out/"原片.mp4")),out)
            self.assertIn("00:01:18,000 --> 00:01:19,000",(out/"ocr.srt").read_text(encoding="utf8"))
            self.assertNotIn("过量半滴</script>",(out/"index.html").read_text(encoding="utf8"))

