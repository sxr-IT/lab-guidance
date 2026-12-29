# 语音测试。检查识别时间与字幕格式，也要验证静音和截取片段等特殊输入。
"""Offline checks. Run python -m unittest speech.test_speech from the project root."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
import wave

from .audio import RATE, pcm_reader
from .recognize import clock, save, split_text, recognize


class SpeechTests(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(clock(59.9999, ","), "00:01:00,000")
        self.assertEqual(clock(3600.021), "01:00:00.021")

    def test_timestamps(self):
        result = SimpleNamespace(text="读数。开始滴定。", tokens=list("读数。开始滴定。"),
                                 timestamps=[0.1, .3, .4, 2., 2.1, 2.3, 2.5, 2.6])
        self.assertEqual(list(split_text(result, 797, 800)),
                         [(797, 799, "读数。"), (799, 800, "开始滴定。")])

    def test_outputs(self):
        data = {"segments": [dict(start_seconds=797.25, end_seconds=798.75, text="锥形瓶")]}
        with TemporaryDirectory() as d:
            p = Path(d)
            save(data, p)
            self.assertEqual(json.loads((p / "speech.json").read_text(encoding="utf8")), data)
            self.assertIn("00:13:17,250 --> 00:13:18,750", (p / "speech.srt").read_text(encoding="utf8"))
            with self.assertRaises(FileExistsError):
                save(data, p)

    def test_silence_and_trim(self):
        with TemporaryDirectory() as d:
            audio = Path(d) / "静音.wav"
            with wave.open(str(audio), "wb") as w:
                w.setparams((1, 2, RATE, 0, "NONE", ""))
                w.writeframes(bytes(2 * RATE * 3))
            with pcm_reader(audio, 0.5, 1.75, None) as stream:
                self.assertEqual(len(stream.read()), int(1.25 * RATE * 2))
            report = recognize(audio, 1.5, 2.75, 1, None)
            self.assertEqual(report["segments"], [])
            self.assertEqual(report["end_seconds"], 2.75)

