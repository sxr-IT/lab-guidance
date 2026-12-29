# 现场对齐测试。用带时间戳的模拟观测和口述检查器材共现、证据过期及重复提示。
"""不调用摄像头、麦克风的对齐和触发测试。"""
import io
import unittest
from queue import Queue
from types import SimpleNamespace

from alignment.match import match, observation
from live import Session


def obj(name="滴定管", track=1):
    return dict(name=name, score=.82, track_id=track, xyxy=[10, 20, 45, 500])


def obs(t, names=("滴定管",), linked=(0,), track=1):
    return observation(t, [obj(name, track + i) for i, name in enumerate(names)],
                       [dict(detection_index=i, reference_lines=[[0, 0, 1, 1]] * 5) for i in linked])


def say(text="我要读滴定管的刻度", **flags):
    return dict(start_seconds=10., end_seconds=11., text=text, **flags)


class MatchTest(unittest.TestCase):
    def test_positive(self):
        event = match(say(), [obs(10.3), obs(10.7)])
        self.assertEqual(event["rule"], "read")
        self.assertTrue(event["hint"])
        self.assertEqual([f["seconds"] for f in event["evidence"]], [10.3, 10.7])

    def test_negative_or_incomplete(self):
        for speech in [say("不要读滴定管刻度"), say("现在开始滴定吗？"), say("刚才没有读数"),
                       say("我拿着滴定管，要润洗再读数"), say("酸式滴定管"), say(partial=True),
                       say(incomplete=True)]:
            ev = match(speech, [obs(10.3), obs(10.7)])
            self.assertIsNone(ev["intent"])
            self.assertIsNone(ev["hint"])

    def test_temporal_and_object_guard(self):
        for frames in [[], [obs(10)], [obs(3), obs(4)], [obs(11.6), obs(12)],
                       [obs(10), obs(10.4, track=2)], [obs(10), obs(10.2, linked=()), obs(10.4)],
                       [obs(10), obs(10)], [obs(10, linked=()), obs(10.3, linked=())],
                       [obs(t, ("滴定管", "量筒"), (1,)) for t in (10, 10.3)],
                       [obs(t, ("滴定管", "滴定管"), (0, 1)) for t in (10, 10.3)]]:
            self.assertIsNone(match(say(), frames)["intent"])

    def test_scale_and_stale(self):
        self.assertIsNone(match(say("检查滴定管刻度"), [obs(10, linked=()), obs(10.3, linked=())])["hint"])
        self.assertIsNone(match(say(), [obs(10), obs(10.2, track=3)])["hint"])
        segment = say()
        segment["end_seconds"] = 16
        self.assertIsNone(match(segment, [obs(10), obs(10.2)])["intent"])

    def test_two_objects_must_coexist(self):
        self.assertIsNone(match(say("准备开始滴定"), [obs(10), obs(10.3, ("锥形瓶",))])["hint"])
        frames = [obs(t, ("滴定管", "锥形瓶")) for t in (10, 10.3)]
        self.assertEqual(match(say("准备开始滴定"), frames)["rule"], "titrate")

    def test_preview_then_one_decision(self):
        log = io.StringIO()
        session = Session(log)
        listener = SimpleNamespace(events=Queue())
        listener.events.put(say(partial=True))
        session.update(listener, 10.8)
        self.assertFalse(log.getvalue())
        listener.events.put(say(partial=False))
        session.see(obs(10.4))
        session.update(listener, 11.1)
        self.assertEqual(session.screen[2], "—")
        session.see(obs(10.7))
        session.update(listener, 12.2)
        session.update(listener, 12.4)
        self.assertEqual(log.getvalue().count('"event": "decision"'), 1)
        self.assertNotEqual(session.screen[2], "—")
        session.update(listener, 20)
        self.assertEqual(session.screen[2], "—")

