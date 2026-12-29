# 导航测试。重点比较证据一致、语义否定和场景切换时，系统是否会推进步骤或发出提示。
import io
import json
import unittest
from collections import Counter
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock
from guidance.navigation import fusion,reliability,Navigation,validation
from guidance.sequence import Procedure
from live import Session
from test_live import obs, say


class NavigationTest(unittest.TestCase):
    def test_mass(self):
        for item in [{}, {"speech":{"持稳":1}}, {"speech":{"持稳":1},"vision":{"倾倒":1}}]:
            m=fusion(item)
            self.assertAlmostEqual(sum(m["scores"].values())+m["unknown"],1)
        self.assertGreater(m["conflict"],.3)

    def test_ocr_and_cut(self):
        p=Procedure()
        for t in [10,10.25,10.5]:
            p.observe(dict(seconds=t,action="摇瓶",strict_action="摇瓶",model_scores={"摇瓶":1}))
        r=p.align(say("摇瓶"),[dict(seconds=10,ocr="错误示范，前后振摇")])
        self.assertFalse(r["evidence"])
        self.assertTrue(r["fusion"]["disputed"])
        p.observe(dict(seconds=10.7,cut=True,action="摇瓶",strict_action="摇瓶"))
        self.assertFalse(p.align(say("摇瓶"),[])["evidence"])

    def test_prediction_voice(self):
        for n in (0,19,20):
            s=Session(io.StringIO())
            s.voice=Mock()
            s.nav.counts={"初读": Counter({"开始滴定":n})}
            l=SimpleNamespace(events=Queue())
            l.events.put(say("记录初始读数",partial=False))
            s.see(obs(10.1))
            s.see(obs(10.5))
            s.update(l,12.2)
            s.update(l,12.3)
            self.assertEqual(s.voice.say.call_count,int(n==20))
            self.assertIn("开始滴定",s.screen[3])
            self.assertEqual(s.procedure.stage,1)
        self.assertFalse(reliability({"初读":Counter({"开始滴定":19,"其他":1})},"初读")["passed"])

    def test_online(self):
        n=Navigation()
        n.counts={}
        preds=[]
        for i in range(8):
            pred=n.anticipate(dict(action=["摇瓶","持稳"][i%2],seconds=i,supported=True,
                                   disputed=False,stage=0,scores={"摇瓶":1,"持稳":1}))
            if pred:
                preds.append(pred)
        self.assertEqual(len(preds),1)
        self.assertEqual(preds[0]["seconds"],2)  # 分层先验允许提前显示，不允许提前播报
        self.assertFalse(preds[0]["eligible"])

    def test_negative(self):
        s=Session(io.StringIO())
        s.voice=Mock()
        l=SimpleNamespace(events=Queue())
        for text in ["未记录初始读数","请开始滴定","开始滴定吗"]:
            l.events.put(say(text,partial=False))
        s.see(obs(10.1))
        s.see(obs(10.5))
        s.update(l,12.2)
        self.assertIsNone(s.candidate)
        s.voice.say.assert_not_called()

    def test_clarify(self):
        session=Session(io.StringIO())
        l=SimpleNamespace(events=Queue())
        for t in (10.1,10.3,10.6):
            session.action(dict(seconds=t,action='持稳',strict_action='持稳'))
        l.events.put(say('摇瓶',partial=False))
        session.update(l,12.2)
        self.assertIsNotNone(session.question)
        l.events.put(dict(text='不是',partial=False,start_seconds=13,end_seconds=13.4))
        session.update(l,15)
        self.assertIn('人工否认',session.screen)
        self.assertEqual(session.procedure.stage,0)
