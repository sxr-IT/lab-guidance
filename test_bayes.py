# 贝叶斯时序测试。event 构造当前动作，speech 构造定稿，改变时间和证据就能检查不同预测分支。
"""下一动作条件概率、时序隔离及预测播报许可。"""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from guidance.bayes import TemporalBayes, NONE, WINDOW
from guidance.navigation import validation, reliability, VERSION, Navigation
from live import Session


def event(t, action="倾倒", stage=0):
    return dict(seconds=t,start=t-.5,action=action,stage=stage,hand_count=12,objects=["试剂瓶","锥形瓶"],
                scores={action:.95},supported=True,disputed=False)


def speech(text,t,**extra):
    return dict(text=text,end_seconds=t,**extra)


class BayesTests(TestCase):
    def test_timeout_and_censor(self):
        net=TemporalBayes()
        net.infer(event(10))
        net.update(10+WINDOW)
        self.assertEqual(sum(net.tables[("倾倒",)].values()),0)
        net.update(22.1)
        self.assertEqual(net.tables[("倾倒",)][NONE],1)
        net.infer(event(23))
        net.boundary()
        net.update(50)
        self.assertEqual(net.tables[("倾倒",)][NONE],1)

    def test_exact_horizon_first_valid_successor(self):
        net=TemporalBayes()
        net.infer(event(1))
        net.infer(dict(event(2,"摇瓶"),disputed=True))
        net.infer(event(13,"持稳"))
        net.infer(event(14,"摇瓶"))
        self.assertEqual(net.tables[("倾倒",)],{"持稳":1})
        net.infer(event(0))
        self.assertFalse(net.tables[("倾倒",)])

    def test_no_future_or_conditional_speech(self):
        for text,flags in [("不要加入指示剂",{}),("加入指示剂",{"partial":True}),
                           ("是否加入指示剂",{}),("加入指示剂",{"incomplete":True})]:
            net=TemporalBayes()
            net.hear(speech(text,1,**flags),1)
            self.assertIsNone(net.task_at(2))
        net=TemporalBayes()
        net.hear(speech("加入指示剂",1),3)
        self.assertIsNone(net.task_at(2))
        self.assertEqual(net.task_at(3),"指示剂")
        self.assertIsNone(net.task_at(18))
        net.hear(speech("不要加入指示剂",4),4)
        self.assertIsNone(net.task_at(5))

    def test_context_and_probabilities(self):
        net=TemporalBayes()
        net.hear(speech("排气泡",1),2)
        r=net.infer(event(3))
        self.assertTrue(r["abstain"])
        net.hear(speech("滴加1滴甲基橙指示剂",4),4)
        r=net.infer(event(5))
        self.assertEqual(r["target"],"摇瓶")
        self.assertAlmostEqual(sum(r["distribution"].values()),1)
        self.assertTrue(net.infer(event(6,stage=3))["abstain"])

    def test_unvalidated_is_silent(self):
        session=Session(io.StringIO())
        session.voice=Mock()
        session.nav.counts={}
        session.nav.network.hear(speech("加入指示剂",1),1)
        session.candidate=session.nav.anticipate(event(2))
        self.assertIsNotNone(session.candidate)
        session.present(2,False)
        session.voice.say.assert_not_called()

    def test_only_independent_reviews(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"review.csv"
            with f.open("w",encoding="utf8",newline="") as out:
                w=csv.writer(out)
                w.writerow(["version","run","context","predicted","source","actual","当前证据充分"])
                for i in list(range(21))+[20]:
                    w.writerow([VERSION,str(i),"初读","开始滴定","independent","开始滴定","True"])
                for version,source,ready in [("titration-v1","independent","True"),
                                             (VERSION,"unreviewed","True"),(VERSION,"independent","False")]:
                    w.writerow([version,source+ready,"初读","开始滴定",source,"开始滴定",ready])
            r=reliability(validation(f),"初读")
            self.assertEqual(r["samples"],20)
            self.assertTrue(r["passed"])

    def test_readout_blocks_motor_forecasts(self):
        net=TemporalBayes()
        net.hear(speech("终点颜色为浅粉色",1),1.1)
        net.hear(speech("保持三十秒不退却即可",2),2.2)
        self.assertTrue(net.infer(event(3,"持稳"))["abstain"])
        self.assertTrue(net.infer(event(5,"摇瓶",stage=3))["abstain"])

    def test_speech_needs_both_validation_and_current_evidence(self):
        from collections import Counter
        for confirmed,confidence in [(False,.9),(True,.66),(True,.9)]:
            session=Session(io.StringIO())
            session.voice=Mock()
            nav=session.nav
            nav.counts={"视频:倾倒→持稳":Counter({"持稳":20})} if confirmed else {}
            nav.network.infer=Mock(return_value=dict(abstain="",target="持稳",indicator=False,early_release=False,recovery=False,
                 distribution={"持稳":confidence},margin=.6,history_count=12))
            session.candidate=nav.anticipate(event(2))
            session.present(2.1,False)
            session.present(2.2,False)
            self.assertEqual(session.voice.say.call_count,int(confirmed and confidence>=.8))

    def test_release_only_after_first_confirmed_successor(self):
        for elapsed,flask,expected in [(3, True,False),(5,False,False),(5,True,True)]:
            b=TemporalBayes()
            b.until=13
            b.outstanding=(1,'摇瓶','持稳')
            b.hear(speech("摇动锥形瓶",2),2)
            row=event(1+elapsed,"持稳")
            if not flask:
                row["objects"]=["滴定管"]
            self.assertEqual(b.infer(row)['early_release'],expected)
        b=TemporalBayes()
        b.outstanding=(1,'摇瓶','持稳')
        b.until=13
        b.infer(event(6,"倾倒"))
        self.assertFalse(b.infer(event(8,'持稳'))['early_release'])

    def test_preparation_prior_is_conditional(self):
        b=TemporalBayes()
        b.hear(speech("开始稀释",1),1)
        b.infer(event(2))
        r=b.infer(event(7,"摇瓶"))
        self.assertTrue(r['recovery'])
        self.assertEqual(r['target'],'持稳')
        self.assertAlmostEqual(sum(r['distribution'].values()),1)
        b.boundary()
        self.assertIsNone(b.outstanding)
        self.assertFalse(b.infer(event(10,'摇瓶'))['recovery'])

    def test_still_life_is_not_training_evidence(self):
        n=Navigation()
        for t in (1,5,9):
            e=dict(event(t),hand_count=0)
            self.assertIsNone(n.anticipate(e))
            self.assertIn("withheld",e)
        self.assertFalse(n.network.pending)
        self.assertFalse(n.network.history)

    def test_reset_hands_on_cut(self):
        n=Navigation()
        segment=None
        for i in range(16):
            row=dict(action="摇瓶", strict_action="摇瓶", seconds=i/12,cut=i==8,hand_visible=i<8)
            segment=n.observe(row,[],0,{}) or segment
        self.assertEqual(segment["hand_count"],0)
