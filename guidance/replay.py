# 用保存的时间线重放一次会话，方便在同一输入上比较两个版本，无需再次启动摄像头和麦克风。
"""python -m guidance.replay 日志路径 输出目录。只回放原始帧和定稿语音。"""
import csv,json,sys,io
from pathlib import Path
from types import SimpleNamespace
from queue import Queue
from collections import Counter
from contextlib import redirect_stdout
from live import Session


# 按日志顺序把原始观测送回 Session。后续动作只用于事后对照，自动标签仍需要人看原片复核。
def replay(source,dest):
    dest.mkdir(parents=True,exist_ok=True)
    log=io.StringIO()
    s=Session(log)
    l=SimpleNamespace(events=Queue())
    with source.open(encoding="utf8") as stream, redirect_stdout(io.StringIO()):
        for line in stream:
            r=json.loads(line)
            kind=r.pop("event")
            if kind=="frame":
                s.see(r)
            elif kind=="action":
                s.action(r)
            elif kind=="decision":
                l.events.put(dict(text=r["text"],start_seconds=r["start_seconds"],end_seconds=r["end_seconds"],
                                  partial=False,incomplete=r.get("incomplete",False)))
                s.update(l,r["decided_seconds"])
    events=[json.loads(t) for t in log.getvalue().splitlines()]
    events=[e for e in events if e['event'] in ('video_event','semantic','prediction')]
    with (dest/'events.jsonl').open('x',encoding='utf8') as f:
        for e in events:
            print(json.dumps(e,ensure_ascii=False),file=f)
    with (dest/'视频理解.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['起点秒','确认秒','近两秒手部帧数','抑制原因','前一动作','当前动作','阶段序号','同期器材','器材支持','证据冲突','动作支持质量','未知质量'])
        for e in events:
            if e['event']=='video_event':
                w.writerow([e['start'],e['seconds'],e.get('hand_count'),e.get('withheld'),e['previous'],e['action'],e['stage'],'、'.join(e['objects']),
                            e['supported'],e['disputed'],round(e['scores'].get(e['action'],0),3),round(e['unknown'],3)])
    # 以下仅在预测全部结束后做回顾性检查，不反馈给在线模型。
    with (dest/'预测复核.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['version','run','context','predicted','source','actual','候选秒','窗口终点','后续自动标签','后续确认秒','当前证据充分','允许播报'])
        for i,e in enumerate(events):
            if e['event'] != 'prediction':
                continue
            t=e['seconds']
            end=t+e.get('horizon',0)
            prior=e['context'].split(':')[-1].split('→')[0]
            if e["context"]=="加入指示剂":
                prior="倾倒"
            future=next((x for x in events[i+1:] if x['event']=='video_event' and t<x['seconds']<=end
                         and x.get("scene")==e.get("scene") and x['start']>t and x['action']!=prior and x['supported'] and not x['disputed']),{})
            w.writerow([e['version'],(source.parent.name if source.name=='timeline.jsonl' else source.stem),e['context'],e['predicted'],'unreviewed','',t,
                        round(end,3) if end>t else '',future.get('action',''),future.get('seconds',''),
                        e['supported'],e['eligible']])
    with (dest/'贝叶斯推断.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['秒','当前','语境','提前恢复','配液恢复','混合阶段概率','持稳','倾倒','摇瓶','未观察到变化','历史窗口数','暂缓原因'])
        for e in events:
            if 'bayes' not in e:
                continue
            b=e['bayes']
            w.writerow([e['seconds'],e['action'],b['task'],b.get('early_release'),b.get('recovery'),round(b['mix'],4),
                        *[round(b['distribution'].get(k,0),4) for k in ('持稳','倾倒','摇瓶','未观察到变化')],
                        b['history_count'],b['abstain']])
    print(Counter(e['event'] for e in events))
    print(Counter(e.get('status') for e in events if e['event']=='semantic'))
    print(Counter(e['action'] for e in events if e['event']=='video_event' and e['supported'] and not e['disputed']))
    return events

if __name__=='__main__':
    replay(Path(sys.argv[1]),Path(sys.argv[2]))
