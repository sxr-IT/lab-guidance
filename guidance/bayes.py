# 预测未来 12 秒内首个不同的稳定动作。保留未观察到变化这一结果，避免动作持续时被迫猜一个新动作。
"""滴定动态贝叶斯网络。预测对象是未来 12 秒首次可观察的不同动作。"""
from collections import Counter, defaultdict, deque
import re

NONE = "未观察到变化"
WINDOW = 12
NAMES = ("持稳", "倾倒", "摇瓶")
# P(混合阶段 | 已核对步骤)，没有确认步骤时为弱先验。
# 按实验阶段取混合操作的初始概率。还没有看到当前证据时，模型以它作为起点。
MIX_PRIOR = (.2, .35, .9, .03, .01)
# 观察似然比，工程初值，不是论文实验概率。
CUES = ((r"指示剂|酚酞|甲基橙|摇[动瓶匀]|半滴|滴定速度|滴定操作|滴定的速度", 14.),
        (r"排气泡|润洗|装液|加至|调[整节]|稀释|调至", .12),
        (r"终读|最终读数|滴定结束|消耗体积", .05))
BLOCK = re.compile("不|没|未|别|请|错误|禁止|是否|假如|如果|怎么|吗|准备|打算|[?？]")


# tables 是条件计数表，history 保存近期动作，pending 保存仍在等待后续证据的预测窗口。
class TemporalBayes:
    def __init__(self):
        self.tables = defaultdict(Counter)
        self.history = deque(maxlen=32)
        self.pending = deque()
        self.cue = self.task = None
        self.until = -1
        self.outstanding = None
        self.last = None
        self.scene = 0

    # 切镜时清空未结算窗口和短期线索。已经完成的历史统计仍可供同一次会话使用。
    def boundary(self):
        # 未满预测期的窗口右删失，不把丢帧或转场计作无动作。
        self.scene += 1
        self.history.clear()
        self.pending.clear()
        self.cue = self.task = None
        self.until = -1
        self.outstanding = None

    # 只使用已经送达的定稿。语句影响当前语境，不能回头改变它到达之前已经发出的预测。
    def hear(self, speech, delivered):
        if speech.get("partial") or speech.get("incomplete"):
            return
        text = speech["text"]
        if BLOCK.search(text.replace("不褪色","").replace("没有褪","")):
            self.cue = None
            # 否定或问题撤回操作意图，但不能据此解除读数、排气和冲洗的抑制。
            if self.task_at(delivered) not in ("读数","排气","冲洗"):
                self.task = None
            return
        tasks = (("指示剂",r"(?:加|滴)(?:入|加)(?:少量|几滴|[一二三两0-9]+滴)?(?:指示剂|酚酞|甲基橙)"),
                 ("读数",r"终点颜色|不褪色|没有褪|最终读数|消耗体积|到达滴定终点"),
                 ("排气",r"气泡|排气"), ("配液",r"稀释|量取|试剂瓶中加入"),
                 ("冲洗",r"冲洗|冲下"), ("取液",r"放出|量取|毫升.*液|尖端|调至|润洗"))
        for name,pattern in tasks:
            if re.search(pattern,text):
                self.task = (delivered,speech["end_seconds"],name)
                break
        matches = [lr for pattern,lr in CUES if re.search(pattern,text)]
        if matches:
            self.cue = (delivered,speech["end_seconds"],matches[0]) if len(matches)==1 else None

    # 同时检查语音送达时间与原句结束时间，防止提前使用未来信息或沿用过期指令。
    def task_at(self, t):
        if self.task and self.task[0]<=t and 0<=t-self.task[1]<=15:
            return self.task[2]

    # 窗口到期仍无变化就记一次持续，遇到首个不同动作就结算并移除，防止一条样本反复计数。
    def update(self, t, event=None):
        """时间推进后结算到期窗口。跨镜头或未到期的窗口从不填成失败。"""
        while self.pending and self.pending[0][0]+WINDOW < t:
            stamp,keys = self.pending.popleft()
            for key in keys:
                self.tables[key][NONE] += 1
        if event is None:
            return
        for stamp,keys in list(self.pending):
            if event.get("start",t)>stamp and event["action"] != keys[0][0]:
                for key in keys:
                    self.tables[key][event["action"]] += 1
                self.pending.remove((stamp,keys))

    # 先判断当前证据可否使用，再更新历史、估计转移概率、决定输出还是暂缓。
    def infer(self, event):
        t,action,stage = event["seconds"],event["action"],event["stage"]
        if self.last is not None and t <= self.last:
            self.__init__()
        self.last = t
        if not event["supported"] or event["disputed"]:
            self.update(t)
            return
        if event.get("hand_count") is not None and event["hand_count"] < 3:
            self.update(t)
            event["withheld"] = "手部证据不足"
            return
        self.update(t,event)
        recent = [e for e in self.history if t-e["seconds"]<=WINDOW]
        flask = "锥形瓶" in event.get("objects",[])
        change = any(e["action"] != action for e in recent)
        task = self.task_at(t)
        prior = MIX_PRIOR[stage]
        # 概率 p 转成赔率 p 除以 1 减 p。每条提示用乘法调整赔率，最后再转回概率。
        odds = prior/(1-prior)
        if self.cue and self.cue[0]<=t and 0<=t-self.cue[1]<=18:
            odds *= self.cue[2]
        if flask:
            odds *= 2
        if any(e["action"]=="摇瓶" for e in recent):
            odds *= 5
        if task in ("取液","排气","配液","读数"):
            odds *= .04
        # 例如赔率为 3 时，概率是 3 除以 4，即 75%。这里表示混合语境的可能性。
        mix = odds/(1+odds)
        # Already confirmed transitions need not consume the entire 12s lookahead.
        # The original prediction still uses its own fixed 12s evaluation window.
        early = False
        if self.outstanding and t < self.until:
            issued, source, expected = self.outstanding
            if action != source and event.get("start", t) > issued:
                # Only the FIRST distinct successor can close this gate early.
                self.outstanding = None
                early = (action == expected and t-issued >= 4
                         and event["scores"].get(action,0) >= .55 and
                         ((action=="持稳" and flask and mix>=.70) or
                          (action=="摇瓶" and mix<=.30 and flask)))
        self.history.append(event)
        # 父节点为当前动作、阶段、容器和近期变化。稀疏行向上一级收缩。
        # 从只看当前动作，逐层增加阶段、锥形瓶和近期变化。细分条件样本太少时借用上层估计。
        keys = [(action,), (action,stage,flask), (action,stage,flask,change)]
        self.pending.append((t,keys))
        targets = [x for x in NAMES if x != action]
        # 两个二值节点。转移存在性与转移方向分开更新。
        prob_change = .6 if change else .4
        first = targets[0]
        # 混合阶段优先摇瓶，其他阶段主要在倾倒和持稳之间切换。
        prob_first = .8 if action=="摇瓶" else .90
        for i,key in enumerate(keys):
            # 各层只吸收更细分组之外的样本，避免重复使用同一观察。
            row = self.tables[key]
            if i+1 < len(keys):
                row = row - self.tables[keys[i+1]]
            moves = sum(row[k] for k in targets)
            strength = 4 if i==0 else 8
            # 平滑后的概率等于先验折算的成功次数加观察到的成功次数，再除以先验量与实际观察总量之和。
            prob_change = (strength*prob_change + moves)/(strength+moves+row[NONE])
            prob_first = (strength*prob_first + row[first])/(strength+moves)
        # 语境影响后继方向，避免全片的高频转移压过当前阶段。
        if action != "摇瓶":
            prob_first = (1-mix)*prob_first + mix*.08
        if action=="倾倒" and not flask and mix<.5:
            prob_change *= .75
        # 口述加指示剂只是上下文。需等到观察到加液姿态，才考虑后继混合。
        indicator = task=="指示剂" and action=="倾倒" and stage in (0,1,2)
        if indicator:
            prob_change = (prob_change+3*.85)/4
            prob_first = (prob_first+3*.10)/4
        # Auxiliary conditional prior: after active mixing while preparing a
        # solution, returning to a steady grip is likelier than a second pour.
        # Only use a recent, explicit preparation cue and a flask observation.
        recovery = (stage==0 and task=="配液" and action=="摇瓶" and flask
                    and change and mix<=.3 and "试剂瓶" in event.get("objects",[]))
        if recovery:
            prob_first = (prob_first + .90)/2
            prob_change = (prob_change + .70)/2
        # 有变化的概率乘以变化后的类别比例，得到每个后继的概率。剩余部分归给持续不变。
        dist = {first:prob_change*prob_first,targets[1]:prob_change*(1-prob_first),NONE:1-prob_change}
        target = max(dist,key=dist.get)
        # 最高分减去第二高分。两者很接近时，最可能的答案也可能不够可靠。
        margin = dist[target]-sorted(dist.values())[-2]
        reason = ""
        if stage in (3,4):
            reason = "已到终点或终读"
        elif task in ("排气","读数","冲洗"):
            reason = "当前操作超出三类动作"
        elif task == "配液" and action=="持稳" and not any("量筒" in e.get("objects",[]) for e in recent+[event]):
            reason = "配液缺少量取器材"
        elif task in ("取液","配液") and target=="摇瓶":
            reason = "混合证据不足"
        elif stage not in (0,2) and not indicator:
            reason = "等待步骤核对"
        elif target==NONE:
            reason = "当前动作更可能持续"
        elif t < self.until and not early:
            reason = "窗口重叠"
        elif stage==2 and (target!="摇瓶" or not flask or "滴定管" not in event.get("objects",[])):
            reason = "步骤或器材不符"
        elif dist[target]<.50 or margin<.12:
            reason = "后验概率不足"
        elif len(recent)==0 and mix<.6 and not indicator:
            reason = "缺少近期上下文"
        if not reason:
            self.until = t+WINDOW
            self.outstanding = t,action,target
        return dict(early_release=early,recovery=recovery,indicator=indicator,task=task,distribution=dist, mix=mix, change=prob_change, margin=margin,
                    history_count=sum(self.tables[keys[0]].values()), abstain=reason,
                    target=target, horizon=WINDOW)
