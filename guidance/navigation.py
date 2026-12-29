# 将视觉、语音和画面文字的证据合并。先确认当前动作，再预测下一动作，最后检查能否播报。
"""王会丽论文第3、4章的滴定场景适配。分数不是实测准确率。"""
from collections import Counter, deque
from math import log2, sqrt, isfinite
from pathlib import Path
import csv
import re

LABELS = ("持稳", "倾倒", "摇瓶")
NEXT = {"加入指示剂": "摇瓶", "初读": "开始滴定", "开始滴定": "摇瓶", "终点": "终读"}
HINTS = {"开始滴定": "请核对开始滴定前的记录。", "摇瓶": "请核对锥形瓶的摇动手法。",
         "终点": "请留意终点判据，系统没有确认终点。", "终读": "请核对最终读数和单位。"}
# 未知阶段只预测下一段不同的稳定动作，不推断实验进度。
for before in LABELS:
    for after in LABELS:
        if before != after:
            for prefix in ("","提前:","配液:"):
                NEXT[prefix+"视频:"+before+"→"+after] = after
HINTS.update({"持稳":"请留意器材是否保持稳定。","倾倒":"请核对倾倒前的器材与试剂。"})
VERSION = "titration-bn3h"


# 信息熵等于各类别概率乘以自身概率的以二为底的对数，求和后取负。分数越均匀，判断越不确定。
def entropy(p):
    return -sum(x * log2(x) for x in p if x > 0)


# 各来源先分别归一化，再依据自身确定程度以及与其他来源的一致程度分配权重。
def fusion(inputs):
    """单类焦元及全集。对相关的画面字幕降权，未分配质量留给未知。"""
    sources = {}
    for key, scores in inputs.items():
        a = [float(scores.get(k, 0)) for k in LABELS]
        if all(isfinite(x) and x >= 0 for x in a) and sum(a):
            sources[key] = [x / sum(a) for x in a]
    if not sources:
        return dict(scores={}, unknown=1., conflict=0., weights={})
    raw = {}
    for k, p in sources.items():
        # Jensen–Shannon 散度等于平均分布的熵减去两个分布各自熵的平均值。越小表示意见越接近。
        js = [entropy([(x+y)/2 for x,y in zip(p,q)]) - (entropy(p)+entropy(q))/2
              for j,q in sources.items() if j != k]
        # 用与其他通道的平均相似度估计可信度，移除贡献用相似度和近似。
        similarity = sum(1-x for x in js)
        trust = similarity / len(js) if js else 1
        raw[k] = max(.01, 1-entropy(p)/log2(3)) * (.1+trust) * (1+similarity)
    weights = {k: v/sum(raw.values()) for k,v in raw.items()}
    mass, unknown, survival = [0.]*3, 1., 1.
    for k,p in sources.items():
        reliability = {"ocr": .4, "speech": .8, "vision": .95}[k] * (.5+.5*weights[k])
        b = [x*reliability for x in p]
        u = 1-reliability
        # 同一类别的联合支持来自三种情况。双方都支持它，或一方支持而另一方保留未知。
        joint = [x*y + x*u + unknown*y for x,y in zip(mass,b)]
        normalizer = sum(joint)+unknown*u
        # 累计保留没有发生冲突的比例，最后用 1 减去它得到综合冲突量。
        survival *= normalizer
        mass = [x/normalizer for x in joint]
        unknown = unknown*u/normalizer
    return dict(scores=dict(zip(LABELS,mass)), unknown=unknown, conflict=1-survival, weights=weights)


# 按时间截取器材和文字线索，保留反例标记，避免把教学中的错误示范当作正面证据。
def context(frames, start, end, patterns):
    names, words = set(), set()
    for f in frames:
        if start <= f["seconds"] <= end:
            names.update(x["name"] for x in f.get("objects", []) if x["score"] >= .5)
            text = f.get("ocr") or ""
            if re.search("错误|禁止|不要|切勿|不应|避免|前后振摇|左右振摇", text):
                words.add("反例")
            words.update(k for k,v in patterns.items() if re.search(v,text))
    return sorted(names), sorted(words)


# 同一动作段可能包含多帧。先汇总每类分数，再检查动作、语音与文字是否互相矛盾。
def evidence(rows, frames, patterns, speech=None):
    start, end = rows[0]["seconds"], rows[-1]["seconds"]
    objects, words = context(frames, start-.55, end+.001, patterns)
    vectors = [r["model_scores"] for r in rows if r.get("model_scores")]
    inputs = {"vision": {k:sum(v.get(k,0) for v in vectors) for k in LABELS}}
    if speech:
        inputs["speech"] = {speech:1}
    if len(words)==1 and words[0] in LABELS:
        inputs["ocr"] = {words[0]:1}
    info = fusion(inputs)
    label = rows[-1]["action"]
    conflict = ("反例" in words or any(w != label for w in words)
                or (speech is not None and label != speech))
    if vectors:
        avg = {k:inputs["vision"][k]/len(vectors) for k in LABELS}
        conflict |= max(avg.values()) >= .65 and max(avg,key=avg.get) != label
    info.update(objects=objects, ocr_actions=words, disputed=bool(conflict))
    return info


# 从复核记录按版本、情境和独立场次筛选样本。连续多帧来自同一场实验，不能重复计入验证次数。
def validation(path=None):
    """每种转移每个独立场次只采一条，重复场次一律剔除。"""
    path = Path(path) if path else Path(__file__).with_name("review.csv")
    counts, seen = {}, {}
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r.get("context")
            run = (r.get("run") or "").strip()
            if (not run or r.get("当前证据充分") != "True" or not (r.get("actual") or "").strip() or r.get("version") != VERSION or key not in NEXT
                    or r.get("predicted") != NEXT[key] or r.get("source") != "independent"):
                continue
            pair = (key,run)
            seen[pair] = None if pair in seen else r.get("actual")
    for (key,run), actual in seen.items():
        if actual:
            counts.setdefault(key,Counter())[actual] += 1
    return counts


# 用 Wilson 置信区间下限衡量准确率的不确定性。样本很少时，即便全部命中，下限仍可能不够高。
def reliability(counts, key):
    data = counts.get(key, {})
    n, k = sum(data.values()), data.get(NEXT[key],0)
    z = 1.96
    p = k/n if n else 0
    lower = ((p+z*z/(2*n)-z*sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)) if n else 0
    return dict(samples=n, hits=k, lower95=lower, posterior=(k+1)/(n+2) if n else None,
                passed=n>=20 and lower>=.8)


class Navigation:
    def __init__(self):
        self.rows = deque(maxlen=30)
        self.previous = None
        self.active = None
        try:
            self.counts = validation()
        except (OSError,UnicodeError,csv.Error):
            self.counts = {}
        self.last = None
        self.issued = set()
        from .bayes import TemporalBayes
        self.network = TemporalBayes()
        self.hands = deque(maxlen=120)

    # 把当前动作交给时序模型。模型选择暂缓时保留原因，但不发出下一动作提示。
    def anticipate(self, event):
        result = self.network.infer(event)
        event["scene"] = self.network.scene
        if not result:
            return
        event["bayes"] = result
        if result["abstain"]:
            return
        label,t = event["action"],event["seconds"]
        target = result["target"]
        key = "视频:"+label+"→"+target
        if result["indicator"] and target=="摇瓶":
            key="加入指示剂"
        # 新增路径单独复核，不借用原有相同标签的正确次数。
        if result["early_release"]:
            key="提前:"+key
        elif result["recovery"]:
            key="配液:"+key
        self.issued.discard(key)
        prob = result["distribution"][target]
        # 同时检查当前动作质量、预测概率、领先幅度和历史量。语音还要通过独立场次的验证门槛。
        ready = (event.get("hand_count") is not None and event["scores"].get(label,0) >= .55 and prob>=.80
                 and result["margin"]>=.30 and result["history_count"]>=5)
        pred = self.predict(key,t,ready)
        pred.update(transition_probability=prob,scene=self.network.scene,**result)
        return pred

    # 把连续一致的帧合成一个动作事件。常规和谨慎结果分歧时重新积累，避免每帧都触发预测。
    def observe(self, row, frames, stage, patterns):
        t = row["seconds"]
        label = row.get("action")
        if row.get("cut") or (self.last is not None and not 0 < t-self.last <= .55):
            self.rows.clear()
            self.active = self.previous = None
            self.network.boundary()
            self.hands.clear()
            if self.last is not None and t <= self.last:
                from .bayes import TemporalBayes
                self.network = TemporalBayes()
        if "hand_visible" in row:
            self.hands.append((t, bool(row["hand_visible"])))
        self.network.update(t)
        self.last = t
        if label not in LABELS or label != row.get("strict_action"):
            self.rows.clear()
            self.active = None
            return
        if self.rows and self.rows[-1]["action"] != label:
            self.rows.clear()
            self.active = None
        self.rows.append(row)
        if self.active or len(self.rows)<3 or t-self.rows[0]["seconds"] < .45:
            return
        info = evidence(self.rows,frames,patterns)
        required = {"摇瓶":{"锥形瓶"}, "倾倒":{"烧杯","试剂瓶","滴定管","量筒"}, "持稳":{"滴定管","锥形瓶"}}
        supported = bool(required[label].intersection(info["objects"]))
        self.active = label
        event = dict(start=self.rows[0]["seconds"], seconds=t, action=label, previous=self.previous,
                     stage=stage, supported=supported, **info)
        if "hand_frames" in row:
            event["hand_count"] = row["hand_frames"]
        elif self.hands:
            event["hand_count"] = sum(visible for stamp,visible in self.hands if t-stamp < 2)
        else:
            event["hand_count"] = None
        self.previous = label
        return event

    # 把情境键映射为候选提示，分别记录当下证据是否充分和最终是否允许播报。
    def predict(self,key,t,ready):
        if key not in NEXT or key in self.issued:
            return
        self.issued.add(key)
        quality = reliability(self.counts,key)
        return dict(version=VERSION, seconds=t, context=key, predicted=NEXT[key],
                    supported=ready, eligible=bool(ready and quality["passed"]), **quality)
