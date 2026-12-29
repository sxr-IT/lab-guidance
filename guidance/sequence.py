# 用有限状态机记录实验进度。stage 表示已核对到哪一步，动作标签和实验步骤是不同层次的信息。
"""将定稿语音与同期器材、动作对齐。只记录证据，不认证实验完成。"""
from collections import deque
import re

# 列表顺序决定期望的实验顺序。每项第一部分是步骤名，第二部分是能命中该步骤的表达式。
STEPS = [
    ("初读", r"初始读数|初读数?|起始读数|滴定前.{0,4}读数"),
    ("开始滴定", r"(?:开始|进行|准备|继续)(?:酸碱)?滴定(?!管)"),
    ("终点", r"(?:到达|达到|已到|即为)(?:滴定)?终点|停止滴定|滴定结束"),
    ("终读", r"终读数?|最终读数|末读数|滴定后.{0,4}读数"),
]
ACTIONS = {"摇瓶": r"摇瓶|摇动锥形瓶|摇动瓶子|摇动锥瓶|摇晃锥形瓶|摇匀锥形瓶|振摇锥形瓶",
           "倾倒": r"倾倒|倒入|倒进|将溶液加入滴定管", "持稳": r"持稳|保持.{0,4}稳定|稳住"}
# 同一句话若含否定、疑问或计划用语，就不能直接当成已经执行的动作。
BLOCK = re.compile(r"不|未|没|别|请|避免|如果|假如|能否|不要|是否|错误|能不能|可否|需要|准备|打算|将要|吗|应该|怎么|[?？]")
REMIND = {"开始滴定": "请核对是否已经记录初始读数。", "终点": "请核对本轮滴定的起始记录。",
          "终读": "请先核对终点记录，再检查最终读数。"}


class Procedure:
    def __init__(self):
        self.stage = 0
        self.actions = deque(maxlen=600)
        self.last = None

    # 保留近期动作证据，等语音定稿后再按时间回查。
    def observe(self, row):
        if row.get("strict_action") is not None:
            if row.get("cut") or (self.actions and row["seconds"] <= self.actions[-1]["seconds"]):
                self.actions.clear()
            self.actions.append(row)

    # 先过滤歧义，再对照器材和动作，最后检查步骤顺序。查看 stage_before 与 stage_after 就能知道是否推进。
    def align(self, speech, frames):
        from alignment.match import match
        if speech.get("partial") or speech.get("incomplete"):
            return None
        text = re.sub(r"\s+", "", speech["text"])
        start, end = speech["start_seconds"], speech["end_seconds"]
        steps = [name for name, pattern in STEPS if re.search(pattern, text)]
        verbs = [name for name, pattern in ACTIONS.items() if re.search(pattern, text)]
        if not steps and not verbs:
            return None
        if self.last is not None and (end < self.last or end - self.last > 300):
            self.stage = 0
            self.last = None
        result = dict(seconds=end, text=speech["text"], stage_before=self.stage, stage_after=self.stage,
                      terms=steps + verbs, evidence=[], reminder="", status="待核对")
        if BLOCK.search(text) or "我要" in text or len(steps) + len(verbs) != 1:
            result["status"] = "非肯定或多义，暂缓"
            return result
        if verbs:
            verb = verbs[0]
            # 使用窗口末时刻落在语音区间附近的稳定判断，避免未来画面回填。
            runs = []
            conflicting = []
            for row in self.actions:
                t = row["seconds"]
                if not start - 0.55 <= t <= end + 0.55:
                    continue
                if (row["strict_action"] == row["action"] and row["action"] in ACTIONS
                        and row["action"] != verb and start <= t <= end):
                    conflicting.append(t)
                valid = row["strict_action"] == verb and row["action"] == verb
                if not valid or (runs and t - runs[-1] > 0.55):
                    runs = []
                if valid:
                    runs.append(t)
                    if len(runs) >= 3 and runs[-1] - runs[0] >= 0.15 and t >= start:
                        from .navigation import evidence
                        sample = [x for x in self.actions if runs[0] <= x["seconds"] <= t]
                        info = evidence(sample, frames, ACTIONS, verb)
                        result["fusion"] = info
                        if info["disputed"] or info["conflict"] > .45 or (
                                info["scores"] and info["scores"].get(verb,0) < .45):
                            result.update(status="证据冲突，请核对动作", evidence=[])
                        else:
                            result.update(status="动作与话语一致", evidence=[runs[0], t])
                        break
            if not result["evidence"] and len(conflicting)>=3:
                result.update(status="证据冲突，请核对动作")
            return result

        step = steps[0]
        idx = [name for name, _ in STEPS].index(step)
        # 复用器材与刻线核对，原句先通过上面的否定与多义过滤。
        query = "开始滴定" if idx in (1, 2) else "读取滴定管刻度"
        check = match(dict(start_seconds=start, end_seconds=end, text=query), frames)
        if not check.get("intent"):
            result["status"] = check["reason"]
            return result
        result["evidence"] = [f["seconds"] for f in check["evidence"]]
        if idx == 0 and self.stage == 1 and self.last is not None and end-self.last < 5:
            result["status"] = "重复口述"
            return result
        if idx == 0:
            self.stage = 1
        # 只有当前进度与本句指向的步骤衔接时才向前走。重复说同一步不能连续推进。
        elif self.stage == idx:
            self.stage += 1
        elif self.stage == idx + 1:
            result["status"] = "重复口述"
            return result
        else:
            result.update(status="缺少前序证据", reminder=REMIND[step])
            return result
        self.last = end
        result.update(stage_after=self.stage, status="口述与器材顺序相符")
        return result
