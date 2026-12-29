# 把一次口述与附近的视觉观测配对。主要检查说到了什么、对应器材是否同时出现、证据是否仍然有效。
"""把最终话语绑定到采集时刻相近的独立检测帧。"""
import re

from guidance.prompts import PROMPTS

NAMES = ("滴定管", "量筒", "移液管", "锥形瓶", "容量瓶", "烧杯", "试剂瓶", "洗瓶")
BEFORE, AFTER = 0.55, 0.55
MAX_GAP = 0.9


# 将单帧检测框和刻线整理成带时间戳的观测记录，使后面的规则不依赖具体检测模型。
def observation(seconds, items, scales):
    """保留与器材框明确关联的刻线，避免用另一支管的刻度匹配。"""
    targets = []
    for i, obj in enumerate(items):
        marks = max((len(g["reference_lines"]) for g in scales
                     if g.get("detection_index") == i), default=0)
        targets.append(dict(name=obj["name"], score=obj["score"], track_id=obj.get("track_id"),
                            reference_lines=marks, xyxy=obj["xyxy"]))
        if "vessel" in obj:
            targets[-1]["vessel"] = obj["vessel"]
    return dict(seconds=round(seconds, 3), objects=targets)


# 用关键词和正则表达式将口述转成操作意图以及需要看见的器材。相似词可能代表不同步骤。
def requirements(text):
    text = re.sub(r"\s+", "", text)
    if re.search(r"不|没|别|停止|取消|等一下|暂缓|先停|错了|还未|尚未|能否|是否|怎么|如果|假如|吗|呢|[?？]", text):
        return None, "疑问、否定或条件句，不触发提示"
    names = [n for n in NAMES if n in text]
    read = re.search(r"读数|读出.{0,6}(示数|体积|刻度)|读取.{0,6}(示数|体积|刻度)|读.{0,8}(刻度|液面|体积|示数)|观察.{0,6}(液面|刻度)|(?:核对|检查|确认).{0,6}刻度|看.{0,5}刻度|凹液?面.{0,8}刻度", text)
    level = re.search(r"调[整节]?.{0,6}液面|液面.{0,4}调|调[整节]?.{0,6}刻度", text)
    rinse = "润洗" in text
    titrate = re.search(r"(开始|准备|进行|继续|我要|打算)(进行)?(酸碱)?滴定(?!管)", text)
    rules = [key for key, hit in (("read", read), ("level", level), ("rinse", rinse),
                                   ("titrate", titrate)) if hit]
    if len(rules) > 1:
        return None, "一句中出现多个操作，请分开描述"
    if not rules:
        if names and re.search(r"拿起|取下|取用|拿取|检查|确认|这是|拿着|取出|使用|手里是", text):
            rules = ["inspect"]
        else:
            return None, "没有听到明确的器材和操作"
    key = rules[0]
    scaled = None
    if key in ("read", "level"):
        choices = [name for name in names if name in ("滴定管", "量筒", "移液管")]
        if not names:
            choices = names = ["滴定管"]
        if len(choices) != 1:
            return None, "请明确要看哪一种带刻度的器材"
        scaled = choices[0]
    elif key == "titrate":
        names = list(dict.fromkeys(names + ["滴定管", "锥形瓶"]))
    elif key == "rinse" and not names:
        return None, "请说出准备润洗的器材"
    return (key, names, scaled), None


# 从历史中截取说话前后的一小段，只在这段时间内查找符合要求的器材组合。
def match(utterance, history):
    """只在同一个窗口内的连续帧匹配后，才生成面向实验者的意图与提示。"""
    start, end = utterance["start_seconds"], utterance["end_seconds"]
    # 起点向前留余量、终点向后留余量，用来容纳先拿器材后开口等自然时差。
    frames = [f for f in history if start - BEFORE <= f["seconds"] <= end + AFTER]
    result = dict(**utterance, status="unconfirmed", reason="", intent=None, hint=None,
                  required=[], evidence=[], rule=None)
    def hold(reason):
        result["reason"] = reason
        return result

    if utterance.get("partial") or utterance.get("incomplete"):
        return hold("语音未结束")
    req, reason = requirements(utterance["text"])
    if not req:
        return hold(reason)
    key, names, scaled = req
    result["required"] = names
    result["scale_required"] = scaled
    if not frames:
        return hold("同期没有视觉检测结果")
    last = None
    seen = set()
    has_scale = False
    ambiguous = False
    pair = None
    for frame in frames:
        candidates = {n: [] for n in names}
        for obj in frame["objects"]:
            if obj["name"] in candidates and obj["score"] >= (0.32 if obj["reference_lines"] >= 3 else 0.50):
                candidates[obj["name"]].append(obj)
                seen.add(obj["name"])
        if scaled:
            choices = [o for o in candidates[scaled] if o["reference_lines"] >= 3]
            has_scale |= bool(choices)
            ambiguous |= len(choices) > 1
            candidates[scaled] = choices if len(choices) == 1 else []
        if not all(candidates.values()):
            last = None
            continue
        current = dict(seconds=frame["seconds"], objects=[
            max(candidates[n], key=lambda x: x["score"]) for n in names])
        if last and 0.05 <= current["seconds"] - last["seconds"] <= MAX_GAP:
            same = all(a["track_id"] is None or b["track_id"] is None or a["track_id"] == b["track_id"]
                       for a, b in zip(last["objects"], current["objects"]))
            if same and current["seconds"] >= start and last["seconds"] <= end:
                pair = [last, current]
        last = current
    if ambiguous:
        return hold("同期有多个刻度目标，请单独展示目标器材")
    missing = [n for n in names if n not in seen]
    if missing:
        return hold("同期未检出" + "、".join(missing))
    if scaled and not has_scale:
        return hold(f"看到了{scaled}，尚未匹配到该器材的连续刻线")
    if pair and end - pair[-1]["seconds"] > 1.5:
        return hold("话音结束时器材已不在近期画面中")
    if pair is None:
        return hold("缺少连续两帧一致的器材证据")
    intent, hint = PROMPTS[key]
    result.update(status="matched", rule=key, evidence=pair, reason="话语与同期画面匹配",
                  intent=intent, hint=hint)
    return result

