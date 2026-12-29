# 模型的分数只描述画面像哪类动作。这里根据方向、速度、器材和手部配对检查这个判断。
"""以最近 24 帧的可见证据复核动作，输出常规和谨慎两种判断。"""

import numpy as np
from .motion import flasks


# 用手物交互和光流修正原始类别，返回动作编号，编号对应 actions 中的 NAMES。
def correct(a, motion, prior):
    moving = np.percentile(motion[1:, 3], 75) > 0.3
    tilted = a[:, 9] > 0.4
    separated = a[:, -1] > 0.5
    cup = a[:, 4] > 0.5
    flask = a[:, 5] > 0.5
    present = a[:, 25] > 0
    if (separated & tilted & present & ~flask).mean() >= 1 / 3 and separated.mean() >= 0.66:
        return 1
    if (cup & tilted & (a[:, 3] == 0)).mean() >= 0.5 and moving and (a[:, 24] > 0).mean() < 0.25:
        return 1
    if flask.mean() >= 0.5 and moving:
        return 2
    if (a[:, 0].mean() >= 0.5 or flask.mean() >= 0.5 or cup.mean() >= 0.5) and not moving:
        return 0
    return int(prior)


# 从窗口中取出可用于判断方向的位移，供后续统计换向次数。
def velocities(w):
    out = []
    for j, t in enumerate(w):
        hv = None
        if j and t["palm"] and w[j - 1]["palm"] and not t["cut"]:
            hv = np.array(t["palm"]) - w[j - 1]["palm"]
            if np.linalg.norm(hv) > t["size"] * 0.7:
                hv = None
        out.append((t["v"], hv))
    return out


# 把逐帧轨迹压缩成窗口统计量。切镜以后需要重新积累运动，不应把前后两个场景连成一次摇瓶。
def summarize(w, rows):
    # Reset geometric evidence after a cut, preserving the previous classifier as fallback.
    cut = max([j for j, t in enumerate(w) if t["cut"]] or [0])
    w = w[cut:]
    rows = rows[cut:]
    dual = np.array([sorted(r["hands"], key=lambda v: v[1]) for r in w if len(r["hands"]) == 2])
    stable = 0
    if len(dual) >= 12:
        span = np.linalg.norm(dual[:, 1] - dual[:, 0], axis=1)
        drift = np.linalg.norm(dual - np.median(dual, axis=0), axis=2)
        stable = float(np.percentile(drift, 80) / max(np.median(span), 1))
    vh = velocities(w)
    v = np.array([d for d, h in vh if d is not None]).reshape(-1, 2)
    paired = np.array([(d, h) for d, h in vh if d is not None and h is not None]).reshape(-1, 2, 2)
    corr = 0
    if len(paired) >= 6:
        a, b = paired[:, 0], paired[:, 1]
        corr = float((a * b).sum() / max(1e-6, np.linalg.norm(a) * np.linalg.norm(b)))
    moves = rev = 0
    direct = 1.0
    pace = 0.0
    if len(v):
        mag = np.linalg.norm(v, axis=1)
        pace = float(np.median(mag))
        moves = int((mag > 0.5).sum())
        direct = float(np.linalg.norm(v.sum(0)) / max(0.001, mag.sum()))
        for axis in v.T:
            y = axis[abs(axis) > 0.35]
            rev = max(rev, int((y[:-1] * y[1:] < 0).sum()))

    def has(item, label):
        return any(b["name"] == label for b in item["boxes"])

    return dict(
        line=sum(bool(t["line"]) for t in w),
        dual=len(dual),
        drift=round(stable, 4),
        valid=len(v),
        paired=len(paired),
        sync=round(corr, 3),
        speed=round(pace, 3),
        active=moves,
        rev=rev,
        straight=round(direct, 3),
        flask=sum(t["kind"] in flasks for t in w),
        cone=sum(t["kind"] == "锥形瓶" for t in w),
        cup=sum(t["kind"] == "烧杯" for t in w),
        bottle=sum(t["kind"] == "洗瓶" for t in w),
        wash=sum(has(r, "洗瓶") and has(r, "烧杯") for r in rows),
        seen=sum(bool(t["hands"]) for t in w),
    )


# 从上往下看每个提前返回。往复运动支持摇瓶，持续可见的斜管和双手姿态可支持倾倒。
def decide(base, f, use_track=True, use_line=True, allow_skip=True):
    if base < 0:
        return -1, "收集两秒画面"
    if use_track and f["flask"] >= 8 and f["active"] >= 8 and f["rev"] >= 3 and f["straight"] < 0.6:
        if f["paired"] >= 6 and f["sync"] >= 0.25:
            return 2, "手和瓶身同步往复运动"
        if f["paired"] < 6 and f["rev"] >= 5 and f["active"] >= 12:
            return 2, "手部不完整，瓶身多次换向"
    if use_line and f["dual"] >= 16 and f["line"] >= 8 and f["drift"] < 0.08:
        return 1, "双手相对稳定，斜管边缘持续可见"
    # 同一冲洗画面可能在烧杯与洗瓶之间切换。共现证据和运动证据必须同时成立。
    if use_track and f["valid"] >= 12 and f["flask"] < 4:
        if allow_skip and f["wash"] >= 8 and f["cup"] + f["bottle"] >= 12 and base in (1, 2):
            return 4, "洗瓶与烧杯同时出现，暂缓提示"
    if use_track and f["cup"] >= 12 and f["valid"] >= 12 and f["flask"] < 4:
        if base == 2 and f["speed"] < 0.25:
            return 0, "烧杯多数时刻基本静止"
        if allow_skip and base == 2 and f["rev"] < 3:
            return 4, "烧杯缺乏连续往复运动"
    if (
        allow_skip
        and use_track
        and f["valid"] >= 12
        and f["active"] >= 8
        and f["straight"] > 0.75
        and f["paired"] >= 6
        and f["sync"] >= 0.25
        and f["line"] < 4
        and f["flask"] < 6
    ):
        return 4, "手和器材主要单向移动，暂缓提示"
    return base, "沿用原手物交互判断"


# 谨慎模式复查摇瓶证据。只向一侧移动可能是在搬瓶，连续性不足就输出待确认。
def guard(r, w):
    if r["final"] != 2:
        return r["final"], r["why"]
    # Use the full 2 s of vessel labels, including frames in which motion estimation restarted.
    count = sum(t["kind"] in flasks for t in w)
    if count < 12:
        return 4, "摇瓶证据不足，瓶身未持续检出"
    if r["paired"] >= 6 and r["active"] >= 12 and r["straight"] > 0.75 and r["rev"] < 3:
        return 4, "手与瓶身主要单向移动"
    if r["valid"] >= 12 and r["active"] < 6 and r["rev"] < 2:
        return 4, "瓶身往复运动证据不足"
    return 2, r["why"]
