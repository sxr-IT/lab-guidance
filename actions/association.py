"""手指到旋转框的距离、局部旋转补检和手物关联特征。"""
from lab_config import config

import cv2
import numpy as np


def local_views(f, p):
    x, y = p.mean(0)
    side = int(np.clip(max(np.ptp(p, axis=0)) * 4.6, 160, 640))
    for angle in [0, 60, -60]:
        center = (float(x), float(y + side * 0.12))
        m = cv2.getRotationMatrix2D(center, angle, 320 / side)
        m[:, 2] += [160 - center[0], 160 - center[1]]
        yield angle, cv2.warpAffine(
            f, m, (320, 320), borderValue=(114, 114, 114)
        ), cv2.invertAffineTransform(m)


def local_search(det, f, h):
    boxes = []
    for hand, p in enumerate(h):
        if not p.any():
            continue
        for angle, crop, inv in local_views(f, p):
            for b in det.predict(crop):
                q = np.array(b["polygon"], np.float32)
                if np.max(np.ptp(q, axis=0)) < 25:
                    continue
                q = cv2.transform(q[None], inv)[0]
                b.update(
                    polygon=q.round(1).tolist(),
                    xyxy=np.r_[q.min(0), q.max(0)].round().astype(int).tolist(),
                    tilt_deg=round((b["tilt_deg"] - angle + 90) % 180 - 90, 2),
                    view=angle,
                    source=hand,
                )
                boxes.append(b)
    return boxes


types = ["滴定管", "移液管", "试剂瓶", "洗瓶", "烧杯", "锥形瓶", "容量瓶", "量筒"]


def grip(hand, b):
    size = max(12, float(np.ptp(hand, axis=0).max()))
    contour = np.array(b["polygon"], np.float32)
    dist = np.array([cv2.pointPolygonTest(contour, tuple(pt), True) for pt in hand]) / size
    # thumb, fingertips and palm; require multiple nearby landmarks
    tip = dist[[4, 8, 12, 16, 20]]
    if (
        dist.max() < -0.13
        or np.sum(dist > -0.20) < 3
        or max(tip.max(), dist[[5, 9, 13, 17]].max()) < -0.15
    ):
        return 0
    return (
        0.40 * (dist > -0.10).mean()
        + 0.35 * (tip > -0.1).mean()
        + 0.25 * np.clip(1 + dist.max() / 0.15, 0, 1)
    )


def dist2(a, b):
    return float(np.linalg.norm(a - b))


def track(h, prior):
    # Number current hands by proximity, with a new ID after a large jump.
    remaining = list(prior)
    current = {}
    pairs = sorted(
        (dist2(p.mean(0), prior[k].mean(0)), i, k) for i, p in enumerate(h) if p.any() for k in prior
    )
    for d, i, k in pairs:
        if d < 100 and k in remaining and i not in current:
            current[i] = k
            remaining.remove(k)
    return current


def encode(b):
    lab = b["name"]
    tilt = abs(b["tilt_deg"]) / 90
    return [float(lab == k) for k in types] + [
        b["score"],
        tilt,
        float(lab in ["试剂瓶", "洗瓶", "烧杯"]) * tilt,
        float(lab in ["锥形瓶", "容量瓶"]),
    ]


def link(h, boxes, local, state, j):
    ids = track(h, state["prior"])
    for i, p in enumerate(h):
        if p.any() and i not in ids:
            state["serial"] += 1
            ids[i] = state["serial"]
    state["prior"] = {s: h[i] for i, s in ids.items()}
    if j % config.actions.local_interval == 0:
        state["crops"] = [
            (ids[b["source"]], b, h[b["source"]].mean(0))
            for b in local
            if b["source"] in ids and b["score"] >= 0.4
        ]
    pairs = []
    for i, tid in ids.items():
        p = h[i]
        pool = [b for b in boxes if b["score"] >= 0.32]
        for s, b, c in state["crops"]:
            if s != tid:
                continue
            shift = p.mean(0) - c
            if np.linalg.norm(shift) > np.ptp(p, axis=0).max():
                continue
            pool.append(dict(b, polygon=(np.array(b["polygon"]) + shift).tolist(), age=j % config.actions.local_interval))
        for b in pool:
            g = grip(p, b)
            if g < config.hands.grip:
                continue
            weight = b["score"] * (0.5 + 0.5 * g) * (0.81 if b.get("view") else 1)
            pairs.append(dict(hand=i, tid=tid, quality=float(weight), grip=float(g), **b))
    picks = []
    for r in sorted(pairs, key=lambda a: -a["quality"]):
        if not any(r["hand"] == z["hand"] for z in picks):
            picks.append(r)
    # Do not assign a background bottle to a visible but unpaired hand.
    visible = [b for b in boxes if b["score"] >= 0.5]
    active = picks if ids else visible

    def vector(lst):
        return np.array([encode(z) for z in lst] or [np.zeros(12)]).max(0)

    obj = vector(visible)
    obs = vector(active)
    linked = vector(picks)
    diag = sep = dy = 0.0
    if len(ids) == 2:
        a, b = h.mean(1)
        size = max(15, np.mean([np.ptp(p, axis=0).max() for p in h]))
        sep = abs(float(a[0] - b[0])) / size
        dy = abs(float(a[1] - b[1])) / size
        diag = float(sep > 1.6 and dy > 0.7)
    feat = np.r_[
        obs, linked, len(ids), len(picks), max([z["grip"] for z in picks] or [0]), sep, dy, diag
    ]
    return picks, obj, feat
