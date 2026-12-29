# 跟踪器材的实际位移。这里跟踪少量角点，和 features 中覆盖整幅画面的稠密光流互为补充。
"""从瓶身角点估计位移，跟踪双手之间的斜管边缘。"""

import cv2
import numpy as np

flasks = ("锥形瓶", "容量瓶")


def center(b):
    return np.array(b["polygon"]).mean(0)


def handsize(h):
    return max(15, np.ptp(h, axis=0).max())


# 将两手间的区域拉直，在局部画面找长边，用几何线索补充细管检测。
def tube(gray, hands):
    if len(hands) != 2:
        return [], 0.0
    a, b = sorted(hands, key=lambda p: p[:, 1].mean())
    p, q = a.mean(0), b.mean(0)
    d = q - p
    length = np.linalg.norm(d)
    size = (handsize(a) + handsize(b)) / 2
    if abs(d[0]) < 1.4 * size or d[1] < 0.6 * size or d[1] > 1.6 * abs(d[0]):
        return [], 0.0
    axis = d / length
    ort = np.array([-axis[1], axis[0]])
    # Warp the space between palms. Detect long sloping tube edges independently of detector labels.
    M = np.array([axis, ort]) * 200 / length
    m = np.c_[M, np.array([0, 50]) - M @ p]
    crop = cv2.warpAffine(gray, m, (200, 100), borderMode=cv2.BORDER_REPLICATE)
    crop = cv2.GaussianBlur(crop, (3, 3), 0.7)
    edge = cv2.Canny(crop, 14, 34)
    edge[:, :40] = 0
    edge[:, 172:] = 0
    lines = cv2.HoughLinesP(edge, 1, np.pi / 180, 22, minLineLength=44, maxLineGap=8)
    best = 0
    found = []
    if lines is not None:
        for x, y, u, v in lines[:, 0].astype(float):
            if u - x < 44:
                continue
            slope = (v - y) / (u - x)
            if abs(slope) > 0.38 or abs(y + (175 - x) * slope - 50) > 21:
                continue
            if x > 116 or u < 100:
                continue
            if u - x > best:
                best = u - x
                found = (
                    cv2.transform(
                        np.array([[[x, y], [u, v]]], np.float32), cv2.invertAffineTransform(m)
                    )[0]
                    .round(1)
                    .tolist()
                )
    return found, best / 132.0


# 根据手的位置和上一帧目标筛选当前候选，尽量延续同一件器材。
def candidates(row, hands, prev):
    possible = []
    for b in row["boxes"] + row["links"]:
        if b["name"] in ["滴定管", "移液管", "量筒"]:
            continue
        c = center(b)
        span = max(20, np.ptp(b["polygon"], axis=0).max())
        cnt = np.array(b["polygon"], np.float32)
        prox = max(
            [
                np.clip(1 + cv2.pointPolygonTest(cnt, tuple(h.mean(0)), True) / handsize(h), 0, 1)
                for h in hands
            ]
            or [0]
        )
        score = b["score"] + 0.55 * prox + 0.28 * (b["name"] in flasks) + 0.35 * min(span / 350, 1)
        if "hand" in b:
            score += 0.33
        if "view" in b:
            score -= 0.22
        if prev is not None:
            score += 0.32 * max(0, 1 - np.linalg.norm(prev - c) / span)
        if hands and prox < 0.1 and "hand" not in b:
            continue
        possible.append((score, b))
    return max(possible, key=lambda a: a[0])[1] if possible else None


# 用掩膜限定可追踪区域，减少无关背景角点参与后续位移计算。
def maskof(gray, hands, b):
    mask = np.zeros_like(gray)
    if b is None:
        return mask
    cv2.fillConvexPoly(mask, np.array(b["polygon"], np.int32), 255)
    for hand in hands:
        hull = cv2.convexHull(hand.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 0)
        cv2.polylines(mask, [hull], True, 0, max(7, int(handsize(hand) * 0.17)))
    mask[: int(len(gray) * 0.105)] = 0
    mask[int(len(gray) * 0.875) :] = 0
    return mask


# 先从前帧追到当前帧，再追回去。回不到原位置附近的角点匹配很可能不可靠。
def optical(g0, g1, mask0, mask1):
    pts = cv2.goodFeaturesToTrack(g0, 80, 0.008, 5, mask=mask0, blockSize=5)
    if pts is None or len(pts) < 4:
        return None, 0, 0
    opts = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 15, 0.025))
    after, ok, err = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **opts)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, after, None, **opts)
    x, y = after[:, 0].round().astype(int).T
    good = (
        (ok[:, 0] > 0)
        & (ok2[:, 0] > 0)
        & (err[:, 0] < 24)
        & (np.linalg.norm(pts - back, axis=2)[:, 0] < 1.6)
    )
    good &= mask1[y.clip(0, len(g1) - 1), x.clip(0, g1.shape[1] - 1)] > 0
    flow = (after - pts)[good, 0]
    if len(flow) < 3:
        return None, 0, 0
    mag = np.linalg.norm(flow, axis=1)
    # Isolate coherent moving features from stationary background visible through glass.
    moving = mag > 0.55
    if moving.sum() >= max(4, 0.23 * len(flow)):
        flow = flow[moving]
    # 分别取水平、竖直位移的中位数，少量错误匹配就不容易拉偏整体方向。
    vel = np.median(flow, axis=0)
    return vel.round(3).tolist(), int(len(flow)), round(float(np.median(mag)), 3)


class MotionTracker:
    def __init__(self):
        self.prev = self.mask = self.center = None

    # 每次处理一帧。透明瓶身容易透出静止背景，因此还要筛选运动一致的点。
    def step(self, frame, row):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        prev, mask, c = self.prev, self.mask, self.center
        hands = [p for p in np.asarray(row["hands"], np.float32) * 800 if p.any()]
        # 比较相邻灰度图的平均绝对差。切镜产生的突然变化不能算作器材高速移动。
        cut = prev is None or cv2.absdiff(gray[::6, ::6], prev[::6, ::6]).mean() > 30
        line, support = tube(gray, hands)
        b = candidates(row, hands, c if not cut else None)
        cc = center(b) if b else None
        m = maskof(gray, hands, b)
        speed = None
        cnt = 0
        mag = 0
        palm = None
        size = None
        poly = []
        kind = ""
        if b:
            kind = b["name"]
            poly = b["polygon"]
            width = max(20, np.ptp(poly, axis=0).max())
            if not cut and c is not None and np.linalg.norm(cc - c) < 0.68 * width:
                speed, cnt, mag = optical(prev, gray, mask, m)
            if hands:

                def dist(h):
                    return np.linalg.norm(h.mean(0) - cc) / handsize(h)

                h = min(hands, key=dist)
                if dist(h) < 2.2:
                    palm = h[[0, 5, 9, 13, 17]].mean(0).round(2).tolist()
                    size = float(handsize(h))

        self.prev, self.mask, self.center = gray, m, cc
        return dict(
            v=speed,
            pts=cnt,
            mag=mag,
            palm=palm,
            size=size,
            kind=kind,
            box=poly,
            hands=[h.mean(0).round(2).tolist() for h in hands],
            line=line,
            support=support,
            cut=bool(cut),
        )
