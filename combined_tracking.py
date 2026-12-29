# 综合模式的器材检测分两步。CombinedDetector 产生观测，DisplayTracks 维护预览框的位置和寿命。
"""综合录像的滴定管复核和显示框稳定处理。"""
from lab_config import config
from detection.detector import analyze_candidates, create_detector, options
import numpy as np
import cv2


# 比较两个候选所占区域，用于判断它们是否可能来自同一器材。
def overlap(a, b):
    a, b = np.asarray(a["xyxy"]), np.asarray(b["xyxy"])
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = common.prod()
    return area / max(1, (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - area)


# 同一根细管的旋转框稍微偏转，重叠就会大幅下降。这里额外检查重复的管身候选。
def duplicate_tube(candidate, stronger):
    if overlap(candidate, stronger) > 0.2:
        return True
    # 同一支管子偶尔同时产生一个细直框和一个较短、倾斜的宽框。
    a, b = np.asarray(candidate["xyxy"]), np.asarray(stronger["xyxy"])
    shared = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return bool(np.all(shared >= 0.85 * np.minimum(a[2:]-a[:2], b[2:]-b[:2]))
                and abs(candidate["tilt_deg"] - stronger["tilt_deg"]) < 25)


class CombinedDetector:
    def __init__(self, weights):
        self.primary = create_detector(options([]), tracking=True)
        self.reference = create_detector(options(["--no-refine", "--weights", str(weights)]), tracking=False)
        self.reference.candidate_threshold = min(self.reference.candidate_threshold, config.burette.review_confidence)
        self.previous = []
        self.scan_in = 0
        self.zoom = False

    # 用辅助模型复查主模型可能漏掉的细管，坐标要与主检测结果处于同一画面尺度。
    def predict_reference(self, frame, image):
        same_size = max(1024, self.reference.size) == max(1024, self.primary.size)
        return self.reference.predict(frame, prepared=image if same_size else None)

    # 利用本帧候选和历史状态决定是否复查。切镜之后不能把上一镜头的器材延续到新画面。
    def review(self, frame, image, tubes, cut):
        self.reference.size = config.burette.zoom_size if self.zoom else config.burette.review_size
        reference = self.predict_reference(frame, image)
        if not self.zoom and (cut or tubes) and not any(
                b["label"] == "burette" and b["score"] >= config.burette.review_confidence for b in reference + tubes):
            self.reference.size = config.burette.zoom_size
            reference = self.predict_reference(frame, image)
        self.zoom = self.reference.size == config.burette.zoom_size and any(
            b["label"] == "burette" and b["score"] >= config.burette.review_confidence for b in reference)
        return reference

    # 按检测、复核、刻线分析的顺序阅读。注意同一帧的多个候选不一定对应多件器材。
    def analyze(self, frame, cut):
        if cut:
            self.previous.clear()
            self.scan_in = 0
            self.zoom = False
        # 两套模型需要不同的预缩放分辨率时，各自从原片取样。
        image = self.primary.prepare_image(frame)
        items = self.primary.predict(frame, prepared=image)
        tubes = [b for b in items if b["label"] == "burette"]
        # 旧版模型对细长管身较敏感。仅复核弱候选和上一帧出现过的管子。
        if self.previous or tubes or self.scan_in == 0 or self.zoom:
            reference = self.review(frame, image, tubes, cut)
            accepted = []
            for candidate in reference:
                if candidate["label"] != "burette" or candidate["score"] < config.burette.review_confidence:
                    continue
                if any(duplicate_tube(candidate, b) for b in accepted):
                    continue
                nearby = [b for b in tubes if overlap(candidate, b) >= 0.25]
                if any(b["score"] >= self.primary.threshold for b in nearby):
                    continue
                prior = next((b for b in self.previous if overlap(candidate, b) >= 0.55), None)
                if candidate["score"] < self.primary.threshold:
                    if prior is None:
                        continue
                    if not nearby:
                        if overlap(candidate, prior) < 0.8 or prior.get("solo", 0) >= 2:
                            continue
                        candidate["solo"] = prior.get("solo", 0) + 1
                candidate["tube_review"] = "reference" if candidate["score"] >= self.primary.threshold else "temporal"
                candidate["review_size"] = self.reference.size
                items = [b for b in items if b not in nearby]
                items.append(candidate)
                accepted.append(candidate)
        # 每帧以原分辨率检查管身刻线。按配置间隔补搜全图，发现额外刻线时继续逐帧搜索。
        objects, scales = analyze_candidates(self.primary, frame, items, self.primary.threshold,
                                             search_background=self.scan_in == 0)
        if self.scan_in == 0:
            self.scan_in = 0 if scales else config.burette.scan_interval - 1
        else:
            self.scan_in -= 1
        fresh = [b for b in objects if b["label"] == "burette"]
        for prior in self.previous:
            if prior.get("missed", 0) < 2 and not any(overlap(prior, b) > 0.25 for b in fresh):
                fresh.append(dict(prior, missed=prior.get("missed", 0)+1))
        self.previous = fresh
        return objects, scales


class DisplayTracks:
    """只修改绘制坐标。保留实测框供语画匹配，短暂缺失时隐藏旧分数。"""
    def __init__(self):
        self.history = []
        self.gray = None

    # 在相邻帧之间寻找同一批特征点，估计框应移动多少。跟随结果只用于显示。
    def follow(self, old, gray, scale):
        # 短暂漏检时，从管壁或瓶身上的角点估计位移。缺少可靠匹配就撤掉旧框。
        mask = np.zeros_like(gray)
        polygon = np.asarray(old["polygon"], float)
        cv2.fillConvexPoly(mask, np.rint(polygon * scale).astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(self.gray, 32, 0.01, 4, mask=mask)
        if points is None or len(points) < 3:
            return None
        moved, ok, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, None)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, None)
        keep = (ok.ravel() > 0) & (valid.ravel() > 0) & (error.ravel() < 20)
        keep &= np.linalg.norm((back - points)[:, 0], axis=1) < 1.5
        if keep.sum() < 3:
            return None
        offsets = (moved - points)[keep, 0]
        shift = np.median(offsets, axis=0)
        if np.median(np.linalg.norm(offsets - shift, axis=1)) > 3:
            return None
        poly = polygon + shift / scale
        return dict(old, gap=old.get("gap", 0)+1, polygon=poly.tolist(),
                    xyxy=np.r_[poly.min(0), poly.max(0)].tolist())

    # 合并本帧检测和历史轨迹。跟踪编号用于跨帧对应，类别名相同的两个瓶子也可能有不同编号。
    def update(self, objects, cut, frame, width):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        remaining = [] if cut else self.history.copy()
        current = []
        for obj in objects:
            candidates = [b for b in remaining if b["label"] == obj["label"]]
            same = [b for b in candidates if obj.get("track_id") is not None
                    and b.get("track_id") == obj["track_id"] and overlap(obj, b) > 0.25]
            old = max(same or candidates, key=lambda b: overlap(obj,b), default=None)
            box = obj.copy()
            if old is not None and (same or overlap(obj, old) > 0.45):
                remaining.remove(old)
                poly = np.asarray(obj["polygon"], float)
                prior = np.asarray(old["polygon"], float)
                prior = min((np.roll(prior, k, axis=0) for k in range(4)),
                            key=lambda p: np.linalg.norm(p-poly))
                shift = np.linalg.norm(poly.mean(0) - prior.mean(0))
                span = max(1, np.ptp(prior, axis=0).min())
                weight = min(config.tracking.smoothing + 2.5 * shift / span, 0.95)
                smooth = prior + weight * (poly-prior)
                box.update(polygon=smooth.tolist(), xyxy=np.r_[smooth.min(0), smooth.max(0)].tolist())
                if old.get("track_id") is not None and obj.get("track_id") is None:
                    box["track_id"] = old["track_id"]
            current.append(box)
        for old in remaining:
            limit = config.tracking.tube_gap if old["label"] == "burette" else config.tracking.object_gap
            if old.get("gap", 0) >= limit or any(overlap(old,b) > 0.3 or
                    (old.get("track_id") is not None and old["track_id"] == b.get("track_id")) for b in current):
                continue
            tracked = self.follow(old, gray, frame.shape[1] / width)
            if tracked:
                current.append(tracked)
        self.gray = gray
        self.history = current
        return current
