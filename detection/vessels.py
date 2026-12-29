# 通过形状特征复核相似容器，尤其关注杯嘴、瓶颈和洗瓶导管等容易区分类别的区域。
"""四类容器复判。参考库包含 18 个实拍轮廓，每个轮廓保留 7 种裁剪。"""

import cv2
import numpy as np

FEATURE = {
    "烧杯": "宽杯沿与平行杯壁",
    "试剂瓶": "瓶口、窄颈与瓶肩",
    "洗瓶": "上部弯管与直筒瓶身",
    "锥形瓶": "窄口与向外扩展的侧壁",
}
MIN_SIMILARITY = {"烧杯": 0.76, "试剂瓶": 0.80, "洗瓶": 0.70, "锥形瓶": 0.80}
MIN_MARGIN = 0.12


# 把图像分成小格统计不同方向的梯度，得到描述轮廓的向量，思路与方向梯度直方图相同。
def descriptor(gray, rect):
    # 给外接框留少量边缘，以覆盖探出检测框的杯嘴和洗瓶导管。
    x, y, r, b = rect
    w, h = r - x, b - y
    transform = np.array([[1.08 * w / 80, 0, x - 0.04 * w], [0, 1.16 * h / 120, y - 0.12 * h]])
    patch = cv2.warpAffine(
        gray,
        transform,
        (80, 120),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    patch = cv2.GaussianBlur(patch, (5, 5), 1.2)
    dx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    mag, angle = cv2.cartToPolar(dx, dy)
    # 每个 10×10 单元累计 8 个无符号方向。平方根压缩反光造成的强梯度。
    weight = np.sqrt(np.maximum(mag - 5, 0))
    position = (angle * (8 / np.pi)) % 8
    lower = np.floor(position).astype(np.int32)
    frac = position - lower
    cells = np.arange(96).reshape(12, 8).repeat(10, 0).repeat(10, 1)
    hist = np.zeros((96, 8), np.float32)
    np.add.at(hist, (cells, lower % 8), weight * (1 - frac))
    np.add.at(hist, (cells, (lower + 1) % 8), weight * frac)
    hist = hist.reshape(12, 8, 8)
    hist /= np.linalg.norm(hist, axis=2, keepdims=True) + 70
    return hist


# 给不同器材的关键部位分配不同权重，让相似的主体轮廓不至于掩盖局部差异。
def focus_masks():
    y, x = np.mgrid[0:12, 0:8]
    side = np.abs(x - 3.5)
    # 每类只加强与形状相关的局部区域。方向 0 对应纵向轮廓，4 对应水平边。
    masks = {}
    for name in MIN_SIMILARITY:
        m = np.full((12, 8, 8), 0.35, np.float32)
        if name == "烧杯":
            m[(y <= 2), 3:6] = 3
            m[(side >= 2) & (y >= 2), 0] = 3
            m[(side >= 2) & (y >= 2), 7] = 1.5
        elif name == "试剂瓶":
            m[(y <= 4) & (side <= 2)] = 2.5
            m[(y >= 3) & (y <= 6) & (side >= 1)] = 2
        elif name == "洗瓶":
            m[(y <= 4) & (side <= 2)] = 3
            m[(y > 4) & (side >= 1.5), 0] = 2
        else:
            m[(y <= 3) & (side <= 2)] = 2
            slopes = (y >= 3) & (np.abs(side - (1 + 0.26 * (y - 3))) < 1.4)
            m[slopes, 0] = 1.8
            m[slopes & (x < 4), 1] = 3
            m[slopes & (x >= 4), 7] = 3
        masks[name] = np.sqrt(m)
    return masks


# 归一化向量长度，使后续相似度更侧重形状方向。
def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-8)


class VesselVerifier:
    def __init__(self, weights, labels, names):
        self.masks = focus_masks()
        self.labels = {names[label]: label for label in labels}
        with np.load(weights, allow_pickle=False) as bank:
            self.templates = {name: bank[name] for name in self.masks}
        for name, vectors in self.templates.items():
            if (
                vectors.ndim != 4
                or not len(vectors)
                or vectors.shape[1:] != (12, 8, 8)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError(f"{name}的参考轮廓无效，请检查 {weights}")

    # 比较候选与各类别的参考特征，再按类别检查最低相似度，避免仅凭最高分强行分类。
    def verify(self, gray, rect, item):
        original = item["name"]
        if original not in self.templates:
            return
        feature = descriptor(gray, rect)
        scores = {}
        for name, templates in self.templates.items():
            vector = unit(feature * self.masks[name])
            similarities = np.einsum("ijkl,jkl->i", templates, vector)
            scores[name] = round(float(similarities.max()), 4)
        best, runner = sorted(scores, key=scores.get, reverse=True)[:2]
        margin = round(scores[best] - scores[runner], 4)
        if best == original:
            reason = "原类别与结构首选一致"
        elif best not in self.labels:
            reason = "当前权重未包含候选类别"
        elif scores[best] < MIN_SIMILARITY[best]:
            reason = "相似度不足"
        elif margin < MIN_MARGIN:
            reason = "候选差距较小"
        else:
            reason = FEATURE[best]
            item["label"] = self.labels[best]
            item["name"] = best
        item["vessel"] = dict(original_name=original, scores=scores, best=best, margin=margin, reason=reason)
