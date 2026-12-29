# 从像素到读数分三步。校正视角、用数字建立刻度参照、定位弯月面后换算数值。
"""用可核对的数字模板和凹液面定位估算滴定管读数。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def number_templates():
    path = Path(__file__).with_name("weights") / "numbers.npz"
    with np.load(path, allow_pickle=False) as data:
        return [(int(key.split("_")[-1]), data[key]) for key in data.files]


# 用稳健直线拟合估计管身方向，再统一刻度间距，让不同拍摄距离的数字可以直接匹配。
def rectify(gray, scale):
    lines = np.array(scale["reference_lines"]).reshape(-1, 2, 2)
    centers = lines.mean(axis=1)
    width = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    reliable = centers[width >= np.percentile(width, 55)]
    direction = cv2.fitLine(reliable.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()[:2]
    if direction[1] < 0:
        direction = -direction
    normal = np.array([direction[1], -direction[0]])
    # 归一化每个参考间距为 50 像素，便于不同拍摄距离下进行模板比对。
    zoom = 50 / scale["pitch_px"]
    origin = centers[0] + normal * np.median((reliable - centers[0]) @ normal)
    transform = zoom * np.vstack([normal, direction])
    offset = np.array([50, 50]) - transform @ origin
    matrix = np.column_stack([transform, offset])
    positions = (centers @ transform.T + offset)[:, 1]
    strip = cv2.warpAffine(gray, matrix, (100, round(positions[-1]) + 51),
                           borderMode=cv2.BORDER_REPLICATE)
    return strip, positions, cv2.invertAffineTransform(matrix)


# 将数字模板在图像上滑动，用归一化相关分数选候选，再用数字差和格数差交叉核对。
def read_numbers(strip, positions):
    # 同一组数字的数值差须等于它们在刻度序列中的格数差。
    votes = {}
    for number, template in number_templates():
        similarity = cv2.matchTemplate(strip[:, 20:80], template, cv2.TM_CCOEFF_NORMED)
        for index, position in enumerate(positions):
            row = round(position) - 17
            band = similarity[row - 3:row + 4]
            _, score, _, point = cv2.minMaxLoc(band)
            if score < 0.88:
                continue
            offset = number - round((position - positions[0]) / 50)
            matches = votes.setdefault(offset, {})
            if index not in matches or matches[index]["similarity"] < score:
                matches[index] = dict(value_ml=number, line_index=index,
                                      similarity=round(score, 3), x=point[0])
    valid = []
    for offset, matches in votes.items():
        xs = [m["x"] for m in matches.values()]
        median = np.median(xs)
        anchors = [m for m in matches.values() if abs(m["x"] - median) <= 5]
        if len(anchors) >= 3:
            valid.append((sum(a["similarity"] for a in anchors), offset, anchors))
    valid.sort(reverse=True)
    if not valid or (len(valid) > 1 and valid[0][0] - valid[1][0] < 0.4):
        return None
    return valid[0][1], valid[0][2]


# 在管腔中寻找连续暗带，并用二次曲线拟合弧形。曲线偏差过大时不能可靠定位液面。
def meniscus(strip):
    # 液面在管腔中部呈一条较粗的暗弧，两侧略高于中部。
    gray = cv2.GaussianBlur(strip.astype(np.float32), (3, 3), 0.8)
    middle = gray[:, 28:72]
    contrast = np.zeros_like(middle)
    contrast[6:-6] = np.minimum(middle[:-12], middle[12:]) - middle[6:-6]
    strength = cv2.blur(contrast, (1, 3)).mean(axis=1)
    candidates = []
    for row in np.argsort(-strength):
        if strength[row] < 16 or len(candidates) >= 2:
            break
        if any(abs(row - other) < 12 for other in candidates):
            continue
        if row < 12 or row >= len(gray) - 12:
            continue
        patch = contrast[row - 5:row + 6]
        local = patch.argmax(axis=0) + row - 5
        good = patch.max(axis=0) >= 13
        if good.mean() < 0.70:
            continue
        coords = np.linspace(-1, 1, len(local))
        curve = np.polyfit(coords[good], local[good], 2)
        error = abs(np.polyval(curve, coords[good]) - local[good])
        # 刻线通常很薄，要求液面暗带连续覆盖多行。
        peak_rows = np.rint(np.polyval(curve, coords)).astype(int).clip(2, len(gray) - 3)
        band = contrast[peak_rows[:, None] + np.arange(-2, 3), np.arange(len(local))[:, None]]
        if (band.mean() >= 34 and -7 < curve[0] < -1.35
                and abs(curve[1]) < 2.6 and np.median(error) < 1.1):
            candidates.append(float(curve[2]))
    return candidates[0] if len(candidates) == 1 else None


# 把液面位置与已识别的刻度参照放在同一坐标系中，依据相对距离计算读数。
def read_scale(gray, scale):
    scale["reading_ml"] = None
    if scale["pitch_px"] < 32 or len(scale["fine_lines"]) < 12:
        return "insufficient_detail"
    strip, rows, inverse = rectify(gray, scale)
    surface = meniscus(strip)
    if surface is None:
        return "uncertain_meniscus"
    point = inverse @ [50, surface, 1]
    scale["meniscus_xy"] = point.round(1).tolist()
    result = read_numbers(strip, rows)
    if not result:
        return "unverified_numbers"
    offset, anchors = result
    scale["number_anchors"] = anchors
    right = np.searchsorted(rows, surface)
    if not 0 < right < len(rows):
        return "outside_scale"
    left = right - 1
    gap = rows[right] - rows[left]
    if not 44 <= gap <= 106:
        return "missing_graduations"
    if min(abs(rows[a["line_index"]] - surface) for a in anchors) > 155:
        return "distant_numbers"
    value = offset + round((rows[left] - rows[0]) / 50) + (surface - rows[left]) / gap * round(gap / 50)
    scale["reading_ml"] = round(float(value), 2)
    return "estimated"

