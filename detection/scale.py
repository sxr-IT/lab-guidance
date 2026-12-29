# 从玻璃管上寻找成排刻线。关键线索是方向、局部明暗变化和间距规律，输出仍使用原图坐标。
"""Detect repeated graduation strokes on a burette in source-pixel coordinates."""
import cv2
import numpy as np

from .reading import read_scale

STRIP_RADIUS = 84


# 霍夫线段检测把边缘点连成直线，长直线提供可能的管身方向。
def candidate_axes(gray):
    # Use long glass edges only to propose directions. Measure strokes at full resolution.
    h, w = gray.shape
    scale = min(1, 1450 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 16, 40)
    length = max(70, round(min(small.shape) * 0.12))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, int(length * 0.6),
                            minLineLength=length, maxLineGap=9)
    if lines is None:
        return
    segments = lines[:, 0].reshape(-1, 2, 2) / scale
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    axes = []
    for index in np.argsort(-lengths):
        a, b = segments[index]
        along = (b - a) / lengths[index]
        if along[np.argmax(np.abs(along))] < 0:
            along = -along
        across = np.array([along[1], -along[0]])
        center = (a + b) / 2
        if any(abs(normal @ along) < 0.025 and abs((center - origin) @ normal) < 46
               for origin, normal in axes):
            continue
        axes.append((center, across))
        yield center, along, across
        if len(axes) >= 16:
            break


# 以沿管方向和横跨管身方向建立局部坐标，让斜着的刻度也能逐行比较。
def straighten(gray, center, along, across):
    radius = STRIP_RADIUS
    h, w = gray.shape
    distance = np.array([[0, 0], [w, 0], [0, h], [w, h]]) - center
    start, end = (distance @ along).min(), (distance @ along).max()
    offset = center + start * along - radius * across
    matrix = np.column_stack([across, along, offset])
    strip = cv2.warpAffine(gray, matrix, (2 * radius, int(end - start)),
                           flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=127)
    return strip, matrix


# 比较暗线和上下邻域的亮度。两侧都亮时响应更强，可排除只有一侧变亮的边缘。
def stroke_response(strip):
    # A dark tick is lighter on both sides along the tube. A lone edge is not a tick.
    response = np.zeros_like(strip)
    cv2.subtract(cv2.min(strip[4:], strip[:-4]), strip[2:-2], dst=response[2:-2])
    return response


# 把响应图中的相邻像素组成笔画候选，后续再检查它们是否排成刻度。
def strokes(response):
    smoothed = cv2.blur(np.minimum(response, 50), (7, 1))
    mask = (smoothed >= 6).astype(np.uint8)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    stats = cv2.connectedComponentsWithStats(joined, connectivity=8)[2][1:]
    x, y, width, height, area = stats.T
    valid = (width >= 12) & (height <= 7) & (area >= width) & (x > 0) & (x + width < response.shape[1])
    boxes = stats[valid, :4]
    return boxes[np.argsort(boxes[:, 1])]

# 先用两根候选刻线估计间距，向外寻找符合规律的刻线，再检查拟合偏差。
def regular_rows(boxes):
    """Fit a run of long strokes, allowing gaps but never inventing missing lines."""
    if len(boxes) < 6 or len(boxes) > 600:
        return None
    x, y, width, height = boxes.astype(float).T
    x += (width - 1) / 2
    y += (height - 1) / 2
    # Seed the grid from two real strokes five divisions apart.
    delta = (y[None, :] - y[:, None]) / 5
    size = (width[:, None] + width[None, :]) / 2
    pairs = ((delta >= 13) & (delta >= 0.62 * size) & (delta <= 1.45 * size)
             & (np.abs(x[:, None] - x) < size * 0.38)
             & (np.minimum(width[:, None], width) > 0.63 * size))
    i, j = np.nonzero(pairs)
    if not len(i):
        return None
    pitch = delta[i, j]
    span = size[i, j]
    # A lookup table scores evidence near each predicted crossing.
    support = np.zeros((int(y.max()) + 4, 2 * STRIP_RADIUS), np.float32)
    for left, top, w, h in boxes:
        mid = top + (h - 1) // 2
        support[mid, left + w // 5:left + w - w // 5] = w
    support = cv2.dilate(support, np.ones((5, 1), np.uint8))
    fractions = np.linspace(0, 1, 6)
    rows = y[i, None] + (y[j] - y[i])[:, None] * fractions
    cols = x[i, None] + (x[j] - x[i])[:, None] * fractions
    lengths = support[rows.round().astype(int), cols.round().astype(int)]
    matches = (lengths >= span[:, None] * 0.55).sum(axis=1)
    votes = np.minimum(lengths, span[:, None]).sum(axis=1)
    scores = votes / (1 + 1.8 * abs(pitch / span - 0.83))
    # Favour grids that explain the longest strokes beyond the six seed rows.
    # This rejects accidental alignments of shorter subdivisions.
    projected = y[i, None] + pitch[:, None] * np.arange(-14, 20)
    grid = projected.round().astype(int)
    nearby = support[grid.clip(0, len(support) - 1), cols[:, 2:3].round().astype(int)]
    nearby[(grid < 0) | (grid >= len(support))] = 0
    long_hits = np.maximum(nearby - 0.87 * np.percentile(width, 95), 0)
    scores += np.minimum(long_hits, 0.22 * span[:, None]).sum(axis=1) * 2.0
    scores[matches < 5] = 0
    if scores.max() == 0:
        return None
    best = scores.argmax()
    step = pitch[best]
    center = cols[best].mean()
    width_ref = span[best]
    origin = rows[best, 0]
    # Extend outwards, updating the local pitch for perspective changes.
    accepted = {}
    for direction in (1, -1):
        expected = origin
        spacing = step
        missed = 0
        for k in range(0, int(y.max() / step) + 2):
            dist = abs(y - expected)
            possible = ((dist <= max(2, spacing * 0.065)) & (abs(x - center) < width_ref * 0.48)
                        & (width >= width_ref * 0.43) & (width <= width_ref * 1.75))
            if possible.any():
                rank = np.minimum(width / width_ref, 1.1) - 0.14 * dist - 0.4 * abs(x - center) / width_ref
                index = np.where(possible, rank, -np.inf).argmax()
                accepted[k * direction] = index
                missed = 0
                if k >= 4:
                    spacing = np.clip(abs(y[index] - origin) / k, step * 0.95, step * 1.05)
                expected = 0.55 * expected + 0.45 * y[index]
            else:
                missed += 1
                if missed > 4:
                    break
            expected += direction * spacing
    if len(accepted) < 6:
        return None
    slots = np.array(sorted(accepted))
    indices = [accepted[k] for k in slots]
    positions = y[indices]
    # 拟合位置约等于序号乘间距再加起点。一次函数的斜率就是每格对应的像素数。
    step = np.polyfit(slots, positions, 1)[0]
    # Small repeated shapes in the background need more evidence.
    if len(indices) < (12 if step < 22 else 8) or len(indices) / (np.ptp(slots) + 1) < 0.6:
        return None
    residual = np.diff(positions) - np.diff(slots) * step
    if np.percentile(abs(residual), 80) > max(1.75, step * 0.065):
        return None
    return boxes[indices], step

# 用主刻线间距缩小搜索范围，只记录图中有亮度证据的小刻线。
def fine_strokes(response, rows, pitch):
    """Look for nine visible subdivisions between adjacent reference strokes."""
    if pitch < 32:
        return []
    result = []
    # Search several narrow bands since the fine strokes can appear on either side.
    for first, last in zip(rows, rows[1:]):
        y0 = first[1] + (first[3] - 1) / 2
        y1 = last[1] + (last[3] - 1) / 2
        if abs(y1 - y0 - pitch) > 0.09 * pitch:
            continue
        x0 = min(first[0], last[0])
        x1 = max(first[0] + first[2], last[0] + last[2])
        band = max(7, round(0.19 * pitch))
        if x1 - x0 < band:
            continue
        top = int(y0)
        region = response[top:int(y1) + 1, x0:x1]
        profiles = cv2.blur(np.minimum(region, 50), (band, 1)).astype(float)
        profiles = profiles[:, band // 2:profiles.shape[1] - band // 2]
        if not profiles.size:
            continue
        # Compare peaks to the valleys on both sides. Do not fill gaps by interpolation.
        positions = np.linspace(y0, y1, 11)[1:-1] - top
        samples = positions.round().astype(int)[:, None] + np.arange(-1, 2)
        local = profiles[samples]
        peaks = local.max(axis=1)
        offsets = local.argmax(axis=1) - 1
        valleys = profiles[(np.linspace(y0, y1, 11)[:-1] + (y1 - y0) / 20 - top).round().astype(int)]
        strong = (peaks >= 7) & (peaks >= np.maximum(valleys[1:], valleys[:-1]) + 3)
        index = np.argmax(strong.sum(axis=0) + 0.01 * peaks.mean(axis=0))
        if strong[:, index].sum() < 6:
            continue
        for k in np.flatnonzero(strong[:, index]):
            y = top + round(positions[k]) + offsets[k, index]
            left = x0 + index
            right = left + band - 1
            result.append((left, y, right, y))
    return result


# 将拉直区域的线段反向映射回原图，方便叠加到原始视频。
def to_source(lines, matrix, shape):
    if not len(lines):
        return []
    points = np.asarray(lines).reshape(-1, 2) @ matrix[:, :2].T + matrix[:, 2]
    h, w = shape
    return np.clip(points.round(), 0, [w - 1, h - 1]).astype(int).reshape(-1, 4).tolist()


def instrument_axes(items):
    for index, item in enumerate(items):
        if item["label"] not in {"burette", "graduated cylinder", "pipette"} or "polygon" not in item:
            continue
        points = np.array(item["polygon"], dtype=float)
        sides = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.max() < 100:
            continue
        along = sides[lengths.argmax()] / lengths.max()
        if along[np.argmax(abs(along))] < 0:
            along = -along
        yield index, (points.mean(axis=0), along, np.array([along[1], -along[0]]))


# 位置靠近且方向一致，才能把刻线归给某根器材，避免相邻滴定管串线。
def associate(scale, items):
    # 仅在方向一致、刻线中心落在框内或接近框边时关联。
    centers = np.array(scale["reference_lines"]).reshape(-1, 2, 2).mean(axis=1)
    axis = centers[-1] - centers[0]
    axis /= np.linalg.norm(axis)
    matches = []
    for index, (_, along, _) in instrument_axes(items):
        if abs(axis @ along) < 0.96:
            continue
        contour = np.array(items[index]["polygon"], np.float32)
        distances = [cv2.pointPolygonTest(contour, tuple(pt), True) for pt in centers]
        overlap = np.mean(np.array(distances) >= -0.6 * scale["pitch_px"])
        if overlap >= 0.35:
            matches.append((overlap, items[index]["score"], index))
    if matches:
        index = max(matches)[-1]
        scale["detection_index"] = index
        scale["track_id"] = items[index].get("track_id")


# 先利用已有器材框搜索，再按需从背景补搜，兼顾速度和漏检。
def detect_scales(frame, items=(), *, search_background=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    # 旋转框提供管身方向，完整画面搜索补充未检出的细管。
    axes = [axis for _, axis in instrument_axes(items)]
    if search_background:
        axes.extend(candidate_axes(gray))
    for axis in axes:
        strip, matrix = straighten(gray, *axis)
        response = stroke_response(strip)
        boxes = strokes(response)
        fit = regular_rows(boxes)
        if fit is None:
            continue
        rows, pitch = fit
        x, y, width, height = rows.T
        mid = y + (height - 1) / 2
        # Reject narrow subgroups of fine ticks when much longer lines span this band.
        if pitch < 32:
            bx, by, bw, _ = boxes.T
            nearby = (abs(bx + bw / 2 - np.median(x + width / 2)) < pitch)
            nearby &= (by > mid.min() - 3 * pitch) & (by < mid.max() + 3 * pitch)
            if np.count_nonzero(nearby & (bw > pitch * 1.65)) >= 2:
                continue
        major = np.column_stack([x + 1, mid, x + width - 2, mid])
        minor = fine_strokes(response, rows, pitch)
        lines = to_source(major, matrix, gray.shape)
        fine = to_source(minor, matrix, gray.shape)
        candidates.append(dict(pitch_px=round(float(pitch), 2), reference_lines=lines, fine_lines=fine))
    groups = unique_scales(candidates)
    for group in groups:
        associate(group, items)
        group["reading_status"] = read_scale(gray, group)
    return sorted(groups, key=lambda s: (s["reading_ml"] is None, "detection_index" not in s))


# 同一根管的左右边缘可能分别生成一套刻线，比较拟合质量后去重。
def unique_scales(candidates):
    # Competing edges of one tube can produce the same run. Retain the clearest fit.
    def strength(item):
        lines = np.asarray(item["reference_lines"])
        lengths = np.linalg.norm(lines[:, 2:] - lines[:, :2], axis=1)
        return lengths.sum() + len(item["fine_lines"]) * 2

    result = []
    axes = []
    for candidate in sorted(candidates, key=strength, reverse=True):
        lines = np.asarray(candidate["reference_lines"])
        ends = lines[[0, -1]].reshape(2, 2, 2).mean(axis=1)
        along = ends[1] - ends[0]
        length = np.linalg.norm(along)
        if length < 4 * candidate["pitch_px"]:
            continue
        along /= length
        normal = np.array([along[1], -along[0]])
        duplicate = False
        for origin, axis, span, pitch in axes:
            projection = (ends - origin) @ axis
            overlap = min(projection.max(), span) - max(projection.min(), 0)
            if (abs(normal @ axis) < 0.14 and overlap > min(span, length) * 0.3
                    and abs((ends.mean(axis=0) - origin) @ np.array([axis[1], -axis[0]]))
                    < max(pitch, candidate["pitch_px"])):
                duplicate = True
                break
        if not duplicate:
            result.append(candidate)
            axes.append((ends[0], along, length, candidate["pitch_px"]))
    return result
