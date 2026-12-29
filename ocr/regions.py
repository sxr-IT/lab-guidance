# 先用颜色与布局筛选可能有教学文字的区域，减少对相似画面反复运行文字模型的次数。
"""按片中叠字的颜色、几何位置和连续性定位字幕和说明页。坐标基准 640×360。"""
import cv2
import numpy as np

SIZE = (640, 360)


# 将画面缩小并转到 HSV 颜色空间，利用色相和亮度寻找教学标记。
def layout(frame):
    thumb = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    # 排除上方实验教学中心的角标
    hsv[:47] = 0
    if cv2.countNonZero(cv2.inRange(hsv[50:310], (0,0,41),(180,255,255))) < 22000:
        white = cv2.inRange(hsv, (0, 0, 90), (180, 55, 255))
        if cv2.countNonZero(white) >= 280:
            return "slide", white
        return None, None
    yellow = cv2.inRange(hsv, (17,100,145), (34,255,255))
    if cv2.countNonZero(yellow) < 125:
        return None, None
    red = cv2.inRange(hsv, (0,118,95), (13,255,255))
    red |= cv2.inRange(hsv, (167,118,95), (180,255,255))
    mask = yellow & cv2.dilate(red, np.ones((7,7), np.uint8))
    if cv2.countNonZero(mask[60:260]) >= 3600 and cv2.countNonZero(mask[260:]) < 130:
        return "title", red & cv2.dilate(yellow, np.ones((15,15), np.uint8))
    if cv2.countNonZero(mask[260:]) < 130 and cv2.countNonZero(mask[75:260]) < 220:
        return None, None
    return "caption", mask


# 把达到阈值的相邻位置归成连续区间，便于圈出整行文字。
def bands(counts, threshold, gap):
    hits = np.flatnonzero(counts >= threshold)
    if hits.size:
        for g in np.split(hits, np.flatnonzero(np.diff(hits) > gap) + 1):
            yield int(g[0]), int(g[-1])+1


# 把候选区间转成裁剪范围，并排除液体色块等外观相似的干扰。
def regions(kind, mask):
    boxes = []
    if kind is None:
        return boxes
    if kind == "caption":
        # 反应液也可能呈黄色，排除过高的色块与非文字纹理。
        mask = mask.copy()
        mask[:73] = 0
    for y, bottom in bands(np.count_nonzero(mask,axis=1), 5 if kind == "caption" else 3, 4):
        h = bottom - y
        if h < 9 or (kind == "caption" and h > 53):
            continue
        row = mask[y:bottom]
        gap = 28 if kind == "caption" else 90
        for x, right in bands(np.count_nonzero(row,axis=0), 2 if kind=="caption" else 1, gap):
            if right-x < 24 or cv2.countNonZero(row[:,x:right]) < 95:
                continue
            boxes.append((x,y,right,bottom))
    return boxes


# 把当前画面的关键外观压缩成可快速比较的特征。
def signature(mask):
    return cv2.resize(mask, (213,120), interpolation=cv2.INTER_AREA)


# 计算两份特征是否足够接近，决定它们能否归为同一段文字画面。
def similar(a,b):
    total = cv2.sumElems(a)[0] + cv2.sumElems(b)[0]
    return total > 0 and cv2.sumElems(cv2.absdiff(a,b))[0] < total * 0.36


# 顺序扫描视频并记录变化点，把内容相似的连续帧交给后续识别。
def scan(cap, first, stop, fps):
    """Stream consecutive frames. Do not use a sampled FPS as the original timebase."""
    run = None
    for idx in range(first,stop):
        ok, frame = cap.read()
        if not ok and idx >= stop-2:
            stop = idx
            break
        if not ok:
            raise OSError(f"原片第 {idx} 帧解码失败")
        kind, mask = layout(frame)
        sig = signature(mask) if kind else None
        if run and (run[0] != kind or not similar(run[2],sig)):
            if idx-run[1] >= max(3,round(0.28*fps)):
                yield run[0], run[1], idx
            run = None
        if kind and not run:
            run = (kind, idx, sig)
    if run and stop-run[1] >= max(3,round(0.28*fps)):
        yield run[0],run[1],stop

