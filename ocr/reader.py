# PP-OCRv4 行识别。模型按位置输出字符分数，解码后得到整行文字和平均置信度。
"""本地 PP-OCRv4 中文行识别。使用 ONNX 内置词表，不发起网络请求。"""
from lab_config import config
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).with_name("ch_PP-OCRv4_rec_infer.onnx")


class Reader:
    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        self.key = self.net.get_inputs()[0].name
        chars = self.net.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.chars = [""] + chars + [" "]
        if len(self.chars) != self.net.get_outputs()[0].shape[-1]:
            raise ValueError("OCR 词表与模型输出不匹配")

    # 调整输入图像以适应模型，再从每个输出位置选择分数最高的字符编号。
    def recognize(self, image):
        h, w = image.shape[:2]
        width = min(1600, max(16, round(w * 48 / h)))
        data = np.zeros((1, 3, 48, max(320, width)), np.float32)
        buf = cv2.resize(image, (width, 48))
        data[0, :, :, :width] = buf.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.
        pred = self.net.run(None, {self.key: data})[0][0]
        ids = pred.argmax(1)
        # CTC 贪心解码。去掉空白编号 0 和紧邻的重复编号，中间隔着空白的同一个字可以保留两次。
        take = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
        if not take.any():
            return "", 0.
        text = "".join(self.chars[int(i)] for i in ids[take]).strip()
        return text, round(float(pred.max(1)[take].mean()), 4)

    # 尝试不同的图像处理结果，比较识别分数并挑选可用的行。
    def line(self, crop, kind):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        versions = [crop]
        if kind == "caption":
            b,g,r = cv2.split(crop)
            ink = cv2.subtract(cv2.min(g,r), b)
            versions += [cv2.cvtColor(255-cv2.convertScaleAbs(ink, alpha=1.6),cv2.COLOR_GRAY2BGR)]
            mask = cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV), (14,85,105), (37,255,255))
            versions += [cv2.cvtColor(255-mask,cv2.COLOR_GRAY2BGR)]
        else:
            versions += [cv2.cvtColor(255-gray, cv2.COLOR_GRAY2BGR)]
        results = [self.recognize(v) for v in versions]
        return max(results, key=lambda r:r[1] if len(r[0])>1 else 0)

# 从帧中裁出候选文字区域，低于配置阈值的结果不进入返回列表。
def read_frame(reader,frame,kind):
    from .regions import layout, regions
    actual, mask=layout(frame)
    if actual!=kind:
        return []
    h,w=frame.shape[:2]
    parts=[]
    for x,y,r,b in regions(kind,mask):
        pad=max(2,round((b-y)*0.14))
        left,top=max(0,round((x-pad)*w/640)), max(0,round((y-pad)*h/360))
        right,bottom=min(w,round((r+pad)*w/640)),min(h,round((b+pad)*h/360))
        label,conf=reader.line(frame[top:bottom,left:right],kind)
        if label and conf >= config.ocr.confidence:
            parts.append(dict(text=label,score=conf,xyxy=[left,top,right,bottom]))
    return parts
