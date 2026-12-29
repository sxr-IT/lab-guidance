# 把识别出的零散文本合成有起止时间的事件，再将文字与同一视频的器材记录关联。
"""对教学视频逐帧定位文字段，识别代表帧并按原片时钟输出。"""
import hashlib
import json
import math
from pathlib import Path
import re
import cv2
from .reader import Reader, read_frame, MODEL
from .regions import scan

REVIEWS = json.loads(Path(__file__).with_name("reviewed.json").read_text(encoding="utf-8"))


# 在化学式和浓度上下文中处理易混字符，避免全局替换误伤普通句子。
def normalize(text):
    # 仅在化学式或浓度上下文修正常见的字形混淆，不推断用量。
    text = re.sub(r"(?<![A-Za-z])HC[I1](?![a-zA-Z])", "HCl", text)
    return re.sub(r"(?<![A-Za-z0-9])O\.(\d+)(?=\s*M\b)", r"0.\1", text)


# 根据所在行和横向位置组织多块文字，保留同一画面中并列的说明。
def join_lines(lines):
    rows = []
    bottom = -1
    for line in lines:
        if line["xyxy"][1] >= bottom:
            rows.append([])
        rows[-1].append(line)
        bottom = line["xyxy"][3]
    return "\n".join("  |  ".join(x["text"] for x in row) for row in rows)


# 合并重复段并处理渐变，避免把一条字幕当作几十次独立操作。
def consolidate(groups, fps):
    # 对于渐变过渡页，仅保留稳定内容，不混淆连续出现的不同操作。
    merged = []
    for kind,a,b in groups:
        if kind == "slide" and b-a < 0.5*fps and len(groups) > 1:
            continue
        merged.append((kind,a,b))
    return merged


# 对候选事件读取代表帧并识别，将帧位置转换成视频时间。
def recognize_events(cap, groups, fps, out):
    reader = Reader()
    frames = out / "frames"
    frames.mkdir()
    segments = []
    for kind, a, b in consolidate(groups, fps):
        idx = (a+b)//2
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
            raise OSError(f"无法定位到第 {idx} 帧")
        ok,frame = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-1-idx) > 0.5:
            raise OSError(f"不能确认第 {idx} 帧的位置")
        lines = read_frame(reader,frame,kind)
        if not lines:
            continue
        raw = join_lines(lines)
        for ln in lines:
            ln["raw_text"] = ln["text"]
            ln["text"] = normalize(ln["text"])
        text = join_lines(lines)
        if any(x in text for x in ("脚本编辑","实验操作　","教学中心","导演","现场拍摄","剪辑制作")):
            continue
        if (kind == "slide" and len(lines)==2 and all(
                (line["xyxy"][3]-line["xyxy"][1]) > .17*frame.shape[0] for line in lines)):
            # 片尾演职员名单的两排大字与左右两列小字，排除在操作说明外。
            continue
        ok, jpg = cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,95])
        if not ok:
            raise OSError("保存原片帧失败")
        correction = REVIEWS.get(hashlib.sha256(jpg).hexdigest())
        mode = "reviewed" if correction else ("normalized" if text != raw else "raw")
        text = correction or text
        t = dict(kind=kind, start_frame=a, end_frame_exclusive=b, start_seconds=round(a/fps,6),
                 end_seconds=round(b/fps,6), source_frame_index=idx,
                 source_time_seconds=round(idx/fps,6), image=f"frames/frame_{idx:06d}.jpg",
                 text=text, raw_text=raw, text_source=mode, lines=lines)
        if segments:
            prev=segments[-1]
            if (a-prev["end_frame_exclusive"] <= .32*fps and prev["kind"]==kind and
                    "".join(text.split())=="".join(prev["text"].split())):
                # 保留首个清晰帧，结束时间延伸至最后一次连续出现。
                prev.update(end_frame_exclusive=b,end_seconds=t["end_seconds"])
                continue
        (out/t["image"]).write_bytes(jpg.tobytes())
        segments.append(t)
    return segments


# 核对录像来源后再按时间关联，防止混入另一场实验的检测框。
def detection_links(report, path):
    """按同源原片帧号建立可选的视觉记录索引，不把最近的旧框当作同期证据。"""
    data=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (Path(data["source_video"]).resolve()!=Path(report["source_video"]).resolve()
        or abs(data["source_fps"]-report["source_fps"])>0.0001
        or data.get("time_origin")!="source_video_start"):
        raise ValueError("视觉记录与识别文字的原片或时间基准不同")
    report["detections_file"]=str(Path(path).resolve())
    frames=data["frames"]
    for seg in report["segments"]:
        seg["detection_frame_indices"]=[f["source_frame_index"] for f in frames
            if seg["start_frame"] <= f["source_frame_index"] < seg["end_frame_exclusive"]]


# 从区域扫描到文字事件，再到报告导出。排查缺字时先看候选区域有没有被选中。
def extract(source, out, start=0, end=None, detections=None):
    from .report import export
    source=source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(source))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0 < fps < 1000 or count <= 0:
            raise ValueError("无法读取视频时长或帧率")
        first=math.ceil(start*fps)
        stop=min(math.ceil(end*fps),count) if end is not None else count
        if first >= stop:
            raise ValueError("选定的时间范围没有视频帧")
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise ValueError("不能定位回放起点")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise FileExistsError(f"请使用新的输出目录。{out}")
        out.mkdir(exist_ok=True,parents=True)
        print(f"正在逐帧定位教学文字  {source.name}  {stop-first} 帧",flush=True)
        groups=list(scan(cap,first,stop,fps))
        print(f"正在识别 {len(groups)} 个候选片段的代表帧",flush=True)
        events=recognize_events(cap,groups,fps,out)
        report=dict(source_video=str(source),source_fps=fps,time_origin="source_video_start",
                    source_width=int(cap.get(3)),source_height=int(cap.get(4)),model=MODEL.name,
                    segments=events)
        if detections is not None:
            detection_links(report,detections)
        export(report,out)
        print(f"已识别 {len(events)} 段。打开 {out/'index.html'}",flush=True)
        if not events:
            print("未找到本模式支持的黄字红边字幕或黑底白字说明页。")
        return report
    finally:
        cap.release()

