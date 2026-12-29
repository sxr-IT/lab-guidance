# 将文字事件写成复核资料。页面中的时间、截图和文字都应指向同一段原片。
"""导出原片时间轴、可加载到原片的字幕和本地交互复核页。"""
import json
from pathlib import Path


# 把秒数格式化成便于定位录像的时间表示。
def stamp(t,sep="."):
    sec,ms=divmod(round(t*1000),1000)
    h,rem=divmod(sec,3600)
    m,s=divmod(rem,60)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


# 把识别事件与查看页面组装到输出目录中，便于逐条播放和对照。
def export(report,out):
    text,srt=[],[]
    for i,item in enumerate(report["segments"],1):
        a,b,line=item["start_seconds"],item["end_seconds"],item["text"]
        text.append(f"[{stamp(a)} - {stamp(b)}]  第 {item['source_frame_index']} 帧\n{line}\n\n")
        srt.append(f"{i}\n{stamp(a,',')} --> {stamp(b,',')}\n{line}\n\n")
    (out/"ocr.txt").write_text("".join(text),encoding="utf-8")
    (out/"ocr.srt").write_text("".join(srt),encoding="utf-8")
    (out/"ocr.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    page=Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    data=json.dumps(dict(report,video_url=Path(report["source_video"]).as_uri()),ensure_ascii=False)
    (out/"index.html").write_text(page.replace("/*DATA*/",data.replace("<",r"\u003c")),encoding="utf-8")

