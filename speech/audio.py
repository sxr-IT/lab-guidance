# 通过 FFmpeg 将不同音频来源转换成统一的 PCM 波形，让后续算法按相同采样率处理。
"""Decode the first audio track on the source timeline, or a Windows microphone."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import re
import sys

RATE = 16000
ROOT = Path(__file__).resolve().parents[1]


def ffmpeg():
    runtime = str(ROOT / "runtime")
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# 列出系统可用的音频输入，供现场模式选择设备。
def microphones():
    proc = subprocess.run(
        [ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    return re.findall(r'"(.+)" \(audio\)', proc.stderr)


# 按块读取音频。已处理采样点数除以采样率就是已经过的秒数。
@contextmanager
def pcm_reader(source, start, end, mic, *, on_open=None):
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if mic is None:
        cmd += ["-i", str(source)]
        # Keep leading gaps in delayed audio tracks. Trim after resampling so
        # sample n always corresponds to start + n / RATE on the source clock.
        filters = "aresample=16000:async=1:first_pts=0,atrim=start_sample=" + str(round(start * RATE))
        if end is not None:
            filters += ":end_sample=" + str(round(end * RATE))
    else:
        cmd += ["-f", "dshow", "-audio_buffer_size", "100", "-i", "audio=" + mic]
        filters = "aresample=16000"
        if end is not None:
            cmd += ["-t", str(end)]
    cmd += ["-map", "0:a:0", "-vn", "-ac", "1", "-af", filters,
            "-ar", str(RATE), "-f", "s16le", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            if on_open is not None:
                on_open(proc)
            yield proc.stdout
            if proc.wait():
                raise ValueError("无法读取音轨，请检查文件是否有声音或麦克风名称是否正确。")
        finally:
            if proc.poll() is None:
                proc.kill()

