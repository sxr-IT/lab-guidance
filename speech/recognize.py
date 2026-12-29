# 离线语音流程。先分出人声片段，再用本地识别模型解码，结合化学术语生成带时间戳的文本。
"""Offline X-ASR recognition. All exported times use the original recording."""
from lab_config import config
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import sys
import re

from .audio import RATE, ROOT, pcm_reader

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
TERMS = HERE / "terms.txt"
MODEL_ID = "sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03"


# 检查术语能否由模型词表表示，并准备识别后的词语修正，避免使用模型不认识的编号。
def terminology(terms):
    """Only the built-in titration list enables homophone correction."""
    if terms is None:
        return [], {}
    words = [w.strip() for w in terms.read_text(encoding="utf-8-sig").splitlines() if w.strip()]
    fixes = {}
    if terms.resolve() == TERMS.resolve():
        fixes = json.loads((HERE / "corrections.json").read_text(encoding="utf-8"))
        fixes = {k: v for k, v in fixes.items() if v in words}
    # The acoustic model has a fixed 4000-character Chinese vocabulary.
    vocab = {line.rsplit(" ", 1)[0] for line in
             (MODELS / "tokens-cjk.txt").read_text(encoding="utf-8").splitlines()}
    encoded = []
    for w in words:
        alias = w if all(ch in vocab for ch in w) else next((k for k,v in fixes.items() if v == w), w)
        if not re.fullmatch(r"[\u3400-\u9fff]+", alias) or any(ch not in vocab for ch in alias):
            raise ValueError(f"热词含词表外字符，请修改热词或使用 --no-hotwords。{w}")
        encoded.append(alias)
    return encoded, fixes


# VAD 负责判断何时有人说话，ASR 负责把这段声音转成文字，两者分工不同。
def engines(threads, terms, *, live=False):
    runtime = str(HERE / "runtime")
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    import sherpa_onnx as sherpa
    cfg = sherpa.VadModelConfig()
    cfg.silero_vad.model = str(MODELS / "silero_vad.onnx")
    cfg.silero_vad.min_speech_duration = 0.18
    cfg.silero_vad.min_silence_duration = config.speech.live_silence if live else config.speech.offline_silence
    cfg.silero_vad.max_speech_duration = 9.0 if live else 12.0
    cfg.sample_rate = RATE
    files = dict(encoder="encoder-epoch-99-avg-1.int8.onnx", decoder="decoder-epoch-99-avg-1.onnx",
                 joiner="joiner-epoch-99-avg-1.int8.onnx", tokens="tokens-cjk.txt")
    for name in [*files.values(), "silero_vad.onnx"]:
        if not (MODELS / name).is_file():
            raise FileNotFoundError(f"缺少语音模型文件 {MODELS / name}")
    options = {k: str(MODELS / v) for k, v in files.items()}
    words, fixes = terminology(terms)
    cache = ROOT / "output"
    cache.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=cache) as tmp:
        if words:
            hotwords = Path(tmp) / "hotwords.txt"
            hotwords.write_text("\n".join(words) + "\n", encoding="utf-8")
            options.update(hotwords_file=str(hotwords), hotwords_score=config.speech.hotword_score)
        asr = sherpa.OfflineRecognizer.from_transducer(
            **options, num_threads=threads, sample_rate=RATE,
            decoding_method="modified_beam_search", max_active_paths=4, provider="cpu")
    return sherpa.VoiceActivityDetector(cfg, buffer_size_in_seconds=60), asr, fixes


def clock(seconds, decimal="."):
    seconds, ms = divmod(round(seconds * 1000), 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{sec:02d}{decimal}{ms:03d}"


# 按照识别单元的时间位置切分原文，保留英文空格，并为字幕分配起止时间。
def split_text(result, start, end):
    """Split long utterances only at boundaries supported by the decoder."""
    text = result.text.strip()
    if not re.search(r"\w", text):
        return
    pos = left = 0
    begin = start
    # Match token offsets against the original text to preserve English spaces.
    for token, ts in zip(result.tokens, result.timestamps):
        word = token.replace("▁", " ").strip()
        if not word:
            continue
        i = text.find(word, pos)
        if i < 0:
            break
        elapsed = start + ts - begin
        if (i > left and end - (start + ts) > 0.35 and elapsed >= 1.2
                and (text[i-1] in "。？！!?" or
                     (text[i-1] in "，,；;" and elapsed >= 4) or
                     (elapsed >= 8 and not word[0] in "。，！？；,.!?" and
                      not (word[0].isascii() and text[i-1].isascii())))):
            yield begin, start + ts, text[left:i].strip()
            begin, left = start + ts, i
        pos = i + len(word)
    yield begin, end, text[left:].strip()


# 把音频块送入语音活动检测器，得到完整语音段后再解码。
def recognize(source, start, end, threads, terms, mic=None):
    import numpy as np
    vad, model, fixes = engines(threads, terms)
    segments = []
    count = 0

    def decode():
        while not vad.empty():
            speech = vad.front
            offset = speech.start
            samples = np.asarray(speech.samples, dtype=np.float32)
            vad.pop()
            lo, hi = start + offset / RATE, start + min(count, offset + len(samples)) / RATE
            if hi <= lo:
                continue
            stream = model.create_stream()
            stream.accept_waveform(RATE, samples)
            model.decode_stream(stream)
            for a, b, text in split_text(stream.result, lo, hi):
                a = max(round(a, 3), segments[-1]["end_seconds"] if segments else start)
                b = round(b, 3)
                if b <= a or not text:
                    continue
                raw = text
                for src, dst in fixes.items():
                    text = text.replace(src, dst)
                segments.append(dict(start_seconds=a, end_seconds=b, text=text, raw_text=raw))
                print(f"[{clock(a)} - {clock(b)}] {text}", flush=True)

    try:
        with pcm_reader(source, start, end, mic) as audio:
            while data := audio.read(1024):
                wave = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                count += wave.size
                vad.accept_waveform(wave)
                decode()
    except KeyboardInterrupt:
        if mic is None:
            raise
        print("\n结束麦克风识别。")
    if not count:
        raise ValueError("选定时间范围内没有音频数据，请检查起止时间和音轨。")
    vad.flush()
    decode()
    return dict(source_video=str(source) if source else None, microphone=mic,
                time_origin="source_video_start" if source else "microphone_start",
                start_seconds=start, end_seconds=round(start + count / RATE, 3),
                sample_rate=RATE, model=MODEL_ID, vad="silero_vad",
                hotwords_file=str(terms.resolve()) if terms else None, corrections=fixes, segments=segments)


def output_dir(stem):
    base = ROOT / "output" / (stem + "_语音识别")
    directory = base
    number = 1
    while True:
        try:
            directory.mkdir(parents=True)
            return directory
        except FileExistsError:
            number += 1
            directory = base.with_name(f"{base.name}_{number}")


# 同一份识别结果输出为不同格式，阅读文字、视频字幕和程序分析分别使用对应文件。
def save(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    text, captions = [], []
    for i, segment in enumerate(data["segments"], 1):
        a, b, line = (segment[k] for k in ("start_seconds", "end_seconds", "text"))
        text.append(f"[{clock(a)} - {clock(b)}] {line}\n")
        captions.append(f"{i}\n{clock(a, ',')} --> {clock(b, ',')}\n{line}\n\n")
    files = {"speech.txt": "".join(text), "speech.srt": "".join(captions),
             "speech.json": json.dumps(data, ensure_ascii=False, indent=2) + "\n"}
    for name in files:
        if (folder / name).exists():
            raise FileExistsError(f"已有同名结果，请更换输出目录。{folder / name}")
    for name, content in files.items():
        with (folder / name).open("x", encoding="utf-8") as f:
            f.write(content)
    print(f"识别完成，共 {len(text)} 段。结果目录 {folder}", flush=True)
    if not text:
        print("所选范围未识别出有效语音。")


# 封装从识别到写盘的完整流程，单独运行语音模块时从这里跟进。
def transcribe(source, start=0.0, end=None, out=None, threads=config.performance.speech_threads, terms=TERMS, mic=None):
    if source:
        source = source.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"找不到输入文件 {source}")
    if out is not None:
        out = out.resolve()
        if out.is_file() or any((out / ("speech." + ext)).exists() for ext in ("json", "txt", "srt")):
            raise FileExistsError(f"请指定没有同名语音结果的输出目录。{out}")
    print("正在本地识别语音，使用 X-ASR 和 Silero VAD。", flush=True)
    data = recognize(source, start, end, threads, terms, mic)
    save(data, out if out is not None else output_dir(source.stem if source else "麦克风"))

