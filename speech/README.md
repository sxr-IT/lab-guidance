# 滴定实验语音识别

使用 [X-ASR](https://github.com/Gilgamesh-J/X-ASR) 的 [中英文离线标点 INT8 版](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html) 和 [Silero VAD](https://k2-fsa.github.io/sherpa/onnx/vad/silero-vad.html)。语音留在本机，不需要云端账号。模型按停顿分段，长句会参考解码时间和标点继续拆分。分段时间是模型估计，不能当作液面变化或动作发生的精确时间。

## 运行

在 Windows CMD 中运行这两行，弹窗选择视频或录音。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe run_pipeline.py speech
```

**指定文件和时间范围。** 去掉 `--start` 和 `--end` 可处理全片。音频文件也可用 `--audio`。加 `--out "output\speech_check"` 可指定结果目录，已有同名结果时会提示换目录。

```cmd
set "VIDEO=%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4"
D:\Anaconda\python.exe run_pipeline.py speech --video "%VIDEO%" --start 780 --end 820
```

**麦克风测试。** Windows 下先列出设备，再把第二行的编号换成所需设备。示例监听 30 秒，省略 `--end 30` 后按 Ctrl+C 结束并保存。每次停顿后输出转写，只保存文字和时间，不保存原始声音。

```cmd
D:\Anaconda\python.exe run_pipeline.py speech --list-mics
D:\Anaconda\python.exe run_pipeline.py speech --mic 0 --end 30
```

**热词与纠错。** `terms.txt` 是默认热词，每行一个词。`corrections.json` 列出滴定术语的同音替换。词表缺少钠、酚、酞等字，程序使用读音相同的词辅助解码，随后按表还原。替换可能出错，核查时对照 `raw_text` 和原片。`--no-hotwords` 关闭热词和替换。`--hotwords` 支持自定义 UTF-8 中文词表，仅接受模型词表内的汉字，自定义文件不启用内置替换。

```cmd
D:\Anaconda\python.exe run_pipeline.py speech --video "%VIDEO%" --no-hotwords --start 780 --end 820
D:\Anaconda\python.exe run_pipeline.py speech --help
```

## 输出与时间

- `speech.txt` 和 `speech.srt` 使用处理后的文字，SRT 可加载到原片。分段识别也从原片零秒开始计时，导出短片需要另行减去偏移才能以短片起点播放字幕。
- `speech.json` 包含 `source_video`、`time_origin` 和 `segments`。每段有 `start_seconds`、`end_seconds`、`text` 和 `raw_text`。`raw_text` 是启用相应解码配置后、术语替换前的模型输出。麦克风从采集起点计时。
- FFmpeg 读取第一条音轨，转成 16 kHz 单声道。静音段不输出文字。关键数字可能跨段，识别结果需人工复核。需要摄像头联动时使用 [live 模式](../README.md)，独立 speech 模式只转写。

## 本机部署与复测

本机使用 Windows x64、Python 3.13 和项目自带的 FFmpeg。`speech\runtime` 内已单独安装 `sherpa-onnx==2.0.4` 及 `sherpa-onnx-core==2.0.4`，模型在 `speech\models`。如需重建，项目运行环境还需 NumPy 和 imageio-ffmpeg。

- [X-ASR 原包](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03.tar.bz2) 的 encoder、decoder、joiner 和词表已解包。`tokens-cjk.txt` 仅移除 `tokens.txt` 中单汉字前的分词标记 `▁`，保留全部编号以支持中文字符热词。原始词表同时保留。
- [Silero 模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) 使用 16 kHz 版本。运行以下命令检查静音、截取、时间格式和文件保护。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe -B -m unittest speech.test_speech
```
