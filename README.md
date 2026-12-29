# lab-guidance · 化学实验室指导

[Python 初学者阅读指南](READING.md) 从一帧画面跟到下一步预测，附算法索引和测试示例。

本仓库提供多模态引导源码。运行需要另行配置 Python 依赖、器材检测与动作模型权重、手部模型、OCR 及语音模型。

D:\Anaconda\python.exe run_pipeline.py live --full --camera 0 --mic 0

项目位于 `D:\lab-guidance`，目前可以检测实验器材、跟踪目标、识别刻度线，并在部分滴定管近景中估读液面。支持教学视频画面文字识别和时间对齐。支持摄像头与麦克风实时核对，匹配后显示意图和提示。

[实时联动](#实时核对实验话语和画面) · [查看置信度](#查看置信度) · [视频检测与导出](#视频检测与导出) · [画面文字](#画面文字与原片对齐) · [语音识别](#语音识别) · [刻度与液面](#刻度与液面) · [摄像头](#摄像头) · [关键帧与短片](#关键帧与短片) · [模型与阈值](#模型与阈值) · [继续训练](#继续训练) · [命令帮助](#命令帮助) · [结果字段](#结果字段)

## 一次选片运行综合识别

在项目目录的 Windows CMD 运行 `python run_pipeline.py`，选择一部实验视频。首帧推理完成后，窗口会显示器材框、刻线、手部轨迹、动作分类、同期语音、画面文字和引导信息。预览按本机推理速度更新，导出的视频为无声标注回放。按 Q 或 Esc 可关闭预览，后台继续处理。

每次结果保存在 `output\综合识别\时间戳`。combined.mp4 是综合回放，timeline.jsonl 记录原片秒数和完整识别内容，summary.json 记录本次处理范围、帧数和音轨状态。语音到达停顿前可显示临时字幕。画面文字支持项目现有的教学叠字和说明页。

需要指定片段时使用 `python run_pipeline.py all --start 365 --end 370`，也可加 `--video` 指定路径或加 `--no-preview` 后台处理。单独调试使用 `detect`、`actions`、`speech`、`ocr` 子命令。摄像头与麦克风核对使用 `live`，原有 `demo` 和 `train` 入口照常使用。旧版直接带检测参数的命令仍走目标检测入口。

## 手部与器材动作识别

在项目目录的 Windows CMD 输入下面的命令，或在资源管理器中双击项目里的 actions.cmd。

    actions.cmd

在弹出的选择框中双击实验视频，程序会识别整段视频并显示动作预览。处理完成后，在 D:\lab-guidance\output\actions 下最新的时间戳文件夹查看 actions.mp4 和 actions.csv。

在 Windows CMD 运行以下两行，先做三项功能验证。程序读取原片，不需要摄像头、麦克风或研究目录的预测缓存。项目中已带相应模型和专用依赖。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe -B -X utf8 run_pipeline.py actions --verify --out "D:\codex\titration-object-detection\动作识别验证"
```

识别出第一帧后会自动打开预览窗口。左侧显示实验画面、手部骨架和跟踪到的器材，右侧逐帧更新动作判断。窗口按本机推理速度刷新。点击窗口后按 Q、Esc 或点击关闭按钮可收起预览，程序会继续识别并保存结果。需要全程后台运行时加 `--no-preview`。自选视频也使用相同的预览方式。

成功时终端最后显示 **动作验证通过 3/3**。命令会打印本次结果目录，每次新建一个以时间命名的文件夹。省略 --out 时，结果位于项目的 output\actions 目录。验证失败会返回非零退出码。可在命令执行完后立即运行 echo %ERRORLEVEL% 查看退出码，0 表示通过。

| 输出 | 原片与区间 | 检查要点 |
|---|---|---|
| pour.mp4 | 酸碱滴定.mp4 第 365 至 368 秒 | 两版末帧均为倾倒，最近窗口内至少 8 帧有斜管边缘 |
| shake.mp4 | 酸碱滴定.mp4 第 733 至 736 秒 | 两版末帧均为摇瓶，手和器材至少有 6 帧配对位移，器材换向至少 3 次 |
| wash.mp4 | 酸碱滴定法测定未知碱浓度.mp4 第 46 至 49 秒 | 两版末帧均未提示倾倒或摇瓶，至少 8 帧检测到洗瓶与烧杯共现。待确认表示暂缓提示 |

每段都有同名 CSV。先看末行的常规版、谨慎版及依据，再回看视频中的手部骨架、器材框和斜管候选。summary.json 汇总每项结果，顶层 passed 为 true 表示全部检查通过。这是已知片段的功能验证，不能把通过数当成测试集准确率。

程序默认在当前用户桌面的 化学实验引导\实验操作视频 目录查找两部原片。若移动了原片，给上述命令加 --video-dir "D:\实验操作视频" 并按实际位置修改路径。文件名、剪辑和时间轴需要和原片一致。

**选择其他时间段** 可以使用以下命令。将视频路径、起点和终点换成自己的值。起止单位为秒，终点不含在内，最少截取 2 秒。省略 --end 会处理至视频末尾，完整视频可能耗时较长。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe -B -X utf8 run_pipeline.py actions --video "%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4" --start 900 --end 904 --out "D:\codex\titration-object-detection\动作识别验证"
```

查看 actions.mp4、actions.csv 和 summary.json。自选视频没有给定标准答案，passed 为 null。只需表格时可加 --no-video。默认每秒采样 12 帧，原视频帧率需至少 12。前 23 帧显示观察中，从第 24 帧开始根据最近两秒判断，输出回放为无声视频。常规版优先保留动作，谨慎版在摇瓶证据不足时暂缓提示。程序不能确认液体已经流出，也不能判定操作是否合规。

**开发验证** 可运行下列命令，无需视频。更多参数见 actions --help。

```cmd
D:\Anaconda\python.exe -B -X utf8 -m unittest test_actions test_live
```

动作模块独立于 live 和 demo。actions 使用现有 instruments-obb.pt 与手部局部补检，关闭 SegFormer 和容器复判以保持轨迹实验的输入方式。手部模型和六份轻量时序权重在 actions\weights，本地 MediaPipe 依赖在 actions\vendor。普通识别与验证统一平均两组共六份分类分数，未根据文件名选择权重。早期实验按视频分组使用三份权重，历史准确率不能直接作为本入口的性能指标。未重训模型，未改变实时语音提示流程。

## 实时核对实验话语和画面

在 Windows CMD 中运行。第一条命令进入项目，第二条列出麦克风，第三条同时使用摄像头 0 和麦克风 0。若头戴式麦克风的编号为 1，就改成 `--mic 1`。按 Q 或 Esc 退出。建议使用实验者佩戴的近讲麦克风，程序会识别该设备收到的语音，暂时无法通过声纹排除旁人。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe run_pipeline.py speech --list-mics
D:\Anaconda\python.exe run_pipeline.py live --camera 0 --mic 0
```

左侧是实时画面，右侧是最近一次完成的器材检测。听写行显示可能变化的临时字幕。说完后稍作停顿，查看上句、核对、意图和提示。只有定稿后且同期画面满足条件才显示意图和下一步核对提示。界面不会给出实验合格结论。

| 可以试说的话 | 需要同时看见的证据 |
| --- | --- |
| 我拿着锥形瓶 | 锥形瓶 |
| 我要读滴定管的刻度 | 滴定管与关联到该管的连续刻线 |
| 我要调节滴定管液面 | 滴定管与关联刻线 |
| 我准备润洗滴定管 | 滴定管 |
| 我准备开始滴定 | 同一画面中的滴定管和锥形瓶 |

**没有接入设备时用原视频模拟现场。** 以下命令按原速处理原片的画面和音轨，不调用麦克风和摄像头。建议对比第 948 秒附近和第 970 秒附近的结果。`--headless` 仅在终端输出，`--detect-fps 3` 设置每秒最多推理 3 次。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe run_pipeline.py live --replay "%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4" --start 945 --end 974
```

记录默认保存在 `output\实时核对\日期_时间.jsonl`。每次运行生成独立文件，含转写文字、检测框、刻线数量、匹配依据和提示，不保存原始录音或录像。用 `--out` 可换目录。`live` 是实时联动入口，普通视频的 `--speech` 仍用于离线批量导出。

当前版本采用[时间与器材匹配规则](alignment/README.md)及[提示模板](guidance/README.md)。它只判断画面线索能否支持说出的意图，不能确定实验者已完成动作、读数准确、药品无误或符合老师的规程。

## 查看置信度

在 VS Code 中打开项目，终端选择 **Command Prompt / CMD**。复制下面四行即可检查自己录制的 `酸碱滴定.mp4`。程序只分析指定的 8 个时间点，完成后用浏览器打开带框图片。

```cmd
cd /d D:\lab-guidance
set "VIDEO=%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4"
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 46 157 575 785 799 800 910 975 --out "output\check"
start "" "output\check\index.html"
```

**后续命令在同一个 CMD 窗口里运行，每次只选需要的示例。** 新开终端后先重新执行上面的前两行。换视频只需修改 `set` 行中的路径，并把时间点改到新视频的时长内。所有时间都按原片起点计算，单位为秒。

- 框上若显示 `锥形瓶 0.86 #3`，`0.86` 是这次检测的置信分数，`#3` 是跟踪编号。独立关键帧没有跟踪编号。
- 框上分数保留两位小数，JSON 里的 `score` 保留更多小数。高分也可能框错，检查时要同时看器材类别、框的位置和漏掉的器材。
- 想直接在终端查看这 8 帧的分数，运行下方命令。每行依次显示原片秒数、器材名称和分数。空列表表示该帧没有检出器材。

```cmd
D:\Anaconda\python.exe -X utf8 -c "import json; data=json.load(open(r'output\check\detections.json',encoding='utf-8')); print(*[(f['seconds'],[(d['name'],d['score']) for d in f['detections']]) for f in data['frames']],sep='\n')"
```

## 视频检测与导出

**弹窗选视频。** 在 VS Code 里按 F5 并选择 **运行滴定实验 · 目标检测**，也可以运行下面的命令。关闭预览窗口后，程序会继续导出，等终端提示完成再打开结果。

```cmd
D:\Anaconda\python.exe run_pipeline.py
```

**先试一小段。** 下例从 13 分 17 秒开始，到 13 分 21 秒前结束，每秒约检测 3 次。`--start` 包含起点，`--end` 不含终点，省略终点会处理到视频末尾。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --start 797 --end 801 --detect-fps 3
```

**整段导出，不开预览。** `--no-preview` 关闭过程预览。默认每秒约检测 1 次，普通视频保留原帧率。去掉 `--no-preview` 可边看边导出。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --no-preview
```

**逐帧检查动作。** `--every-frame` 对每帧做推理，优先于 `--detect-fps`。CPU 处理整段会很慢，建议先截取几秒。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --start 973 --end 977 --every-frame --no-preview
```

**查看结果。** 默认在 `output\酸碱滴定_目标检测\` 生成带框 MP4 和 `detections.json`。同名目录存在时，新目录会追加 `_2`、`_3` 等编号。用下面的命令打开输出目录。

```cmd
explorer output
```

**指定文件名。** `--output` 后接 MP4 文件路径。下例生成 `output\review.mp4` 和 `output\review.json`。任一文件已存在时需要换名。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --start 797 --end 801 --output "output\review.mp4" --no-preview
```

## 画面文字与原片对齐

在 CMD 里运行下面两行，按住 Ctrl 可同时选择两个教学视频。识别直接读取画面，不需要讲解音轨。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe run_pipeline.py ocr
```

也可以直接运行两段原片，或仅检查第二部片子的 75 到 85 秒。

```cmd
cd /d D:\lab-guidance
set "V=%USERPROFILE%\Desktop\化学实验引导\实验操作视频"
D:\Anaconda\python.exe run_pipeline.py ocr --video "%V%\酸碱滴定法测定未知碱浓度.mp4" "%V%\酸碱滴定基本操作与实验现象.mp4" --out "D:\codex\titration-object-detection\教学视频文字对齐"
D:\Anaconda\python.exe run_pipeline.py ocr --video "%V%\酸碱滴定基本操作与实验现象.mp4" --start 75 --end 85
```

默认在 `output\视频名_画面文字` 下打开 `index.html` 查看结果。重复运行会自动新建带编号的目录。选择时间段查看代表帧，点击显示文字框核对各标签的位置。点击播放原片可从该段开始播放，文字随时间切换。浏览器无法直接播放本地视频时，可点击选择原片。截图和文字可离线查看。

| 输出 | 用途 |
| --- | --- |
| `ocr.txt` 和 `ocr.srt` | 带起止时间的文字稿和可加载到完整原片的字幕 |
| `ocr.json` | `segments` 数组内每段含起止秒数、原片帧号、代表帧路径、文字原文 `raw_text` 和显示文字 `text` |
| `frames\` | 每段保留一张原片截图，`lines` 中的 `xyxy` 是原图左上角至右下角的像素坐标，`score` 是文字识别分数 |

**关联器材和刻度**　运行下一条命令后选择一个视频。程序先导出视觉结果，再把文字结果写到本次结果目录的 `ocr` 子目录。只想看指定时段可加 `--start 75 --end 85`。

```cmd
D:\Anaconda\python.exe run_pipeline.py --ocr --no-preview
```

如果已经有同一原片的视觉检测记录，运行 `D:\Anaconda\python.exe run_pipeline.py ocr --detections "检测记录的完整路径\detections.json"` 并选择该原片。每段的 `detection_frame_indices` 仅列出落在该时间范围内且实际做过检测的原片帧号。空列表表示这一段没有采样记录。

**时间与适用范围**　以原片第 0 帧为起点，`start_frame` 包含，`end_frame_exclusive` 不包含。秒数按帧号除以原片帧率计算。两段教学视频均为固定 25 帧/秒，每帧间隔 0.04 秒。截取片段时保留原片时间。渐变和极短文字可能缺失，变帧率视频的时间可能有偏差。文字出现的时间不一定等于动作起止时间。

本地用 OpenCV 逐帧定位黄字红边字幕、画面标签和黑底白字说明页，再用 PP-OCRv4 中文识别模型读取稳定片段的代表帧。模型来自 `rapidocr_onnxruntime` 1.4.4 的 `ch_PP-OCRv4_rec_infer.onnx`，由 ONNX Runtime 在 CPU 上执行。此模式针对这两段教学视频的版式，不能保证读出其他风格的文字或仪器上的小字。`text_source` 为 `raw` 时采用模型原文，`normalized` 表示规则修正了易混淆字形，`reviewed` 表示按代表帧 JPEG 的 SHA-256 精确匹配了 `ocr/reviewed.json` 中的校对稿。化学式、下标、单位和数值请对照截图核实。

## 语音识别

在 Windows CMD 进入项目目录，运行以下两行弹窗选择实验视频或录音。语音识别在本机 CPU 上运行，不需要上传音频。

```cmd
cd /d D:\lab-guidance
D:\Anaconda\python.exe run_pipeline.py speech
```

**先试 20 秒。** 这里单独设置视频路径，方便在新终端直接运行。`--start` 和 `--end` 都从原片开头计时，单位为秒。

```cmd
cd /d D:\lab-guidance
set "VIDEO=%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4"
D:\Anaconda\python.exe run_pipeline.py speech --video "%VIDEO%" --start 797 --end 817
```

**同时导出视觉与语音结果。** 在同一个窗口中运行。程序先完成器材、刻度检测视频的导出，再从原片同一时间段识别语音，结果放入同一个目录。若使用 `--output` 指定 MP4 文件，则语音结果写入旁边的 `文件名_语音识别` 子目录。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --start 797 --end 817 --speech --no-preview
```

单独识别默认保存到 `output\酸碱滴定_语音识别\`，重名时自动编号。`speech.txt` 适合阅读，`speech.srt` 可加载到原视频，`speech.json` 中的 `segments` 保存 `start_seconds`、`end_seconds`、`text`。截取一段识别时也保留原片时间。识别结果需要复核，特别是药品名称、数字和单位。

麦克风模式、滴定热词和安装说明见 [语音模块](speech/README.md)。

## 刻度与液面

普通视频、关键帧、短片和摄像头检测都包含刻度分析。要同时看器材框、置信度和刻度，直接用普通视频模式。

**只检查刻度线。** 加 `--scale-only` 跳过器材模型。下例每秒约分析 5 帧，按采样帧率导出复核视频，结果目录以 `_刻度识别` 结尾。需要逐帧复核时将 `--detect-fps 5` 换成 `--every-frame`。

```cmd
D:\Anaconda\python.exe run_pipeline.py --video "%VIDEO%" --scale-only --start 797 --end 801 --detect-fps 5
```

也可以弹窗选择其他视频，默认每秒约分析 1 帧。

```cmd
D:\Anaconda\python.exe run_pipeline.py --scale-only
```

青色表示成排的参考刻线，橙色表示通过局部对比度验证的细刻线，粉色标出液面。放大窗左侧是校正方向后的原图，右侧叠加标线，下方数量统计该组在整帧内的检出条数。多组并存时放大一组。两次采样之间只保留带时间戳的局部对照，原画面上的线仅在实际分析帧显示。

**估读范围有限。** 当前针对每大格 1 mL、向下递增、呈凹液面的滴定管。19 至 24 的局部数字模板来自 `酸碱滴定.mp4` 第 797、966 秒的镜像管身。至少三个数字与刻线序列一致，且暗弧、细刻线和邻近刻度通过检查时才显示估读。`reading_ml` 为空表示无法估读，原因见 `reading_status`。小数位数和器材置信分数都不能说明读数精度。其他管型、刻度方向和头戴视角需要重新采集与标定。

## 摄像头

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --camera 0
```

左侧连续显示实时画面，右侧显示最近一次完成检测的画面。点击预览窗口，按 **Q** 或 **Esc** 退出。摄像头模式只预览，不自动保存视频。若打开了其他设备，可通过快捷脚本改试编号 `1`。

```cmd
run.cmd --camera 1
```

## 关键帧与短片

**教学视频演示。** `run.cmd` 会自动加上 `demo`。不带参数时，它使用桌面实验操作视频目录中的 `酸碱滴定法测定未知碱浓度.mp4`，检测预设时间点，完成后打开结果页。直接运行 `run_pipeline.py demo` 会生成同一组结果，需手动打开网页。

```cmd
run.cmd
```

**检查指定时刻。** `--times` 后接一个或多个秒数，用空格分隔。输出包括 `frame_*.jpg`、`index.html` 和 `detections.json`。

```cmd
run.cmd --video "%VIDEO%" --times 797 799 966 --out "output\scale_frames"
start "" "output\scale_frames\index.html"
```

**生成采样短片。** `--clip` 后接起止秒数，`--sample-fps` 为每秒抽取的帧数，默认 3，使用不超过原帧率的正整数。下例输出 `clip_797-801s.mp4` 和 `clip_797-801s.json`。短片只保留采样帧，没有音频。需要原帧率时用普通视频的 `--start` 和 `--end`。

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --clip 797 801 --sample-fps 3 --out "output\clips"
start "" "output\clips\clip_797-801s.mp4"
```

**保存对照结果时请换目录。** `demo --out` 后接目录，重复运行会覆盖其中的同名文件。默认目录是 `output\detection\results`，形状词表对应 `output\detection\comparison`。`--video` 和 `--camera` 只能选一个。

## 模型与阈值

默认 `--backend auto` 使用本地 YOLO11n-OBB 权重 `detection\weights\instruments-obb.pt`。可识别滴定管、试剂瓶、锥形瓶、烧杯、洗瓶、量筒、容量瓶和移液管。检测新视频会复用已有权重，无需重新训练。

视频、`demo` 和 `live` 默认在刻线匹配后、跟踪前检查器材结构。弱框需要进一步判断时，程序调用本地 `detection\weights\segformer-b0` 区分人体和墙面。匹配到刻线的管框会保留。四类容器再与 `detection\weights\vessels.npz` 中的参考轮廓比较，跟踪、画面和话语匹配都使用复判后的类别。

参考库取自《酸碱滴定.mp4》的 18 个轮廓，每个轮廓包含 7 种裁剪。烧杯、试剂瓶、洗瓶和锥形瓶的结构相似度下限依次为 0.76、0.80、0.70、0.80，最高分还要领先第二名至少 0.12 才能改判。换实验场地或视角后可在同一条命令末尾添加 `--no-refine` 对比原流程。示例用同一段视频，分别保存到两个目录。

```cmd
cd /d D:\lab-guidance
set "VIDEO=%USERPROFILE%\Desktop\化学实验引导\实验操作视频\酸碱滴定.mp4"
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 26 42 52 542 704 881 --out output\refined
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 26 42 52 542 704 881 --no-refine --out output\baseline
```

| 调整项 | 默认行为 | 如何使用 |
| --- | --- | --- |
| `--threshold` | YOLO 通常保留 0.50 及以上的框。滴定管、移液管、量筒若有位置和方向相符的连续刻线，可放宽至 0.32 | 手动指定后所有类别统一使用该值，取值大于 0 且小于 1 |
| `--imgsz` | YOLO 输入尺寸 512 | 可设 128 至 2048，增大尺寸通常会增加耗时 |
| `--weights` | 本地仪器权重 | 指向类别名与项目匹配的 YOLO 旋转框 `.pt` 文件 |
| `--backend dino` | 使用 Grounding DINO Tiny，默认阈值 0.30 | 用于和旧模型对照，不能同时传 `--weights` |
| `demo --threads` | 默认 6 个 CPU 线程 | 例如 `--threads 4` |

**对比阈值。** 两次使用相同的画面和权重，分别打开两个网页。以本机当前权重为例，第 575 秒有一个约 0.40 的滴定管框，可以观察它在两组结果中的变化。调高阈值会过滤更多低分框，也可能漏掉器材。它不会提高模型给同一个框打出的分数。

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 157 575 799 --threshold 0.30 --out "output\score_030"
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 157 575 799 --threshold 0.70 --out "output\score_070"
start "" "output\score_030\index.html"
start "" "output\score_070\index.html"
```

**用相同画面对比模型。** 人工核对框的位置、误检和漏检。两种模型打分方式不同，直接比较分数高低无法判断哪个模型更准。

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 157 575 799 --backend yolo --imgsz 512 --out "output\yolo"
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 157 575 799 --backend dino --out "output\dino"
```

**测试 DINO 形状词表。** `demo` 在 `auto` 模式下显式传入 `--profile`、`--short-side` 或 `--model` 都会切换到 DINO。基础词表 `standard` 默认短边 480，形状词表 `shape` 默认短边 640。

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 157 575 799 --backend dino --profile shape --short-side 640 --model "detection\model" --threads 6 --out "output\dino_shape"
```

## 继续训练

**只想识别视频时跳过本节。** 下面的命令从当前仪器权重开始微调，训练 30 轮，每批 8 张，输入尺寸 512。`--data` 指向数据集配置，`--weights` 在训练时指定初始权重，`--out` 指定训练结果的父目录。

```cmd
D:\Anaconda\python.exe run_pipeline.py train --data "D:\codex\titration-object-detection\yolo_lab\instruments\data.yaml" --weights "detection\weights\instruments-obb.pt" --epochs 30 --batch 8 --imgsz 512 --out "output\training"
```

**测试新权重。** 每次训练会新建目录，保留项目原有权重。下例用首次训练的 `best.pt` 复查相同的 8 帧。若已训练多次，将路径换成终端最后打印的最佳权重路径。

```cmd
D:\Anaconda\python.exe run_pipeline.py demo --video "%VIDEO%" --times 46 157 575 785 799 800 910 975 --backend yolo --weights "output\training\instruments\weights\best.pt" --out "output\check_new"
start "" "output\check_new\index.html"
```

初版使用三段教学视频的人工粗标框、裁剪图和负样本进行微调，训练与验证样本来自相同视频。新增数据时建议按视频或实验场次划分训练集与验证集。每张图片配同名 `.txt`，每行写类别编号和四个顶点的八个归一化坐标，类别名与 `data.yaml` 和项目英文词表保持一致。负样本可使用空标注文件。

## 命令帮助

以下命令依次查看普通视频、演示、训练、语音和实时联动参数。普通视频用 `--output` 指定文件，演示和训练用 `--out` 指定目录。

```cmd
D:\Anaconda\python.exe run_pipeline.py --help
D:\Anaconda\python.exe run_pipeline.py demo --help
D:\Anaconda\python.exe run_pipeline.py train --help
D:\Anaconda\python.exe run_pipeline.py ocr --help
D:\Anaconda\python.exe run_pipeline.py speech --help
D:\Anaconda\python.exe run_pipeline.py live --help
```

## 结果字段

| 模式 | JSON 结构 | 帧号和时间 |
| --- | --- | --- |
| 画面文字 | 对象中的 `segments` 列表 | `start_seconds`、`end_seconds` 和代表帧 `source_frame_index` |
| 普通视频、仅刻度 | 对象中的 `frames` 列表 | `source_frame_index` 和 `source_time_seconds` |
| `demo --times` 关键帧 | 对象中的 `frames` 列表 | `frame` 和 `seconds` |
| `demo --clip` 短片 | 顶层直接是帧列表 | `frame` 和 `seconds` |

帧号从 0 开始。普通视频只记录实际分析过的帧，沿用的框不会重复写入 JSON。没有检出器材时 `detections` 为空列表。截取第 797 秒开始的片段，时间仍从约 797 秒记录。解码器未提供可用时间时按帧号除以原片帧率估算。

- **器材**　`detections` 中的 `label`、`name`、`score` 分别为英文类别、中文名称、模型得分。`xyxy` 依次为原片像素坐标的左、上、右、下。YOLO 的 `polygon` 为四个顶点，`tilt_deg` 为长边偏离竖直方向的角度，`scale_verified` 表示有相应刻线支持。
- **复判**　框上显示「复判」表示类别已修改。`score` 始终记录原检测分数，结构相似度单独保存在 `vessel.scores`。`vessel.original_name`、`best`、`margin` 和 `reason` 分别记录原类别、结构首选、领先幅度和判断依据。实时日志也保留 `vessel`。经过分割检查的保留框另有 `background.person` 和 `background.wall`，表示框内人体和墙面占比。
- **跟踪**　YOLO 在普通视频、短片和摄像头中用 ByteTrack 关联采样帧。`track_id` 为空表示尚未确认轨迹。切镜、移出画面和遮挡可能导致编号变化。
- **刻度**　`scales` 为刻度组列表。`detection_index` 若存在，指向同帧 `detections` 中从 0 开始的序号。未匹配的刻线可单独复核。`reference_lines` 和 `fine_lines` 每条记录依次为两个端点的 `x1, y1, x2, y2`，原点位于左上角。`pitch_px` 是沿管轴估计的相邻参考线间距，单位为像素。
- **读数**　`meniscus_xy` 是候选液面中心坐标，`number_anchors` 是数字模板匹配结果。仅刻度模式下 `detections` 为空，`model` 和 `score_threshold` 为 `null`。
- **离线语音时间**　同一原片的语音记录使用 `start_seconds`、`end_seconds` 和 `text`。若先截取音频，语音时间应补回片段在原视频中的起始偏移。

## 项目结构

| 位置 | 用途 |
| --- | --- |
| `run_pipeline.py`、`run.cmd` | 统一 Python 入口、演示模式快捷脚本 |
| `detection/video.py` | 视频选择、采样、预览和导出 |
| `detection/detector.py`、`detection/instruments.py` | 模型选择、器材检测、跟踪与演示 |
| `detection/scale.py`、`detection/reading.py`、`detection/scale_view.py` | 刻度线检测、液面估读和局部放大显示 |
| `detection/train.py` | 继续训练旋转框模型 |
| `detection/weights/`、`detection/model/` | 仪器权重、数字模板 `numbers.npz` 和 DINO 模型 |
| `runtime/`、`output/` | 本地依赖与运行结果 |
| `ocr/` | 字幕定位、中文识别模型、时间对齐和复核页 |
| `speech/` | 语音分段、识别、字幕与时间戳导出 |
| `alignment/`、`guidance/` | 匹配同期器材与刻线，选择意图和提示 |

刻度算法结合器材检测框和全画面长直边定位候选管轴，检查横向暗线的间距和长度。细线验证按相邻参考线间十等分的布局设计。远景、失焦、反光、斜视或遮挡可能导致漏检和误检。

默认检测使用 [YOLO11-OBB](https://docs.ultralytics.com/tasks/obb/)。对照模型使用 [Grounding DINO](https://arxiv.org/abs/2303.05499) 及其[预训练权重](https://huggingface.co/IDEA-Research/grounding-dino-tiny)。
