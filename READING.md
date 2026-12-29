# 从一帧视频读懂滴定指导程序

第一次读代码，建议先走一遍录像路径。打开 [run_pipeline.py](run_pipeline.py)，按 Ctrl+F 搜索 `run_combined`，再进入 [combined.py](combined.py) 的 `run`。在 VS Code 中按 F12 可以跳到函数定义，按 Alt+左方向键可以回到调用处。

## 一帧画面怎样变成提示

1. [Source.samples](combined_view.py) 根据视频时间取样。原片用于高清输出，宽 800 像素的副本供动作模型使用。这里可以理解为什么导出帧率、预览帧率和动作分类频率可以不同。
2. [CombinedDetector.analyze](combined_tracking.py) 在原图上检查器材和刻线。[DisplayTracks.update](combined_tracking.py) 维护显示框。短时跟踪能让框更连贯，评估漏检时还要看当帧的原始检测。
3. [ActionEngine.stream](actions/engine.py) 把一帧变成一个 sample。先看 [features.analyze](actions/features.py) 如何定位手，再看 [association.link](actions/association.py) 如何把手和瓶子配对，最后看 [MotionTracker.step](actions/motion.py) 如何计算瓶身移动。
4. [ActionEngine.classify](actions/engine.py) 读取一段连续样本。三路输入是手部姿态、光流和手物交互。[Scan.forward](actions/model.py) 从前向后更新记忆，[judge_window](actions/engine.py) 调用 [rules](actions/rules.py) 加入几何和运动条件。
5. [Session.see](live.py) 保存带时间戳的观测。[Navigation.observe](guidance/navigation.py) 将连续一致的帧合成动作事件。接着读 [TemporalBayes.infer](guidance/bayes.py)，最后回到 [Session.present](live.py) 看候选如何显示、过期和播报。

现场模式从 [live.py](live.py) 进入 [run_full](live_full.py)。先找 `Capture.publish`，再看 `track_actions`。现场需要处理采集快于推理的情况，输入不连续时会重新积累动作窗口。

## 跟着一个例子理解预测

假设有人端着锥形瓶向右移动。手和瓶同步移动能支持手持器材的判断，但单向移动还不足以证明摇瓶。打开 [rules.py](actions/rules.py) 的 `guard`，看哪些情况会返回待确认。再回到 [engine.py](actions/engine.py)，比较这些字段。

- `raw` 是模型给出的原始类别，`baseline` 加入了手物交互修正。
- `regular` 是常规规则的判断，`strict` 进一步核对了摇瓶证据。
- `reason` 和 `strict_reason` 解释判断依据。排查一次误判，先比较这两个字段。

当系统确认当前动作后，才有条件推测下一动作。以当前持稳为例，假设未来 12 秒发生变化的概率为 0.6，发生变化后转为摇瓶的条件概率为 0.75。那么摇瓶概率为 0.6 × 0.75 = 0.45，倾倒概率为 0.6 × 0.25 = 0.15，持续不变的概率为 0.4。三者相加等于 1。这里的数字仅用于演算。即使摇瓶排第一，领先幅度也只有 0.05，程序会暂缓预测。

在 [bayes.py](guidance/bayes.py) 中搜索 `prob_change`、`dist`、`margin` 和 `abstain`，依次对应变化概率、结果分布、前两名差值和暂缓原因。评估时把预测次数除以符合条件的事件数得到覆盖率。准确率需要用独立复核的后继动作核对。没有预测时，准确率无法计算。

## 按问题查文件

- **为什么滴定管漏检？** 从 [YOLO 旋转框](detection/instruments.py) 进入 [候选筛选](detection/detector.py)，再查 [轮廓与背景复核](detection/refinement.py) 和 [容器形状复核](detection/vessels.py)。
- **有刻线为什么没有读数？** [scale.py](detection/scale.py) 找刻线，[reading.py](detection/reading.py) 还要定位数字和弯月面。搜索 `read_scale` 查看各个提前返回的原因。
- **一句话怎样和动作对应？** [语音分段](speech/recognize.py) 和 [实时监听](speech/listen.py) 提供话语时间。[match.py](alignment/match.py) 按时间核对器材，[sequence.py](guidance/sequence.py) 再检查实验步骤。
- **画面文字怎样识别？** [regions.py](ocr/regions.py) 圈出候选区域，[reader.py](ocr/reader.py) 识别字符，[timeline.py](ocr/timeline.py) 合并重复文字。
- **为什么有预测却没有声音？** 看 [navigation.py](guidance/navigation.py) 的 `validation` 和 `reliability`。本版要求对应情境至少有 20 个有效独立场次，准确率的 Wilson 95% 置信下限至少为 80%，还要满足当前证据和播报开关等条件。[voice.py](guidance/voice.py) 负责实际发声和去重。
- **怎样修改参数？** 先读 [config.yaml](config.yaml) 旁边的说明，再读 [lab_config.py](lab_config.py) 的范围检查。代码中仍有局部算法常量，例如预测窗口在 [bayes.py](guidance/bayes.py) 的 `WINDOW`，与动作模型按帧计数的 `WINDOW` 含义不同。

## 读代码常用的 Python 写法

- `def` 定义函数，`return` 交回结果并结束本次调用。多个提前返回通常代表不同的判定分支。
- `self` 指当前对象，例如 `self.history` 是这次会话自己的历史记录。
- `row["seconds"]` 按键读取字典，`row.get("cut", False)` 在缺少该键时返回默认值。
- `deque(maxlen=...)` 是有容量上限的队列，加入新元素时会自动挤掉最旧的元素。
- `yield` 暂停函数并交出一个结果，下次迭代继续运行，适合长录像。
- `submit` 把工作交给后台线程，返回的任务对象可以用 `result()` 等待并取回结果。
- Windows 启动脚本中的 `%~dp0` 表示脚本所在文件夹，`%*` 把所有命令行参数传给 Python。

## 不开摄像头也能练习

在已配置依赖的项目目录中运行以下命令。先看 [test_bayes.py](test_bayes.py) 中的 `event`，再找 `test_timeout_and_censor`，对照正常超时与切镜两种情况。测试里的 `assert` 表达了程序应该满足的条件。

```powershell
D:\Anaconda\python.exe -B -X utf8 -m unittest -v test_bayes test_navigation
```

继续读 [动作测试](test_actions.py)、[现场对齐测试](test_live.py)、[文字测试](ocr/test_ocr.py) 和 [语音测试](speech/test_speech.py)。测试通过代表这些检查点符合预期，实际录像上的预测效果仍需另行验证。
