# 项目入口。先看 main 如何选择模块，再去对应模块找 run 或 main，最后跟进每帧或每段语音的处理函数。
"""化学实验引导的统一入口。"""
import sys


def main():
    # sys.argv[0] 是脚本路径。[1:2] 取一个参数并保留列表形式，没有参数时得到空列表。
    command = sys.argv[1:2]
    if not command or command in (["all"], ["--help"], ["-h"]):
        # 把导入放在分支内，只有选中该模式才加载相关依赖。传给下一级的参数要去掉已处理的子命令。
        from combined import main as run_combined

        run_combined(sys.argv[2:] if command == ["all"] else sys.argv[1:])
    elif command == ["detect"]:
        from detection.video import cli

        cli(sys.argv[2:])
    elif sys.argv[1:2] == ["actions"]:
        from actions.cli import main as run_actions

        run_actions(sys.argv[2:])
    elif sys.argv[1:2] == ["ocr"]:
        from ocr.cli import main as run_ocr

        run_ocr(sys.argv[2:])
    elif sys.argv[1:2] == ["live"]:
        from live import main as run_live

        run_live(sys.argv[2:])
    elif sys.argv[1:2] == ["speech"]:
        from speech.cli import main as run_speech

        run_speech(sys.argv[2:])
    elif sys.argv[1:2] == ["demo"]:
        from detection.detector import main as run_demo

        run_demo(sys.argv[2:])
    elif sys.argv[1:2] == ["train"]:
        from detection.train import main as train

        train(sys.argv[2:])
    else:
        from detection.video import cli

        cli()


if __name__ == "__main__":
    main()

