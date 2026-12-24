"""化学实验引导的统一入口。"""
import sys


def main():
    command = sys.argv[1:2]
    if not command or command in (["all"], ["--help"], ["-h"]):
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

