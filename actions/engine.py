"""从连续 BGR 画面生成动作证据。每次调用 stream 都会重建独立的跟踪状态。"""
from lab_config import config

from collections import deque
import sys

from . import PACKAGE, WEIGHTS, WINDOW, NAMES
from detection.detector import analyze_candidates, create_detector, options
import cv2
import numpy as np
import torch

sys.path.insert(0, str(PACKAGE / "vendor"))
from . import association, features, rules
from .model import Classifier
from .motion import MotionTracker


def build_classifier(path):
    # Three feature streams, in the training order: pose, optical flow and interaction.
    net = Classifier([torch.zeros((1, WINDOW, d)) for d in (111, 19, 30)])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def judge_window(samples, raw):
    """Apply identical geometry and motion rules to a complete, causal two-second window."""
    trajectory = [x["track"] for x in samples]
    metrics = rules.summarize(trajectory, samples)
    obj = np.stack([x["interaction"] for x in samples])
    flow = np.stack([x["flow"] for x in samples])
    baseline = rules.correct(obj, flow, raw)
    final, reason = rules.decide(baseline, metrics)
    strict, explanation = rules.guard(dict(metrics, final=final, why=reason), trajectory)
    return dict(
        raw=NAMES[raw],
        baseline=NAMES[baseline],
        regular=NAMES[final],
        strict=NAMES[strict],
        reason=reason,
        strict_reason=explanation,
        **metrics,
    )


class ActionEngine:
    def __init__(self, *, instruments=False):
        torch.set_num_threads(config.performance.vision_threads)
        cv2.setNumThreads(1)
        # Average both sets of trained weights. No selection based on input file or expected label.
        self.nets = [
            build_classifier(WEIGHTS / f"cross_{fold}_{seed}.pt")
            for fold in (0, 1)
            for seed in (42, 43, 44)
        ]

        def yolo(size, refine=False):
            flags = ["--backend", "yolo", "--threshold", str(config.actions.candidate), "--imgsz", str(size)]
            if not refine:
                flags.append("--no-refine")
            return create_detector(options(flags), tracking=refine)

        self.instruments = instruments
        self.full = yolo(config.actions.image_size, refine=instruments)
        self.small = yolo(config.actions.local_size)

    @torch.inference_mode()
    def classify(self, samples):
        x = [
            torch.as_tensor(np.stack([s[k] for s in samples])[None], dtype=torch.float32)
            for k in ("pose", "flow", "interaction")
        ]
        scores = torch.stack([net(x).softmax(-1) for net in self.nets]).mean(0)[0]
        result = judge_window(samples, int(scores.argmax()))
        result["model_scores"] = dict(zip(NAMES[:3], scores.tolist(), strict=True))
        return result

    def stream(self, frames, *, predict_pool=None, classify_every=1):
        state = {"prior": {}, "serial": 0}
        history = deque(maxlen=WINDOW)
        motion = MotionTracker()
        last = ([], None, np.zeros(2))
        with features.detector(WEIGHTS / "hand_landmarker.task") as hands:
            for j, (seconds, frame) in enumerate(frames):
                if frame.shape[1] != 800:
                    raise ValueError("动作模型需要宽 800 像素的输入")
                job = predict_pool.submit(self.full.predict, frame) if predict_pool else None
                h, pose, flow, last = features.analyze(frame, hands, j, last)
                local = association.local_search(self.small, frame, h * 800) if j % config.actions.local_interval == 0 else []
                boxes = job.result() if job is not None else self.full.predict(frame)
                links, _, interaction = association.link(h * 800, boxes, local, state, j)
                sample = dict(
                    hands=h,
                    pose=pose,
                    flow=flow,
                    interaction=interaction,
                    links=links,
                    boxes=[b for b in boxes if b["score"] >= 0.5],
                )
                sample["track"] = motion.step(frame, sample)
                history.append(sample)
                if len(history) < WINDOW:
                    result = dict(
                        raw="观察中",
                        model_scores=None,
                        baseline="观察中",
                        regular="观察中",
                        strict="观察中",
                        reason=f"收集画面 {len(history)}/{WINDOW}",
                        strict_reason="等待完整窗口",
                    )
                elif (j + 1 - WINDOW) % classify_every == 0:
                    result = self.classify(list(history))
                else:
                    result = None
                if self.instruments:
                    tubes = {"burette", "graduated cylinder", "pipette"}
                    candidates = [b.copy() for b in boxes if b["score"] >=
                                  (config.detection.tube_candidate if b["label"] in tubes else config.detection.confidence)]
                    sample["instruments"], sample["scales"] = analyze_candidates(
                        self.full, frame, candidates, config.detection.confidence
                    )
                yield seconds, frame, sample, result
