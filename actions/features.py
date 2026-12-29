# 把彩色画面转换为手部姿态和整幅画面的运动信息。上一帧的状态由 last 传入，新状态随返回值交给下一帧。
"""手机或教学视频缩放到 800 像素宽后提取掌心、关节与光流。"""
from lab_config import config

import cv2
import numpy as np

import mediapipe as mp


# 创建 MediaPipe 手部关键点检测器。视频模式利用连续帧的信息，同一段视频需要递增的时间戳。
def detector(model_file):
    vis = mp.tasks.vision
    return vis.HandLandmarker.create_from_options(
        vis.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_file.read_bytes()),
            running_mode=vis.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=config.hands.detection,
            min_hand_presence_confidence=config.hands.presence,
            min_tracking_confidence=config.hands.tracking,
        )
    )


# 手的位置、手自身的形状以及与上一帧的位移分别反映手在哪里、怎样握持、向哪里运动。
def analyze(f, det, j, last):
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    res = det.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(j * 1000 / config.actions.fps)
    )
    hands = np.zeros((2, 21, 2), np.float32)
    for i, hand in enumerate(res.hand_landmarks):
        hands[i] = [(p.x, p.y * f.shape[0] / 800) for p in hand]
    h = hands[hands[:, 0, 0].argsort()]
    old, prev, u = last
    # For each hand use pose, scale and nearest palm-centre displacement. Missing hands are zero.
    rows = []
    centers = []
    for p in h:
        if not p.any():
            continue
        c = p[[0, 5, 9, 13, 17]].mean(0)
        centers.append(c)
        size = max(np.linalg.norm(p[0] - p[9]), np.linalg.norm(p[5] - p[17]), 0.01)
        delta = min((c - q for q in old), key=np.linalg.norm, default=np.zeros(2))
        if np.linalg.norm(delta) > max(0.09, size):
            delta = np.zeros(2)
        rows.append(
            np.r_[
                c,
                size,
                delta,
                np.abs(delta),
                np.linalg.norm(delta),
                ((p - p[0]) / size).ravel(),
                np.linalg.norm(p[[4, 8, 12, 16, 20]] - p[0], axis=1) / size,
            ]
        )
    r = np.array(rows or [np.zeros(55)])
    pose = np.r_[len(rows), r.mean(0), r.max(0)]
    # Ignore the upper and lower bands containing teaching captions.
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (256, 144), interpolation=cv2.INTER_AREA)[
        19:118, 10:246
    ]
    if prev is None:
        prev = g
    # 稠密光流为每个像素估计横向和纵向位移。相机移动也会产生光流，所以判断动作还要看手和瓶。
    flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    # 每个像素的运动幅度等于横向位移平方与纵向位移平方之和的平方根。
    mag = np.linalg.norm(flow, axis=-1)
    roi = mag >= max(np.percentile(mag, 96), 0.18)
    v = flow[roi].mean(0) if roi.any() else np.zeros(2)
    diff = cv2.absdiff(g, prev)
    motion = np.r_[
        np.percentile(mag, [75, 90, 97, 99, 99.8]),
        (mag > 0.4).mean(),
        (mag > 2).mean(),
        v,
        np.abs(v),
        np.abs(v - u),
        np.maximum(0, -v * u),
        np.abs(flow).mean((0, 1)),
        diff.mean(),
        (diff > 12).mean(),
    ]
    return hands, pose, motion, (centers, g, v)
