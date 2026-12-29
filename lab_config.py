# config.yaml 是可调参数表。这里负责把文件内容变成可用点号访问的配置，并尽早发现拼写和取值错误。
"""从工程根目录读取参数。仅在程序启动时读取，整次识别使用同一份配置。"""
from pathlib import Path
from types import SimpleNamespace

import yaml


CONFIG_PATH = Path(__file__).with_name("config.yaml")
PROBABILITY = (float, 0, 1)
SIZE = (int, 128, 2048)
THREADS = (int, 1, 128)
INTERVAL = (int, 1, 600)

SCHEMA = {
    "detection": {
        "confidence": (float, 0.001, 1), "tube_candidate": (float, 0.001, 1),
        "iou": PROBABILITY, "image_size": SIZE,
        "video_fps": (float, 0.001, 1000), "live_fps": (float, 1.5, 15),
    },
    "burette": {
        "review_size": SIZE, "zoom_size": SIZE,
        "review_confidence": (float, 0.001, 1), "scan_interval": INTERVAL,
    },
    "tracking": {
        "match_threshold": PROBABILITY, "buffer_frames": (int, 0, 600),
        "tube_gap": (int, 0, 120), "object_gap": (int, 0, 120),
        "smoothing": (float, 0, 0.95),
    },
    "hands": dict.fromkeys(("detection", "presence", "tracking", "grip"), PROBABILITY),
    "actions": {
        "fps": (int, 1, 120), "window_frames": (int, 12, 600),
        "live_stride": INTERVAL, "local_interval": INTERVAL,
        "image_size": SIZE, "local_size": SIZE, "candidate": (float, 0.001, 1),
    },
    "speech": {
        "hotword_score": (float, 0, 100), "live_silence": (float, 0.01, 9),
        "offline_silence": (float, 0.01, 12), "partial_interval": (float, 0.05, 9),
    },
    "ocr": {"confidence": PROBABILITY},
    "performance": {
        "vision_threads": THREADS, "detection_threads": THREADS,
        "speech_threads": THREADS, "listening_threads": THREADS,
        "preview_buffer": (int, 1, 120), "preview_start": (int, 1, 120),
        "live_refresh_ms": (int, 1, 1000),
    },
}


class ConfigLoader(yaml.SafeLoader):
    # 普通字典会让后出现的同名键覆盖旧值。在读取 YAML 时检查重复键，便于定位配置错误。
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"第 {node.start_mark.line + 1} 行开始的配置中有重复键")
        return mapping


# 把实际键集合和预期集合比较。新增参数时要同步修改配置文件和本模块的校验规则。
def check_keys(values, expected, prefix=""):
    if not isinstance(values, dict):
        raise ValueError(f"{prefix or '配置文件'} 应为键值表，请检查缩进")
    for key in values:
        if key not in expected:
            raise ValueError(f"未知参数 {prefix}{key}")
    for key in expected:
        if key not in values:
            raise ValueError(f"缺少参数 {prefix}{key}")


# 从磁盘读入并验证配置。其他模块导入 config 后直接读属性，改文件后需要重启进程。
def load_config(path=CONFIG_PATH):
    values = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=ConfigLoader)
    check_keys(values, SCHEMA)
    for group, fields in SCHEMA.items():
        section = values[group]
        check_keys(section, fields, group + ".")
        for key, (kind, low, high) in fields.items():
            value = section[key]
            name = f"{group}.{key}"
            if type(value) not in (int, float) or (kind is int and type(value) is not int):
                expected = "整数" if kind is int else "数值"
                raise ValueError(f"{name} 需要填写{expected}")
            if not low <= value <= high:
                raise ValueError(f"{name} 允许范围为 {low} 至 {high}")
            if fields[key] == SIZE and value % 32:
                raise ValueError(f"{name} 必须是 32 的倍数")
        values[group] = SimpleNamespace(**section)
    config = SimpleNamespace(**values)
    if config.performance.preview_start > config.performance.preview_buffer:
        raise ValueError("performance.preview_start 不能超过 performance.preview_buffer")
    if config.burette.zoom_size <= config.burette.review_size:
        raise ValueError("burette.zoom_size 必须大于 burette.review_size")
    return config


try:
    config = load_config()
except (OSError, ValueError, yaml.YAMLError) as error:
    raise SystemExit(f"请检查 {CONFIG_PATH}，{error}") from None
