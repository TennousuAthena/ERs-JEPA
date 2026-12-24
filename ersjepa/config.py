"""读取信号参数表。"""
import hashlib
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIGNALS = os.path.join(ROOT, "configs", "signals.yaml")


def load_signals(path=None):
    with open(path or SIGNALS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def profile_hash(prof):
    """参数指纹：参数改过的数据和没改过的能区分开。min_s 只决定收不收短记录，不影响处理结果，不计入。"""
    prof = {k: v for k, v in prof.items() if k != "min_s"}
    return hashlib.sha1(json.dumps(prof, sort_keys=True, default=str).encode()).hexdigest()[:10]
