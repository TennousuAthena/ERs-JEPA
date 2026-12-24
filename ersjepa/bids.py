"""BIDS 命名解析与侧车文件查找（只读需要的几种，不要求数据集严格合规）。"""
import csv
import json
import os
import re

SUFFIX = ("eeg", "ieeg", "meg", "emg", "physio", "egg", "ecg")
EXT = (".edf", ".bdf", ".set", ".vhdr", ".fif", ".ds", ".con", ".sqd")
_REC = re.compile(r"_(%s)(%s)$" % ("|".join(SUFFIX), "|".join(re.escape(e) for e in EXT)), re.I)
SKIP_DIR = re.compile(r"(^|/)(derivatives|stimuli|stimulus|code|anat|func|dwi|fmap|perf|pet|micr|zarr|\.git|\.nemar|\.datalad)(/|$)", re.I)


def entities(path):
    base = os.path.basename(path.rstrip("/"))
    return dict(re.findall(r"(?:^|_)([a-zA-Z]+)-([a-zA-Z0-9+]+)", base))


def record_of(path):
    """文件属于哪条记录：返回记录主文件的相对路径，不是记录则 None。CTF 的 .ds 是目录。"""
    m = re.search(r"^(.*?\.ds)(/|$)", path)
    if m:
        return m.group(1) if _REC.search(m.group(1)) else None
    return path if _REC.search(path) else None


def is_record(path):
    e = entities(path)
    if record_of(path) != path or e.get("sub", "").lower() in ("emptyroom", "") or "noise" in e.get("task", "").lower() or e.get("acq", "") in ("crosstalk", "calibration"):
        return False
    return e.get("split", "1").lstrip("0") in ("1", "")          # 分卷 FIF 只从第一卷读起，MNE 会接着读后面的


def sidecar(root, rec, suffix):
    """按 BIDS 继承规则找侧车：先同目录再逐级向上，文件的每个实体都必须与记录一致。"""
    ent = entities(rec)
    d = os.path.dirname(rec)
    while True:
        full = os.path.join(root, d)
        best = None
        if os.path.isdir(full):
            for f in os.listdir(full):
                if f.endswith(suffix) and not f.startswith("."):
                    e = entities(f)
                    if all(ent.get(k) == v for k, v in e.items()) and (best is None or len(e) > best[0]):
                        best = (len(e), f)
        if best:
            return os.path.join(full, best[1])
        if not d:
            return None
        d = os.path.dirname(d)


def read_tsv(path):
    if not path:
        return []
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        return [{(k or "").strip(): (v or "").strip() if isinstance(v, str) else "" for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def read_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return {}


def fnum(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def channels(root, rec):
    return read_tsv(sidecar(root, rec, "_channels.tsv"))


def events(root, rec):
    out = []
    for r in read_tsv(sidecar(root, rec, "_events.tsv")):
        on = fnum(r.get("onset"))
        if on is None:
            continue
        label = next((r[k] for k in ("trial_type", "value", "event", "stim_type") if r.get(k) and r[k].lower() != "n/a"), "")
        out.append((on, fnum(r.get("duration")) or 0.0, label))
    return out


def electrodes(root, rec):
    """{电极名: [x, y, z]} 与坐标系说明。"""
    pos = {}
    for r in read_tsv(sidecar(root, rec, "_electrodes.tsv")):
        xyz = [fnum(r.get(k)) for k in ("x", "y", "z")]
        if r.get("name") and all(v is not None for v in xyz):
            pos[r["name"]] = xyz
    cs = read_json(sidecar(root, rec, "_coordsystem.json"))
    name = next((v for k, v in cs.items() if k.endswith("CoordinateSystem")), "")
    unit = next((v for k, v in cs.items() if k.endswith("CoordinateUnits")), "")
    return pos, f"{name}|{unit}" if pos else ""
