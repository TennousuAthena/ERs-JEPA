"""把一个数据集的文件清单分成：公共文件、每条记录自己的文件、按受试者凑成的批次。"""
import json
import os
import re
from collections import defaultdict

from . import bids

DATA_EXT = {"wfdb": (".hea",), "edf": (".edf", ".bdf", ".rec"), "mne": (".vhdr", ".set", ".fif", ".edf", ".bdf", ".con", ".sqd")}      # mne：散放在文件夹里、不按 BIDS 命名的


def load_datasets(path):
    """数据集表（csv）：uid, platform, ref, layout, loader, order, signal_map, name_map, include, exclude, record_re, subject_re, note。"""
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = []
    for r in df.to_dict("records"):
        r = {k.strip(): v.strip() for k, v in r.items()}
        r["order"] = float(r.get("order") or 1e9)
        r["rules"] = dict(signal_map=json.loads(r.get("signal_map") or "{}"), name_map=json.loads(r.get("name_map") or "[]"))
        out.append(r)
    return sorted(out, key=lambda r: r["order"])


def select(files, ds):
    """去掉衍生结果、刺激材料、影像等与波形无关的目录；include 可把误伤的加回来。返回 (保留, 跳过的字节数按顶层目录)。"""
    inc = re.compile(ds["include"], re.I) if ds.get("include") else None
    exc = re.compile(ds["exclude"], re.I) if ds.get("exclude") else None
    keep, skipped = [], defaultdict(int)
    for f in files:
        p = f["path"]
        drop = exc and exc.search(p)
        if not drop and ds["layout"] == "bids":
            drop = bids.SKIP_DIR.search(p) or p.startswith("sourcedata/")
        if drop and not (inc and inc.search(p)):
            skipped[p.split("/")[0] if "/" in p else "(根目录)"] += max(f["size"], 0)
        else:
            keep.append(f)
    return keep, dict(skipped)


def _key(path):
    e = bids.entities(path)
    return os.path.dirname(path), tuple(sorted((k, v) for k, v in e.items() if k != "split"))


def units(files, ds):
    """返回 (公共文件, [dict(subject, rec, files, bytes)])。"""
    layout = ds["layout"]
    common, own = [], defaultdict(list)
    if layout == "bids":
        recs = {}
        for f in files:
            r = bids.record_of(f["path"])
            if r and f["path"].startswith("sub-") and bids.is_record(r):
                recs.setdefault(_key(r), r)
        by_sub = defaultdict(list)
        for f in files:
            if not f["path"].startswith("sub-"):
                common.append(f)
                continue
            r = recs.get(_key(bids.record_of(f["path"]) or f["path"]))
            (own[r] if r else by_sub[f["path"].split("/")[0]]).append(f)
        out = []
        for r in sorted(own):
            s = r.split("/")[0]
            out.append(dict(subject=s, rec=r, files=own[r], bytes=sum(max(f["size"], 0) for f in own[r])))
        seen = set()
        for u in out:                                                     # 受试者级的侧车跟着该受试者的第一条记录走
            if u["subject"] not in seen:
                seen.add(u["subject"])
                u["files"] = u["files"] + by_sub.pop(u["subject"], [])
        common += [f for v in by_sub.values() for f in v if f["size"] < 2 ** 20]
        return common, out
    ext = DATA_EXT.get(layout)                                            # custom：由 record_re 决定哪些文件里有波形
    stems = {}
    paths = {f["path"] for f in files}
    for f in files:
        p = f["path"]
        stem, e = os.path.splitext(p)
        if ext is None or e.lower() in ext:
            if layout == "wfdb" and not any(stem + x in paths for x in (".dat", ".mat", ".d", ".DAT")):
                continue                                                  # 多段记录的总头文件等，没有自己的波形
            stems[stem] = p
    if ds.get("record_re"):
        keep = re.compile(ds["record_re"], re.I)
        stems = {k: v for k, v in stems.items() if keep.search(v)}
    for f in files:                                                       # 同目录、名字以记录名开头的文件（标注等）跟着那条记录走
        d, name = os.path.split(f["path"])
        while name and os.path.join(d, name) not in stems:
            name = re.sub(r"[-_.]?[^-_.]*$", "", name)
        (own[os.path.join(d, name)] if name else common).append(f)
    rx = re.compile(ds["subject_re"]) if ds.get("subject_re") else None
    out = []
    for stem in sorted(own):
        m = rx.search(stems[stem]) if rx else None
        out.append(dict(subject=m.group(1) if m else stem, rec=stems[stem], files=own[stem], bytes=sum(max(f["size"], 0) for f in own[stem])))
    out.sort(key=lambda u: (u["subject"], u["rec"]))
    return common, out


def batches(us, target_bytes, max_records=3000):
    """按受试者顺序凑批；一个受试者太大时允许拆到多批（侧车在第一批里已经落到本地，整个数据集期间都保留）。"""
    out, cur, size = [], [], 0
    for u in us:
        if cur and (size + u["bytes"] > target_bytes or len(cur) >= max_records):
            out.append(cur)
            cur, size = [], 0
        cur.append(u)
        size += u["bytes"]
    if cur:
        out.append(cur)
    return out
