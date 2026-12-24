"""处理一条记录：读 → 逐通道组预处理 → 写临时文件，返回索引行。在子进程里运行。"""
import os
import re
import time
import traceback

import numpy as np

from . import __version__, loader, qc
from .channels import unit_ok
from .config import load_signals, profile_hash
from .preprocess import min_seconds, preprocess
from .readers import Rules, read_record
from .store import split_of

_SIG = None


def _init():
    global _SIG
    import mne
    mne.set_log_level("ERROR")
    _SIG = load_signals()


def _psd(x, fs):
    from scipy.signal import welch
    n = int(min(x.size, max(fs * 4, 256)))
    f, p = welch(x, fs=fs, nperseg=n)
    return f.astype(np.float32), p.astype(np.float64)                     # 单位写错的数据幅度可达 1e23，平方后单精度会溢出


def _preview(g, r, prof):
    """留一小段原始与处理后的波形和功率谱，供事后肉眼检查。取尺度居中的一个通道、记录中段。"""
    ok = np.flatnonzero(~r["flat"])
    if not ok.size:
        return None
    c = ok[np.argsort(r["scale"][ok])[ok.size // 2]]
    dur = g.n / g.fs
    seg = min((prof["window"] if isinstance(prof["window"], (int, float)) else 1.0) / 2, dur)
    t0 = (dur - seg) / 2
    psd_len = min(dur, max(120.0, 4 * seg))
    p0 = (dur - psd_len) / 2
    raw = g.get(np.array([c]), int(p0 * g.fs), int((p0 + psd_len) * g.fs))[0]
    raw = np.nan_to_num(raw)
    y = r["data"][c].astype(np.float64) * r["scale"][c] + r["center"][c]
    out = y[int(p0 * r["fs"]):int((p0 + psd_len) * r["fs"])]
    a, b = int((t0 - p0) * g.fs), int((t0 - p0 + seg) * g.fs)
    a2, b2 = int((t0 - p0) * r["fs"]), int((t0 - p0 + seg) * r["fs"])
    return dict(signal=g.signal, channel=g.names[c], unit=g.units[c], fs_native=g.fs, fs=r["fs"], t0=t0, peak=float(np.abs(r["data"][c].astype(np.float32)).max()),
                raw=raw[a:b].astype(np.float32), out=out[a2:b2].astype(np.float32), raw_psd=_psd(raw, g.fs), out_psd=_psd(out, r["fs"]))


def group_row(base, signal, prof, p, names, units, seconds, start=0.0, pos=None, status=None):
    """一个通道组的索引行。p 是 preprocess 的结果。"""
    C, T = p["data"].shape
    f, flat = p["flags"], p["flat"]
    return dict(base, start_s=float(start), signal=signal, profile_hash=profile_hash(prof), fs=p["fs"], fs_native=p["fs_native"], n_ch=C, n_samples=T,
                duration_s=seconds, n_win=f.shape[1], win_s=float(prof["qc"]["win"]), ch_names=list(names), units=list(units),
                unit_ok=all(u == units[0] for u in units) and unit_ok(units[0], float(np.median(p["scale"][~flat])) if (~flat).any() else 0.0),
                center=p["center"].tolist(), scale=p["scale"].tolist(), flat=flat.tolist(), line_rel=[round(float(v), 3) for v in p["line_rel"]],
                ch_pos=[list(map(float, q)) if q else [] for q in pos] if pos else None,
                ch_status=list(status) if status and any(status) else None,
                flagged=[float(v) for v in ((f & ~np.uint8(qc.STIM)) != 0).mean(1)] if f.shape[1] else [0.0] * C,
                peak=float(np.abs(p["data"].astype(np.float32)).max()), n_nonfinite=p["n_nonfinite"], n_overflow=p["n_overflow"], line_f0=p["line_f0"])


def record_row(base, subject, ent, hours, n_groups, source_file, info, skipped=(), unused=()):
    """一条记录的索引行。"""
    family = f"{base['dataset']}:{subject}"
    return dict(base, subject=subject, session=ent.get("ses", ""), task=ent.get("task", ""), run=ent.get("run", ""), split=split_of(family), family=family,
                hours=hours, n_groups=n_groups, source_file=source_file, coord=info.get("coord", ""), prefilter=str(info.get("prefilter", "")),
                truncated=bool(info.get("truncated", False)), discontinuous=bool(info.get("discontinuous", False)), joined=bool(info.get("joined", False)), trimmed=int(info.get("trimmed", 0)),
                meg_note=info.get("meg", ""), skipped=str(list(skipped)[:20]) if skipped else "", n_skipped=len(skipped), skipped_s=float(sum(s["seconds"] for s in skipped)),
                n_unused=len(unused), unused="; ".join(unused)[:4000], code_version=__version__)


def process(task):
    """task：root rec layout uid tmp rules subject_re preview；不规则来源另有 loader 和 item（见 loader.py）。返回 dict，出错时带 error，不抛异常。"""
    if _SIG is None:
        _init()
    t0 = time.time()
    rec = task["rec"]
    rid = re.sub(r"\.(edf|bdf|set|vhdr|fif|ds|con|sqd|hea|rec)$", "", rec, flags=re.I)
    from . import bids
    ent = bids.entities(rec) if task["layout"] == "bids" else {}
    if ent.get("sub"):
        subject = f"sub-{ent['sub']}"
    else:
        m = re.search(task.get("subject_re") or r"(?!)", rec)
        subject = m.group(1) if m else rid
    item = task.get("item")
    if item:                                                              # 不规则来源：记录名和受试者由读取脚本给出
        rid, subject = item["record"], item["subject"]
        ent = dict(ses=str(item.get("session", "")), task=str(item.get("task", "")), run=str(item.get("run", "")))
    base = dict(dataset=task["uid"], record=rid)
    try:
        rules = Rules(_SIG, **task["rules"])
        if item:
            path = os.path.join(task["root"], rec)
            r = loader.load(task["loader"]).read(path, item, path + ".d", rules)
            rec = f"{rec}!{item['member']}" if item.get("member") else rec
        else:
            r = read_record(task["root"], rec, rules, task["layout"])
        rows, skipped, previews, hours = [], [], [], 0.0
        with open(task["tmp"], "wb") as fh:
            for g in r.groups:
                prof = _SIG[g.signal]
                dur = g.n / g.fs
                if dur < min_seconds(prof):
                    skipped.append(dict(signal=g.signal, n_ch=len(g.names), seconds=round(dur, 2), why="too_short"))
                    continue
                p = preprocess(g.get, g.fs, prof, n_channels=len(g.names), n_samples=g.n)
                off = fh.tell()
                fh.write(p["data"].tobytes())
                foff = fh.tell()
                fh.write(p["flags"].tobytes())
                rows.append(dict(group_row(base, g.signal, prof, p, g.names, g.units, dur, g.start, g.pos, g.status), tmp_offset=off, tmp_flags=foff))
                hours = max(hours, dur / 3600)
                if task.get("preview"):
                    q = _preview(g, p, prof)
                    if q:
                        previews.append(q)
        record = record_row(base, subject, ent, hours, len(rows), rec, r.info, skipped, r.unused)
        events = [dict(base, onset_s=float(o), duration_s=float(d), label=str(l)[:200]) for o, d, l in r.events]
        why = "" if rows else ("too_short" if skipped else "no_signal")
        return dict(base, tmp=task["tmp"], groups=rows, meta=record, events=events, previews=previews, empty=why, seconds=time.time() - t0)
    except Exception as e:
        if os.path.exists(task["tmp"]):
            os.remove(task["tmp"])
        return dict(base, error=f"{type(e).__name__}: {str(e)[:300]}", trace=traceback.format_exc()[-1500:], seconds=time.time() - t0)
