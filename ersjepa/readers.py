"""各格式 → 统一的记录对象：若干通道组（同一信号类型、同一采样率）+ 事件。

每个通道组带一个 get(idx, start, stop) 函数，按需从文件里读一部分通道，处理大文件时内存不会爆。
"""
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import bids
from .channels import MNE_TYPE, correct, from_bids, from_name, norm, unit_factor
from .edf import EDF


@dataclass
class Group:
    signal: str                      # 信号类型，configs/signals.yaml 的键
    fs: float
    n: int
    names: list
    units: list
    get: object
    pos: list = None                 # 每个通道的位置（没有则 None）
    status: list = None              # BIDS 里标的 good / bad


@dataclass
class Record:
    groups: list
    events: list = field(default_factory=list)      # (起始秒, 时长秒, 标签)
    info: dict = field(default_factory=dict)


class Rules:
    """一个数据集的通道归类规则：先看逐通道的例外，再看 BIDS 类型，最后按名字猜。

    signal_map  {归类结果: 改成的信号类型}，如针极肌电 {"semg": "needle_emg"}、脊髓诱发 {"eeg": "sep"}
    name_map    [(正则, 信号类型或 None)]，优先级最高
    """

    def __init__(self, signals, signal_map=None, name_map=None):
        self.signals = signals
        self.signal_map = signal_map or {}
        self.name_map = [(re.compile(k, re.I), v) for k, v in (name_map or [])]

    def __call__(self, name, bids_type=None, mne_type=None, fs=None):
        for rx, sig in self.name_map:
            if rx.search(name):
                return self._ok(sig, fs)
        sig = from_bids(bids_type) if bids_type else (MNE_TYPE.get(mne_type) if mne_type else from_name(name))
        sig = correct(name, sig)
        return self._ok(self.signal_map.get(sig, sig), fs)

    def _ok(self, sig, fs):
        if sig is None or sig not in self.signals:
            return None
        return sig if fs is None or fs >= self.signals[sig]["min_fs"] * 0.999 else None


def _bids_types(rows, labels):
    """channels.tsv 与文件通道对应：先按原名，再按去掉前后缀的名字；都对不上而数目一致时按顺序。"""
    by = {r.get("name", ""): r for r in rows}
    alt = {norm(k): r for k, r in by.items()}
    out = [by.get(l) or alt.get(norm(l)) or {} for l in labels]
    if rows and sum(bool(m) for m in out) < 0.5 * len(labels) and len(rows) == len(labels):
        return list(rows)
    return out


def read_edf(path, rules, rows=(), pos=None):
    f = EDF(path)
    keep = [i for i in range(len(f.labels)) if not f.is_annot[i] and f.nsamp[i] > 0]
    meta = _bids_types(rows, [f.labels[i] for i in keep]) if rows else [{} for _ in keep]
    by = {}
    for i, m in zip(keep, meta):
        fs = f.fs(i)
        sig = rules(f.labels[i], m.get("type") if rows else None, fs=fs)
        if sig:
            by.setdefault((sig, fs), []).append((i, m))
    groups, pads = [], {}
    for (sig, fs), items in sorted(by.items()):
        target = rules.signals[sig]["unit"]
        ch = [i for i, _ in items]
        fac = [unit_factor(f.units[i] or m.get("units"), target) for i, m in items]
        get = lambda idx, a=0, b=None, ch=ch, fac=fac: np.stack([f.physical(ch[k], a, b) * fac[k][0] for k in idx])
        names = [m.get("name") or f.labels[i] for i, m in items]
        pad = pads.setdefault(fs, f.tail_padding([i for i in keep if f.fs(i) == fs]))
        groups.append(Group(sig, fs, f.length(ch[0]) - pad, names, [u for _, u in fac], get,
                            [(pos or {}).get(n) for n in names] if pos else None, [m.get("status", "") for _, m in items]))
    info = dict(truncated=bool(f.truncated), discontinuous=bool(f.discontinuous), prefilter="", trimmed=max(pads.values(), default=0))
    return Record(groups, f.annotations() if f.is_annot.any() and not rows else [], info)


def _mne_raw(path):
    import mne
    ext = os.path.splitext(path.rstrip("/"))[1].lower()
    kw = dict(preload=False, verbose="ERROR")
    if ext == ".vhdr":
        return mne.io.read_raw_brainvision(path, **kw)
    if ext == ".fif":
        return mne.io.read_raw_fif(path, allow_maxshield="yes", **kw)
    if ext == ".ds":
        return mne.io.read_raw_ctf(path, system_clock="ignore", **kw)
    if ext in (".con", ".sqd"):
        return mne.io.read_raw_kit(path, **kw)
    if ext == ".set":
        try:
            return mne.io.read_raw_eeglab(path, **kw)
        except (TypeError, ValueError) as e:
            if "epoch" not in str(e).lower() and "trials" not in str(e).lower():
                raise
            ep = mne.read_epochs_eeglab(path, verbose="ERROR")          # 已切段的数据：首尾相接，段边界写进事件
            x = ep.get_data(copy=False)
            raw = mne.io.RawArray(np.concatenate(list(x), axis=1), ep.info, verbose="ERROR")
            raw._joined = x.shape[2]
            return raw
    raise ValueError(f"不支持的格式 {ext}")


def _meg_prepare(raw):
    """脑磁特有的两步，与 Meta 一致：CTF 用三阶梯度补偿；Elekta MaxShield 录音先做 SSS。"""
    import mne
    note = ""
    if any(c["kind"] == mne.io.constants.FIFF.FIFFV_REF_MEG_CH for c in raw.info["chs"]) and raw.info["comps"]:
        if raw.compensation_grade != 3:
            raw.load_data(verbose="ERROR")
            raw.apply_gradient_compensation(3, verbose="ERROR")
        note = "ctf_grade3"
    if raw.info.get("maxshield"):
        raw.load_data(verbose="ERROR")
        noisy, flat = mne.preprocessing.find_bad_channels_maxwell(raw, verbose="ERROR")
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(noisy) | set(flat))
        raw = mne.preprocessing.maxwell_filter(raw, verbose="ERROR")
        note = "sss"
    return raw, note


def read_mne(path, rules, rows=(), pos=None):
    raw = _mne_raw(path)
    types = raw.get_channel_types()
    note = ""
    if any(t in ("mag", "grad", "ref_meg") for t in types):
        raw, note = _meg_prepare(raw)
        types = raw.get_channel_types()
    fs, T = float(raw.info["sfreq"]), int(raw.n_times)
    meta = _bids_types(rows, raw.ch_names) if rows else [{} for _ in raw.ch_names]
    by = {}
    for i, (n, t, m) in enumerate(zip(raw.ch_names, types, meta)):
        if t == "stim":
            continue
        meg = t in ("mag", "grad", "ref_meg")
        bt = None if meg or not from_bids(m.get("type")) and (m.get("type") or "").upper() in ("", "N/A") else m.get("type")
        sig = rules(n, bt, None if bt else t, fs)
        if sig:
            by.setdefault(sig, []).append((i, m))
    si = {"uV": 1e6, "fT": 1e15, "fT/cm": 1e13, "uS": 1e6}
    groups = []
    for sig, items in sorted(by.items()):
        ch = np.array([i for i, _ in items])
        target = rules.signals[sig]["unit"]
        k = si.get(target, 1.0) if types[ch[0]] not in ("misc", "bio") else 1.0
        get = lambda idx, a=0, b=None, ch=ch, k=k: raw.get_data(picks=ch[idx], start=a, stop=b, verbose="ERROR") * k
        names = [raw.ch_names[i] for i in ch]
        if sig.startswith("meg"):
            p = [np.round(raw.info["chs"][i]["loc"][:12], 5).tolist() for i in ch]
        else:
            p = [(pos or {}).get(n) for n in names] if pos else None
        bads = set(raw.info["bads"])
        groups.append(Group(sig, fs, T, names, [target] * len(ch), get, p, ["bad" if n in bads else m.get("status", "") for n, (_, m) in zip(names, items)]))
    info = dict(prefilter=f"{raw.info['highpass']:g}-{raw.info['lowpass']:g}", meg=note)
    ev = []
    if hasattr(raw, "_joined"):
        ev = [(k * raw._joined / fs, raw._joined / fs, "epoch_start") for k in range(T // raw._joined)]
        info["joined"] = True
    elif not rows:
        ev = [(float(o - raw.first_time), float(d), str(s)) for o, d, s in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)]
    return Record(groups, ev, info)


def read_wfdb(base, rules):
    import wfdb
    h = wfdb.rdheader(base)
    names = list(h.sig_name or [])
    if not names and getattr(h, "seg_name", None):                       # 多段记录：通道信息在各段里
        h = wfdb.rdheader(base, rd_segments=True)
        names = list(h.get_sig_name() if hasattr(h, "get_sig_name") else [])
    names = [n or f"ch{i}" for i, n in enumerate(names)] or [f"ch{i}" for i in range(h.n_sig or 0)]
    units = list(h.units or [""] * len(names))
    spf = list(getattr(h, "samps_per_frame", None) or [1] * len(names))
    by = {}
    for i, n in enumerate(names):
        fs = float(h.fs) * spf[i]
        sig = rules(n, fs=fs)
        if sig:
            by.setdefault((sig, fs, spf[i]), []).append(i)
    groups = []
    for (sig, fs, k), ch in sorted(by.items()):
        target = rules.signals[sig]["unit"]
        fac = [unit_factor(units[i], target) for i in ch]

        def get(idx, a=0, b=None, ch=ch, fac=fac, k=k):
            sel = [ch[j] for j in idx]
            b = h.sig_len * k if b is None else min(b, h.sig_len * k)
            fa, fb = a // k, -(-b // k)
            r = wfdb.rdrecord(base, channels=sel, sampfrom=fa, sampto=fb, smooth_frames=(k == 1))
            x = r.p_signal.T if k == 1 else np.stack(r.e_p_signal)
            return x[:, a - fa * k:b - fa * k] * np.array([fac[j][0] for j in idx])[:, None]

        groups.append(Group(sig, fs, int(h.sig_len * k), [names[i] for i in ch], [u for _, u in fac], get))
    ev = []
    for ext in ("atr", "apn", "st", "evt"):
        if os.path.exists(f"{base}.{ext}"):
            try:
                a = wfdb.rdann(base, ext)
                ev += [(float(s) / float(h.fs), 0.0, (x or y).strip("\x00 ")) for s, y, x in zip(a.sample, a.symbol, a.aux_note)]
            except Exception:                                            # 标注格式各异，读不了不影响波形
                pass
    return Record(groups, ev, dict(comments=" | ".join(h.comments or [])[:500]))


def read_record(root, rec, rules, layout):
    """root 为本地数据集目录，rec 为记录主文件的相对路径。"""
    path = os.path.join(root, rec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if layout == "wfdb":
            return read_wfdb(re.sub(r"\.hea$", "", path), rules)
        rows, pos, cs, ev = [], None, "", []
        if layout == "bids":
            rows, ev = bids.channels(root, rec), bids.events(root, rec)
            pos, cs = bids.electrodes(root, rec)
        ext = os.path.splitext(path.rstrip("/"))[1].lower()
        r = read_edf(path, rules, rows, pos) if ext in (".edf", ".bdf", ".rec") else read_mne(path, rules, rows, pos)
        r.events = ev or r.events
        r.info["coord"] = cs
        return r
