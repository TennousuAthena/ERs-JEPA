"""质量报告：每个数据集一张前后对比图和一份汇总数字。"""
import json
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import qc


def figure(previews, title, path, per_signal=4):
    """每行一段真实波形：灰 = 原始（减中位数），红 = 处理后；右侧为功率谱。"""
    df = pd.DataFrame(previews)
    pick = [g.iloc[np.unique(np.linspace(0, len(g) - 1, per_signal).astype(int))] for _, g in df.groupby("signal", sort=True)]
    df = pd.concat(pick)
    n = len(df)
    fig, ax = plt.subplots(n, 2, figsize=(14, 1.9 * n + 0.6), gridspec_kw=dict(width_ratios=[2.7, 1]), squeeze=False)
    for k, r in enumerate(df.itertuples()):
        raw, out = np.asarray(r.raw, float), np.asarray(r.out, float)
        t = r.t0 + np.arange(raw.size) / r.fs_native
        t2 = r.t0 + np.arange(out.size) / r.fs
        m = np.median(raw) if raw.size else 0
        ax[k, 0].plot(t, raw - m, color="0.6", lw=0.9)
        ax[k, 0].plot(t2, out - (np.median(out) if out.size else 0), color="tab:red", lw=0.7)
        ax[k, 0].set_title(f"{r.signal}  {str(r.record)[-60:]}  [{r.channel}]  {r.fs_native:g}->{r.fs:g} Hz  peak {r.peak:.0f} IQR", fontsize=8, loc="left")
        ax[k, 0].set_ylabel(r.unit, fontsize=7)
        ax[k, 0].tick_params(labelsize=7)
        for (f, p), c in ((r.raw_psd, "0.6"), (r.out_psd, "tab:red")):
            f, p = np.asarray(f, float), np.asarray(p, float)
            ax[k, 1].semilogy(f[1:], np.maximum(p[1:], 1e-30), color=c, lw=0.8)
        ax[k, 1].set_xlim(0, min(r.fs_native, r.fs) / 2)
        lo = np.asarray(r.raw_psd[1], float)[1:]
        lo = lo[lo > 0]
        if lo.size:
            ax[k, 1].set_ylim(np.percentile(lo, 1) * 1e-3, lo.max() * 5)
        ax[k, 1].tick_params(labelsize=7)
    ax[-1, 0].set_xlabel("s", fontsize=8)
    ax[-1, 1].set_xlabel("Hz", fontsize=8)
    fig.suptitle(f"{title}   grey = raw, red = processed", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985 if n > 3 else 0.95))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def unused_channels(records, top=25):
    """没有处理的通道按名字归并计数（数字换成 #），排在前面的就是要核对有没有漏认的。"""
    c = Counter()
    for v in records["unused"].fillna(""):
        for x in filter(None, v.split("; ")):
            name, _, rest = x.partition("|")
            c[re.sub(r"\d+", "#", name) + "|" + rest] += 1
    return dict(c.most_common(top))


def summary(groups, records, errors):
    """一个数据集的汇总数字。"""
    s = dict(records=int(len(records)), subjects=int(records["subject"].nunique()) if len(records) else 0, failed=len(errors), signals={})
    if len(records):
        s["hours"] = round(float(records["hours"].sum()), 2)
        s["empty"] = int((records["n_groups"] == 0).sum())
        if "unused" in records:
            used = int(groups["n_ch"].sum()) if len(groups) else 0
            s["unused_channels_pct"] = round(100 * float(records["n_unused"].sum()) / max(used + float(records["n_unused"].sum()), 1), 1)
            s["unused_channels"] = unused_channels(records)
            s["too_short_hours"] = round(float(records["skipped_s"].sum()) / 3600, 2)
    if len(groups):
        for sig, g in groups.groupby("signal"):
            flagged = np.concatenate([np.asarray(v, float) for v in g["flagged"]])
            flat = np.concatenate([np.asarray(v, bool) for v in g["flat"]])
            s["signals"][sig] = dict(records=int(len(g)), channels_median=float(g["n_ch"].median()), hours=round(float(g["duration_s"].sum() / 3600), 2),
                                     channel_hours=round(float((g["duration_s"] * g["n_ch"]).sum() / 3600), 1), fs_native=sorted({round(float(v), 2) for v in g["fs_native"]})[:12],
                                     flat_channels_pct=round(100 * float(flat.mean()), 2), flagged_windows_pct=round(100 * float(flagged.mean()), 2),
                                     **(dict(line_heavy_pct=round(100 * float((np.concatenate([np.asarray(v, float) for v in g["line_rel"].dropna()]) > 5).mean()), 2)) if "line_rel" in g and g["line_rel"].notna().any() else {}),
                                     peak_median=round(float(g["peak"].median()), 1), gb=round(float((g["n_ch"] * g["n_samples"]).sum() * 2 / 1e9), 3))
    return s


def write(folder, uid, name, groups, records, errors, previews, extra):
    os.makedirs(folder, exist_ok=True)
    s = dict(dataset=uid, name=name, **summary(groups, records, errors), **extra)
    if errors:
        s["errors"] = [{k: e.get(k) for k in ("record", "error")} for e in errors[:50]]
    if previews:
        try:
            figure(previews, uid, os.path.join(folder, f"{uid}.png"))
        except Exception as e:                                            # 图画不出来不影响数据
            s["figure_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    with open(os.path.join(folder, f"{uid}.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1, default=str)
    return s
