"""统一预处理：所有信号同一串步骤，每类只改参数（configs/signals.yaml）。

非有限值置 0 → 去工频 → 带通 → 重采样到固定采样率 → 整条记录逐通道稳健缩放 → float16。
步骤顺序与 Meta neuralset 0.5.0 的 MneRaw._preprocess_raw 一致（重采样换成了时间不漂移的多相滤波）。存盘不截断，还原：x ≈ data * scale + center。
"""
from fractions import Fraction

import mne
import numpy as np
from scipy import signal

from . import linefit, qc

F16_MAX = 65000.0


def mains_freqs(fs):
    """50、60 Hz 及谐波：≤300 Hz，且陷波阻带落在 Nyquist 以下（与 neuralset 一致）。"""
    ny = fs / 2
    return sorted({float(f) for base in (50.0, 60.0) for f in np.arange(base, min(ny, 301), base) if f * 1.0025 + 0.5 < ny})


def highpass_seconds(prof):
    """高通滤波器的长度（秒）。记录比它短时低频会失真，这样的记录应当先拼接或跳过。"""
    low = prof["band"][0]
    if low is None:
        return 0.0
    trans = prof.get("l_trans") or min(max(0.25 * low, 2.0), low)
    return 3.3 / trans


def min_seconds(prof):
    """能处理的最短记录：参数表写了 min_s 的用它，否则取高通滤波器长度（没有高通的取 0.05 秒）。

    脑电类的高通是 0.1 Hz、滤波器长 33 秒，但实测 5–60 秒的片段单独处理，0.3 Hz 以上的误差都不到 2%，
    只有更慢的漂移不同，且与 33 秒这个长度无关，所以只要求够一个训练窗。"""
    return prof.get("min_s") or max(highpass_seconds(prof), 0.05)


def resample(x, fs, fs_out):
    """多相滤波重采样，输出第 k 点严格对应 k / fs_out 秒。

    不用 MNE 的 FFT 法：它把补零后的长度取整，等效采样率与目标略有出入，长记录里时间最多漂移半个采样点
    （200 Hz 下 2.5 ms），且慢约 10 倍。调用前信号已低通到新 Nyquist 的 80% 以下，这里的滤波器只负责挡住镜像和混叠。"""
    n = int(round(x.shape[-1] * fs_out / fs))
    ratio = fs_out / fs
    for limit in (1000, 10000, 100000, 300000):                           # 用够精确的最小分数：全程累计误差 <0.01 个采样点
        r = Fraction(ratio).limit_denominator(limit)
        if abs(float(r) / ratio - 1) * max(n, 1) < 0.01:
            break
    m = max(r.numerator, r.denominator)
    taps = signal.firwin(2 * 16 * m + 1, 0.94 / m, window=("kaiser", 6.0))        # 通带到 0.88 Nyquist，阻带约 -63 dB
    y = signal.resample_poly(x, r.numerator, r.denominator, axis=-1, window=taps, padtype="line")
    return y[..., :n] if y.shape[-1] >= n else np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])], mode="edge")


def _line_plan(get, C, T, fs, seconds=120.0):
    """正弦拟合前先在中间一段上检测工频：基频是多少、哪些通道受影响。"""
    n = int(min(T, seconds * fs))
    a = (T - n) // 2
    seg = np.nan_to_num(np.asarray(get(np.arange(C), a, a + n), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    det = linefit.detect_line_ex(seg, fs)
    return dict(f0=det["f0"], channels=det["channels"], db=float(det["db"]), pre_notched=det["pre_notched"])


def _scale(y, active):
    """逐通道中位数与四分位距。大半是平线的通道（电极脱落）只用有信号的窗估计，否则尺度会塌成 0。"""
    q25, center, q75 = np.percentile(y, [25, 50, 75], axis=1)
    scale = q75 - q25
    if active is not None:
        w = y.shape[1] // active.shape[1]
        for c in np.flatnonzero((~active).mean(1) > 0.5):
            if active[c].sum() >= 4:
                v = y[c, :active.shape[1] * w].reshape(active.shape[1], w)[active[c]].ravel()
                a, center[c], b = np.percentile(v, [25, 50, 75])
                scale[c] = b - a
    alive = scale[scale > 0]
    flat = ~(scale > max(1e-6, 1e-5 * float(np.median(alive)) if alive.size else 0.0))      # 没接电极的通道只剩数值噪声
    scale[flat] = 1.0
    return center, scale, flat


def _removed(before, after):
    """去工频去掉的成分有多大（逐通道标准差）。"""
    return np.array([np.std(a - b) for a, b in zip(before, after)])


def _chunk(x, fs, prof, plan):
    x = np.array(x, dtype=np.float64, ndmin=2)
    q = prof["qc"]
    bad = ~np.isfinite(x)
    n_bad = int(bad.sum())
    if n_bad:
        x[bad] = 0.0
    flags = qc.flag_native(x, fs, q["win"], bad if n_bad else None)

    line = np.zeros(x.shape[0])
    if prof["line"] == "notch":
        freqs = mains_freqs(fs)
        if freqs:
            y = mne.filter.notch_filter(x, fs, np.array(freqs), phase="zero", verbose="ERROR")
            line, x = _removed(x, y), y
    elif prof["line"] == "sinefit" and plan["f0"] is not None and plan["channels"].any():
        n_h, k = max(int((min(prof["fs"], fs) / 2 * 0.98) // plan["f0"]), 1), plan["channels"]
        y = linefit.remove_line_fast(x[k], fs, plan["f0"], n_harm=n_h)
        line[k] = _removed(x[k], y)
        x[k] = y

    low, high = prof["band"]
    if high is not None and high >= fs / 2:
        high = None
    if low is not None or high is not None:
        x = mne.filter.filter_data(x, fs, low, high, l_trans_bandwidth=prof.get("l_trans", "auto"), verbose="ERROR")
    if abs(fs / prof["fs"] - 1) * x.shape[1] > 0.25:                      # 采样率只差一丝（如 20.0001 Hz）、全程累计不到 1/4 个点的，不重采样
        x = resample(x, fs, float(prof["fs"]))

    active = (flags & qc.FLAT) == 0 if flags.shape[1] else None
    center, scale, flat = _scale(x, active)
    z = (x - center[:, None]) / scale[:, None]
    flags = qc.merge(flags, qc.flag_processed(z, prof["fs"], q["win"], q["amp"], q["jump"])) if flags.shape[1] else flags
    over = int((np.abs(z) > F16_MAX).sum())
    np.clip(z, -F16_MAX, F16_MAX, out=z)
    return z.astype(np.float16), flags, center, scale, flat, np.where(flat, 0.0, line / scale), n_bad, over


def preprocess(x, fs, prof, n_channels=None, n_samples=None, max_samples=6e7):
    """x：(通道, 采样点) 的数组，或函数 get(idx, start, stop) → 数组（大文件按通道分块读，内存不随记录大小涨）。
    返回 dict：data (C, T') float16、flags (C, 窗数) uint8、center、scale、flat、fs、fs_native、n_nonfinite、line_f0，
    以及 line_rel：去掉的工频是处理后信号四分位距的多少倍。接触不良的通道可达几十倍，去完仍有残留，训练时可据此剔除。"""
    if callable(x):
        get, C, T = x, n_channels, n_samples
    else:
        arr = np.atleast_2d(np.asarray(x))
        C, T = arr.shape
        get = lambda idx, a=0, b=None: arr[idx, a:b]
    plan = _line_plan(get, C, T, fs) if prof["line"] == "sinefit" else dict(f0=None, channels=np.zeros(C, bool), db=0.0, pre_notched=None)
    step = max(1, int(max_samples // max(T, 1)))
    parts = []
    for i in range(0, C, step):
        idx = np.arange(i, min(i + step, C))
        sub = dict(plan, channels=plan["channels"][idx])
        parts.append(_chunk(get(idx, 0, T), fs, prof, sub))
    data, flags, center, scale, flat, line_rel = (np.concatenate([p[k] for p in parts]) for k in range(6))
    return dict(data=data, flags=flags, center=center, scale=scale, flat=flat, line_rel=line_rel, fs=float(prof["fs"]), fs_native=float(fs),
                n_nonfinite=sum(p[6] for p in parts), n_overflow=sum(p[7] for p in parts), line_f0=plan["f0"], line_db=plan["db"],
                pre_notched=plan["pre_notched"])


def load_window(data, prof):
    """训练时读取：按该类信号的阈值截断。"""
    y = np.asarray(data, dtype=np.float32)
    return y if prof["clamp"] is None else np.clip(y, -prof["clamp"], prof["clamp"])
