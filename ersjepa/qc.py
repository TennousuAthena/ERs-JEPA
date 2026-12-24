"""质量标记：只标记、不改数据，遮不遮由训练时的掩码决定。每个通道每个窗一个 uint8，按位叠加。"""
import numpy as np

FLAT, CLIP, AMP, JUMP, STIM, NAN = 1, 2, 4, 8, 32, 64   # 平线、削波/饱和、幅度异常、跳变、刺激窗、含非有限值


def windows(x, fs, win_s):
    """(C, T) → (C, 窗数, 窗长) 的视图，丢弃不足一窗的尾部。"""
    w = max(int(round(win_s * fs)), 2)
    n = x.shape[-1] // w
    return x[:, :n * w].reshape(x.shape[0], n, w)


def _robust_z(v):
    med = np.median(v, axis=1, keepdims=True)
    return (v - med) / (np.median(np.abs(v - med), axis=1, keepdims=True) * 1.4826 + 1e-12)


def flag_native(x, fs, win_s, bad=None, flat_rel=1e-3, clip_frac=0.2, clip_min_n=3, ceil_frac=0.5, ceil_tol=0.01):
    """在原始采样率上标平线和饱和：滤波、重采样之后平台不再逐点相等，就查不出来了。"""
    xw = windows(x, fs, win_s)
    C, n, w = xw.shape
    flags = np.zeros((C, n), np.uint8)
    if n == 0:
        return flags
    sd = xw.std(-1)
    ref = np.array([[np.median(v[v > 0]) if (v > 0).any() else 0.0] for v in sd])     # 该通道非平线窗的典型波动
    flags |= ((sd <= flat_rel * np.maximum(ref, 1e-12)) * FLAT).astype(np.uint8)
    mx, mn = xw.max(-1, keepdims=True), xw.min(-1, keepdims=True)
    at_edge = ((xw == mx) | (xw == mn)).sum(-1)
    hi, lo = x.max(axis=1)[:, None, None], x.min(axis=1)[:, None, None]
    sub = x[:, ::max(1, x.shape[1] // 200000)]
    p5, p95 = np.percentile(sub, [5, 95], axis=1)
    tol = ceil_tol * np.maximum(np.minimum((hi - lo)[:, 0, 0], 10 * (p95 - p5)), 1e-12)[:, None, None]      # 个别大尖峰不能把容差撑大
    near_ceiling = ((xw >= hi - tol) | (xw <= lo + tol)).mean(-1)          # 带噪的 ADC 饱和平台
    clipped = (at_edge >= max(clip_min_n, clip_frac * w)) | (near_ceiling >= ceil_frac)
    flags |= (clipped & ((flags & FLAT) == 0)).astype(np.uint8) * np.uint8(CLIP)
    if bad is not None and bad.any():
        flags |= (windows(bad, fs, win_s).any(-1) * NAN).astype(np.uint8)
    return flags


def flag_processed(y, fs, win_s, amp=None, jump=None):
    """在处理后的数据上标幅度异常和跳变。amp / jump 为 None 时不标。"""
    yw = windows(y, fs, win_s)
    flags = np.zeros(yw.shape[:2], np.uint8)
    if yw.shape[1] < 8:
        return flags
    if amp is not None:
        flags |= ((_robust_z(yw.std(-1)) > amp) * AMP).astype(np.uint8)
    if jump is not None:
        flags |= ((_robust_z(np.abs(np.diff(yw, axis=-1)).max(-1)) > jump) * JUMP).astype(np.uint8)
    return flags


def merge(a, b):
    """两组标记按窗合并；重采样取整可能差一窗，取较短者。"""
    n = min(a.shape[1], b.shape[1])
    return a[:, :n] | b[:, :n]
