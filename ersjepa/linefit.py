"""工频的检测与正弦拟合去除（CleanLine 思路）。用于刺激锁定的信号：陷波会把刺激伪迹振铃到诱发波上。"""
import numpy as np
from scipy import fft as sfft
from scipy import signal


LINE_THR_DB = 6.0        # 峰/两侧 ≥ 6 dB 才触发（白噪声上单通道×8 谐波的误触发 <1%，见 tests/test_line_robust.py）
LINE_HMAX = 20           # 检测的谐波次数上限（受奈奎斯特与侧翼限制）
LINE_MIN_DUR_S = 8.0     # 短于此不检测（周期图方差太大，会假触发）


def kaiser_len(fs, trans_hz, atten_db=60.0):
    """Kaiser 公式给出的 FIR 阶数（奇数 taps）。"""
    dw = 2 * np.pi * trans_hz / fs
    n = int(np.ceil((atten_db - 7.95) / (2.285 * dw))) + 1
    return n | 1


def _beta(atten_db):
    if atten_db > 50: return 0.1102 * (atten_db - 8.7)
    if atten_db >= 21: return 0.5842 * (atten_db - 21) ** 0.4 + 0.07886 * (atten_db - 21)
    return 0.0


def fir_zero_phase(x, taps):
    """线性相位 FIR + 反射填充 + 重叠相加；沿最后一轴，输出与输入等长、零相位。"""
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[-1]
    pad = min((len(taps) - 1) // 2, T - 1)
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect") if pad > 0 else x
    y = signal.oaconvolve(xp, taps.reshape([1] * (x.ndim - 1) + [-1]), mode="same", axes=-1)
    return y[..., pad:pad + T]


def welch_psd(x, fs, nperseg=None):
    nperseg = nperseg or int(min(x.shape[-1], max(8 * fs, 256)))
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1, detrend="constant")
    return f, p


def _line_psd(x, fs):
    """工频检测用的 Welch：段长 = min(16 s, T/4)，至少 2 s，保证 ≥7 段平均。返回 f, p(C,F), nperseg。"""
    x = np.atleast_2d(x)
    nper = int(min(x.shape[-1], 16 * fs, max(2 * fs, x.shape[-1] / 4)))
    f, p = welch_psd(x, fs, nper)
    return f, p, nper


def _bins(f, fc, half_bw, flank):
    pk = (f >= fc - half_bw - 1e-9) & (f <= fc + half_bw + 1e-9)
    fl = ((f > fc - flank[1]) & (f < fc - flank[0])) | ((f > fc + flank[0]) & (f < fc + flank[1]))
    return pk, fl


def harmonic_db(x, fs, base, hmax=LINE_HMAX, half_bw=0.5, flank=(2.0, 6.0), psd=None):
    """逐通道、逐谐波的“峰/两侧”dB（均值对均值，无偏：白噪声上 ≈0.6 dB）。
    返回 D (C,H)、峰频 PK (C,H)、谐波次数 H（只含侧翼仍在奈奎斯特以内的）。"""
    f, p, _ = psd if psd is not None else _line_psd(x, fs)
    H = [h for h in range(1, hmax + 1) if h * base + flank[1] < fs / 2 * 0.98]
    C = p.shape[0]
    D = np.full((C, len(H)), np.nan); PK = np.full((C, len(H)), np.nan)
    for j, h in enumerate(H):
        pk, fl = _bins(f, h * base, half_bw, flank)
        if pk.sum() == 0 or fl.sum() == 0:
            continue
        D[:, j] = 10 * np.log10((p[:, pk].mean(1) + 1e-300) / (p[:, fl].mean(1) + 1e-300))
        PK[:, j] = f[pk][np.argmax(p[:, pk], axis=1)]
    return D, PK, H


def detect_line_ex(x, fs, cands=(50.0, 60.0), thr_db=LINE_THR_DB, hmax=LINE_HMAX, min_dur_s=LINE_MIN_DUR_S, thr_low_db=3.0, exclude=(), half_bw=0.5, flank=(2.0, 6.0)):
    """50/60 Hz 及其 1…hmax 次谐波的检测。逐通道判定（任一谐波 ≥ thr_db 即该通道受影响；不用通道中位数），
    谐波可以缺基波（如只有 100/200/300 Hz 的偶次谐波）。另外检测“原始数据 已被陷波”（峰/两侧 < −20 dB）。
    exclude：已处理过的基频，其整数倍处的谐波不再当证据（用于第二遍检测另一个电网基频）。
    返回 dict：f0（基频，None=未检出）、base、db（受影响通道里的最大 dB）、channels（bool C）、
    harm_db（受影响通道的各谐波最大 dB）、harm_order（按强度排序的谐波次数）、pre_notched（基频或 None）、status。"""
    x = np.atleast_2d(x)
    C, T = x.shape
    res = dict(f0=None, base=None, db=0.0, channels=np.zeros(C, bool), cand={}, harm_db={}, harm_order=[], pre_notched=None, status="", df=None)
    if fs <= 80:
        res["status"] = "fs≤80：不检测"; return res
    if T < min_dur_s * fs:
        res["status"] = f"短记录(<{min_dur_s:g}s)：不检测"; return res
    psd = _line_psd(x, fs)
    f, p, nper = psd
    res["df"] = fs / nper
    best = None
    for c in cands:
        D, PK, H = harmonic_db(x, fs, c, hmax, half_bw=half_bw, flank=flank, psd=psd)
        for j, h in enumerate(H):                                   # 已处理过的基频（exclude）的整数倍不再当证据
            if any(abs(h * c / e - round(h * c / e)) * e < 0.6 for e in exclude):
                D[:, j] = np.nan
        if not H or np.isnan(D).all():
            continue
        s = np.nanmax(np.where(np.isnan(D), -np.inf, D), axis=1)          # 每通道最强谐波
        res["cand"][c] = float(s.max())
        score = float(np.clip(np.nanmax(np.where(np.isnan(D), -np.inf, D), axis=0), 0, None).sum())   # 各谐波证据之和：50 与 60 Hz 共有 300/600/900 Hz，单点最大值会平局
        if best is None or score > best[0]:
            best = (score, c, D, PK, H, s)
    if best is None:
        res["status"] = "无可用候选"; return res
    _, c, D, PK, H, s = best
    mx = float(s.max())
    k = np.unravel_index(np.argmax(np.where(np.isnan(D), -np.inf, D)), D.shape)
    res["f0_best"] = float(PK[k] / H[k[1]])                                 # 最强候选的基频估计（未达阈值也给，供旧接口）
    # 已被陷波的 原始数据：峰/两侧 < −20 dB（用 ±0.3 Hz 窄窗 + 更远的侧翼，避开陷波肩部）
    for cc in cands:
        for h in (1, 2):
            fc = h * cc
            if fc + 8 >= fs / 2 * 0.98:
                continue
            pk = (f >= fc - 0.3 - 1e-9) & (f <= fc + 0.3 + 1e-9)
            lo = (f > fc - 8.0) & (f < fc - 3.5); hi = (f > fc + 3.5) & (f < fc + 8.0)
            if pk.sum() and lo.sum() and hi.sum():            # 两侧都比峰高 20 dB 才算“陷波洞”（硬低通的过渡带只有一侧高）
                pm = np.median(p[:, pk].mean(1)) + 1e-300
                r_lo = 10 * np.log10(pm / (np.median(p[:, lo].mean(1)) + 1e-300)); r_hi = 10 * np.log10(pm / (np.median(p[:, hi].mean(1)) + 1e-300))
                if max(r_lo, r_hi) < -20.0:
                    res["pre_notched"] = cc
    if mx < thr_db:
        res["db"] = mx; res["status"] = "未检出"; return res
    ch = s >= thr_db
    Dm = np.where(np.isnan(D[ch]), -np.inf, D[ch]).max(0)                  # 受影响通道里每个谐波的最大 dB
    order = [H[j] for j in np.argsort(-Dm) if Dm[j] >= 3.0]
    sig = [j for j in range(len(H)) if Dm[j] >= 3.0]
    s_sig = np.nanmax(np.where(np.isnan(D[:, sig]), -np.inf, D[:, sig]), axis=1)
    ch = ch | (s_sig >= thr_low_db)
    j_best = int(np.argmax(Dm)); h_best = H[j_best]
    c_idx = int(np.argmax(np.where(ch, np.nan_to_num(D[:, j_best], nan=-np.inf), -np.inf)))
    res.update(f0=float(PK[c_idx, j_best] / h_best), base=float(c), db=float(mx), channels=ch, harm_db={h: float(v) for h, v in zip(H, Dm)},
               harm_order=order, status="检出")
    return res


def _refine_f0(seg, fs, f0, harms, span=0.2, n=41, equal_vote=False):
    """在 f0±span 内按“各谐波能量之和”搜索最佳基频（多通道求和），再抛物线插值。seg: (C,W)。
    equal_vote=True：每个谐波的能量曲线先除以自身最大值，让各谐波等权投票。"""
    t = np.arange(seg.shape[1]) / fs
    seg = seg - seg.mean(axis=1, keepdims=True)
    fr = np.linspace(f0 - span, f0 + span, n)
    E = np.zeros(n)
    for h in harms:
        V = np.exp(-2j * np.pi * np.outer(t, fr * h))
        e = (np.abs(seg @ V) ** 2).sum(axis=0)
        E += e / (e.max() + 1e-300) if equal_vote else e / (h * h)
    j = int(np.argmax(E))
    if 0 < j < n - 1:
        y0, y1, y2 = E[j - 1], E[j], E[j + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
        return float(fr[j] + d * (fr[1] - fr[0]))
    return float(fr[j])


def _bandpass_taps(fs, lo, hi, trans, atten_db=50.0, n=None):
    n = n or kaiser_len(fs, trans, atten_db)
    return signal.firwin(n, [max(lo, trans), min(hi, fs / 2 * 0.99)], pass_zero=False, fs=fs, window=("kaiser", _beta(atten_db)))


def narrowband_copy(x, fs, f0, harms, half=5.0, trans=2.5):
    """只保留 f0 各谐波 ±half Hz 的窄带副本（一次卷积：把各谐波的带通抽头相加）。
    拟合只用这个副本，带外内容（如被硬低通截断的 EOG 通道）不会泄漏成“伪正弦”。"""
    n = kaiser_len(fs, trans, 50.0)
    taps = np.zeros(n)
    for h in harms:
        lo, hi = h * f0 - half, h * f0 + half
        if lo >= fs / 2 * 0.98:
            continue
        taps += _bandpass_taps(fs, lo, hi, trans, n=n)
    return fir_zero_phase(x, taps)


def _refine_each(seg, fs, harms, fw, span0=0.05, span_h=0.01, pad=8, max_ch=16):
    """逐谐波独立精修频率：h 次谐波在 h·fw ± (span0 + span_h·h) 内找周期图峰（补零 pad 倍，多通道功率求和，取能量最大的
    max_ch 个通道），抛物线插值。联合精修的基频误差 δ 在 h 次谐波处放大成 h·δ，19 次谐波（950 Hz）上 0.01 Hz 的误差在
    2.5 s 窗里就是 ~0.15 周的相位漂移，残留 +9 dB；逐谐波精修后降回 0 dB 附近。"""
    W = seg.shape[1]
    nfft = int(pad * W)
    seg = seg - seg.mean(axis=1, keepdims=True)
    if seg.shape[0] > max_ch:
        seg = seg[np.argsort(-(seg ** 2).sum(1))[:max_ch]]
    Pw = (np.abs(np.fft.rfft(seg * np.hanning(W), n=nfft, axis=1)) ** 2).sum(0)
    df = fs / nfft
    out = []
    for h in harms:
        c0, sp = h * fw, span0 + span_h * h
        i0, i1 = max(int((c0 - sp) / df), 1), min(int((c0 + sp) / df) + 2, len(Pw) - 1)
        if i1 <= i0 + 1:
            out.append(c0); continue
        j = i0 + int(np.argmax(Pw[i0:i1]))
        d = 0.0
        if 0 < j < len(Pw) - 1:
            y0, y1, y2 = Pw[j - 1], Pw[j], Pw[j + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-300)
        out.append(float((j + d) * df))
    return out


def _fit_pass(x, fs, f0, harms, win_s, refine_span, half, refine_harms, per_harmonic=True):
    """一遍滑窗正弦拟合：只拟合 harms 指定的谐波，窗长 win_s。"""
    C, T = x.shape
    W = min(int(win_s * fs), T)
    if T < 2 * fs:
        W = T
    hop = max(W // 2, 1)
    fit = narrowband_copy(x, fs, f0, harms, half=half)
    acc = np.zeros_like(x); wsum = np.zeros(T)
    starts = list(range(0, max(T - W, 0) + 1, hop)) or [0]
    if starts[-1] + W < T:
        starts.append(T - W)
    win = np.hanning(W + 2)[1:-1] if W > 2 else np.ones(W)
    rh = [h for h in (refine_harms or harms[:3]) if h in harms] or harms[:3]
    for s in starts:
        seg = fit[:, s:s + W]
        t = np.arange(seg.shape[1]) / fs
        fw = _refine_f0(seg, fs, f0, rh, span=refine_span, equal_vote=refine_harms is not None) if refine_span else f0
        fh = _refine_each(seg, fs, harms, fw) if per_harmonic and refine_span and W >= 2 * fs else [h * fw for h in harms]
        A = np.concatenate([np.stack([np.cos(2 * np.pi * f_ * t), np.sin(2 * np.pi * f_ * t)], 1) for f_ in fh], axis=1)
        sm = seg - seg.mean(axis=1, keepdims=True)
        coef, *_ = np.linalg.lstsq(A, sm.T, rcond=None)
        acc[:, s:s + W] += (A @ coef).T * win[:seg.shape[1]]
        wsum[s:s + W] += win[:seg.shape[1]]
    wsum[wsum == 0] = 1
    return x - acc / wsum


def remove_line_sinusoid(x, fs, f0, n_harm=None, win_s=10.0, fit_hp=None, nyq_guard=0.95, refine_span=0.2, half=5.0,
                         harms=None, refine_harms=None, f_split=70.0, per_harmonic=True):
    """滑窗最小二乘拟合并减去 f0 及谐波的正弦（CleanLine 思路）。每个窗里先精修 f0（电网频率会漂移），
    只减去稳定的正弦分量，不像陷波那样在 f0 处挖谱洞（代价是线两侧约 1/窗长 Hz 的浅坑，见笔记）。
    拟合在各谐波 ±half Hz 的窄带副本上进行，带外内容不会泄漏成“伪正弦”。
    窗长随频率缩短：f ≤ 70 Hz 用 win_s，70–154 Hz 用 win_s/2，更高用 win_s/4（频率漂移与调制随谐波次数放大；
    真实 ECoG 的 120/180 Hz 谐波用 10 s 窗残留 +7/+13 dB，用 5 s 窗降到 −2/+1 dB）。
    x: (C,T)。窗重叠 50%，Hann 交叉淡入淡出。fit_hp 仅为兼容旧调用，已不使用。
    harms：显式谐波次数列表（默认 1…n_harm）；refine_harms：用于精修 f0 的谐波（默认前 3 个）。"""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if f0 is None:
        return x.copy()
    if harms is None:
        harms = [h for h in range(1, (n_harm or int(1e9)) + 1) if h * f0 < fs / 2 * nyq_guard]
    else:
        harms = [h for h in harms if h * f0 < fs / 2 * nyq_guard]
    if not harms:
        return x.copy()
    y = x
    groups = {}                                           # 窗长 → 谐波：≤f_split 用 win_s，≤2.2·f_split 用 win_s/2，更高用 win_s/4
    for h in harms:
        f_h = h * f0
        w = win_s if f_h <= f_split else win_s / 2 if f_h <= 2.2 * f_split else win_s / 4
        groups.setdefault(max(w, 2.0), []).append(h)
    for w in sorted(groups, reverse=True):
        y = _fit_pass(y, fs, f0, groups[w], w, refine_span, half, refine_harms, per_harmonic)
    return y


def _peak(P, i0, i1):
    """功率谱 P 在 [i0, i1) 内的峰位（抛物线插值，单位：频点）。"""
    j = i0 + int(np.argmax(P[i0:i1]))
    if 0 < j < len(P) - 1:
        y0, y1, y2 = P[j - 1], P[j], P[j + 1]
        return j + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-300)
    return float(j)


def _tones(freqs, W, fs):
    """exp(-2πi f k / fs)，k = 0…W-1。把 k 拆成 粗步×块长 + 细步，两张小表相乘，比逐点算指数快数倍。"""
    B = int(np.sqrt(W)) + 1
    f = -2j * np.pi * np.asarray(freqs)[:, None] / fs
    coarse, fine = np.exp(f * (np.arange(-(-W // B)) * B)), np.exp(f * np.arange(B))
    return (coarse[:, :, None] * fine[:, None, :]).reshape(len(freqs), -1)[:, :W]


def remove_line_fast(x, fs, f0, n_harm, win_s=10.0, nyq_guard=0.95, half=5.0, max_ch=8, span=0.2, span0=0.05, span_h=0.01, pad=4):
    """remove_line_sinusoid（不分谐波窗长）的快速版：同样是 50% 重叠的 win_s 窗、窗内逐谐波精修频率、Hann 交叉淡入淡出。
    各谐波相隔 ≥50 Hz、窗长 10 s 时彼此正交，系数用投影直接算，不解最小二乘；频率精修共用一次补零 FFT。"""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    harms = np.array([h for h in range(1, n_harm + 1) if h * f0 < fs / 2 * nyq_guard])
    C, T = x.shape
    if not harms.size or T < 2 * fs:
        return remove_line_sinusoid(x, fs, f0, n_harm=n_harm, win_s=win_s, f_split=1e9)
    W = min(int(win_s * fs), T)
    hop = max(W // 2, 1)
    fit = narrowband_copy(x, fs, f0, list(harms), half=half)
    acc, wsum = np.zeros_like(x), np.zeros(T)
    starts = list(range(0, max(T - W, 0) + 1, hop)) or [0]
    if starts[-1] + W < T:
        starts.append(T - W)
    win = np.hanning(W + 2)[1:-1]
    taper = np.hanning(W)
    nfft = sfft.next_fast_len(int(pad * W), real=True)
    df = fs / nfft
    grid = np.linspace(f0 - span, f0 + span, 161)
    for s in starts:
        seg = fit[:, s:s + W]
        seg = seg - seg.mean(axis=1, keepdims=True)
        top = seg if C <= max_ch else seg[np.argsort(-(seg ** 2).sum(1))[:max_ch]]
        P = (np.abs(sfft.rfft(top * taper, n=nfft, axis=1)) ** 2).sum(0)
        E = np.zeros(grid.size)
        for h in harms[:3]:
            E += np.interp(grid * h / df, np.arange(len(P)), P) / (h * h)
        fw = grid[int(np.argmax(E))]
        fh = []
        for h in harms:
            c, sp = h * fw, span0 + span_h * h
            i0, i1 = max(int((c - sp) / df), 1), min(int((c + sp) / df) + 2, len(P) - 1)
            fh.append(_peak(P, i0, i1) * df if i1 > i0 + 1 else c)
        A = _tones(fh, W, fs)                                              # (谐波, 窗)
        coef = 2.0 / W * (seg @ A.T)                                       # (通道, 谐波)
        acc[:, s:s + W] += (coef @ A.conj()).real * win
        wsum[s:s + W] += win
    wsum[wsum == 0] = 1
    return x - acc / wsum
