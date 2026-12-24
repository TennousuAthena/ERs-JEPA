"""预处理的合成信号检验：带内增益、工频去除、长度、分块一致、平线与缺失值。"""
import numpy as np
import pytest

from ersjepa import qc
from ersjepa.config import load_signals
from ersjepa.preprocess import load_window, min_seconds, preprocess

SIG = load_signals()


def amp(y, fs, f):
    n = y.size
    s = slice(n // 4, 3 * n // 4)
    t = np.arange(n)[s] / fs
    A = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)], 1)
    c = np.linalg.lstsq(A, y[s], rcond=None)[0]
    return float(np.hypot(c[0], c[1]))


def restore(r):
    return r["data"].astype(float) * r["scale"][:, None] + r["center"][:, None]


@pytest.mark.parametrize("name", list(SIG))
def test_passband_and_mains(name):
    p = SIG[name]
    low, high = p["band"]
    fs = p["fs"] * 2.5
    f_in = np.sqrt(low * high) if low else high / 10
    dur = max(20.0 / f_in, 8.0 / (low or high), 40.0 if p["fs"] <= 500 else 20.0)
    t = np.arange(int(dur * fs)) / fs
    x = np.sin(2 * np.pi * f_in * t)[None]
    r = preprocess(x, fs, p)
    assert r["data"].shape[1] == round(len(t) * p["fs"] / fs)
    assert 0.95 < amp(restore(r)[0], p["fs"], f_in) < 1.05
    if p["line"] == "notch" and 60 < min(high, p["fs"] / 2):
        r = preprocess(x + 0.5 * np.sin(2 * np.pi * 60 * t)[None], fs, p)
        assert amp(restore(r)[0], p["fs"], 60) < 0.01


def test_chunks_match_whole():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(5, 500 * 60)), axis=1)
    a = preprocess(x, 500, SIG["eeg"])
    b = preprocess(lambda idx, s=0, e=None: x[idx, s:e], 500, SIG["eeg"], n_channels=5, n_samples=x.shape[1], max_samples=x.shape[1] * 2)
    assert np.array_equal(a["data"], b["data"]) and np.array_equal(a["flags"], b["flags"]) and np.allclose(a["scale"], b["scale"])


def test_flat_nan_and_mostly_dead_channel():
    rng = np.random.default_rng(1)
    fs, T = 250, 250 * 120
    x = rng.normal(size=(4, T)) * 20
    x[1] = 5.0                                   # 全程平线
    x[2, 1000:1010] = np.nan                     # 少量缺失
    x[3, : int(T * 0.7)] = 0.0                   # 前 70% 电极脱落
    r = preprocess(x, fs, SIG["eeg"])
    assert r["flat"].tolist() == [False, True, False, False]
    assert np.isfinite(r["data"]).all() and r["n_nonfinite"] == 10
    assert (r["flags"][1] & qc.FLAT).all() and (r["flags"][2, 4] & qc.NAN)
    assert 0.5 < r["scale"][3] / r["scale"][0] < 2          # 尺度来自有信号的那段


def test_saturation_is_flagged_on_native_rate():
    fs = 500
    t = np.arange(fs * 60) / fs
    x = np.clip(100 * np.sin(2 * np.pi * 0.7 * t), -100, 60)[None] + np.random.default_rng(2).normal(size=(1, t.size)) * 1e-3
    r = preprocess(x, fs, SIG["eeg"])
    assert ((r["flags"] & qc.CLIP) > 0).mean() >= 0.15     # 只有过半采样点贴顶的窗才标


def test_clamp_and_min_length():
    assert np.abs(load_window(np.array([[-500.0, 3.0]]), SIG["eeg"])).max() == 20
    assert round(min_seconds(SIG["eeg"])) == 33 and round(min_seconds(SIG["egg_gastric"])) == 330 and min_seconds(SIG["ecg"]) < 8
