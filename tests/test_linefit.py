"""快速正弦拟合与原算法一致：同样去得干净，同样不伤其余成分。"""
import numpy as np

from ersjepa import linefit


def _line_db(x, fs, f):
    return linefit.harmonic_db(np.atleast_2d(x), fs, f, 1)[0].max()


def test_fast_matches_reference():
    rng = np.random.default_rng(0)
    fs, T = 2500.0, int(2500 * 40)
    t = np.arange(T) / fs
    drift = 2 * np.pi * np.cumsum(50 + 0.02 * np.sin(2 * np.pi * t / 25)) / fs                  # 电网频率慢漂
    line = sum(a * np.sin(h * drift + p) for h, a, p in ((1, 8, 0.3), (2, 2, 1.0), (3, 4, 2.0), (7, 1.5, 0.5), (15, 1.0, 1.5)))
    clean = rng.normal(size=(4, T)).cumsum(1) * 0.02 + rng.normal(size=(4, T)) + 30 * np.exp(-0.5 * (((t % 1.0) - 0.5) / 0.004) ** 2)
    x = clean + line * np.array([[1.0], [0.5], [2.0], [0.2]])
    a = linefit.remove_line_sinusoid(x, fs, 50.0, n_harm=19, f_split=1e9)
    b = linefit.remove_line_fast(x, fs, 50.0, n_harm=19)
    mid = slice(int(5 * fs), -int(5 * fs))
    err = lambda y: np.sqrt(np.mean((y - clean)[:, mid] ** 2))
    assert err(b) < 1.1 * err(a) + 0.02
    assert np.sqrt(np.mean((a - b)[:, mid] ** 2)) < 0.12 * np.sqrt(np.mean(line[mid] ** 2)) * 0.5
    ref = max(_line_db(a[2], fs, 50.0), _line_db(clean[2], fs, 50.0))           # 1 Hz 脉冲串自己在 50 Hz 上也有成分
    assert _line_db(b[2], fs, 50.0) < ref + 1.5 < _line_db(x[2], fs, 50.0)
