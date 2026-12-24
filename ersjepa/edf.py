"""EDF / EDF+ / BDF 读取。逐通道保留各自的原始采样率，不做隐式重采样。"""
import os
import re

import numpy as np

_FIELDS = [("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]


def _num(s, default=0.0):
    m = re.search(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", s)
    return float(m.group(0).replace(",", ".")) if m else default


class EDF:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            h = f.read(256)
            if len(h) < 256:
                raise ValueError("文件头不完整")
            self.bdf = h[0] == 0xFF
            txt = h[1:].decode("latin-1") if self.bdf else h.decode("latin-1")
            o = -1 if self.bdf else 0
            field = lambda a, b: txt[a + o:b + o].strip()
            self.header_bytes = int(_num(field(184, 192)))
            self.reserved = field(192, 236)
            n_rec, self.rec_dur = int(_num(field(236, 244), -1)), _num(field(244, 252), 1.0)
            ns = int(_num(field(252, 256)))
            raw = f.read(256 * ns).decode("latin-1")
        cols, p = {}, 0
        for name, w in _FIELDS:
            cols[name] = [raw[p + i * w:p + (i + 1) * w].strip() for i in range(ns)]
            p += w * ns
        self.labels = cols["label"]
        self.units = cols["unit"]
        self.nsamp = np.array([int(_num(s)) for s in cols["nsamp"]])
        dmin, dmax = (np.array([_num(s) for s in cols[k]]) for k in ("dmin", "dmax"))
        pmin, pmax = (np.array([_num(s) for s in cols[k]]) for k in ("pmin", "pmax"))
        span = np.where(dmax != dmin, dmax - dmin, 1.0)
        self.gain = np.where(pmax != pmin, (pmax - pmin) / span, 1.0)
        self.offset = np.where(pmax != pmin, pmin - dmin * self.gain, 0.0)
        self.rec_len = int(self.nsamp.sum())
        self.width = 3 if self.bdf else 2
        avail = (os.path.getsize(path) - self.header_bytes) // max(self.rec_len * self.width, 1)
        self.truncated = n_rec > avail
        self.n_rec = int(avail if n_rec < 0 else min(n_rec, avail))
        self.start = np.concatenate([[0], np.cumsum(self.nsamp)[:-1]]).astype(int)
        self.is_annot = np.array(["annotation" in l.lower() for l in self.labels], bool)
        self.discontinuous = "+D" in self.reserved
        dt = np.uint8 if self.bdf else np.dtype("<i2")
        shape = (self.n_rec, self.rec_len, 3) if self.bdf else (self.n_rec, self.rec_len)
        self._mm = np.memmap(path, dtype=dt, mode="r", offset=self.header_bytes, shape=shape) if self.n_rec else None

    def fs(self, i):
        return float(self.nsamp[i] / self.rec_dur) if self.rec_dur else 0.0

    def length(self, i):
        return int(self.n_rec * self.nsamp[i])

    def tail_padding(self, chans):
        """同一采样率的一组通道，文件末尾为凑满最后一个数据记录而补的采样数。

        转格式的软件常用最小数字值或上一个值补齐，不裁掉的话滤波后会变成巨大的尖峰。
        判据：最后两个数据记录里，所有通道同时停在各自最后一个值上，且有 ≥2 个通道或停在数字量程的端点。"""
        if self.n_rec < 3 or not len(chans):
            return 0
        n = int(self.nsamp[chans[0]])
        x = np.stack([self.digital(i, (self.n_rec - 2) * n) for i in chans])
        same = (x == x[:, -1:]).all(0)[::-1]
        run = int(np.argmin(same)) if not same.all() else 0
        at_end = np.isin(x[:, -1], (-32768, 32767, -8388608, 8388607)).all()
        return run if run >= 3 and (len(chans) >= 2 or at_end) else 0

    def runs(self):
        """连续段 [(起始数据记录, 结束数据记录, 起始秒)]。标着 EDF+D 的文件多数并没有真的断开，按每个数据记录自带的时间判断。"""
        whole = [(0, self.n_rec, 0.0)]
        if not self.discontinuous or not self.is_annot.any() or self.n_rec < 2:
            return whole
        i = int(np.flatnonzero(self.is_annot)[0])
        on = np.full(self.n_rec, np.nan)
        for r in range(self.n_rec):
            head = np.asarray(self._mm[r, self.start[i]:self.start[i] + self.nsamp[i]]).tobytes().split(b"\x14", 1)[0]
            try:
                on[r] = float(head.split(b"\x15")[0])
            except ValueError:
                pass
        gap = np.abs(np.diff(on) - self.rec_dur)
        cut = [0, *(np.flatnonzero(gap > max(2 * self.rec_dur / max(self.nsamp.max(), 1), 0.002)) + 1).tolist(), self.n_rec]
        return [(a, b, float(on[a] - on[0]) if a else 0.0) for a, b in zip(cut[:-1], cut[1:])]

    def digital(self, i, a=0, b=None):
        n = int(self.nsamp[i])
        b = self.length(i) if b is None else min(b, self.length(i))
        r0, r1 = a // n, -(-b // n)
        v = np.asarray(self._mm[r0:r1, self.start[i]:self.start[i] + n])
        if self.bdf:
            v = v.astype(np.int32)
            v = v[..., 0] | (v[..., 1] << 8) | (v[..., 2] << 16)
            v = np.where(v & 0x800000, v - 0x1000000, v)
        return v.reshape(-1)[a - r0 * n:b - r0 * n]

    def physical(self, i, a=0, b=None):
        return self.digital(i, a, b) * self.gain[i] + self.offset[i]

    def annotations(self):
        """EDF+ / BDF+ 标注：[(起始秒, 时长秒, 文字)]。"""
        out = []
        for i in np.flatnonzero(self.is_annot):
            for r in range(self.n_rec):
                blk = np.asarray(self._mm[r, self.start[i]:self.start[i] + self.nsamp[i]]).tobytes()
                for tal in blk.split(b"\x00"):
                    if b"\x14" not in tal:
                        continue
                    head, *texts = tal.split(b"\x14")
                    on, _, dur = head.partition(b"\x15")
                    try:
                        on, dur = float(on), float(dur or 0)
                    except ValueError:
                        continue
                    out += [(on, dur, t.decode("utf-8", "replace").strip()) for t in texts if t.strip()]
        return out
