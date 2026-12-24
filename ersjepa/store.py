"""分片存储：少量大文件 + parquet 索引，随机取窗只需一次 memmap 读。

一个数据集一个文件夹：
  b0001-00.bin      顺序拼接的 float16 数组 (通道, 时间)，每个数组 8 字节对齐，单个分片 ≤ 2 GB
  b0001.flags.bin   质量标记 uint8 (通道, 窗)
  b0001.groups.parquet / b0001.records.parquet / b0001.events.parquet   这一批的索引
全部批次完成后合并成 groups.parquet / records.parquet / events.parquet。
"""
import glob
import hashlib
import os
import shutil

import numpy as np
import pandas as pd

TABLES = ("groups", "records", "events")


def split_of(family, seed="ersjepa-v1", val=2, test=2):
    """按受试者划分 train / val / test（96 / 2 / 2）。同一受试者的所有记录永远在同一侧。"""
    b = int(hashlib.sha1(f"{seed}:{family}".encode()).hexdigest()[:8], 16) % 100
    return "test" if b < test else "val" if b < test + val else "train"


class BatchWriter:
    """把各记录的临时文件拼成分片。临时文件里依次是各通道组的数据和标记，rows 里带有它们在临时文件中的偏移。"""

    def __init__(self, out, batch, shard_bytes=2 * 10 ** 9):
        os.makedirs(out, exist_ok=True)
        self.out, self.batch, self.shard_bytes = out, batch, shard_bytes
        self.k, self.fh, self.pos = -1, None, 0
        self.flags_name = f"{batch}.flags.bin"
        self.ff, self.fpos = open(os.path.join(out, self.flags_name), "wb"), 0
        self.rows = {t: [] for t in TABLES}
        self.files = [self.flags_name]
        self._next()

    def _next(self):
        if self.fh:
            self.fh.close()
        self.k += 1
        self.name = f"{self.batch}-{self.k:02d}.bin"
        self.files.append(self.name)
        self.fh, self.pos = open(os.path.join(self.out, self.name), "wb"), 0

    def add(self, tmp, groups, record, events):
        self.add_many(tmp, groups, [record], events)

    def add_many(self, tmp, groups, records, events=()):
        """tmp 里可以有多条记录的数据，groups 各带自己在 tmp 里的偏移。"""
        with open(tmp, "rb") as f:
            for g in groups:
                size = g["n_ch"] * g["n_samples"] * 2
                pad = -self.pos % 8
                if self.pos and self.pos + pad + size > self.shard_bytes:
                    self._next()
                    pad = 0
                self.fh.write(b"\0" * pad)
                self.pos += pad
                f.seek(g.pop("tmp_offset"))
                left, start = size, self.pos
                while left:
                    b = f.read(min(left, 2 ** 24))
                    self.fh.write(b)
                    left -= len(b)
                self.pos += size
                n = g["n_ch"] * g["n_win"]
                f.seek(g.pop("tmp_flags"))
                self.ff.write(f.read(n))
                self.rows["groups"].append(dict(g, shard=self.name, offset=start, flags_file=self.flags_name, flags_offset=self.fpos))
                self.fpos += n
        self.rows["records"] += records
        self.rows["events"] += events
        os.remove(tmp)

    def close(self):
        self.fh.close()
        self.ff.close()
        for t in TABLES:
            if self.rows[t]:
                pd.DataFrame(self.rows[t]).to_parquet(os.path.join(self.out, f"{self.batch}.{t}.parquet"), index=False)
                self.files.append(f"{self.batch}.{t}.parquet")
        return [os.path.join(self.out, f) for f in self.files]


def merge_index(folder):
    """把各批索引合并成整个数据集的索引。"""
    out = {}
    for t in TABLES:
        parts = sorted(glob.glob(os.path.join(folder, f"b*.{t}.parquet")))
        if parts:
            df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
            tmp = f"/tmp/{t}_{os.getpid()}.parquet"
            df.to_parquet(tmp, index=False)
            shutil.copyfile(tmp, os.path.join(folder, f"{t}.parquet"))
            os.remove(tmp)
            out[t] = len(df)
    return out


class Store:
    """读取一个数据集的处理结果。"""

    def __init__(self, folder):
        self.folder = folder

        def table(t):
            whole = os.path.join(folder, f"{t}.parquet")
            parts = [whole] if os.path.exists(whole) else sorted(glob.glob(os.path.join(folder, f"b*.{t}.parquet")))
            return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()

        self.groups, self.records, self.events = (table(t) for t in TABLES)
        self._mm = {}

    def _map(self, name):
        if name not in self._mm:
            self._mm[name] = np.memmap(os.path.join(self.folder, name), dtype=np.uint8, mode="r")
        return self._mm[name]

    def get(self, i, start=0, stop=None, physical=False):
        """第 i 个通道组的一段：(通道, 时间)。physical=True 时还原成物理单位。"""
        g = self.groups.iloc[i]
        n = g.n_ch * g.n_samples * 2
        a = self._map(g.shard)[g.offset:g.offset + n].view(np.float16).reshape(g.n_ch, g.n_samples)[:, start:stop]
        if physical:
            return a.astype(np.float64) * np.asarray(g.scale)[:, None] + np.asarray(g.center)[:, None]
        return np.asarray(a)

    def flags(self, i):
        g = self.groups.iloc[i]
        return np.asarray(self._map(g.flags_file)[g.flags_offset:g.flags_offset + g.n_ch * g.n_win]).reshape(g.n_ch, g.n_win)
