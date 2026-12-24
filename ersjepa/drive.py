"""写谷歌网盘：确认真的传上去了，并守住每天的上传上限。"""
import json
import os
import shutil
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def uploaded(path):
    """Colab 挂载的网盘先写本地缓存再后台上传；没传完的文件编号以 local 开头。非网盘路径视为已完成。"""
    try:
        v = os.getxattr(path, "user.drive.id").decode()
    except (OSError, AttributeError):
        return not path.startswith("/content/drive/")
    return bool(v) and not v.startswith("local")


def wait_uploaded(paths, log=print, poll=3.0, warn_after=1800):
    left, t0, last = list(paths), time.time(), time.time()
    while left:
        now = [p for p in left if not uploaded(p)]
        if len(now) < len(left):
            last = time.time()
        left = now
        if left:
            if time.time() - last > warn_after:
                log(f"  上传停了 {int((time.time() - last) / 60)} 分钟，还剩 {len(left)} 个文件；多半是到了当天上限，继续等")
                last = time.time()
            time.sleep(poll)
    return time.time() - t0


class Quota:
    """滚动 24 小时内的上传量不超过 daily_gb（谷歌网盘的上限是每人每天 750 GB）。"""

    def __init__(self, path, daily_gb):
        self.path, self.limit, self.lock = path, daily_gb * 1e9, threading.Lock()
        self.rows = []
        if os.path.exists(path):
            with open(path) as f:
                self.rows = [json.loads(x) for x in f if x.strip()]

    def used(self):
        cut = time.time() - 86400
        return sum(r["bytes"] for r in self.rows if r["t"] > cut)

    def total(self):
        return sum(r["bytes"] for r in self.rows)

    def wait(self, need, log=print):
        while self.used() + need > self.limit and self.used() > 0:
            log(f"  过去 24 小时已上传 {self.used() / 1e9:.0f} GB，接近每日上限，等 20 分钟再传")
            time.sleep(1200)

    def add(self, n):
        with self.lock:
            self.rows.append(dict(t=time.time(), bytes=int(n)))
            tmp = "\n".join(json.dumps(r) for r in self.rows) + "\n"
            with open(self.path, "w") as f:
                f.write(tmp)


def pack(files, root, folder, prefix, max_bytes=2 * 10 ** 9, threads=4):
    """把原始文件不压缩地打成若干 tar（每个约 2 GB），直接写到目标文件夹。
    返回 (tar 路径列表, 索引行)。索引带每个文件在 tar 里的偏移，可以不解包直接读。"""
    os.makedirs(folder, exist_ok=True)
    parts, cur, size = [], [], 0
    for f in sorted(files, key=lambda f: f["path"]):
        if cur and size + f["size"] > max_bytes:
            parts.append(cur)
            cur, size = [], 0
        cur.append(f)
        size += f["size"]
    if cur:
        parts.append(cur)

    def one(k):
        name = f"{prefix}-{k:02d}.tar"
        rows = []
        with open(os.path.join(folder, name), "wb", buffering=2 ** 22) as fh, tarfile.open(fileobj=fh, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for f in parts[k]:
                ti = tar.gettarinfo(os.path.join(root, f["path"]), arcname=f["path"])
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                head = len(ti.tobuf(tar.format, tar.encoding, tar.errors))
                off = tar.offset + head
                with open(os.path.join(root, f["path"]), "rb") as src:
                    tar.addfile(ti, src)
                rows.append(dict(path=f["path"], size=f["size"], algo=f["algo"], checksum=f["checksum"], tar=name, offset=off))
        return os.path.join(folder, name), rows

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, range(len(parts))))
    return [r[0] for r in res], [x for r in res for x in r[1]]


def unpack(folder, batch, root, threads=4):
    """从网盘上已有的 tar 取回一批原始文件，省去重新下载。该批没存过或不完整时返回 False。"""
    import pandas as pd
    idx = os.path.join(folder, f"{batch}.files.parquet")
    if not os.path.exists(idx):
        return False
    df = pd.read_parquet(idx)
    if not all(os.path.exists(os.path.join(folder, t)) for t in df["tar"].unique()):
        return False

    def one(name):
        with open(os.path.join(folder, name), "rb") as f:
            for r in df[df["tar"] == name].sort_values("offset").itertuples():
                p = os.path.join(root, r.path)
                os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
                f.seek(r.offset)
                with open(p, "wb") as out:
                    shutil.copyfileobj(_Limited(f, r.size), out, 2 ** 22)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, df["tar"].unique()))
    return True


class _Limited:
    def __init__(self, f, n):
        self.f, self.n = f, n

    def read(self, k=-1):
        b = self.f.read(self.n if k < 0 else min(k, self.n))
        self.n -= len(b)
        return b


def copy(paths, folder, threads=4):
    os.makedirs(folder, exist_ok=True)
    out = [os.path.join(folder, os.path.basename(p)) for p in paths]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda t: shutil.copyfile(*t), zip(paths, out)))
    return out
