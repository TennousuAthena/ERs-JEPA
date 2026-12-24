"""慢速大文件：分段下载并存到网盘，断了接着下。用于没有云端镜像、单连接很慢的来源。

  python -m ersjepa.slowget --url <地址> --out <网盘文件夹> --name x.zip
分段文件按序拼接就是原文件：cat x.zip.part-* > x.zip。PartFile 可以不拼接直接随机读，交给 zipfile。
"""
import argparse
import glob
import io
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from . import drive, fetch
from .sources import S


def total_size(url):
    r = S.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=120)
    r.raise_for_status()
    return int(r.headers["Content-Range"].split("/")[1])


def run(url, out, name, part_mb=512, threads=8, work="/content/slowget", log=print):
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    size, step = total_size(url), part_mb * 2 ** 20
    n = -(-size // step)
    for k in range(n):
        a, b = k * step, min((k + 1) * step, size)
        dst = os.path.join(out, f"{name}.part-{k:04d}")
        if os.path.exists(dst) and os.path.getsize(dst) == b - a:
            continue
        tmp, t = os.path.join(work, f"{name}.{k}"), time.time()
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        chunk = 8 * 2 ** 20
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda s: fetch._part(url, fd, s, min(s + chunk, b), shift=a), range(a, b, chunk)))
        os.close(fd)
        shutil.copyfile(tmp, dst)
        os.remove(tmp)
        drive.wait_uploaded([dst], log)
        dt = time.time() - t
        log(f"{time.strftime('%m-%d %H:%M:%S')} {name} {k + 1}/{n} 段，{(b - a) / 1e6 / dt:.2f} MB/s，预计还要 {(n - k - 1) * dt / 3600:.1f} 小时")
    log(f"{name} 下载完成，{size / 1e9:.1f} GB，{n} 段")


class PartFile(io.RawIOBase):
    """把分段文件当成一个可随机读的大文件。"""

    def __init__(self, folder, name):
        self.parts = sorted(glob.glob(os.path.join(folder, f"{name}.part-*")))
        self.sizes = [os.path.getsize(p) for p in self.parts]
        self.step, self.size, self.pos = self.sizes[0], sum(self.sizes), 0
        self.fhs = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        k, o = divmod(self.pos, self.step)
        if k not in self.fhs:
            self.fhs[k] = open(self.parts[k], "rb")
        self.fhs[k].seek(o)
        b = self.fhs[k].read(min(len(buf), self.sizes[k] - o))
        buf[:len(b)] = b
        self.pos += len(b)
        return len(b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--part-mb", type=int, default=512)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    run(a.url, a.out, a.name, a.part_mb, a.threads, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
