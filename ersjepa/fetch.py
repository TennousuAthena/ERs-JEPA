"""并行下载：大文件分段、失败重试、按清单核对大小和校验值。"""
import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .sources import UA

PART = 32 * 2 ** 20
_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(UA)
    return _local.s


def _part(url, fd, a, b, tries=8, shift=0):
    """把 [a, b) 写进文件（文件内位置减去 shift）；断了从断点续。b 为 None 表示下到结尾，返回写入的字节数。"""
    pos, err = a, ""
    for k in range(tries):
        try:
            hd = {} if a == 0 and b is None and pos == 0 else {"Range": f"bytes={pos}-{'' if b is None else b - 1}"}
            with _session().get(url, headers=hd, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and b is None:
                    return pos - a
                if r.status_code not in (200, 206) or (hd and r.status_code == 200 and pos > 0):
                    raise IOError(f"HTTP {r.status_code}")
                for chunk in r.iter_content(2 ** 20):
                    if b is not None:
                        chunk = chunk[:b - pos]
                    os.pwrite(fd, chunk, pos - shift)
                    pos += len(chunk)
                    if b is not None and pos >= b:
                        break
            if b is None or pos >= b:
                return pos - a
            err = "提前结束"
        except (requests.RequestException, IOError) as e:
            err = str(e)[:150]
        time.sleep(min(2 ** k, 60))
    raise IOError(f"下载失败：{err}")


def remote_size(url):
    """服务器上文件的大小（用一个字节的分段请求问）。"""
    with _session().get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=120) as r:
        r.raise_for_status()
        return int(r.headers["Content-Range"].split("/")[1])


def digest(path, algo):
    if algo == "git":
        h = hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    else:
        h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(2 ** 22):
            h.update(chunk)
    return h.hexdigest()


def _have(p, f):
    """本地已有且完整。下载时先写 .part、核对后才改成正式名字；有校验值的这里再核一遍，免得用到中断时留下的残缺文件。"""
    if not os.path.exists(p) or (f["size"] >= 0 and os.path.getsize(p) != f["size"]):
        return False
    if f["algo"] and digest(p, f["algo"]) != f["checksum"]:
        return False
    f["size"] = os.path.getsize(p)                                        # 有的清单不给大小，这里补上
    return True


def _round(files, root, threads):
    """下一轮。每个文件下完立刻核对并改名，中途断了只需补没下完的。返回出错的 [(文件, 原因)]。"""
    jobs, parts, lock = [], [], threading.Lock()
    with ThreadPoolExecutor(min(threads, 8)) as ex:
        have = list(ex.map(lambda f: _have(os.path.join(root, f["path"]), f), files))
    for f, ok in zip(files, have):
        if ok:
            continue
        p, n = os.path.join(root, f["path"]), f["size"]
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        job = dict(f=f, p=p, size=n, err=None, fd=os.open(p + ".part", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644))
        mine = [(job, 0, None)] if n < 0 else [(job, a, min(a + PART, n)) for a in range(0, n, PART)]
        job["left"] = len(mine)
        jobs.append(job)
        parts += mine

    def check(job):
        os.close(job["fd"])
        f, tmp = job["f"], job["p"] + ".part"
        if job["err"] is None and os.path.getsize(tmp) != f["size"]:
            job["err"] = "大小不符"
        if job["err"] is None and f["algo"] and digest(tmp, f["algo"]) != f["checksum"]:
            job["err"] = "校验值不符"
        if job["err"] is None:
            os.replace(tmp, job["p"])
        else:
            os.remove(tmp)
            f["size"] = job["size"]

    def run(job, a, b):
        if job["err"] is None:
            try:
                got = _part(job["f"]["url"], job["fd"], a, b)
                if b is None:
                    job["f"]["size"] = got
            except Exception as e:
                job["err"] = str(e)
        with lock:
            job["left"] -= 1
            last = job["left"] == 0
        if last:
            check(job)

    for job in jobs:
        if not job["left"]:                                               # 空文件，没有内容可下
            check(job)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda t: run(*t), parts))
    return [(j["f"], j["err"]) for j in jobs if j["err"]]


def download(files, root, threads=32, log=print, rounds=3):
    """files：清单子集。本地已有且完整的跳过，没下好的最多再试两轮。返回 (总字节数, 出错的文件列表)。"""
    bad = [(f, "") for f in files]
    for k in range(rounds):
        bad = _round([f for f, _ in bad], root, threads)
        if not bad:
            break
        if k + 1 < rounds:
            log(f"  {len(bad)} 个文件没下好，重试：{bad[0][0]['path']}：{bad[0][1]}")
    errs = [dict(path=f["path"], error=e) for f, e in bad]
    for e in errs:
        log(f"  下载出错 {e['path']}：{e['error']}")
        try:
            os.remove(os.path.join(root, e["path"]))
        except OSError:
            pass
    return sum(max(f["size"], 0) for f in files), errs
