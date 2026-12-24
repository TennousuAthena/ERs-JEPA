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


def download(files, root, threads=32, log=print):
    """files：清单子集。已存在且大小相符的跳过。返回 (总字节数, 出错的文件列表)。"""
    todo, parts = [], []
    for f in files:
        p = os.path.join(root, f["path"])
        if f["size"] >= 0 and os.path.exists(p) and os.path.getsize(p) == f["size"]:
            continue
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        job = dict(f=f, p=p, fd=fd, err=None)
        todo.append(job)
        n = f["size"]
        parts += [(job, 0, None)] if n < 0 else [(job, a, min(a + PART, n)) for a in range(0, n, PART)]

    def run(job, a, b):
        if job["err"] is None:
            try:
                got = _part(job["f"]["url"], job["fd"], a, b)
                if b is None:
                    job["f"]["size"] = got
            except Exception as e:
                job["err"] = str(e)

    def check(job):
        os.close(job["fd"])
        f = job["f"]
        if job["err"] is None and os.path.getsize(job["p"]) != f["size"]:
            job["err"] = "大小不符"
        if job["err"] is None and f["algo"] and digest(job["p"], f["algo"]) != f["checksum"]:
            job["err"] = "校验值不符"

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda t: run(*t), parts))
    with ThreadPoolExecutor(min(threads, 8)) as ex:
        list(ex.map(check, todo))
    errs = [dict(path=j["f"]["path"], error=j["err"]) for j in todo if j["err"]]
    for e in errs:
        log(f"  下载出错 {e['path']}：{e['error']}")
        try:
            os.remove(os.path.join(root, e["path"]))
        except OSError:
            pass
    return sum(max(f["size"], 0) for f in files), errs
