"""快速通道：一个大 zip 里有成千上万条短 WFDB 记录（如 MIMIC-IV-ECG 的 80 万条 10 秒心电）。

不解压到硬盘：主进程读一次 zip 目录，子进程按偏移取数据、解压、核对校验值；形状相同的记录叠在一起处理，滤波器只设计一次。
用的是同一个 preprocess，数值与逐条处理相同，索引格式也相同。

数据集表里 platform 写 zip，ref 写下载地址。原样的 zip 存在 raw/<编号>/；同目录下若有 SHA256SUMS.txt（取自数据的官方页面），逐文件核对。
"""
import hashlib
import json
import os
import re
import shutil
import struct
import threading
import time
import traceback
import zipfile
import zlib

import numpy as np

from . import drive, fetch, store, worker
from .channels import unit_factor
from .preprocess import min_seconds, preprocess
from .readers import Rules
from .run import Dataset

SUMS = "SHA256SUMS.txt"


def entry(fd, e):
    """从 zip 里取一个文件。e = (头偏移, 压缩后大小, 压缩方式, CRC, 原大小)。"""
    off, csize, method, crc, size = e
    h = os.pread(fd, 30, off)
    if h[:4] != b"PK\x03\x04":
        raise ValueError("zip 条目位置不对")
    a, b = struct.unpack("<HH", h[26:30])
    v = os.pread(fd, csize, off + 30 + a + b)
    v = zlib.decompress(v, -15) if method == zipfile.ZIP_DEFLATED else v
    if len(v) != size or zlib.crc32(v) != crc:
        raise ValueError("zip 内容损坏")
    return v


def parse_header(text):
    """WFDB 头文件 → (采样率, 采样点数, [(名字, 单位, 增益, 基线)])。只接受单段、单文件、16 位的常见格式。"""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    p = lines[0].split()
    fs, n = float(re.match(r"[\d.]+", p[2]).group(0)), int(p[3])
    sigs = []
    for l in lines[1:1 + int(p[1])]:
        q = l.split(None, 8)
        m = re.match(r"([-+\d.eE]+)(?:\((-?\d+)\))?(?:/(\S+))?$", q[2])
        if q[1] != "16" or not m:
            raise ValueError(f"不支持的 WFDB 格式：{l[:80]}")
        zero = int(q[4]) if len(q) > 4 else 0
        sigs.append((q[8].strip() if len(q) > 8 else "", m.group(3) or "mV", float(m.group(1)) or 200.0, int(m.group(2)) if m.group(2) else zero))
    return fs, n, sigs


def process_many(task):
    """task：zip uid tmp rules items preview。items 每项为 (记录名, 受试者, 头文件条目, 数据条目, 头校验值, 数据校验值)。"""
    if worker._SIG is None:
        worker._init()
    rules, t0 = Rules(worker._SIG, **task["rules"]), time.time()
    fd, by, failed = os.open(task["zip"], os.O_RDONLY), {}, []
    try:
        for it in task["items"]:
            try:
                h, d = entry(fd, it[2]), entry(fd, it[3])
                for v, want in ((h, it[4]), (d, it[5])):
                    if want and hashlib.sha256(v).hexdigest() != want:
                        raise ValueError("与官方校验值不符")
                fs, n, sigs = parse_header(h.decode("latin-1"))
                x = np.frombuffer(d, "<i2")
                if x.size != n * len(sigs):
                    raise ValueError(f"长度不符：{x.size} != {n} × {len(sigs)}")
                by.setdefault((fs, n, tuple(s[0] for s in sigs), tuple(s[1] for s in sigs)), []).append((it, x.reshape(n, len(sigs)).T, np.array([s[2] for s in sigs]), np.array([s[3] for s in sigs])))
            except Exception as e:
                failed.append(dict(record=it[0], error=f"{type(e).__name__}: {str(e)[:300]}", trace=traceback.format_exc()[-600:]))
        groups, records, previews = [], [], []
        with open(task["tmp"], "wb") as fh:
            for (fs, n, names, units), items in by.items():
                kinds = [rules(c, fs=fs) for c in names]
                unused = [f"{c}||{fs:g}" for c, k in zip(names, kinds) if not k]
                rows = {it[0]: [] for it, *_ in items}
                skipped = []
                for sig in sorted({k for k in kinds if k}):
                    prof, idx = worker._SIG[sig], [i for i, k in enumerate(kinds) if k == sig]
                    if n / fs < min_seconds(prof):
                        skipped.append(dict(signal=sig, n_ch=len(idx), seconds=round(n / fs, 2), why="too_short"))
                        continue
                    fac = [unit_factor(units[i], prof["unit"]) for i in idx]
                    X = np.concatenate([np.where(x[idx] == -32768, np.nan, (x[idx] - b[idx, None]) / g[idx, None] * np.array([f for f, _ in fac])[:, None]) for _, x, g, b in items])      # -32768 在 WFDB 里表示缺失
                    r, C = preprocess(X, fs, prof), len(idx)
                    for k, (it, *_) in enumerate(items):
                        s = slice(k * C, (k + 1) * C)
                        p = dict({q: r[q][s] for q in ("data", "flags", "center", "scale", "flat", "line_rel")}, fs=r["fs"], fs_native=r["fs_native"], line_f0=r["line_f0"],
                                 n_nonfinite=int((~np.isfinite(X[s])).sum()), n_overflow=int((np.abs(r["data"][s]) >= 65000).sum()))
                        off = fh.tell()
                        fh.write(p["data"].tobytes())
                        foff = fh.tell()
                        fh.write(p["flags"].tobytes())
                        rows[it[0]].append(dict(worker.group_row(dict(dataset=task["uid"], record=it[0]), sig, prof, p, [names[i] for i in idx], [u for _, u in fac], n / fs), tmp_offset=off, tmp_flags=foff))
                        if task.get("preview") and k == 0:
                            from .readers import Group
                            g = Group(sig, fs, n, [names[i] for i in idx], [u for _, u in fac], lambda c, a=0, b=None, v=X[s]: v[c, a:b])
                            q = worker._preview(g, p, prof)
                            previews += [dict(q, record=it[0])] if q else []
                for it, *_ in items:
                    groups += rows[it[0]]
                    records.append(worker.record_row(dict(dataset=task["uid"], record=it[0]), it[1], {}, n / fs / 3600 if rows[it[0]] else 0.0, len(rows[it[0]]), it[0] + ".hea", {}, skipped, unused))
        return dict(tmp=task["tmp"], groups=groups, records=records, failed=failed, previews=previews, seconds=time.time() - t0)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {str(e)[:300]}", trace=traceback.format_exc()[-1500:])
    finally:
        os.close(fd)


def listing(path, subject_re, record_re=""):
    """zip 目录 → [(记录名, 受试者, 头文件条目, 数据条目)]，按路径排序；记录名去掉 zip 里最外层的文件夹。"""
    ent = lambda i: (i.header_offset, i.compress_size, i.compress_type, i.CRC, i.file_size)
    with zipfile.ZipFile(path) as z:
        files = {i.filename: i for i in z.infolist() if not i.is_dir()}
    tops = {f.split("/")[0] for f in files}
    cut = len(tops.pop()) + 1 if len(tops) == 1 and all("/" in f for f in files) else 0
    rx, keep, out = re.compile(subject_re) if subject_re else None, re.compile(record_re) if record_re else None, []
    for f in sorted(files):
        if f.endswith(".hea") and f[:-4] + ".dat" in files and (not keep or keep.search(f)):
            rec = f[cut:-4]
            m = rx.search(rec) if rx else None
            out.append((rec, m.group(1) if m else rec, ent(files[f]), ent(files[f[:-4] + ".dat"])))
    return out


def read_sums(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            h, _, p = line.strip().partition(" ")
            out[p.strip().lstrip("*")] = h
    return out


class ZipDataset(Dataset):
    PER_BATCH, PER_TASK = 40000, 250

    def _get_zip(self):
        """本地的 zip：本地没有就从网盘取，网盘也没有就下载。返回 (路径, 网盘上是否已有)。"""
        name = re.sub(r"[?#].*", "", self.ds["ref"]).rstrip("/").split("/")[-1]
        name = name if name.endswith(".zip") else f"{self.uid}.zip"
        p, q = os.path.join(self.local, name), os.path.join(self.raw_dir, name)
        os.makedirs(self.local, exist_ok=True)
        if os.path.exists(q):
            if not os.path.exists(p) or os.path.getsize(p) != os.path.getsize(q):
                t = time.time()
                shutil.copyfile(q, p)
                self.log(f"[{self.uid}] 从网盘取回 zip，{os.path.getsize(p) / 1e9:.1f} GB / {time.time() - t:.0f} s")
            return p, True
        if not os.path.exists(p):
            t = time.time()
            size = fetch.remote_size(self.ds["ref"])
            _, errs = fetch.download([dict(path=name + ".tmp", size=size, url=self.ds["ref"], algo="", checksum="")], self.local, 16, self.log)
            if errs:
                raise RuntimeError(f"zip 下载失败：{errs}")
            os.replace(p + ".tmp", p)
            self.log(f"[{self.uid}] 下载 zip，{size / 1e9:.1f} GB / {time.time() - t:.0f} s")
        return p, False

    def _save_zip(self, p, err):
        try:
            self.quota.wait(os.path.getsize(p), self.log)
            t = time.time()
            os.makedirs(self.raw_dir, exist_ok=True)
            q = os.path.join(self.raw_dir, os.path.basename(p))
            shutil.copyfile(p, q + ".part")
            os.replace(q + ".part", q)
            drive.wait_uploaded([q], self.log)
            self.quota.add(os.path.getsize(p))
            self.log(f"[{self.uid}] 原始 zip 已存到网盘，{os.path.getsize(p) / 1e9:.1f} GB / {time.time() - t:.0f} s")
        except Exception as e:
            err.append(e)

    def _batch(self, name, recs, path, sums, preview):
        os.makedirs(self.tmp, exist_ok=True)
        chunks = [recs[i:i + self.PER_TASK] for i in range(0, len(recs), self.PER_TASK)]
        tasks = [dict(uid=self.uid, zip=path, rules=self.ds["rules"], tmp=os.path.join(self.tmp, f"{k:05d}.part"), preview=preview and k % max(len(chunks) // 4, 1) == 0,
                      items=[(*r, sums.get(r[0] + ".hea"), sums.get(r[0] + ".dat")) for r in c]) for k, c in enumerate(chunks)]
        w, failed, previews, empty = store.BatchWriter(self.out, name), [], [], 0
        for t, r in self.pool.map(tasks, self.log, process_many):
            if "error" in r:                                              # 整组失败：记下每条
                failed += [dict(record=i[0], error=r["error"], trace=r.get("trace", "")) for i in t["items"]]
                continue
            w.add_many(r["tmp"], r["groups"], r["records"])
            failed += r["failed"]
            empty += sum(x["n_groups"] == 0 for x in r["records"])
            previews += [dict(q, raw=q["raw"].tolist(), out=q["out"].tolist(), raw_psd=[v.tolist() for v in q["raw_psd"]], out_psd=[v.tolist() for v in q["out_psd"]]) for q in r["previews"]]
        return w.close(), failed, previews, empty

    def run(self):
        if self.finished():
            return True
        path, saved = self._get_zip()
        recs = listing(path, self.ds.get("subject_re"), self.ds.get("record_re"))
        names = [f"b{k + 1:04d}" for k in range(-(-len(recs) // self.PER_BATCH))]
        pl = dict(uid=self.uid, platform="zip", ref=self.ds["ref"], made=time.strftime("%F %T"), records=len(recs), subjects=len({r[1] for r in recs}), bytes=os.path.getsize(path), skipped={},
                  common=[], batches=[dict(name=n) for n in names])
        os.makedirs(self.state, exist_ok=True)
        with open(os.path.join(self.state, "plan.json"), "w", encoding="utf-8") as f:
            json.dump(pl, f, ensure_ascii=False)
        s = os.path.join(self.raw_dir, SUMS)
        sums = read_sums(s) if os.path.exists(s) else {}
        self.log(f"[{self.uid}] {self.ds.get('name', '')[:50]}：{len(recs)} 条记录，{pl['subjects']} 人，zip {pl['bytes'] / 1e9:.1f} GB，{len(names)} 批，已完成 {len(self.done())}；"
                 + (f"官方校验值 {len(sums)} 条，缺 {sum(r[0] + '.dat' not in sums for r in recs)}" if sums else "没有官方校验值"))
        err, saver = [], None
        if not saved and not self.a.no_raw:
            saver = threading.Thread(target=self._save_zip, args=(path, err), daemon=True)
            saver.start()
        up = None
        for k, name in enumerate(names):
            if name in self.done():
                continue
            t = time.time()
            shards, failed, previews, empty = self._batch(name, recs[k * self.PER_BATCH:(k + 1) * self.PER_BATCH], path, sums, k % max(len(names) // 6, 1) == 0)
            j = dict(name=name, n=min(self.PER_BATCH, len(recs) - k * self.PER_BATCH), shards=shards, failed=failed, previews=previews, empty=empty, pr_s=time.time() - t)
            if up:
                up.join()
            if err:
                raise err[0]
            up = threading.Thread(target=self._ship, args=(j, err), daemon=True)
            up.start()
        for t in (up, saver):
            if t:
                t.join()
        if err:
            raise err[0]
        self.finish(pl)
        shutil.rmtree(self.local, ignore_errors=True)
        return True

    def _ship(self, j, err):
        try:
            t = time.time()
            size = sum(os.path.getsize(p) for p in j["shards"])
            self.quota.wait(size, self.log)
            paths = drive.copy(j["shards"], self.proc_dir)
            for p in j["shards"]:
                os.remove(p)
            if j["previews"]:
                import pandas as pd
                p = os.path.join(self.state, f"{j['name']}.preview.parquet")
                pd.DataFrame(j["previews"]).to_parquet(p, index=False)
                paths.append(p)
            drive.wait_uploaded(paths, self.log)
            self.quota.add(size)
            mark = dict(batch=j["name"], records=j["n"], failed=j["failed"], empty=j["empty"], download_errors=[], raw_bytes=0, out_bytes=size, download_s=0, process_s=round(j["pr_s"], 1),
                        upload_s=round(time.time() - t, 1), code=worker.__version__, at=time.strftime("%F %T"))
            with open(os.path.join(self.state, f"{j['name']}.json"), "w", encoding="utf-8") as f:
                json.dump(mark, f, ensure_ascii=False, default=str)
            self.log(f"[{self.uid}] {j['name']} 完成：{j['n']} 条，失败 {len(j['failed'])}，空 {j['empty']}；处理 {j['pr_s']:.0f} s，上传 {size / 1e9:.1f} GB / {time.time() - t:.0f} s，24 小时内已传 {self.quota.used() / 1e9:.0f} GB")
        except Exception as e:
            err.append(e)
