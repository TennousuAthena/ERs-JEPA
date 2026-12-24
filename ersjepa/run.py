"""主流程：下载 → 预处理 → 存谷歌网盘，三条线并行，按批断点续跑。

  python -m ersjepa.run --root /content/drive/MyDrive/ERs-JEPA --datasets .../datasets.csv
  python -m ersjepa.run ... --only eegmmidb,ptbxl         只跑指定数据集
  python -m ersjepa.run ... --sample 3 --out /content/s   每个数据集只抽 3 条记录看效果，不存原始数据

网盘上的目录：
  raw/<编号>/        原始文件，按批打成不压缩的 tar；files.parquet 是索引
  processed/<编号>/  分片和索引（见 store.py）
  state/<编号>/      批次计划和完成标记，断了从没完成的批次接着跑
  reports/           每个数据集的质量数字和前后对比图
  loaders/           不规则来源的读取脚本（见 loader.py）
"""
import argparse
import json
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import pandas as pd

from . import __version__, drive, fetch, loader, plan, report, sources, store, worker


class Log:
    def __init__(self, path):
        self.path, self.lock, self.last = path, threading.Lock(), time.time()
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, *a):
        line = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        with self.lock:
            self.last = time.time()
            print(line, flush=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class Pool:
    """子进程池。进程被系统杀掉（多半是内存不够）时减半重建，未完成的记录重跑；单进程仍被杀的那条记为失败。"""

    def __init__(self, n):
        self.n, self.ex = n, None

    def _open(self, n):
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = "1"                                           # 子进程启动时继承；一个核一个进程，不再各自开多线程
        self.ex = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=worker._init, max_tasks_per_child=400)

    def _reset(self):
        if self.ex:
            self.ex.shutdown(wait=False, cancel_futures=True)
        self.ex = None

    def map(self, tasks, log, fn=worker.process):
        left, n = list(tasks), self.n
        while left and n > 1:
            if self.ex is None:
                self._open(n)
            futs = {self.ex.submit(fn, t): t for t in left}
            left = []
            for f in as_completed(futs):
                try:
                    r = f.result()
                except BrokenProcessPool:
                    left.append(futs[f])
                    continue
                yield futs[f], r
            if left:
                self._reset()
                n //= 2
                log(f"  子进程中断，剩 {len(left)} 条，改用 {max(n, 1)} 个进程重跑")
        for t in left:                                                    # 只剩一个进程：逐条跑，能确定是哪条拖垮的
            if self.ex is None:
                self._open(1)
            try:
                yield t, self.ex.submit(fn, t).result()
            except BrokenProcessPool:
                self._reset()
                yield t, dict(dataset=t["uid"], record=t.get("rec", ""), error="进程被系统终止（可能内存不足）", trace="", seconds=0)
        if n <= 1:
            self._reset()                                                 # 下一批恢复成满额进程

    def close(self):
        if self.ex:
            self.ex.shutdown(wait=False, cancel_futures=True)


THREADS = dict(zenodo=8, figshare=8, osf=4, github=8)                     # 这些网站连接开多了会限速或拒绝


def folder_bytes(path):
    n = 0
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                n += os.path.getsize(os.path.join(d, f))
            except OSError:                                               # 刚被删掉或改名
                pass
    return n


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


class Dataset:
    def __init__(self, ds, a, log, pool, quota):
        self.ds, self.a, self.log, self.pool, self.quota = ds, a, log, pool, quota
        self.uid = ds["uid"]
        self.local = os.path.join(a.work, self.uid)
        self.src = os.path.join(self.local, "raw")
        self.tmp = os.path.join(self.local, "tmp")
        self.out = os.path.join(self.local, "out")
        self.state = os.path.join(a.root, "state", self.uid)
        self.raw_dir = os.path.join(a.root, "raw", self.uid)
        self.proc_dir = os.path.join(a.root, "processed", self.uid)
        self.stop = threading.Event()
        self.error = None
        self.step = "还没开始处理"
        self.threads = min(a.threads, THREADS.get(ds.get("platform"), 10 ** 6)) if hasattr(a, "threads") else 8
        self.loader = None
        if ds.get("layout") == "custom":                                  # 复制到本地再用，子进程不用反复读网盘
            self.loader = os.path.join(a.work, "loaders", ds["loader"])
            os.makedirs(os.path.dirname(self.loader), exist_ok=True)
            shutil.copyfile(os.path.join(a.root, "loaders", ds["loader"]), self.loader)

    # ---------- 计划 ----------
    def make_plan(self):
        p = os.path.join(self.state, "plan.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        files = sources.list_files(self.ds["platform"], self.ds["ref"])
        keep, skipped = plan.select(files, self.ds)
        common, us = plan.units(keep, self.ds)
        if not us:
            raise RuntimeError(f"没有找到可处理的记录（清单 {len(files)} 个文件）")
        bs = plan.batches(us, self.a.batch_gb * 1e9)
        pl = dict(uid=self.uid, platform=self.ds["platform"], ref=self.ds["ref"], made=time.strftime("%F %T"), n_files=len(files), skipped=skipped,
                  records=len(us), subjects=len({u["subject"] for u in us}), bytes=sum(u["bytes"] for u in us) + sum(max(f["size"], 0) for f in common),
                  common=common, batches=[dict(name=f"b{k + 1:04d}", units=b) for k, b in enumerate(bs)])
        if not self.a.sample:
            os.makedirs(self.state, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(pl, f, ensure_ascii=False)
        return pl

    def done(self):
        return {f[:-5] for f in os.listdir(self.state) if f.startswith("b") and f.endswith(".json")} if os.path.isdir(self.state) else set()

    def tasks(self, units, per_file=0):
        """每条记录一个任务，返回 (任务, 出错的文件)。不规则来源的一个原始文件里可能有很多条，由读取脚本列出来；per_file 限制每个文件取几条（抽样用）。"""
        os.makedirs(self.tmp, exist_ok=True)
        todo, failed = [], []
        for u in units:
            if not self.loader:
                todo.append((u["rec"], None))
                continue
            path = os.path.join(self.src, u["rec"])
            try:
                its = loader.load(self.loader).items(path, path + ".d")
                if per_file and len(its) > per_file:
                    its = [its[int((k + 0.5) * len(its) / per_file)] for k in range(per_file)]
                todo += [(u["rec"], it) for it in its]
            except Exception as e:
                failed.append(dict(record=u["rec"], error=f"{type(e).__name__}: {str(e)[:300]}", trace=traceback.format_exc()[-1500:]))
        step = max(1, len(todo) // 4)
        return [dict(root=self.src, rec=rec, item=it, loader=self.loader, layout=self.ds["layout"], uid=self.uid, tmp=os.path.join(self.tmp, f"{k:06d}.part"), rules=self.ds["rules"],
                     subject_re=self.ds.get("subject_re"), preview=bool(self.a.sample) or k % step == 0) for k, (rec, it) in enumerate(todo)], failed

    # ---------- 三条线 ----------
    def _guard(self, fn, *q):
        def run():
            try:
                fn(*q)
            except Exception as e:
                self.error = self.error or e
                self.log(f"[{self.uid}] {fn.__name__} 出错：{traceback.format_exc()[-1200:]}")
                self.stop.set()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def _put(self, q, x):
        while not self.stop.is_set():
            try:
                return q.put(x, timeout=5)
            except queue.Full:
                pass

    def _take(self, q):
        while not self.stop.is_set():
            try:
                return q.get(timeout=5)
            except queue.Empty:
                pass

    def _download(self, todo, q):
        for b in todo:
            files = [f for u in b["units"] for f in u["files"]]
            need = sum(max(f["size"], 0) for f in files) / 1e9
            warned = 0
            while free_gb(self.a.work) < need * 1.8 + self.a.reserve_gb and not self.stop.is_set():
                if time.time() - warned > 600:
                    self.log(f"[{self.uid}] 本地硬盘剩 {free_gb(self.a.work):.0f} GB，等前面的批次传完")
                    warned = time.time()
                time.sleep(10)
            t = time.time()
            have = drive.unpack(self.raw_dir, b["name"], self.src)            # 原始文件已在网盘上：直接取回，不重新下载
            n, errs = (sum(max(f["size"], 0) for f in files), []) if have else fetch.download(files, self.src, self.threads, self.log)
            dt = max(time.time() - t, 1e-3)
            self._put(q, dict(b=b, files=files, bytes=n, errs=errs, dl_s=dt, have_raw=have))
            if self.stop.is_set():
                return
        self._put(q, None)

    def _upload(self, q):
        while True:
            j = self._take(q)
            if j is None:
                return
            t = time.time()
            bad = {e["path"] for e in j["errs"]}
            good = [f for f in j["files"] if f["path"] not in bad]
            save_raw = not (self.a.no_raw or j["have_raw"])
            out_size = sum(os.path.getsize(p) for p in j["shards"])
            size = out_size + (sum(f["size"] for f in good) if save_raw else 0)
            self.quota.wait(size, self.log)
            paths, rows = drive.pack(good, self.src, self.raw_dir, j["b"]["name"]) if save_raw else ([], [])
            if rows:
                idx = os.path.join(self.raw_dir, f"{j['b']['name']}.files.parquet")
                pd.DataFrame(rows).to_parquet(idx, index=False)
                paths.append(idx)
            paths += drive.copy(j["shards"], self.proc_dir)
            if j["previews"]:
                p = os.path.join(self.state, f"{j['b']['name']}.preview.parquet")
                pd.DataFrame(j["previews"]).to_parquet(p, index=False)
                paths.append(p)
            for f in good:                                                # 原始文件已写进网盘缓存，本地的可以删
                shutil.rmtree(os.path.join(self.src, f["path"]) + ".d", ignore_errors=True)
                if not f["path"].endswith((".tsv", ".json", ".csv")):
                    try:
                        os.remove(os.path.join(self.src, f["path"]))
                    except OSError:
                        pass
            for p in j["shards"]:
                os.remove(p)
            drive.wait_uploaded(paths, self.log)
            self.quota.add(size)
            mark = dict(batch=j["b"]["name"], records=j["n"], failed=j["failed"], empty=j["empty"], download_errors=j["errs"], raw_bytes=j["bytes"], out_bytes=out_size,
                        download_s=round(j["dl_s"], 1), process_s=round(j["pr_s"], 1), upload_s=round(time.time() - t, 1), code=__version__, at=time.strftime("%F %T"))
            with open(os.path.join(self.state, f"{j['b']['name']}.json"), "w", encoding="utf-8") as f:
                json.dump(mark, f, ensure_ascii=False, default=str)
            self.log(f"[{self.uid}] {j['b']['name']} 完成：{j['n']} 条，失败 {len(j['failed'])}，空 {j['empty']}；下载 {j['bytes'] / 1e9:.1f} GB / {j['dl_s']:.0f} s，处理 {j['pr_s']:.0f} s，"
                     f"上传 {size / 1e9:.1f} GB / {time.time() - t:.0f} s；本地剩 {free_gb(self.a.work):.0f} GB，24 小时内已传 {self.quota.used() / 1e9:.0f} GB")

    def _process(self, name, units, folder, per_file=0):
        w = store.BatchWriter(folder, name)
        tasks, failed = self.tasks(units, per_file)
        previews, empty = [], 0
        for k, (t, r) in enumerate(self.pool.map(tasks, self.log)):
            self.step = f"{name} 已处理 {k + 1}/{len(tasks)} 条"
            if "error" in r:
                failed.append({k: r.get(k) for k in ("record", "error", "trace")})
                continue
            w.add(r["tmp"], r["groups"], r["meta"], r["events"])
            empty += bool(r["empty"])
            previews += [dict(q, record=r["record"], raw=q["raw"].tolist(), out=q["out"].tolist(), raw_psd=[v.tolist() for v in q["raw_psd"]], out_psd=[v.tolist() for v in q["out_psd"]])
                         for q in r["previews"]]
        for e in failed[:5]:
            self.log(f"[{self.uid}]   处理失败 {e['record']}：{e['error']}")
        if empty > 0.5 * max(len(tasks), 1):
            self.log(f"[{self.uid}]   注意：{empty}/{len(tasks)} 条没有可处理的信号（通道名认不出或记录太短）")
        return w.close(), failed, previews, empty, len(tasks)

    # ---------- 入口 ----------
    def reset(self):
        """丢掉处理结果和完成标记，保留计划和原始文件：下次运行会从网盘上的原始 tar 重新处理。"""
        if os.path.isdir(self.state):
            for f in os.listdir(self.state):
                if f.startswith("b") or f == "finished.json":
                    os.remove(os.path.join(self.state, f))
        shutil.rmtree(self.proc_dir, ignore_errors=True)

    def older_than(self, version):
        """是否有批次是用更旧的代码处理的。做完的只看 finished.json，没做完的逐批看。"""
        ver = lambda s: tuple(int(k) for k in re.findall(r"\d+", s or "0"))
        if not os.path.isdir(self.state):
            return False
        fs = os.listdir(self.state)
        marks = ["finished.json"] if "finished.json" in fs else [f for f in fs if f.startswith("b") and f.endswith(".json")]
        for m in marks:
            with open(os.path.join(self.state, m), encoding="utf-8") as f:
                if ver(json.load(f).get("code")) < ver(version):
                    return True
        return False

    def finished(self):
        """已全部完成（质量报告也出了）的数据集，重启后直接跳过。"""
        return os.path.exists(os.path.join(self.state, "finished.json"))

    def _watch(self, over, quiet=600, tick=30, gap=10):
        """十分钟没有新日志就报一次进度。来源限速时一批要下几个小时，没有这一行分不清是慢还是卡死。"""
        while not over.wait(tick):
            if time.time() - self.log.last < quiet:
                continue
            a, t = folder_bytes(self.src), time.time()
            if over.wait(gap):
                return
            b = folder_bytes(self.src)
            self.log(f"[{self.uid}] 还在跑：本地原始文件 {b / 1e9:.2f} GB，{(b - a) / 1e6 / (time.time() - t):+.2f} MB/s；{self.step}")

    def run(self):
        if self.finished():
            return True
        over = threading.Event()
        threading.Thread(target=self._watch, args=(over,), daemon=True).start()
        try:
            return self._run()
        finally:
            over.set()

    def _run(self):
        pl = self.make_plan()
        done = self.done()
        todo = [b for b in pl["batches"] if b["name"] not in done][: self.a.max_batches or None]
        self.log(f"[{self.uid}] {self.ds.get('name', '')[:50]}：{pl['records']} 条记录，{pl['subjects']} 人，{pl['bytes'] / 1e9:.1f} GB，{len(pl['batches'])} 批，已完成 {len(done)}")
        if todo:
            errs = [] if drive.unpack(self.raw_dir, "common", self.src) else fetch.download(pl["common"], self.src, self.threads, self.log)[1]
            if not self.a.no_raw and not os.path.exists(os.path.join(self.state, "common.json")) and pl["common"]:
                bad = {e["path"] for e in errs}
                paths, rows = drive.pack([f for f in pl["common"] if f["path"] not in bad], self.src, self.raw_dir, "common")
                pd.DataFrame(rows).to_parquet(os.path.join(self.raw_dir, "common.files.parquet"), index=False)
                drive.wait_uploaded(paths, self.log)
                with open(os.path.join(self.state, "common.json"), "w") as f:
                    json.dump(dict(files=len(rows)), f)
            q1, q2 = queue.Queue(1), queue.Queue(1)
            down, up = self._guard(self._download, todo, q1), self._guard(self._upload, q2)
            while not self.stop.is_set():
                j = self._take(q1)
                if j is None:
                    break
                t = time.time()
                bad = {e["path"] for e in j["errs"]}
                units = [u for u in j["b"]["units"] if u["rec"] not in bad]
                shards, failed, previews, empty, n = self._process(j["b"]["name"], units, self.out)
                self._put(q2, dict(j, shards=shards, failed=failed, previews=previews, empty=empty, n=n, pr_s=time.time() - t))
            self._put(q2, None)
            down.join()
            up.join()
            if self.error:
                raise RuntimeError(f"{self.uid} 中断：{self.error}")
        left = [b["name"] for b in pl["batches"] if b["name"] not in self.done()]
        if not left:
            self.finish(pl)
        shutil.rmtree(self.local, ignore_errors=True)
        return not left

    def finish(self, pl):
        store.merge_index(self.proc_dir)
        idx = sorted(f for f in os.listdir(self.raw_dir) if f.endswith(".files.parquet")) if os.path.isdir(self.raw_dir) else []
        if idx:
            pd.concat([pd.read_parquet(os.path.join(self.raw_dir, f)) for f in idx], ignore_index=True).to_parquet(os.path.join(self.raw_dir, "files.parquet"), index=False)
        errors, previews = [], []
        for b in pl["batches"]:
            with open(os.path.join(self.state, f"{b['name']}.json"), encoding="utf-8") as f:
                errors += json.load(f)["failed"]
            p = os.path.join(self.state, f"{b['name']}.preview.parquet")
            if os.path.exists(p):
                previews += pd.read_parquet(p).to_dict("records")
        s = store.Store(self.proc_dir)
        r = report.write(os.path.join(self.a.root, "reports"), self.uid, self.ds.get("name", ""), s.groups, s.records, errors, previews,
                         dict(raw_gb=round(pl["bytes"] / 1e9, 2), skipped=pl["skipped"], finished=time.strftime("%F %T"), code=__version__))
        with open(os.path.join(self.state, "finished.json"), "w") as f:
            json.dump(dict(at=time.strftime("%F %T"), code=__version__), f)
        self.log(f"[{self.uid}] 全部完成：{r['records']} 条，{r['subjects']} 人，{r.get('hours', 0)} 小时，失败 {r['failed']}，空 {r.get('empty', 0)}")

    def sample(self, n, folder):
        """抽 n 条（跨受试者、大小居中）处理并出图，用来先看效果。最小的文件常常是残段，不能代表整套数据。"""
        pl = self.make_plan()
        us = [u for b in pl["batches"] for u in b["units"]]
        first = {}
        for u in sorted(us, key=lambda u: u["bytes"]):
            first.setdefault(u["subject"], u)
        cand = sorted(first.values(), key=lambda u: u["bytes"])
        mid = [cand[i] for i in sorted({round((0.25 + 0.5 * x / max(n - 1, 1)) * (len(cand) - 1)) for x in range(n)})] if len(cand) >= n else (cand + [u for u in us if u not in cand])[:n]
        files = pl["common"] + [f for u in mid for f in u["files"]]
        t = time.time()
        size, errs = fetch.download(files, self.src, self.threads, self.log)
        dl = time.time() - t
        shards, failed, previews, _, n_rec = self._process("b0001", mid, os.path.join(folder, self.uid), -(-n // max(len(mid), 1)))
        s = store.Store(os.path.join(folder, self.uid))
        r = report.write(os.path.join(folder, "reports"), self.uid, self.ds.get("name", ""), s.groups, s.records, failed, previews,
                         dict(total_gb=round(pl["bytes"] / 1e9, 2), total_records=pl["records"], total_subjects=pl["subjects"], skipped=pl["skipped"]))
        self.log(f"[{self.uid}] 抽样 {n_rec} 条，下载 {size / 1e6:.0f} MB / {dl:.0f} s，处理 {time.time() - t - dl:.0f} s：" +
                 "；".join(f"{k} {v['records']} 组 {v['channels_median']:.0f} 通道 {v['fs_native']} Hz 峰值 {v['peak_median']} 标记 {v['flagged_windows_pct']}%" for k, v in r["signals"].items()) +
                 (f"；失败 {len(failed)}" if failed else "") + (f"；空 {r.get('empty')}" if r.get("empty") else ""))
        shutil.rmtree(self.local, ignore_errors=True)
        return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="网盘上的项目文件夹")
    p.add_argument("--datasets", help="数据集表，默认 <root>/datasets.csv")
    p.add_argument("--work", default="/content/work", help="本地临时目录")
    p.add_argument("--only", default="", help="只跑这些编号，逗号分隔")
    p.add_argument("--skip", default="", help="跳过这些编号")
    p.add_argument("--sample", type=int, default=0, help="每个数据集只抽 N 条看效果")
    p.add_argument("--out", default="/content/samples", help="抽样结果的位置")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--threads", type=int, default=32, help="下载线程数")
    p.add_argument("--batch-gb", type=float, default=8)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--reserve-gb", type=float, default=40)
    p.add_argument("--daily-gb", type=float, default=720)
    p.add_argument("--no-raw", action="store_true", help="不把原始文件存到网盘")
    p.add_argument("--redo", action="store_true", help="重新处理 --only 指定的数据集（用网盘上已有的原始文件）")
    p.add_argument("--min-code", default="", help="低于这个版本的代码处理过的数据集，用网盘上的原始文件重新处理，如 0.5.0")
    p.add_argument("--stop-file", default="/content/restart", help="出现这个文件时，做完手上的数据集就退出（退出码 75），便于换代码重启")
    a = p.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    log = Log(os.path.join(a.out if a.sample else a.root, "logs", time.strftime("run_%m%d_%H%M%S.log")))
    dss = plan.load_datasets(a.datasets or os.path.join(a.root, "datasets.csv"))
    only, skip = set(filter(None, a.only.split(","))), set(filter(None, a.skip.split(",")))
    dss = [d for d in dss if (not only or d["uid"] in only) and d["uid"] not in skip]
    pool = Pool(a.workers)
    quota = None
    if not a.sample:
        os.makedirs(os.path.join(a.root, "state"), exist_ok=True)
        quota = drive.Quota(os.path.join(a.root, "state", "uploads.jsonl"), a.daily_gb)

    from .bigzip import ZipDataset

    def one_pass(todo, redo):
        bad = []
        for d in todo:
            if not a.sample and os.path.exists(a.stop_file):
                os.remove(a.stop_file)
                pool.close()
                log("收到重启要求，退出")
                raise SystemExit(75)
            try:
                x = (ZipDataset if d["platform"] == "zip" else Dataset)(d, a, log, pool, quota)
                if redo or (a.min_code and not a.sample and x.older_than(a.min_code)):
                    x.reset()
                x.sample(a.sample, a.out) if a.sample else x.run()
            except Exception as e:
                bad.append(d["uid"])
                log(f"[{d['uid']}] 跳过：{type(e).__name__}: {str(e)[:300]}")
                shutil.rmtree(os.path.join(a.work, d["uid"]), ignore_errors=True)
        return bad

    bad = one_pass(dss, a.redo and only)
    if bad and not a.sample:                                              # 网络之类的临时问题：最后再试一遍
        log(f"重试 {bad}")
        bad = one_pass([d for d in dss if d["uid"] in bad], False)
    pool.close()
    log(f"结束：{len(dss) - len(bad)} 个数据集正常，{len(bad)} 个有问题 {bad}")


if __name__ == "__main__":
    sys.exit(main())
