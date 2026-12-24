"""下载：断点续传、残缺文件不混进来、清单不给大小的来源；以及从下载到存盘的整条流程。"""
import hashlib
import http.server
import os
import re
import threading
import time
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ersjepa import fetch, run, sources, store
from test_io import write_edf


@pytest.fixture
def server(monkeypatch):
    """支持分段请求的本地文件服务器：data[路径] = 内容，hits 记录被请求过的路径。"""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = urllib.parse.unquote(self.path)
            self.server.hits.append(path)
            b = self.server.data[path]
            m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
            body = b[int(m[1]):int(m[2]) + 1 if m[2] else None] if m else b
            self.send_response(206 if m else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(k, "127.0.0.1")
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.data, s.hits, s.url = {}, [], f"http://127.0.0.1:{s.server_port}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def item(server, path, b, size=True, good=True):
    server.data["/" + path] = b
    return dict(path=path, size=len(b) if size else -1, url=f"{server.url}/{path}", algo="sha256", checksum=hashlib.sha256(b if good else b + b"x").hexdigest())


def test_resume_and_leftovers(tmp_path, server, monkeypatch):
    monkeypatch.setattr(fetch, "PART", 1000)
    rng = np.random.default_rng(0)
    b = {k: rng.bytes(3500) for k in ("done", "holes", "new", "nosize", "nosize_done")}
    files = [item(server, k + ".bin", v, size=not k.startswith("nosize")) for k, v in b.items()] + [item(server, "d/empty.bin", b"")]
    (tmp_path / "done.bin").write_bytes(b["done"])
    (tmp_path / "nosize_done.bin").write_bytes(b["nosize_done"])
    (tmp_path / "holes.bin").write_bytes(bytes(2000) + b["holes"][2000:])            # 中断留下的：大小对，前面是空洞
    size, errs = fetch.download(files, str(tmp_path), 4, lambda *a: None)
    assert not errs and size == 3500 * 5 and [f["size"] for f in files] == [3500] * 5 + [0]
    assert all((tmp_path / (k + ".bin")).read_bytes() == v for k, v in b.items()) and (tmp_path / "d" / "empty.bin").read_bytes() == b""
    assert set(server.hits) == {"/holes.bin", "/new.bin", "/nosize.bin"} and not list(tmp_path.rglob("*.part"))


def test_bad_checksum_is_reported_and_removed(tmp_path, server):
    files = [item(server, "ok.bin", b"1" * 50), item(server, "bad.bin", b"2" * 50, good=False), item(server, "bad2.bin", b"3" * 50, size=False, good=False)]
    _, errs = fetch.download(files, str(tmp_path), 4, lambda *a: None)
    assert {e["path"]: e["error"] for e in errs} == {"bad.bin": "校验值不符", "bad2.bin": "校验值不符"}
    assert [p.name for p in tmp_path.iterdir()] == ["ok.bin"] and server.hits.count("/bad.bin") == 3 and files[2]["size"] == -1


def test_pipeline_from_a_source_without_sizes(tmp_path, server, monkeypatch):
    """清单没有文件大小的来源：下载、处理、打包、存盘；上次中断时已经下好的不重复下，只下了一半的重下。"""
    rng = np.random.default_rng(1)
    src, root, raw = tmp_path / "src", tmp_path / "root", tmp_path / "work" / "T" / "raw"
    for d in (src, root, raw):
        d.mkdir(parents=True)
    for k in range(3):
        write_edf(str(src / f"S{k}_n1.edf"), [("EEG C3-M2", "uV", -300, 300, 200, rng.integers(-9000, 9000, 200 * 20))])
    files = [item(server, p.name, p.read_bytes(), size=False) for p in sorted(src.iterdir())]
    monkeypatch.setitem(sources.PLATFORMS, "physionet", lambda ref: [dict(f) for f in files])
    pd.DataFrame([dict(uid="T", name="t", platform="physionet", ref="t/1.0", layout="edf", order="1", signal_map="", name_map="", include="", exclude="", record_re="",
                       subject_re=r"(S\d+)", gb="1")]).to_csv(root / "datasets.csv", index=False)
    (raw / files[0]["path"]).write_bytes(server.data["/" + files[0]["path"]])
    (raw / files[1]["path"]).write_bytes(b"half")
    run.main(["--root", str(root), "--work", str(tmp_path / "work"), "--workers", "2", "--reserve-gb", "0", "--stop-file", str(tmp_path / "none")])
    assert sorted(server.hits) == ["/" + f["path"] for f in files[1:]]
    s = store.Store(str(root / "processed" / "T"))
    assert len(s.records) == 3 and (s.records.n_groups == 1).all() and (root / "state" / "T" / "finished.json").exists()
    idx = pd.read_parquet(root / "raw" / "T" / "files.parquet")
    assert dict(zip(idx["path"], idx["size"])) == {f["path"]: len(server.data["/" + f["path"]]) for f in files}


def test_quiet_runs_report_progress(tmp_path):
    log = run.Log(str(tmp_path / "logs" / "a.log"))
    d = run.Dataset(dict(uid="T"), SimpleNamespace(work=str(tmp_path), root=str(tmp_path)), log, None, None)
    (tmp_path / "T" / "raw").mkdir(parents=True)
    over = threading.Event()
    t = threading.Thread(target=d._watch, args=(over, 0.2, 0.05, 0.05))
    t.start()
    end = time.time() + 10
    while time.time() < end and not os.path.exists(log.path):
        time.sleep(0.05)
    over.set()
    t.join()
    with open(log.path, encoding="utf-8") as f:
        assert "[T] 还在跑：本地原始文件 0.00 GB，+0.00 MB/s；还没开始处理" in f.read()
