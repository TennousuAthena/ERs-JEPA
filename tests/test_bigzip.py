"""大 zip 快速通道：结果与逐条处理一致；校验值不符的记录被拦下；断了能接着跑。"""
import hashlib
import json
import os
import zipfile

import numpy as np
import pandas as pd
import wfdb

from ersjepa import run, store
from ersjepa.worker import process

LEADS = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]


def make(tmp_path, n=9):
    rng = np.random.default_rng(3)
    src = tmp_path / "src"
    for k in range(n):
        d = src / "files" / f"p100{k % 4}"
        d.mkdir(parents=True, exist_ok=True)
        T = 5000 if k != 5 else 4000                                      # 一条长度不同，走另一组
        x = np.cumsum(rng.normal(0, 0.02, (T, 12)), 0) + 0.2 * np.sin(2 * np.pi * 50 * np.arange(T) / 500)[:, None]
        if k == 2:
            x[100:120, 3] = np.nan
        wfdb.wrsamp(f"4{k:04d}", fs=500, units=["mV"] * 12, sig_name=LEADS, p_signal=x, fmt=["16"] * 12, adc_gain=[200.0] * 12, baseline=[0] * 12, write_dir=str(d))
    z = tmp_path / "root" / "raw" / "T" / "ecg-1.0.zip"
    z.parent.mkdir(parents=True)
    sums = []
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(src.rglob("*.*")):
            rel = str(p.relative_to(src))
            f.write(p, "ecg-matched-subset-1.0/" + rel)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f"{'0' * 64 if rel.endswith('40007.dat') else h} {rel}")
    (z.parent / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    pd.DataFrame([dict(uid="T", name="测试", platform="zip", ref="https://example.org/ecg-1.0.zip", layout="wfdb", order="1", signal_map="", name_map="", include="", exclude="", record_re="",
                       subject_re=r"/(p\d+)/", gb="1")]).to_csv(tmp_path / "root" / "datasets.csv", index=False)
    return src


def test_same_as_one_by_one(tmp_path, monkeypatch):
    from ersjepa.bigzip import ZipDataset
    monkeypatch.setattr(ZipDataset, "PER_BATCH", 5)
    monkeypatch.setattr(ZipDataset, "PER_TASK", 3)
    src = make(tmp_path)
    root = tmp_path / "root"
    args = ["--root", str(root), "--work", str(tmp_path / "work"), "--workers", "2", "--stop-file", str(tmp_path / "none")]
    run.main(args)
    s = store.Store(str(root / "processed" / "T"))
    assert len(s.records) == 8 and set(s.records.subject) == {"p1000", "p1001", "p1002", "p1003"} and (root / "state" / "T" / "finished.json").exists()
    rep = json.load(open(root / "reports" / "T.json"))
    assert rep["failed"] == 1 and "校验值" in rep["errors"][0]["error"] and rep["errors"][0]["record"].endswith("40007")
    for i, g in s.groups.iterrows():
        r = process(dict(root=str(src), rec=g.record + ".hea", layout="wfdb", uid="T", tmp=str(tmp_path / "one.part"), rules={}, subject_re=r"/(p\d+)/"))
        one = store.BatchWriter(str(tmp_path / "one"), "b0001")
        one.add(r["tmp"], r["groups"], r["meta"], r["events"])
        one.close()
        t = store.Store(str(tmp_path / "one"))
        a, b = s.get(i).astype(float), t.get(0).astype(float)
        assert np.abs(a - b).max() < 2e-2 * max(1, np.abs(b).max() / 20) and np.array_equal(s.flags(i), t.flags(0))
        assert np.allclose(g.center, t.groups.iloc[0].center, atol=1e-6) and np.allclose(g.scale, t.groups.iloc[0].scale, rtol=1e-6)
        assert g.n_nonfinite == t.groups.iloc[0].n_nonfinite and list(g.ch_names) == LEADS and set(s.groups.columns) == set(t.groups.columns)
        assert set(s.records.columns) == set(t.records.columns) and s.records.set_index("record").loc[g.record, "split"] == t.records.iloc[0].split
        for f in os.listdir(tmp_path / "one"):
            os.remove(tmp_path / "one" / f)
    os.remove(root / "state" / "T" / "finished.json")                      # 模拟中断：只剩一批没完成
    os.remove(root / "state" / "T" / "b0002.json")
    run.main(args)
    assert len(store.Store(str(root / "processed" / "T")).records) == 8
    mark = root / "state" / "T" / "finished.json"
    t = mark.stat().st_mtime_ns
    run.main(args + ["--min-code", run.__version__])                       # 版本够新：不动
    assert mark.stat().st_mtime_ns == t
    run.main(args + ["--min-code", "99.0"])                                # 版本太旧：重新处理
    assert mark.stat().st_mtime_ns != t and len(store.Store(str(root / "processed" / "T")).records) == 8
