"""不规则来源：读取脚本放在网盘的 loaders/ 里，一个原始文件里可以有很多条记录；以及散放的 MNE 格式文件。"""
import json
import zipfile

import mne
import numpy as np
import pandas as pd

from ersjepa import run, store
from test_fetch import item, server                                       # noqa: F401  （server 是夹具）

SCRIPT = '''
import io
import zipfile

import numpy as np

from ersjepa.readers import Group, Record


def items(path, out):
    with zipfile.ZipFile(path) as z:
        return [dict(record=n[:-4], subject=n.split("_")[0], run=n[:-4].split("_")[1], member=n) for n in sorted(z.namelist())]


def read(path, item, out, rules):
    with zipfile.ZipFile(path) as z:
        x = np.loadtxt(io.BytesIO(z.read(item["member"])), delimiter=",").T
    return Record([Group("egg_gastric", 2.0, x.shape[1], ["CH1", "CH2"], ["mV", "mV"], lambda idx, a=0, b=None: x[idx, a:b] * 1000)], [(60.0, 30.0, "meal")], {})
'''


def go(tmp_path, monkeypatch, files, **row):
    from ersjepa import sources
    monkeypatch.setitem(sources.PLATFORMS, "zenodo", lambda ref: [dict(f) for f in files])
    root = tmp_path / "root"
    (root / "loaders").mkdir(parents=True)
    (root / "loaders" / "demo.py").write_text(SCRIPT, encoding="utf-8")
    base = dict(uid="T", name="t", platform="zenodo", ref="1", layout="custom", loader="demo.py", order="1", signal_map="", name_map="", include="", exclude="", record_re="", subject_re="", gb="1")
    pd.DataFrame([dict(base, **row)]).to_csv(root / "datasets.csv", index=False)
    run.main(["--root", str(root), "--work", str(tmp_path / "work"), "--workers", "2", "--reserve-gb", "0", "--stop-file", str(tmp_path / "none")])
    return root, store.Store(str(root / "processed" / "T"))


def test_archive_with_many_records(tmp_path, server, monkeypatch):        # noqa: F811
    rng = np.random.default_rng(0)
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        for n in ("P1_1", "P1_2", "P2_1"):
            z.writestr(n + ".csv", "\n".join(f"{a:.4f},{b:.4f}" for a, b in rng.normal(0, 0.1, (900, 2))))
        z.writestr("P3_1.csv", "坏的")
    root, s = go(tmp_path, monkeypatch, [item(server, "a.zip", p.read_bytes()), item(server, "b.zip", b"not a zip"), item(server, "README.txt", b"hi")], record_re=r"\.zip$")
    assert set(s.records.subject) == {"P1", "P2"} and set(s.records.source_file) == {"a.zip!P1_1.csv", "a.zip!P1_2.csv", "a.zip!P2_1.csv"}
    assert s.records[s.records.subject == "P1"].split.nunique() == 1 and set(s.events.label) == {"meal"} and set(s.records.run) == {"1", "2"}
    assert s.get(0).shape == (2, 4500) and s.groups.fs.unique().tolist() == [10.0]                      # 2 Hz 升到 10 Hz
    rep, mark = (json.loads((root / q).read_text(encoding="utf-8")) for q in ("reports/T.json", "state/T/b0001.json"))
    assert rep["failed"] == 2 and {e["record"] for e in rep["errors"]} == {"b.zip", "P3_1"} and mark["records"] == 4
    assert set(pd.read_parquet(root / "raw" / "T" / "files.parquet")["path"]) == {"a.zip", "b.zip", "README.txt"}


def test_loose_mne_files(tmp_path, server, monkeypatch):                  # noqa: F811
    rng = np.random.default_rng(1)
    raw = mne.io.RawArray(rng.normal(0, 2e-5, (3, 100 * 400)), mne.create_info(["Fz", "EGG1", "EGG2"], 100, "eeg"), verbose="ERROR")
    raw.save(tmp_path / "participant 018_raw.fif", verbose="ERROR")
    _, s = go(tmp_path, monkeypatch, [item(server, "participant 018_raw.fif", (tmp_path / "participant 018_raw.fif").read_bytes())], layout="mne", loader="", subject_re=r"participant\s*(\d+)",
              name_map=json.dumps([[r"^EGG\s*\d", "egg_gastric"]]))
    assert s.records.subject.tolist() == ["018"] and {g.signal: list(g.ch_names) for g in s.groups.itertuples()} == {"eeg": ["Fz"], "egg_gastric": ["EGG1", "EGG2"]}


def test_short_averaged_epochs(tmp_path):
    """设备已平均好的诱发波形只有一两百毫秒：照样能处理，工频拟合不会乱动它。"""
    from ersjepa.config import load_signals
    from ersjepa.preprocess import preprocess
    t = np.arange(235) * 0.512e-3 - 0.02
    x = (30 * np.exp(-((t - 0.028) / 0.006) ** 2) - 8 * np.exp(-((t - 0.012) / 0.003) ** 2))[None]
    r = preprocess(x, 1e3 / 0.512, load_signals()["erg"])
    y = r["data"][0].astype(float) * r["scale"][0] + r["center"][0]
    t2 = np.arange(y.size) / 1000 - 0.02
    assert abs(y.size - 120) <= 1 and r["line_f0"] is None and np.abs(y - np.interp(t2, t, x[0]))[3:-3].max() < 0.3
