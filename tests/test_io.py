"""读取、存储、批次计划的检验。"""
import os

import mne
import numpy as np
import pytest

from ersjepa import plan, report, sources, store
from ersjepa.channels import correct, from_name, is_contact, unit_factor, unit_ok
from ersjepa.config import load_signals
from ersjepa.edf import EDF
from ersjepa.preprocess import min_seconds, resample
from ersjepa.readers import Rules, read_edf, read_record
from ersjepa.worker import process

SIG = load_signals()


def write_edf(path, signals, rec_dur=1.0, bdf=False, reserved=""):
    """signals: [(名字, 单位, 物理最小, 物理最大, 每个数据记录的采样数, 数字值数组)]"""
    n = len(signals)
    n_rec = len(signals[0][5]) // signals[0][4]
    pad = lambda s, w: str(s).ljust(w)[:w].encode("ascii")
    dm, dM = (-8388608, 8388607) if bdf else (-32768, 32767)
    h = (b"\xffBIOSEMI" if bdf else pad("0", 8)) + pad("X", 80) + pad("Startdate", 80) + pad("01.01.20", 8) + pad("00.00.00", 8) + pad(256 * (n + 1), 8) + pad(reserved, 44) + pad(n_rec, 8) + pad(rec_dur, 8) + pad(n, 4)
    for w, f in ((16, lambda s: s[0]), (80, lambda s: ""), (8, lambda s: s[1]), (8, lambda s: s[2]), (8, lambda s: s[3]), (8, lambda s: dm), (8, lambda s: dM), (80, lambda s: ""), (8, lambda s: s[4]), (32, lambda s: "")):
        h += b"".join(pad(f(s), w) for s in signals)
    with open(path, "wb") as fh:
        fh.write(h)
        for r in range(n_rec):
            for s in signals:
                v = s[5][r * s[4]:(r + 1) * s[4]]
                fh.write(v.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes() if bdf else v.astype("<i2").tobytes())


@pytest.mark.parametrize("bdf", [False, True])
def test_edf_matches_mne(tmp_path, bdf):
    rng = np.random.default_rng(0)
    top = 8000000 if bdf else 30000
    x = rng.integers(-top, top, size=(3, 256 * 20))
    p = str(tmp_path / ("a.bdf" if bdf else "a.edf"))
    write_edf(p, [("EEG C3-M2", "uV", -3000, 3000, 256, x[0]), ("EEG C4-M1", "uV", -3000, 3000, 256, x[1]), ("EOG E1-M2", "uV", -1500, 1500, 256, x[2])], bdf=bdf)
    f = EDF(p)
    ref = (mne.io.read_raw_bdf if bdf else mne.io.read_raw_edf)(p, preload=True, verbose="ERROR").get_data() * 1e6
    mine = np.stack([f.physical(i) for i in range(3)])
    assert np.allclose(mine, ref, atol=1e-3)
    assert np.allclose(f.physical(1, 1000, 3000), ref[1, 1000:3000], atol=1e-3)


def test_mixed_rates_stay_native_and_envelope_is_dropped(tmp_path):
    rng = np.random.default_rng(1)
    p = str(tmp_path / "psg.edf")
    write_edf(p, [("EEG Fpz-Cz", "uV", -200, 200, 100, rng.integers(-9000, 9000, 100 * 60)), ("EMG submental", "uV", -50, 50, 1, rng.integers(-9000, 9000, 60)),
                  ("Resp oro-nasal", "", -2000, 2000, 10, rng.integers(-9000, 9000, 600))])
    g = {k.signal: k for k in read_edf(p, Rules(SIG)).groups}
    assert set(g) == {"eeg", "resp"} and g["eeg"].fs == 100 and g["resp"].fs == 10


def test_tail_padding_is_trimmed(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.integers(-3000, 3000, size=(2, 200 * 30))
    x[:, -150:] = -32768                                                             # 最后不足一秒的部分用最小值补齐
    p = str(tmp_path / "pad.edf")
    write_edf(p, [(f"EMG{k}", "uV", -5000, 5000, 200, x[k]) for k in range(2)])
    r = read_edf(p, Rules(SIG))
    assert r.groups[0].n == 200 * 30 - 150 and r.info["trimmed"] == 150


def test_ecg_lead_names():
    assert {from_name(n) for n in ("I", "II", "III", "AVR", "aVL", "aVF", "V1", "V6", "MLII", "ECG II")} == {"ecg"}


def _onset_channel(onsets, n=16):
    """EDF+ 的标注通道：每个数据记录开头写自己的起始时间。"""
    b = b"".join(f"+{t:g}".encode() + b"\x14\x14\x00" + b"\x00" * (2 * n - len(f"+{t:g}") - 3) for t in onsets)
    return ("EDF Annotations", "", -1, 1, n, np.frombuffer(b, "<i2"))


@pytest.mark.parametrize("gap", [0, 30])
def test_discontinuous_edf(tmp_path, gap):
    """标着 EDF+D：没有真断点的当一整段；真断开的分段处理，互不影响。"""
    rng = np.random.default_rng(7)
    x = rng.integers(-3000, 3000, size=200 * 40)
    on = [k + (gap if k >= 15 else 0) for k in range(40)]
    p = str(tmp_path / "d.edf")
    write_edf(p, [("EEG Cz", "uV", -500, 500, 200, x), _onset_channel(on)], reserved="EDF+D")
    r = read_edf(p, Rules(SIG))
    assert [(g.n, g.start) for g in r.groups] == ([(8000, 0.0)] if gap == 0 else [(3000, 0.0), (5000, 45.0)])
    assert r.info["discontinuous"] == bool(gap)
    whole = EDF(p).physical(0)
    got = np.concatenate([g.get(np.array([0]))[0] for g in r.groups])
    assert np.allclose(got, whole) and np.allclose(r.groups[-1].get(np.array([0]), 100, 300)[0], whole[(3000 if gap else 0) + 100:(3000 if gap else 0) + 300])


def test_bipolar_contacts_match_the_table(tmp_path):
    """颅内记录：文件里是双极名、表里是单个触点；表里没有的触点名标 unlisted；直流口不收，但要留下记录。"""
    rng = np.random.default_rng(8)
    d = tmp_path / "sub-01" / "ieeg"
    d.mkdir(parents=True)
    sig = lambda n: (n, "uV", -500, 500, 500, rng.integers(-3000, 3000, 500 * 20))
    write_edf(str(d / "sub-01_task-x_ieeg.edf"), [sig("POL B1-B2"), sig("POL B2-B3"), sig("POL Q7"), sig("POL DC01")])
    (d / "sub-01_task-x_channels.tsv").write_text("name\ttype\tunits\tstatus\nB1\tECOG\tuV\tgood\nB2\tECOG\tuV\tgood\nB3\tECOG\tuV\tbad\n")
    (d / "sub-01_electrodes.tsv").write_text("name\tx\ty\tz\nB1\t0\t0\t0\nB2\t2\t0\t4\nB3\tn/a\tn/a\tn/a\n")
    r = read_record(str(tmp_path), "sub-01/ieeg/sub-01_task-x_ieeg.edf", Rules(SIG), "bids")
    g, = r.groups
    assert (g.signal, g.names, g.status) == ("ieeg", ["B1-B2", "B2-B3", "POL Q7"], ["good", "bad", "unlisted"])
    assert g.pos == [[1.0, 0.0, 2.0], None, None] and r.unused == ["POL DC01||500"]
    assert is_contact("LA'12") and is_contact("RTMP1-RTMP2") and not any(map(is_contact, ("DC03", "EKG1", "V1", "Resp1", "Fz")))


def test_misc_channels_with_clear_names():
    r = Rules(SIG)
    assert [r(n, "MISC", fs=1000) for n in ("EKG1", "ECGL", "PLETH", "DC01", "EVENT")] == ["ecg", "ecg", "ppg", None, None]
    assert r("EKG1", "EEG", fs=1000) == "ecg" and r("C3", "MISC", fs=1000) is None


def test_trigger_channel_and_text_marks_become_events(tmp_path):
    import wfdb
    fs, T = 48000, 48000 * 2
    trig = np.zeros(T)
    on = np.arange(1000, T - 3000, 2002)
    for k in on:
        trig[k:k + 200] = 5
    x = np.stack([trig, np.random.default_rng(1).normal(0, 1e-2, T), np.ones(T) * 0.1], 1)
    wfdb.wrsamp("h1", fs=fs, units=["NU", "mV", "V"], sig_name=["Trigger", "ABR", "OAE"], p_signal=x, fmt=["16"] * 3, write_dir=str(tmp_path))
    (tmp_path / "h1.trig").write_text("0:00:01.010 48499 T 0 0 0\n0:00:01.013 48632 T 0 1 0\n")
    r = read_record(str(tmp_path), "h1.hea", Rules(SIG, name_map=[["^trigger$", "trigger"], ["^abr$", "abr"], [".", None]]), "wfdb")
    assert [g.signal for g in r.groups] == ["abr"] and r.unused == ["OAE||48000"]
    t = [e[0] for e in r.events if e[2] == "Trigger"]
    assert np.allclose(t, on / fs) and [e[2] for e in r.events if "|" in e[2]] == ["T|0", "T|1"]


def test_mains_heavy_channels_stand_out():
    from ersjepa.preprocess import preprocess
    rng = np.random.default_rng(5)
    x = rng.normal(0, 10, (2, 500 * 60))
    x[1] += 300 * np.sin(2 * np.pi * 60 * np.arange(x.shape[1]) / 500)
    r = preprocess(x, 500.0, SIG["eeg"])["line_rel"]
    assert r[0] < 0.5 and r[1] > 10


def test_unused_summary():
    import pandas as pd
    c = report.unused_channels(pd.DataFrame(dict(unused=["DC1|MISC|500; DC2|MISC|500", "", "SpO2||1"])))
    assert c == {"DC#|MISC|500": 2, "SpO#||1": 1}


@pytest.mark.parametrize("packed", [True, False])
def test_large_manifest_fallback(monkeypatch, packed):
    """清单太大时服务器报 413，改取压缩版；服务器可能已经替我们解开。"""
    import gzip
    import json
    import requests
    rows = json.dumps([dict(path="sub-1/a.edf", size="3", url="u", checksum_algorithm="md5", checksum="c")]).encode()

    class R:
        def __init__(self, content=b"", obj=None):
            self.content, self.obj, self.status_code = content, obj, 413

        def json(self):
            return self.obj

    def get(url, **kw):
        if url.endswith("/nm1/"):
            return R(obj=dict(latest="v1", versions=[dict(version="v1", manifest_url="/nm1/v1/manifest.json")]))
        if url.endswith("manifest.json"):
            raise requests.HTTPError(response=R())
        return R(gzip.compress(rows) if packed else rows)

    monkeypatch.setattr(sources, "_get", get)
    assert sources.nemar("nm1") == [dict(path="sub-1/a.edf", size=3, url="u", algo="md5", checksum="c")]


def test_pack_and_unpack(tmp_path):
    import pandas as pd
    from ersjepa import drive
    src, tar, back = tmp_path / "src", tmp_path / "tar", tmp_path / "back"
    rng = np.random.default_rng(6)
    files = []
    for k in range(5):
        p = src / f"sub-{k}" / ("很长的名字" * 12 + f"_{k}.bin")
        os.makedirs(p.parent)
        p.write_bytes(rng.bytes(1000 * k + 7))
        files.append(dict(path=str(p.relative_to(src)), size=1000 * k + 7, algo="", checksum=""))
    paths, rows = drive.pack(files, str(src), str(tar), "b0001", max_bytes=5000)
    pd.DataFrame(rows).to_parquet(tar / "b0001.files.parquet")
    assert len(paths) > 1 and drive.unpack(str(tar), "b0001", str(back)) and not drive.unpack(str(tar), "b0002", str(back))
    assert all((back / f["path"]).read_bytes() == (src / f["path"]).read_bytes() for f in files)


def test_names_and_units():
    assert [from_name(n) for n in ("Fc5.", "ROC-LOC", "Chin1-Chin2", "EKG EKG", "SaO2", "PLETH", "TORACE", "-")] == ["eeg", "eog", "semg", "ecg", None, "ppg", "resp", None]
    assert unit_factor("mV", "uV") == (1e3, "uV") and unit_factor("µV", "uV") == (1.0, "uV") and unit_factor("", "uV") == (1.0, "unknown")
    assert [correct(n, "eeg") for n in ("leftVEOG", "HEO", "EKG", "Status", "F3")] == ["eog", "eog", "ecg", None, "eeg"]
    assert unit_ok("uV", 12.0) and not unit_ok("uV", 3e8) and not unit_ok("unknown", 12.0)


def test_worker_and_store_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    fs, n = 256, 256 * 90
    os.makedirs(tmp_path / "raw")
    x = rng.integers(-9000, 9000, size=(2, n))
    write_edf(str(tmp_path / "raw" / "S01_n1.edf"), [("EEG C3-M2", "uV", -300, 300, fs, x[0]), ("ECG", "mV", -3, 3, fs, x[1])])
    r = process(dict(root=str(tmp_path / "raw"), rec="S01_n1.edf", layout="edf", uid="T", tmp=str(tmp_path / "t.part"), rules={}, subject_re=r"(S\d+)", preview=True))
    assert "error" not in r, r
    assert r["meta"]["subject"] == "S01" and {p["signal"] for p in r["previews"]} == {"eeg", "ecg"}
    w = store.BatchWriter(str(tmp_path / "out"), "b0001")
    w.add(r["tmp"], r["groups"], r["meta"], r["events"])
    w.close()
    s = store.Store(str(tmp_path / "out"))
    i = int(s.groups.index[s.groups.signal == "eeg"][0])
    y = s.get(i, physical=True)
    assert y.shape == (1, 90 * 200) and s.flags(i).shape == (1, 90)
    ref = resample(mne.filter.filter_data(mne.filter.notch_filter(EDF(str(tmp_path / "raw" / "S01_n1.edf")).physical(0)[None], fs, [50, 60, 100, 120], verbose="ERROR"), fs, 0.1, 75, verbose="ERROR"), fs, 200)
    assert np.corrcoef(y[0], ref[0])[0, 1] > 0.99999
    assert s.groups.iloc[1 - i].units[0] == "uV"                                     # mV 换算成 µV


def test_plan_groups_sidecars_and_batches():
    f = lambda p, n=10: dict(path=p, size=n, url="", algo="", checksum="")
    ds = dict(layout="bids", include="", exclude="", subject_re="", record_re="")
    files = [f("participants.tsv"), f("derivatives/x.set", 999), f("sub-01/anat/sub-01_T1w.nii.gz", 999), f("sub-01/eeg/sub-01_electrodes.tsv"),
             f("sub-01/eeg/sub-01_task-a_run-1_eeg.set"), f("sub-01/eeg/sub-01_task-a_run-1_eeg.fdt", 100), f("sub-01/eeg/sub-01_task-a_run-1_channels.tsv"),
             f("sub-02/meg/sub-02_task-a_split-01_meg.fif", 50), f("sub-02/meg/sub-02_task-a_split-02_meg.fif", 50), f("sub-03/meg/sub-03_task-b_meg.ds/sub-03.meg4", 70), f("sub-03/meg/sub-03_task-b_meg.ds/x.res4", 7)]
    keep, skipped = plan.select(files, ds)
    common, us = plan.units(keep, ds)
    assert skipped == {"derivatives": 999, "sub-01": 999} and [c["path"] for c in common] == ["participants.tsv"]
    assert [u["rec"] for u in us] == ["sub-01/eeg/sub-01_task-a_run-1_eeg.set", "sub-02/meg/sub-02_task-a_split-01_meg.fif", "sub-03/meg/sub-03_task-b_meg.ds"]
    assert [len(u["files"]) for u in us] == [4, 2, 2]
    assert [len(b) for b in plan.batches(us, 150)] == [1, 1, 1] and len(plan.batches(us, 1e9)) == 1
    ds = dict(ds, layout="wfdb", subject_re=r"(tr\d+)")
    common, us = plan.units([f("RECORDS"), f("t/tr1/tr1.hea"), f("t/tr1/tr1.mat"), f("t/tr1/tr1-arousal.mat"), f("t/tr1/tr1.arousal")], ds)
    assert len(us) == 1 and us[0]["subject"] == "tr1" and len(us[0]["files"]) == 4 and len(common) == 1
