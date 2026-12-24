import json
import os
import socket
import time

import pandas as pd

from ersjepa import keep


def test_runs_to_the_end_and_refuses_a_second_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(keep, "latest", lambda base: keep.HERE)
    root = tmp_path / "root"
    (root / "state").mkdir(parents=True)
    pd.DataFrame([dict(uid="none", platform="zenodo", ref="0", layout="bids", order="1")]).to_csv(root / "datasets.csv", index=False)
    (root / "run.json").write_text(json.dumps(dict(args=f"--skip none --work {tmp_path / 'w'} --stop-file {tmp_path / 's'}")))
    args = ["--root", str(root), "--log", str(tmp_path / "log"), "--beat", "0.2"]
    assert keep.main(args) == 0
    hb = json.loads((root / "state" / "keeper.json").read_text())
    assert hb["state"] == "已全部完成" and "结束" in hb["last"][0]
    (root / "state" / "keeper.json").write_text(json.dumps(dict(hb, state="运行中", t=time.time(), host="另一台")))
    assert keep.main(args) == 1
    assert not keep.busy_elsewhere(dict(state="运行中", t=time.time() - 3600, host="另一台")) and not keep.busy_elsewhere(dict(state="运行中", t=time.time(), host=socket.gethostname(), pid=os.getpid()))
