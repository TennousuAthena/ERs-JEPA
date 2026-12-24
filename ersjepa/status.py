"""查看进度：python -m ersjepa.status --root <网盘上的项目文件夹>"""
import argparse
import glob
import json
import os
import time

from . import drive, plan


def collect(root, datasets=None):
    rows = []
    for d in plan.load_datasets(datasets or os.path.join(root, "datasets.csv")):
        folder = os.path.join(root, "state", d["uid"])
        r = dict(uid=d["uid"], name=d.get("name", "")[:40], batches=0, done=0, records=0, failed=0, empty=0, raw_gb=0.0, out_gb=0.0, plan_gb=float(d.get("gb") or 0))
        if os.path.exists(os.path.join(folder, "plan.json")):
            with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
                p = json.load(f)
            r.update(batches=len(p["batches"]), plan_gb=p["bytes"] / 1e9)
            for m in glob.glob(os.path.join(folder, "b*.json")):
                with open(m, encoding="utf-8") as f:
                    b = json.load(f)
                r["done"] += 1
                r["records"] += b["records"]
                r["failed"] += len(b["failed"])
                r["empty"] += b.get("empty") or 0
                r["raw_gb"] += b["raw_bytes"] / 1e9
                r["out_gb"] += b["out_bytes"] / 1e9
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--datasets")
    a = p.parse_args()
    rows = collect(a.root, a.datasets)
    for r in rows:
        if r["done"]:
            print(f"{r['uid']:10s} {r['done']:4d}/{r['batches']:<4d} 批  {r['records']:6d} 条  失败 {r['failed']:4d}  空 {r['empty']:5d}  原始 {r['raw_gb']:7.1f} GB  处理后 {r['out_gb']:6.1f} GB  {r['name']}")
    fin = [r for r in rows if r["batches"] and r["done"] == r["batches"]]
    q = drive.Quota(os.path.join(a.root, "state", "uploads.jsonl"), 750)
    print(f"\n{time.strftime('%F %T')}  完成 {len(fin)}/{len(rows)} 个数据集；原始 {sum(r['raw_gb'] for r in rows):.0f} / {sum(r['plan_gb'] for r in rows):.0f} GB，"
          f"处理后 {sum(r['out_gb'] for r in rows):.0f} GB；24 小时内已上传 {q.used() / 1e9:.0f} GB")


if __name__ == "__main__":
    main()
