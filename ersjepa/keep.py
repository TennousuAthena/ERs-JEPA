"""一条命令跑到底：主流程意外退出就重启，重启时换上最新代码；每 5 分钟往网盘写一次心跳。

  python -m ersjepa.keep --root <网盘上的项目文件夹>

主流程的参数写在 <root>/run.json，例如 {"args": "--skip A,B --batch-gb 8"}；没有这个文件就用默认参数。
要换新代码：推送到仓库后建一个 /content/restart 文件，做完手上的数据集就会换新。
"""
import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time

REPO = "https://github.com/TennousuAthena/ERs-JEPA.git"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def latest(base, repo=REPO):
    """取最新代码到以版本号命名的独立目录，不影响正在跑的进程；取不到就用现有的。"""
    tmp = os.path.join(base, f"tmp_{os.getpid()}")
    try:
        os.makedirs(base, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", repo, tmp], check=True, timeout=300)
        v = subprocess.run(["git", "-C", tmp, "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        dst = os.path.join(base, v)
        if not os.path.isdir(dst):
            os.rename(tmp, dst)
        return dst
    except (subprocess.SubprocessError, OSError) as e:
        print(f"取最新代码失败，继续用现有的：{str(e)[:200]}", flush=True)
        return HERE
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def busy_elsewhere(hb, minutes=15):
    """另一台机器（或本机另一个守护进程）正在写同一个网盘文件夹时，不能再开一个。"""
    if hb.get("state") != "运行中" or time.time() - hb.get("t", 0) > minutes * 60:
        return False
    if hb.get("host") != socket.gethostname():
        return True
    return hb.get("pid") != os.getpid() and os.path.exists(f"/proc/{hb.get('pid')}")


def tail(path, n=1):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(f.tell() - 20000, 0))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--code", default="/content/code")
    p.add_argument("--log", default="/content/run_main.log")
    p.add_argument("--beat", type=float, default=300, help="心跳间隔（秒）")
    p.add_argument("--force", action="store_true", help="不管别处是否在跑")
    a = p.parse_args(argv)
    hb = os.path.join(a.root, "state", "keeper.json")
    os.makedirs(os.path.dirname(hb), exist_ok=True)
    if busy_elsewhere(read_json(hb)) and not a.force:
        print("另一个运行环境 15 分钟内还在处理同一个文件夹，先不启动。确认它已经停了再加 --force。", flush=True)
        return 1

    def beat(state, code, rc=None):
        done = sum(os.path.exists(os.path.join(a.root, "state", d, "finished.json")) for d in os.listdir(os.path.join(a.root, "state")))
        with open(hb, "w", encoding="utf-8") as f:
            json.dump(dict(t=time.time(), at=time.strftime("%F %T"), host=socket.gethostname(), pid=os.getpid(), state=state, code=os.path.basename(code), finished=done, returncode=rc, last=tail(a.log)), f, ensure_ascii=False)

    for k in range(500):
        code = latest(a.code)
        extra = shlex.split(read_json(os.path.join(a.root, "run.json")).get("args", ""))
        with open(a.log, "ab") as out:
            q = subprocess.Popen([sys.executable, "-u", "-m", "ersjepa.run", "--root", a.root, *extra], cwd=code, stdout=out, stderr=subprocess.STDOUT)
        t, shown = 0, ""
        while q.poll() is None:
            if time.time() - t > a.beat:
                beat("运行中", code)
                t = time.time()
            now = (tail(a.log) or [""])[0]
            if now != shown:
                print(now[:300], flush=True)
                shown = now
            time.sleep(min(a.beat, 10))
        if q.returncode == 0:
            beat("已全部完成", code, 0)
            return 0
        beat("运行中", code, q.returncode)
        print(f"{time.strftime('%m-%d %H:%M:%S')} 主流程退出（{q.returncode}），重启", flush=True)
        time.sleep(1 if q.returncode == 75 else min(20 * (k + 1), 300))
    return 2


if __name__ == "__main__":
    sys.exit(main())
