"""各平台的文件清单：统一成 [dict(path, size, url, algo, checksum)]。"""
import gzip
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests

UA = {"User-Agent": "research-client"}
S = requests.Session()
S.headers.update(UA)


def _get(url, tries=6, **kw):
    for k in range(tries):
        try:
            r = S.get(url, timeout=90, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404, 413):
                r.raise_for_status()
            err = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            err = str(e)[:120]
        time.sleep(min(2 ** k, 30))
    raise RuntimeError(f"{url[:120]}：{err}")


def _s3(base, prefix):
    """公开 S3 桶的分页列表。单段上传对象的 ETag 就是 md5。"""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        x = ET.fromstring(_get(f"{base}?{urllib.parse.urlencode(q)}").content)
        ns = x.tag.split("}")[0] + "}"
        for c in x.iter(ns + "Contents"):
            key, etag = c.find(ns + "Key").text, (c.find(ns + "ETag").text or "").strip('"')
            if key.endswith("/"):
                continue
            out.append(dict(path=key[len(prefix):], size=int(c.find(ns + "Size").text), url=f"{base}/{urllib.parse.quote(key)}",
                            algo="md5" if "-" not in etag else "", checksum=etag if "-" not in etag else ""))
        if (x.findtext(ns + "IsTruncated") or "").lower() != "true":
            return out
        token = x.findtext(ns + "NextContinuationToken")


def physionet(ref):
    """ref 形如 eegmmidb/1.0.0。优先走 AWS 公开桶，桶里没有的从官网按 SHA256SUMS 列。"""
    files = _s3("https://physionet-open.s3.amazonaws.com", ref.strip("/") + "/")
    base = f"https://physionet.org/files/{ref.strip('/')}/"
    if not files:
        sums = _get(base + "SHA256SUMS.txt").text
        for line in sums.splitlines():
            h, _, p = line.partition(" ")
            if p.strip():
                p = p.strip().lstrip("*")
                files.append(dict(path=p, size=-1, url=base + urllib.parse.quote(p), algo="sha256", checksum=h))
        return files
    sums = next((f for f in files if f["path"] == "SHA256SUMS.txt"), None)
    if sums:
        known = {}
        for line in _get(sums["url"]).text.splitlines():
            h, _, p = line.partition(" ")
            known[p.strip().lstrip("*")] = h
        for f in files:
            if f["path"] in known:
                f.update(algo="sha256", checksum=known[f["path"]])
    return files


def openneuro(ref):
    return _s3("https://s3.amazonaws.com/openneuro.org", ref.strip("/") + "/")


def nemar(ref):
    """ref 为数据集编号，或 编号/版本。"""
    ds, _, ver = ref.partition("/")
    idx = _get(f"https://data.nemar.org/{ds}/").json()
    ver = ver or idx["latest"]
    v = next(x for x in idx["versions"] if x["version"] == ver)
    url = "https://data.nemar.org" + v["manifest_url"]
    try:
        rows = _get(url).json()
    except requests.HTTPError as e:
        if e.response.status_code != 413:
            raise
        b = _get(url.replace("manifest.json", "files.json.gz")).content    # 文件太多（约 3.8 万个以上）时只有压缩版清单
        rows = json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)      # 服务器标了 Content-Encoding 时 requests 已经解开
    return [dict(path=f["path"], size=int(f["size"]), url=f.get("bytes_url") or f["url"], algo=f.get("checksum_algorithm", ""), checksum=f.get("checksum", "")) for f in rows]


def zenodo(ref):
    j = _get(f"https://zenodo.org/api/records/{ref}").json()
    return [dict(path=f["key"], size=int(f["size"]), url=f["links"]["self"], algo="md5", checksum=f["checksum"].split(":")[-1]) for f in j["files"]]


def figshare(ref):
    j = _get(f"https://api.figshare.com/v2/articles/{ref}").json()
    return [dict(path=f["name"], size=int(f["size"]), url=f["download_url"], algo="md5", checksum=f.get("computed_md5") or f.get("supplied_md5") or "") for f in j["files"]]


def huggingface(ref):
    out, url = [], f"https://huggingface.co/api/datasets/{ref}/tree/main?recursive=true&limit=1000"
    while url:
        r = _get(url)
        out += [dict(path=f["path"], size=int(f["size"]), url=f"https://huggingface.co/datasets/{ref}/resolve/main/{urllib.parse.quote(f['path'])}",
                     algo="sha256" if f.get("lfs") else "", checksum=(f.get("lfs") or {}).get("oid", "")) for f in r.json() if f["type"] == "file"]
        m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        url = m.group(1) if m else None
    return out


def osf(ref):
    """ref 为项目编号，如 q6r3w。"""
    out, todo = [], [(f"https://api.osf.io/v2/nodes/{ref}/files/osfstorage/?page[size]=100", "")]
    while todo:
        url, pre = todo.pop()
        while url:
            j = _get(url).json()
            for d in j["data"]:
                a = d["attributes"]
                if a["kind"] == "folder":
                    todo.append((d["relationships"]["files"]["links"]["related"]["href"] + "?page[size]=100", f"{pre}{a['name']}/"))
                else:
                    h = (a.get("extra") or {}).get("hashes", {}).get("sha256", "")
                    out.append(dict(path=pre + a["name"], size=int(a["size"]) if a.get("size") else -1, url=d["links"]["download"], algo="sha256" if h else "", checksum=h))
            url = j["links"].get("next")
    return out


def github(ref):
    """ref 形如 作者/仓库 或 作者/仓库/分支、标签或提交号。"""
    owner, repo, *rev = ref.split("/", 2)
    rev = rev[0] if rev else _get(f"https://api.github.com/repos/{owner}/{repo}").json()["default_branch"]
    j = _get(f"https://api.github.com/repos/{owner}/{repo}/git/trees/{rev}?recursive=1").json()
    return [dict(path=f["path"], size=int(f["size"]), url=f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{urllib.parse.quote(f['path'])}", algo="git", checksum=f["sha"])
            for f in j["tree"] if f["type"] == "blob"]


PLATFORMS = dict(physionet=physionet, openneuro=openneuro, nemar=nemar, zenodo=zenodo, figshare=figshare, huggingface=huggingface, osf=osf, github=github)


def list_files(platform, ref):
    files = PLATFORMS[platform](ref)
    bad = [f["path"] for f in files if f["path"].startswith("/") or ".." in f["path"].split("/")]
    if bad:
        raise ValueError(f"清单里有越界路径：{bad[:3]}")
    return sorted(files, key=lambda f: f["path"])
