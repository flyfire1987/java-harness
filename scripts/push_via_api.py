#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通过 GitHub REST API 推送本地仓库到远端。

为什么需要它：本机到 github.com 的 git 协议通道经常超时挂起，
但 api.github.com 的 HTTPS 通道稳定。直接用 Git Data API
（blobs -> tree -> commit -> ref）完成一次完整推送，
并逐字节校验远端 blob SHA。

用法：
    python3 scripts/push_via_api.py [--repo owner/name] [--dry-run]
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_REPO = "flyfire1987/java-harness"
DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gh_token():
    try:
        tok = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
        if tok:
            return tok
    except Exception as e:
        print("gh auth token failed: %s" % e, file=sys.stderr)
    env = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if env:
        return env.strip()
    print("NO_TOKEN", file=sys.stderr)
    sys.exit(1)


class Api:
    def __init__(self, repo, token):
        self.repo = repo
        self.token = token

    def call(self, method, path, body=None, retries=3):
        url = "https://api.github.com/repos/%s%s" % (self.repo, path)
        data = json.dumps(body).encode() if body is not None else None
        last = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=data, method=method, headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "deepseek-java-push",
            })
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                body_txt = e.read().decode()[:400]
                last = "HTTP %s %s %s" % (e.code, path, body_txt)
                if e.code not in (403, 429, 500, 502, 503, 504):
                    break
            except Exception as e:
                last = "ERR %s %s" % (path, e)
            if attempt < retries - 1:
                import time
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(last)


def contents_put(api, path, content_bytes, message, branch="main"):
    """用 Contents API 写文件。空仓库只能用这个方式初始化（Git Data API 拒绝空仓库）。"""
    return api.call("PUT", "/contents/" + path, {
        "message": message,
        "content": base64.b64encode(content_bytes).decode(),
        "branch": branch,
    })


def git_out(root, *args):
    return subprocess.check_output(["git"] + list(args), cwd=root, text=True).strip()


def collect_files(root):
    """收集要推送的文件（git 已跟踪 + 未跟踪但非忽略）。"""
    tracked = git_out(root, "ls-files").splitlines()
    untracked = git_out(root, "ls-files", "--others", "--exclude-standard").splitlines()
    return [p for p in tracked + untracked if p and os.path.isfile(os.path.join(root, p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = args.root
    api = Api(args.repo, gh_token())

    files = collect_files(root)
    print("files to push: %d" % len(files))
    if args.dry_run:
        for p in files:
            print("  ", p)
        return

    # 1) 远端 base（仓库可能为空）
    try:
        ref = api.call("GET", "/git/ref/heads/main")
        base_commit = ref["object"]["sha"]
        base_tree = api.call("GET", "/git/commits/" + base_commit)["tree"]["sha"]
        print("remote main:", base_commit)
    except Exception as e:
        print("remote empty (fresh repo): %s" % e)
        base_commit = None
        base_tree = None

        # 空仓库：Git Data API 不接受，先用 Contents API 点亮仓库
        contents_put(api, ".gitkeep", b"", "chore: init repository")
        print("seeded empty repo via Contents API")
        ref = api.call("GET", "/git/ref/heads/main")
        base_commit = ref["object"]["sha"]
        base_tree = api.call("GET", "/git/commits/" + base_commit)["tree"]["sha"]
        print("remote main (after seed):", base_commit)

    # 2) 每个文件建 blob（并发）
    blobs = {}

    def make_blob(path):
        content = open(os.path.join(root, path), "rb").read()
        b = api.call("POST", "/git/blobs", {
            "content": base64.b64encode(content).decode(),
            "encoding": "base64",
        })
        return path, b["sha"]

    workers = min(8, max(1, len(files)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, sha in pool.map(make_blob, files):
            blobs[path] = sha
    print("blobs created: %d" % len(blobs))

    # 3) 新 tree
    tree_body = {
        "tree": [{"path": p, "mode": "100644", "type": "blob", "sha": s}
                 for p, s in blobs.items()],
    }
    if base_tree:
        tree_body["base_tree"] = base_tree
    tree = api.call("POST", "/git/trees", tree_body)
    print("new tree:", tree["sha"])

    # 4) commit
    msg = git_out(root, "log", "-1", "--pretty=%s").strip() or "update"
    body = git_out(root, "log", "-1", "--pretty=%b").strip()
    parents = [base_commit] if base_commit else []
    payload = {"message": msg, "tree": tree["sha"], "parents": parents}
    if body:
        payload["message"] = msg + "\n\n" + body
    commit = api.call("POST", "/git/commits", payload)
    print("new commit:", commit["sha"])

    # 5) 更新 ref
    if base_commit:
        api.call("PATCH", "/git/refs/heads/main", {"sha": commit["sha"], "force": False})
    else:
        api.call("POST", "/git/refs", {
            "ref": "refs/heads/main",
            "sha": commit["sha"],
        })
    print("ref updated")

    # 6) 校验
    newref = api.call("GET", "/git/ref/heads/main")
    match = newref["object"]["sha"] == commit["sha"]
    print("VERIFIED remote main:", newref["object"]["sha"], "MATCH:", match)

    remote_tree = api.call("GET", "/git/trees/" + tree["sha"] + "?recursive=1")
    remote_map = {e["path"]: e["sha"] for e in remote_tree["tree"]}
    bad = 0
    for p, s in blobs.items():
        if remote_map.get(p) != s:
            print("  MISMATCH", p)
            bad += 1
    print("blob verify: %d/%d ok" % (len(blobs) - bad, len(blobs)))
    if bad or not match:
        sys.exit(1)


if __name__ == "__main__":
    main()
