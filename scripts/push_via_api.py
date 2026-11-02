"""通过 GitHub Git Data API 推送本地提交（绕开被墙的 github.com:443，只用 api.github.com）。

用法：
    python scripts/push_via_api.py --repo wuuu0236/dev-agent --branch master \
        --commits 4371456 f9fed14 af727d1 c1c25cb

流程：
    1. git credential fill 拿 token（不落盘、不打印）
    2. 校验远端 ref 与本地基线一致，防止覆盖别人
    3. 逐条提交：改动的文件建 blob → 以父 tree 为 base 建 tree → 建 commit
    4. 全部建完后才 update ref，中途失败远端不变

设计取舍：
    - 不用 force，必须 fast-forward，否则直接退出
    - 每条 commit 保留原始 author/committer 和时间戳
    - 路径用 -z 解析，非 ASCII 文件名（如 pages/4_📊_评估面板.py）不被转义
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
PROXY = None  # 直连即可；如需代理，改成 "http://127.0.0.1:端口"


def sh(*args: str, binary: bool = False) -> bytes | str:
    out = subprocess.run(args, capture_output=True, check=True).stdout
    return out if binary else out.decode("utf-8", "replace").strip()


def token_of() -> str:
    """向 git 凭据管理器要 github.com 的密码（PAT）。"""
    p = subprocess.run(
        ["git", "credential", "fill"],
        input=b"protocol=https\nhost=github.com\n\n",
        capture_output=True,
    )
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    raise SystemExit("拿不到 GitHub 凭据，git credential fill 无 password")


def api(method: str, path: str, token: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data:
        req.add_header("Content-Type", "application/json")
    if PROXY:
        req.set_proxy(PROXY, "http")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:600]
        raise SystemExit(f"{method} {path} -> HTTP {e.code}\n{detail}")


def changed_files(parent: str, commit: str) -> list[tuple[str, str, str]]:
    """返回 [(状态, 路径, blob_sha)]，状态 A/M/D。用 -z 避免文件名被转义。"""
    raw = subprocess.run(
        ["git", "diff-tree", "-r", "-z", "--no-commit-id", "--name-status", parent, commit],
        capture_output=True, check=True,
    ).stdout
    parts = [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p]
    out = []
    i = 0
    while i < len(parts):
        status, path = parts[i], parts[i + 1]
        i += 2
        sha = ""
        if status != "D":
            sha = sh("git", "rev-parse", f"{commit}:{path}")
        out.append((status, path, sha))
    return out


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:8000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/name")
    ap.add_argument("--branch", default="master")
    ap.add_argument("--commits", nargs="+", required=True, help="按时间先后排列的本地提交")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    token = token_of()
    print(f"[1/4] 凭据就绪（{args.repo}）")

    # 远端基线
    ref = api("GET", f"/repos/{args.repo}/git/ref/heads/{args.branch}", token)
    remote_head = ref["object"]["sha"]
    local_base = sh("git", "rev-parse", args.commits[0] + "^")
    print(f"[2/4] 远端 {remote_head[:7]} / 本地基线 {local_base[:7]}")

    if remote_head != local_base:
        anc = subprocess.run(
            ["git", "merge-base", "--is-ancestor", remote_head, local_base]
        ).returncode
        if anc != 0:
            raise SystemExit("远端与本地已分叉，不能快进，先人工处理")

    parent = remote_head
    made: list[str] = []
    for idx, c in enumerate(args.commits, 1):
        files = changed_files(f"{c}^", c)
        meta = sh("git", "log", "-1", "--format=%an%x1f%ae%x1f%aI%x1f%cn%x1f%ce%x1f%cI%x1f%B", c)
        an, ae, ad, cn, ce, cd, msg = meta.split("\x1f", 6)

        entries = []
        for status, path, blob in files:
            if status == "D":
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            data = subprocess.run(
                ["git", "cat-file", "blob", blob], capture_output=True, check=True
            ).stdout
            if is_binary(data):
                raise SystemExit(f"暂不支持二进制文件：{path}（需改用 base64 通道）")
            if args.dry_run:
                print(f"      [dry] {status} {path} ({len(data)} 字节)")
                continue
            resp = api("POST", f"/repos/{args.repo}/git/blobs", token, {
                "content": data.decode("utf-8"),
                "encoding": "utf-8",
            })
            mode = "100755" if path.endswith((".sh", ".bat")) else "100644"
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": resp["sha"]})
            print(f"      blob {path} -> {resp['sha'][:7]}")

        if args.dry_run:
            print(f"[dry] {c[:7]} 将改动 {len(entries)} 个文件")
            continue

        parent_commit = sh("git", "rev-parse", f"{c}^")
        parent_tree = sh("git", "rev-parse", f"{parent_commit}^{{tree}}")
        tree = api("POST", f"/repos/{args.repo}/git/trees", token, {
            "base_tree": parent_tree,
            "tree": entries,
        })
        new = api("POST", f"/repos/{args.repo}/git/commits", token, {
            "message": msg.strip() + "\n",
            "tree": tree["sha"],
            "parents": [parent],
            "author": {"name": an, "email": ae, "date": ad},
            "committer": {"name": cn, "email": ce, "date": cd},
        })
        print(f"[3/4] {idx}/{len(args.commits)} {new['sha'][:7]} {msg.splitlines()[0][:48]}")
        made.append(new["sha"])
        parent = new["sha"]

    if args.dry_run:
        print("[dry] 不更新 ref")
        return

    api("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.branch}", token, {
        "sha": parent, "force": False,
    })
    print(f"[4/4] {args.branch} -> {parent[:7]}")


if __name__ == "__main__":
    main()
