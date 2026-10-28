#!/usr/bin/env python
"""下载 CRUD-RAG 语料（IAAR-Shanghai/CRUD_RAG），用于压测与评测用例扩充。

为什么需要这个脚本
------------------
本机到 GitHub 的 api.github.com 配额易耗尽、git clone / push 常被重置，
但 raw.githubusercontent.com 及其镜像可达。所以这里不走 clone，
也不走 API，直接按实测得到的分片清单从 raw 通道批量拉取。

数据构成（2026-10 实测）
-----------------------
  data/80000_docs/documents_dup_part_{A}_part_{B}   45 片 ≈ 141 MB  语料本体
  data/crud/merged.zip                              39.6 MB        完整评测集
  data/crud_split/split_merged.json                 25.6 MB        论文用子集

用法
----
    python scripts/fetch_crud_rag.py                  # 全部（约 206 MB）
    python scripts/fetch_crud_rag.py --what corpus    # 只拉语料本体
    python scripts/fetch_crud_rag.py --what eval      # 只拉评测集 + 论文子集
    python scripts/fetch_crud_rag.py --list           # 只打印计划，不下载
    python scripts/fetch_crud_rag.py --workers 8      # 调并发

特性
----
  - 多镜像自动切换：某一路失败自动换下一路
  - 断点续传：本地已存在且大小与远端一致则跳过
  - 并发下载 + 逐文件大小校验（不一致视为失败并重试）

落盘位置：data/corpus/crud_rag/（data/ 已在 .gitignore 中）
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import sys
import threading
import time
from pathlib import Path

import requests

REPO = "IAAR-Shanghai/CRUD_RAG"
BRANCH = "main"

# 语料本体分片：part_{A}_part_{B}，实测 A=1..15、B=1..3（part_16 起为 404）
DOC_A_RANGE = range(1, 16)
DOC_B_RANGE = range(1, 4)

EVAL_FILES = [
    "data/crud/merged.zip",
    "data/crud_split/split_merged.json",
]

# 镜像通道，按实测速度排序（raw 最快）。jsDelivr 单文件上限 20MB，大文件会自动落到下一路。
CHANNELS = [
    "https://raw.githubusercontent.com/{repo}/{branch}/{path}",
    "https://cdn.jsdelivr.net/gh/{repo}@{branch}/{path}",
    "https://gh-proxy.com/https://raw.githubusercontent.com/{repo}/{branch}/{path}",
    "https://hk.gh-proxy.com/https://raw.githubusercontent.com/{repo}/{branch}/{path}",
    "https://ghproxy.net/https://raw.githubusercontent.com/{repo}/{branch}/{path}",
]

HEADERS = {
    "User-Agent": "DataLens-RAG-corpus-fetch",
    # 关键：raw.githubusercontent 对部分文本文件回 gzip，此时 Content-Length 是
    # 【压缩后】长度，而 requests 会自动解压 → 用声明长度校验会永远对不上，
    # 表现为"下载成功却被判定大小不符、反复重下"。强制 identity 让两边口径一致。
    "Accept-Encoding": "identity",
}
# (连接超时, 读取超时)：高并发下连接容易卡住，连接超时必须短，让失败快速落到下一个通道
TIMEOUT = (10, 90)
RETRIES = 3          # 每个文件在所有通道上再轮几圈
_CHUNK = 1 << 16     # 64KB
# 通道之间留一点随机间隔，避免同一瞬间集中打同一个镜像
_STAGGER = 0.6

_print_lock = threading.Lock()


def shard_paths() -> list[str]:
    """语料本体的相对路径清单。"""
    return [
        f"data/80000_docs/documents_dup_part_{a}_part_{b}"
        for a in DOC_A_RANGE
        for b in DOC_B_RANGE
    ]


def remote_size(session: requests.Session, path: str, channel: str) -> int | None:
    """取远端文件大小；不存在或不可达返回 None。"""
    url = channel.format(repo=REPO, branch=BRANCH, path=path)
    try:
        r = session.head(url, headers=HEADERS, timeout=30, allow_redirects=True)
        if r.status_code == 200:
            return int(r.headers.get("Content-Length") or 0)
    except requests.RequestException:
        pass
    return None


def probe_size(session: requests.Session, path: str) -> int:
    """依次尝试各通道拿文件大小，全失败返回 0。"""
    for ch in CHANNELS:
        size = remote_size(session, path, ch)
        if size:
            return size
    return 0


def _fetch_once(session: requests.Session, url: str, dest: Path) -> int:
    """流式下载到临时文件再改名，避免半个文件被当成已完成。"""
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = session.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
    r.raise_for_status()
    got = 0
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(_CHUNK):
            if chunk:
                f.write(chunk)
                got += len(chunk)
    tmp.replace(dest)
    return got


def download(session: requests.Session, path: str, dest: Path, expect: int) -> tuple[str, str]:
    """下载单个文件，返回 (状态, 说明)。状态 ∈ ok / skip / fail。"""
    if dest.exists() and expect and dest.stat().st_size == expect:
        return "skip", f"{expect / 1048576:.2f} MB"

    for attempt in range(RETRIES + 1):
        for ch in CHANNELS:
            url = ch.format(repo=REPO, branch=BRANCH, path=path)
            try:
                got = _fetch_once(session, url, dest)
            except requests.RequestException:
                time.sleep(_STAGGER)
                continue
            if not expect or got == expect:
                return "ok", f"{got / 1048576:.2f} MB"
            # 大小不符：删掉重来，换通道
            dest.unlink(missing_ok=True)
            time.sleep(_STAGGER)
        if attempt < RETRIES:
            time.sleep(2.0 * (attempt + 1))
    dest.unlink(missing_ok=True)
    return "fail", "所有通道均失败"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 CRUD-RAG 语料")
    parser.add_argument("--what", choices=["all", "corpus", "eval"], default="all",
                        help="下载范围（默认 all）")
    parser.add_argument("--dest", default="data/corpus/crud_rag",
                        help="落盘目录（默认 data/corpus/crud_rag）")
    parser.add_argument("--workers", type=int, default=6, help="并发数（默认 6）")
    parser.add_argument("--list", action="store_true", help="只打印计划，不下载")
    args = parser.parse_args(argv)

    targets: list[str] = []
    if args.what in ("all", "corpus"):
        targets += shard_paths()
    if args.what in ("all", "eval"):
        targets += EVAL_FILES

    root = Path(args.dest)
    print(f"目标目录: {root}")
    print(f"文件数量: {len(targets)}\n")

    session = requests.Session()
    plan = []
    for i, path in enumerate(targets, 1):
        size = probe_size(session, path)
        plan.append((path, size))
        flag = "✅" if size else "❌"
        print(f"  {flag} [{i:2d}/{len(targets)}] {path:56s} {size / 1048576:6.2f} MB")

    missing = [p for p, s in plan if not s]
    total = sum(s for _, s in plan)
    print(f"\n合计 {total / 1048576:.1f} MB，其中 {len(missing)} 个探测不到")

    if args.list:
        return 0
    if missing:
        print("终止：有文件探测不到，可能仓库结构已变（先确认再下载）")
        return 1

    sizes = dict(plan)
    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "fail": 0}

    def work(path: str) -> None:
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        status, note = download(requests.Session(), path, dest, sizes[path])
        with _print_lock:
            counts[status] += 1
            idx = sum(counts.values())
            print(f"  [{idx:3d}/{len(targets)}] {status:4s} "
                  f"{path.rsplit('/', 1)[-1]:34s} {note}")

    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, targets))

    dt = time.time() - t0
    ok, skip, fail = counts["ok"], counts["skip"], counts["fail"]
    print(f"\n完成：新增 {ok} / 已有 {skip} / 失败 {fail}，耗时 {dt:.0f}s")
    if fail:
        return 1
    print(f"落盘于 {root.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
