"""Where the converted weights come from: Q4_WEIGHTS_SOURCE.

  hf     (default) download `weights/` of the weights repo sunandbean/qwen4-35b-a3b-p100a-weights (Q4_HF_REPO at
         Q4_HF_REVISION, else the revision tt-model pinned for the weights, else WEIGHTS_REVISION below; ~34 GB) and
         check every file against tt_qwen4/weights_sha256.txt
  local  download Qwen/Qwen4-35B-A3B at QWEN_REVISION (BF16, ~114 GB, Hugging Face cache;
         Q4_BF16_DIR = a local copy instead) and convert it once with tools/convert.py into Q4_CACHE (default
         $TT_DIT_CACHE_DIR/q4-p100a-w-a15k64 inside a tt-model container, else ~/.cache/tt-qwen4/q4-p100a-w-a15k64;
         ~34 GB). Experts: tools/convert.py --expert-format a15k64 (BFP4 integers + BFP8 scale/offset per 64 inputs).
         Later starts find the finished conversion and skip both steps; an interrupted conversion resumes. The
         result is byte-identical to `hf`.
  dir    a converted directory: Q4_WEIGHTS (tools/convert.py --out)

Without Q4_WEIGHTS_SOURCE (a development checkout) the first of Q4_WEIGHTS, ~/models/q4-p100a-w-a15k64,
/models/q4-p100a-w-a15k64 holding a manifest.json is used; if none does, `hf`. (The step-6 BFP4 directories
~/models/q4-p100a-w still load when named in Q4_WEIGHTS: the loader reads the expert format from the files.)

The n-gram table format (Q4_NGRAM: int4 default, int8) decides which table file is fetched or converted.
`python -m tt_qwen4.wsource [--check]` resolves (downloads / converts) without opening the card.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

QWEN_REPO = "Qwen/Qwen4-35B-A3B"
QWEN_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
QWEN_PATTERNS = ["*.safetensors", "*.json", "tiktoken.model", "LICENSE", "README.md"]
QWEN_BYTES = 113.7e9                          # the BF16 checkpoint at QWEN_REVISION with QWEN_PATTERNS
WEIGHTS_REPO = "sunandbean/qwen4-35b-a3b-p100a-weights"   # the converted weights (the package repo holds no weights)
WEIGHTS_REVISION = "2edeafab41a996f3a3764316a5b112e48d5dd2f6"                    # the commit those files were checked at (= tt-model.yaml)
PKG_SUBDIR = "weights"
SHA_FILE = pathlib.Path(__file__).resolve().parent / "weights_sha256.txt"
ROOT = pathlib.Path(__file__).resolve().parent.parent
LEGACY = ("~/models/q4-p100a-w-a15k64", "/models/q4-p100a-w-a15k64")
EXPERT_FORMAT = "a15k64"                      # tools/convert.py --expert-format (tt_qwen4/a15k.py)
CACHE_NAME = "q4-p100a-w-a15k64"              # a new name: a step-6 BFP4 cache is never taken as complete
TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json")
_resolved: pathlib.Path | None = None


def log(msg: str):
    print(f"weights: {msg}", flush=True)


def source() -> str:
    s = os.environ.get("Q4_WEIGHTS_SOURCE", "").strip().lower()
    if s and s not in ("local", "hf", "dir"):
        raise ValueError(f"Q4_WEIGHTS_SOURCE={s!r}: expected local, hf or dir")
    return s


def ngram_format() -> str:
    return os.environ.get("Q4_NGRAM", "int4")


def checksums() -> dict:
    out = {}
    for line in SHA_FILE.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            sha, name = line.split()
            out[name] = sha
    return out


def needed(fmt: str | None = None) -> list[str]:
    """the files a server start reads, for one n-gram format (manifest.json not counted: it is written last)"""
    fmt = fmt or ngram_format()
    return [n for n in checksums() if not (n.startswith("ngram.") and n != f"ngram.{fmt}.q4ng")]


def missing(d: pathlib.Path, fmt: str | None = None) -> list[str]:
    """files of `needed` absent from d (the n-gram table also counts under its pre-rename name ngram.<fmt>.bin)"""
    if not (d / "manifest.json").exists():
        return ["manifest.json"]
    return [n for n in needed(fmt) if not _path(d, n).exists()]


def _path(d: pathlib.Path, n: str) -> pathlib.Path:
    from .ngram import table_path
    return table_path(d, n.split(".")[1]) if n.startswith("ngram.") else d / n


def cache_dir() -> pathlib.Path:
    if os.environ.get("Q4_CACHE"):
        return pathlib.Path(os.environ["Q4_CACHE"]).expanduser()
    if os.environ.get("TT_DIT_CACHE_DIR"):                     # tt-model's per-model writable cache mount
        return pathlib.Path(os.environ["TT_DIT_CACHE_DIR"]) / CACHE_NAME
    return pathlib.Path.home() / ".cache" / "tt-qwen4" / CACHE_NAME


# ------------------------------------------------------------------ downloads with progress lines
def _hub_dir(repo: str) -> pathlib.Path:
    from huggingface_hub import constants
    return pathlib.Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def _rchar() -> int:
    """bytes this process has read so far (sockets included; Linux): the Hub's xet transfer fills a blob only when
    the whole file is there, so blob sizes alone show nothing for minutes"""
    try:
        for line in open("/proc/self/io"):
            if line.startswith("rchar:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _progress(repo: str, total: float, stop: threading.Event, every: float = 30.0):
    blobs = _hub_dir(repo) / "blobs"
    t0, r0 = time.time(), _rchar()
    while not stop.wait(every):
        done = sum(f.stat().st_size for f in blobs.glob("*") if not f.name.endswith(".incomplete")) \
            if blobs.exists() else 0
        got = _rchar() - r0
        rate = got / max(time.time() - t0, 1)
        log(f"download {repo}: {got / 1e9:.1f} GB received ({rate / 1e6:.0f} MB/s), {done / 1e9:.1f} GB of files "
            f"complete, of ~{total / 1e9:.0f} GB")


def snapshot(repo: str, revision: str, patterns: list[str], total: float) -> pathlib.Path:
    from huggingface_hub import snapshot_download
    log(f"{repo}@{revision[:8]}: fetching ~{total / 1e9:.0f} GB into the Hugging Face cache "
        f"({_hub_dir(repo).parent}); progress every 30 s")
    stop = threading.Event()
    th = threading.Thread(target=_progress, args=(repo, total, stop), daemon=True)
    th.start()
    t0 = time.time()
    try:
        p = pathlib.Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))
    finally:
        stop.set()
    log(f"{repo}@{revision[:8]}: ready in {time.time() - t0:.0f} s")
    return p


# ------------------------------------------------------------------ the three sources
def from_local() -> pathlib.Path:
    out = cache_dir()
    fmt = ngram_format()
    if not missing(out, fmt) and (out / ".complete").exists():
        log(f"local: converted weights in {out}")
        return out
    if os.environ.get("Q4_BF16_DIR"):
        bf16 = pathlib.Path(os.environ["Q4_BF16_DIR"]).expanduser()
        log(f"local: BF16 checkpoint from Q4_BF16_DIR={bf16}")
    else:
        rev = QWEN_REVISION                 # not TT_MODEL_WEIGHTS_REVISION: that pins the converted weights (hf)
        free = shutil.disk_usage(_hub_dir(QWEN_REPO).parent if _hub_dir(QWEN_REPO).parent.exists()
                                 else pathlib.Path.home()).free
        log(f"local: first start, {free / 1e9:.0f} GB free for the download "
            f"(~{QWEN_BYTES / 1e9:.0f} GB, plus ~34 GB for the conversion)")
        bf16 = snapshot(QWEN_REPO, rev, QWEN_PATTERNS, QWEN_BYTES)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "tools" / "convert.py"), "--out", str(out), "--bf16", str(bf16),
           "--parts", "small,dense,experts,ngram", "--layers", "0-40", "--ngram-format", fmt,
           "--revision", QWEN_REVISION, "--expert-format", EXPERT_FORMAT]
    log(f"local: converting into {out} (experts {EXPERT_FORMAT}, dense BFP8, n-gram {fmt}; resumable): {' '.join(cmd[1:])}")
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(cmd, check=True, env=env)
    gone = missing(out, fmt)
    if gone:
        raise RuntimeError(f"conversion finished without {len(gone)} files (first: {gone[0]})")
    (out / ".complete").write_text(json.dumps({"revision": QWEN_REVISION, "ngram": fmt, "experts": EXPERT_FORMAT,
                                               "seconds": round(time.time() - t0)}) + "\n")
    log(f"local: conversion done in {time.time() - t0:.0f} s")
    report_sums(out, fmt)
    return out


def report_sums(d: pathlib.Path, fmt: str):
    """compare a local conversion with the published list (from the manifest's sha256s; no re-hashing)"""
    sums = checksums()
    man = json.load(open(d / "manifest.json"))["files"]
    alias = {f"ngram.{fmt}.bin": f"ngram.{fmt}.q4ng"}
    same = diff = 0
    for k, meta in man.items():
        n = alias.get(k, k)
        if n in sums:
            same += sums[n] == meta["sha256"]
            diff += sums[n] != meta["sha256"]
    log(f"sha256 vs {SHA_FILE.name}: {same} identical, {diff} different (of {len(man)} converted files)")


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(d: pathlib.Path, names: list[str]):
    """every file against weights_sha256.txt, once per (file, size, mtime): the result is kept in Q4_CACHE"""
    sums = checksums()
    db_path = cache_dir() / "verified.json"
    db = json.loads(db_path.read_text()) if db_path.exists() else {}
    t0, todo = time.time(), 0
    for i, n in enumerate(names):
        p = _path(d, n)
        st = p.stat()
        key = f"{p.resolve()}:{st.st_size}:{int(st.st_mtime)}"
        if db.get(key) == sums[n]:
            continue
        todo += 1
        got = _sha256(p)
        if got != sums[n]:
            raise RuntimeError(f"{n}: sha256 {got} != {sums[n]} ({SHA_FILE.name}); delete it and start again")
        db[key] = got
        if todo % 200 == 0:
            log(f"sha256 checked {i + 1}/{len(names)} files ({time.time() - t0:.0f} s)")
    if todo:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db_path.write_text(json.dumps(db))
        log(f"sha256: {todo} files checked in {time.time() - t0:.0f} s, all match")


def from_hf() -> pathlib.Path:
    fmt = ngram_format()
    names = needed(fmt)
    repo = os.environ.get("Q4_HF_REPO", WEIGHTS_REPO)
    rev = (os.environ.get("Q4_HF_REVISION") or (os.environ.get("TT_MODEL_WEIGHTS_REVISION") if repo == WEIGHTS_REPO
                                                 else None) or (WEIGHTS_REVISION if repo == WEIGHTS_REPO else "main"))
    total = 34e9 if fmt == "int4" else 45e9
    snap = snapshot(repo, rev, [f"{PKG_SUBDIR}/{n}" for n in names] + [f"{PKG_SUBDIR}/manifest.json"], total)
    d = snap / PKG_SUBDIR
    verify(d, names)
    return d


def from_dir() -> pathlib.Path:
    d = os.environ.get("Q4_WEIGHTS")
    if not d:
        raise ValueError("Q4_WEIGHTS_SOURCE=dir needs Q4_WEIGHTS (a tools/convert.py output directory)")
    d = pathlib.Path(d).expanduser()
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"Q4_WEIGHTS={d}: no manifest.json (see tools/convert.py)")
    return d


def resolve() -> pathlib.Path:
    """the converted weights directory; downloads / converts on the first call when the source says so"""
    global _resolved
    if _resolved is not None:
        return _resolved
    s = source()
    if not s:
        for c in (os.environ.get("Q4_WEIGHTS"),) + LEGACY:
            if c and (pathlib.Path(c).expanduser() / "manifest.json").exists():
                _resolved = pathlib.Path(c).expanduser()
                return _resolved
        s = "hf"
    _resolved = {"local": from_local, "hf": from_hf, "dir": from_dir}[s]()
    log(f"{s}: using {_resolved}")
    os.environ["Q4_WEIGHTS"] = str(_resolved)           # tok.py finds tiktoken.model here
    return _resolved


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="resolve the converted weights (download / convert) without the card")
    ap.add_argument("--check", action="store_true", help="also sha256 every file against weights_sha256.txt")
    a = ap.parse_args(argv)
    d = resolve()
    gone = missing(d)
    print(json.dumps({"dir": str(d), "missing": gone[:5], "n_missing": len(gone)}), flush=True)
    if a.check:
        verify(d, needed())
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())
