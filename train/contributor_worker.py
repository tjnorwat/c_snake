#!/usr/bin/env python3
"""Contributor CLI worker: fetches job specs from collector, runs ./selfplay, uploads gzipped TRV2."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def http_get_json(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={"X-Contributor-Token": token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def safe_eval_filename(name: str, sha: str) -> str:
    base = Path(name or "").name
    clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in base)
    if not clean or clean in (".", "..") or not clean.endswith(".bin"):
        return f"eval_{sha[:12]}.bin"
    return clean


def resolve_eval_by_sha(
    base: str, args: argparse.Namespace, want_sha: str, want_name: str, is_primary: bool
) -> Path:
    if is_primary and args.nnue is not None and args.nnue.is_file():
        local_sha = sha256_file(args.nnue)
        if local_sha == want_sha:
            return args.nnue
        if args.no_auto_update:
            raise SystemExit(
                f"local --nnue SHA256 {local_sha[:12]}... != collector {want_sha[:12]}... "
                f"(expected {want_name})"
            )

    eval_dir = args.nnue.parent if args.nnue is not None else args.eval_dir
    target = eval_dir / safe_eval_filename(want_name, want_sha)
    if target.is_file() and sha256_file(target) == want_sha:
        return target

    if args.no_auto_update:
        raise SystemExit(f"missing local eval matching collector SHA256 {want_sha[:12]}... ({target})")

    endpoint = f"{base}/eval" if is_primary else f"{base}/eval/{want_sha}"
    req = urllib.request.Request(endpoint, headers={"X-Contributor-Token": args.token})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            eval_data = r.read()
            hdr_sha = r.headers.get("X-Eval-Sha256", "")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise SystemExit(
                f"collector does not expose {endpoint} (404); update collector_server.py or place {target} locally"
            )
        raise SystemExit(f"eval download failed ({exc.code}): {exc.read().decode('utf-8', errors='replace')}")

    got_sha = hashlib.sha256(eval_data).hexdigest()
    if got_sha != want_sha or (hdr_sha and hdr_sha != want_sha):
        raise RuntimeError(
            f"downloaded eval SHA256 mismatch: got {got_sha[:12]}..., expected {want_sha[:12]}..."
        )

    eval_dir.mkdir(parents=True, exist_ok=True)
    tmp = eval_dir / f".{target.name}.{os.getpid()}.tmp"
    tmp.write_bytes(eval_data)
    tmp.replace(target)
    print(
        f"downloaded eval: {target} ({len(eval_data) / (1024 * 1024):.2f} MiB, sha={got_sha[:12]}...)",
        flush=True,
    )
    return target


def resolve_eval_path(base: str, args: argparse.Namespace, job: dict) -> Path:
    return resolve_eval_by_sha(base, args, str(job["eval_sha256"]), str(job.get("eval_name", "")), is_primary=True)


def run_one_job(args: argparse.Namespace) -> bool:
    base = args.server.rstrip("/")
    try:
        job = http_get_json(f"{base}/job", args.token)
    except urllib.error.HTTPError as exc:
        if exc.code == 410:
            print("no jobs remaining (server reached max_jobs); exiting", flush=True)
            return False
        raise SystemExit(f"job request failed ({exc.code}): {exc.read().decode('utf-8', errors='replace')}")

    nnue_path = resolve_eval_path(base, args, job)
    local_sha = str(job["eval_sha256"])
    opp_sha = str(job.get("eval_b_sha256", "") or "")
    nnue_b_path: Path | None = None
    if opp_sha and opp_sha != local_sha:
        nnue_b_path = resolve_eval_by_sha(base, args, opp_sha, str(job.get("eval_b_name", "")), is_primary=False)

    with tempfile.TemporaryDirectory(prefix="bs_contrib_") as td:
        td_path = Path(td)
        seed_path: Path | None = None
        if job.get("has_seed_pack"):
            seed_path = td_path / "seed_pack.bin"
            req = urllib.request.Request(f"{base}/seed-pack", headers={"X-Contributor-Token": args.token})
            with urllib.request.urlopen(req, timeout=60) as r:
                seed_data = r.read()
            seed_sha = hashlib.sha256(seed_data).hexdigest()
            if job.get("seed_pack_sha256") and seed_sha != job["seed_pack_sha256"]:
                raise RuntimeError("downloaded seed pack SHA256 mismatch")
            seed_path.write_bytes(seed_data)

        out_bin = td_path / "shard.bin"
        games = args.games if args.games > 0 else int(job["games"])
        workers = max(1, min(args.workers, games))
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve().parent / "run_selfplay.py"),
            "--bin",
            str(args.bin.resolve()),
            "--games",
            str(games),
            "--workers",
            str(workers),
            "--depth",
            str(job["depth"]),
            "--depth-hi",
            str(job["depth_hi"]),
            "--depth-hi-len",
            str(job["depth_hi_len"]),
            "--nodes",
            str(job["nodes"]),
            "--max-turns",
            str(job["max_turns"]),
            "--open-noise-turns",
            str(job["open_noise_turns"]),
            "--open-eps",
            str(job["open_eps"]),
            "--mid-eps",
            str(job["mid_eps"]),
            "--food-boost-chance",
            str(job["food_boost_chance"]),
            "--food-boost-min",
            str(job["food_boost_min"]),
            "--food-boost-until-len",
            str(job["food_boost_until_len"]),
            "--record-min-len",
            str(job["record_min_len"]),
            "--format",
            "v2",
            "--seed",
            str(job["seed"]),
            "--nnue",
            str(nnue_path.resolve()),
            "--out",
            str(out_bin),
        ]
        if nnue_b_path is not None:
            cmd.extend(["--nnue-b", str(nnue_b_path.resolve())])
        seed_offset = int(job.get("seed_offset", 0))
        if seed_path is not None:
            cmd.extend(["--seed-file", str(seed_path), "--seed-offset", str(seed_offset)])

        subprocess.run(cmd, check=True)
        raw = out_bin.read_bytes()
        raw_sha = hashlib.sha256(raw).hexdigest()
        gz = gzip.compress(raw, compresslevel=6)
        # Store exact parameters so collector can deterministically replay & spot-check worker 0.
        job_meta = dict(job)
        job_meta["games"] = games
        job_meta["workers"] = workers
        job_meta["game_offset"] = 0
        job_meta["seed_offset"] = seed_offset if seed_path is not None else 0

        if args.dry_run:
            print(f"dry-run: generated {len(raw) // 192} positions ({len(gz)} B gz, sha={raw_sha[:12]}...)")
            return True

        req = urllib.request.Request(
            f"{base}/upload",
            data=gz,
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Encoding": "gzip",
                "X-Contributor-Token": args.token,
                "X-Eval-Sha256": local_sha,
                "X-Shard-Sha256": raw_sha,
                "X-Job-Meta": json.dumps(job_meta),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                print(f"uploaded: {r.status} {r.read().decode('utf-8')}")
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"upload failed ({exc.code}): {exc.read().decode('utf-8', errors='replace')}")
        return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Battlesnake distributed self-play contributor worker.")
    ap.add_argument("--server", required=True, help="Collector base URL (e.g. http://127.0.0.1:8780)")
    ap.add_argument("--token", default=os.environ.get("BS_CONTRIBUTOR_TOKEN", ""), help="Contributor token")
    ap.add_argument("--nnue", type=Path, default=None, help="Optional local NNUE weights (auto-downloads from /eval if omitted or outdated)")
    ap.add_argument("--eval-dir", type=Path, default=Path("data"), help="Directory for auto-downloaded NNUE weights")
    ap.add_argument("--no-auto-update", action="store_true", help="Fail instead of downloading updated weights from /eval")
    ap.add_argument("--bin", type=Path, default=Path("./selfplay"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--games", type=int, default=0, help="Override job game count (0=use server spec)")
    ap.add_argument("--jobs", type=int, default=1, help="Number of jobs to run (0=loop forever)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    done = 0
    while args.jobs == 0 or done < args.jobs:
        if not run_one_job(args):
            break
        done += 1


if __name__ == "__main__":
    main()
