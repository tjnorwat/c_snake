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


def run_one_job(args: argparse.Namespace) -> None:
    base = args.server.rstrip("/")
    job = http_get_json(f"{base}/job", args.token)

    local_sha = sha256_file(args.nnue)
    if local_sha != job["eval_sha256"]:
        raise SystemExit(
            f"local --nnue SHA256 {local_sha[:12]}... != collector {job['eval_sha256'][:12]}... "
            f"(expected {job['eval_name']})"
        )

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
            str(args.nnue),
            "--out",
            str(out_bin),
        ]
        if seed_path is not None:
            cmd.extend(["--seed-file", str(seed_path)])

        subprocess.run(cmd, check=True)
        raw = out_bin.read_bytes()
        raw_sha = hashlib.sha256(raw).hexdigest()
        gz = gzip.compress(raw, compresslevel=6)
        # Store exact parameters so collector can deterministically replay & spot-check worker 0.
        job_meta = dict(job)
        job_meta["games"] = games
        job_meta["workers"] = workers
        job_meta["game_offset"] = 0

        if args.dry_run:
            print(f"dry-run: generated {len(raw) // 192} positions ({len(gz)} B gz, sha={raw_sha[:12]}...)")
            return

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


def main() -> None:
    ap = argparse.ArgumentParser(description="Battlesnake distributed self-play contributor worker.")
    ap.add_argument("--server", required=True, help="Collector base URL (e.g. http://127.0.0.1:8780)")
    ap.add_argument("--token", default=os.environ.get("BS_CONTRIBUTOR_TOKEN", ""), help="Contributor token")
    ap.add_argument("--nnue", type=Path, required=True, help="Local copy of the active NNUE weights")
    ap.add_argument("--bin", type=Path, default=Path("./selfplay"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--games", type=int, default=0, help="Override job game count (0=use server spec)")
    ap.add_argument("--jobs", type=int, default=1, help="Number of jobs to run (0=loop forever)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    done = 0
    while args.jobs == 0 or done < args.jobs:
        run_one_job(args)
        done += 1


if __name__ == "__main__":
    main()
