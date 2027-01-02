#!/usr/bin/env python3
"""Launch multiple ./selfplay worker processes in parallel and concatenate shards."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel Battlesnake Duels self-play launcher.")
    ap.add_argument("--bin", default="./selfplay")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, min(20, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--depth-hi", type=int, default=0)
    ap.add_argument("--depth-hi-len", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--open-noise-turns", type=int, default=6)
    ap.add_argument("--open-eps", type=float, default=0.30)
    ap.add_argument("--mid-eps", type=float, default=0.02)
    ap.add_argument("--food-boost-chance", type=int, default=0)
    ap.add_argument("--food-boost-min", type=int, default=3)
    ap.add_argument("--food-boost-until-len", type=int, default=0)
    ap.add_argument("--record-min-len", type=int, default=0)
    ap.add_argument("--seed-file", type=Path, default=None)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--save-seeds", type=Path, default=None)
    ap.add_argument("--save-seeds-min-len", type=int, default=30)
    ap.add_argument("--save-seeds-per-game", type=int, default=1)
    ap.add_argument("--save-seeds-stride", type=int, default=10)
    ap.add_argument("--format", default="v1", choices=["v1", "v2"])
    ap.add_argument("--nnue", default=None)
    ap.add_argument("--nnue-b", default=None)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    workers = max(1, min(args.workers, args.games))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base, rem = divmod(args.games, workers)

    procs: list[tuple[int, Path, subprocess.Popen[str]]] = []
    shards: list[Path] = []
    seed_shards: list[Path] = []
    offset = 0
    t0 = time.monotonic()

    if args.save_seeds is not None:
        args.save_seeds.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"run_selfplay: games={args.games} workers={workers} depth={args.depth} "
        f"eval={args.nnue or 'HCE'} opp={args.nnue_b or args.nnue or 'HCE'} out={args.out}"
    )

    for w in range(workers):
        g = base + (1 if w < rem else 0)
        shard = args.out.parent / f".{args.out.stem}_shard{w:02d}.bin"
        shards.append(shard)
        cmd = [
            args.bin,
            "--games",
            str(g),
            "--depth",
            str(args.depth),
            "--depth-hi",
            str(args.depth_hi),
            "--depth-hi-len",
            str(args.depth_hi_len),
            "--nodes",
            str(args.nodes),
            "--max-turns",
            str(args.max_turns),
            "--open-noise-turns",
            str(args.open_noise_turns),
            "--open-eps",
            str(args.open_eps),
            "--mid-eps",
            str(args.mid_eps),
            "--food-boost-chance",
            str(args.food_boost_chance),
            "--food-boost-min",
            str(args.food_boost_min),
            "--food-boost-until-len",
            str(args.food_boost_until_len),
            "--record-min-len",
            str(args.record_min_len),
            "--format",
            args.format,
            "--seed",
            str(args.seed + w * 1000003),
            "--game-offset",
            str(offset),
            "--seed-offset",
            str(args.seed_offset),
            "--out",
            str(shard),
        ]
        if args.nnue:
            cmd.extend(["--nnue", args.nnue])
        if args.nnue_b:
            cmd.extend(["--nnue-b", args.nnue_b])
        if args.seed_file is not None:
            cmd.extend(["--seed-file", str(args.seed_file)])
        if args.save_seeds is not None:
            s_shard = args.save_seeds.parent / f".{args.save_seeds.stem}_shard{w:02d}.bin"
            seed_shards.append(s_shard)
            cmd.extend([
                "--save-seeds", str(s_shard),
                "--save-seeds-min-len", str(args.save_seeds_min_len),
                "--save-seeds-per-game", str(args.save_seeds_per_game),
                "--save-seeds-stride", str(args.save_seeds_stride),
            ])
        offset += g
        procs.append((w, shard, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    failed = False
    for w, _, p in procs:
        out, err = p.communicate()
        last = next((ln for ln in reversed(out.splitlines()) if ln.startswith("done:")), "")
        if p.returncode != 0:
            failed = True
            print(f"worker {w} FAILED (rc={p.returncode}): {err.strip()}")
        elif last:
            print(f"  worker {w:02d}: {last}")

    if failed:
        for s in shards:
            s.unlink(missing_ok=True)
        for s in seed_shards:
            s.unlink(missing_ok=True)
        raise SystemExit(1)

    total_bytes = 0
    with args.out.open("wb") as dst:
        for s in shards:
            total_bytes += s.stat().st_size
            with s.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1 << 20)
            s.unlink()

    if args.save_seeds is not None:
        seed_bytes = 0
        with args.save_seeds.open("wb") as dst:
            for s in seed_shards:
                seed_bytes += s.stat().st_size
                with s.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                s.unlink()
        if seed_bytes % 296 != 0:
            raise RuntimeError(f"Seed output byte size {seed_bytes} is not a multiple of 296")
        print(f"merged seeds {args.save_seeds}: {seed_bytes // 296} seeds ({seed_bytes / (1024 * 1024):.1f} MiB)")

    rec_bytes = 192 if args.format == "v2" else 64
    if total_bytes % rec_bytes != 0:
        raise RuntimeError(f"Output byte size {total_bytes} is not a multiple of {rec_bytes}")

    total_pos = total_bytes // rec_bytes
    dt = time.monotonic() - t0
    print(
        f"merged {args.out}: {total_pos} positions ({total_bytes / (1024 * 1024):.1f} MiB) "
        f"across {args.games} games in {dt:.2f}s ({args.games / dt:.1f} games/s, {total_pos / dt:.0f} pos/s)"
    )


if __name__ == "__main__":
    main()
