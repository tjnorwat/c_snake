#!/usr/bin/env python3
"""Verify quarantined TRV2 shards (bounds + deterministic replay spot-check) and promote to approved/."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from seed_utils import RECORD_V2_DTYPE, validate_trv2_bytes


def spot_check_shard(
    selfplay_bin: str,
    nnue_path: Path,
    nnue_b_path: Path | None,
    seed_pack: Path | None,
    recs: np.ndarray,
    job: dict,
    n_check_games: int = 1,
) -> tuple[bool, str]:
    """Deterministically replay first n_check_games of worker 0 and verify exact TRV2 byte parity."""
    if job.get("has_seed_pack") and (seed_pack is None or not seed_pack.is_file()):
        return False, "shard requires --seed-pack for replay spot-check"

    with tempfile.TemporaryDirectory(prefix="bs_verify_") as td:
        out_p = Path(td) / "replay.bin"
        cmd = [
            selfplay_bin,
            "--games",
            str(n_check_games),
            "--depth",
            str(job["depth"]),
            "--depth-hi",
            str(job.get("depth_hi", 0)),
            "--depth-hi-len",
            str(job.get("depth_hi_len", 0)),
            "--nodes",
            str(job.get("nodes", 0)),
            "--max-turns",
            str(job["max_turns"]),
            "--open-noise-turns",
            str(job["open_noise_turns"]),
            "--open-eps",
            str(job["open_eps"]),
            "--mid-eps",
            str(job["mid_eps"]),
            "--food-boost-chance",
            str(job.get("food_boost_chance", 0)),
            "--food-boost-min",
            str(job.get("food_boost_min", 1)),
            "--food-boost-until-len",
            str(job.get("food_boost_until_len", 0)),
            "--record-min-len",
            str(job.get("record_min_len", 0)),
            "--format",
            "v2",
            "--seed",
            str(int(job["seed"]) + 0 * 1000003),
            "--game-offset",
            "0",
            "--seed-offset",
            str(int(job.get("seed_offset", 0))),
            "--nnue",
            str(nnue_path),
            "--out",
            str(out_p),
        ]
        if nnue_b_path is not None:
            cmd.extend(["--nnue-b", str(nnue_b_path)])
        if seed_pack is not None and job.get("has_seed_pack"):
            cmd.extend(["--seed-file", str(seed_pack)])

        subprocess.run(cmd, check=True, capture_output=True, text=True)
        replay = np.fromfile(out_p, dtype=RECORD_V2_DTYPE)
        total_checked = 0
        for gid in range(n_check_games):
            exp = replay[replay["game_id"] == gid]
            got = recs[recs["game_id"] == gid]
            if len(exp) != len(got):
                return False, f"replay len mismatch for game_id={gid}: expected {len(exp)}, got {len(got)}"
            if len(exp) > 0 and exp.tobytes() != got.tobytes():
                return False, f"replay bytes mismatch for game_id={gid}"
            total_checked += len(exp)
        return True, f"exact replay match ({total_checked} records across game_id 0..{n_check_games - 1})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & promote quarantined TRV2 shards.")
    ap.add_argument("--data-dir", type=Path, default=Path("collector_data"))
    ap.add_argument("--bin", default="./selfplay")
    ap.add_argument("--nnue", type=Path, required=True)
    ap.add_argument("--nnue-pool", type=Path, nargs="*", default=None, help="Optional opponent NNUE files for cross-play replay checks")
    ap.add_argument("--seed-pack", type=Path, default=None)
    ap.add_argument("--promote", action="store_true", help="Move verified shards into approved/")
    args = ap.parse_args()

    qdir = args.data_dir / "quarantine"
    adir = args.data_dir / "approved"
    adir.mkdir(parents=True, exist_ok=True)

    eval_sha = hashlib.sha256(args.nnue.read_bytes()).hexdigest()
    eval_by_sha: dict[str, Path] = {eval_sha: args.nnue}
    for pp in args.nnue_pool or []:
        if not pp.is_file():
            raise SystemExit(f"--nnue-pool file not found: {pp}")
        eval_by_sha[hashlib.sha256(pp.read_bytes()).hexdigest()] = pp
    meta_files = sorted(qdir.rglob("*.meta.json"))
    if not meta_files:
        print("no quarantined shards found")
        return

    passed = 0
    failed = 0
    for mp in meta_files:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        bp = mp.with_name(mp.name.replace(".meta.json", ".bin"))
        if not bp.is_file():
            print(f"SKIP {mp}: missing {bp.name}")
            failed += 1
            continue
        raw = bp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != meta.get("shard_sha256"):
            print(f"FAIL {bp}: SHA256 mismatch")
            failed += 1
            continue
        if meta.get("eval_sha256") != eval_sha:
            print(f"FAIL {bp}: eval SHA256 mismatch")
            failed += 1
            continue
        ok, msg, recs = validate_trv2_bytes(raw)
        if not ok or recs is None:
            print(f"FAIL {bp}: {msg}")
            failed += 1
            continue
        if not isinstance(meta.get("job"), dict):
            print(f"FAIL {bp}: invalid job metadata")
            failed += 1
            continue
        opp_sha = str(meta["job"].get("eval_b_sha256", "") or "")
        nnue_b_path: Path | None = None
        n_check = 1
        if opp_sha and opp_sha != eval_sha:
            nnue_b_path = eval_by_sha.get(opp_sha)
            if nnue_b_path is None:
                print(f"FAIL {bp}: missing opponent eval {opp_sha[:12]}... (pass via --nnue-pool)")
                failed += 1
                continue
            g_tot = max(1, int(meta["job"].get("games", 1)))
            w_cnt = max(1, min(int(meta["job"].get("workers", 1)), g_tot))
            w0_games = g_tot // w_cnt + (1 if (g_tot % w_cnt) else 0)
            n_check = 2 if w0_games >= 2 else 1
        try:
            ok_r, msg_r = spot_check_shard(
                args.bin, args.nnue, nnue_b_path, args.seed_pack, recs, meta["job"], n_check_games=n_check
            )
        except Exception as exc:
            ok_r, msg_r = False, f"replay error: {exc}"
        if not ok_r:
            print(f"FAIL {bp}: {msg_r}")
            failed += 1
            continue

        print(f"PASS {bp.name} ({meta['contributor']}, {len(recs)} pos): {msg_r}")
        passed += 1
        if args.promote:
            dst_b = adir / f"{meta['contributor']}_{bp.name}"
            dst_m = adir / f"{meta['contributor']}_{mp.name}"
            shutil.move(str(bp), str(dst_b))
            shutil.move(str(mp), str(dst_m))
            # Track approved totals in a file owned solely by verify_shard.py to avoid racing state.json.
            stats_file = args.data_dir / "approved_stats.json"
            approved_pos = 0
            if stats_file.is_file():
                try:
                    approved_pos = int(json.loads(stats_file.read_text(encoding="utf-8")).get("approved_positions", 0))
                except Exception:
                    approved_pos = 0
            stats_tmp = stats_file.with_suffix(".tmp")
            stats_tmp.write_text(json.dumps({"approved_positions": approved_pos + len(recs)}, indent=2), encoding="utf-8")
            stats_tmp.replace(stats_file)

    print(f"summary: {passed} passed, {failed} failed")


if __name__ == "__main__":
    main()
