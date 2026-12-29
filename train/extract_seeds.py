#!/usr/bin/env python3
"""Filter and deduplicate BSLD seed_position snapshots (from live_seeds.bin or selfplay --save-seeds)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from seed_utils import SEED_DTYPE, SEED_FLAG_LOSS, SEED_FLAG_ONLINE, validate_seed_bytes


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract curated endgame seeds from BSLD seed files.")
    ap.add_argument("--input", type=Path, nargs="+", required=True, help="BSLD seed .bin file(s)")
    ap.add_argument("--meta", type=Path, default=None, help="Optional live_games.jsonl for --opp filtering")
    ap.add_argument("--min-len", type=int, default=28, help="Keep positions with max(w_len,b_len) >= L")
    ap.add_argument("--max-len", type=int, default=121)
    ap.add_argument("--min-both-len", type=int, default=0, help="Require min(w_len,b_len) >= L")
    ap.add_argument("--losses-only", action="store_true", help="Keep only positions from lost games (outcome==-1)")
    ap.add_argument("--online-only", action="store_true", help="Keep only live online games")
    ap.add_argument("--opp", type=str, default=None, help="Case-insensitive substring match on opp_name in --meta")
    ap.add_argument("--max-per-game", type=int, default=0, help="Cap kept snapshots per game (0=unlimited)")
    ap.add_argument("--min-turn-gap", type=int, default=1, help="Min turn spacing per game when sampling")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    allowed_hashes: set[int] | None = None
    if args.opp:
        if args.meta is None or not args.meta.is_file():
            raise SystemExit("--opp requires --meta live_games.jsonl")
        needle = args.opp.lower()
        allowed_hashes = set()
        for line in args.meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if needle in str(obj.get("opp_name", "")).lower():
                allowed_hashes.add(int(obj["id_hash"]))
        print(f"meta filter --opp={args.opp!r}: matched {len(allowed_hashes)} games")

    kept: list[np.ndarray] = []
    seen_pos: set[bytes] = set()
    per_game_cnt: dict[tuple[int, int], int] = {}
    per_game_last_turn: dict[tuple[int, int], int] = {}
    total_in = 0

    for fidx, path in enumerate(args.input):
        raw = path.read_bytes()
        ok, msg, seeds = validate_seed_bytes(raw)
        if not ok or seeds is None:
            raise SystemExit(f"{path}: invalid seed file: {msg}")
        total_in += len(seeds)

        for i in range(len(seeds)):
            s = seeds[i]
            wl = int(s["w_len"])
            bl = int(s["b_len"])
            mx = max(wl, bl)
            mn = min(wl, bl)
            if mx < args.min_len or mx > args.max_len or mn < args.min_both_len:
                continue
            flags = int(s["flags"])
            if args.online_only and (flags & SEED_FLAG_ONLINE) == 0:
                continue
            if args.losses_only and int(s["outcome"]) != -1 and (flags & SEED_FLAG_LOSS) == 0:
                continue
            gid = int(s["game_id"])
            if allowed_hashes is not None and gid not in allowed_hashes:
                continue

            gkey = (fidx, gid)
            turn = int(s["turn"])
            if args.max_per_game > 0 and per_game_cnt.get(gkey, 0) >= args.max_per_game:
                continue
            prev_t = per_game_last_turn.get(gkey)
            if prev_t is not None and turn >= prev_t and (turn - prev_t) < args.min_turn_gap:
                continue

            wn = int(s["w_body_n"])
            bn = int(s["b_body_n"])
            sig = hashlib.blake2b(
                int(s["food_lo"]).to_bytes(8, "little")
                + int(s["food_hi"]).to_bytes(8, "little")
                + bytes([wn, bn, int(s["w_health"]), int(s["b_health"])])
                + s["w_body"][:wn].tobytes()
                + s["b_body"][:bn].tobytes(),
                digest_size=16,
            ).digest()
            if sig in seen_pos:
                continue
            seen_pos.add(sig)
            per_game_cnt[gkey] = per_game_cnt.get(gkey, 0) + 1
            per_game_last_turn[gkey] = turn
            kept.append(s)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if kept:
        arr = np.stack(kept).astype(SEED_DTYPE, copy=False)
        arr.tofile(args.out)
        mx_arr = np.maximum(arr["w_len"], arr["b_len"])
        print(
            f"extracted {len(arr)} / {total_in} seeds -> {args.out} ({args.out.stat().st_size} B) | "
            f"max_len min={int(mx_arr.min())} med={int(np.median(mx_arr))} max={int(mx_arr.max())} | "
            f"losses={int((arr['outcome'] == -1).sum())} wins={int((arr['outcome'] == 1).sum())} draws={int((arr['outcome'] == 0).sum())}"
        )
    else:
        args.out.write_bytes(b"")
        print(f"extracted 0 / {total_in} seeds -> {args.out}")


if __name__ == "__main__":
    main()
