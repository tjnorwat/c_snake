#!/usr/bin/env python3
"""Round-robin 1v1 arena comparing HCE and any number of SNN1 NNUE models."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RESULT_RE = re.compile(r"result:\s+A W=(\d+)\s+D=(\d+)\s+L=(\d+)\s+score=([0-9.]+)%")
DRAWS_PENT_RE = re.compile(
    r"draws:\s+death=(\d+)\s+cap=(\d+)\s+\|\s+pentanomial:\s+WW=(\d+)\s+WD=(\d+)\s+DD/WL=(\d+)\s+LD=(\d+)\s+LL=(\d+)"
)
TURNS_RE = re.compile(r"avg turns:\s+([0-9.]+)")
SPEED_A_RE = re.compile(r"A speed:\s+(\d+) nodes/move,\s+(\d+) nodes/s")
SPEED_B_RE = re.compile(r"B speed:\s+(\d+) nodes/move,\s+(\d+) nodes/s")
BENCH_NPS_RE = re.compile(r"bench:.*nps=(\d+)")


def parse_contender(raw: str) -> tuple[str, str, dict[str, int]]:
    overrides: dict[str, int] = {}
    spec = raw
    if "@" in raw:
        spec, ov_str = raw.rsplit("@", 1)
        for item in ov_str.split(","):
            item = item.strip()
            if not item:
                continue
            k, v = item.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k not in ("c", "t", "f"):
                raise SystemExit(f"Unknown contender override '{k}' in '{raw}' (use c=, t=, f=)")
            overrides[k] = int(v, 0)
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name.strip(), path.strip(), overrides
    if spec == "hce":
        return "hce", "hce", overrides
    return Path(spec).stem, spec, overrides


def fit_elo(names: list[str], wins: list[list[float]], games: list[list[int]], anchor: str) -> dict[str, float]:
    n = len(names)
    ratings = [0.0] * n
    lr = 20.0
    for _ in range(400):
        grad = [0.0] * n
        for i in range(n):
            for j in range(i + 1, n):
                g = games[i][j]
                if g == 0:
                    continue
                exp_i = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
                diff = wins[i][j] - g * exp_i
                grad[i] += diff
                grad[j] -= diff
        for i in range(n):
            ratings[i] += lr * grad[i] / max(1, sum(games[i]))
        lr *= 0.995

    # Anchor Elo to HCE (or first contender) = 0.0.
    anchor_idx = names.index(anchor) if anchor in names else 0
    base = ratings[anchor_idx]
    return {names[i]: max(-1000.0, min(1000.0, ratings[i] - base)) for i in range(n)}


def calibrate_nps(bin_path: str, path: str, seed: int, threads: int = 1, repeats: int = 3) -> int:
    vals: list[int] = []
    for _ in range(repeats):
        cmd = [
            bin_path,
            "--a",
            path,
            "--bench",
            "--depth",
            "20",
            "--nodes",
            "12000",
            "--threads",
            str(threads),
            "--seed",
            str(seed),
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        m = BENCH_NPS_RE.search(proc.stdout)
        if not m:
            raise RuntimeError(f"Could not parse bench output for {path}:\n{proc.stdout}")
        vals.append(int(m.group(1)))
    vals.sort()
    return vals[len(vals) // 2]


def run_arena_shard(
    bin_path: str,
    path_a: str,
    path_b: str,
    games: int,
    depth: int,
    nodes_a: int,
    nodes_b: int,
    time_ms: int,
    max_turns: int,
    seed: int,
    threads_a: int = 1,
    threads_b: int = 1,
    contempt_a: int = 0,
    contempt_b: int = 0,
    flags_a: int | None = None,
    flags_b: int | None = None,
) -> tuple[int, int, int, float, int, int, int, int, int, int, int, int, int, int, int, int]:
    cmd = [
        bin_path,
        "--a",
        path_a,
        "--b",
        path_b,
        "--games",
        str(games),
        "--depth",
        str(depth),
        "--nodes-a",
        str(nodes_a),
        "--nodes-b",
        str(nodes_b),
        "--time-ms",
        str(time_ms),
        "--threads-a",
        str(threads_a),
        "--threads-b",
        str(threads_b),
        "--contempt-a",
        str(contempt_a),
        "--contempt-b",
        str(contempt_b),
        "--max-turns",
        str(max_turns),
        "--seed",
        str(seed),
    ]
    if flags_a is not None:
        cmd += ["--flags-a", hex(flags_a)]
    if flags_b is not None:
        cmd += ["--flags-b", hex(flags_b)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Could not parse arena output:\n{proc.stdout}")
    aw, dr, al = int(m.group(1)), int(m.group(2)), int(m.group(3))
    mp = DRAWS_PENT_RE.search(proc.stdout)
    if mp:
        dd_d, cap_d, ww, wd, ddwl, ld, ll = (int(mp.group(k)) for k in range(1, 8))
    else:
        dd_d, cap_d, ww, wd, ddwl, ld, ll = dr, 0, 0, 0, 0, 0, 0
    mt = TURNS_RE.search(proc.stdout)
    avg_turns = float(mt.group(1)) if mt else 0.0
    sa = SPEED_A_RE.search(proc.stdout)
    sb = SPEED_B_RE.search(proc.stdout)
    anpm, anps = (int(sa.group(1)), int(sa.group(2))) if sa else (0, 0)
    bnpm, bnps = (int(sb.group(1)), int(sb.group(2))) if sb else (0, 0)
    return aw, dr, al, avg_turns, games, anpm, anps, bnpm, bnps, dd_d, cap_d, ww, wd, ddwl, ld, ll


def main() -> None:
    ap = argparse.ArgumentParser(description="Round-robin 1v1 tournament via ./arena (parallelized across shards).")
    ap.add_argument("contenders", nargs="+", help="Entries as 'hce', 'weights.bin', or 'label=path'")
    ap.add_argument("--bin", default="./arena")
    ap.add_argument("--games", type=int, default=200, help="Even number of mirrored games per pair")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--time-ms", type=int, default=0)
    ap.add_argument(
        "--calibrate-ms",
        type=float,
        default=0.0,
        help="Auto-calibrate per-contender --nodes budgets to match MS on this CPU (uses full workers, zero jitter)",
    )
    ap.add_argument(
        "--gauntlet",
        action="store_true",
        help="Play only contenders[1:] vs contenders[0] instead of full round-robin",
    )
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1, help="Search threads per arena process")
    ap.add_argument("--contempt", type=int, default=0, help="Contempt for both players")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel ./arena processes (0 = auto: 8 for --time-ms, up to 20 otherwise)",
    )
    args = ap.parse_args()

    if len(args.contenders) < 2:
        raise SystemExit("Need at least 2 contenders")
    if args.games < 2 or args.games % 2 != 0:
        raise SystemExit("--games must be an even integer >= 2")

    if args.calibrate_ms > 0.0 and args.time_ms > 0:
        raise SystemExit("Pass either --calibrate-ms or --time-ms, not both")

    parsed = [parse_contender(c) for c in args.contenders]
    names = [p[0] for p in parsed]
    paths = [p[1] for p in parsed]
    ov_list = [p[2] for p in parsed]
    c_threads = [ov.get("t", args.threads) for ov in ov_list]
    c_contempt = [ov.get("c", args.contempt) for ov in ov_list]
    c_flags = [ov.get("f") for ov in ov_list]
    max_t = max(c_threads)
    n = len(names)

    cpus = os.cpu_count() or 4
    if args.workers > 0:
        workers = args.workers
    elif max_t > 1:
        workers = max(1, cpus // max_t)
    elif args.time_ms > 0:
        workers = max(1, min(8, cpus // 3))
    else:
        workers = max(1, min(20, cpus - 2))

    node_budgets = [args.nodes] * n
    if args.calibrate_ms > 0.0:
        print(f"calibrating per-contender budgets for {args.calibrate_ms:.1f} ms equivalent (3x median, shared seed):", flush=True)
        for i in range(n):
            nps = calibrate_nps(args.bin, paths[i], args.seed + 90000, threads=c_threads[i])
            bud = max(100, int(round(nps * args.calibrate_ms / 1000.0)))
            node_budgets[i] = bud
            print(f"  {names[i]}: {nps:,} nps -> {bud:,} nodes/move", flush=True)
        print(flush=True)

    pairs_total = args.games // 2
    match_order: list[tuple[int, int]] = []
    if args.gauntlet:
        for j in range(1, n):
            match_order.append((0, j))
    else:
        for i in range(n):
            for j in range(i + 1, n):
                match_order.append((i, j))
    num_pairs = len(match_order)
    # Fine balanced sharding (~4 shards/worker) prevents tail-wave idle cores.
    target_shards = max(num_pairs, workers * 4)
    shards_per_match = max(1, min(pairs_total, (target_shards + num_pairs - 1) // num_pairs))

    w_mat = [[0] * n for _ in range(n)]
    d_mat = [[0] * n for _ in range(n)]
    l_mat = [[0] * n for _ in range(n)]
    pts = [[0.0] * n for _ in range(n)]
    gms = [[0] * n for _ in range(n)]
    npm_acc = [0.0] * n
    nps_acc = [0.0] * n
    spd_wt = [0.0] * n

    mode = f"depth={args.depth}"
    if args.calibrate_ms > 0.0:
        mode += f" calibrate_ms={args.calibrate_ms:g}"
    elif args.nodes > 0:
        mode += f" nodes={args.nodes}"
    if args.time_ms > 0:
        mode += f" time_ms={args.time_ms}"
    if args.gauntlet:
        mode += " gauntlet"
    print(f"tournament: {n} contenders ({num_pairs} pairs), {args.games} mirrored games/pair ({mode}, workers={workers})\n", flush=True)

    # Build all shard jobs across every matchup so workers stay saturated.
    jobs: list[tuple[int, int, int, int]] = []
    match_shard_counts: dict[tuple[int, int], int] = {}
    for pair_idx, (i, j) in enumerate(match_order):
        base_seed = args.seed + pair_idx * max(10000, args.games * 2)
        base_p, rem_p = divmod(pairs_total, shards_per_match)
        p_off = 0
        cnt = 0
        for s in range(shards_per_match):
            ps = base_p + (1 if s < rem_p else 0)
            if ps == 0:
                continue
            jobs.append((i, j, ps * 2, base_seed + p_off * 2))
            p_off += ps
            cnt += 1
        match_shard_counts[(i, j)] = cnt

    match_agg: dict[tuple[int, int], list[float]] = {
        k: [0.0] * 16 for k in match_order
    }  # aw, dr, al, turns_sum, g_sum, anpm_wt, anps_wt, bnpm_wt, bnps_wt, dd_d, cap_d, ww, wd, ddwl, ld, ll
    match_done: dict[tuple[int, int], int] = {k: 0 for k in match_order}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                run_arena_shard,
                args.bin,
                paths[i],
                paths[j],
                g_shard,
                args.depth,
                node_budgets[i],
                node_budgets[j],
                args.time_ms,
                args.max_turns,
                s_seed,
                c_threads[i],
                c_threads[j],
                c_contempt[i],
                c_contempt[j],
                c_flags[i],
                c_flags[j],
            ): (i, j)
            for i, j, g_shard, s_seed in jobs
        }
        for fut in as_completed(futs):
            i, j = futs[fut]
            aw, dr, al, avg_t, gs, anpm, anps, bnpm, bnps, dd_d, cap_d, ww, wd, ddwl, ld, ll = fut.result()
            wt = max(1.0, avg_t * gs)
            agg = match_agg[(i, j)]
            agg[0] += aw
            agg[1] += dr
            agg[2] += al
            agg[3] += avg_t * gs
            agg[4] += gs
            agg[5] += anpm * wt
            agg[6] += anps * wt
            agg[7] += bnpm * wt
            agg[8] += bnps * wt
            agg[9] += dd_d
            agg[10] += cap_d
            agg[11] += ww
            agg[12] += wd
            agg[13] += ddwl
            agg[14] += ld
            agg[15] += ll
            match_done[(i, j)] += 1
            if match_done[(i, j)] == match_shard_counts[(i, j)]:
                tw, td, tl = int(agg[0]), int(agg[1]), int(agg[2])
                tg = max(1, tw + td + tl)
                sc = (tw + 0.5 * td) / tg
                pent = [int(agg[15]), int(agg[14]), int(agg[13]), int(agg[12]), int(agg[11])]
                n_pairs = sum(pent)
                if n_pairs > 1:
                    var_p = sum(pent[k] * (0.25 * k - sc) ** 2 for k in range(5))
                    se = math.sqrt(var_p / (n_pairs * (n_pairs - 1)))
                else:
                    se = math.sqrt(sc * (1.0 - sc) / tg)
                ci95 = 1.96 * se
                z = (sc - 0.5) / se if se > 0.0 else 0.0
                at = agg[3] / max(1.0, agg[4])
                print(
                    f"  {names[i]} vs {names[j]}: W={tw} D={td} L={tl} "
                    f"({100.0 * sc:.2f}% +/- {100.0 * ci95:.2f}%, z={z:+.2f}, "
                    f"cap_d={int(agg[10])}, avg_turns={at:.1f})",
                    flush=True,
                )

    for i, j in match_order:
        agg = match_agg[(i, j)]
        aw, dr, al = int(agg[0]), int(agg[1]), int(agg[2])

        w_mat[i][j], d_mat[i][j], l_mat[i][j] = aw, dr, al
        w_mat[j][i], d_mat[j][i], l_mat[j][i] = al, dr, aw
        pts[i][j] = aw + 0.5 * dr
        pts[j][i] = al + 0.5 * dr
        gms[i][j] = gms[j][i] = aw + dr + al

        tot_wt = max(1.0, agg[3])
        npm_acc[i] += agg[5]
        nps_acc[i] += agg[6]
        spd_wt[i] += tot_wt
        npm_acc[j] += agg[7]
        nps_acc[j] += agg[8]
        spd_wt[j] += tot_wt

    anchor = "hce" if "hce" in names else names[0]
    elos = fit_elo(names, pts, gms, anchor=anchor)

    if not args.gauntlet:
        # Pairwise matrix (row score % against col).
        col_w = max(8, max(len(nm) for nm in names) + 2)
        print("\nPairwise score% (row vs col):")
        header = " " * col_w + "".join(f"{nm:>{col_w}}" for nm in names)
        print(header)
        for i in range(n):
            row = f"{names[i]:<{col_w}}"
            for j in range(n):
                if i == j:
                    row += f"{'-':>{col_w}}"
                else:
                    pct = 100.0 * pts[i][j] / max(1, gms[i][j])
                    row += f"{pct:>{col_w - 1}.1f}%"
            print(row)
    else:
        col_w = max(8, max(len(nm) for nm in names) + 2)

    # Standings ranked by Elo.
    print(f"\nStandings (Elo anchored at {anchor} = 0.0):")
    print(f"{'Contender':<{col_w}} {'W':>5} {'D':>5} {'L':>5} {'Score%':>7} {'Elo':>7} {'Nodes/mv':>9} {'Nodes/s':>11}")
    order = sorted(range(n), key=lambda i: elos[names[i]], reverse=True)
    for i in order:
        tw = sum(w_mat[i])
        td = sum(d_mat[i])
        tl = sum(l_mat[i])
        tg = max(1, sum(gms[i]))
        tp = sum(pts[i])
        anpm = npm_acc[i] / max(1.0, spd_wt[i])
        anps = nps_acc[i] / max(1.0, spd_wt[i])
        print(
            f"{names[i]:<{col_w}} {tw:>5} {td:>5} {tl:>5} {100.0 * tp / tg:>6.2f}% "
            f"{elos[names[i]]:>+7.1f} {anpm:>9.0f} {anps:>11.0f}"
        )


if __name__ == "__main__":
    main()
