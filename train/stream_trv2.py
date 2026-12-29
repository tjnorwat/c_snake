#!/usr/bin/env python3
"""Low-RAM streaming TRV2 loader with per-file D4-invariant topology caching directly into VRAM."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from train_nnue import MAX_HEALTH
from train_nnue_v5 import RECORD_V2_DTYPE

RECORD_V2_BYTES = RECORD_V2_DTYPE.itemsize


def _cache_file(cache_dir: Path, data_path: Path, fsize: int) -> Path:
    return cache_dir / f"{data_path.stem}_{fsize}.npz"


def compute_file_topo(
    data_path: Path,
    topo_vec_fn: Callable[..., tuple[np.ndarray, ...]],
    n_int: int,
    n_bool: int,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, ...]:
    fsize = data_path.stat().st_size
    if fsize % RECORD_V2_BYTES != 0:
        raise SystemExit(f"{data_path}: size {fsize} is not a multiple of TRV2 record size {RECORD_V2_BYTES}")
    n = fsize // RECORD_V2_BYTES
    cols = [np.empty(n, dtype=np.int16) for _ in range(n_int)] + [
        np.empty(n, dtype=np.bool_) for _ in range(n_bool)
    ]
    if n == 0:
        return tuple(cols)
    mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
    total = n_int + n_bool
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = mm[s:e]
        res = topo_vec_fn(
            sl["white_head"].astype(np.int64),
            np.ascontiguousarray(sl["white_body_lo"], dtype="<u8"),
            np.ascontiguousarray(sl["white_body_hi"], dtype="<u8"),
            sl["black_head"].astype(np.int64),
            np.ascontiguousarray(sl["black_body_lo"], dtype="<u8"),
            np.ascontiguousarray(sl["black_body_hi"], dtype="<u8"),
            np.ascontiguousarray(sl["food_lo"], dtype="<u8"),
            np.ascontiguousarray(sl["food_hi"], dtype="<u8"),
            sl["white_tail"].astype(np.int64),
            sl["black_tail"].astype(np.int64),
            np.ascontiguousarray(sl["vacate"], dtype=np.uint8),
        )
        for k in range(total):
            cols[k][s:e] = res[k]
    del mm
    return tuple(cols)


def load_or_compute_file_topo(
    data_path: Path,
    cache_dir: Path | None,
    topo_vec_fn: Callable[..., tuple[np.ndarray, ...]],
    n_int: int,
    n_bool: int,
    chunk_size: int = 32768,
) -> tuple[tuple[np.ndarray, ...], bool]:
    fsize = data_path.stat().st_size
    n = fsize // RECORD_V2_BYTES
    total = n_int + n_bool
    if cache_dir is not None:
        cp = _cache_file(cache_dir, data_path, fsize)
        if cp.is_file():
            with np.load(cp, allow_pickle=False) as z:
                if int(z["n"]) == n and int(z["n_int"]) == n_int and int(z["n_bool"]) == n_bool:
                    return tuple(z[f"t_{k}"] for k in range(total)), True
    cols = compute_file_topo(data_path, topo_vec_fn, n_int, n_bool, chunk_size=chunk_size)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = _cache_file(cache_dir, data_path, fsize)
        tmp = cache_dir / f".{cp.stem}.{os.getpid()}.tmp.npz"
        payload = {"n": np.int64(n), "n_int": np.int32(n_int), "n_bool": np.int32(n_bool)}
        for k in range(total):
            payload[f"t_{k}"] = cols[k]
        np.savez(tmp, **payload)
        tmp.replace(cp)
    return cols, False


def stream_load_trv2_gpu(
    paths: list[Path],
    d_weights: list[float],
    d_lambdas: list[float],
    seed: int,
    val_frac: float,
    topo_vec_fn: Callable[..., tuple[np.ndarray, ...]],
    n_int: int,
    n_bool: int,
    cache_dir: Path | None,
    device,
    torch,
):
    """Stream TRV2 files straight into packed CUDA tensors with ~1-2 GiB host RAM peak."""
    rng = np.random.default_rng(seed)
    file_meta: list[tuple[Path, int, int, float, float]] = []
    all_gid_parts: list[np.ndarray] = []
    game_offset = 0
    total = 0

    for data_path, fw, fl in zip(paths, d_weights, d_lambdas):
        fsize = data_path.stat().st_size
        if fsize % RECORD_V2_BYTES != 0:
            raise SystemExit(f"{data_path}: size {fsize} is not a multiple of TRV2 record size {RECORD_V2_BYTES}")
        n = fsize // RECORD_V2_BYTES
        if n == 0:
            continue
        mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
        gids = np.unique(np.asarray(mm["game_id"], dtype=np.uint32))
        del mm
        off = game_offset
        if len(paths) > 1:
            gids = gids + np.uint32(off)
            game_offset = int(gids.max()) + 1
        all_gid_parts.append(gids)
        file_meta.append((data_path, n, off, float(fw), float(fl)))
        total += n

    if not file_meta:
        raise RuntimeError(f"No records loaded from {paths}")

    game_ids = np.unique(np.concatenate(all_gid_parts)) if len(all_gid_parts) > 1 else all_gid_parts[0]
    del all_gid_parts
    rng.shuffle(game_ids)
    n_val_games = max(1, int(len(game_ids) * val_frac)) if len(game_ids) > 1 else 0
    val_ids_arr = np.sort(game_ids[:n_val_games])
    n_games = len(game_ids)
    del game_ids

    # Pass 1b: count train/val rows without loading full records into RAM.
    n_train = 0
    n_val = 0
    for data_path, n, off, _, _ in file_meta:
        if len(val_ids_arr) == 0:
            n_train += n
            continue
        mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
        gid = np.asarray(mm["game_id"], dtype=np.uint32)
        del mm
        if len(paths) > 1:
            gid = gid + np.uint32(off)
        idx_v = np.searchsorted(val_ids_arr, gid)
        is_v = (idx_v < len(val_ids_arr)) & (val_ids_arr[np.minimum(idx_v, len(val_ids_arr) - 1)] == gid)
        vc = int(is_v.sum())
        n_val += vc
        n_train += n - vc

    n_topo = n_int + n_bool

    def alloc_gpu(sz: int):
        vram_mb = sz * (6 * 8 + 7 + 1 + 2 + n_int * 2 + n_bool) / (1024 * 1024)
        topo_t = tuple(
            torch.empty(sz, dtype=torch.int16 if k < n_int else torch.bool, device=device)
            for k in range(n_topo)
        )
        return {
            "n": sz,
            "wb_lo": torch.empty(sz, dtype=torch.int64, device=device),
            "wb_hi": torch.empty(sz, dtype=torch.int64, device=device),
            "bb_lo": torch.empty(sz, dtype=torch.int64, device=device),
            "bb_hi": torch.empty(sz, dtype=torch.int64, device=device),
            "fd_lo": torch.empty(sz, dtype=torch.int64, device=device),
            "fd_hi": torch.empty(sz, dtype=torch.int64, device=device),
            "w_head": torch.empty(sz, dtype=torch.uint8, device=device),
            "b_head": torch.empty(sz, dtype=torch.uint8, device=device),
            "w_hp": torch.empty(sz, dtype=torch.uint8, device=device),
            "b_hp": torch.empty(sz, dtype=torch.uint8, device=device),
            "w_len": torch.empty(sz, dtype=torch.uint8, device=device),
            "b_len": torch.empty(sz, dtype=torch.uint8, device=device),
            "flags": torch.empty(sz, dtype=torch.uint8, device=device),
            "outcome": torch.empty(sz, dtype=torch.int8, device=device),
            "score": torch.empty(sz, dtype=torch.int16, device=device),
            "topo": topo_t,
            "vram_mb": vram_mb,
        }

    train_gpu = alloc_gpu(n_train)
    val_gpu = alloc_gpu(n_val)
    train_fw_t = torch.empty(n_train, dtype=torch.float64, device=device)
    train_lam_t = torch.empty(n_train, dtype=torch.float32, device=device)
    val_lam_t = torch.empty(n_val, dtype=torch.float32, device=device)

    tr_cur = 0
    va_cur = 0
    cache_hits = 0
    t0 = time.monotonic()

    def copy_slice(dst: dict, pos: int, sl: np.ndarray, topo_cols: tuple[np.ndarray, ...], mask: np.ndarray) -> int:
        cnt = int(mask.sum())
        if cnt == 0:
            return pos
        end = pos + cnt
        dst["wb_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_body_lo"][mask]).view(np.int64)))
        dst["wb_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_body_hi"][mask]).view(np.int64)))
        dst["bb_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_body_lo"][mask]).view(np.int64)))
        dst["bb_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_body_hi"][mask]).view(np.int64)))
        dst["fd_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["food_lo"][mask]).view(np.int64)))
        dst["fd_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["food_hi"][mask]).view(np.int64)))
        dst["w_head"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_head"][mask], dtype=np.uint8)))
        dst["b_head"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_head"][mask], dtype=np.uint8)))
        dst["w_hp"][pos:end].copy_(torch.from_numpy(np.clip(sl["white_health"][mask], 0, MAX_HEALTH).astype(np.uint8)))
        dst["b_hp"][pos:end].copy_(torch.from_numpy(np.clip(sl["black_health"][mask], 0, MAX_HEALTH).astype(np.uint8)))
        dst["w_len"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_len"][mask], dtype=np.uint8)))
        dst["b_len"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_len"][mask], dtype=np.uint8)))
        dst["flags"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["flags"][mask], dtype=np.uint8)))
        dst["outcome"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["outcome"][mask], dtype=np.int8)))
        dst["score"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["score"][mask], dtype=np.int16)))
        for k in range(n_topo):
            dst["topo"][k][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(topo_cols[k][mask])))
        return end

    for data_path, n, off, fw, fl in file_meta:
        topo_cols, hit = load_or_compute_file_topo(data_path, cache_dir, topo_vec_fn, n_int, n_bool)
        if hit:
            cache_hits += 1
        mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
        if len(val_ids_arr) == 0:
            is_v = np.zeros(n, dtype=bool)
        else:
            gid = np.asarray(mm["game_id"], dtype=np.uint32)
            if len(paths) > 1:
                gid = gid + np.uint32(off)
            idx_v = np.searchsorted(val_ids_arr, gid)
            is_v = (idx_v < len(val_ids_arr)) & (val_ids_arr[np.minimum(idx_v, len(val_ids_arr) - 1)] == gid)
        is_tr = ~is_v

        tr_next = copy_slice(train_gpu, tr_cur, mm, topo_cols, is_tr)
        if tr_next > tr_cur:
            train_fw_t[tr_cur:tr_next].fill_(fw)
            train_lam_t[tr_cur:tr_next].fill_(fl)
        tr_cur = tr_next

        va_next = copy_slice(val_gpu, va_cur, mm, topo_cols, is_v)
        if va_next > va_cur:
            val_lam_t[va_cur:va_next].fill_(fl)
        va_cur = va_next

        del mm, topo_cols

    assert tr_cur == n_train and va_cur == n_val
    dt = time.monotonic() - t0
    print(
        f"  streamed {len(file_meta)} files ({cache_hits} topo cache hits) straight to VRAM "
        f"({train_gpu['vram_mb'] + val_gpu['vram_mb']:.1f} MiB) in {dt:.1f}s",
        flush=True,
    )
    return {
        "total": total,
        "n_train": n_train,
        "n_val": n_val,
        "n_games": n_games,
        "train_gpu": train_gpu,
        "val_gpu": val_gpu,
        "train_fw_t": train_fw_t,
        "train_lam_t": train_lam_t,
        "val_lam_t": val_lam_t,
    }


def _worker_build_cache(task: tuple[str, str, str]) -> tuple[str, bool, float, int]:
    kind, path_s, cache_s = task
    t0 = time.monotonic()
    p = Path(path_s)
    cache_dir = Path(cache_s)
    if kind == "v6":
        from train_nnue_v6 import _TOPO_INT_COUNT, compute_topo_v6_vec
        cols, hit = load_or_compute_file_topo(p, cache_dir, compute_topo_v6_vec, _TOPO_INT_COUNT, 1)
    elif kind == "v7":
        from train_nnue_v7 import _V7_BOOL_COUNT, _V7_INT_COUNT, compute_topo_v7_vec
        cols, hit = load_or_compute_file_topo(p, cache_dir, compute_topo_v7_vec, _V7_INT_COUNT, _V7_BOOL_COUNT)
    else:
        raise ValueError(f"unknown kind: {kind}")
    n = len(cols[0])
    del cols
    return p.name, hit, time.monotonic() - t0, n


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel per-file D4-invariant topology cache builder for TRV2.")
    ap.add_argument("--kind", required=True, choices=["v6", "v7"])
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    tasks = [(args.kind, str(p), str(args.cache_dir)) for p in args.data]
    hits = 0
    total_pos = 0
    print(f"precomputing {args.kind} topo for {len(tasks)} files with {args.workers} workers -> {args.cache_dir}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (name, hit, dt, n) in enumerate(ex.map(_worker_build_cache, tasks), 1):
            hits += int(hit)
            total_pos += n
            if i == len(tasks) or i % 10 == 0 or not hit:
                tag = "hit" if hit else f"{dt:.1f}s"
                print(f"  [{i:2d}/{len(tasks)}] {name}: {n:,} pos ({tag})", flush=True)
    print(f"done: {total_pos:,} pos across {len(tasks)} files ({hits} hits) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
