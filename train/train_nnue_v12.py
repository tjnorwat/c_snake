#!/usr/bin/env python3
"""Train SNAKE_NNUE_v12 (SN12s: SNN6 + incremental tail planes + tail rel + 7x7/global vacate planes).

Uses FT=256 i8 on disk, floor-STE u8 pairwise>>7 for AVX-512 VNNI dpbusd, 16 phase buckets.
Streams TRV2 base tensors to VRAM and keeps compact 64B/row vacate bitboards + 2B/row tails in host RAM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from train_nnue import (
    D4_PERMS,
    EVAL_SCALE,
    L1_SIZE,
    L2_SIZE,
    MAX_HEALTH,
    NUM_BUCKETS,
    QA,
    QB,
    SQUARE_NB,
    c_div_trunc,
    unpack_bb,
)
from train_nnue_v2 import OFF_DX, OFF_DY, WIN_CELLS
from train_nnue_v4 import PSQT_CLAMP, V4_L2_IN, V4_L3_IN
from train_nnue_v5 import RECORD_V2_DTYPE
from train_nnue_v6 import (
    V6GpuEncoder,
    V6_NUM_BUCKETS,
    V6_NUM_FEATURES,
    _TOPO_INT_COUNT,
    compute_topo_v6_vec,
    encode_batch_v6_np,
)
from train_nnue_v9 import eval_v9_quantized_np

# Must match nnue.h SN12/SN13/SN14 constants exactly.
NNUE_V12_MAGIC = 0x32314E53  # "SN12"
NNUE_V12_VERSION = 12
NNUE_V13_MAGIC = 0x33314E53  # "SN13"
NNUE_V13_VERSION = 13
NNUE_V14_MAGIC = 0x34314E53  # "SN14"
NNUE_V14_VERSION = 14
V14_LEN_BINS = 11
V14_NUM_BUCKETS = V14_LEN_BINS * 2  # 22
V12_ARCH_SPECS = {
    "sn12": (NNUE_V12_MAGIC, NNUE_V12_VERSION, 32, 32, V6_NUM_BUCKETS, NUM_BUCKETS, "SN12-256"),
    "sn13": (NNUE_V13_MAGIC, NNUE_V13_VERSION, 64, 64, V6_NUM_BUCKETS, NUM_BUCKETS, "SN13-256"),
    "sn14": (NNUE_V14_MAGIC, NNUE_V14_VERSION, 64, 64, V14_NUM_BUCKETS, V14_LEN_BINS, "SN14-256"),
}
V12_FT_CLAMP = 0.40
V12_FT_QMAX = 50  # 640 * 50 + 508 = 32508 < INT16_MAX

V12_US_TAIL = V6_NUM_FEATURES                # 1232
V12_THEM_TAIL = V12_US_TAIL + SQUARE_NB      # 1353
V12_OWN_TAIL_DX = V12_THEM_TAIL + SQUARE_NB  # 1474
V12_OWN_TAIL_DY = V12_OWN_TAIL_DX + 21       # 1495
V12_OWN_TAIL_DIST = V12_OWN_TAIL_DY + 21     # 1516
V12_OPP_TAIL_DX = V12_OWN_TAIL_DIST + 21     # 1537
V12_OPP_TAIL_DY = V12_OPP_TAIL_DX + 21       # 1558
V12_OPP_TAIL_DIST = V12_OPP_TAIL_DY + 21     # 1579
V12_WIN_VAC_EQ1 = V12_OPP_TAIL_DIST + 21     # 1600
V12_WIN_VAC_LE4 = V12_WIN_VAC_EQ1 + WIN_CELLS
V12_WIN_VAC_LE10 = V12_WIN_VAC_LE4 + WIN_CELLS
V12_WIN_VAC_LE20 = V12_WIN_VAC_LE10 + WIN_CELLS
V12_US_VAC_LE4 = V12_WIN_VAC_LE20 + WIN_CELLS  # 1796
V12_THEM_VAC_LE4 = V12_US_VAC_LE4 + SQUARE_NB
V12_US_VAC_LE10 = V12_THEM_VAC_LE4 + SQUARE_NB
V12_THEM_VAC_LE10 = V12_US_VAC_LE10 + SQUARE_NB
V12_NUM_FEATURES = V12_THEM_VAC_LE10 + SQUARE_NB
assert V12_OWN_TAIL_DX == 1474
assert V12_WIN_VAC_EQ1 == 1600
assert V12_US_VAC_LE4 == 1796
assert V12_NUM_FEATURES == 2280

RECORD_V2_BYTES = RECORD_V2_DTYPE.itemsize
VAC_ROW_DTYPE = np.uint64  # 8 x u64: (eq1_lo, eq1_hi, le4_lo, le4_hi, le10_lo, le10_hi, le20_lo, le20_hi)
VAC_ROW_BYTES = 64


def pack_vac_rows(recs: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
    """Pack TRV2 vacate[121] + occ mask into 8 x u64 bitboards per row (matches nnue.c compute_v12_vac_from_array)."""
    n = len(recs)
    out = np.empty((n, 8), dtype=np.uint64)
    hi_pad = np.zeros((chunk_size, 7), dtype=np.bool_)
    bits_lo = np.uint64(1) << np.arange(64, dtype=np.uint64)
    bits_hi_57 = np.uint64(1) << np.arange(57, dtype=np.uint64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        m = e - s
        sl = recs[s:e]
        vac = sl["vacate"]
        occ_lo = sl["white_body_lo"] | sl["black_body_lo"]
        occ_hi = sl["white_body_hi"] | sl["black_body_hi"]
        wh = sl["white_head"].astype(np.int64)
        bh = sl["black_head"].astype(np.int64)
        wm_lo = wh < 64
        wm_hi = (wh >= 64) & (wh < SQUARE_NB)
        bm_lo = bh < 64
        bm_hi = (bh >= 64) & (bh < SQUARE_NB)
        if np.any(wm_lo):
            occ_lo = occ_lo | np.where(wm_lo, np.uint64(1) << np.clip(wh, 0, 63).astype(np.uint64), np.uint64(0))
        if np.any(wm_hi):
            occ_hi = occ_hi | np.where(wm_hi, np.uint64(1) << np.clip(wh - 64, 0, 56).astype(np.uint64), np.uint64(0))
        if np.any(bm_lo):
            occ_lo = occ_lo | np.where(bm_lo, np.uint64(1) << np.clip(bh, 0, 63).astype(np.uint64), np.uint64(0))
        if np.any(bm_hi):
            occ_hi = occ_hi | np.where(bm_hi, np.uint64(1) << np.clip(bh - 64, 0, 56).astype(np.uint64), np.uint64(0))

        v_lo = vac[:, :64]
        v_hi = vac[:, 64:]
        hp = hi_pad[:m]
        for k, th in enumerate((1, 4, 10, 20)):
            b_lo = np.packbits((v_lo >= 1) & (v_lo <= th), axis=1, bitorder="little").view(np.uint64).reshape(m)
            b_hi_bool = np.concatenate([(v_hi >= 1) & (v_hi <= th), hp], axis=1)
            b_hi = np.packbits(b_hi_bool, axis=1, bitorder="little").view(np.uint64).reshape(m)
            out[s:e, 2 * k] = b_lo & occ_lo
            out[s:e, 2 * k + 1] = b_hi & occ_hi
    return out


def _vac_cache_file(cache_dir: Path, data_path: Path, fsize: int) -> Path:
    return cache_dir / f"{data_path.stem}_{fsize}.vac.bin"


def load_or_build_vac(data_path: Path, cache_dir: Path | None) -> tuple[np.ndarray, bool]:
    fsize = data_path.stat().st_size
    n = fsize // RECORD_V2_BYTES
    if cache_dir is not None:
        cp = _vac_cache_file(cache_dir, data_path, fsize)
        if cp.is_file() and cp.stat().st_size == n * VAC_ROW_BYTES:
            return np.fromfile(cp, dtype=np.uint64).reshape(n, 8), True
    mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
    arr = pack_vac_rows(mm)
    del mm
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = _vac_cache_file(cache_dir, data_path, fsize)
        tmp = cache_dir / f".{cp.stem}.{os.getpid()}.tmp"
        arr.tofile(tmp)
        tmp.replace(cp)
    return arr, False


def _vac_worker(task: tuple[str, str]) -> tuple[str, bool, float, int]:
    p_s, c_s = task
    t0 = time.monotonic()
    p = Path(p_s)
    arr, hit = load_or_build_vac(p, Path(c_s))
    n = len(arr)
    del arr
    return p.name, hit, time.monotonic() - t0, n


def encode_batch_v12_np(
    recs: np.ndarray, num_buckets: int = V6_NUM_BUCKETS
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact numpy reference matching nnue.c V12S/V13S/V14S feature extraction."""
    xw6, xb6, buckets, outcome, score = encode_batch_v6_np(recs)
    if num_buckets == V14_NUM_BUCKETS:
        tot = recs["white_len"].astype(np.int32) + recs["black_len"].astype(np.int32)
        lb = np.clip((tot - 6) // 8, 0, V14_LEN_BINS - 1)
        buckets = np.where(buckets >= NUM_BUCKETS, lb + V14_LEN_BINS, lb)
    n = len(recs)
    xw = np.zeros((n, V12_NUM_FEATURES), dtype=np.float32)
    xb = np.zeros((n, V12_NUM_FEATURES), dtype=np.float32)
    xw[:, :V6_NUM_FEATURES] = xw6
    xb[:, :V6_NUM_FEATURES] = xb6

    vac_rows = pack_vac_rows(recs)
    v_eq1 = unpack_bb(vac_rows[:, 0], vac_rows[:, 1])
    v_le4 = unpack_bb(vac_rows[:, 2], vac_rows[:, 3])
    v_le10 = unpack_bb(vac_rows[:, 4], vac_rows[:, 5])
    v_le20 = unpack_bb(vac_rows[:, 6], vac_rows[:, 7])
    wb = unpack_bb(recs["white_body_lo"], recs["white_body_hi"])
    bb = unpack_bb(recs["black_body_lo"], recs["black_body_hi"])
    wh = recs["white_head"].astype(np.int64)
    bh = recs["black_head"].astype(np.int64)
    wt = recs["white_tail"].astype(np.int64)
    bt = recs["black_tail"].astype(np.int64)

    def fill_extra(x, u_head, u_body, t_body, u_tail, t_tail):
        rows = np.arange(n)
        ut_v = u_tail < SQUARE_NB
        tt_v = t_tail < SQUARE_NB
        if np.any(ut_v):
            x[rows[ut_v], V12_US_TAIL + u_tail[ut_v]] = 1.0
        if np.any(tt_v):
            x[rows[tt_v], V12_THEM_TAIL + t_tail[tt_v]] = 1.0

        u_valid = u_head < SQUARE_NB
        if np.any(u_valid):
            hx = u_head % 11
            hy = u_head // 11
            m_own = u_valid & ut_v
            if np.any(m_own):
                r = rows[m_own]
                tx = u_tail[r] % 11
                ty = u_tail[r] // 11
                x[r, V12_OWN_TAIL_DX + np.clip(tx - hx[r], -10, 10) + 10] = 1.0
                x[r, V12_OWN_TAIL_DY + np.clip(ty - hy[r], -10, 10) + 10] = 1.0
                x[r, V12_OWN_TAIL_DIST + np.clip(np.abs(tx - hx[r]) + np.abs(ty - hy[r]), 0, 20)] = 1.0
            m_opp = u_valid & tt_v
            if np.any(m_opp):
                r = rows[m_opp]
                tx = t_tail[r] % 11
                ty = t_tail[r] // 11
                x[r, V12_OPP_TAIL_DX + np.clip(tx - hx[r], -10, 10) + 10] = 1.0
                x[r, V12_OPP_TAIL_DY + np.clip(ty - hy[r], -10, 10) + 10] = 1.0
                x[r, V12_OPP_TAIL_DIST + np.clip(np.abs(tx - hx[r]) + np.abs(ty - hy[r]), 0, 20)] = 1.0

            wx = hx[:, None] + OFF_DX[None, :]
            wy = hy[:, None] + OFF_DY[None, :]
            inb = (wx >= 0) & (wx < 11) & (wy >= 0) & (wy < 11) & u_valid[:, None]
            wsq = np.clip(wy, 0, 10) * 11 + np.clip(wx, 0, 10)
            inb_r, inb_s = np.where(inb)
            inb_sq = wsq[inb_r, inb_s]
            for base, vb in (
                (V12_WIN_VAC_EQ1, v_eq1),
                (V12_WIN_VAC_LE4, v_le4),
                (V12_WIN_VAC_LE10, v_le10),
                (V12_WIN_VAC_LE20, v_le20),
            ):
                hit = vb[inb_r, inb_sq] > 0
                if np.any(hit):
                    x[inb_r[hit], base + inb_s[hit]] = 1.0

        x[:, V12_US_VAC_LE4 : V12_US_VAC_LE4 + SQUARE_NB] = (u_body * v_le4)
        x[:, V12_THEM_VAC_LE4 : V12_THEM_VAC_LE4 + SQUARE_NB] = (t_body * v_le4)
        x[:, V12_US_VAC_LE10 : V12_US_VAC_LE10 + SQUARE_NB] = (u_body * v_le10)
        x[:, V12_THEM_VAC_LE10 : V12_THEM_VAC_LE10 + SQUARE_NB] = (t_body * v_le10)

    fill_extra(xw, wh, wb, bb, wt, bt)
    fill_extra(xb, bh, bb, wb, bt, wt)
    return xw, xb, buckets, outcome, score


def quantize_v12_state_dict(
    sd: dict[str, np.ndarray],
    num_buckets: int = V6_NUM_BUCKETS,
    l3_in: int = V4_L3_IN,
) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-V12_FT_QMAX, V12_FT_QMAX).astype("<i1")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    psqt_max = int(PSQT_CLAMP * QA * QB)
    psqt_w = np.rint(sd["psqt.weight"].T * (QA * QB)).clip(-psqt_max, psqt_max).astype("<i4")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b, "psqt_weight": psqt_w}
    for k in range(num_buckets):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(l3_in) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn12(
    path: Path,
    q: dict[str, np.ndarray],
    magic: int = NNUE_V12_MAGIC,
    version: int = NNUE_V12_VERSION,
    l1_size: int = L1_SIZE,
    l2_size: int = L2_SIZE,
    num_buckets: int = V6_NUM_BUCKETS,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        magic,
        version,
        V12_NUM_FEATURES,
        256,
        l1_size,
        l2_size,
        num_buckets,
        QA,
        QB,
        EVAL_SCALE,
    )
    with path.open("wb") as f:
        f.write(header)
        f.write(q["ft_weight"].tobytes())
        f.write(q["ft_bias"].tobytes())
        f.write(q["psqt_weight"].tobytes())
        for k in range(num_buckets):
            f.write(q[f"l1_w_{k}"].tobytes())
            f.write(q[f"l1_b_{k}"].tobytes())
            f.write(q[f"l2_w_{k}"].tobytes())
            f.write(q[f"l2_b_{k}"].tobytes())
            f.write(q[f"l3_w_{k}"].tobytes())
            f.write(q[f"l3_b_{k}"].tobytes())


def verify_c_parity_v12(
    nnue_check: str,
    weights_path: Path,
    data_path: Path,
    q: dict[str, np.ndarray],
    recs: np.ndarray,
    count: int,
    num_buckets: int = V6_NUM_BUCKETS,
    arch_label: str = "SN12-256",
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_v12_np(sub, num_buckets=num_buckets)
    py_scores = eval_v9_quantized_np(q, x_w, x_b, buckets, 256, num_buckets)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"{arch_label} parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"{arch_label} C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def stream_load_v12(
    paths: list[Path],
    d_weights: list[float],
    d_lambdas: list[float],
    seed: int,
    val_frac: float,
    topo_cache_dir: Path,
    vac_cache_dir: Path,
    device,
    torch,
):
    """Stream TRV2 base tensors straight to VRAM and compact vac[8 u64]+tails[2 u8] to host RAM."""
    from stream_trv2 import load_or_compute_file_topo

    rng = np.random.default_rng(seed)
    file_meta = []
    all_gid_parts = []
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

    game_ids = np.unique(np.concatenate(all_gid_parts)) if len(all_gid_parts) > 1 else all_gid_parts[0]
    del all_gid_parts
    rng.shuffle(game_ids)
    n_val_games = max(1, int(len(game_ids) * val_frac)) if len(game_ids) > 1 else 0
    val_ids_arr = np.sort(game_ids[:n_val_games])
    n_games = len(game_ids)
    del game_ids

    n_train = n_val = 0
    for data_path, n, off, _, _ in file_meta:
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

    n_topo = _TOPO_INT_COUNT + 1

    def alloc_gpu(sz: int):
        vram_mb = sz * (6 * 8 + 7 + 1 + 2 + _TOPO_INT_COUNT * 2 + 1) / (1024 * 1024)
        topo_t = tuple(
            torch.empty(sz, dtype=torch.int16 if k < _TOPO_INT_COUNT else torch.bool, device=device)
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
    train_vac_cpu = np.empty((n_train, 8), dtype=np.uint64)
    val_vac_cpu = np.empty((n_val, 8), dtype=np.uint64)
    train_tail_cpu = np.empty((n_train, 2), dtype=np.uint8)
    val_tail_cpu = np.empty((n_val, 2), dtype=np.uint8)

    # Keep sampling weights & train lambdas on host RAM so 138M+ pos corpora fit in 16 GiB VRAM.
    train_fw_t = torch.empty(n_train, dtype=torch.float64, device="cpu")
    train_lam_t = torch.empty(n_train, dtype=torch.float32, device="cpu")
    val_lam_t = torch.empty(n_val, dtype=torch.float32, device=device)

    tr_cur = va_cur = topo_hits = vac_hits = 0
    t0 = time.monotonic()

    def copy_slice(dst_g: dict, dst_vac: np.ndarray, dst_tail: np.ndarray, pos: int, sl, topo_cols, vac_cols, mask) -> int:
        cnt = int(mask.sum())
        if cnt == 0:
            return pos
        end = pos + cnt
        dst_g["wb_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_body_lo"][mask]).view(np.int64)))
        dst_g["wb_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_body_hi"][mask]).view(np.int64)))
        dst_g["bb_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_body_lo"][mask]).view(np.int64)))
        dst_g["bb_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_body_hi"][mask]).view(np.int64)))
        dst_g["fd_lo"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["food_lo"][mask]).view(np.int64)))
        dst_g["fd_hi"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["food_hi"][mask]).view(np.int64)))
        dst_g["w_head"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_head"][mask], dtype=np.uint8)))
        dst_g["b_head"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_head"][mask], dtype=np.uint8)))
        dst_g["w_hp"][pos:end].copy_(torch.from_numpy(np.clip(sl["white_health"][mask], 0, MAX_HEALTH).astype(np.uint8)))
        dst_g["b_hp"][pos:end].copy_(torch.from_numpy(np.clip(sl["black_health"][mask], 0, MAX_HEALTH).astype(np.uint8)))
        dst_g["w_len"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["white_len"][mask], dtype=np.uint8)))
        dst_g["b_len"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["black_len"][mask], dtype=np.uint8)))
        dst_g["flags"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["flags"][mask], dtype=np.uint8)))
        dst_g["outcome"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["outcome"][mask], dtype=np.int8)))
        dst_g["score"][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(sl["score"][mask], dtype=np.int16)))
        for k in range(n_topo):
            dst_g["topo"][k][pos:end].copy_(torch.from_numpy(np.ascontiguousarray(topo_cols[k][mask])))
        dst_vac[pos:end] = vac_cols[mask]
        dst_tail[pos:end, 0] = sl["white_tail"][mask]
        dst_tail[pos:end, 1] = sl["black_tail"][mask]
        return end

    for data_path, n, off, fw, fl in file_meta:
        topo_cols, thit = load_or_compute_file_topo(data_path, topo_cache_dir, compute_topo_v6_vec, _TOPO_INT_COUNT, 1)
        vac_cols, vhit = load_or_build_vac(data_path, vac_cache_dir)
        topo_hits += int(thit)
        vac_hits += int(vhit)
        mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
        gid = np.asarray(mm["game_id"], dtype=np.uint32)
        if len(paths) > 1:
            gid = gid + np.uint32(off)
        idx_v = np.searchsorted(val_ids_arr, gid)
        is_v = (idx_v < len(val_ids_arr)) & (val_ids_arr[np.minimum(idx_v, len(val_ids_arr) - 1)] == gid)
        is_tr = ~is_v

        tr_next = copy_slice(train_gpu, train_vac_cpu, train_tail_cpu, tr_cur, mm, topo_cols, vac_cols, is_tr)
        if tr_next > tr_cur:
            train_fw_t[tr_cur:tr_next].fill_(fw)
            train_lam_t[tr_cur:tr_next].fill_(fl)
        tr_cur = tr_next

        va_next = copy_slice(val_gpu, val_vac_cpu, val_tail_cpu, va_cur, mm, topo_cols, vac_cols, is_v)
        if va_next > va_cur:
            val_lam_t[va_cur:va_next].fill_(fl)
        va_cur = va_next
        del mm, topo_cols, vac_cols

    assert tr_cur == n_train and va_cur == n_val
    ram_mb = (train_vac_cpu.nbytes + val_vac_cpu.nbytes + train_tail_cpu.nbytes + val_tail_cpu.nbytes) / (1024 * 1024)
    print(
        f"  streamed {len(file_meta)} files ({topo_hits} topo hits, {vac_hits} vac hits) -> "
        f"VRAM {train_gpu['vram_mb'] + val_gpu['vram_mb']:.1f} MiB, host RAM vac+tail {ram_mb:.1f} MiB "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "total": total, "n_train": n_train, "n_val": n_val, "n_games": n_games,
        "train_gpu": train_gpu, "val_gpu": val_gpu,
        "train_vac_cpu": train_vac_cpu, "val_vac_cpu": val_vac_cpu,
        "train_tail_cpu": train_tail_cpu, "val_tail_cpu": val_tail_cpu,
        "train_fw_t": train_fw_t, "train_lam_t": train_lam_t, "val_lam_t": val_lam_t,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SN12/SN13/SN14 (2280-feat tail/vacate planes) or build --vac-cache-only.")
    ap.add_argument("--arch", default="sn12", choices=list(V12_ARCH_SPECS.keys()))
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--topo-cache-dir", type=Path, default=Path("data/.topo_cache_v6"))
    ap.add_argument("--vac-cache-dir", type=Path, default=Path("data/.vac_cache_v12"))
    ap.add_argument("--vac-cache-only", action="store_true")
    ap.add_argument("--cache-workers", type=int, default=20)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v12_256.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v12_256.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--lambda-eval", type=float, default=0.55)
    ap.add_argument("--bucket-power", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.vac_cache_only:
        t0 = time.monotonic()
        tasks = [(str(p), str(args.vac_cache_dir)) for p in args.data]
        hits = tot = 0
        print(f"precomputing v12 vac cache for {len(tasks)} files with {args.cache_workers} workers -> {args.vac_cache_dir}", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.cache_workers) as ex:
            for i, (name, hit, dt, n) in enumerate(ex.map(_vac_worker, tasks), 1):
                hits += int(hit)
                tot += n
                if i == len(tasks) or i % 25 == 0:
                    print(f"  [{i:3d}/{len(tasks)}] {name}: {n:,} pos ({'hit' if hit else f'{dt:.1f}s'})", flush=True)
        print(f"done: {tot:,} pos across {len(tasks)} files ({hits} hits) in {time.monotonic() - t0:.1f}s", flush=True)
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    magic, version, l1_size, l2_size, num_buckets, len_bins, arch_label = V12_ARCH_SPECS[args.arch]
    l2_in = l1_size * 2
    l3_in = l1_size + l2_size
    ft_size = 256
    pair_out = ft_size // 2
    l1_in = pair_out * 2
    pair_scale = (QA * QA) / 128.0

    class SnakeNNUEv12(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V12_NUM_FEATURES, ft_size)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            # Small init on extra features stabilizes early training alongside base features.
            self.psqt = nn.Linear(V12_NUM_FEATURES, num_buckets, bias=False)
            nn.init.zeros_(self.psqt.weight)
            self.l1 = nn.ModuleList([nn.Linear(l1_in, l1_size) for _ in range(num_buckets)])
            self.l2 = nn.ModuleList([nn.Linear(l2_in, l2_size) for _ in range(num_buckets)])
            self.l3 = nn.ModuleList([nn.Linear(l3_in, 1) for _ in range(num_buckets)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            prod = torch.cat(
                [aw[:, :pair_out] * aw[:, pair_out:], ab[:, :pair_out] * ab[:, pair_out:]],
                dim=1,
            ).float()
            prod_q = prod * pair_scale
            a0 = ((torch.floor(prod_q) - prod_q).detach() + prod_q) / float(QA)
            a0 = a0.to(aw.dtype)

            psqt_w = self.psqt(x_w)
            psqt_b = self.psqt(x_b)
            rows = torch.arange(x_w.shape[0], device=x_w.device)
            psqt_diff = (psqt_w[rows, buckets] - psqt_b[rows, buckets]) * 0.5

            out = torch.empty((x_w.shape[0],), dtype=a0.dtype, device=a0.device)
            for k in range(num_buckets):
                mask = buckets == k
                if not mask.any():
                    continue
                h1 = torch.clamp(self.l1[k](a0[mask]), 0.0, 1.0)
                h1_cat = torch.cat([h1, h1 * h1], dim=1)
                h2 = torch.clamp(self.l2[k](h1_cat), 0.0, 1.0)
                h2_cat = torch.cat([h1, h2], dim=1)
                out[mask] = self.l3[k](h2_cat).squeeze(1) + psqt_diff[mask]
            return out

        @torch.no_grad()
        def clamp_weights_(self) -> None:
            w_max = 127.0 / QB
            self.ft.weight.clamp_(-V12_FT_CLAMP, V12_FT_CLAMP)
            self.ft.bias.clamp_(-4.0, 4.0)
            self.psqt.weight.clamp_(-PSQT_CLAMP, PSQT_CLAMP)
            for k in range(num_buckets):
                self.l1[k].weight.clamp_(-w_max, w_max)
                self.l1[k].bias.clamp_(-4.0, 4.0)
                self.l2[k].weight.clamp_(-w_max, w_max)
                self.l2[k].bias.clamp_(-4.0, 4.0)
                self.l3[k].weight.clamp_(-w_max, w_max)
                self.l3[k].bias.clamp_(-4.0, 4.0)

    class V12ExtraEncoder:
        def __init__(self, base_enc: V6GpuEncoder) -> None:
            self.base = base_enc
            self.device = base_enc.device
            self.torch = base_enc.torch

        def encode_v12_batch(self, gpu_ds: dict, idx_t, vac_np, tail_np, syms_t, swaps_t, dtype):
            t = self.torch
            xw6, xb6, bk_t, out_t, score_t = self.base.encode_batch(
                gpu_ds, idx_t, syms=syms_t, swaps=swaps_t, dtype=dtype
            )
            if num_buckets == V14_NUM_BUCKETS:
                lb_t = ((gpu_ds["w_len"][idx_t].to(t.int16) + gpu_ds["b_len"][idx_t].to(t.int16) - 6) // 8).clamp_(0, V14_LEN_BINS - 1).to(t.int64)
                bk_t = t.where(bk_t >= NUM_BUCKETS, lb_t + V14_LEN_BINS, lb_t)
            bsz = idx_t.shape[0]
            xw = t.zeros((bsz, V12_NUM_FEATURES), dtype=dtype, device=self.device)
            xb = t.zeros((bsz, V12_NUM_FEATURES), dtype=dtype, device=self.device)
            xw[:, :V6_NUM_FEATURES] = xw6
            xb[:, :V6_NUM_FEATURES] = xb6

            # Transfer compact 64B/row vac + 2B/row tails from host RAM.
            vac_t = t.from_numpy(vac_np.view(np.int64)).to(self.device, non_blocking=True)
            tail_t = t.from_numpy(tail_np).to(self.device, non_blocking=True)

            v_eq1 = self.base._unpack_bb(vac_t[:, 0], vac_t[:, 1])
            v_le4 = self.base._unpack_bb(vac_t[:, 2], vac_t[:, 3])
            v_le10 = self.base._unpack_bb(vac_t[:, 4], vac_t[:, 5])
            v_le20 = self.base._unpack_bb(vac_t[:, 6], vac_t[:, 7])
            w_tail = tail_t[:, 0].to(t.int64)
            b_tail = tail_t[:, 1].to(t.int64)

            if syms_t is not None:
                inv_p = self.base.inv_perms[syms_t]
                fwd_p = self.base.perms[syms_t]
                v_eq1 = v_eq1.gather(1, inv_p)
                v_le4 = v_le4.gather(1, inv_p)
                v_le10 = v_le10.gather(1, inv_p)
                v_le20 = v_le20.gather(1, inv_p)
                wt_v = w_tail < SQUARE_NB
                bt_v = b_tail < SQUARE_NB
                w_tail = t.where(wt_v, fwd_p.gather(1, w_tail.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_tail)
                b_tail = t.where(bt_v, fwd_p.gather(1, b_tail.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_tail)

            # Reuse already-transformed heads & bodies from the V6 planes!
            w_body = xw6[:, SQUARE_NB : 2 * SQUARE_NB].ne(0)
            b_body = xb6[:, SQUARE_NB : 2 * SQUARE_NB].ne(0)
            w_head = gpu_ds["w_head"][idx_t].to(t.int64)
            b_head = gpu_ds["b_head"][idx_t].to(t.int64)
            if syms_t is not None:
                fwd_p = self.base.perms[syms_t]
                w_head = t.where(w_head < SQUARE_NB, fwd_p.gather(1, w_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_head)
                b_head = t.where(b_head < SQUARE_NB, fwd_p.gather(1, b_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_head)
            if swaps_t is not None:
                w_head, b_head = t.where(swaps_t, b_head, w_head), t.where(swaps_t, w_head, b_head)
                w_tail, b_tail = t.where(swaps_t, b_tail, w_tail), t.where(swaps_t, w_tail, b_tail)

            for x, u_head, u_body, t_body, u_tail, t_tail in (
                (xw, w_head, w_body, b_body, w_tail, b_tail),
                (xb, b_head, b_body, w_body, b_tail, w_tail),
            ):
                ut_v = u_tail < SQUARE_NB
                tt_v = t_tail < SQUARE_NB
                ut_c = u_tail.clamp(0, SQUARE_NB - 1)
                tt_c = t_tail.clamp(0, SQUARE_NB - 1)
                x.scatter_(1, V12_US_TAIL + ut_c[:, None], ut_v[:, None].to(dtype))
                x.scatter_(1, V12_THEM_TAIL + tt_c[:, None], tt_v[:, None].to(dtype))

                u_valid = u_head < SQUARE_NB
                uh_c = u_head.clamp(0, SQUARE_NB - 1)
                hx = uh_c % 11
                hy = uh_c // 11

                m_own = (u_valid & ut_v)[:, None].to(dtype)
                otx = ut_c % 11
                oty = ut_c // 11
                odx = (otx - hx).clamp(-10, 10) + 10
                ody = (oty - hy).clamp(-10, 10) + 10
                od = ((otx - hx).abs() + (oty - hy).abs()).clamp(0, 20)
                x.scatter_(1, V12_OWN_TAIL_DX + odx[:, None], m_own)
                x.scatter_(1, V12_OWN_TAIL_DY + ody[:, None], m_own)
                x.scatter_(1, V12_OWN_TAIL_DIST + od[:, None], m_own)

                m_opp = (u_valid & tt_v)[:, None].to(dtype)
                ptx = tt_c % 11
                pty = tt_c // 11
                pdx = (ptx - hx).clamp(-10, 10) + 10
                pdy = (pty - hy).clamp(-10, 10) + 10
                pd = ((ptx - hx).abs() + (pty - hy).abs()).clamp(0, 20)
                x.scatter_(1, V12_OPP_TAIL_DX + pdx[:, None], m_opp)
                x.scatter_(1, V12_OPP_TAIL_DY + pdy[:, None], m_opp)
                x.scatter_(1, V12_OPP_TAIL_DIST + pd[:, None], m_opp)

                wx = hx[:, None] + self.base.off_dx[None, :]
                wy = hy[:, None] + self.base.off_dy[None, :]
                inb = (wx >= 0) & (wx < 11) & (wy >= 0) & (wy < 11) & u_valid[:, None]
                wsq = wy.clamp(0, 10) * 11 + wx.clamp(0, 10)
                x[:, V12_WIN_VAC_EQ1 : V12_WIN_VAC_EQ1 + WIN_CELLS] = (v_eq1.gather(1, wsq) & inb).to(dtype)
                x[:, V12_WIN_VAC_LE4 : V12_WIN_VAC_LE4 + WIN_CELLS] = (v_le4.gather(1, wsq) & inb).to(dtype)
                x[:, V12_WIN_VAC_LE10 : V12_WIN_VAC_LE10 + WIN_CELLS] = (v_le10.gather(1, wsq) & inb).to(dtype)
                x[:, V12_WIN_VAC_LE20 : V12_WIN_VAC_LE20 + WIN_CELLS] = (v_le20.gather(1, wsq) & inb).to(dtype)

                x[:, V12_US_VAC_LE4 : V12_US_VAC_LE4 + SQUARE_NB] = (u_body & v_le4).to(dtype)
                x[:, V12_THEM_VAC_LE4 : V12_THEM_VAC_LE4 + SQUARE_NB] = (t_body & v_le4).to(dtype)
                x[:, V12_US_VAC_LE10 : V12_US_VAC_LE10 + SQUARE_NB] = (u_body & v_le10).to(dtype)
                x[:, V12_THEM_VAC_LE10 : V12_THEM_VAC_LE10 + SQUARE_NB] = (t_body & v_le10).to(dtype)

            return xw, xb, bk_t, out_t, score_t

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    use_bf16 = args.amp == "bf16"
    feat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True

    d_weights = args.data_weights if (args.data_weights and len(args.data_weights) == len(args.data)) else [1.0] * len(args.data)
    d_lambdas = args.file_lambdas if (args.file_lambdas and len(args.file_lambdas) == len(args.data)) else [args.lambda_eval] * len(args.data)

    st = stream_load_v12(
        args.data, d_weights, d_lambdas, args.seed, args.val_frac,
        args.topo_cache_dir, args.vac_cache_dir, device, torch,
    )
    train_gpu, val_gpu = st["train_gpu"], st["val_gpu"]
    train_vac_cpu, val_vac_cpu = st["train_vac_cpu"], st["val_vac_cpu"]
    train_tail_cpu, val_tail_cpu = st["train_tail_cpu"], st["val_tail_cpu"]
    train_lam_t, val_lam_t = st["train_lam_t"], st["val_lam_t"]
    n_train, n_val = st["n_train"], st["n_val"]

    print(
        f"{arch_label} (L1={l1_size}, L2={l2_size}, buckets={num_buckets}) device={device} amp={args.amp} total={st['total']} "
        f"train={n_train} val={n_val} games={st['n_games']} bucket_power={args.bucket_power}"
    )

    train_bk_cpu = torch.empty(n_train, dtype=torch.uint8, device="cpu")
    bk_counts_t = torch.zeros(num_buckets, dtype=torch.int64, device="cpu")
    for _s in range(0, n_train, 8_000_000):
        _e = min(n_train, _s + 8_000_000)
        _lb = ((train_gpu["w_len"][_s:_e].to(torch.int16) + train_gpu["b_len"][_s:_e].to(torch.int16) - 6) // 8).clamp_(0, len_bins - 1).to(torch.uint8)
        _bk = torch.where(train_gpu["topo"][17][_s:_e], _lb + len_bins, _lb).cpu()
        train_bk_cpu[_s:_e] = _bk
        bk_counts_t += torch.bincount(_bk.to(torch.int64), minlength=num_buckets)
    print(f"  train {num_buckets}-bucket counts:", bk_counts_t.tolist())

    sample_w_t = st.pop("train_fw_t")
    if args.bucket_power > 0.0:
        bk_f = bk_counts_t.to(torch.float64)
        w_bk_cpu = torch.where(bk_counts_t > 0, bk_f.pow(-args.bucket_power), torch.zeros_like(bk_f))
        for _s in range(0, n_train, 8_000_000):
            _e = min(n_train, _s + 8_000_000)
            sample_w_t[_s:_e].mul_(w_bk_cpu[train_bk_cpu[_s:_e].to(torch.int64)])
        del w_bk_cpu
    sample_cdf = None
    if (args.bucket_power > 0.0) or (len(set(d_weights)) > 1):
        sample_w_t.div_(sample_w_t.sum())
        torch.cumsum(sample_w_t, dim=0, out=sample_w_t)
        sample_w_t[-1] = 1.0
        sample_cdf = sample_w_t.numpy()
    del sample_w_t
    del train_bk_cpu, st
    torch.cuda.empty_cache()

    enc = V12ExtraEncoder(V6GpuEncoder(device, torch))
    model = SnakeNNUEv12().to(device)
    model.clamp_weights_()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.monotonic()

    sample_rng = np.random.default_rng(args.seed + 1000)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if sample_cdf is not None:
            order_cpu = np.empty(n_train, dtype=np.int32)
            for _s in range(0, n_train, 8_000_000):
                _e = min(n_train, _s + 8_000_000)
                _u = sample_rng.random(_e - _s, dtype=np.float64)
                order_cpu[_s:_e] = np.clip(np.searchsorted(sample_cdf, _u), 0, n_train - 1).astype(np.int32)
        else:
            order_cpu = sample_rng.permutation(n_train).astype(np.int32)
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)

        for start in range(0, n_train, args.batch_size):
            end = min(n_train, start + args.batch_size)
            idx_c = order_cpu[start:end]
            idx_t = torch.from_numpy(idx_c.astype(np.int64)).to(device, non_blocking=True)
            bsz = end - start
            syms_t = torch.randint(0, 8, (bsz,), device=device)
            swaps_t = torch.rand((bsz,), device=device) < 0.5
            xw_t, xb_t, bk_t, out_t, score_t = enc.encode_v12_batch(
                train_gpu, idx_t, train_vac_cpu[idx_c], train_tail_cpu[idx_c], syms_t, swaps_t, feat_dtype
            )
            wdl_t = (out_t + 1.0) * 0.5
            eval_p_t = torch.sigmoid(score_t / float(EVAL_SCALE))
            lam_t = train_lam_t[torch.from_numpy(idx_c.astype(np.int64))].to(device, non_blocking=True)
            target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xw_t, xb_t, bk_t)
            loss = F.binary_cross_entropy_with_logits(logits.float(), target_t)
            loss.backward()
            opt.step()
            model.clamp_weights_()
            loss_sum_t += loss.detach().to(torch.float64) * bsz

        train_loss = float(loss_sum_t.item()) / max(1, n_train)
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            for start in range(0, n_val, args.batch_size):
                end = min(n_val, start + args.batch_size)
                idx_t = torch.arange(start, end, device=device)
                xw_t, xb_t, bk_t, out_t, score_t = enc.encode_v12_batch(
                    val_gpu, idx_t, val_vac_cpu[start:end], val_tail_cpu[start:end], None, None, feat_dtype
                )
                wdl_t = (out_t + 1.0) * 0.5
                eval_p_t = torch.sigmoid(score_t / float(EVAL_SCALE))
                lam_t = val_lam_t[start:end]
                target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(xw_t, xb_t, bk_t)
                vl = F.binary_cross_entropy_with_logits(logits.float(), target_t)
                v_loss_sum_t += vl.to(torch.float64) * (end - start)
            val_loss = float(v_loss_sum_t.item()) / max(1, n_val)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(
            f"epoch {epoch:3d}/{args.epochs}  train_loss={train_loss:.5f}  "
            f"val_loss={val_loss:.5f}  lr={sched.get_last_lr()[0]:.2e}  "
            f"elapsed={time.monotonic() - t0:.1f}s{marker}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.5f})")

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": arch_label,
            "ft_size": 256,
            "l1_size": l1_size,
            "l2_size": l2_size,
            "num_buckets": num_buckets,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v12_state_dict(sd_np, num_buckets=num_buckets, l3_in=l3_in)
    write_snn12(
        args.out_bin,
        q,
        magic=magic,
        version=version,
        l1_size=l1_size,
        l2_size=l2_size,
        num_buckets=num_buckets,
    )
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE, count=512)
    verify_c_parity_v12(
        args.nnue_check,
        args.out_bin,
        first_data,
        q,
        first_recs,
        len(first_recs),
        num_buckets=num_buckets,
        arch_label=arch_label,
    )


if __name__ == "__main__":
    main()
