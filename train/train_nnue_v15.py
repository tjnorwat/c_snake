#!/usr/bin/env python3
"""Train SNAKE_NNUE_v15 (SN15s: SN14 + 7x7 deg_le1/deg_eq2/opp_lethal_1/vor3/vac<=30,50 + global us/them vac<=20).

2,865 features/perspective, FT=256 i8 (|w_q|<=46), L1=64/L2=64 u8 VNNI dpbusd, 22 phase buckets.
Reuses data/.topo_cache_v6 and data/.vac_cache_v12, plus compact 32B/row data/.vac_cache_v15 (le30, le50).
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

from train_nnue import EVAL_SCALE, MAX_HEALTH, NUM_BUCKETS, QA, QB, SQUARE_NB, unpack_bb
from train_nnue_v2 import OFF_DX, OFF_DY, WIN_CELLS
from train_nnue_v4 import PSQT_CLAMP
from train_nnue_v5 import RECORD_V2_DTYPE
from train_nnue_v6 import V6GpuEncoder, _TOPO_INT_COUNT, compute_topo_v6_vec
from train_nnue_v9 import eval_v9_quantized_np
from train_nnue_v12 import (
    RECORD_V2_BYTES,
    V12_NUM_FEATURES,
    V12_OPP_TAIL_DIST,
    V12_OPP_TAIL_DX,
    V12_OPP_TAIL_DY,
    V12_OWN_TAIL_DIST,
    V12_OWN_TAIL_DX,
    V12_OWN_TAIL_DY,
    V12_THEM_TAIL,
    V12_THEM_VAC_LE10,
    V12_THEM_VAC_LE4,
    V12_US_TAIL,
    V12_US_VAC_LE10,
    V12_US_VAC_LE4,
    V12_WIN_VAC_EQ1,
    V12_WIN_VAC_LE10,
    V12_WIN_VAC_LE20,
    V12_WIN_VAC_LE4,
    V14_LEN_BINS,
    V14_NUM_BUCKETS,
    encode_batch_v12_np,
    load_or_build_vac,
)

# Must match nnue.h SN15 constants exactly.
NNUE_V15_MAGIC = 0x35314E53  # "SN15"
NNUE_V15_VERSION = 15
V15_FT_CLAMP = 0.36
V15_FT_QMAX = 46  # 665 * 46 + 508 = 31098 < INT16_MAX
V15_L1_SIZE = 64
V15_L2_SIZE = 64
V15_L2_IN = V15_L1_SIZE * 2
V15_L3_IN = V15_L1_SIZE + V15_L2_SIZE

V15_WIN_DEG_LE1 = V12_NUM_FEATURES                 # 2280
V15_WIN_DEG_EQ2 = V15_WIN_DEG_LE1 + WIN_CELLS      # 2329
V15_WIN_OPP_LETHAL_1 = V15_WIN_DEG_EQ2 + WIN_CELLS # 2378
V15_WIN_US_VOR3 = V15_WIN_OPP_LETHAL_1 + WIN_CELLS # 2427
V15_WIN_THEM_VOR3 = V15_WIN_US_VOR3 + WIN_CELLS    # 2476
V15_WIN_VAC_LE30 = V15_WIN_THEM_VOR3 + WIN_CELLS   # 2525
V15_WIN_VAC_LE50 = V15_WIN_VAC_LE30 + WIN_CELLS    # 2574
V15_US_VAC_LE20 = V15_WIN_VAC_LE50 + WIN_CELLS     # 2623
V15_THEM_VAC_LE20 = V15_US_VAC_LE20 + SQUARE_NB    # 2744
V15_NUM_FEATURES = V15_THEM_VAC_LE20 + SQUARE_NB   # 2865

assert V15_WIN_VAC_LE30 == 2525
assert V15_US_VAC_LE20 == 2623
assert V15_NUM_FEATURES == 2865

VAC15_ROW_BYTES = 32  # 4 x u64: (le30_lo, le30_hi, le50_lo, le50_hi)


def pack_vac15_rows(recs: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
    """Pack TRV2 vacate[121] + occ mask into 4 x u64 (le30, le50) per row."""
    n = len(recs)
    out = np.empty((n, 4), dtype=np.uint64)
    hi_pad = np.zeros((chunk_size, 7), dtype=np.bool_)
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
        for k, th in enumerate((30, 50)):
            b_lo = np.packbits((v_lo >= 1) & (v_lo <= th), axis=1, bitorder="little").view(np.uint64).reshape(m)
            b_hi_bool = np.concatenate([(v_hi >= 1) & (v_hi <= th), hp], axis=1)
            b_hi = np.packbits(b_hi_bool, axis=1, bitorder="little").view(np.uint64).reshape(m)
            out[s:e, 2 * k] = b_lo & occ_lo
            out[s:e, 2 * k + 1] = b_hi & occ_hi
    return out


def _vac15_cache_file(cache_dir: Path, data_path: Path, fsize: int) -> Path:
    return cache_dir / f"{data_path.stem}_{fsize}.vac15.bin"


def load_or_build_vac15(data_path: Path, cache_dir: Path | None) -> tuple[np.ndarray, bool]:
    fsize = data_path.stat().st_size
    n = fsize // RECORD_V2_BYTES
    if cache_dir is not None:
        cp = _vac15_cache_file(cache_dir, data_path, fsize)
        if cp.is_file() and cp.stat().st_size == n * VAC15_ROW_BYTES:
            return np.fromfile(cp, dtype=np.uint64).reshape(n, 4), True
    mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
    arr = pack_vac15_rows(mm)
    del mm
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = _vac15_cache_file(cache_dir, data_path, fsize)
        tmp = cache_dir / f".{cp.stem}.{os.getpid()}.tmp"
        arr.tofile(tmp)
        tmp.replace(cp)
    return arr, False


def _vac15_worker(args: tuple[str, str]) -> tuple[str, bool, float, int]:
    p_s, c_s = args
    t0 = time.monotonic()
    p = Path(p_s)
    arr, hit = load_or_build_vac15(p, Path(c_s))
    n = len(arr)
    del arr
    return p.name, hit, time.monotonic() - t0, n


def _expand_2d_np(m: np.ndarray) -> np.ndarray:
    o = np.zeros_like(m)
    o[:, 1:, :] |= m[:, :-1, :]
    o[:, :-1, :] |= m[:, 1:, :]
    o[:, :, 1:] |= m[:, :, :-1]
    o[:, :, :-1] |= m[:, :, 1:]
    return o


def encode_batch_v15_np(recs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact numpy reference matching nnue.c V15S feature extraction."""
    xw12, xb12, buckets, outcome, score = encode_batch_v12_np(recs, num_buckets=V14_NUM_BUCKETS)
    n = len(recs)
    xw = np.zeros((n, V15_NUM_FEATURES), dtype=np.float32)
    xb = np.zeros((n, V15_NUM_FEATURES), dtype=np.float32)
    xw[:, :V12_NUM_FEATURES] = xw12
    xb[:, :V12_NUM_FEATURES] = xb12

    wb = unpack_bb(recs["white_body_lo"], recs["white_body_hi"]).astype(bool)
    bb = unpack_bb(recs["black_body_lo"], recs["black_body_hi"]).astype(bool)
    wh = recs["white_head"].astype(np.int64)
    bh = recs["black_head"].astype(np.int64)
    wl = recs["white_len"].astype(np.int32)
    bl = recs["black_len"].astype(np.int32)
    rows = np.arange(n)

    wh_m = np.zeros((n, SQUARE_NB), dtype=bool)
    bh_m = np.zeros((n, SQUARE_NB), dtype=bool)
    wv = wh < SQUARE_NB
    bv = bh < SQUARE_NB
    if np.any(wv):
        wh_m[rows[wv], wh[wv]] = True
    if np.any(bv):
        bh_m[rows[bv], bh[bv]] = True

    empty = ~(wb | bb | wh_m | bh_m)
    e2 = empty.reshape(n, 11, 11)
    nbr = np.zeros((n, 11, 11), dtype=np.int32)
    nbr[:, 1:, :] += e2[:, :-1, :]
    nbr[:, :-1, :] += e2[:, 1:, :]
    nbr[:, :, 1:] += e2[:, :, :-1]
    nbr[:, :, :-1] += e2[:, :, 1:]
    deg_le1 = (e2 & (nbr <= 1)).reshape(n, SQUARE_NB)
    deg_eq2 = (e2 & (nbr == 2)).reshape(n, SQUARE_NB)

    wf = _expand_2d_np(wh_m.reshape(n, 11, 11)) & e2
    bf = _expand_2d_np(bh_m.reshape(n, 11, 11)) & e2
    w_r1 = wf.reshape(n, SQUARE_NB)
    b_r1 = bf.reshape(n, SQUARE_NB)
    w_vor = wf & ~bf
    b_vor = bf & ~wf
    cl = wf | bf
    for _ in range(2):
        wf = _expand_2d_np(wf) & e2 & ~cl
        bf = _expand_2d_np(bf) & e2 & ~cl
        w_vor |= wf & ~bf
        b_vor |= bf & ~wf
        cl |= wf | bf
    w_vor3 = w_vor.reshape(n, SQUARE_NB)
    b_vor3 = b_vor.reshape(n, SQUARE_NB)

    from train_nnue_v12 import pack_vac_rows

    vac12 = pack_vac_rows(recs)
    vac15 = pack_vac15_rows(recs)
    v_le20 = unpack_bb(vac12[:, 6], vac12[:, 7]).astype(bool)
    v_le30 = unpack_bb(vac15[:, 0], vac15[:, 1]).astype(bool)
    v_le50 = unpack_bb(vac15[:, 2], vac15[:, 3]).astype(bool)

    def fill_v15(x, u_head, t_head, u_len, t_len, u_body, t_body, t_r1, u_vor3, t_vor3):
        u_valid = u_head < SQUARE_NB
        if np.any(u_valid):
            hx = u_head % 11
            hy = u_head // 11
            wx = hx[:, None] + OFF_DX[None, :]
            wy = hy[:, None] + OFF_DY[None, :]
            inb = (wx >= 0) & (wx < 11) & (wy >= 0) & (wy < 11) & u_valid[:, None]
            wsq = np.clip(wy, 0, 10) * 11 + np.clip(wx, 0, 10)
            inb_r, inb_s = np.where(inb)
            inb_sq = wsq[inb_r, inb_s]
            lethal_mask = (t_head < SQUARE_NB) & (t_len >= u_len)
            for base, plane in (
                (V15_WIN_DEG_LE1, deg_le1),
                (V15_WIN_DEG_EQ2, deg_eq2),
                (V15_WIN_US_VOR3, u_vor3),
                (V15_WIN_THEM_VOR3, t_vor3),
                (V15_WIN_VAC_LE30, v_le30),
                (V15_WIN_VAC_LE50, v_le50),
            ):
                hit = plane[inb_r, inb_sq]
                if np.any(hit):
                    x[inb_r[hit], base + inb_s[hit]] = 1.0
            hit_l = t_r1[inb_r, inb_sq] & lethal_mask[inb_r]
            if np.any(hit_l):
                x[inb_r[hit_l], V15_WIN_OPP_LETHAL_1 + inb_s[hit_l]] = 1.0
        x[:, V15_US_VAC_LE20 : V15_US_VAC_LE20 + SQUARE_NB] = (u_body & v_le20)
        x[:, V15_THEM_VAC_LE20 : V15_THEM_VAC_LE20 + SQUARE_NB] = (t_body & v_le20)

    fill_v15(xw, wh, bh, wl, bl, wb, bb, b_r1, w_vor3, b_vor3)
    fill_v15(xb, bh, wh, bl, wl, bb, wb, w_r1, b_vor3, w_vor3)
    return xw, xb, buckets, outcome, score


def quantize_v15_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-V15_FT_QMAX, V15_FT_QMAX).astype("<i1")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    psqt_max = int(PSQT_CLAMP * QA * QB)
    psqt_w = np.rint(sd["psqt.weight"].T * (QA * QB)).clip(-psqt_max, psqt_max).astype("<i4")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b, "psqt_weight": psqt_w}
    for k in range(V14_NUM_BUCKETS):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(V15_L3_IN) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn15(path: Path, q: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V15_MAGIC,
        NNUE_V15_VERSION,
        V15_NUM_FEATURES,
        256,
        V15_L1_SIZE,
        V15_L2_SIZE,
        V14_NUM_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
    )
    with path.open("wb") as f:
        f.write(header)
        f.write(q["ft_weight"].tobytes())
        f.write(q["ft_bias"].tobytes())
        f.write(q["psqt_weight"].tobytes())
        for k in range(V14_NUM_BUCKETS):
            f.write(q[f"l1_w_{k}"].tobytes())
            f.write(q[f"l1_b_{k}"].tobytes())
            f.write(q[f"l2_w_{k}"].tobytes())
            f.write(q[f"l2_b_{k}"].tobytes())
            f.write(q[f"l3_w_{k}"].tobytes())
            f.write(q[f"l3_b_{k}"].tobytes())


def verify_c_parity_v15(
    nnue_check: str, weights_path: Path, data_path: Path, q: dict[str, np.ndarray], recs: np.ndarray, count: int
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_v15_np(sub)
    py_scores = eval_v9_quantized_np(q, x_w, x_b, buckets, 256, V14_NUM_BUCKETS)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SN15-256 parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"SN15-256 C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def stream_load_v15(
    paths: list[Path],
    d_weights: list[float],
    d_lambdas: list[float],
    seed: int,
    val_frac: float,
    topo_cache_dir: Path,
    vac_cache_dir: Path,
    vac15_cache_dir: Path,
    device,
    torch,
):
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
    train_vac15_cpu = np.empty((n_train, 4), dtype=np.uint64)
    val_vac15_cpu = np.empty((n_val, 4), dtype=np.uint64)
    train_tail_cpu = np.empty((n_train, 2), dtype=np.uint8)
    val_tail_cpu = np.empty((n_val, 2), dtype=np.uint8)

    train_fw_t = torch.empty(n_train, dtype=torch.float64, device="cpu")
    train_lam_t = torch.empty(n_train, dtype=torch.float32, device="cpu")
    val_lam_t = torch.empty(n_val, dtype=torch.float32, device=device)

    tr_cur = va_cur = topo_hits = vac_hits = vac15_hits = 0
    t0 = time.monotonic()

    def copy_slice(dst_g, dst_vac, dst_v15, dst_tail, pos, sl, topo_cols, vac_cols, v15_cols, mask) -> int:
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
        dst_v15[pos:end] = v15_cols[mask]
        dst_tail[pos:end, 0] = sl["white_tail"][mask]
        dst_tail[pos:end, 1] = sl["black_tail"][mask]
        return end

    for data_path, n, off, fw, fl in file_meta:
        topo_cols, thit = load_or_compute_file_topo(data_path, topo_cache_dir, compute_topo_v6_vec, _TOPO_INT_COUNT, 1)
        vac_cols, vhit = load_or_build_vac(data_path, vac_cache_dir)
        v15_cols, v15hit = load_or_build_vac15(data_path, vac15_cache_dir)
        topo_hits += int(thit)
        vac_hits += int(vhit)
        vac15_hits += int(v15hit)
        mm = np.memmap(data_path, dtype=RECORD_V2_DTYPE, mode="r", shape=(n,))
        gid = np.asarray(mm["game_id"], dtype=np.uint32)
        if len(paths) > 1:
            gid = gid + np.uint32(off)
        idx_v = np.searchsorted(val_ids_arr, gid)
        is_v = (idx_v < len(val_ids_arr)) & (val_ids_arr[np.minimum(idx_v, len(val_ids_arr) - 1)] == gid)
        is_tr = ~is_v

        tr_next = copy_slice(train_gpu, train_vac_cpu, train_vac15_cpu, train_tail_cpu, tr_cur, mm, topo_cols, vac_cols, v15_cols, is_tr)
        if tr_next > tr_cur:
            train_fw_t[tr_cur:tr_next].fill_(fw)
            train_lam_t[tr_cur:tr_next].fill_(fl)
        tr_cur = tr_next

        va_next = copy_slice(val_gpu, val_vac_cpu, val_vac15_cpu, val_tail_cpu, va_cur, mm, topo_cols, vac_cols, v15_cols, is_v)
        if va_next > va_cur:
            val_lam_t[va_cur:va_next].fill_(fl)
        va_cur = va_next
        del mm, topo_cols, vac_cols, v15_cols

    assert tr_cur == n_train and va_cur == n_val
    ram_mb = (
        train_vac_cpu.nbytes + val_vac_cpu.nbytes
        + train_vac15_cpu.nbytes + val_vac15_cpu.nbytes
        + train_tail_cpu.nbytes + val_tail_cpu.nbytes
    ) / (1024 * 1024)
    print(
        f"  streamed {len(file_meta)} files ({topo_hits} topo, {vac_hits} vac, {vac15_hits} vac15 hits) "
        f"-> VRAM {train_gpu['vram_mb'] + val_gpu['vram_mb']:.1f} MiB, host RAM vac+vac15+tail {ram_mb:.1f} MiB "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "train_gpu": train_gpu,
        "val_gpu": val_gpu,
        "train_vac_cpu": train_vac_cpu,
        "val_vac_cpu": val_vac_cpu,
        "train_vac15_cpu": train_vac15_cpu,
        "val_vac15_cpu": val_vac15_cpu,
        "train_tail_cpu": train_tail_cpu,
        "val_tail_cpu": val_tail_cpu,
        "train_fw_t": train_fw_t,
        "train_lam_t": train_lam_t,
        "val_lam_t": val_lam_t,
        "n_train": n_train,
        "n_val": n_val,
        "n_games": n_games,
        "total": total,
    }


class V15ExtraEncoder:
    def __init__(self, base_enc: V6GpuEncoder) -> None:
        self.base = base_enc
        self.device = base_enc.device
        self.torch = base_enc.torch

    def _expand_2d(self, m):
        o = self.torch.zeros_like(m)
        o[:, 1:, :] |= m[:, :-1, :]
        o[:, :-1, :] |= m[:, 1:, :]
        o[:, :, 1:] |= m[:, :, :-1]
        o[:, :, :-1] |= m[:, :, 1:]
        return o

    def encode_v15_batch(self, gpu_ds: dict, idx_t, vac_np, v15_np, tail_np, syms_t, swaps_t, dtype):
        t = self.torch
        xw6, xb6, bk_t, out_t, score_t = self.base.encode_batch(
            gpu_ds, idx_t, syms=syms_t, swaps=swaps_t, dtype=dtype
        )
        lb_t = ((gpu_ds["w_len"][idx_t].to(t.int16) + gpu_ds["b_len"][idx_t].to(t.int16) - 6) // 8).clamp_(0, V14_LEN_BINS - 1).to(t.int64)
        bk_t = t.where(bk_t >= NUM_BUCKETS, lb_t + V14_LEN_BINS, lb_t)

        bsz = idx_t.shape[0]
        xw = t.zeros((bsz, V15_NUM_FEATURES), dtype=dtype, device=self.device)
        xb = t.zeros((bsz, V15_NUM_FEATURES), dtype=dtype, device=self.device)
        xw[:, :698] = xw6[:, :698]
        xw[:, 698:1232] = xw6[:, 698:1232]
        xb[:, :698] = xb6[:, :698]
        xb[:, 698:1232] = xb6[:, 698:1232]

        vac_t = t.from_numpy(vac_np.view(np.int64)).to(self.device, non_blocking=True)
        v15_t = t.from_numpy(v15_np.view(np.int64)).to(self.device, non_blocking=True)
        tail_t = t.from_numpy(tail_np).to(self.device, non_blocking=True)

        v_eq1 = self.base._unpack_bb(vac_t[:, 0], vac_t[:, 1])
        v_le4 = self.base._unpack_bb(vac_t[:, 2], vac_t[:, 3])
        v_le10 = self.base._unpack_bb(vac_t[:, 4], vac_t[:, 5])
        v_le20 = self.base._unpack_bb(vac_t[:, 6], vac_t[:, 7])
        v_le30 = self.base._unpack_bb(v15_t[:, 0], v15_t[:, 1])
        v_le50 = self.base._unpack_bb(v15_t[:, 2], v15_t[:, 3])
        w_tail = tail_t[:, 0].to(t.int64)
        b_tail = tail_t[:, 1].to(t.int64)

        if syms_t is not None:
            inv_p = self.base.inv_perms[syms_t]
            fwd_p = self.base.perms[syms_t]
            v_eq1 = v_eq1.gather(1, inv_p)
            v_le4 = v_le4.gather(1, inv_p)
            v_le10 = v_le10.gather(1, inv_p)
            v_le20 = v_le20.gather(1, inv_p)
            v_le30 = v_le30.gather(1, inv_p)
            v_le50 = v_le50.gather(1, inv_p)
            wt_v = w_tail < SQUARE_NB
            bt_v = b_tail < SQUARE_NB
            w_tail = t.where(wt_v, fwd_p.gather(1, w_tail.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_tail)
            b_tail = t.where(bt_v, fwd_p.gather(1, b_tail.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_tail)

        w_head_m = xw6[:, 0 : SQUARE_NB].ne(0)
        b_head_m = xb6[:, 0 : SQUARE_NB].ne(0)
        w_body = xw6[:, SQUARE_NB : 2 * SQUARE_NB].ne(0)
        b_body = xb6[:, SQUARE_NB : 2 * SQUARE_NB].ne(0)
        w_head = gpu_ds["w_head"][idx_t].to(t.int64)
        b_head = gpu_ds["b_head"][idx_t].to(t.int64)
        w_len = gpu_ds["w_len"][idx_t].to(t.int32)
        b_len = gpu_ds["b_len"][idx_t].to(t.int32)
        if syms_t is not None:
            fwd_p = self.base.perms[syms_t]
            w_head = t.where(w_head < SQUARE_NB, fwd_p.gather(1, w_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_head)
            b_head = t.where(b_head < SQUARE_NB, fwd_p.gather(1, b_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_head)
        if swaps_t is not None:
            w_head, b_head = t.where(swaps_t, b_head, w_head), t.where(swaps_t, w_head, b_head)
            w_tail, b_tail = t.where(swaps_t, b_tail, w_tail), t.where(swaps_t, w_tail, b_tail)
            w_len, b_len = t.where(swaps_t, b_len, w_len), t.where(swaps_t, w_len, b_len)

        # Empty-board geometry & 3-step simultaneous Voronoi computed after D4/swap.
        empty = ~(w_body | b_body | w_head_m | b_head_m)
        e2 = empty.view(bsz, 11, 11)
        nbr = t.zeros((bsz, 11, 11), dtype=t.uint8, device=self.device)
        e2u = e2.to(t.uint8)
        nbr[:, 1:, :] += e2u[:, :-1, :]
        nbr[:, :-1, :] += e2u[:, 1:, :]
        nbr[:, :, 1:] += e2u[:, :, :-1]
        nbr[:, :, :-1] += e2u[:, :, 1:]
        deg_le1 = (e2 & (nbr <= 1)).view(bsz, SQUARE_NB)
        deg_eq2 = (e2 & (nbr == 2)).view(bsz, SQUARE_NB)

        wf = self._expand_2d(w_head_m.view(bsz, 11, 11)) & e2
        bf = self._expand_2d(b_head_m.view(bsz, 11, 11)) & e2
        w_r1 = wf.view(bsz, SQUARE_NB)
        b_r1 = bf.view(bsz, SQUARE_NB)
        wv = wf & ~bf
        bv = bf & ~wf
        cl = wf | bf
        for _ in range(2):
            wf = self._expand_2d(wf) & e2 & ~cl
            bf = self._expand_2d(bf) & e2 & ~cl
            wv |= wf & ~bf
            bv |= bf & ~wf
            cl |= wf | bf
        w_vor3 = wv.view(bsz, SQUARE_NB)
        b_vor3 = bv.view(bsz, SQUARE_NB)

        for x, u_head, t_head, u_len, t_len, u_body, t_body, u_tail, t_tail, t_r1, u_vor3, t_vor3 in (
            (xw, w_head, b_head, w_len, b_len, w_body, b_body, w_tail, b_tail, b_r1, w_vor3, b_vor3),
            (xb, b_head, w_head, b_len, w_len, b_body, w_body, b_tail, w_tail, w_r1, b_vor3, w_vor3),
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

            lethal = ((t_head < SQUARE_NB) & (t_len >= u_len))[:, None]
            x[:, V15_WIN_DEG_LE1 : V15_WIN_DEG_LE1 + WIN_CELLS] = (deg_le1.gather(1, wsq) & inb).to(dtype)
            x[:, V15_WIN_DEG_EQ2 : V15_WIN_DEG_EQ2 + WIN_CELLS] = (deg_eq2.gather(1, wsq) & inb).to(dtype)
            x[:, V15_WIN_OPP_LETHAL_1 : V15_WIN_OPP_LETHAL_1 + WIN_CELLS] = (t_r1.gather(1, wsq) & inb & lethal).to(dtype)
            x[:, V15_WIN_US_VOR3 : V15_WIN_US_VOR3 + WIN_CELLS] = (u_vor3.gather(1, wsq) & inb).to(dtype)
            x[:, V15_WIN_THEM_VOR3 : V15_WIN_THEM_VOR3 + WIN_CELLS] = (t_vor3.gather(1, wsq) & inb).to(dtype)
            x[:, V15_WIN_VAC_LE30 : V15_WIN_VAC_LE30 + WIN_CELLS] = (v_le30.gather(1, wsq) & inb).to(dtype)
            x[:, V15_WIN_VAC_LE50 : V15_WIN_VAC_LE50 + WIN_CELLS] = (v_le50.gather(1, wsq) & inb).to(dtype)
            x[:, V15_US_VAC_LE20 : V15_US_VAC_LE20 + SQUARE_NB] = (u_body & v_le20).to(dtype)
            x[:, V15_THEM_VAC_LE20 : V15_THEM_VAC_LE20 + SQUARE_NB] = (t_body & v_le20).to(dtype)

        return xw, xb, bk_t, out_t, score_t


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SN15-256 (2865-feat geometry/danger/vor3/vac<=50) or build --vac15-cache-only.")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--topo-cache-dir", type=Path, default=Path("data/.topo_cache_v6"))
    ap.add_argument("--vac-cache-dir", type=Path, default=Path("data/.vac_cache_v12"))
    ap.add_argument("--vac15-cache-dir", type=Path, default=Path("data/.vac_cache_v15"))
    ap.add_argument("--vac15-cache-only", action="store_true")
    ap.add_argument("--cache-workers", type=int, default=20)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v15_256.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v15_256.pt"))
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

    if args.vac15_cache_only:
        t0 = time.monotonic()
        tasks = [(str(p), str(args.vac15_cache_dir)) for p in args.data]
        hits = tot = 0
        print(f"precomputing v15 vac30/50 cache for {len(tasks)} files with {args.cache_workers} workers -> {args.vac15_cache_dir}", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.cache_workers) as ex:
            for i, (name, hit, dt, n) in enumerate(ex.map(_vac15_worker, tasks), 1):
                hits += int(hit)
                tot += n
                if i == len(tasks) or i % 50 == 0:
                    print(f"  [{i:3d}/{len(tasks)}] {name}: {n:,} pos ({'hit' if hit else f'{dt:.1f}s'})", flush=True)
        print(f"done: {tot:,} pos across {len(tasks)} files ({hits} hits) in {time.monotonic() - t0:.1f}s", flush=True)
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ft_size = 256
    pair_out = ft_size // 2
    l1_in = pair_out * 2
    pair_scale = (QA * QA) / 128.0
    num_buckets = V14_NUM_BUCKETS
    len_bins = V14_LEN_BINS

    class SnakeNNUEv15(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V15_NUM_FEATURES, ft_size)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.psqt = nn.Linear(V15_NUM_FEATURES, num_buckets, bias=False)
            nn.init.zeros_(self.psqt.weight)
            self.l1 = nn.ModuleList([nn.Linear(l1_in, V15_L1_SIZE) for _ in range(num_buckets)])
            self.l2 = nn.ModuleList([nn.Linear(V15_L2_IN, V15_L2_SIZE) for _ in range(num_buckets)])
            self.l3 = nn.ModuleList([nn.Linear(V15_L3_IN, 1) for _ in range(num_buckets)])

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
            self.ft.weight.clamp_(-V15_FT_CLAMP, V15_FT_CLAMP)
            self.ft.bias.clamp_(-4.0, 4.0)
            self.psqt.weight.clamp_(-PSQT_CLAMP, PSQT_CLAMP)
            for k in range(num_buckets):
                self.l1[k].weight.clamp_(-w_max, w_max)
                self.l1[k].bias.clamp_(-4.0, 4.0)
                self.l2[k].weight.clamp_(-w_max, w_max)
                self.l2[k].bias.clamp_(-4.0, 4.0)
                self.l3[k].weight.clamp_(-w_max, w_max)
                self.l3[k].bias.clamp_(-4.0, 4.0)

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    use_bf16 = args.amp == "bf16"
    feat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True

    d_weights = args.data_weights if (args.data_weights and len(args.data_weights) == len(args.data)) else [1.0] * len(args.data)
    d_lambdas = args.file_lambdas if (args.file_lambdas and len(args.file_lambdas) == len(args.data)) else [args.lambda_eval] * len(args.data)

    st = stream_load_v15(
        args.data, d_weights, d_lambdas, args.seed, args.val_frac,
        args.topo_cache_dir, args.vac_cache_dir, args.vac15_cache_dir, device, torch,
    )
    train_gpu, val_gpu = st["train_gpu"], st["val_gpu"]
    train_vac_cpu, val_vac_cpu = st["train_vac_cpu"], st["val_vac_cpu"]
    train_vac15_cpu, val_vac15_cpu = st["train_vac15_cpu"], st["val_vac15_cpu"]
    train_tail_cpu, val_tail_cpu = st["train_tail_cpu"], st["val_tail_cpu"]
    train_lam_t, val_lam_t = st["train_lam_t"], st["val_lam_t"]
    n_train, n_val = st["n_train"], st["n_val"]

    print(
        f"SN15-256 (feats={V15_NUM_FEATURES}, L1={V15_L1_SIZE}, L2={V15_L2_SIZE}, buckets={num_buckets}) "
        f"device={device} amp={args.amp} total={st['total']} train={n_train} val={n_val} "
        f"games={st['n_games']} bucket_power={args.bucket_power}"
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
    del sample_w_t, train_bk_cpu, st
    torch.cuda.empty_cache()

    enc = V15ExtraEncoder(V6GpuEncoder(device, torch))
    model = SnakeNNUEv15().to(device)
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
            xw_t, xb_t, bk_t, out_t, score_t = enc.encode_v15_batch(
                train_gpu, idx_t, train_vac_cpu[idx_c], train_vac15_cpu[idx_c],
                train_tail_cpu[idx_c], syms_t, swaps_t, feat_dtype,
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
                xw_t, xb_t, bk_t, out_t, score_t = enc.encode_v15_batch(
                    val_gpu, idx_t, val_vac_cpu[start:end], val_vac15_cpu[start:end],
                    val_tail_cpu[start:end], None, None, feat_dtype,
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
            "arch": "SN15-256",
            "ft_size": 256,
            "l1_size": V15_L1_SIZE,
            "l2_size": V15_L2_SIZE,
            "num_buckets": num_buckets,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v15_state_dict(sd_np)
    write_snn15(args.out_bin, q)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE, count=512)
    verify_c_parity_v15(args.nnue_check, args.out_bin, first_data, q, first_recs, len(first_recs))


if __name__ == "__main__":
    main()
