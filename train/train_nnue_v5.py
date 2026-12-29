#!/usr/bin/env python3
"""Train SNAKE_NNUE_v5 (FT=256 or 384, tail- & vacate-aware uncoiling BFS/Voronoi + PSQT + CReLU/SqrCReLU + skip)."""

from __future__ import annotations

import argparse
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
    PLANE_FOOD,
    PLANE_THEM_BODY,
    PLANE_THEM_HEAD,
    PLANE_US_BODY,
    PLANE_US_HEAD,
    QA,
    QB,
    SQUARE_NB,
    c_div_trunc,
    unpack_bb,
)
from train_nnue_v2 import OFF_DX, OFF_DY, SLOTS, SQ_X, SQ_Y, WIN_CELLS
from train_nnue_v3 import (
    HI_MASK,
    HP_EXACT,
    HP_THRESH,
    LEN_THRESH,
    ONE_U64,
    REACH_THRESH,
    V3_ENEMY_DIST,
    V3_ENEMY_DX,
    V3_ENEMY_DY,
    V3_FOOD_DIST,
    V3_FOOD_DX,
    V3_FOOD_DY,
    V3_LEN_DIFF,
    V3_SEPARATED,
    V3_THEM_HEALTH,
    V3_THEM_LEN,
    V3_THEM_MARGIN,
    V3_THEM_REACH,
    V3_THEM_TAIL_STUCK,
    V3_US_HEALTH,
    V3_US_LEN,
    V3_US_MARGIN,
    V3_US_REACH,
    V3_US_TAIL_STUCK,
    V3_VOR_DIFF,
    V3_WIN_FOOD,
    V3_WIN_THEM_BODY,
    V3_WIN_THEM_HEAD,
    V3_WIN_US_BODY,
    V3_WIN_WALL,
    ZERO_U64,
    bb_expand_vec,
    bb_popcount_vec,
    pack_bb_u64,
)
from train_nnue_v4 import (
    PSQT_CLAMP,
    V4_FOOD_CNT,
    V4_FOOD_RACE,
    V4_H2H_THREAT,
    V4_L2_IN,
    V4_L3_IN,
    V4_NUM_FEATURES,
    V4_REACH_DIFF,
    V4_THEM_EXITS,
    V4_THEM_FOOD_BFS,
    V4_THEM_VOR_MARGIN,
    V4_US_EXITS,
    V4_US_FOOD_BFS,
    V4_US_VOR_MARGIN,
    V4_VOR_FOOD_DIFF,
    _fill_food_bfs,
)

# Must match sim.h struct train_record_v2 (192 bytes) exactly.
RECORD_V2_DTYPE = np.dtype(
    [
        ("white_body_lo", "<u8"),
        ("white_body_hi", "<u8"),
        ("black_body_lo", "<u8"),
        ("black_body_hi", "<u8"),
        ("food_lo", "<u8"),
        ("food_hi", "<u8"),
        ("white_head", "u1"),
        ("black_head", "u1"),
        ("white_health", "u1"),
        ("black_health", "u1"),
        ("white_len", "u1"),
        ("black_len", "u1"),
        ("flags", "u1"),
        ("outcome", "i1"),
        ("score", "<i2"),
        ("white_tail", "u1"),
        ("black_tail", "u1"),
        ("game_id", "<u4"),
        ("vacate", "u1", (SQUARE_NB,)),
        ("pad2", "u1", (7,)),
    ]
)
assert RECORD_V2_DTYPE.itemsize == 192

# Must match nnue.h SNN5 constants exactly.
NNUE_V5_MAGIC = 0x354E4E53  # "SNN5"
NNUE_V5_VERSION = 5

V5_US_TAIL_STATIC = V4_NUM_FEATURES
V5_THEM_TAIL_STATIC = V5_US_TAIL_STATIC + 1
V5_US_TV_REACH = V5_THEM_TAIL_STATIC + 1
V5_THEM_TV_REACH = V5_US_TV_REACH + 16
V5_TV_REACH_DIFF = V5_THEM_TV_REACH + 16
V5_US_TAIL_BFS = V5_TV_REACH_DIFF + 11
V5_THEM_TAIL_BFS = V5_US_TAIL_BFS + 5
V5_TV_US_CAN_TAIL = V5_THEM_TAIL_BFS + 5
V5_TV_THEM_CAN_TAIL = V5_TV_US_CAN_TAIL + 1
V5_TV_SEPARATED = V5_TV_THEM_CAN_TAIL + 1
V5_TV_US_MARGIN = V5_TV_SEPARATED + 1
V5_TV_THEM_MARGIN = V5_TV_US_MARGIN + 4
V5_TV_VOR_DIFF = V5_TV_THEM_MARGIN + 4
V5_NUM_FEATURES = V5_TV_VOR_DIFF + 13
assert V5_NUM_FEATURES == 1267

FT_CLAMP = 0.46
FT_QMAX = 58  # 545 * 58 + 508 = 32118 < INT16_MAX

# Topo tuple layout (21 arrays, D4-invariant):
# 0..1: us/them static reach   2..3: us/them static vor
# 4..5: us/them exits          6..7: us/them food bfs
# 8..9: us/them vor food       10: food_cnt
# 11..12: us/them tv reach     13..14: us/them tv vor
# 15..16: us/them tail bfs     17: separated (bool)
# 18..19: us/them tail_static (bool)  20: tv_separated (bool)
_TOPO_SWAP_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (11, 12), (13, 14), (15, 16), (18, 19))
_TOPO_INT_COUNT = 17
_TOPO_TOTAL = 21


def _sq_to_bb_vec(sq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(sq)
    lo = np.zeros(n, dtype=np.uint64)
    hi = np.zeros(n, dtype=np.uint64)
    valid = sq < SQUARE_NB
    lo_m = valid & (sq < 64)
    hi_m = valid & (sq >= 64)
    lo[lo_m] = ONE_U64 << sq[lo_m].astype(np.uint64)
    hi[hi_m] = ONE_U64 << (sq[hi_m] - 64).astype(np.uint64)
    return lo, hi


def _pack_bool_lo_hi(mask_lo: np.ndarray, mask_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # mask_lo: (m, 64) bool, mask_hi: (m, 57) bool
    p_lo = np.packbits(mask_lo, axis=1, bitorder="little").view("<u8").ravel()
    p_hi_pad = np.packbits(mask_hi, axis=1, bitorder="little")  # (m, 8)
    p_hi = np.ascontiguousarray(p_hi_pad).view("<u8").ravel() & HI_MASK
    return p_lo, p_hi


def compute_topo_v5_vec(
    u_head: np.ndarray,
    u_body_lo: np.ndarray,
    u_body_hi: np.ndarray,
    t_head: np.ndarray,
    t_body_lo: np.ndarray,
    t_body_hi: np.ndarray,
    food_lo: np.ndarray,
    food_hi: np.ndarray,
    u_tail: np.ndarray,
    t_tail: np.ndarray,
    vacate: np.ndarray,
) -> tuple[np.ndarray, ...]:
    n = len(u_head)
    uh_lo, uh_hi = _sq_to_bb_vec(u_head)
    th_lo, th_hi = _sq_to_bb_vec(t_head)
    ut_lo, ut_hi = _sq_to_bb_vec(u_tail)
    tt_lo, tt_hi = _sq_to_bb_vec(t_tail)

    occ_lo = u_body_lo | t_body_lo | uh_lo | th_lo
    occ_hi = u_body_hi | t_body_hi | uh_hi | th_hi
    pass_lo = ~occ_lo
    pass_hi = (~occ_hi) & HI_MASK

    ua_lo, ua_hi = bb_expand_vec(uh_lo, uh_hi)
    ua_lo &= pass_lo
    ua_hi &= pass_hi
    ta_lo, ta_hi = bb_expand_vec(th_lo, th_hi)
    ta_lo &= pass_lo
    ta_hi &= pass_hi

    us_exits = bb_popcount_vec(ua_lo, ua_hi)
    them_exits = bb_popcount_vec(ta_lo, ta_hi)
    food_cnt = bb_popcount_vec(food_lo, food_hi)

    # Static reachability BFS (independent two-flood avoids pinch-point bug).
    ur_lo, ur_hi = ua_lo.copy(), ua_hi.copy()
    uf_lo, uf_hi = ua_lo.copy(), ua_hi.copy()
    while np.any((uf_lo | uf_hi) != ZERO_U64):
        ex_lo, ex_hi = bb_expand_vec(uf_lo, uf_hi)
        uf_lo = ex_lo & pass_lo & ~ur_lo
        uf_hi = ex_hi & pass_hi & ~ur_hi
        ur_lo |= uf_lo
        ur_hi |= uf_hi

    tr_lo, tr_hi = ta_lo.copy(), ta_hi.copy()
    tf_lo, tf_hi = ta_lo.copy(), ta_hi.copy()
    while np.any((tf_lo | tf_hi) != ZERO_U64):
        ex_lo, ex_hi = bb_expand_vec(tf_lo, tf_hi)
        tf_lo = ex_lo & pass_lo & ~tr_lo
        tf_hi = ex_hi & pass_hi & ~tr_hi
        tr_lo |= tf_lo
        tr_hi |= tf_hi

    separated = ((ur_lo & tr_lo) | (ur_hi & tr_hi)) == ZERO_U64
    us_reach = bb_popcount_vec(ur_lo, ur_hi)
    them_reach = bb_popcount_vec(tr_lo, tr_hi)

    ut_adj_lo, ut_adj_hi = bb_expand_vec(ut_lo, ut_hi)
    tt_adj_lo, tt_adj_hi = bb_expand_vec(tt_lo, tt_hi)
    us_tail_static = ((ur_lo & ut_adj_lo) | (ur_hi & ut_adj_hi)) != ZERO_U64
    them_tail_static = ((tr_lo & tt_adj_lo) | (tr_hi & tt_adj_hi)) != ZERO_U64

    # Static simultaneous BFS Voronoi wave + first-food BFS distance.
    uf_lo, uf_hi = ua_lo, ua_hi
    tf_lo, tf_hi = ta_lo, ta_hi
    cl_lo = np.zeros(n, dtype=np.uint64)
    cl_hi = np.zeros(n, dtype=np.uint64)
    uv_lo = np.zeros(n, dtype=np.uint64)
    uv_hi = np.zeros(n, dtype=np.uint64)
    tv_lo = np.zeros(n, dtype=np.uint64)
    tv_hi = np.zeros(n, dtype=np.uint64)
    us_food_bfs = np.zeros(n, dtype=np.int32)
    them_food_bfs = np.zeros(n, dtype=np.int32)
    step = 1

    while np.any(((uf_lo | uf_hi) | (tf_lo | tf_hi)) != ZERO_U64):
        u_hit = (us_food_bfs == 0) & (((uf_lo & food_lo) | (uf_hi & food_hi)) != ZERO_U64)
        t_hit = (them_food_bfs == 0) & (((tf_lo & food_lo) | (tf_hi & food_hi)) != ZERO_U64)
        if np.any(u_hit):
            us_food_bfs[u_hit] = step
        if np.any(t_hit):
            them_food_bfs[t_hit] = step

        uv_lo |= uf_lo & ~tf_lo
        uv_hi |= uf_hi & ~tf_hi
        tv_lo |= tf_lo & ~uf_lo
        tv_hi |= tf_hi & ~uf_hi
        cl_lo |= uf_lo | tf_lo
        cl_hi |= uf_hi | tf_hi

        ue_lo, ue_hi = bb_expand_vec(uf_lo, uf_hi)
        te_lo, te_hi = bb_expand_vec(tf_lo, tf_hi)
        uf_lo = ue_lo & pass_lo & ~cl_lo
        uf_hi = ue_hi & pass_hi & ~cl_hi
        tf_lo = te_lo & pass_lo & ~cl_lo
        tf_hi = te_hi & pass_hi & ~cl_hi
        step += 1

    us_vor = bb_popcount_vec(uv_lo, uv_hi)
    them_vor = bb_popcount_vec(tv_lo, tv_hi)
    us_vor_food = bb_popcount_vec(uv_lo & food_lo, uv_hi & food_hi)
    them_vor_food = bb_popcount_vec(tv_lo & food_lo, tv_hi & food_hi)

    # Time-aware uncoiling BFS/Voronoi matching nnue.c compute_v5_topo() bit-for-bit.
    vac_lo = vacate[:, :64]
    vac_hi = vacate[:, 64:]
    v1_lo, v1_hi = _pack_bool_lo_hi(vac_lo == 1, vac_hi == 1)
    tp_lo = (pass_lo | (v1_lo & occ_lo)) & ~(uh_lo | th_lo)
    tp_hi = (pass_hi | (v1_hi & occ_hi)) & ~(uh_hi | th_hi)

    tuf_lo, tuf_hi = bb_expand_vec(uh_lo, uh_hi)
    tuf_lo &= tp_lo
    tuf_hi &= tp_hi
    ttf_lo, ttf_hi = bb_expand_vec(th_lo, th_hi)
    ttf_lo &= tp_lo
    ttf_hi &= tp_hi

    tur_lo, tur_hi = tuf_lo.copy(), tuf_hi.copy()
    ttr_lo, ttr_hi = ttf_lo.copy(), ttf_hi.copy()
    tcl_lo = np.zeros(n, dtype=np.uint64)
    tcl_hi = np.zeros(n, dtype=np.uint64)
    tuv_lo = np.zeros(n, dtype=np.uint64)
    tuv_hi = np.zeros(n, dtype=np.uint64)
    ttv_lo = np.zeros(n, dtype=np.uint64)
    ttv_hi = np.zeros(n, dtype=np.uint64)
    us_tail_bfs = np.zeros(n, dtype=np.int32)
    them_tail_bfs = np.zeros(n, dtype=np.int32)
    step = 1

    # Active-row compaction keeps late BFS iterations (few long snakes) cheap.
    active = ((tuf_lo | tuf_hi) | (ttf_lo | ttf_hi)) != ZERO_U64
    while np.any(active):
        idx = np.flatnonzero(active)
        uf_a_lo, uf_a_hi = tuf_lo[idx], tuf_hi[idx]
        tf_a_lo, tf_a_hi = ttf_lo[idx], ttf_hi[idx]

        u_hit = (us_tail_bfs[idx] == 0) & (((uf_a_lo & ut_lo[idx]) | (uf_a_hi & ut_hi[idx])) != ZERO_U64)
        t_hit = (them_tail_bfs[idx] == 0) & (((tf_a_lo & tt_lo[idx]) | (tf_a_hi & tt_hi[idx])) != ZERO_U64)
        if np.any(u_hit):
            us_tail_bfs[idx[u_hit]] = step
        if np.any(t_hit):
            them_tail_bfs[idx[t_hit]] = step

        cl_a_lo, cl_a_hi = tcl_lo[idx], tcl_hi[idx]
        tuv_lo[idx] |= uf_a_lo & ~tf_a_lo & ~cl_a_lo
        tuv_hi[idx] |= uf_a_hi & ~tf_a_hi & ~cl_a_hi
        ttv_lo[idx] |= tf_a_lo & ~uf_a_lo & ~cl_a_lo
        ttv_hi[idx] |= tf_a_hi & ~uf_a_hi & ~cl_a_hi
        tcl_lo[idx] = cl_a_lo | uf_a_lo | tf_a_lo
        tcl_hi[idx] = cl_a_hi | uf_a_hi | tf_a_hi

        step += 1
        p_a_lo, p_a_hi = tp_lo[idx], tp_hi[idx]
        if step < 128:
            vs_lo, vs_hi = _pack_bool_lo_hi(vac_lo[idx] == step, vac_hi[idx] == step)
            p_a_lo = p_a_lo | (vs_lo & occ_lo[idx])
            p_a_hi = p_a_hi | (vs_hi & occ_hi[idx])
            tp_lo[idx] = p_a_lo
            tp_hi[idx] = p_a_hi

        ue_lo, ue_hi = bb_expand_vec(uf_a_lo, uf_a_hi)
        te_lo, te_hi = bb_expand_vec(tf_a_lo, tf_a_hi)
        nur_lo, nur_hi = tur_lo[idx], tur_hi[idx]
        ntr_lo, ntr_hi = ttr_lo[idx], ttr_hi[idx]
        nuf_lo = ue_lo & p_a_lo & ~nur_lo
        nuf_hi = ue_hi & p_a_hi & ~nur_hi
        ntf_lo = te_lo & p_a_lo & ~ntr_lo
        ntf_hi = te_hi & p_a_hi & ~ntr_hi

        tuf_lo[idx], tuf_hi[idx] = nuf_lo, nuf_hi
        ttf_lo[idx], ttf_hi[idx] = ntf_lo, ntf_hi
        tur_lo[idx] = nur_lo | nuf_lo
        tur_hi[idx] = nur_hi | nuf_hi
        ttr_lo[idx] = ntr_lo | ntf_lo
        ttr_hi[idx] = ntr_hi | ntf_hi
        active[idx] = ((nuf_lo | nuf_hi) | (ntf_lo | ntf_hi)) != ZERO_U64

    us_tv_reach = bb_popcount_vec(tur_lo, tur_hi)
    them_tv_reach = bb_popcount_vec(ttr_lo, ttr_hi)
    us_tv_vor = bb_popcount_vec(tuv_lo, tuv_hi)
    them_tv_vor = bb_popcount_vec(ttv_lo, ttv_hi)
    tv_separated = ((tur_lo & ttr_lo) | (tur_hi & ttr_hi)) == ZERO_U64

    return (
        us_reach, them_reach, us_vor, them_vor,
        us_exits, them_exits, us_food_bfs, them_food_bfs,
        us_vor_food, them_vor_food, food_cnt,
        us_tv_reach, them_tv_reach, us_tv_vor, them_tv_vor,
        us_tail_bfs, them_tail_bfs,
        separated, us_tail_static, them_tail_static, tv_separated,
    )


def compute_topo_v5_chunked(recs: np.ndarray, chunk_size: int = 32768) -> tuple[np.ndarray, ...]:
    n = len(recs)
    cols = [np.empty(n, dtype=np.int16) for _ in range(_TOPO_INT_COUNT)] + [
        np.empty(n, dtype=np.bool_) for _ in range(_TOPO_TOTAL - _TOPO_INT_COUNT)
    ]
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = recs[s:e]
        wb_lo = np.ascontiguousarray(sl["white_body_lo"], dtype="<u8")
        wb_hi = np.ascontiguousarray(sl["white_body_hi"], dtype="<u8")
        bb_lo = np.ascontiguousarray(sl["black_body_lo"], dtype="<u8")
        bb_hi = np.ascontiguousarray(sl["black_body_hi"], dtype="<u8")
        fd_lo = np.ascontiguousarray(sl["food_lo"], dtype="<u8")
        fd_hi = np.ascontiguousarray(sl["food_hi"], dtype="<u8")
        wh = sl["white_head"].astype(np.int64)
        bh = sl["black_head"].astype(np.int64)
        wt = sl["white_tail"].astype(np.int64)
        bt = sl["black_tail"].astype(np.int64)
        vac = np.ascontiguousarray(sl["vacate"], dtype=np.uint8)
        res = compute_topo_v5_vec(wh, wb_lo, wb_hi, bh, bb_lo, bb_hi, fd_lo, fd_hi, wt, bt, vac)
        for k in range(_TOPO_TOTAL):
            cols[k][s:e] = res[k]
    return tuple(cols)


def _swap_topo_v5(topo: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    t = list(topo)
    for a, b in _TOPO_SWAP_PAIRS:
        t[a], t[b] = t[b], t[a]
    return tuple(t)


def _fill_tail_bfs(x: np.ndarray, d: np.ndarray, base: int) -> None:
    pos = d > 0
    if not np.any(pos):
        return
    x[d == 1, base + 0] = 1.0
    x[pos & (d <= 2), base + 1] = 1.0
    x[pos & (d <= 4), base + 2] = 1.0
    x[pos & (d <= 8), base + 3] = 1.0
    x[pos, base + 4] = 1.0


def build_v5_view(
    u_head: np.ndarray,
    u_body: np.ndarray,
    t_head: np.ndarray,
    t_body: np.ndarray,
    food: np.ndarray,
    u_hp: np.ndarray,
    t_hp: np.ndarray,
    u_len: np.ndarray,
    t_len: np.ndarray,
    u_stuck: np.ndarray,
    t_stuck: np.ndarray,
    topo: tuple[np.ndarray, ...],
) -> np.ndarray:
    n = len(u_head)
    x = np.zeros((n, V5_NUM_FEATURES), dtype=np.float32)
    rows = np.arange(n)

    u_valid = u_head < SQUARE_NB
    t_valid = t_head < SQUARE_NB
    x[rows[u_valid], PLANE_US_HEAD + u_head[u_valid]] = 1.0
    x[:, PLANE_US_BODY : PLANE_US_BODY + SQUARE_NB] = u_body
    x[rows[t_valid], PLANE_THEM_HEAD + t_head[t_valid]] = 1.0
    x[:, PLANE_THEM_BODY : PLANE_THEM_BODY + SQUARE_NB] = t_body
    x[:, PLANE_FOOD : PLANE_FOOD + SQUARE_NB] = food

    uh_ex = u_hp < HP_EXACT
    th_ex = t_hp < HP_EXACT
    x[rows[uh_ex], V3_US_HEALTH + u_hp[uh_ex]] = 1.0
    x[rows[th_ex], V3_THEM_HEALTH + t_hp[th_ex]] = 1.0
    for i, th in enumerate(HP_THRESH):
        x[u_hp >= th, V3_US_HEALTH + HP_EXACT + i] = 1.0
        x[t_hp >= th, V3_THEM_HEALTH + HP_EXACT + i] = 1.0

    for i, th in enumerate(LEN_THRESH):
        x[u_len >= th, V3_US_LEN + i] = 1.0
        x[t_len >= th, V3_THEM_LEN + i] = 1.0

    ldiff = u_len - t_len
    for i, th in enumerate((-16, -8, -4, -2, -1)):
        x[ldiff <= th, V3_LEN_DIFF + i] = 1.0
    x[ldiff == 0, V3_LEN_DIFF + 5] = 1.0
    for i, th in enumerate((1, 2, 4, 8, 16)):
        x[ldiff >= th, V3_LEN_DIFF + 6 + i] = 1.0

    x[rows[u_stuck], V3_US_TAIL_STUCK] = 1.0
    x[rows[t_stuck], V3_THEM_TAIL_STUCK] = 1.0

    if np.any(u_valid):
        hx = u_head % 11
        hy = u_head // 11
        wx = hx[:, None] + OFF_DX[None, :]
        wy = hy[:, None] + OFF_DY[None, :]
        oob = (wx < 0) | (wx >= 11) | (wy < 0) | (wy >= 11)
        inb = (~oob) & u_valid[:, None]
        wsq = np.clip(wy, 0, 10) * 11 + np.clip(wx, 0, 10)

        wall_mask = oob & u_valid[:, None]
        if np.any(wall_mask):
            rr, ss = np.where(wall_mask)
            x[rr, V3_WIN_WALL + ss] = 1.0

        inb_r, inb_s = np.where(inb)
        inb_sq = wsq[inb_r, inb_s]
        ub_hit = u_body[inb_r, inb_sq] > 0
        if np.any(ub_hit):
            x[inb_r[ub_hit], V3_WIN_US_BODY + inb_s[ub_hit]] = 1.0
        th_hit = t_head[inb_r] == inb_sq
        if np.any(th_hit):
            x[inb_r[th_hit], V3_WIN_THEM_HEAD + inb_s[th_hit]] = 1.0
        tb_hit = t_body[inb_r, inb_sq] > 0
        if np.any(tb_hit):
            x[inb_r[tb_hit], V3_WIN_THEM_BODY + inb_s[tb_hit]] = 1.0
        fd_hit = food[inb_r, inb_sq] > 0
        if np.any(fd_hit):
            x[inb_r[fd_hit], V3_WIN_FOOD + inb_s[fd_hit]] = 1.0

        both_valid = u_valid & t_valid
        if np.any(both_valid):
            br = rows[both_valid]
            tx = t_head[br] % 11
            ty = t_head[br] // 11
            ed = np.abs(tx - hx[br]) + np.abs(ty - hy[br])
            x[br, V3_ENEMY_DX + np.clip(tx - hx[br], -10, 10) + 10] = 1.0
            x[br, V3_ENEMY_DY + np.clip(ty - hy[br], -10, 10) + 10] = 1.0
            x[br, V3_ENEMY_DIST + np.clip(ed, 0, 20)] = 1.0

            d2 = ed == 2
            if np.any(d2):
                dr = br[d2]
                x[dr[u_len[dr] > t_len[dr]], V4_H2H_THREAT + 0] = 1.0
                x[dr[u_len[dr] == t_len[dr]], V4_H2H_THREAT + 1] = 1.0
                x[dr[u_len[dr] < t_len[dr]], V4_H2H_THREAT + 2] = 1.0

        dists = np.abs(SQ_X[None, :] - hx[:, None]) + np.abs(SQ_Y[None, :] - hy[:, None])
        dists = np.where(food > 0, dists, 999)
        best_sq = np.argmin(dists, axis=1)
        best_d = dists[rows, best_sq]
        has_food = u_valid & (best_d < 999)
        if np.any(has_food):
            fr = rows[has_food]
            bsq = best_sq[fr]
            x[fr, V3_FOOD_DX + np.clip(SQ_X[bsq] - hx[fr], -10, 10) + 10] = 1.0
            x[fr, V3_FOOD_DY + np.clip(SQ_Y[bsq] - hy[fr], -10, 10) + 10] = 1.0
            x[fr, V3_FOOD_DIST + np.clip(best_d[fr], 0, 20)] = 1.0
        no_food = ~has_food
        if np.any(no_food):
            x[rows[no_food], V3_FOOD_DIST + 21] = 1.0
    else:
        x[:, V3_FOOD_DIST + 21] = 1.0

    (
        us_reach, them_reach, us_vor, them_vor,
        us_exits, them_exits, us_food_bfs, them_food_bfs,
        us_vor_food, them_vor_food, food_cnt,
        us_tv_reach, them_tv_reach, us_tv_vor, them_tv_vor,
        us_tail_bfs, them_tail_bfs,
        separated, us_tail_static, them_tail_static, tv_separated,
    ) = topo

    for i, th in enumerate(REACH_THRESH):
        x[us_reach >= th, V3_US_REACH + i] = 1.0
        x[them_reach >= th, V3_THEM_REACH + i] = 1.0

    vdiff = us_vor - them_vor
    for i, th in enumerate((-25, -16, -10, -6, -3, -1)):
        x[vdiff <= th, V3_VOR_DIFF + i] = 1.0
    x[vdiff == 0, V3_VOR_DIFF + 6] = 1.0
    for i, th in enumerate((1, 3, 6, 10, 16, 25)):
        x[vdiff >= th, V3_VOR_DIFF + 7 + i] = 1.0

    x[separated, V3_SEPARATED] = 1.0

    for base, m in (
        (V3_US_MARGIN, us_reach - u_len),
        (V3_THEM_MARGIN, them_reach - t_len),
        (V4_US_VOR_MARGIN, us_vor - u_len),
        (V4_THEM_VOR_MARGIN, them_vor - t_len),
    ):
        x[m < -8, base + 0] = 1.0
        x[m < -3, base + 1] = 1.0
        x[m < 0, base + 2] = 1.0
        x[m >= 0, base + 3] = 1.0
        x[m >= 6, base + 4] = 1.0

    x[rows, V4_US_EXITS + np.clip(us_exits, 0, 3)] = 1.0
    x[rows, V4_THEM_EXITS + np.clip(them_exits, 0, 3)] = 1.0

    rdiff = us_reach - them_reach
    for i, th in enumerate((-32, -16, -8, -4, -1)):
        x[rdiff <= th, V4_REACH_DIFF + i] = 1.0
    x[rdiff == 0, V4_REACH_DIFF + 5] = 1.0
    for i, th in enumerate((1, 4, 8, 16, 32)):
        x[rdiff >= th, V4_REACH_DIFF + 6 + i] = 1.0

    uf = np.where(us_food_bfs > 0, us_food_bfs, 999)
    tf = np.where(them_food_bfs > 0, them_food_bfs, 999)
    none_f = (uf == 999) & (tf == 999)
    x[none_f, V4_FOOD_RACE + 3] = 1.0
    x[(~none_f) & (uf < tf), V4_FOOD_RACE + 0] = 1.0
    x[(~none_f) & (uf == tf), V4_FOOD_RACE + 1] = 1.0
    x[(~none_f) & (uf > tf), V4_FOOD_RACE + 2] = 1.0

    _fill_food_bfs(x, us_food_bfs, V4_US_FOOD_BFS)
    _fill_food_bfs(x, them_food_bfs, V4_THEM_FOOD_BFS)

    x[rows, V4_FOOD_CNT + np.clip(food_cnt, 0, 4)] = 1.0

    vfdiff = us_vor_food - them_vor_food
    x[vfdiff <= -2, V4_VOR_FOOD_DIFF + 0] = 1.0
    x[vfdiff == -1, V4_VOR_FOOD_DIFF + 1] = 1.0
    x[vfdiff == 0, V4_VOR_FOOD_DIFF + 2] = 1.0
    x[vfdiff == 1, V4_VOR_FOOD_DIFF + 3] = 1.0
    x[vfdiff >= 2, V4_VOR_FOOD_DIFF + 4] = 1.0

    # V5 tail- and vacate-aware features.
    x[us_tail_static, V5_US_TAIL_STATIC] = 1.0
    x[them_tail_static, V5_THEM_TAIL_STATIC] = 1.0

    for i, th in enumerate(REACH_THRESH):
        x[us_tv_reach >= th, V5_US_TV_REACH + i] = 1.0
        x[them_tv_reach >= th, V5_THEM_TV_REACH + i] = 1.0

    tv_rdiff = us_tv_reach - them_tv_reach
    for i, th in enumerate((-32, -16, -8, -4, -1)):
        x[tv_rdiff <= th, V5_TV_REACH_DIFF + i] = 1.0
    x[tv_rdiff == 0, V5_TV_REACH_DIFF + 5] = 1.0
    for i, th in enumerate((1, 4, 8, 16, 32)):
        x[tv_rdiff >= th, V5_TV_REACH_DIFF + 6 + i] = 1.0

    _fill_tail_bfs(x, us_tail_bfs, V5_US_TAIL_BFS)
    _fill_tail_bfs(x, them_tail_bfs, V5_THEM_TAIL_BFS)
    x[us_tail_bfs > 0, V5_TV_US_CAN_TAIL] = 1.0
    x[them_tail_bfs > 0, V5_TV_THEM_CAN_TAIL] = 1.0
    x[tv_separated, V5_TV_SEPARATED] = 1.0

    for base, m in ((V5_TV_US_MARGIN, us_tv_reach - u_len), (V5_TV_THEM_MARGIN, them_tv_reach - t_len)):
        x[m < -4, base + 0] = 1.0
        x[m < 0, base + 1] = 1.0
        x[m >= 0, base + 2] = 1.0
        x[m >= 8, base + 3] = 1.0

    tv_vdiff = us_tv_vor - them_tv_vor
    for i, th in enumerate((-25, -16, -10, -6, -3, -1)):
        x[tv_vdiff <= th, V5_TV_VOR_DIFF + i] = 1.0
    x[tv_vdiff == 0, V5_TV_VOR_DIFF + 6] = 1.0
    for i, th in enumerate((1, 3, 6, 10, 16, 25)):
        x[tv_vdiff >= th, V5_TV_VOR_DIFF + 7 + i] = 1.0

    return x


def encode_batch_v5_np(
    recs: np.ndarray,
    sym_ids: np.ndarray | None = None,
    swap_mask: np.ndarray | None = None,
    pre_topo: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(recs)
    w_body = unpack_bb(recs["white_body_lo"], recs["white_body_hi"])
    b_body = unpack_bb(recs["black_body_lo"], recs["black_body_hi"])
    food = unpack_bb(recs["food_lo"], recs["food_hi"])

    w_head = recs["white_head"].astype(np.int64)
    b_head = recs["black_head"].astype(np.int64)
    w_tail = recs["white_tail"].astype(np.int64)
    b_tail = recs["black_tail"].astype(np.int64)
    w_hp = np.clip(recs["white_health"].astype(np.int64), 0, MAX_HEALTH)
    b_hp = np.clip(recs["black_health"].astype(np.int64), 0, MAX_HEALTH)
    w_len = recs["white_len"].astype(np.int64)
    b_len = recs["black_len"].astype(np.int64)
    w_stuck = (recs["flags"] & 1).astype(np.bool_)
    b_stuck = ((recs["flags"] >> 1) & 1).astype(np.bool_)
    outcome = recs["outcome"].astype(np.float32)
    score = recs["score"].astype(np.float32)
    vac = recs["vacate"]

    if sym_ids is not None:
        perms = D4_PERMS[sym_ids]
        row_idx = np.arange(n)[:, None]
        wp = np.zeros_like(w_body)
        bp = np.zeros_like(b_body)
        fp = np.zeros_like(food)
        wp[row_idx, perms] = w_body
        bp[row_idx, perms] = b_body
        fp[row_idx, perms] = food
        w_body, b_body, food = wp, bp, fp

        w_valid = w_head < SQUARE_NB
        b_valid = b_head < SQUARE_NB
        w_head = np.where(w_valid, perms[np.arange(n), np.clip(w_head, 0, SQUARE_NB - 1)], w_head)
        b_head = np.where(b_valid, perms[np.arange(n), np.clip(b_head, 0, SQUARE_NB - 1)], b_head)

        if pre_topo is None:
            wt_valid = w_tail < SQUARE_NB
            bt_valid = b_tail < SQUARE_NB
            w_tail = np.where(wt_valid, perms[np.arange(n), np.clip(w_tail, 0, SQUARE_NB - 1)], w_tail)
            b_tail = np.where(bt_valid, perms[np.arange(n), np.clip(b_tail, 0, SQUARE_NB - 1)], b_tail)
            vac_p = np.zeros_like(vac)
            vac_p[row_idx, perms] = vac
            vac = vac_p

    if swap_mask is not None and np.any(swap_mask):
        s = swap_mask
        w_body, b_body = np.where(s[:, None], b_body, w_body), np.where(s[:, None], w_body, b_body)
        w_head, b_head = np.where(s, b_head, w_head), np.where(s, w_head, b_head)
        w_tail, b_tail = np.where(s, b_tail, w_tail), np.where(s, w_tail, b_tail)
        w_hp, b_hp = np.where(s, b_hp, w_hp), np.where(s, w_hp, b_hp)
        w_len, b_len = np.where(s, b_len, w_len), np.where(s, w_len, b_len)
        w_stuck, b_stuck = np.where(s, b_stuck, w_stuck), np.where(s, w_stuck, b_stuck)
        outcome = np.where(s, -outcome, outcome)
        score = np.where(s, -score, score)

    if pre_topo is not None:
        t = [arr.astype(np.int32) if i < _TOPO_INT_COUNT else arr for i, arr in enumerate(pre_topo)]
        if swap_mask is not None and np.any(swap_mask):
            s = swap_mask
            for a, b in _TOPO_SWAP_PAIRS:
                t[a], t[b] = np.where(s, t[b], t[a]), np.where(s, t[a], t[b])
        topo_w = tuple(t)
    elif sym_ids is None and (swap_mask is None or not np.any(swap_mask)):
        wb_lo = np.ascontiguousarray(recs["white_body_lo"], dtype="<u8")
        wb_hi = np.ascontiguousarray(recs["white_body_hi"], dtype="<u8")
        bb_lo = np.ascontiguousarray(recs["black_body_lo"], dtype="<u8")
        bb_hi = np.ascontiguousarray(recs["black_body_hi"], dtype="<u8")
        fd_lo = np.ascontiguousarray(recs["food_lo"], dtype="<u8")
        fd_hi = np.ascontiguousarray(recs["food_hi"], dtype="<u8")
        topo_w = compute_topo_v5_vec(
            w_head, wb_lo, wb_hi, b_head, bb_lo, bb_hi, fd_lo, fd_hi,
            w_tail, b_tail, np.ascontiguousarray(vac, dtype=np.uint8),
        )
    else:
        wb_lo, wb_hi = pack_bb_u64(w_body)
        bb_lo, bb_hi = pack_bb_u64(b_body)
        fd_lo, fd_hi = pack_bb_u64(food)
        topo_w = compute_topo_v5_vec(
            w_head, wb_lo, wb_hi, b_head, bb_lo, bb_hi, fd_lo, fd_hi,
            w_tail, b_tail, np.ascontiguousarray(vac, dtype=np.uint8),
        )

    topo_b = _swap_topo_v5(topo_w)
    x_w = build_v5_view(w_head, w_body, b_head, b_body, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck, topo_w)
    x_b = build_v5_view(b_head, b_body, w_head, w_body, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck, topo_b)
    buckets = np.clip((w_len + b_len - 6) // 6, 0, NUM_BUCKETS - 1).astype(np.int64)
    return x_w, x_b, buckets, outcome, score


def quantize_v5_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-FT_QMAX, FT_QMAX).astype("<i2")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    psqt_max = int(PSQT_CLAMP * QA * QB)
    psqt_w = np.rint(sd["psqt.weight"].T * (QA * QB)).clip(-psqt_max, psqt_max).astype("<i4")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b, "psqt_weight": psqt_w}
    for k in range(NUM_BUCKETS):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(V4_L3_IN) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn5(path: Path, q: dict[str, np.ndarray], ft_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V5_MAGIC,
        NNUE_V5_VERSION,
        V5_NUM_FEATURES,
        ft_size,
        L1_SIZE,
        L2_SIZE,
        NUM_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
    )
    with path.open("wb") as f:
        f.write(header)
        f.write(q["ft_weight"].tobytes())
        f.write(q["ft_bias"].tobytes())
        f.write(q["psqt_weight"].tobytes())
        for k in range(NUM_BUCKETS):
            f.write(q[f"l1_w_{k}"].tobytes())
            f.write(q[f"l1_b_{k}"].tobytes())
            f.write(q[f"l2_w_{k}"].tobytes())
            f.write(q[f"l2_b_{k}"].tobytes())
            f.write(q[f"l3_w_{k}"].tobytes())
            f.write(q[f"l3_b_{k}"].tobytes())


def eval_v5_quantized_np(
    q: dict[str, np.ndarray], x_w: np.ndarray, x_b: np.ndarray, buckets: np.ndarray, ft_size: int
) -> np.ndarray:
    n = len(buckets)
    pair_out = ft_size // 2
    ft_w = q["ft_weight"].astype(np.int64)
    ft_b = q["ft_bias"].astype(np.int64)
    psqt_w = q["psqt_weight"].astype(np.int64)

    aw = np.clip(x_w.astype(np.int64) @ ft_w + ft_b, 0, QA)
    ab = np.clip(x_b.astype(np.int64) @ ft_w + ft_b, 0, QA)
    a0 = np.concatenate([aw[:, :pair_out] * aw[:, pair_out:], ab[:, :pair_out] * ab[:, pair_out:]], axis=1)

    psqt_all_w = x_w.astype(np.int64) @ psqt_w
    psqt_all_b = x_b.astype(np.int64) @ psqt_w

    out = np.zeros(n, dtype=np.int32)
    for k in range(NUM_BUCKETS):
        m = buckets == k
        if not np.any(m):
            continue
        s1 = a0[m] @ q[f"l1_w_{k}"].astype(np.int64).T + q[f"l1_b_{k}"].astype(np.int64)
        h1 = np.clip(c_div_trunc(s1, QA * QB), 0, QA)
        h1_sq = c_div_trunc(h1 * h1, QA)
        h1_cat = np.concatenate([h1, h1_sq], axis=1)

        s2 = h1_cat @ q[f"l2_w_{k}"].astype(np.int64).T + q[f"l2_b_{k}"].astype(np.int64)
        h2 = np.clip(c_div_trunc(s2, QB), 0, QA)
        h2_cat = np.concatenate([h1, h2], axis=1)

        s3 = h2_cat @ q[f"l3_w_{k}"].astype(np.int64) + q[f"l3_b_{k}"].astype(np.int64)[0]
        psqt_diff = c_div_trunc(psqt_all_w[m, k] - psqt_all_b[m, k], 2)
        out[m] = c_div_trunc((s3 + psqt_diff) * EVAL_SCALE, QA * QB).astype(np.int32)
    return out


def make_v5_gpu_dataset(recs: np.ndarray, topo: tuple[np.ndarray, ...], device, torch):
    """Upload packed fields + D4-invariant v5 topology to VRAM (no vacate array needed!)."""
    n = len(recs)
    wb_lo = torch.from_numpy(np.ascontiguousarray(recs["white_body_lo"]).view(np.int64)).to(device)
    wb_hi = torch.from_numpy(np.ascontiguousarray(recs["white_body_hi"]).view(np.int64)).to(device)
    bb_lo = torch.from_numpy(np.ascontiguousarray(recs["black_body_lo"]).view(np.int64)).to(device)
    bb_hi = torch.from_numpy(np.ascontiguousarray(recs["black_body_hi"]).view(np.int64)).to(device)
    fd_lo = torch.from_numpy(np.ascontiguousarray(recs["food_lo"]).view(np.int64)).to(device)
    fd_hi = torch.from_numpy(np.ascontiguousarray(recs["food_hi"]).view(np.int64)).to(device)

    w_head = torch.from_numpy(np.ascontiguousarray(recs["white_head"], dtype=np.uint8)).to(device)
    b_head = torch.from_numpy(np.ascontiguousarray(recs["black_head"], dtype=np.uint8)).to(device)
    w_hp = torch.from_numpy(np.clip(recs["white_health"], 0, MAX_HEALTH).astype(np.uint8)).to(device)
    b_hp = torch.from_numpy(np.clip(recs["black_health"], 0, MAX_HEALTH).astype(np.uint8)).to(device)
    w_len = torch.from_numpy(np.ascontiguousarray(recs["white_len"], dtype=np.uint8)).to(device)
    b_len = torch.from_numpy(np.ascontiguousarray(recs["black_len"], dtype=np.uint8)).to(device)
    flags = torch.from_numpy(np.ascontiguousarray(recs["flags"], dtype=np.uint8)).to(device)
    outcome = torch.from_numpy(np.ascontiguousarray(recs["outcome"], dtype=np.int8)).to(device)
    score = torch.from_numpy(np.ascontiguousarray(recs["score"], dtype=np.int16)).to(device)
    topo_t = tuple(torch.from_numpy(np.ascontiguousarray(arr)).to(device) for arr in topo)

    vram_mb = n * (6 * 8 + 7 + 1 + 2 + _TOPO_INT_COUNT * 2 + (_TOPO_TOTAL - _TOPO_INT_COUNT)) / (1024 * 1024)
    return {
        "n": n,
        "wb_lo": wb_lo, "wb_hi": wb_hi,
        "bb_lo": bb_lo, "bb_hi": bb_hi,
        "fd_lo": fd_lo, "fd_hi": fd_hi,
        "w_head": w_head, "b_head": b_head,
        "w_hp": w_hp, "b_hp": b_hp,
        "w_len": w_len, "b_len": b_len,
        "flags": flags,
        "outcome": outcome, "score": score,
        "topo": topo_t,
        "vram_mb": vram_mb,
    }


class V5GpuEncoder:
    """Pure-GPU batch feature builder matching encode_batch_v5_np() bit-for-bit."""

    def __init__(self, device, torch) -> None:
        self.device = device
        self.torch = torch
        self.bits64 = torch.arange(64, dtype=torch.int64, device=device)
        self.bits57 = torch.arange(SQUARE_NB - 64, dtype=torch.int64, device=device)
        perms_np = D4_PERMS.astype(np.int64)
        inv_np = np.argsort(perms_np, axis=1).astype(np.int64)
        self.perms = torch.from_numpy(perms_np).to(device)
        self.inv_perms = torch.from_numpy(inv_np).to(device)
        self.off_dx = torch.from_numpy(OFF_DX.astype(np.int64)).to(device)
        self.off_dy = torch.from_numpy(OFF_DY.astype(np.int64)).to(device)
        self.sq_x = torch.from_numpy(SQ_X.astype(np.int64)).to(device)
        self.sq_y = torch.from_numpy(SQ_Y.astype(np.int64)).to(device)
        self.sq_idx = torch.arange(SQUARE_NB, dtype=torch.int64, device=device)

        self.hp_thresh = torch.tensor(HP_THRESH, dtype=torch.int64, device=device)
        self.len_thresh = torch.tensor(LEN_THRESH, dtype=torch.int64, device=device)
        self.ldiff_neg = torch.tensor((-16, -8, -4, -2, -1), dtype=torch.int64, device=device)
        self.ldiff_pos = torch.tensor((1, 2, 4, 8, 16), dtype=torch.int64, device=device)
        self.reach_thresh = torch.tensor(REACH_THRESH, dtype=torch.int64, device=device)
        self.vor_neg = torch.tensor((-25, -16, -10, -6, -3, -1), dtype=torch.int64, device=device)
        self.vor_pos = torch.tensor((1, 3, 6, 10, 16, 25), dtype=torch.int64, device=device)
        self.rdiff_neg = torch.tensor((-32, -16, -8, -4, -1), dtype=torch.int64, device=device)
        self.rdiff_pos = torch.tensor((1, 4, 8, 16, 32), dtype=torch.int64, device=device)
        self.food_bfs_le = torch.tensor((2, 3, 4, 6, 9, 13), dtype=torch.int64, device=device)
        self.tail_bfs_le = torch.tensor((2, 4, 8), dtype=torch.int64, device=device)

    def _unpack_bb(self, lo, hi):
        t = self.torch
        b_lo = ((lo[:, None] >> self.bits64[None, :]) & 1).ne(0)
        b_hi = ((hi[:, None] >> self.bits57[None, :]) & 1).ne(0)
        return t.cat([b_lo, b_hi], dim=1)

    def _build_view(self, u_head, u_body, t_head, t_body, food, u_hp, t_hp, u_len, t_len, u_stuck, t_stuck, topo, dtype):
        t = self.torch
        n = u_head.shape[0]
        x = t.zeros((n, V5_NUM_FEATURES), dtype=dtype, device=self.device)
        u_valid = u_head < SQUARE_NB
        t_valid = t_head < SQUARE_NB
        u_h_c = u_head.clamp(0, SQUARE_NB - 1)
        t_h_c = t_head.clamp(0, SQUARE_NB - 1)

        # Global planes (0..604).
        x.scatter_(1, PLANE_US_HEAD + u_h_c[:, None], u_valid[:, None].to(dtype))
        x[:, PLANE_US_BODY : PLANE_US_BODY + SQUARE_NB] = u_body.to(dtype)
        x.scatter_(1, PLANE_THEM_HEAD + t_h_c[:, None], t_valid[:, None].to(dtype))
        x[:, PLANE_THEM_BODY : PLANE_THEM_BODY + SQUARE_NB] = t_body.to(dtype)
        x[:, PLANE_FOOD : PLANE_FOOD + SQUARE_NB] = food.to(dtype)

        # Health exact 0..15 + thermometer.
        uh_ex = u_hp < HP_EXACT
        th_ex = t_hp < HP_EXACT
        x.scatter_(1, V3_US_HEALTH + u_hp.clamp(0, HP_EXACT - 1)[:, None], uh_ex[:, None].to(dtype))
        x.scatter_(1, V3_THEM_HEALTH + t_hp.clamp(0, HP_EXACT - 1)[:, None], th_ex[:, None].to(dtype))
        x[:, V3_US_HEALTH + HP_EXACT : V3_US_HEALTH + HP_EXACT + 8] = (u_hp[:, None] >= self.hp_thresh[None, :]).to(dtype)
        x[:, V3_THEM_HEALTH + HP_EXACT : V3_THEM_HEALTH + HP_EXACT + 8] = (t_hp[:, None] >= self.hp_thresh[None, :]).to(dtype)

        # Length thermometer + len_diff + tail_stuck.
        x[:, V3_US_LEN : V3_US_LEN + 16] = (u_len[:, None] >= self.len_thresh[None, :]).to(dtype)
        x[:, V3_THEM_LEN : V3_THEM_LEN + 16] = (t_len[:, None] >= self.len_thresh[None, :]).to(dtype)
        ldiff = u_len - t_len
        x[:, V3_LEN_DIFF : V3_LEN_DIFF + 5] = (ldiff[:, None] <= self.ldiff_neg[None, :]).to(dtype)
        x[:, V3_LEN_DIFF + 5] = (ldiff == 0).to(dtype)
        x[:, V3_LEN_DIFF + 6 : V3_LEN_DIFF + 11] = (ldiff[:, None] >= self.ldiff_pos[None, :]).to(dtype)
        x[:, V3_US_TAIL_STUCK] = u_stuck.to(dtype)
        x[:, V3_THEM_TAIL_STUCK] = t_stuck.to(dtype)

        # 7x7 egocentric window.
        hx = u_h_c % 11
        hy = u_h_c // 11
        wx = hx[:, None] + self.off_dx[None, :]
        wy = hy[:, None] + self.off_dy[None, :]
        oob = (wx < 0) | (wx >= 11) | (wy < 0) | (wy >= 11)
        inb = (~oob) & u_valid[:, None]
        wsq = wy.clamp(0, 10) * 11 + wx.clamp(0, 10)

        x[:, V3_WIN_WALL : V3_WIN_WALL + WIN_CELLS] = (oob & u_valid[:, None]).to(dtype)
        x[:, V3_WIN_US_BODY : V3_WIN_US_BODY + WIN_CELLS] = (u_body.gather(1, wsq) & inb).to(dtype)
        x[:, V3_WIN_THEM_HEAD : V3_WIN_THEM_HEAD + WIN_CELLS] = ((t_head[:, None] == wsq) & inb).to(dtype)
        x[:, V3_WIN_THEM_BODY : V3_WIN_THEM_BODY + WIN_CELLS] = (t_body.gather(1, wsq) & inb).to(dtype)
        x[:, V3_WIN_FOOD : V3_WIN_FOOD + WIN_CELLS] = (food.gather(1, wsq) & inb).to(dtype)

        # Enemy relative + h2h threat.
        both_valid = u_valid & t_valid
        tx = t_h_c % 11
        ty = t_h_c // 11
        edx = (tx - hx).clamp(-10, 10) + 10
        edy = (ty - hy).clamp(-10, 10) + 10
        ed = (tx - hx).abs() + (ty - hy).abs()
        ed_c = ed.clamp(0, 20)
        bv_f = both_valid[:, None].to(dtype)
        x.scatter_(1, V3_ENEMY_DX + edx[:, None], bv_f)
        x.scatter_(1, V3_ENEMY_DY + edy[:, None], bv_f)
        x.scatter_(1, V3_ENEMY_DIST + ed_c[:, None], bv_f)

        d2 = both_valid & (ed == 2)
        x[:, V4_H2H_THREAT + 0] = (d2 & (u_len > t_len)).to(dtype)
        x[:, V4_H2H_THREAT + 1] = (d2 & (u_len == t_len)).to(dtype)
        x[:, V4_H2H_THREAT + 2] = (d2 & (u_len < t_len)).to(dtype)

        # Nearest food (tie-break ascending square index).
        dists = (self.sq_x[None, :] - hx[:, None]).abs() + (self.sq_y[None, :] - hy[:, None]).abs()
        keys = t.where(food, (dists << 8) | self.sq_idx[None, :], 999 << 8)
        best_sq = keys.argmin(dim=1)
        best_d = (keys.gather(1, best_sq[:, None]).squeeze(1)) >> 8
        has_food = u_valid & (best_d < 999)
        hf_f = has_food[:, None].to(dtype)
        fdx = (self.sq_x[best_sq] - hx).clamp(-10, 10) + 10
        fdy = (self.sq_y[best_sq] - hy).clamp(-10, 10) + 10
        x.scatter_(1, V3_FOOD_DX + fdx[:, None], hf_f)
        x.scatter_(1, V3_FOOD_DY + fdy[:, None], hf_f)
        x.scatter_(1, V3_FOOD_DIST + best_d.clamp(0, 20)[:, None], hf_f)
        x[:, V3_FOOD_DIST + 21] = (~has_food).to(dtype)

        (
            us_reach, them_reach, us_vor, them_vor,
            us_exits, them_exits, us_food_bfs, them_food_bfs,
            us_vor_food, them_vor_food, food_cnt,
            us_tv_reach, them_tv_reach, us_tv_vor, them_tv_vor,
            us_tail_bfs, them_tail_bfs,
            separated, us_tail_static, them_tail_static, tv_separated,
        ) = topo

        x[:, V3_US_REACH : V3_US_REACH + 16] = (us_reach[:, None] >= self.reach_thresh[None, :]).to(dtype)
        x[:, V3_THEM_REACH : V3_THEM_REACH + 16] = (them_reach[:, None] >= self.reach_thresh[None, :]).to(dtype)

        vdiff = us_vor - them_vor
        x[:, V3_VOR_DIFF : V3_VOR_DIFF + 6] = (vdiff[:, None] <= self.vor_neg[None, :]).to(dtype)
        x[:, V3_VOR_DIFF + 6] = (vdiff == 0).to(dtype)
        x[:, V3_VOR_DIFF + 7 : V3_VOR_DIFF + 13] = (vdiff[:, None] >= self.vor_pos[None, :]).to(dtype)
        x[:, V3_SEPARATED] = separated.to(dtype)

        for base, m in (
            (V3_US_MARGIN, us_reach - u_len),
            (V3_THEM_MARGIN, them_reach - t_len),
            (V4_US_VOR_MARGIN, us_vor - u_len),
            (V4_THEM_VOR_MARGIN, them_vor - t_len),
        ):
            x[:, base + 0] = (m < -8).to(dtype)
            x[:, base + 1] = (m < -3).to(dtype)
            x[:, base + 2] = (m < 0).to(dtype)
            x[:, base + 3] = (m >= 0).to(dtype)
            x[:, base + 4] = (m >= 6).to(dtype)

        one = t.ones((n, 1), dtype=dtype, device=self.device)
        x.scatter_(1, V4_US_EXITS + us_exits.clamp(0, 3)[:, None], one)
        x.scatter_(1, V4_THEM_EXITS + them_exits.clamp(0, 3)[:, None], one)

        rdiff = us_reach - them_reach
        x[:, V4_REACH_DIFF : V4_REACH_DIFF + 5] = (rdiff[:, None] <= self.rdiff_neg[None, :]).to(dtype)
        x[:, V4_REACH_DIFF + 5] = (rdiff == 0).to(dtype)
        x[:, V4_REACH_DIFF + 6 : V4_REACH_DIFF + 11] = (rdiff[:, None] >= self.rdiff_pos[None, :]).to(dtype)

        uf = t.where(us_food_bfs > 0, us_food_bfs, 999)
        tf = t.where(them_food_bfs > 0, them_food_bfs, 999)
        none_f = (uf == 999) & (tf == 999)
        x[:, V4_FOOD_RACE + 0] = ((~none_f) & (uf < tf)).to(dtype)
        x[:, V4_FOOD_RACE + 1] = ((~none_f) & (uf == tf)).to(dtype)
        x[:, V4_FOOD_RACE + 2] = ((~none_f) & (uf > tf)).to(dtype)
        x[:, V4_FOOD_RACE + 3] = none_f.to(dtype)

        for base, d in ((V4_US_FOOD_BFS, us_food_bfs), (V4_THEM_FOOD_BFS, them_food_bfs)):
            pos = d > 0
            x[:, base + 0] = (d == 1).to(dtype)
            x[:, base + 1 : base + 7] = (pos[:, None] & (d[:, None] <= self.food_bfs_le[None, :])).to(dtype)
            x[:, base + 7] = pos.to(dtype)

        x.scatter_(1, V4_FOOD_CNT + food_cnt.clamp(0, 4)[:, None], one)

        vfdiff = us_vor_food - them_vor_food
        x[:, V4_VOR_FOOD_DIFF + 0] = (vfdiff <= -2).to(dtype)
        x[:, V4_VOR_FOOD_DIFF + 1] = (vfdiff == -1).to(dtype)
        x[:, V4_VOR_FOOD_DIFF + 2] = (vfdiff == 0).to(dtype)
        x[:, V4_VOR_FOOD_DIFF + 3] = (vfdiff == 1).to(dtype)
        x[:, V4_VOR_FOOD_DIFF + 4] = (vfdiff >= 2).to(dtype)

        # V5 tail- and vacate-aware features.
        x[:, V5_US_TAIL_STATIC] = us_tail_static.to(dtype)
        x[:, V5_THEM_TAIL_STATIC] = them_tail_static.to(dtype)
        x[:, V5_US_TV_REACH : V5_US_TV_REACH + 16] = (us_tv_reach[:, None] >= self.reach_thresh[None, :]).to(dtype)
        x[:, V5_THEM_TV_REACH : V5_THEM_TV_REACH + 16] = (them_tv_reach[:, None] >= self.reach_thresh[None, :]).to(dtype)

        tv_rdiff = us_tv_reach - them_tv_reach
        x[:, V5_TV_REACH_DIFF : V5_TV_REACH_DIFF + 5] = (tv_rdiff[:, None] <= self.rdiff_neg[None, :]).to(dtype)
        x[:, V5_TV_REACH_DIFF + 5] = (tv_rdiff == 0).to(dtype)
        x[:, V5_TV_REACH_DIFF + 6 : V5_TV_REACH_DIFF + 11] = (tv_rdiff[:, None] >= self.rdiff_pos[None, :]).to(dtype)

        for base, d in ((V5_US_TAIL_BFS, us_tail_bfs), (V5_THEM_TAIL_BFS, them_tail_bfs)):
            pos = d > 0
            x[:, base + 0] = (d == 1).to(dtype)
            x[:, base + 1 : base + 4] = (pos[:, None] & (d[:, None] <= self.tail_bfs_le[None, :])).to(dtype)
            x[:, base + 4] = pos.to(dtype)

        x[:, V5_TV_US_CAN_TAIL] = (us_tail_bfs > 0).to(dtype)
        x[:, V5_TV_THEM_CAN_TAIL] = (them_tail_bfs > 0).to(dtype)
        x[:, V5_TV_SEPARATED] = tv_separated.to(dtype)

        for base, m in ((V5_TV_US_MARGIN, us_tv_reach - u_len), (V5_TV_THEM_MARGIN, them_tv_reach - t_len)):
            x[:, base + 0] = (m < -4).to(dtype)
            x[:, base + 1] = (m < 0).to(dtype)
            x[:, base + 2] = (m >= 0).to(dtype)
            x[:, base + 3] = (m >= 8).to(dtype)

        tv_vdiff = us_tv_vor - them_tv_vor
        x[:, V5_TV_VOR_DIFF : V5_TV_VOR_DIFF + 6] = (tv_vdiff[:, None] <= self.vor_neg[None, :]).to(dtype)
        x[:, V5_TV_VOR_DIFF + 6] = (tv_vdiff == 0).to(dtype)
        x[:, V5_TV_VOR_DIFF + 7 : V5_TV_VOR_DIFF + 13] = (tv_vdiff[:, None] >= self.vor_pos[None, :]).to(dtype)
        return x

    def encode_batch(self, ds: dict, idx, syms=None, swaps=None, dtype=None):
        t = self.torch
        if dtype is None:
            dtype = t.float32
        w_body = self._unpack_bb(ds["wb_lo"][idx], ds["wb_hi"][idx])
        b_body = self._unpack_bb(ds["bb_lo"][idx], ds["bb_hi"][idx])
        food = self._unpack_bb(ds["fd_lo"][idx], ds["fd_hi"][idx])
        w_head = ds["w_head"][idx].to(t.int64)
        b_head = ds["b_head"][idx].to(t.int64)
        w_hp = ds["w_hp"][idx].to(t.int64)
        b_hp = ds["b_hp"][idx].to(t.int64)
        w_len = ds["w_len"][idx].to(t.int64)
        b_len = ds["b_len"][idx].to(t.int64)
        fl = ds["flags"][idx]
        w_stuck = (fl & 1).ne(0)
        b_stuck = ((fl >> 1) & 1).ne(0)
        outcome = ds["outcome"][idx].to(t.float32)
        score = ds["score"][idx].to(t.float32)

        if syms is not None:
            inv_p = self.inv_perms[syms]
            fwd_p = self.perms[syms]
            w_body = w_body.gather(1, inv_p)
            b_body = b_body.gather(1, inv_p)
            food = food.gather(1, inv_p)
            w_valid = w_head < SQUARE_NB
            b_valid = b_head < SQUARE_NB
            w_head = t.where(w_valid, fwd_p.gather(1, w_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_head)
            b_head = t.where(b_valid, fwd_p.gather(1, b_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_head)

        tp = [arr[idx].to(t.int64) if i < _TOPO_INT_COUNT else arr[idx] for i, arr in enumerate(ds["topo"])]

        if swaps is not None:
            s = swaps
            sm = s[:, None]
            w_body, b_body = t.where(sm, b_body, w_body), t.where(sm, w_body, b_body)
            w_head, b_head = t.where(s, b_head, w_head), t.where(s, w_head, b_head)
            w_hp, b_hp = t.where(s, b_hp, w_hp), t.where(s, w_hp, b_hp)
            w_len, b_len = t.where(s, b_len, w_len), t.where(s, w_len, b_len)
            w_stuck, b_stuck = t.where(s, b_stuck, w_stuck), t.where(s, w_stuck, b_stuck)
            outcome = t.where(s, -outcome, outcome)
            score = t.where(s, -score, score)
            for a, b in _TOPO_SWAP_PAIRS:
                tp[a], tp[b] = t.where(s, tp[b], tp[a]), t.where(s, tp[a], tp[b])

        topo_w = tuple(tp)
        topo_b = _swap_topo_v5(topo_w)
        x_w = self._build_view(w_head, w_body, b_head, b_body, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck, topo_w, dtype)
        x_b = self._build_view(b_head, b_body, w_head, w_body, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck, topo_b, dtype)
        buckets = ((w_len + b_len - 6) // 6).clamp(0, NUM_BUCKETS - 1)
        return x_w, x_b, buckets, outcome, score


def verify_c_parity_v5(
    nnue_check: str,
    weights_path: Path,
    data_path: Path,
    q: dict[str, np.ndarray],
    recs: np.ndarray,
    ft_size: int,
    count: int,
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_v5_np(sub)
    py_scores = eval_v5_quantized_np(q, x_w, x_b, buckets, ft_size)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SNN5-{ft_size} parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"SNN5-{ft_size} C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v5 (FT=256/384) and export SNN5 weights.")
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="TRV2 (192-byte) selfplay files")
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--ft-size", type=int, default=384, choices=[256, 384])
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--warm-start-v4", type=Path, default=None, help="Warm-start SNN5-384 from an SNN4 .pt checkpoint")
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v5.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v5.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--lambda-eval", type=float, default=0.40)
    ap.add_argument("--bucket-power", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ft_size = args.ft_size
    pair_out = ft_size // 2
    l1_in = pair_out * 2

    class SnakeNNUEv5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V5_NUM_FEATURES, ft_size)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.psqt = nn.Linear(V5_NUM_FEATURES, NUM_BUCKETS, bias=False)
            nn.init.zeros_(self.psqt.weight)
            self.l1 = nn.ModuleList([nn.Linear(l1_in, L1_SIZE) for _ in range(NUM_BUCKETS)])
            self.l2 = nn.ModuleList([nn.Linear(V4_L2_IN, L2_SIZE) for _ in range(NUM_BUCKETS)])
            self.l3 = nn.ModuleList([nn.Linear(V4_L3_IN, 1) for _ in range(NUM_BUCKETS)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            a0 = torch.cat([aw[:, :pair_out] * aw[:, pair_out:], ab[:, :pair_out] * ab[:, pair_out:]], dim=1)

            psqt_w = self.psqt(x_w)
            psqt_b = self.psqt(x_b)
            rows = torch.arange(x_w.shape[0], device=x_w.device)
            psqt_diff = (psqt_w[rows, buckets] - psqt_b[rows, buckets]) * 0.5

            out = torch.empty((x_w.shape[0],), dtype=a0.dtype, device=a0.device)
            for k in range(NUM_BUCKETS):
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
            self.ft.weight.clamp_(-FT_CLAMP, FT_CLAMP)
            self.ft.bias.clamp_(-4.0, 4.0)
            self.psqt.weight.clamp_(-PSQT_CLAMP, PSQT_CLAMP)
            for k in range(NUM_BUCKETS):
                self.l1[k].weight.clamp_(-w_max, w_max)
                self.l1[k].bias.clamp_(-4.0, 4.0)
                self.l2[k].weight.clamp_(-w_max, w_max)
                self.l2[k].bias.clamp_(-4.0, 4.0)
                self.l3[k].weight.clamp_(-w_max, w_max)
                self.l3[k].bias.clamp_(-4.0, 4.0)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_bf16 = device.type == "cuda" and args.amp in ("auto", "bf16")
    feat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.data_weights is not None and len(args.data_weights) not in (0, len(args.data)):
        raise SystemExit("--data-weights must match --data length")
    if args.file_lambdas is not None and len(args.file_lambdas) not in (0, len(args.data)):
        raise SystemExit("--file-lambdas must match --data length")
    d_weights = args.data_weights if (args.data_weights and len(args.data_weights) == len(args.data)) else [1.0] * len(args.data)
    d_lambdas = args.file_lambdas if (args.file_lambdas and len(args.file_lambdas) == len(args.data)) else [args.lambda_eval] * len(args.data)

    parts = []
    file_wt_parts = []
    file_lam_parts = []
    game_offset = 0
    for data_path, fw, fl in zip(args.data, d_weights, d_lambdas):
        fsize = data_path.stat().st_size
        if fsize % RECORD_V2_DTYPE.itemsize != 0:
            raise SystemExit(f"{data_path}: size {fsize} is not a multiple of TRV2 record size 192")
        part = np.fromfile(data_path, dtype=RECORD_V2_DTYPE)
        if len(part) == 0:
            continue
        if len(args.data) > 1:
            part = part.copy()
            part["game_id"] = part["game_id"] + np.uint32(game_offset)
            game_offset = int(part["game_id"].max()) + 1
        parts.append(part)
        file_wt_parts.append(np.full(len(part), fw, dtype=np.float64))
        file_lam_parts.append(np.full(len(part), fl, dtype=np.float32))
    if not parts:
        raise RuntimeError(f"No records loaded from {args.data}")
    recs = np.concatenate(parts) if len(parts) > 1 else parts[0]
    rec_fw = np.concatenate(file_wt_parts) if len(file_wt_parts) > 1 else file_wt_parts[0]
    rec_lam = np.concatenate(file_lam_parts) if len(file_lam_parts) > 1 else file_lam_parts[0]

    game_ids = np.unique(recs["game_id"])
    rng.shuffle(game_ids)
    n_val_games = max(1, int(len(game_ids) * args.val_frac)) if len(game_ids) > 1 else 0
    val_ids = set(game_ids[:n_val_games].tolist())
    is_val = np.isin(recs["game_id"], list(val_ids)) if val_ids else np.zeros(len(recs), dtype=bool)
    train_recs = recs[~is_val]
    train_fw = rec_fw[~is_val]
    train_lam = rec_lam[~is_val]
    val_recs = recs[is_val] if np.any(is_val) else recs[: min(len(recs), 4096)]
    val_lam = rec_lam[is_val] if np.any(is_val) else rec_lam[: min(len(recs), 4096)]

    train_bk = np.clip((train_recs["white_len"].astype(np.int64) + train_recs["black_len"].astype(np.int64) - 6) // 6, 0, NUM_BUCKETS - 1)
    bk_counts = np.bincount(train_bk, minlength=NUM_BUCKETS)
    sample_w = train_fw.copy()
    if args.bucket_power > 0.0:
        w_bk = np.where(bk_counts > 0, bk_counts.astype(np.float64) ** (-args.bucket_power), 0.0)
        sample_w *= w_bk[train_bk]
    use_weighted = (args.bucket_power > 0.0) or (not np.all(train_fw == train_fw[0]))
    sample_probs = sample_w / sample_w.sum() if use_weighted else None

    print(
        f"SNN5-{ft_size} device={device} amp={'bf16' if use_bf16 else 'fp32'} total={len(recs)} "
        f"train={len(train_recs)} val={len(val_recs)} games={len(game_ids)} "
        f"file_lambdas={d_lambdas} bucket_power={args.bucket_power} data_weights={d_weights}"
    )
    print("  train bucket counts:", bk_counts.tolist())

    tp0 = time.monotonic()
    train_topo = compute_topo_v5_chunked(train_recs)
    val_topo = compute_topo_v5_chunked(val_recs)
    print(f"  precomputed D4-invariant v5 topology in {time.monotonic() - tp0:.1f}s")

    use_gpu_enc = device.type == "cuda"
    train_gpu = val_gpu = gpu_enc = sample_cdf = train_lam_t = val_lam_t = None
    if use_gpu_enc:
        tg0 = time.monotonic()
        train_gpu = make_v5_gpu_dataset(train_recs, train_topo, device, torch)
        val_gpu = make_v5_gpu_dataset(val_recs, val_topo, device, torch)
        train_lam_t = torch.from_numpy(train_lam).to(device)
        val_lam_t = torch.from_numpy(val_lam).to(device)
        gpu_enc = V5GpuEncoder(device, torch)
        if sample_probs is not None:
            sample_cdf = torch.cumsum(torch.from_numpy(sample_probs).to(device), dim=0)
            sample_cdf[-1] = 1.0
        print(
            f"  uploaded packed dataset to VRAM ({train_gpu['vram_mb'] + val_gpu['vram_mb']:.1f} MiB) "
            f"in {time.monotonic() - tg0:.2f}s"
        )

    model = SnakeNNUEv5().to(device)
    if args.init_pt is not None and args.warm_start_v4 is not None:
        raise SystemExit("Pass only one of --init-pt or --warm-start-v4")
    if args.init_pt is not None:
        ckpt = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"warm-started from {args.init_pt}")
    elif args.warm_start_v4 is not None:
        if ft_size != 384:
            raise SystemExit("--warm-start-v4 requires --ft-size 384")
        ckpt = torch.load(args.warm_start_v4, map_location=device, weights_only=False)
        src_sd = ckpt["state_dict"]
        with torch.no_grad():
            model.ft.weight.zero_()
            model.ft.weight[:, :V4_NUM_FEATURES].copy_(src_sd["ft.weight"])
            model.ft.bias.copy_(src_sd["ft.bias"])
            model.psqt.weight.zero_()
            model.psqt.weight[:, :V4_NUM_FEATURES].copy_(src_sd["psqt.weight"])
            for k in range(NUM_BUCKETS):
                model.l1[k].weight.copy_(src_sd[f"l1.{k}.weight"])
                model.l1[k].bias.copy_(src_sd[f"l1.{k}.bias"])
                model.l2[k].weight.copy_(src_sd[f"l2.{k}.weight"])
                model.l2[k].bias.copy_(src_sd[f"l2.{k}.bias"])
                model.l3[k].weight.copy_(src_sd[f"l3.{k}.weight"])
                model.l3[k].bias.copy_(src_sd[f"l3.{k}.bias"])
        print(f"warm-started SNN5-384 from SNN4 checkpoint {args.warm_start_v4} (v5 columns zero-init)")
    model.clamp_weights_()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.monotonic()
    n_train = len(train_recs)
    n_val = len(val_recs)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if use_gpu_enc:
            if sample_cdf is not None:
                u = torch.rand(n_train, dtype=torch.float64, device=device)
                order_t = torch.searchsorted(sample_cdf, u).clamp_(0, n_train - 1)
            else:
                order_t = torch.randperm(n_train, device=device)
            loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)

            for start in range(0, n_train, args.batch_size):
                idx_t = order_t[start : start + args.batch_size]
                bsz = idx_t.shape[0]
                syms_t = torch.randint(0, 8, (bsz,), device=device)
                swaps_t = torch.rand((bsz,), device=device) < 0.5
                xw_t, xb_t, bk_t, out_t, score_t = gpu_enc.encode_batch(
                    train_gpu, idx_t, syms=syms_t, swaps=swaps_t, dtype=feat_dtype
                )
                wdl_t = (out_t + 1.0) * 0.5
                eval_p_t = torch.sigmoid(score_t / float(EVAL_SCALE))
                lam_t = train_lam_t[idx_t]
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
        else:
            if sample_probs is not None:
                order = rng.choice(n_train, size=n_train, replace=True, p=sample_probs)
            else:
                order = rng.permutation(n_train)
            loss_sum = 0.0
            seen = 0
            for start in range(0, len(order), args.batch_size):
                idx = order[start : start + args.batch_size]
                batch = train_recs[idx]
                pre_t = tuple(arr[idx] for arr in train_topo)
                syms = rng.integers(0, 8, size=len(batch))
                swaps = rng.random(len(batch)) < 0.5
                x_w, x_b, buckets, outcome, score = encode_batch_v5_np(batch, syms, swaps, pre_topo=pre_t)

                xw_t = torch.from_numpy(x_w).to(device, non_blocking=True)
                xb_t = torch.from_numpy(x_b).to(device, non_blocking=True)
                bk_t = torch.from_numpy(buckets).to(device, non_blocking=True)
                wdl_t = (torch.from_numpy(outcome).to(device, non_blocking=True) + 1.0) * 0.5
                eval_p_t = torch.sigmoid(torch.from_numpy(score).to(device, non_blocking=True) / float(EVAL_SCALE))
                lam_t = torch.from_numpy(train_lam[idx]).to(device, non_blocking=True)
                target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t

                opt.zero_grad(set_to_none=True)
                logits = model(xw_t, xb_t, bk_t)
                loss = F.binary_cross_entropy_with_logits(logits, target_t)
                loss.backward()
                opt.step()
                model.clamp_weights_()

                loss_sum += float(loss.item()) * len(batch)
                seen += len(batch)
            train_loss = loss_sum / max(1, seen)

        sched.step()
        model.eval()
        with torch.no_grad():
            if use_gpu_enc:
                v_loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
                for start in range(0, n_val, args.batch_size):
                    end = min(n_val, start + args.batch_size)
                    idx_t = torch.arange(start, end, device=device)
                    bsz = end - start
                    xw_t, xb_t, bk_t, out_t, score_t = gpu_enc.encode_batch(
                        val_gpu, idx_t, dtype=feat_dtype
                    )
                    wdl_t = (out_t + 1.0) * 0.5
                    eval_p_t = torch.sigmoid(score_t / float(EVAL_SCALE))
                    lam_t = val_lam_t[start:end]
                    target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(xw_t, xb_t, bk_t)
                    vl = F.binary_cross_entropy_with_logits(logits.float(), target_t)
                    v_loss_sum_t += vl.to(torch.float64) * bsz
                val_loss = float(v_loss_sum_t.item()) / max(1, n_val)
            else:
                v_loss_sum = 0.0
                v_seen = 0
                for start in range(0, n_val, args.batch_size):
                    end = min(n_val, start + args.batch_size)
                    vb = val_recs[start:end]
                    v_pre_t = tuple(arr[start:end] for arr in val_topo)
                    vx_w, vx_b, vbk, vout, vscore = encode_batch_v5_np(vb, pre_topo=v_pre_t)
                    xw_t = torch.from_numpy(vx_w).to(device)
                    xb_t = torch.from_numpy(vx_b).to(device)
                    bk_t = torch.from_numpy(vbk).to(device)
                    wdl_t = (torch.from_numpy(vout).to(device) + 1.0) * 0.5
                    eval_p_t = torch.sigmoid(torch.from_numpy(vscore).to(device) / float(EVAL_SCALE))
                    lam_t = torch.from_numpy(val_lam[start:end]).to(device)
                    target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t
                    vl = F.binary_cross_entropy_with_logits(model(xw_t, xb_t, bk_t), target_t)
                    v_loss_sum += float(vl.item()) * len(vb)
                    v_seen += len(vb)
                val_loss = v_loss_sum / max(1, v_seen)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(
            f"epoch {epoch:3d}/{args.epochs}  train_loss={train_loss:.5f}  "
            f"val_loss={val_loss:.5f}  lr={sched.get_last_lr()[0]:.2e}  "
            f"elapsed={time.monotonic() - t0:.1f}s{marker}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.5f})")

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": f"SNN5-{ft_size}",
            "ft_size": ft_size,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v5_state_dict(sd_np)
    write_snn5(args.out_bin, q, ft_size)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE)
    verify_c_parity_v5(args.nnue_check, args.out_bin, first_data, q, first_recs, ft_size, min(512, len(first_recs)))


if __name__ == "__main__":
    main()
