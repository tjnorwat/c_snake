#!/usr/bin/env python3
"""Train SNAKE_NNUE_v3 (thermometer length/health + 7x7 + rel + Voronoi/reach) and export SNN3."""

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
    FT_SIZE,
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
    RECORD_DTYPE,
    SQUARE_NB,
    c_div_trunc,
    unpack_bb,
)
from train_nnue_v2 import OFF_DX, OFF_DY, PAIR_OUT, SLOTS, SQ_X, SQ_Y, V2_L1_IN, WIN_CELLS

# Must match nnue.h SNN3 constants exactly.
NNUE_V3_MAGIC = 0x334E4E53  # "SNN3"
NNUE_V3_VERSION = 3

HP_EXACT = 16
HP_THRESH = (20, 30, 40, 50, 60, 75, 90, 100)
HP_FEATS = HP_EXACT + len(HP_THRESH)  # 24
LEN_THRESH = (4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, 48, 56, 64)
LEN_DIFF_FEATS = 11
REACH_THRESH = (1, 2, 4, 6, 8, 12, 16, 20, 26, 32, 40, 50, 62, 76, 92, 110)

V3_US_HEALTH = 605
V3_THEM_HEALTH = V3_US_HEALTH + HP_FEATS
V3_US_LEN = V3_THEM_HEALTH + HP_FEATS
V3_THEM_LEN = V3_US_LEN + len(LEN_THRESH)
V3_LEN_DIFF = V3_THEM_LEN + len(LEN_THRESH)
V3_US_TAIL_STUCK = V3_LEN_DIFF + LEN_DIFF_FEATS
V3_THEM_TAIL_STUCK = V3_US_TAIL_STUCK + 1
V3_GLOBAL = V3_THEM_TAIL_STUCK + 1
assert V3_GLOBAL == 698

V3_WIN_WALL = V3_GLOBAL
V3_WIN_US_BODY = V3_WIN_WALL + WIN_CELLS
V3_WIN_THEM_HEAD = V3_WIN_US_BODY + WIN_CELLS
V3_WIN_THEM_BODY = V3_WIN_THEM_HEAD + WIN_CELLS
V3_WIN_FOOD = V3_WIN_THEM_BODY + WIN_CELLS
V3_ENEMY_DX = V3_WIN_FOOD + WIN_CELLS
V3_ENEMY_DY = V3_ENEMY_DX + 21
V3_ENEMY_DIST = V3_ENEMY_DY + 21
V3_FOOD_DX = V3_ENEMY_DIST + 21
V3_FOOD_DY = V3_FOOD_DX + 21
V3_FOOD_DIST = V3_FOOD_DY + 21
V3_US_REACH = V3_FOOD_DIST + 22
V3_THEM_REACH = V3_US_REACH + len(REACH_THRESH)
V3_VOR_DIFF = V3_THEM_REACH + len(REACH_THRESH)
V3_SEPARATED = V3_VOR_DIFF + 13
V3_US_MARGIN = V3_SEPARATED + 1
V3_THEM_MARGIN = V3_US_MARGIN + 5
V3_NUM_FEATURES = V3_THEM_MARGIN + 5
assert V3_NUM_FEATURES == 1126

FT_CLAMP = 0.55
FT_QMAX = 70  # rint(0.55 * 127)

# Precomputed 11x11 bitboard masks matching nnue.c exactly.
HI_MASK = np.uint64((1 << 57) - 1)
FILE_A_LO = np.uint64(sum(1 << (r * 11) for r in range(6)))
FILE_A_HI = np.uint64(sum(1 << (r * 11 - 64) for r in range(6, 11)))
FILE_K_LO = np.uint64(sum(1 << (r * 11 + 10) for r in range(5)))
FILE_K_HI = np.uint64(sum(1 << (r * 11 + 10 - 64) for r in range(5, 11)))
NOT_FILE_A_LO = ~FILE_A_LO
NOT_FILE_A_HI = (~FILE_A_HI) & HI_MASK
NOT_FILE_K_LO = ~FILE_K_LO
NOT_FILE_K_HI = (~FILE_K_HI) & HI_MASK

SH_11 = np.uint64(11)
SH_53 = np.uint64(53)
SH_1 = np.uint64(1)
SH_63 = np.uint64(63)
ONE_U64 = np.uint64(1)
ZERO_U64 = np.uint64(0)

# Fast byte popcount LUT for uint64 arrays.
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def pack_bb_u64(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, 121] uint8 {0,1} into little-endian (lo, hi) uint64 [N]."""
    n = bits.shape[0]
    pad = np.zeros((n, 128), dtype=np.uint8)
    pad[:, :SQUARE_NB] = bits
    packed = np.packbits(pad, axis=1, bitorder="little")  # [N, 16] uint8
    u64 = np.ascontiguousarray(packed).view("<u8").reshape(n, 2)
    return u64[:, 0].copy(), u64[:, 1].copy()


def bb_popcount_vec(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    lo_c = POPCOUNT_LUT[np.ascontiguousarray(lo, dtype="<u8").view(np.uint8).reshape(-1, 8)].sum(axis=1)
    hi_c = POPCOUNT_LUT[np.ascontiguousarray(hi, dtype="<u8").view(np.uint8).reshape(-1, 8)].sum(axis=1)
    return lo_c + hi_c


def bb_expand_vec(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e_lo = lo & NOT_FILE_K_LO
    e_hi = hi & NOT_FILE_K_HI
    w_lo = lo & NOT_FILE_A_LO
    w_hi = hi & NOT_FILE_A_HI
    out_lo = (lo << SH_11) | (lo >> SH_11) | (hi << SH_53) | (e_lo << SH_1) | (w_lo >> SH_1) | (w_hi << SH_63)
    out_hi = ((hi << SH_11) | (lo >> SH_53) | (hi >> SH_11) | (e_hi << SH_1) | (e_lo >> SH_63) | (w_hi >> SH_1)) & HI_MASK
    return out_lo, out_hi


def compute_topo_vec(
    u_head: np.ndarray,
    u_body_lo: np.ndarray,
    u_body_hi: np.ndarray,
    t_head: np.ndarray,
    t_body_lo: np.ndarray,
    t_body_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(u_head)
    occ_lo = u_body_lo | t_body_lo
    occ_hi = u_body_hi | t_body_hi

    uh_lo = np.zeros(n, dtype=np.uint64)
    uh_hi = np.zeros(n, dtype=np.uint64)
    th_lo = np.zeros(n, dtype=np.uint64)
    th_hi = np.zeros(n, dtype=np.uint64)

    uv = u_head < SQUARE_NB
    tv = t_head < SQUARE_NB
    u_lo_m = uv & (u_head < 64)
    u_hi_m = uv & (u_head >= 64)
    t_lo_m = tv & (t_head < 64)
    t_hi_m = tv & (t_head >= 64)
    uh_lo[u_lo_m] = ONE_U64 << u_head[u_lo_m].astype(np.uint64)
    uh_hi[u_hi_m] = ONE_U64 << (u_head[u_hi_m] - 64).astype(np.uint64)
    th_lo[t_lo_m] = ONE_U64 << t_head[t_lo_m].astype(np.uint64)
    th_hi[t_hi_m] = ONE_U64 << (t_head[t_hi_m] - 64).astype(np.uint64)

    occ_lo = occ_lo | uh_lo | th_lo
    occ_hi = occ_hi | uh_hi | th_hi
    pass_lo = ~occ_lo
    pass_hi = (~occ_hi) & HI_MASK

    ua_lo, ua_hi = bb_expand_vec(uh_lo, uh_hi)
    ua_lo &= pass_lo
    ua_hi &= pass_hi
    ta_lo, ta_hi = bb_expand_vec(th_lo, th_hi)
    ta_lo &= pass_lo
    ta_hi &= pass_hi

    # Independent reachability BFS for both sides (handles pinch-point heads whose
    # adjacent squares lie in disconnected components).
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

    # Simultaneous BFS Voronoi wave.
    uf_lo, uf_hi = ua_lo, ua_hi
    tf_lo, tf_hi = ta_lo, ta_hi
    cl_lo = np.zeros(n, dtype=np.uint64)
    cl_hi = np.zeros(n, dtype=np.uint64)
    uv_lo = np.zeros(n, dtype=np.uint64)
    uv_hi = np.zeros(n, dtype=np.uint64)
    tv_lo = np.zeros(n, dtype=np.uint64)
    tv_hi = np.zeros(n, dtype=np.uint64)

    while np.any(((uf_lo | uf_hi) | (tf_lo | tf_hi)) != ZERO_U64):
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

    us_vor = bb_popcount_vec(uv_lo, uv_hi)
    them_vor = bb_popcount_vec(tv_lo, tv_hi)
    return us_reach, them_reach, us_vor, them_vor, separated


def build_v3_view(
    u_head: np.ndarray,
    u_body: np.ndarray,
    u_body_lo: np.ndarray,
    u_body_hi: np.ndarray,
    t_head: np.ndarray,
    t_body: np.ndarray,
    t_body_lo: np.ndarray,
    t_body_hi: np.ndarray,
    food: np.ndarray,
    u_hp: np.ndarray,
    t_hp: np.ndarray,
    u_len: np.ndarray,
    t_len: np.ndarray,
    u_stuck: np.ndarray,
    t_stuck: np.ndarray,
    topo: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    n = len(u_head)
    x = np.zeros((n, V3_NUM_FEATURES), dtype=np.float32)
    rows = np.arange(n)

    u_valid = u_head < SQUARE_NB
    t_valid = t_head < SQUARE_NB
    x[rows[u_valid], PLANE_US_HEAD + u_head[u_valid]] = 1.0
    x[:, PLANE_US_BODY : PLANE_US_BODY + SQUARE_NB] = u_body
    x[rows[t_valid], PLANE_THEM_HEAD + t_head[t_valid]] = 1.0
    x[:, PLANE_THEM_BODY : PLANE_THEM_BODY + SQUARE_NB] = t_body
    x[:, PLANE_FOOD : PLANE_FOOD + SQUARE_NB] = food

    # Health: exact 0..15 + thermometer thresholds.
    uh_ex = u_hp < HP_EXACT
    th_ex = t_hp < HP_EXACT
    x[rows[uh_ex], V3_US_HEALTH + u_hp[uh_ex]] = 1.0
    x[rows[th_ex], V3_THEM_HEALTH + t_hp[th_ex]] = 1.0
    for i, th in enumerate(HP_THRESH):
        x[u_hp >= th, V3_US_HEALTH + HP_EXACT + i] = 1.0
        x[t_hp >= th, V3_THEM_HEALTH + HP_EXACT + i] = 1.0

    # Length: thermometer thresholds.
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

    # 7x7 egocentric window + enemy/food relative vectors.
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
            x[br, V3_ENEMY_DX + np.clip(tx - hx[br], -10, 10) + 10] = 1.0
            x[br, V3_ENEMY_DY + np.clip(ty - hy[br], -10, 10) + 10] = 1.0
            x[br, V3_ENEMY_DIST + np.clip(np.abs(tx - hx[br]) + np.abs(ty - hy[br]), 0, 20)] = 1.0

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

    # Topology features from precomputed Voronoi/reach tuple.
    us_reach, them_reach, us_vor, them_vor, separated = topo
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

    u_m = us_reach - u_len
    t_m = them_reach - t_len
    for base, m in ((V3_US_MARGIN, u_m), (V3_THEM_MARGIN, t_m)):
        x[m < -8, base + 0] = 1.0
        x[m < -3, base + 1] = 1.0
        x[m < 0, base + 2] = 1.0
        x[m >= 0, base + 3] = 1.0
        x[m >= 6, base + 4] = 1.0

    return x


def compute_topo_chunked(
    recs: np.ndarray, chunk_size: int = 65536
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute D4-invariant reachability/Voronoi counts once per dataset."""
    n = len(recs)
    wr = np.empty(n, dtype=np.int16)
    br = np.empty(n, dtype=np.int16)
    wv = np.empty(n, dtype=np.int16)
    bv = np.empty(n, dtype=np.int16)
    sep = np.empty(n, dtype=np.bool_)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = recs[s:e]
        wb_lo = np.ascontiguousarray(sl["white_body_lo"], dtype="<u8")
        wb_hi = np.ascontiguousarray(sl["white_body_hi"], dtype="<u8")
        bb_lo = np.ascontiguousarray(sl["black_body_lo"], dtype="<u8")
        bb_hi = np.ascontiguousarray(sl["black_body_hi"], dtype="<u8")
        wh = sl["white_head"].astype(np.int64)
        bh = sl["black_head"].astype(np.int64)
        a, b, c, d, sp = compute_topo_vec(wh, wb_lo, wb_hi, bh, bb_lo, bb_hi)
        wr[s:e] = a
        br[s:e] = b
        wv[s:e] = c
        bv[s:e] = d
        sep[s:e] = sp
    return wr, br, wv, bv, sep


def encode_batch_v3_np(
    recs: np.ndarray,
    sym_ids: np.ndarray | None = None,
    swap_mask: np.ndarray | None = None,
    pre_topo: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(recs)
    w_body = unpack_bb(recs["white_body_lo"], recs["white_body_hi"])
    b_body = unpack_bb(recs["black_body_lo"], recs["black_body_hi"])
    food = unpack_bb(recs["food_lo"], recs["food_hi"])

    w_head = recs["white_head"].astype(np.int64)
    b_head = recs["black_head"].astype(np.int64)
    w_hp = np.clip(recs["white_health"].astype(np.int64), 0, MAX_HEALTH)
    b_hp = np.clip(recs["black_health"].astype(np.int64), 0, MAX_HEALTH)
    w_len = recs["white_len"].astype(np.int64)
    b_len = recs["black_len"].astype(np.int64)
    w_stuck = (recs["flags"] & 1).astype(np.bool_)
    b_stuck = ((recs["flags"] >> 1) & 1).astype(np.bool_)
    outcome = recs["outcome"].astype(np.float32)
    score = recs["score"].astype(np.float32)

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

    if swap_mask is not None and np.any(swap_mask):
        s = swap_mask
        w_body, b_body = np.where(s[:, None], b_body, w_body), np.where(s[:, None], w_body, b_body)
        w_head, b_head = np.where(s, b_head, w_head), np.where(s, w_head, b_head)
        w_hp, b_hp = np.where(s, b_hp, w_hp), np.where(s, w_hp, b_hp)
        w_len, b_len = np.where(s, b_len, w_len), np.where(s, w_len, b_len)
        w_stuck, b_stuck = np.where(s, b_stuck, w_stuck), np.where(s, w_stuck, b_stuck)
        outcome = np.where(s, -outcome, outcome)
        score = np.where(s, -score, score)

    if pre_topo is not None:
        w_reach, b_reach, w_vor, b_vor, sep = (arr.astype(np.int32) if i < 4 else arr for i, arr in enumerate(pre_topo))
        if swap_mask is not None and np.any(swap_mask):
            s = swap_mask
            w_reach, b_reach = np.where(s, b_reach, w_reach), np.where(s, w_reach, b_reach)
            w_vor, b_vor = np.where(s, b_vor, w_vor), np.where(s, w_vor, b_vor)
        wb_lo = bb_lo = np.empty(0, dtype=np.uint64)
        wb_hi = bb_hi = np.empty(0, dtype=np.uint64)
    elif sym_ids is None and (swap_mask is None or not np.any(swap_mask)):
        wb_lo = np.ascontiguousarray(recs["white_body_lo"], dtype="<u8")
        wb_hi = np.ascontiguousarray(recs["white_body_hi"], dtype="<u8")
        bb_lo = np.ascontiguousarray(recs["black_body_lo"], dtype="<u8")
        bb_hi = np.ascontiguousarray(recs["black_body_hi"], dtype="<u8")
        w_reach, b_reach, w_vor, b_vor, sep = compute_topo_vec(w_head, wb_lo, wb_hi, b_head, bb_lo, bb_hi)
    else:
        wb_lo, wb_hi = pack_bb_u64(w_body)
        bb_lo, bb_hi = pack_bb_u64(b_body)
        w_reach, b_reach, w_vor, b_vor, sep = compute_topo_vec(w_head, wb_lo, wb_hi, b_head, bb_lo, bb_hi)
    topo_w = (w_reach, b_reach, w_vor, b_vor, sep)
    topo_b = (b_reach, w_reach, b_vor, w_vor, sep)

    x_w = build_v3_view(w_head, w_body, wb_lo, wb_hi, b_head, b_body, bb_lo, bb_hi, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck, topo_w)
    x_b = build_v3_view(b_head, b_body, bb_lo, bb_hi, w_head, w_body, wb_lo, wb_hi, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck, topo_b)
    buckets = np.clip((w_len + b_len - 6) // 6, 0, NUM_BUCKETS - 1).astype(np.int64)
    return x_w, x_b, buckets, outcome, score


def quantize_v3_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-FT_QMAX, FT_QMAX).astype("<i2")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b}
    for k in range(NUM_BUCKETS):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(L2_SIZE) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn3(path: Path, q: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V3_MAGIC,
        NNUE_V3_VERSION,
        V3_NUM_FEATURES,
        FT_SIZE,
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
        for k in range(NUM_BUCKETS):
            f.write(q[f"l1_w_{k}"].tobytes())
            f.write(q[f"l1_b_{k}"].tobytes())
            f.write(q[f"l2_w_{k}"].tobytes())
            f.write(q[f"l2_b_{k}"].tobytes())
            f.write(q[f"l3_w_{k}"].tobytes())
            f.write(q[f"l3_b_{k}"].tobytes())


def eval_v3_quantized_np(
    q: dict[str, np.ndarray], x_w: np.ndarray, x_b: np.ndarray, buckets: np.ndarray
) -> np.ndarray:
    n = len(buckets)
    ft_w = q["ft_weight"].astype(np.int64)
    ft_b = q["ft_bias"].astype(np.int64)

    aw = np.clip(x_w.astype(np.int64) @ ft_w + ft_b, 0, QA)
    ab = np.clip(x_b.astype(np.int64) @ ft_w + ft_b, 0, QA)
    a0 = np.concatenate([aw[:, :PAIR_OUT] * aw[:, PAIR_OUT:], ab[:, :PAIR_OUT] * ab[:, PAIR_OUT:]], axis=1)

    out = np.zeros(n, dtype=np.int32)
    for k in range(NUM_BUCKETS):
        m = buckets == k
        if not np.any(m):
            continue
        s1 = a0[m] @ q[f"l1_w_{k}"].astype(np.int64).T + q[f"l1_b_{k}"].astype(np.int64)
        h1 = np.clip(c_div_trunc(s1, QA * QB), 0, QA)
        s2 = h1 @ q[f"l2_w_{k}"].astype(np.int64).T + q[f"l2_b_{k}"].astype(np.int64)
        h2 = np.clip(c_div_trunc(s2, QB), 0, QA)
        s3 = h2 @ q[f"l3_w_{k}"].astype(np.int64) + q[f"l3_b_{k}"].astype(np.int64)[0]
        out[m] = c_div_trunc(s3 * EVAL_SCALE, QA * QB).astype(np.int32)
    return out


def verify_c_parity_v3(
    nnue_check: str, weights_path: Path, data_path: Path, q: dict[str, np.ndarray], recs: np.ndarray, count: int
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_v3_np(sub)
    py_scores = eval_v3_quantized_np(q, x_w, x_b, buckets)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SNN3 parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(f"SNN3 C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v3 and export SNN3 weights.")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v3.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v3.pt"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lambda-eval", type=float, default=0.0)
    ap.add_argument("--bucket-power", type=float, default=0.4, help="Inverse-frequency sampling exponent (0=natural)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SnakeNNUEv3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V3_NUM_FEATURES, FT_SIZE)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.l1 = nn.ModuleList([nn.Linear(V2_L1_IN, L1_SIZE) for _ in range(NUM_BUCKETS)])
            self.l2 = nn.ModuleList([nn.Linear(L1_SIZE, L2_SIZE) for _ in range(NUM_BUCKETS)])
            self.l3 = nn.ModuleList([nn.Linear(L2_SIZE, 1) for _ in range(NUM_BUCKETS)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            a0 = torch.cat([aw[:, :PAIR_OUT] * aw[:, PAIR_OUT:], ab[:, :PAIR_OUT] * ab[:, PAIR_OUT:]], dim=1)

            out = torch.empty((x_w.shape[0],), dtype=a0.dtype, device=a0.device)
            for k in range(NUM_BUCKETS):
                mask = buckets == k
                if not mask.any():
                    continue
                h1 = torch.clamp(self.l1[k](a0[mask]), 0.0, 1.0)
                h2 = torch.clamp(self.l2[k](h1), 0.0, 1.0)
                out[mask] = self.l3[k](h2).squeeze(1)
            return out

        @torch.no_grad()
        def clamp_weights_(self) -> None:
            w_max = 127.0 / QB
            self.ft.weight.clamp_(-FT_CLAMP, FT_CLAMP)
            self.ft.bias.clamp_(-4.0, 4.0)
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

    parts = []
    game_offset = 0
    for data_path in args.data:
        part = np.fromfile(data_path, dtype=RECORD_DTYPE)
        if len(part) == 0:
            continue
        if len(args.data) > 1:
            part = part.copy()
            part["game_id"] = part["game_id"] + np.uint32(game_offset)
            game_offset = int(part["game_id"].max()) + 1
        parts.append(part)
    if not parts:
        raise RuntimeError(f"No records loaded from {args.data}")
    recs = np.concatenate(parts) if len(parts) > 1 else parts[0]

    game_ids = np.unique(recs["game_id"])
    rng.shuffle(game_ids)
    n_val_games = max(1, int(len(game_ids) * args.val_frac)) if len(game_ids) > 1 else 0
    val_ids = set(game_ids[:n_val_games].tolist())
    is_val = np.isin(recs["game_id"], list(val_ids)) if val_ids else np.zeros(len(recs), dtype=bool)
    train_recs = recs[~is_val]
    val_recs = recs[is_val] if np.any(is_val) else recs[: min(len(recs), 4096)]

    # Optional inverse-frequency phase bucket weights for rare late-game buckets (b5-b7).
    train_bk = np.clip((train_recs["white_len"].astype(np.int64) + train_recs["black_len"].astype(np.int64) - 6) // 6, 0, NUM_BUCKETS - 1)
    bk_counts = np.bincount(train_bk, minlength=NUM_BUCKETS)
    sample_probs = None
    if args.bucket_power > 0.0:
        w_bk = np.where(bk_counts > 0, bk_counts.astype(np.float64) ** (-args.bucket_power), 0.0)
        sample_w = w_bk[train_bk]
        sample_probs = sample_w / sample_w.sum()

    print(
        f"SNN3 device={device} total={len(recs)} train={len(train_recs)} val={len(val_recs)} "
        f"games={len(game_ids)} lambda_eval={args.lambda_eval} bucket_power={args.bucket_power}"
    )
    print("  train bucket counts:", bk_counts.tolist())

    tp0 = time.monotonic()
    train_topo = compute_topo_chunked(train_recs)
    val_topo = compute_topo_chunked(val_recs)
    print(f"  precomputed D4-invariant Voronoi/reach topology in {time.monotonic() - tp0:.1f}s")

    model = SnakeNNUEv3().to(device)
    if args.init_pt is not None:
        ckpt = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"warm-started from {args.init_pt}")
    model.clamp_weights_()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        if sample_probs is not None:
            order = rng.choice(len(train_recs), size=len(train_recs), replace=True, p=sample_probs)
        else:
            order = rng.permutation(len(train_recs))
        loss_sum = 0.0
        seen = 0

        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            batch = train_recs[idx]
            pre_t = tuple(arr[idx] for arr in train_topo)
            syms = rng.integers(0, 8, size=len(batch))
            swaps = rng.random(len(batch)) < 0.5
            x_w, x_b, buckets, outcome, score = encode_batch_v3_np(batch, syms, swaps, pre_topo=pre_t)

            xw_t = torch.from_numpy(x_w).to(device, non_blocking=True)
            xb_t = torch.from_numpy(x_b).to(device, non_blocking=True)
            bk_t = torch.from_numpy(buckets).to(device, non_blocking=True)
            wdl_t = (torch.from_numpy(outcome).to(device, non_blocking=True) + 1.0) * 0.5
            eval_p_t = torch.sigmoid(torch.from_numpy(score).to(device, non_blocking=True) / float(EVAL_SCALE))
            target_t = args.lambda_eval * eval_p_t + (1.0 - args.lambda_eval) * wdl_t

            opt.zero_grad(set_to_none=True)
            logits = model(xw_t, xb_t, bk_t)
            loss = F.binary_cross_entropy_with_logits(logits, target_t)
            loss.backward()
            opt.step()
            model.clamp_weights_()

            loss_sum += float(loss.item()) * len(batch)
            seen += len(batch)

        sched.step()
        model.eval()
        v_loss_sum = 0.0
        v_seen = 0
        with torch.no_grad():
            for start in range(0, len(val_recs), args.batch_size):
                end = min(len(val_recs), start + args.batch_size)
                vb = val_recs[start:end]
                v_pre_t = tuple(arr[start:end] for arr in val_topo)
                vx_w, vx_b, vbk, vout, vscore = encode_batch_v3_np(vb, pre_topo=v_pre_t)
                xw_t = torch.from_numpy(vx_w).to(device)
                xb_t = torch.from_numpy(vx_b).to(device)
                bk_t = torch.from_numpy(vbk).to(device)
                wdl_t = (torch.from_numpy(vout).to(device) + 1.0) * 0.5
                eval_p_t = torch.sigmoid(torch.from_numpy(vscore).to(device) / float(EVAL_SCALE))
                target_t = args.lambda_eval * eval_p_t + (1.0 - args.lambda_eval) * wdl_t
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
            f"epoch {epoch:3d}/{args.epochs}  train_loss={loss_sum / max(1, seen):.5f}  "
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
            "arch": "SNN3",
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v3_state_dict(sd_np)
    write_snn3(args.out_bin, q)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_DTYPE)
    verify_c_parity_v3(args.nnue_check, args.out_bin, first_data, q, first_recs, min(512, len(first_recs)))


if __name__ == "__main__":
    main()
