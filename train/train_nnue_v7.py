#!/usr/bin/env python3
"""Train SNAKE_NNUE_v7 (SNN6 + split-chamber reach/parity/tail + Voronoi parity + starvation + 10 buckets)."""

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
    QA,
    QB,
    SQUARE_NB,
    c_div_trunc,
    unpack_bb,
)
from train_nnue_v3 import (
    HI_MASK,
    ZERO_U64,
    bb_expand_vec,
    bb_popcount_vec,
    pack_bb_u64,
)
from train_nnue_v4 import PSQT_CLAMP, V4_L2_IN, V4_L3_IN
from train_nnue_v5 import RECORD_V2_DTYPE, _pack_bool_lo_hi, _sq_to_bb_vec
from train_nnue_v6 import (
    V6_NUM_FEATURES,
    V6GpuEncoder,
    _TOPO_INT_COUNT as _V6_INT_COUNT,
    _TOPO_SWAP_PAIRS as _V6_SWAP_PAIRS,
    _parity_max_steps_vec,
    _swap_topo_v6,
    build_v6_view,
)

# Must match nnue.h SNN7 constants exactly.
NNUE_V7_MAGIC = 0x374E4E53  # "SNN7"
NNUE_V7_VERSION = 7
V7_NUM_BUCKETS = 10  # 0..7 connected len bins, 8 sep (tot_len < 46), 9 sep (tot_len >= 46)

V7_US_SPLIT = V6_NUM_FEATURES
V7_THEM_SPLIT = V7_US_SPLIT + 1
V7_US_CHAMBER_MARGIN = V7_THEM_SPLIT + 1
V7_THEM_CHAMBER_MARGIN = V7_US_CHAMBER_MARGIN + 5
V7_US_CHAMBER_PAR_MARGIN = V7_THEM_CHAMBER_MARGIN + 5
V7_THEM_CHAMBER_PAR_MARGIN = V7_US_CHAMBER_PAR_MARGIN + 5
V7_CHAMBER_DIFF = V7_THEM_CHAMBER_PAR_MARGIN + 5
V7_US_VOR_PAR_MARGIN = V7_CHAMBER_DIFF + 11
V7_THEM_VOR_PAR_MARGIN = V7_US_VOR_PAR_MARGIN + 5
V7_US_STARVE = V7_THEM_VOR_PAR_MARGIN + 5
V7_THEM_STARVE = V7_US_STARVE + 4
V7_US_CHAMBER_TAIL = V7_THEM_STARVE + 4
V7_THEM_CHAMBER_TAIL = V7_US_CHAMBER_TAIL + 1
V7_NUM_FEATURES = V7_THEM_CHAMBER_TAIL + 1
assert V7_NUM_FEATURES == 1285

FT_CLAMP = 0.50
FT_QMAX = 63  # 471 * 63 + 508 = 30181 < INT16_MAX

ONE_U64 = np.uint64(1)

# Topo tuple layout (28 arrays, D4-invariant):
#   0..16: V6 ints (17)
#   17..18: us/them best_chamber
#   19..20: us/them best_chamber_par
#   21..22: us/them vor_max_steps
#   23: tv_separated (bool)
#   24..25: us/them split (bool)
#   26..27: us/them chamber_tail (bool)
_V7_INT_COUNT = 23
_V7_BOOL_COUNT = 5
_V7_TOTAL = _V7_INT_COUNT + _V7_BOOL_COUNT
_V7_SWAP_PAIRS = (
    _V6_SWAP_PAIRS
    + ((17, 18), (19, 20), (21, 22), (24, 25), (26, 27))
)


def _compute_best_chamber_vec(
    r_lo: np.ndarray,
    r_hi: np.ndarray,
    reach: np.ndarray,
    ex_lo: np.ndarray,
    ex_hi: np.ndarray,
    ex_cnt: np.ndarray,
    head: np.ndarray,
    t_lo: np.ndarray,
    t_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    best_r = reach.copy()
    best_p = _parity_max_steps_vec(r_lo, r_hi, reach, head)
    split = np.zeros(len(reach), dtype=np.bool_)
    has_tail = ((r_lo & t_lo) | (r_hi & t_hi)) != ZERO_U64

    zero_m = (reach <= 0) | (ex_cnt <= 0)
    if np.any(zero_m):
        best_r[zero_m] = 0
        best_p[zero_m] = 0
        has_tail[zero_m] = False

    cand = np.flatnonzero((reach > 0) & (ex_cnt >= 2))
    if len(cand) == 0:
        return best_r, best_p, split, has_tail

    rem_lo = ex_lo[cand].copy()
    rem_hi = ex_hi[cand].copy()
    e_lo = ex_lo[cand]
    e_hi = ex_hi[cand]
    cr_lo = r_lo[cand]
    cr_hi = r_hi[cand]
    ch = head[cand]
    ct_lo = t_lo[cand]
    ct_hi = t_hi[cand]

    c_best_r = np.zeros(len(cand), dtype=np.int32)
    c_best_p = np.zeros(len(cand), dtype=np.int32)
    c_best_t = np.zeros(len(cand), dtype=np.bool_)
    c_split = np.zeros(len(cand), dtype=np.bool_)

    active_local = np.ones(len(cand), dtype=np.bool_)
    first = True
    while np.any(active_local):
        idx = np.flatnonzero(active_local)
        rl = rem_lo[idx]
        rh = rem_hi[idx]
        has_lo = rl != ZERO_U64
        s_lo = np.where(has_lo, rl & ((~rl) + ONE_U64), ZERO_U64)
        s_hi = np.where(has_lo, ZERO_U64, rh & ((~rh) + ONE_U64))

        comp_lo = s_lo.copy()
        comp_hi = s_hi.copy()
        f_lo = s_lo.copy()
        f_hi = s_hi.copy()
        rr_lo = cr_lo[idx]
        rr_hi = cr_hi[idx]
        ee_lo = e_lo[idx]
        ee_hi = e_hi[idx]

        sub_active = np.ones(len(idx), dtype=np.bool_)
        connected_first = np.zeros(len(idx), dtype=np.bool_)

        while np.any(sub_active):
            si = np.flatnonzero(sub_active)
            exf_lo, exf_hi = bb_expand_vec(f_lo[si], f_hi[si])
            nf_lo = exf_lo & rr_lo[si] & ~comp_lo[si]
            nf_hi = exf_hi & rr_hi[si] & ~comp_hi[si]
            comp_lo[si] |= nf_lo
            comp_hi[si] |= nf_hi
            f_lo[si] = nf_lo
            f_hi[si] = nf_hi

            if first:
                all_hit = ((comp_lo[si] & ee_lo[si]) == ee_lo[si]) & (
                    (comp_hi[si] & ee_hi[si]) == ee_hi[si]
                )
                if np.any(all_hit):
                    connected_first[si[all_hit]] = True
                    sub_active[si[all_hit]] = False
            still_f = ((nf_lo | nf_hi) != ZERO_U64) & sub_active[si]
            sub_active[si] = still_f

        if first:
            not_conn = ~connected_first
            idx_split = idx[not_conn]
            if len(idx_split) > 0:
                c_split[idx_split] = True
                cl = comp_lo[not_conn]
                ch_hi = comp_hi[not_conn]
                cc = bb_popcount_vec(cl, ch_hi)
                cp = _parity_max_steps_vec(cl, ch_hi, cc, ch[idx_split])
                ct = ((cl & ct_lo[idx_split]) | (ch_hi & ct_hi[idx_split])) != ZERO_U64
                c_best_r[idx_split] = cc
                c_best_p[idx_split] = cp
                c_best_t[idx_split] = ct
                rem_lo[idx_split] &= ~cl
                rem_hi[idx_split] &= ~ch_hi
                active_local[idx_split] = (rem_lo[idx_split] | rem_hi[idx_split]) != ZERO_U64
            active_local[idx[connected_first]] = False
            first = False
        else:
            cc = bb_popcount_vec(comp_lo, comp_hi)
            cp = _parity_max_steps_vec(comp_lo, comp_hi, cc, ch[idx])
            ct = ((comp_lo & ct_lo[idx]) | (comp_hi & ct_hi[idx])) != ZERO_U64
            better = cc > c_best_r[idx]
            tied_tail = (cc == c_best_r[idx]) & ct
            c_best_t[idx] = np.where(better, ct, c_best_t[idx] | tied_tail)
            c_best_r[idx] = np.where(better, cc, c_best_r[idx])
            c_best_p[idx] = np.maximum(c_best_p[idx], cp)
            rem_lo[idx] &= ~comp_lo
            rem_hi[idx] &= ~comp_hi
            active_local[idx] = (rem_lo[idx] | rem_hi[idx]) != ZERO_U64

    sp_m = c_split
    if np.any(sp_m):
        sp_glob = cand[sp_m]
        split[sp_glob] = True
        best_r[sp_glob] = c_best_r[sp_m]
        best_p[sp_glob] = c_best_p[sp_m]
        has_tail[sp_glob] = c_best_t[sp_m]

    return best_r, best_p, split, has_tail


def compute_topo_v7_vec(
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
    food_cnt = bb_popcount_vec(food_lo, food_hi)

    vac_lo = vacate[:, :64]
    vac_hi = vacate[:, 64:]
    v1_lo, v1_hi = _pack_bool_lo_hi(vac_lo == 1, vac_hi == 1)
    tp_lo = (pass_lo | (v1_lo & occ_lo)) & ~(uh_lo | th_lo)
    tp_hi = (pass_hi | (v1_hi & occ_hi)) & ~(uh_hi | th_hi)

    uf_lo, uf_hi = bb_expand_vec(uh_lo, uh_hi)
    uf_lo &= tp_lo
    uf_hi &= tp_hi
    tf_lo, tf_hi = bb_expand_vec(th_lo, th_hi)
    tf_lo &= tp_lo
    tf_hi &= tp_hi
    u_ex_lo, u_ex_hi = uf_lo.copy(), uf_hi.copy()
    t_ex_lo, t_ex_hi = tf_lo.copy(), tf_hi.copy()

    us_exits = bb_popcount_vec(uf_lo, uf_hi)
    them_exits = bb_popcount_vec(tf_lo, tf_hi)

    ur_lo, ur_hi = uf_lo.copy(), uf_hi.copy()
    tr_lo, tr_hi = tf_lo.copy(), tf_hi.copy()
    cl_lo = np.zeros(n, dtype=np.uint64)
    cl_hi = np.zeros(n, dtype=np.uint64)
    uv_lo = np.zeros(n, dtype=np.uint64)
    uv_hi = np.zeros(n, dtype=np.uint64)
    tv_lo = np.zeros(n, dtype=np.uint64)
    tv_hi = np.zeros(n, dtype=np.uint64)

    us_food_bfs = np.zeros(n, dtype=np.int32)
    them_food_bfs = np.zeros(n, dtype=np.int32)
    us_tail_bfs = np.zeros(n, dtype=np.int32)
    them_tail_bfs = np.zeros(n, dtype=np.int32)
    us_opp_tail_bfs = np.zeros(n, dtype=np.int32)
    them_opp_tail_bfs = np.zeros(n, dtype=np.int32)
    step = 1

    active = ((uf_lo | uf_hi) | (tf_lo | tf_hi)) != ZERO_U64
    while np.any(active):
        idx = np.flatnonzero(active)
        uf_a_lo, uf_a_hi = uf_lo[idx], uf_hi[idx]
        tf_a_lo, tf_a_hi = tf_lo[idx], tf_hi[idx]
        f_lo, f_hi = food_lo[idx], food_hi[idx]
        ut_a_lo, ut_a_hi = ut_lo[idx], ut_hi[idx]
        tt_a_lo, tt_a_hi = tt_lo[idx], tt_hi[idx]

        ufh = (us_food_bfs[idx] == 0) & (((uf_a_lo & f_lo) | (uf_a_hi & f_hi)) != ZERO_U64)
        tfh = (them_food_bfs[idx] == 0) & (((tf_a_lo & f_lo) | (tf_a_hi & f_hi)) != ZERO_U64)
        uth = (us_tail_bfs[idx] == 0) & (((uf_a_lo & ut_a_lo) | (uf_a_hi & ut_a_hi)) != ZERO_U64)
        tth = (them_tail_bfs[idx] == 0) & (((tf_a_lo & tt_a_lo) | (tf_a_hi & tt_a_hi)) != ZERO_U64)
        uoh = (us_opp_tail_bfs[idx] == 0) & (((uf_a_lo & tt_a_lo) | (uf_a_hi & tt_a_hi)) != ZERO_U64)
        toh = (them_opp_tail_bfs[idx] == 0) & (((tf_a_lo & ut_a_lo) | (tf_a_hi & ut_a_hi)) != ZERO_U64)
        if np.any(ufh):
            us_food_bfs[idx[ufh]] = step
        if np.any(tfh):
            them_food_bfs[idx[tfh]] = step
        if np.any(uth):
            us_tail_bfs[idx[uth]] = step
        if np.any(tth):
            them_tail_bfs[idx[tth]] = step
        if np.any(uoh):
            us_opp_tail_bfs[idx[uoh]] = step
        if np.any(toh):
            them_opp_tail_bfs[idx[toh]] = step

        cl_a_lo, cl_a_hi = cl_lo[idx], cl_hi[idx]
        uv_lo[idx] |= uf_a_lo & ~tf_a_lo & ~cl_a_lo
        uv_hi[idx] |= uf_a_hi & ~tf_a_hi & ~cl_a_hi
        tv_lo[idx] |= tf_a_lo & ~uf_a_lo & ~cl_a_lo
        tv_hi[idx] |= tf_a_hi & ~uf_a_hi & ~cl_a_hi
        cl_lo[idx] = cl_a_lo | uf_a_lo | tf_a_lo
        cl_hi[idx] = cl_a_hi | uf_a_hi | tf_a_hi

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
        nur_lo, nur_hi = ur_lo[idx], ur_hi[idx]
        ntr_lo, ntr_hi = tr_lo[idx], tr_hi[idx]
        nuf_lo = ue_lo & p_a_lo & ~nur_lo
        nuf_hi = ue_hi & p_a_hi & ~nur_hi
        ntf_lo = te_lo & p_a_lo & ~ntr_lo
        ntf_hi = te_hi & p_a_hi & ~ntr_hi

        uf_lo[idx], uf_hi[idx] = nuf_lo, nuf_hi
        tf_lo[idx], tf_hi[idx] = ntf_lo, ntf_hi
        ur_lo[idx] = nur_lo | nuf_lo
        ur_hi[idx] = nur_hi | nuf_hi
        tr_lo[idx] = ntr_lo | ntf_lo
        tr_hi[idx] = ntr_hi | ntf_hi
        active[idx] = ((nuf_lo | nuf_hi) | (ntf_lo | ntf_hi)) != ZERO_U64

    us_tv_reach = bb_popcount_vec(ur_lo, ur_hi)
    them_tv_reach = bb_popcount_vec(tr_lo, tr_hi)
    us_tv_vor = bb_popcount_vec(uv_lo, uv_hi)
    them_tv_vor = bb_popcount_vec(tv_lo, tv_hi)
    us_max_steps = _parity_max_steps_vec(ur_lo, ur_hi, us_tv_reach, u_head)
    them_max_steps = _parity_max_steps_vec(tr_lo, tr_hi, them_tv_reach, t_head)
    us_vor_food = bb_popcount_vec(uv_lo & food_lo, uv_hi & food_hi)
    them_vor_food = bb_popcount_vec(tv_lo & food_lo, tv_hi & food_hi)
    tv_separated = ((ur_lo & tr_lo) | (ur_hi & tr_hi)) == ZERO_U64

    us_vor_max_steps = _parity_max_steps_vec(uv_lo, uv_hi, us_tv_vor, u_head)
    them_vor_max_steps = _parity_max_steps_vec(tv_lo, tv_hi, them_tv_vor, t_head)
    us_bc, us_bc_par, us_split, us_ch_tail = _compute_best_chamber_vec(
        ur_lo, ur_hi, us_tv_reach, u_ex_lo, u_ex_hi, us_exits, u_head, ut_lo, ut_hi
    )
    them_bc, them_bc_par, them_split, them_ch_tail = _compute_best_chamber_vec(
        tr_lo, tr_hi, them_tv_reach, t_ex_lo, t_ex_hi, them_exits, t_head, tt_lo, tt_hi
    )

    return (
        us_tv_reach, them_tv_reach, us_tv_vor, them_tv_vor,
        us_exits, them_exits, us_max_steps, them_max_steps,
        us_food_bfs, them_food_bfs, us_vor_food, them_vor_food,
        food_cnt, us_tail_bfs, them_tail_bfs,
        us_opp_tail_bfs, them_opp_tail_bfs,
        us_bc, them_bc, us_bc_par, them_bc_par,
        us_vor_max_steps, them_vor_max_steps,
        tv_separated, us_split, them_split, us_ch_tail, them_ch_tail,
    )


def compute_topo_v7_chunked(recs: np.ndarray, chunk_size: int = 32768) -> tuple[np.ndarray, ...]:
    n = len(recs)
    cols = [np.empty(n, dtype=np.int16) for _ in range(_V7_INT_COUNT)] + [
        np.empty(n, dtype=np.bool_) for _ in range(_V7_BOOL_COUNT)
    ]
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sl = recs[s:e]
        res = compute_topo_v7_vec(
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
        for k in range(_V7_TOTAL):
            cols[k][s:e] = res[k]
    return tuple(cols)


def _v6_topo_slice(topo: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    return topo[:_V6_INT_COUNT] + (topo[23],)


def _swap_topo_v7(topo: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    t = list(topo)
    for a, b in _V7_SWAP_PAIRS:
        t[a], t[b] = t[b], t[a]
    return tuple(t)


def _v7_buckets_np(w_len: np.ndarray, b_len: np.ndarray, tv_sep: np.ndarray) -> np.ndarray:
    tot = w_len + b_len
    len_bin = np.clip((tot - 6) // 8, 0, NUM_BUCKETS - 1).astype(np.int64)
    sep_bin = np.where(tot >= 46, 9, 8).astype(np.int64)
    return np.where(tv_sep, sep_bin, len_bin)


def _fill_margin_np(x: np.ndarray, m: np.ndarray, base: int) -> None:
    x[m < -8, base + 0] = 1.0
    x[m < -3, base + 1] = 1.0
    x[m < 0, base + 2] = 1.0
    x[m >= 0, base + 3] = 1.0
    x[m >= 6, base + 4] = 1.0


def _fill_starve_np(x: np.ndarray, hp: np.ndarray, food_bfs: np.ndarray, base: int) -> None:
    no_f = food_bfs <= 0
    pos_f = ~no_f
    gap = hp - food_bfs
    x[no_f, base + 0] = 1.0
    x[no_f | (pos_f & (gap < 0)), base + 1] = 1.0
    x[pos_f & (gap <= 2), base + 2] = 1.0
    x[pos_f & (gap <= 5), base + 3] = 1.0


def build_v7_view(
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
    x = np.zeros((n, V7_NUM_FEATURES), dtype=np.float32)
    x[:, :V6_NUM_FEATURES] = build_v6_view(
        u_head, u_body, t_head, t_body, food, u_hp, t_hp, u_len, t_len, u_stuck, t_stuck, _v6_topo_slice(topo)
    )
    us_food_bfs, them_food_bfs = topo[8], topo[9]
    us_bc, them_bc = topo[17], topo[18]
    us_bc_par, them_bc_par = topo[19], topo[20]
    us_vor_par, them_vor_par = topo[21], topo[22]
    us_split, them_split = topo[24], topo[25]
    us_ch_tail, them_ch_tail = topo[26], topo[27]

    x[us_split, V7_US_SPLIT] = 1.0
    x[them_split, V7_THEM_SPLIT] = 1.0
    _fill_margin_np(x, us_bc - u_len, V7_US_CHAMBER_MARGIN)
    _fill_margin_np(x, them_bc - t_len, V7_THEM_CHAMBER_MARGIN)
    _fill_margin_np(x, us_bc_par - u_len, V7_US_CHAMBER_PAR_MARGIN)
    _fill_margin_np(x, them_bc_par - t_len, V7_THEM_CHAMBER_PAR_MARGIN)

    cdiff = us_bc - them_bc
    for i, th in enumerate((-32, -16, -8, -4, -1)):
        x[cdiff <= th, V7_CHAMBER_DIFF + i] = 1.0
    x[cdiff == 0, V7_CHAMBER_DIFF + 5] = 1.0
    for i, th in enumerate((1, 4, 8, 16, 32)):
        x[cdiff >= th, V7_CHAMBER_DIFF + 6 + i] = 1.0

    _fill_margin_np(x, us_vor_par - u_len, V7_US_VOR_PAR_MARGIN)
    _fill_margin_np(x, them_vor_par - t_len, V7_THEM_VOR_PAR_MARGIN)
    _fill_starve_np(x, u_hp, us_food_bfs, V7_US_STARVE)
    _fill_starve_np(x, t_hp, them_food_bfs, V7_THEM_STARVE)
    x[us_ch_tail, V7_US_CHAMBER_TAIL] = 1.0
    x[them_ch_tail, V7_THEM_CHAMBER_TAIL] = 1.0
    return x


def encode_batch_v7_np(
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
        t = [arr.astype(np.int32) if i < _V7_INT_COUNT else arr for i, arr in enumerate(pre_topo)]
        if swap_mask is not None and np.any(swap_mask):
            s = swap_mask
            for a, b in _V7_SWAP_PAIRS:
                t[a], t[b] = np.where(s, t[b], t[a]), np.where(s, t[a], t[b])
        topo_w = tuple(t)
    elif sym_ids is None and (swap_mask is None or not np.any(swap_mask)):
        topo_w = compute_topo_v7_vec(
            w_head,
            np.ascontiguousarray(recs["white_body_lo"], dtype="<u8"),
            np.ascontiguousarray(recs["white_body_hi"], dtype="<u8"),
            b_head,
            np.ascontiguousarray(recs["black_body_lo"], dtype="<u8"),
            np.ascontiguousarray(recs["black_body_hi"], dtype="<u8"),
            np.ascontiguousarray(recs["food_lo"], dtype="<u8"),
            np.ascontiguousarray(recs["food_hi"], dtype="<u8"),
            w_tail,
            b_tail,
            np.ascontiguousarray(vac, dtype=np.uint8),
        )
    else:
        wb_lo, wb_hi = pack_bb_u64(w_body)
        bb_lo, bb_hi = pack_bb_u64(b_body)
        fd_lo, fd_hi = pack_bb_u64(food)
        topo_w = compute_topo_v7_vec(
            w_head, wb_lo, wb_hi, b_head, bb_lo, bb_hi, fd_lo, fd_hi,
            w_tail, b_tail, np.ascontiguousarray(vac, dtype=np.uint8),
        )

    topo_b = _swap_topo_v7(topo_w)
    x_w = build_v7_view(w_head, w_body, b_head, b_body, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck, topo_w)
    x_b = build_v7_view(b_head, b_body, w_head, w_body, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck, topo_b)
    buckets = _v7_buckets_np(w_len, b_len, topo_w[23])
    return x_w, x_b, buckets, outcome, score


def quantize_v7_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-FT_QMAX, FT_QMAX).astype("<i2")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    psqt_max = int(PSQT_CLAMP * QA * QB)
    psqt_w = np.rint(sd["psqt.weight"].T * (QA * QB)).clip(-psqt_max, psqt_max).astype("<i4")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b, "psqt_weight": psqt_w}
    for k in range(V7_NUM_BUCKETS):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(V4_L3_IN) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn7(path: Path, q: dict[str, np.ndarray], ft_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V7_MAGIC,
        NNUE_V7_VERSION,
        V7_NUM_FEATURES,
        ft_size,
        L1_SIZE,
        L2_SIZE,
        V7_NUM_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
    )
    with path.open("wb") as f:
        f.write(header)
        f.write(q["ft_weight"].tobytes())
        f.write(q["ft_bias"].tobytes())
        f.write(q["psqt_weight"].tobytes())
        for k in range(V7_NUM_BUCKETS):
            f.write(q[f"l1_w_{k}"].tobytes())
            f.write(q[f"l1_b_{k}"].tobytes())
            f.write(q[f"l2_w_{k}"].tobytes())
            f.write(q[f"l2_b_{k}"].tobytes())
            f.write(q[f"l3_w_{k}"].tobytes())
            f.write(q[f"l3_b_{k}"].tobytes())


def eval_v7_quantized_np(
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
    for k in range(V7_NUM_BUCKETS):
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


def make_v7_gpu_dataset(recs: np.ndarray, topo: tuple[np.ndarray, ...], device, torch):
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

    vram_mb = n * (6 * 8 + 7 + 1 + 2 + _V7_INT_COUNT * 2 + _V7_BOOL_COUNT) / (1024 * 1024)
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


class V7GpuEncoder:
    """Pure-GPU batch feature builder matching encode_batch_v7_np() bit-for-bit."""

    def __init__(self, device, torch) -> None:
        self.device = device
        self.torch = torch
        self.v6 = V6GpuEncoder(device, torch)

    def _fill_margin(self, ex, m, off: int, dtype) -> None:
        ex[:, off + 0] = (m < -8).to(dtype)
        ex[:, off + 1] = (m < -3).to(dtype)
        ex[:, off + 2] = (m < 0).to(dtype)
        ex[:, off + 3] = (m >= 0).to(dtype)
        ex[:, off + 4] = (m >= 6).to(dtype)

    def _fill_starve(self, ex, hp, food_bfs, off: int, dtype) -> None:
        no_f = food_bfs <= 0
        pos_f = ~no_f
        gap = hp - food_bfs
        ex[:, off + 0] = no_f.to(dtype)
        ex[:, off + 1] = (no_f | (pos_f & (gap < 0))).to(dtype)
        ex[:, off + 2] = (pos_f & (gap <= 2)).to(dtype)
        ex[:, off + 3] = (pos_f & (gap <= 5)).to(dtype)

    def _build_view(self, u_head, u_body, t_head, t_body, food, u_hp, t_hp, u_len, t_len, u_stuck, t_stuck, topo, dtype):
        t = self.torch
        x6 = self.v6._build_view(
            u_head, u_body, t_head, t_body, food, u_hp, t_hp, u_len, t_len, u_stuck, t_stuck, _v6_topo_slice(topo), dtype
        )
        ex = t.zeros((u_head.shape[0], V7_NUM_FEATURES - V6_NUM_FEATURES), dtype=dtype, device=self.device)
        us_food_bfs, them_food_bfs = topo[8], topo[9]
        us_bc, them_bc = topo[17], topo[18]
        us_bc_par, them_bc_par = topo[19], topo[20]
        us_vor_par, them_vor_par = topo[21], topo[22]
        us_split, them_split = topo[24], topo[25]
        us_ch_tail, them_ch_tail = topo[26], topo[27]

        b = V6_NUM_FEATURES
        ex[:, V7_US_SPLIT - b] = us_split.to(dtype)
        ex[:, V7_THEM_SPLIT - b] = them_split.to(dtype)
        self._fill_margin(ex, us_bc - u_len, V7_US_CHAMBER_MARGIN - b, dtype)
        self._fill_margin(ex, them_bc - t_len, V7_THEM_CHAMBER_MARGIN - b, dtype)
        self._fill_margin(ex, us_bc_par - u_len, V7_US_CHAMBER_PAR_MARGIN - b, dtype)
        self._fill_margin(ex, them_bc_par - t_len, V7_THEM_CHAMBER_PAR_MARGIN - b, dtype)

        cdiff = us_bc - them_bc
        co = V7_CHAMBER_DIFF - b
        ex[:, co : co + 5] = (cdiff[:, None] <= self.v6.rdiff_neg[None, :]).to(dtype)
        ex[:, co + 5] = (cdiff == 0).to(dtype)
        ex[:, co + 6 : co + 11] = (cdiff[:, None] >= self.v6.rdiff_pos[None, :]).to(dtype)

        self._fill_margin(ex, us_vor_par - u_len, V7_US_VOR_PAR_MARGIN - b, dtype)
        self._fill_margin(ex, them_vor_par - t_len, V7_THEM_VOR_PAR_MARGIN - b, dtype)
        self._fill_starve(ex, u_hp, us_food_bfs, V7_US_STARVE - b, dtype)
        self._fill_starve(ex, t_hp, them_food_bfs, V7_THEM_STARVE - b, dtype)
        ex[:, V7_US_CHAMBER_TAIL - b] = us_ch_tail.to(dtype)
        ex[:, V7_THEM_CHAMBER_TAIL - b] = them_ch_tail.to(dtype)
        return t.cat([x6, ex], dim=1)

    def encode_batch(self, ds: dict, idx, syms=None, swaps=None, dtype=None):
        t = self.torch
        if dtype is None:
            dtype = t.float32
        w_body = self.v6._unpack_bb(ds["wb_lo"][idx], ds["wb_hi"][idx])
        b_body = self.v6._unpack_bb(ds["bb_lo"][idx], ds["bb_hi"][idx])
        food = self.v6._unpack_bb(ds["fd_lo"][idx], ds["fd_hi"][idx])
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
            inv_p = self.v6.inv_perms[syms]
            fwd_p = self.v6.perms[syms]
            w_body = w_body.gather(1, inv_p)
            b_body = b_body.gather(1, inv_p)
            food = food.gather(1, inv_p)
            w_valid = w_head < SQUARE_NB
            b_valid = b_head < SQUARE_NB
            w_head = t.where(w_valid, fwd_p.gather(1, w_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), w_head)
            b_head = t.where(b_valid, fwd_p.gather(1, b_head.clamp(0, SQUARE_NB - 1)[:, None]).squeeze(1), b_head)

        tp = [arr[idx].to(t.int64) if i < _V7_INT_COUNT else arr[idx] for i, arr in enumerate(ds["topo"])]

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
            for a, b in _V7_SWAP_PAIRS:
                tp[a], tp[b] = t.where(s, tp[b], tp[a]), t.where(s, tp[a], tp[b])

        topo_w = tuple(tp)
        topo_b = _swap_topo_v7(topo_w)
        x_w = self._build_view(w_head, w_body, b_head, b_body, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck, topo_w, dtype)
        x_b = self._build_view(b_head, b_body, w_head, w_body, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck, topo_b, dtype)
        tot = w_len + b_len
        len_bin = ((tot - 6) // 8).clamp(0, NUM_BUCKETS - 1)
        sep_bin = t.where(tot >= 46, t.full_like(len_bin, 9), t.full_like(len_bin, 8))
        buckets = t.where(topo_w[23], sep_bin, len_bin)
        return x_w, x_b, buckets, outcome, score


def verify_c_parity_v7(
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
    x_w, x_b, buckets, _, _ = encode_batch_v7_np(sub)
    py_scores = eval_v7_quantized_np(q, x_w, x_b, buckets, ft_size)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SNN7-{ft_size} parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"SNN7-{ft_size} C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v7 (FT=256/384, 10 buckets) and export SNN7.")
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="TRV2 (192-byte) selfplay files")
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--ft-size", type=int, default=384, choices=[256, 384])
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v7.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v7.pt"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--lambda-eval", type=float, default=0.55)
    ap.add_argument("--bucket-power", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topo-cache", type=Path, default=None, help="Optional .npz cache for train/val v7 topo")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ft_size = args.ft_size
    pair_out = ft_size // 2
    l1_in = pair_out * 2

    class SnakeNNUEv7(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V7_NUM_FEATURES, ft_size)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.psqt = nn.Linear(V7_NUM_FEATURES, V7_NUM_BUCKETS, bias=False)
            nn.init.zeros_(self.psqt.weight)
            self.l1 = nn.ModuleList([nn.Linear(l1_in, L1_SIZE) for _ in range(V7_NUM_BUCKETS)])
            self.l2 = nn.ModuleList([nn.Linear(V4_L2_IN, L2_SIZE) for _ in range(V7_NUM_BUCKETS)])
            self.l3 = nn.ModuleList([nn.Linear(V4_L3_IN, 1) for _ in range(V7_NUM_BUCKETS)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            a0 = torch.cat([aw[:, :pair_out] * aw[:, pair_out:], ab[:, :pair_out] * ab[:, pair_out:]], dim=1)

            psqt_w = self.psqt(x_w)
            psqt_b = self.psqt(x_b)
            rows = torch.arange(x_w.shape[0], device=x_w.device)
            psqt_diff = (psqt_w[rows, buckets] - psqt_b[rows, buckets]) * 0.5

            out = torch.empty((x_w.shape[0],), dtype=a0.dtype, device=a0.device)
            for k in range(V7_NUM_BUCKETS):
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
            for k in range(V7_NUM_BUCKETS):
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

    print(
        f"SNN7-{ft_size} device={device} amp={'bf16' if use_bf16 else 'fp32'} total={len(recs)} "
        f"train={len(train_recs)} val={len(val_recs)} games={len(game_ids)} "
        f"file_lambdas={d_lambdas} bucket_power={args.bucket_power} data_weights={d_weights}"
    )

    tp0 = time.monotonic()
    cache_key = "|".join(f"{p}:{p.stat().st_size}" for p in args.data) + f"|{args.seed}|{args.val_frac}"
    loaded_cache = False
    if args.topo_cache is not None and args.topo_cache.is_file():
        z = np.load(args.topo_cache, allow_pickle=False)
        if str(z["cache_key"]) == cache_key:
            train_topo = tuple(z[f"tr_{i}"] for i in range(_V7_TOTAL))
            val_topo = tuple(z[f"va_{i}"] for i in range(_V7_TOTAL))
            loaded_cache = True
            print(f"  loaded cached v7 topology from {args.topo_cache} in {time.monotonic() - tp0:.1f}s")
    if not loaded_cache:
        train_topo = compute_topo_v7_chunked(train_recs)
        val_topo = compute_topo_v7_chunked(val_recs)
        print(f"  precomputed D4-invariant v7 topology in {time.monotonic() - tp0:.1f}s")
        if args.topo_cache is not None:
            args.topo_cache.parent.mkdir(parents=True, exist_ok=True)
            payload = {"cache_key": np.array(cache_key)}
            for i in range(_V7_TOTAL):
                payload[f"tr_{i}"] = train_topo[i]
                payload[f"va_{i}"] = val_topo[i]
            np.savez(args.topo_cache, **payload)
            print(f"  saved v7 topology cache to {args.topo_cache}")
    print(
        f"  train split-head rate: us={100.0 * float(np.mean(train_topo[24])):.2f}% "
        f"them={100.0 * float(np.mean(train_topo[25])):.2f}% "
        f"tv_sep={100.0 * float(np.mean(train_topo[23])):.2f}%"
    )

    train_bk = _v7_buckets_np(
        train_recs["white_len"].astype(np.int64),
        train_recs["black_len"].astype(np.int64),
        train_topo[23],
    )
    bk_counts = np.bincount(train_bk, minlength=V7_NUM_BUCKETS)
    sample_w = train_fw.copy()
    if args.bucket_power > 0.0:
        w_bk = np.where(bk_counts > 0, bk_counts.astype(np.float64) ** (-args.bucket_power), 0.0)
        sample_w *= w_bk[train_bk]
    use_weighted = (args.bucket_power > 0.0) or (not np.all(train_fw == train_fw[0]))
    sample_probs = sample_w / sample_w.sum() if use_weighted else None
    print("  train 10-bucket counts (conn 0..7, sep<46, sep>=46):", bk_counts.tolist())

    use_gpu_enc = device.type == "cuda"
    train_gpu = val_gpu = gpu_enc = sample_cdf = train_lam_t = val_lam_t = None
    if use_gpu_enc:
        tg0 = time.monotonic()
        train_gpu = make_v7_gpu_dataset(train_recs, train_topo, device, torch)
        val_gpu = make_v7_gpu_dataset(val_recs, val_topo, device, torch)
        train_lam_t = torch.from_numpy(train_lam).to(device)
        val_lam_t = torch.from_numpy(val_lam).to(device)
        gpu_enc = V7GpuEncoder(device, torch)
        if sample_probs is not None:
            sample_cdf = torch.cumsum(torch.from_numpy(sample_probs).to(device), dim=0)
            sample_cdf[-1] = 1.0
        print(
            f"  uploaded packed dataset to VRAM ({train_gpu['vram_mb'] + val_gpu['vram_mb']:.1f} MiB) "
            f"in {time.monotonic() - tg0:.2f}s"
        )

    model = SnakeNNUEv7().to(device)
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
            order = rng.choice(n_train, size=n_train, replace=True, p=sample_probs) if sample_probs is not None else rng.permutation(n_train)
            loss_sum = 0.0
            seen = 0
            for start in range(0, len(order), args.batch_size):
                idx = order[start : start + args.batch_size]
                batch = train_recs[idx]
                pre_t = tuple(arr[idx] for arr in train_topo)
                syms = rng.integers(0, 8, size=len(batch))
                swaps = rng.random(len(batch)) < 0.5
                x_w, x_b, buckets, outcome, score = encode_batch_v7_np(batch, syms, swaps, pre_topo=pre_t)

                xw_t = torch.from_numpy(x_w).to(device)
                xb_t = torch.from_numpy(x_b).to(device)
                bk_t = torch.from_numpy(buckets).to(device)
                wdl_t = (torch.from_numpy(outcome).to(device) + 1.0) * 0.5
                eval_p_t = torch.sigmoid(torch.from_numpy(score).to(device) / float(EVAL_SCALE))
                lam_t = torch.from_numpy(train_lam[idx]).to(device)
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
                    vx_w, vx_b, vbk, vout, vscore = encode_batch_v7_np(vb, pre_topo=v_pre_t)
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
            "arch": f"SNN7-{ft_size}",
            "ft_size": ft_size,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v7_state_dict(sd_np)
    write_snn7(args.out_bin, q, ft_size)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE)
    verify_c_parity_v7(args.nnue_check, args.out_bin, first_data, q, first_recs, ft_size, min(512, len(first_recs)))


if __name__ == "__main__":
    main()
