#!/usr/bin/env python3
"""Shared TRV2 (192B) and BSLD seed (296B) dtypes and strict validation helpers."""

from __future__ import annotations

import numpy as np

SQUARE_NB = 121
MAX_SIZE = 128
MAX_HEALTH = 100
HI_VALID_MASK = np.uint64((1 << (SQUARE_NB - 64)) - 1)  # 57 valid bits (sq 64..120)

RECORD_V2_SIZE = 192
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
    ],
    align=False,
)
assert RECORD_V2_DTYPE.itemsize == RECORD_V2_SIZE

SEED_SIZE = 296
SEED_FLAG_ONLINE = 1 << 0
SEED_FLAG_LOSS = 1 << 1
SEED_DTYPE = np.dtype(
    [
        ("food_lo", "<u8"),
        ("food_hi", "<u8"),
        ("game_id", "<u4"),
        ("turn", "<u2"),
        ("w_len", "u1"),
        ("b_len", "u1"),
        ("w_body_n", "u1"),
        ("b_body_n", "u1"),
        ("w_health", "i1"),
        ("b_health", "i1"),
        ("w_dir", "u1"),
        ("b_dir", "u1"),
        ("w_grow", "u1"),
        ("b_grow", "u1"),
        ("outcome", "i1"),
        ("flags", "u1"),
        ("pad", "u1", (6,)),
        ("w_body", "u1", (MAX_SIZE,)),
        ("b_body", "u1", (MAX_SIZE,)),
    ],
    align=False,
)
assert SEED_DTYPE.itemsize == SEED_SIZE


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(arr).view(np.uint8).reshape(len(arr), 8)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    return lut[b].sum(axis=1)


def validate_trv2_bytes(raw: bytes) -> tuple[bool, str, np.ndarray | None]:
    if len(raw) == 0:
        return False, "empty TRV2 shard", None
    if len(raw) % RECORD_V2_SIZE != 0:
        return False, f"byte size {len(raw)} not divisible by {RECORD_V2_SIZE}", None

    recs = np.frombuffer(raw, dtype=RECORD_V2_DTYPE)
    if np.any((recs["white_body_hi"] & ~HI_VALID_MASK) != 0):
        return False, "white_body_hi has bits above square 120", None
    if np.any((recs["black_body_hi"] & ~HI_VALID_MASK) != 0):
        return False, "black_body_hi has bits above square 120", None
    if np.any((recs["food_hi"] & ~HI_VALID_MASK) != 0):
        return False, "food_hi has bits above square 120", None
    if np.any(recs["white_head"] >= SQUARE_NB) or np.any(recs["black_head"] >= SQUARE_NB):
        return False, "head square out of range", None
    if np.any(recs["white_head"] == recs["black_head"]):
        return False, "simultaneous head-to-head terminal state recorded", None
    if np.any(recs["white_tail"] > SQUARE_NB) or np.any(recs["black_tail"] > SQUARE_NB):
        return False, "tail square out of range", None
    if np.any(recs["white_health"] < 1) or np.any(recs["white_health"] > MAX_HEALTH):
        return False, "white_health out of [1,100]", None
    if np.any(recs["black_health"] < 1) or np.any(recs["black_health"] > MAX_HEALTH):
        return False, "black_health out of [1,100]", None
    if np.any(recs["white_len"] < 1) or np.any(recs["white_len"] > SQUARE_NB):
        return False, "white_len out of [1,121]", None
    if np.any(recs["black_len"] < 1) or np.any(recs["black_len"] > SQUARE_NB):
        return False, "black_len out of [1,121]", None
    if np.any((recs["outcome"] < -1) | (recs["outcome"] > 1)):
        return False, "outcome out of {-1,0,1}", None
    if np.any((recs["flags"] & ~np.uint8(3)) != 0):
        return False, "unknown flag bits set", None
    if np.any(recs["vacate"] > 127):
        return False, "vacate countdown > 127", None

    # Bodies must not overlap each other in non-terminal states.
    if np.any(((recs["white_body_lo"] & recs["black_body_lo"]) | (recs["white_body_hi"] & recs["black_body_hi"])) != 0):
        return False, "white and black body bitboards overlap", None

    w_pop = _popcount_u64(recs["white_body_lo"]) + _popcount_u64(recs["white_body_hi"])
    b_pop = _popcount_u64(recs["black_body_lo"]) + _popcount_u64(recs["black_body_hi"])
    if np.any(w_pop > recs["white_len"]) or np.any(b_pop > recs["black_len"]):
        return False, "body popcount exceeds recorded length", None

    return True, "ok", recs


def validate_seed_bytes(raw: bytes) -> tuple[bool, str, np.ndarray | None]:
    if len(raw) == 0:
        return False, "empty seed file", None
    if len(raw) % SEED_SIZE != 0:
        return False, f"byte size {len(raw)} not divisible by {SEED_SIZE}", None

    seeds = np.frombuffer(raw, dtype=SEED_DTYPE)
    if np.any((seeds["food_hi"] & ~HI_VALID_MASK) != 0):
        return False, "food_hi has bits above square 120", None
    if np.any((seeds["w_body_n"] < 1) | (seeds["w_body_n"] > MAX_SIZE)):
        return False, "w_body_n out of [1,128]", None
    if np.any((seeds["b_body_n"] < 1) | (seeds["b_body_n"] > MAX_SIZE)):
        return False, "b_body_n out of [1,128]", None
    if np.any((seeds["w_len"] < 1) | (seeds["w_len"] > SQUARE_NB)):
        return False, "w_len out of [1,121]", None
    if np.any((seeds["b_len"] < 1) | (seeds["b_len"] > SQUARE_NB)):
        return False, "b_len out of [1,121]", None
    if np.any((seeds["w_health"] < 1) | (seeds["w_health"] > MAX_HEALTH)):
        return False, "w_health out of [1,100]", None
    if np.any((seeds["b_health"] < 1) | (seeds["b_health"] > MAX_HEALTH)):
        return False, "b_health out of [1,100]", None
    if np.any(seeds["w_dir"] >= 4) or np.any(seeds["b_dir"] >= 4):
        return False, "dir out of [0,3]", None
    if np.any(seeds["w_grow"] > 127) or np.any(seeds["b_grow"] > 127):
        return False, "grow out of [0,127]", None
    if np.any((seeds["outcome"] < -1) | (seeds["outcome"] > 2)):
        return False, "outcome out of {-1,0,1,2}", None

    for i in range(len(seeds)):
        wn = int(seeds["w_body_n"][i])
        bn = int(seeds["b_body_n"][i])
        wb = seeds["w_body"][i, :wn]
        bb = seeds["b_body"][i, :bn]
        if np.any(wb >= SQUARE_NB) or np.any(bb >= SQUARE_NB):
            return False, f"seed {i} body square out of range", None
        wh = int(wb[0])
        bh = int(bb[0])
        if wh == bh:
            return False, f"seed {i} head-to-head collision", None
        # Allow stacked start segments equal to head only when contiguous from the tail.
        w_body_set = {int(x) for x in wb[1:] if int(x) != wh}
        b_body_set = {int(x) for x in bb[1:] if int(x) != bh}
        if wh in b_body_set or bh in w_body_set or (w_body_set & b_body_set):
            return False, f"seed {i} overlapping snake bodies", None

    return True, "ok", seeds
