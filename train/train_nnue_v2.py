#!/usr/bin/env python3
"""Train SNAKE_NNUE_v2 (egocentric 7x7 + relative vectors + pairwise FT) and export SNN2."""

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
    FEAT_LEN_CMP,
    FEAT_THEM_HEALTH,
    FEAT_THEM_LEN,
    FEAT_THEM_TAIL_STUCK,
    FEAT_US_HEALTH,
    FEAT_US_LEN,
    FEAT_US_TAIL_STUCK,
    FT_SIZE,
    L1_SIZE,
    L2_SIZE,
    LEN_BUCKETS,
    MAX_HEALTH,
    NUM_BUCKETS,
    NUM_FEATURES,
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

# Must match nnue.h SNN2 constants exactly.
NNUE_V2_MAGIC = 0x324E4E53  # "SNN2"
NNUE_V2_VERSION = 2
WIN_RADIUS = 3
WIN_SIDE = 7
WIN_CELLS = 49
V2_WIN_WALL = NUM_FEATURES
V2_WIN_US_BODY = V2_WIN_WALL + WIN_CELLS
V2_WIN_THEM_HEAD = V2_WIN_US_BODY + WIN_CELLS
V2_WIN_THEM_BODY = V2_WIN_THEM_HEAD + WIN_CELLS
V2_WIN_FOOD = V2_WIN_THEM_BODY + WIN_CELLS
V2_ENEMY_DX = V2_WIN_FOOD + WIN_CELLS
V2_ENEMY_DY = V2_ENEMY_DX + 21
V2_ENEMY_DIST = V2_ENEMY_DY + 21
V2_FOOD_DX = V2_ENEMY_DIST + 21
V2_FOOD_DY = V2_FOOD_DX + 21
V2_FOOD_DIST = V2_FOOD_DY + 21
V2_NUM_FEATURES = V2_FOOD_DIST + 22
assert V2_NUM_FEATURES == 1312

PAIR_OUT = FT_SIZE // 2
V2_L1_IN = PAIR_OUT * 2  # 256
FT_CLAMP = 0.65

OFF_DY, OFF_DX = np.meshgrid(
    np.arange(-WIN_RADIUS, WIN_RADIUS + 1, dtype=np.int64),
    np.arange(-WIN_RADIUS, WIN_RADIUS + 1, dtype=np.int64),
    indexing="ij",
)
OFF_DY = OFF_DY.reshape(WIN_CELLS)
OFF_DX = OFF_DX.reshape(WIN_CELLS)
SLOTS = np.arange(WIN_CELLS, dtype=np.int64)
SQ_X = np.arange(SQUARE_NB, dtype=np.int64) % 11
SQ_Y = np.arange(SQUARE_NB, dtype=np.int64) // 11


def build_v2_view(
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
) -> np.ndarray:
    n = len(u_head)
    x = np.zeros((n, V2_NUM_FEATURES), dtype=np.float32)
    rows = np.arange(n)

    u_valid = u_head < SQUARE_NB
    t_valid = t_head < SQUARE_NB
    x[rows[u_valid], PLANE_US_HEAD + u_head[u_valid]] = 1.0
    x[:, PLANE_US_BODY : PLANE_US_BODY + SQUARE_NB] = u_body
    x[rows[t_valid], PLANE_THEM_HEAD + t_head[t_valid]] = 1.0
    x[:, PLANE_THEM_BODY : PLANE_THEM_BODY + SQUARE_NB] = t_body
    x[:, PLANE_FOOD : PLANE_FOOD + SQUARE_NB] = food

    x[rows, FEAT_US_HEALTH + u_hp] = 1.0
    x[rows, FEAT_THEM_HEALTH + t_hp] = 1.0
    x[rows, FEAT_US_LEN + np.clip(u_len, 0, LEN_BUCKETS - 1)] = 1.0
    x[rows, FEAT_THEM_LEN + np.clip(t_len, 0, LEN_BUCKETS - 1)] = 1.0

    cmp_idx = np.where(u_len < t_len, 0, np.where(u_len > t_len, 2, 1))
    x[rows, FEAT_LEN_CMP + cmp_idx] = 1.0
    x[rows[u_stuck], FEAT_US_TAIL_STUCK] = 1.0
    x[rows[t_stuck], FEAT_THEM_TAIL_STUCK] = 1.0

    if not np.any(u_valid):
        x[:, V2_FOOD_DIST + 21] = 1.0
        return x

    hx = u_head % 11
    hy = u_head // 11
    wx = hx[:, None] + OFF_DX[None, :]  # [N, 49]
    wy = hy[:, None] + OFF_DY[None, :]
    oob = (wx < 0) | (wx >= 11) | (wy < 0) | (wy >= 11)
    inb = (~oob) & u_valid[:, None]
    wsq = np.clip(wy, 0, 10) * 11 + np.clip(wx, 0, 10)

    wall_mask = oob & u_valid[:, None]
    if np.any(wall_mask):
        rr, ss = np.where(wall_mask)
        x[rr, V2_WIN_WALL + ss] = 1.0

    inb_r, inb_s = np.where(inb)
    inb_sq = wsq[inb_r, inb_s]

    ub_hit = u_body[inb_r, inb_sq] > 0
    if np.any(ub_hit):
        x[inb_r[ub_hit], V2_WIN_US_BODY + inb_s[ub_hit]] = 1.0

    th_hit = t_head[inb_r] == inb_sq
    if np.any(th_hit):
        x[inb_r[th_hit], V2_WIN_THEM_HEAD + inb_s[th_hit]] = 1.0

    tb_hit = t_body[inb_r, inb_sq] > 0
    if np.any(tb_hit):
        x[inb_r[tb_hit], V2_WIN_THEM_BODY + inb_s[tb_hit]] = 1.0

    fd_hit = food[inb_r, inb_sq] > 0
    if np.any(fd_hit):
        x[inb_r[fd_hit], V2_WIN_FOOD + inb_s[fd_hit]] = 1.0

    # Relative enemy head vector.
    both_valid = u_valid & t_valid
    if np.any(both_valid):
        br = rows[both_valid]
        tx = t_head[br] % 11
        ty = t_head[br] // 11
        edx = np.clip(tx - hx[br], -10, 10) + 10
        edy = np.clip(ty - hy[br], -10, 10) + 10
        edist = np.clip(np.abs(tx - hx[br]) + np.abs(ty - hy[br]), 0, 20)
        x[br, V2_ENEMY_DX + edx] = 1.0
        x[br, V2_ENEMY_DY + edy] = 1.0
        x[br, V2_ENEMY_DIST + edist] = 1.0

    # Nearest food vector (strictly lowest square index on ties, matching C lsb()).
    dists = np.abs(SQ_X[None, :] - hx[:, None]) + np.abs(SQ_Y[None, :] - hy[:, None])
    dists = np.where(food > 0, dists, 999)
    best_sq = np.argmin(dists, axis=1)
    best_d = dists[rows, best_sq]
    has_food = u_valid & (best_d < 999)
    if np.any(has_food):
        fr = rows[has_food]
        bsq = best_sq[fr]
        fdx = np.clip(SQ_X[bsq] - hx[fr], -10, 10) + 10
        fdy = np.clip(SQ_Y[bsq] - hy[fr], -10, 10) + 10
        fdist = np.clip(best_d[fr], 0, 20)
        x[fr, V2_FOOD_DX + fdx] = 1.0
        x[fr, V2_FOOD_DY + fdy] = 1.0
        x[fr, V2_FOOD_DIST + fdist] = 1.0
    no_food = ~has_food
    if np.any(no_food):
        x[rows[no_food], V2_FOOD_DIST + 21] = 1.0

    return x


def encode_batch_v2_np(
    recs: np.ndarray,
    sym_ids: np.ndarray | None = None,
    swap_mask: np.ndarray | None = None,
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

    x_w = build_v2_view(w_head, w_body, b_head, b_body, food, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck)
    x_b = build_v2_view(b_head, b_body, w_head, w_body, food, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck)
    buckets = np.clip((w_len + b_len - 6) // 6, 0, NUM_BUCKETS - 1).astype(np.int64)
    return x_w, x_b, buckets, outcome, score


def quantize_v2_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-83, 83).astype("<i2")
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


def write_snn2(path: Path, q: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V2_MAGIC,
        NNUE_V2_VERSION,
        V2_NUM_FEATURES,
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


def eval_v2_quantized_np(
    q: dict[str, np.ndarray], x_w: np.ndarray, x_b: np.ndarray, buckets: np.ndarray
) -> np.ndarray:
    n = len(buckets)
    ft_w = q["ft_weight"].astype(np.int64)
    ft_b = q["ft_bias"].astype(np.int64)

    aw = np.clip(x_w.astype(np.int64) @ ft_w + ft_b, 0, QA)
    ab = np.clip(x_b.astype(np.int64) @ ft_w + ft_b, 0, QA)
    pw_w = aw[:, :PAIR_OUT] * aw[:, PAIR_OUT:]
    pw_b = ab[:, :PAIR_OUT] * ab[:, PAIR_OUT:]
    a0 = np.concatenate([pw_w, pw_b], axis=1)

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


def verify_c_parity_v2(
    nnue_check: str, weights_path: Path, data_path: Path, q: dict[str, np.ndarray], recs: np.ndarray, count: int
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_v2_np(sub)
    py_scores = eval_v2_quantized_np(q, x_w, x_b, buckets)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SNN2 parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(f"SNN2 C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v2 and export SNN2 weights.")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v2.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v2.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-eval", type=float, default=0.0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SnakeNNUEv2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V2_NUM_FEATURES, FT_SIZE)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.l1 = nn.ModuleList([nn.Linear(V2_L1_IN, L1_SIZE) for _ in range(NUM_BUCKETS)])
            self.l2 = nn.ModuleList([nn.Linear(L1_SIZE, L2_SIZE) for _ in range(NUM_BUCKETS)])
            self.l3 = nn.ModuleList([nn.Linear(L2_SIZE, 1) for _ in range(NUM_BUCKETS)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            pw_w = aw[:, :PAIR_OUT] * aw[:, PAIR_OUT:]
            pw_b = ab[:, :PAIR_OUT] * ab[:, PAIR_OUT:]
            a0 = torch.cat([pw_w, pw_b], dim=1)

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

    print(
        f"SNN2 device={device} total={len(recs)} train={len(train_recs)} val={len(val_recs)} "
        f"games={len(game_ids)} lambda_eval={args.lambda_eval} wd={args.weight_decay}"
    )

    model = SnakeNNUEv2().to(device)
    if args.init_pt is not None:
        ckpt = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"warm-started from {args.init_pt}")
    model.clamp_weights_()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_recs))
        loss_sum = 0.0
        seen = 0

        for start in range(0, len(order), args.batch_size):
            batch = train_recs[order[start : start + args.batch_size]]
            syms = rng.integers(0, 8, size=len(batch))
            swaps = rng.random(len(batch)) < 0.5
            x_w, x_b, buckets, outcome, score = encode_batch_v2_np(batch, syms, swaps)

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
                vb = val_recs[start : start + args.batch_size]
                vx_w, vx_b, vbk, vout, vscore = encode_batch_v2_np(vb)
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
            "arch": "SNN2",
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v2_state_dict(sd_np)
    write_snn2(args.out_bin, q)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_DTYPE)
    verify_c_parity_v2(args.nnue_check, args.out_bin, first_data, q, first_recs, min(256, len(first_recs)))


if __name__ == "__main__":
    main()
