#!/usr/bin/env python3
"""Train SNAKE_NNUE_v1 on selfplay .bin records and export SNN1 weights for C."""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Must match nnue.h exactly.
NNUE_MAGIC = 0x314E4E53  # "SNN1"
NNUE_VERSION = 1
SQUARE_NB = 121
MAX_HEALTH = 100
LEN_BUCKETS = 64

PLANE_US_HEAD = 0
PLANE_US_BODY = PLANE_US_HEAD + SQUARE_NB
PLANE_THEM_HEAD = PLANE_US_BODY + SQUARE_NB
PLANE_THEM_BODY = PLANE_THEM_HEAD + SQUARE_NB
PLANE_FOOD = PLANE_THEM_BODY + SQUARE_NB
FEAT_US_HEALTH = PLANE_FOOD + SQUARE_NB
FEAT_THEM_HEALTH = FEAT_US_HEALTH + (MAX_HEALTH + 1)
FEAT_US_LEN = FEAT_THEM_HEALTH + (MAX_HEALTH + 1)
FEAT_THEM_LEN = FEAT_US_LEN + LEN_BUCKETS
FEAT_LEN_CMP = FEAT_THEM_LEN + LEN_BUCKETS
FEAT_US_TAIL_STUCK = FEAT_LEN_CMP + 3
FEAT_THEM_TAIL_STUCK = FEAT_US_TAIL_STUCK + 1
NUM_FEATURES = FEAT_THEM_TAIL_STUCK + 1
assert NUM_FEATURES == 940

FT_SIZE = 256
L1_IN = FT_SIZE * 2
L1_SIZE = 32
L2_SIZE = 32
NUM_BUCKETS = 8
QA = 127
QB = 64
EVAL_SCALE = 400

RECORD_DTYPE = np.dtype(
    [
        ("white_body_lo", "<u8"),
        ("white_body_hi", "<u8"),
        ("black_body_lo", "<u8"),
        ("black_body_hi", "<u8"),
        ("food_lo", "<u8"),
        ("food_hi", "<u8"),
        ("white_head", "<u1"),
        ("black_head", "<u1"),
        ("white_health", "<u1"),
        ("black_health", "<u1"),
        ("white_len", "<u1"),
        ("black_len", "<u1"),
        ("flags", "<u1"),
        ("outcome", "<i1"),
        ("score", "<i2"),
        ("pad", "<u2"),
        ("game_id", "<u4"),
    ]
)
assert RECORD_DTYPE.itemsize == 64


def build_d4_perms() -> np.ndarray:
    """Return [8, 121] square index permutations for all D4 board symmetries."""
    perms = np.zeros((8, SQUARE_NB), dtype=np.int64)
    for t in range(8):
        rot = t & 3
        flip = (t >> 2) & 1
        for y in range(11):
            for x in range(11):
                nx, ny = x, y
                if flip:
                    nx = 10 - nx
                for _ in range(rot):
                    nx, ny = 10 - ny, nx
                perms[t, y * 11 + x] = ny * 11 + nx
    return perms


D4_PERMS = build_d4_perms()


def unpack_bb(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Unpack little-endian (lo, hi) uint64 bitboards to uint8 [N, 121]."""
    lo_c = np.ascontiguousarray(lo, dtype="<u8")
    hi_c = np.ascontiguousarray(hi, dtype="<u8")
    lo_bits = np.unpackbits(lo_c.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")
    hi_bits = np.unpackbits(hi_c.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")[:, :57]
    return np.concatenate([lo_bits, hi_bits], axis=1)


def encode_batch_np(
    recs: np.ndarray,
    sym_ids: np.ndarray | None = None,
    swap_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a batch of train_records into (x_w, x_b, buckets, outcomes, scores)."""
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
        # Vectorized D4 permutation per sample: dst[perm[sq]] = src[sq].
        perms = D4_PERMS[sym_ids]  # [N, 121]
        row_idx = np.arange(n)[:, None]
        w_body_p = np.zeros_like(w_body)
        b_body_p = np.zeros_like(b_body)
        food_p = np.zeros_like(food)
        w_body_p[row_idx, perms] = w_body
        b_body_p[row_idx, perms] = b_body
        food_p[row_idx, perms] = food
        w_body, b_body, food = w_body_p, b_body_p, food_p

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

    def build_view(u_head, u_body, t_head, t_body, u_hp, t_hp, u_len, t_len, u_stuck, t_stuck):
        x = np.zeros((n, NUM_FEATURES), dtype=np.float32)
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
        return x

    x_w = build_view(w_head, w_body, b_head, b_body, w_hp, b_hp, w_len, b_len, w_stuck, b_stuck)
    x_b = build_view(b_head, b_body, w_head, w_body, b_hp, w_hp, b_len, w_len, b_stuck, w_stuck)
    buckets = np.clip((w_len + b_len - 6) // 6, 0, NUM_BUCKETS - 1).astype(np.int64)
    return x_w, x_b, buckets, outcome, score


def c_div_trunc(x: np.ndarray, d: int) -> np.ndarray:
    """Truncate division toward zero to match C signed integer division."""
    return np.trunc(x.astype(np.float64) / float(d)).astype(np.int64)


def quantize_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Quantize float weights matching nnue.h/nnue.c exact scales and layout."""
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-QA, QA).astype("<i2")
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


def write_snn1(path: Path, q: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_MAGIC,
        NNUE_VERSION,
        NUM_FEATURES,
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


def eval_quantized_np(
    q: dict[str, np.ndarray], x_w: np.ndarray, x_b: np.ndarray, buckets: np.ndarray
) -> np.ndarray:
    """Bit-exact NumPy mirror of nnue_eval() in nnue.c."""
    n = len(buckets)
    ft_w = q["ft_weight"].astype(np.int64)
    ft_b = q["ft_bias"].astype(np.int64)

    acc_w = x_w.astype(np.int64) @ ft_w + ft_b
    acc_b = x_b.astype(np.int64) @ ft_w + ft_b
    a0 = np.concatenate([np.clip(acc_w, 0, QA), np.clip(acc_b, 0, QA)], axis=1) ** 2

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


def verify_c_parity(nnue_check: str, weights_path: Path, data_path: Path, q: dict[str, np.ndarray], recs: np.ndarray, count: int) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    sub = recs[:count]
    x_w, x_b, buckets, _, _ = encode_batch_np(sub)
    py_scores = eval_quantized_np(q, x_w, x_b, buckets)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(f"C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v1 and export SNN1 weights.")
    ap.add_argument("--data", type=Path, nargs="+", default=[Path("data/gen0.bin")])
    ap.add_argument("--init-pt", type=Path, default=None, help="Optional checkpoint to warm-start from")
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_gen0.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_gen0.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--lambda-eval", type=float, default=0.5, help="Blend weight on search score vs game outcome")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print(
            "PyTorch is not installed in this Python environment.\n"
            "Create a venv with CUDA PyTorch for the RTX 5080 (CUDA 12.8+ / sm_120):\n"
            "  python3 -m venv .venv && source .venv/bin/activate\n"
            "  pip install numpy torch --index-url https://download.pytorch.org/whl/cu128\n",
            file=sys.stderr,
        )
        sys.exit(2)

    class SnakeNNUE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(NUM_FEATURES, FT_SIZE)
            self.l1 = nn.ModuleList([nn.Linear(L1_IN, L1_SIZE) for _ in range(NUM_BUCKETS)])
            self.l2 = nn.ModuleList([nn.Linear(L1_SIZE, L2_SIZE) for _ in range(NUM_BUCKETS)])
            self.l3 = nn.ModuleList([nn.Linear(L2_SIZE, 1) for _ in range(NUM_BUCKETS)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            acc_w = torch.clamp(self.ft(x_w), 0.0, 1.0)
            acc_b = torch.clamp(self.ft(x_b), 0.0, 1.0)
            a0 = torch.cat([acc_w, acc_b], dim=1)
            a0 = a0 * a0  # SCReLU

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
            self.ft.weight.clamp_(-1.0, 1.0)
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
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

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

    # Split strictly by game_id so consecutive turns cannot leak across train/val.
    game_ids = np.unique(recs["game_id"])
    rng.shuffle(game_ids)
    n_val_games = max(1, int(len(game_ids) * args.val_frac)) if len(game_ids) > 1 else 0
    val_ids = set(game_ids[:n_val_games].tolist())
    is_val = np.isin(recs["game_id"], list(val_ids)) if val_ids else np.zeros(len(recs), dtype=bool)
    train_recs = recs[~is_val]
    val_recs = recs[is_val] if np.any(is_val) else recs[: min(len(recs), 4096)]

    print(
        f"device={device} total={len(recs)} train={len(train_recs)} val={len(val_recs)} "
        f"games={len(game_ids)} lambda_eval={args.lambda_eval}"
    )

    model = SnakeNNUE().to(device)
    if args.init_pt is not None:
        ckpt = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"warm-started from {args.init_pt}")
    model.clamp_weights_()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    vx_w, vx_b, vbk, vout, vscore = encode_batch_np(val_recs)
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
            x_w, x_b, buckets, outcome, score = encode_batch_np(batch, syms, swaps)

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
        with torch.no_grad():
            v_loss_sum = 0.0
            v_seen = 0
            for start in range(0, len(val_recs), args.batch_size):
                end = min(start + args.batch_size, len(val_recs))
                xw_t = torch.from_numpy(vx_w[start:end]).to(device)
                xb_t = torch.from_numpy(vx_b[start:end]).to(device)
                bk_t = torch.from_numpy(vbk[start:end]).to(device)
                wdl_t = (torch.from_numpy(vout[start:end]).to(device) + 1.0) * 0.5
                eval_p_t = torch.sigmoid(torch.from_numpy(vscore[start:end]).to(device) / float(EVAL_SCALE))
                target_t = args.lambda_eval * eval_p_t + (1.0 - args.lambda_eval) * wdl_t
                vl = F.binary_cross_entropy_with_logits(model(xw_t, xb_t, bk_t), target_t)
                v_loss_sum += float(vl.item()) * (end - start)
                v_seen += end - start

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
    torch.save({"state_dict": model.state_dict(), "args": {k: str(v) if isinstance(v, Path) else ([str(p) for p in v] if isinstance(v, list) else v) for k, v in vars(args).items()}, "best_val_loss": best_val_loss, "best_epoch": best_epoch}, args.out_pt)

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_state_dict(sd_np)
    write_snn1(args.out_bin, q)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_DTYPE)
    verify_c_parity(args.nnue_check, args.out_bin, first_data, q, first_recs, min(128, len(first_recs)))


if __name__ == "__main__":
    main()
