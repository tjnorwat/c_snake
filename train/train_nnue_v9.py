#!/usr/bin/env python3
"""Train SNAKE_NNUE_v9 (SNN9: SNN6 features, 16 buckets) and v10 (SN10: SNN6 features, 22 split-endgame buckets).

Both use i8 FT weights on disk and floor-STE u8 pairwise>>7 activations for AVX-512 VNNI dpbusd.
Supports --endgame-boost / --endgame-min-len / --endgame-lambda for Option 3 endgame targeting.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from train_nnue import EVAL_SCALE, L1_SIZE, L2_SIZE, NUM_BUCKETS, QA, QB, c_div_trunc
from train_nnue_v4 import PSQT_CLAMP, V4_L2_IN, V4_L3_IN
from train_nnue_v5 import RECORD_V2_DTYPE
from train_nnue_v6 import (
    FT_CLAMP,
    FT_QMAX,
    V6GpuEncoder,
    V6_NUM_BUCKETS,
    V6_NUM_FEATURES,
    _TOPO_INT_COUNT,
    compute_topo_v6_vec,
    encode_batch_v6_np,
)

# Must match nnue.h SNN9 / SN10 constants exactly.
NNUE_V9_MAGIC = 0x394E4E53   # "SNN9"
NNUE_V9_VERSION = 9
NNUE_V10_MAGIC = 0x30314E53  # "SN10"
NNUE_V10_VERSION = 10
NNUE_V11_MAGIC = 0x31314E53  # "SN11" (L1=64, L2=64, 16 buckets)
NNUE_V11_VERSION = 11
V10_LEN_BINS = 11
V10_NUM_BUCKETS = V10_LEN_BINS * 2  # 22: 11 total-len bins x {conn, sep}
V11_L1_SIZE = 64
V11_L2_SIZE = 64
V11_L2_IN = V11_L1_SIZE * 2
V11_L3_IN = V11_L1_SIZE + V11_L2_SIZE


def buckets_for_arch_np(w_len: np.ndarray, b_len: np.ndarray, tv_sep: np.ndarray, arch: str) -> np.ndarray:
    tot = w_len.astype(np.int64) + b_len.astype(np.int64)
    if arch == "v10":
        lb = np.clip((tot - 6) // 8, 0, V10_LEN_BINS - 1)
        return np.where(tv_sep, V10_LEN_BINS + lb, lb).astype(np.int64)
    lb = np.clip((tot - 6) // 8, 0, NUM_BUCKETS - 1)
    return np.where(tv_sep, NUM_BUCKETS + lb, lb).astype(np.int64)


def quantize_v9_state_dict(sd: dict[str, np.ndarray], num_buckets: int, l3_in: int = V4_L3_IN) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-FT_QMAX, FT_QMAX).astype("<i1")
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


def write_snn_v9(path: Path, q: dict[str, np.ndarray], ft_size: int, arch: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if arch == "v11":
        magic, version, num_buckets = NNUE_V11_MAGIC, NNUE_V11_VERSION, V6_NUM_BUCKETS
        l1_size, l2_size = V11_L1_SIZE, V11_L2_SIZE
    elif arch == "v10":
        magic, version, num_buckets = NNUE_V10_MAGIC, NNUE_V10_VERSION, V10_NUM_BUCKETS
        l1_size, l2_size = L1_SIZE, L2_SIZE
    else:
        magic, version, num_buckets = NNUE_V9_MAGIC, NNUE_V9_VERSION, V6_NUM_BUCKETS
        l1_size, l2_size = L1_SIZE, L2_SIZE
    header = struct.pack(
        "<10I",
        magic,
        version,
        V6_NUM_FEATURES,
        ft_size,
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


def eval_v9_quantized_np(
    q: dict[str, np.ndarray],
    x_w: np.ndarray,
    x_b: np.ndarray,
    buckets: np.ndarray,
    ft_size: int,
    num_buckets: int,
) -> np.ndarray:
    n = len(buckets)
    pair_out = ft_size // 2
    ft_w = q["ft_weight"].astype(np.int64)
    ft_b = q["ft_bias"].astype(np.int64)
    psqt_w = q["psqt_weight"].astype(np.int64)

    aw = np.clip(x_w.astype(np.int64) @ ft_w + ft_b, 0, QA)
    ab = np.clip(x_b.astype(np.int64) @ ft_w + ft_b, 0, QA)
    a0 = np.concatenate(
        [(aw[:, :pair_out] * aw[:, pair_out:]) >> 7, (ab[:, :pair_out] * ab[:, pair_out:]) >> 7],
        axis=1,
    )

    psqt_all_w = x_w.astype(np.int64) @ psqt_w
    psqt_all_b = x_b.astype(np.int64) @ psqt_w

    out = np.zeros(n, dtype=np.int32)
    for k in range(num_buckets):
        m = buckets == k
        if not np.any(m):
            continue
        s1 = a0[m] @ q[f"l1_w_{k}"].astype(np.int64).T + q[f"l1_b_{k}"].astype(np.int64)
        h1 = np.clip(c_div_trunc(s1, QB), 0, QA)
        h1_sq = c_div_trunc(h1 * h1, QA)
        h1_cat = np.concatenate([h1, h1_sq], axis=1)

        s2 = h1_cat @ q[f"l2_w_{k}"].astype(np.int64).T + q[f"l2_b_{k}"].astype(np.int64)
        h2 = np.clip(c_div_trunc(s2, QB), 0, QA)
        h2_cat = np.concatenate([h1, h2], axis=1)

        s3 = h2_cat @ q[f"l3_w_{k}"].astype(np.int64) + q[f"l3_b_{k}"].astype(np.int64)[0]
        psqt_diff = c_div_trunc(psqt_all_w[m, k] - psqt_all_b[m, k], 2)
        out[m] = c_div_trunc((s3 + psqt_diff) * EVAL_SCALE, QA * QB).astype(np.int32)
    return out


def verify_c_parity_v9(
    nnue_check: str,
    weights_path: Path,
    data_path: Path,
    q: dict[str, np.ndarray],
    recs: np.ndarray,
    ft_size: int,
    arch: str,
    count: int,
) -> None:
    if not nnue_check or not os.path.isfile(nnue_check):
        return
    num_buckets = V10_NUM_BUCKETS if arch == "v10" else V6_NUM_BUCKETS
    sub = recs[:count]
    x_w, x_b, bk_v6, _, _ = encode_batch_v6_np(sub)
    tv_sep = bk_v6 >= NUM_BUCKETS
    buckets = buckets_for_arch_np(sub["white_len"], sub["black_len"], tv_sep, arch)
    py_scores = eval_v9_quantized_np(q, x_w, x_b, buckets, ft_size, num_buckets)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    tag = f"{'SN11' if arch == 'v11' else ('SN10' if arch == 'v10' else 'SNN9')}-{ft_size}"
    print(f"{tag} parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"{tag} C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNN9 (16b) or SN10 (22b) with i8 FT + u8 dpbusd L1.")
    ap.add_argument("--arch", default="v9", choices=["v9", "v10", "v11"])
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="TRV2 (192-byte) selfplay files")
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--ft-size", type=int, default=256, choices=[256, 384])
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v9.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v9.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--lambda-eval", type=float, default=0.55)
    ap.add_argument("--bucket-power", type=float, default=0.15)
    ap.add_argument("--endgame-min-len", type=int, default=56, help="Total w+b threshold for endgame boost/lambda")
    ap.add_argument("--endgame-boost", type=float, default=1.0, help="Sampling multiplier for w+b >= endgame-min-len")
    ap.add_argument("--endgame-lambda", type=float, default=None, help="Override lambda_eval for w+b >= endgame-min-len")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--topo-cache-dir", type=Path, required=True, help="Per-file v6 topology cache dir")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--nnue-check", default="./nnue-check")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    arch = args.arch
    len_bins = V10_LEN_BINS if arch == "v10" else NUM_BUCKETS
    num_buckets = V10_NUM_BUCKETS if arch == "v10" else V6_NUM_BUCKETS
    ft_size = args.ft_size
    if arch == "v11" and ft_size != 256:
        raise SystemExit("--arch v11 (SN11s) currently supports --ft-size 256 only")
    l1_size = V11_L1_SIZE if arch == "v11" else L1_SIZE
    l2_size = V11_L2_SIZE if arch == "v11" else L2_SIZE
    l2_in = V11_L2_IN if arch == "v11" else V4_L2_IN
    l3_in = V11_L3_IN if arch == "v11" else V4_L3_IN
    pair_out = ft_size // 2
    l1_in = pair_out * 2
    pair_scale = (QA * QA) / 128.0
    tag = f"{'SN11' if arch == 'v11' else ('SN10' if arch == 'v10' else 'SNN9')}-{ft_size}"

    class SnakeNNUEv9(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.Linear(V6_NUM_FEATURES, ft_size)
            nn.init.uniform_(self.ft.bias, 0.05, 0.25)
            self.psqt = nn.Linear(V6_NUM_FEATURES, num_buckets, bias=False)
            nn.init.zeros_(self.psqt.weight)
            self.l1 = nn.ModuleList([nn.Linear(l1_in, l1_size) for _ in range(num_buckets)])
            self.l2 = nn.ModuleList([nn.Linear(l2_in, l2_size) for _ in range(num_buckets)])
            self.l3 = nn.ModuleList([nn.Linear(l3_in, 1) for _ in range(num_buckets)])

        def forward(self, x_w: torch.Tensor, x_b: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
            aw = torch.clamp(self.ft(x_w), 0.0, 1.0)
            ab = torch.clamp(self.ft(x_b), 0.0, 1.0)
            # Match integer C: a0_q = (aw_q_lo * aw_q_hi) >> 7 via floor STE in float32.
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
            self.ft.weight.clamp_(-FT_CLAMP, FT_CLAMP)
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
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type != "cuda":
        raise SystemExit("train_nnue_v9.py requires CUDA with --topo-cache-dir")
    use_bf16 = args.amp in ("auto", "bf16")
    feat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.data_weights is not None and len(args.data_weights) not in (0, len(args.data)):
        raise SystemExit("--data-weights must match --data length")
    if args.file_lambdas is not None and len(args.file_lambdas) not in (0, len(args.data)):
        raise SystemExit("--file-lambdas must match --data length")
    d_weights = args.data_weights if (args.data_weights and len(args.data_weights) == len(args.data)) else [1.0] * len(args.data)
    d_lambdas = args.file_lambdas if (args.file_lambdas and len(args.file_lambdas) == len(args.data)) else [args.lambda_eval] * len(args.data)

    from stream_trv2 import stream_load_trv2_gpu
    st = stream_load_trv2_gpu(
        args.data, d_weights, d_lambdas, args.seed, args.val_frac,
        compute_topo_v6_vec, _TOPO_INT_COUNT, 1, args.topo_cache_dir, device, torch,
    )
    train_gpu = st["train_gpu"]
    val_gpu = st["val_gpu"]
    train_lam_t = st["train_lam_t"]
    val_lam_t = st["val_lam_t"]
    n_train = st["n_train"]
    n_val = st["n_val"]

    print(
        f"{tag} device={device} amp={'bf16' if use_bf16 else 'fp32'} total={st['total']} "
        f"train={n_train} val={n_val} games={st['n_games']} buckets={num_buckets} "
        f"bucket_power={args.bucket_power} eg_min={args.endgame_min_len} "
        f"eg_boost={args.endgame_boost} eg_lam={args.endgame_lambda}"
    )

    tr_tot_t = train_gpu["w_len"].to(torch.int16) + train_gpu["b_len"].to(torch.int16)
    tr_lb_t = ((tr_tot_t - 6) // 8).clamp_(0, len_bins - 1).to(torch.uint8)
    train_bk_t = torch.where(train_gpu["topo"][17], tr_lb_t + len_bins, tr_lb_t)
    del tr_lb_t
    bk_counts_t = torch.bincount(train_bk_t.to(torch.int64), minlength=num_buckets)
    print(f"  train {num_buckets}-bucket counts (conn 0..{len_bins-1}, sep {len_bins}..{num_buckets-1}):", bk_counts_t.tolist())

    if args.endgame_lambda is not None:
        eg_mask_tr = tr_tot_t >= args.endgame_min_len
        eg_lam_f = float(args.endgame_lambda)
        train_lam_t = torch.where(eg_mask_tr, torch.minimum(train_lam_t, torch.full_like(train_lam_t, eg_lam_f)), train_lam_t)
        va_tot_t = val_gpu["w_len"].to(torch.int16) + val_gpu["b_len"].to(torch.int16)
        eg_mask_va = va_tot_t >= args.endgame_min_len
        val_lam_t = torch.where(eg_mask_va, torch.minimum(val_lam_t, torch.full_like(val_lam_t, eg_lam_f)), val_lam_t)
        print(f"  capped lambda<={eg_lam_f:.2f} on {int(eg_mask_tr.sum().item()):,} train / {int(eg_mask_va.sum().item()):,} val positions (w+b>={args.endgame_min_len})")
        del eg_mask_tr, va_tot_t, eg_mask_va

    sample_w_t = st.pop("train_fw_t")
    if args.bucket_power > 0.0:
        bk_f = bk_counts_t.to(torch.float64)
        w_bk_t = torch.where(bk_counts_t > 0, bk_f.pow(-args.bucket_power), torch.zeros_like(bk_f))
        for _s in range(0, n_train, 8_000_000):
            _e = min(n_train, _s + 8_000_000)
            sample_w_t[_s:_e].mul_(w_bk_t[train_bk_t[_s:_e].to(torch.int64)])
        del w_bk_t
    if args.endgame_boost != 1.0:
        eg_mult = torch.where(tr_tot_t >= args.endgame_min_len, float(args.endgame_boost), 1.0).to(torch.float64)
        sample_w_t.mul_(eg_mult)
        del eg_mult
    use_weighted = (args.bucket_power > 0.0) or (len(set(d_weights)) > 1) or (args.endgame_boost != 1.0)
    sample_cdf = None
    if use_weighted:
        sample_w_t.div_(sample_w_t.sum())
        torch.cumsum(sample_w_t, dim=0, out=sample_w_t)
        sample_w_t[-1] = 1.0
        sample_cdf = sample_w_t
    else:
        del sample_w_t
    del tr_tot_t, train_bk_t, st
    torch.cuda.empty_cache()

    gpu_enc = V6GpuEncoder(device, torch)
    model = SnakeNNUEv9().to(device)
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

    def remap_bucket(bk_v6_t: torch.Tensor, gpu_ds: dict, idx_t: torch.Tensor) -> torch.Tensor:
        if arch != "v10":
            return bk_v6_t
        tot_b = gpu_ds["w_len"][idx_t].to(torch.int64) + gpu_ds["b_len"][idx_t].to(torch.int64)
        lb_b = ((tot_b - 6) // 8).clamp(0, V10_LEN_BINS - 1)
        sep_b = bk_v6_t >= NUM_BUCKETS
        return torch.where(sep_b, V10_LEN_BINS + lb_b, lb_b)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if sample_cdf is not None:
            order_t = torch.empty(n_train, dtype=torch.int32, device=device)
            for _s in range(0, n_train, 8_000_000):
                _e = min(n_train, _s + 8_000_000)
                _u = torch.rand(_e - _s, dtype=torch.float64, device=device)
                order_t[_s:_e].copy_(torch.searchsorted(sample_cdf, _u).clamp_(0, n_train - 1).to(torch.int32))
            del _u
        else:
            order_t = torch.randperm(n_train, device=device)
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)

        for start in range(0, n_train, args.batch_size):
            idx_t = order_t[start : start + args.batch_size].to(torch.int64)
            bsz = idx_t.shape[0]
            syms_t = torch.randint(0, 8, (bsz,), device=device)
            swaps_t = torch.rand((bsz,), device=device) < 0.5
            xw_t, xb_t, bk_v6_t, out_t, score_t = gpu_enc.encode_batch(
                train_gpu, idx_t, syms=syms_t, swaps=swaps_t, dtype=feat_dtype
            )
            bk_t = remap_bucket(bk_v6_t, train_gpu, idx_t)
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
        sched.step()
        model.eval()
        with torch.no_grad():
            v_loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
            for start in range(0, n_val, args.batch_size):
                end = min(n_val, start + args.batch_size)
                idx_t = torch.arange(start, end, device=device)
                bsz = end - start
                xw_t, xb_t, bk_v6_t, out_t, score_t = gpu_enc.encode_batch(
                    val_gpu, idx_t, dtype=feat_dtype
                )
                bk_t = remap_bucket(bk_v6_t, val_gpu, idx_t)
                wdl_t = (out_t + 1.0) * 0.5
                eval_p_t = torch.sigmoid(score_t / float(EVAL_SCALE))
                lam_t = val_lam_t[start:end]
                target_t = lam_t * eval_p_t + (1.0 - lam_t) * wdl_t
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(xw_t, xb_t, bk_t)
                vl = F.binary_cross_entropy_with_logits(logits.float(), target_t)
                v_loss_sum_t += vl.to(torch.float64) * bsz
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
            f"elapsed={time.monotonic() - t0:.1f}s{marker}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.5f})")

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": tag,
            "ft_size": ft_size,
            "num_buckets": num_buckets,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v9_state_dict(sd_np, num_buckets, l3_in=l3_in)
    write_snn_v9(args.out_bin, q, ft_size, arch)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE, count=512)
    verify_c_parity_v9(args.nnue_check, args.out_bin, first_data, q, first_recs, ft_size, arch, len(first_recs))


if __name__ == "__main__":
    main()
