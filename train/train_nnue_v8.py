#!/usr/bin/env python3
"""Train SNAKE_NNUE_v8 (SNN7 features/10 buckets + i8 FT on disk + u8 pairwise>>7 L1 for AVX-512 dpbusd)."""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from train_nnue import (
    EVAL_SCALE,
    L1_SIZE,
    L2_SIZE,
    NUM_BUCKETS,
    QA,
    QB,
    c_div_trunc,
)
from train_nnue_v4 import PSQT_CLAMP, V4_L2_IN, V4_L3_IN
from train_nnue_v5 import RECORD_V2_DTYPE
from train_nnue_v7 import (
    FT_CLAMP,
    FT_QMAX,
    V7GpuEncoder,
    V7_NUM_BUCKETS,
    V7_NUM_FEATURES,
    _V7_BOOL_COUNT,
    _V7_INT_COUNT,
    _V7_TOTAL,
    _v7_buckets_np,
    compute_topo_v7_chunked,
    compute_topo_v7_vec,
    encode_batch_v7_np,
    make_v7_gpu_dataset,
)

# Must match nnue.h SNN8 constants exactly.
NNUE_V8_MAGIC = 0x384E4E53  # "SNN8"
NNUE_V8_VERSION = 8


def quantize_v8_state_dict(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ft_w = np.rint(sd["ft.weight"].T * QA).clip(-FT_QMAX, FT_QMAX).astype("<i1")
    ft_b = np.rint(sd["ft.bias"] * QA).clip(-32768, 32767).astype("<i2")
    psqt_max = int(PSQT_CLAMP * QA * QB)
    psqt_w = np.rint(sd["psqt.weight"].T * (QA * QB)).clip(-psqt_max, psqt_max).astype("<i4")
    q: dict[str, np.ndarray] = {"ft_weight": ft_w, "ft_bias": ft_b, "psqt_weight": psqt_w}
    for k in range(V7_NUM_BUCKETS):
        q[f"l1_w_{k}"] = np.rint(sd[f"l1.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l1_b_{k}"] = np.rint(sd[f"l1.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l2_w_{k}"] = np.rint(sd[f"l2.{k}.weight"] * QB).clip(-127, 127).astype("<i1")
        q[f"l2_b_{k}"] = np.rint(sd[f"l2.{k}.bias"] * (QA * QB)).astype("<i4")
        q[f"l3_w_{k}"] = np.rint(sd[f"l3.{k}.weight"].reshape(V4_L3_IN) * QB).clip(-127, 127).astype("<i1")
        q[f"l3_b_{k}"] = np.rint(sd[f"l3.{k}.bias"].reshape(1) * (QA * QB)).astype("<i4")
    return q


def write_snn8(path: Path, q: dict[str, np.ndarray], ft_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<10I",
        NNUE_V8_MAGIC,
        NNUE_V8_VERSION,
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


def eval_v8_quantized_np(
    q: dict[str, np.ndarray], x_w: np.ndarray, x_b: np.ndarray, buckets: np.ndarray, ft_size: int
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
    for k in range(V7_NUM_BUCKETS):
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


def verify_c_parity_v8(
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
    py_scores = eval_v8_quantized_np(q, x_w, x_b, buckets, ft_size)
    proc = subprocess.run(
        [nnue_check, str(weights_path), str(data_path), str(len(sub))],
        check=True,
        capture_output=True,
        text=True,
    )
    c_scores = np.array([int(line) for line in proc.stdout.strip().splitlines()], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores))) if len(c_scores) else 0
    print(f"SNN8-{ft_size} parity check ({len(c_scores)} positions): max_abs_diff={max_diff}")
    if len(c_scores) != len(py_scores) or max_diff != 0:
        raise RuntimeError(
            f"SNN8-{ft_size} C <-> Python parity mismatch: len {len(c_scores)} vs {len(py_scores)}, max_diff={max_diff}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SNAKE_NNUE_v8 (FT=256/384, u8 L1 dpbusd, 10 buckets) and export SNN8.")
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="TRV2 (192-byte) selfplay files")
    ap.add_argument("--data-weights", type=float, nargs="*", default=None)
    ap.add_argument("--file-lambdas", type=float, nargs="*", default=None)
    ap.add_argument("--ft-size", type=int, default=256, choices=[256, 384])
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--out-bin", type=Path, default=Path("data/nnue_v8.bin"))
    ap.add_argument("--out-pt", type=Path, default=Path("data/nnue_v8.pt"))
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
    ap.add_argument("--topo-cache", type=Path, default=None, help="Shared .npz cache with train_nnue_v7.py")
    ap.add_argument("--topo-cache-dir", type=Path, default=None, help="Per-file topology cache dir (enables low-RAM streaming straight to VRAM)")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ft_size = args.ft_size
    pair_out = ft_size // 2
    l1_in = pair_out * 2
    pair_scale = (QA * QA) / 128.0

    class SnakeNNUEv8(nn.Module):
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

    use_gpu_enc = device.type == "cuda"
    train_gpu = val_gpu = gpu_enc = sample_cdf = train_lam_t = val_lam_t = None
    train_recs = val_recs = train_topo = val_topo = train_lam = val_lam = sample_probs = None

    if use_gpu_enc and args.topo_cache_dir is not None:
        from stream_trv2 import stream_load_trv2_gpu
        st = stream_load_trv2_gpu(
            args.data, d_weights, d_lambdas, args.seed, args.val_frac,
            compute_topo_v7_vec, _V7_INT_COUNT, _V7_BOOL_COUNT, args.topo_cache_dir, device, torch,
        )
        train_gpu = st["train_gpu"]
        val_gpu = st["val_gpu"]
        train_lam_t = st["train_lam_t"]
        val_lam_t = st["val_lam_t"]
        n_train = st["n_train"]
        n_val = st["n_val"]
        print(
            f"SNN8-{ft_size} device={device} amp={'bf16' if use_bf16 else 'fp32'} total={st['total']} "
            f"train={n_train} val={n_val} games={st['n_games']} "
            f"file_lambdas={d_lambdas} bucket_power={args.bucket_power} data_weights={d_weights}"
        )
        tot_t = train_gpu["w_len"].to(torch.int64) + train_gpu["b_len"].to(torch.int64)
        len_bin_t = ((tot_t - 6) // 8).clamp(0, NUM_BUCKETS - 1)
        sep_bin_t = torch.where(tot_t >= 46, torch.full_like(len_bin_t, 9), torch.full_like(len_bin_t, 8))
        train_bk_t = torch.where(train_gpu["topo"][23], sep_bin_t, len_bin_t)
        bk_counts_t = torch.bincount(train_bk_t, minlength=V7_NUM_BUCKETS)
        print("  train 10-bucket counts (conn 0..7, sep<46, sep>=46):", bk_counts_t.tolist())
        sample_w_t = st.pop("train_fw_t")
        if args.bucket_power > 0.0:
            bk_f = bk_counts_t.to(torch.float64)
            w_bk_t = torch.where(bk_counts_t > 0, bk_f.pow(-args.bucket_power), torch.zeros_like(bk_f))
            sample_w_t.mul_(w_bk_t[train_bk_t])
        use_weighted = (args.bucket_power > 0.0) or (len(set(d_weights)) > 1)
        if use_weighted:
            sample_w_t.div_(sample_w_t.sum())
            torch.cumsum(sample_w_t, dim=0, out=sample_w_t)
            sample_w_t[-1] = 1.0
            sample_cdf = sample_w_t
        else:
            del sample_w_t
        del tot_t, len_bin_t, sep_bin_t, train_bk_t, st
        torch.cuda.empty_cache()
        gpu_enc = V7GpuEncoder(device, torch)
    else:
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
        del parts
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
        n_train = len(train_recs)
        n_val = len(val_recs)
        n_total = len(recs)
        del recs

        print(
            f"SNN8-{ft_size} device={device} amp={'bf16' if use_bf16 else 'fp32'} total={n_total} "
            f"train={n_train} val={n_val} games={len(game_ids)} "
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
                print(f"  loaded cached v7/v8 topology from {args.topo_cache} in {time.monotonic() - tp0:.1f}s")
        if not loaded_cache:
            train_topo = compute_topo_v7_chunked(train_recs)
            val_topo = compute_topo_v7_chunked(val_recs)
            print(f"  precomputed D4-invariant v7/v8 topology in {time.monotonic() - tp0:.1f}s")
            if args.topo_cache is not None:
                args.topo_cache.parent.mkdir(parents=True, exist_ok=True)
                payload = {"cache_key": np.array(cache_key)}
                for i in range(_V7_TOTAL):
                    payload[f"tr_{i}"] = train_topo[i]
                    payload[f"va_{i}"] = val_topo[i]
                np.savez(args.topo_cache, **payload)
                print(f"  saved v7/v8 topology cache to {args.topo_cache}")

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

    model = SnakeNNUEv8().to(device)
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
            "arch": f"SNN8-{ft_size}",
            "ft_size": ft_size,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        args.out_pt,
    )

    sd_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q = quantize_v8_state_dict(sd_np)
    write_snn8(args.out_bin, q, ft_size)
    print(f"exported {args.out_bin} ({args.out_bin.stat().st_size} bytes)")

    first_data = args.data[0]
    first_recs = np.fromfile(first_data, dtype=RECORD_V2_DTYPE, count=512)
    verify_c_parity_v8(args.nnue_check, args.out_bin, first_data, q, first_recs, ft_size, len(first_recs))


if __name__ == "__main__":
    main()
