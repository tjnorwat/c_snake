# `c_snake` — Battlesnake Duels Engine & NNUE

A C23 Battlesnake Duels engine (2 snakes, 11×11 standard rules, no hazards or wrapping) with Lazy SMP alpha-beta minimax search, AVX-512/AVX2/scalar NNUE evaluation (`SNN1`–`SNN8`), self-play data generation, and a distributed shard collector.

- **Contributing compute (LAN or friends):** see [CONTRIBUTING.md](CONTRIBUTING.md) for what you are contributing to and how to build and run a contributor worker.
- **Engine internals & training notes:** see [AGENTS.md](AGENTS.md).

## Common Build Targets

```bash
make selfplay                   # Contributor self-play binary (no cjson needed; -march=native)
make selfplay ARCH=x86-64-v3    # Portable AVX2 self-play binary
make tools                      # selfplay, arena, nnue-check
make server local               # Live HTTP server (requires cjson) + local runner
make test                       # Rules & parity test suite (ASan + UBSan)
```

## Host Quick Start (Distributed Collector)

Run the collector and verifier on the host machine using `.venv/bin/python` (they import `numpy` via `train/seed_utils.py`; contributor workers do not).

1. Create `tokens.json` (gitignored):
   ```json
   {
     "replace-with-a-long-random-secret": "lan_pc"
   }
   ```
2. Start the collector on all interfaces (`--host 0.0.0.0`):
   ```bash
   .venv/bin/python -u train/collector_server.py \
     --host 0.0.0.0 \
     --port 8780 \
     --nnue data/nnue_v6_256_g12w_l74.bin \
     --tokens tokens.json \
     --job-games 2000 \
     --max-jobs 50 \
     --depth 6 \
     --depth-hi 8 \
     --depth-hi-len 30 \
     --open-noise-turns 6 \
     --open-eps 0.30 \
     --mid-eps 0.0
   ```
   *(Optionally add `--seed-pack data/your_seeds.bin` for curated endgame waves.)*
3. Verify and promote quarantined uploads:
   ```bash
   .venv/bin/python train/verify_shard.py \
     --nnue data/nnue_v6_256_g12w_l74.bin \
     --promote
   ```
   If the collector was configured with `--seed-pack`, pass the same `--seed-pack` path to `verify_shard.py`.

## Host Training & Promotion Loop

Once enough shards accumulate in `collector_data/approved/` (aim for several million new positions so the signal clearly moves past the existing `29.17M` `TRV2` corpus):

1. **Train the next generation** — pass `collector_data/approved/*.bin` directly as separate inputs (do **not** `cat` them together; each shard starts at `game_id=0`, and separate inputs let the trainer offset `game_id` per file for leak-free train/val splits):
   ```bash
   .venv/bin/python -u train/train_nnue_v6.py \
     --data \
       data/gen7_*.bin \
       data/gen8_*.bin \
       data/gen9_*.bin \
       data/gen10_*.bin \
       collector_data/approved/*.bin \
     --ft-size 384 \
     --out-bin data/nnue_v6_384_g11_l55.bin \
     --out-pt data/nnue_v6_384_g11_l55.pt \
     --epochs 14 \
     --batch-size 16384 \
     --lr 3.5e-4 \
     --weight-decay 5e-3 \
     --lambda-eval 0.55 \
     --bucket-power 0.15 \
     --amp bf16
   ```
   The trainer automatically runs `./nnue-check` parity at the end. (Pass `--topo-cache-dir data/.topo_cache_v6` to stream large corpora straight to VRAM in low RAM. To warm-start instead of training fresh, add `--init-pt data/nnue_v6_256_g12w_l74.pt` with a lower `--lr`, e.g. `1e-4`. For mixed-depth datasets, pass `--data-weights` and `--file-lambdas` in the same order as `--data`.)

2. **Benchmark at both equal depth and equal-time-equivalent** (never promote on `val_loss` alone; prefer `--calibrate-ms 10` over `--time-ms 10` for full-CPU, zero-jitter runs, and `--gauntlet` when screening multiple candidates against the champion):
   ```bash
   .venv/bin/python -u train/tournament.py \
     data/nnue_v6_256_g12w_l74.bin data/cand1.bin data/cand2.bin \
     --games 200 --depth 4 --gauntlet --workers 20

   .venv/bin/python -u train/tournament.py \
     data/nnue_v6_256_g12w_l74.bin data/cand1.bin data/cand2.bin \
     --games 400 --depth 20 --calibrate-ms 10 --gauntlet
   ```

3. **Promote if stronger:**
   - Move used `collector_data/approved/*` files into an archive folder (e.g. `data/gen11_approved/` — keep separate instead of `cat`-ing).
   - Publish a new GitHub Release (e.g. `nnue-g11`) with the new `.bin` and its SHA-256 (`sha256sum data/nnue_v6_384_g11_l55.bin`).
   - Restart `collector_server.py` (and the live `snake` server) pointing at the new `--nnue` file; contributors download the new release asset and resume.

## `.bin` File Naming Conventions

Both self-play data shards and exported NNUE weights live in `data/` (gitignored).

### Self-play data shards — `gen<N>_<net>[_eg<L>]_<dD>_<games>[_v2].bin`

Example: `gen10_v6s_eg25_d6_5000_v2.bin`

| Token | Meaning |
| --- | --- |
| `gen10` | Self-play **generation 10** (incremented each wave as stronger nets replace older ones; `gen0` used HCE). |
| `v6s` | Generator network architecture (`v2`–`v6` = `SNN2`–`SNN6`). Trailing **`s`** means **"small" `FT=256`** (`nnue_v6_256_g9_l55.bin`); no `s` (`v4`–`v6`) means `FT=384`. |
| `eg25` | Optional **endgame curriculum** — food spawning is boosted until a snake reaches length ≥ 32, and positions are only recorded once `max_len >= 25`. |
| `d4` / `d6` | Fixed search **depth** per move (`eg25_25k` without `dD` defaulted to `d4`). |
| `25k` / `5000` | Number of games generated (`25k` = 25,000 games). |
| `_v2` | Binary record format **`TRV2`** (192 B/position, includes per-cell tail-vacate countdowns). Files without `_v2` (`gen0`–`gen6`) are legacy **`TRV1`** (64 B/position). |

### Model weights — `nnue_<arch>[_<ft>]_g<N>_<tag>.{bin,pt}`

Example: `nnue_v6_256_g12w_l74.bin` (`.bin` = quantized C engine weights; `.pt` = PyTorch checkpoint)

| Token | Meaning |
| --- | --- |
| `v6` | NNUE architecture version (`v1`–`v8` = `SNN1`–`SNN8`). |
| `384` / `256` | Feature transformer width (`FT` size). |
| `g10` | Trained on `TRV2` data up through generation `10` (`gen7`–`gen10`). |
| `l55` | `--lambda-eval 0.55` (loss blend: 55% search score, 45% final game outcome). Other tags: `pure` (`lambda=0.0`), `ws` (warm-start), `pflam` (per-file lambdas), `dw` (data weights), `reg` (regularization test), `e14` (14 epochs). |

