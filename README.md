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
     --nnue data/nnue_v6_384_g10_l55.bin \
     --tokens tokens.json \
     --job-games 200 \
     --depth 4
   ```
   For production data collection, switch to your target settings (e.g. `--job-games 2000 --depth 6`, and optionally `--seed-pack data/your_seeds.bin`).
3. Verify and promote quarantined uploads:
   ```bash
   .venv/bin/python train/verify_shard.py \
     --nnue data/nnue_v6_384_g10_l55.bin \
     --promote
   ```
   If the collector was configured with `--seed-pack`, pass the same `--seed-pack` path to `verify_shard.py`.
