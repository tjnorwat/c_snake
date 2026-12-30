# Contributing Compute to `c_snake`

Thank you for helping train the **Battlesnake Duels NNUE** engine! This guide explains what your machine is actually contributing to, what runs on your PC, and how to get started.

## What You Are Contributing To

`c_snake` is a C23 Battlesnake Duels engine (2 snakes, 11×11 standard rules, no hazards or wrapping). Instead of relying purely on hand-crafted scoring rules, it evaluates positions with a learned **NNUE** (Efficiently Updatable Neural Network, modeled after Stockfish's architecture).

Training a stronger network runs in generations:

1. **Self-play & cross-play generation (CPU-bound — this is where you help):** The current best NNUE plays thousands of Battlesnake Duels against itself and pooled previous checkpoints (including seeded long endgames reaching 30–40+ length).
2. **Position capture:** Each played game writes compact 192-byte `TRV2` records containing the board state, tail-vacate countdowns, search score, and final game outcome.
3. **Training & promotion (host GPU):** The host trains the next NNUE generation on the combined corpus and only promotes it if it beats the previous model at both equal depth and equal time.

GPU training is already fast; **generating high-depth self-play games (`depth 6+`) and long endgame rollouts is the bottleneck**. Every shard your CPU produces directly expands the training data for the next generation of the snake.

## What Runs on Your PC (and Safety)

- **Only what's needed:** the compiled `./selfplay` C binary, `train/contributor_worker.py`, `train/run_selfplay.py`, and small NNUE weights files cached automatically in `data/` (e.g. `859 KB` for `SNN6-256`, `1.2 MB` for `SNN6-384`, `551 KB` for `SNN9-256`, `642 KB` for `SN10-256`, or `476 KB` for `SNN8-256`).
- **No heavy dependencies:** contributor scripts use **only the Python 3 standard library** — no PyTorch, no NumPy, no `.venv`, and no `cjson`.
- **Low RAM footprint:** single-threaded `selfplay` workers use a `16 MB` transposition table each (`32 MB` total with dual TT slots during cross-play).
- **No arbitrary code execution:** your worker only pulls numeric job parameters (and optionally a validated `BSLD` endgame seed pack) and uploads gzipped `TRV2` game data.
- **Bit-exact cross-CPU verification:** AVX-512, AVX2, and scalar builds produce **identical** `TRV2` shards (same SHA-256). The host verifies uploads by checking your token, file/eval SHA-256, structural bounds, and deterministically replaying `game_id=0` (or `game_id=0..1` for cross-play shards when worker 0 ran `>= 2` games) before promoting anything into training.

## Prerequisites

- **OS:** Linux (or WSL2 on Windows)
- **Tools:** `git`, `make`, `gcc` 14+ (for `-std=c23`), `python3` 3.10+
- **Optional:** `curl` for quick connectivity checks

> If your distro ships GCC 13 (without `-std=c23`), you can temporarily override `CFLAGS_COMMON` when building `selfplay`, e.g. replacing `-std=c23` with `-std=c2x`.

## Quick Start

Run all commands from the repository root.

### 1. Clone the Repository

```bash
git clone https://github.com/tjnorwat/c_snake.git
cd c_snake
```

### 2. Build `selfplay`

```bash
# Recommended: auto-detects AVX-512 or AVX2 for your CPU
make selfplay

# Alternative: portable AVX2 binary (no AVX-512 required)
make selfplay ARCH=x86-64-v3

# Fallback: baseline scalar x86-64
make selfplay ARCH=x86-64
```

You do **not** need to run `make server`, `make test`, or install `cjson` to contribute.

### 3. Get the Active NNUE Weights File (Automatic)

The contributor worker automatically downloads the active `.bin` weights from the collector's `/eval` endpoint (and any pooled cross-play opponent weights from `/eval/<sha256>`), caching them in `data/` with SHA-256 verification and seamlessly fetching updates whenever the host advances to a new generation.

If you prefer to download manually (or pass `--no-auto-update`), grab the active `.bin` from the GitHub Release (`https://github.com/tjnorwat/c_snake/releases/tag/nnue-g12`) into `data/` and verify its SHA-256 against `curl https://<HOST>/collector/status`.

### 4. Check Collector Connectivity

```bash
curl http://<HOST_IP>:8780/status
```

Verify that `eval_name` and `eval_sha256` match your local file in `data/`.

### 5. Run a Dry Run

Test your build and connection without uploading anything:

```bash
python3 train/contributor_worker.py \
  --server https://<HOST>/collector \
  --token <YOUR_TOKEN> \
  --workers 4 \
  --games 20 \
  --dry-run
```

> Note: `--dry-run` still requests a job spec from `/job` to confirm your token and download/verify the active eval, which advances the collector's seed counter harmlessly.

### 6. Start Contributing

Run one job and upload the compressed `TRV2` shard:

```bash
export BS_CONTRIBUTOR_TOKEN="<YOUR_TOKEN>"
python3 train/contributor_worker.py \
  --server https://<HOST>/collector \
  --workers 4 \
  --jobs 1
```

Key flags:
- `--workers N`: parallel `./selfplay` processes (defaults to half your CPU threads).
- `--games N`: override the server's default job size (`0` uses the server spec).
- `--jobs 0`: loop continuously until the collector reaches `--max-jobs` (HTTP `410`, graceful exit) or you stop it with `Ctrl+C`.
- `--nnue PATH` / `--eval-dir DIR` / `--no-auto-update`: optional overrides for local weights caching.

## How a Job Flows

1. Worker calls `GET /job` with `X-Contributor-Token` and checks its local weights against `eval_sha256` (auto-downloading `GET /eval` and verifying SHA-256 if missing or outdated).
2. If the job specifies a cross-play opponent (`eval_b_sha256`), the worker downloads and caches it from `GET /eval/<sha256>` (SHA-256 verified) and passes `--nnue-b` to `selfplay`.
3. If the job sets `has_seed_pack: true` (e.g. when `--seed-pack-pct` is configured), the worker downloads `GET /seed-pack` into a temp directory for that job and verifies its SHA-256.
4. Worker runs `train/run_selfplay.py` → `./selfplay`, compresses the resulting `TRV2` shard with gzip, and uploads it to `POST /upload`.
5. Collector saves the shard under `collector_data/quarantine/<name>/` (never directly into training).
6. Host runs `train/verify_shard.py --promote`, which re-checks SHA-256, structural bounds, and deterministically replays `game_id=0` (or `game_id=0..1` for cross-play shards when worker 0 ran `>= 2` games) before moving the shard into `collector_data/approved/`.

## Security Note

`collector_server.py` serves plain HTTP, which is fine for testing on a trusted LAN. When accepting contributions over the internet, wrap it behind HTTPS or a private mesh VPN (e.g., Tailscale, Caddy, or nginx) so contributor tokens are not sent in plaintext.

## Troubleshooting

- **`local --nnue SHA256 ... != collector ...` / HTTP `409`**: you have an outdated or wrong `.bin` file; check `curl http://<HOST_IP>:8780/status` for `eval_name` and `eval_sha256`.
- **HTTP `403 invalid contributor token`**: check `--token` / `BS_CONTRIBUTOR_TOKEN` against the host's `tokens.json`.
- **Connection refused / timeout**: confirm the host started `collector_server.py` with `--host 0.0.0.0` (not the default `127.0.0.1`) and allows TCP port `8780` through its firewall.
- **`unrecognized command-line option '-std=c23'`**: upgrade to GCC 14+ or change `-std=c23` to `-std=c2x` in `Makefile` (GCC 13).
- **No AVX-512 on your CPU**: `make selfplay` handles this automatically on the build machine, or pass `ARCH=x86-64-v3` for a portable AVX2 build.
