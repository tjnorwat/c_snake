# Experiments & Active Engine Configuration

Tracks everything **currently active** in the Battlesnake Duels engine (`search` + `NNUE`), every experiment **kept**, and every experiment **tested & rejected/reverted**, so we never re-run dead ends or lose track of what drove Elo gains.

*(See [AGENTS.md](AGENTS.md) for engine invariants & baseline commands, and [README.md](README.md) for distributed collector & naming conventions.)*

---

## Currently Active Production Configuration

- **Binary defaults** ([main.c](main.c)):
  - Evaluator: **`SN14-256`** (`data/nnue_v14_256_g13all_l74.bin`, `1,339,712` B) — promoted from `SN12-256` (`data/nnue_v12_256_g13all_l74.bin`, `899,176` B)
  - Search budget: `--time-ms 300`, `--depth 32` (raised from `20`), `--threads 20` (Lazy SMP), `--contempt 80` (live server only; `search.c` global default stays `0` for `arena`/`selfplay`/tests)
  - Live logging: `logs/live_games/` (`live_games.jsonl`, `live_games.bin` `TRV2`, `live_seeds.bin` `BSLD`)
- **Active `SEARCH_DEFAULT_FLAGS` = `0x1FE8`** ([search.h](search.h), [search.c](search.c)) — all 100% exact minimax:
  - `SEARCH_ASPIRATION` (`1<<3`) + `SEARCH_ASP_TIGHT` (`1<<8`, `init_delta=5` from `d>=3`)
  - `SEARCH_TT_REUSE` (`1<<5`, `O(1)` `tt_gen++`; hard-clears on evaluator/extension/contempt switch)
  - `SEARCH_H2H_ORDER` (`1<<6`, promotes head-to-head square when opponent is strictly longer)
  - `SEARCH_ROOT_FL_CUT` (`1<<7`, enables root first-line Black cutoff when `alpha > -SCORE_INF`)
  - `SEARCH_MIN_BETA` (`1<<9`, passes `min(beta, worst)` into Black replies)
  - `SEARCH_ROOT_PVS` (`1<<10`, null-window PVS at root for `wi > 0`)
  - `SEARCH_INNER_PVS` (`1<<11`, null-window PVS inside `maximin_ex` for `wi > 0 && child_depth >= 1`)
  - `SEARCH_SMP_DIVERSE` (`1<<12`, helper threads `tid > 0` rotate non-TT/non-killer moves across all plies and diversify aspiration deltas `{5, 12, 22, 35}`)
- **Active Transposition Table** ([search.c](search.c)):
  - **2-way depth-preferred cluster** (`struct tt_bucket`, 32 B: `slot[0]` depth-preferred, `slot[1]` always-replace), lockless XOR-keyed `_Atomic u64` entries
  - `TT_DEFAULT_SIZE = 1u<<19` buckets (**16 MB**, `1M` entries) for `threads < 4`
  - `TT_SMP_SIZE = 1u<<21` buckets (**64 MB**, `4M` entries, matched to Ryzen 9 9900X's 64 MiB L3) for `threads >= 4`
- **Active NNUE Architecture (`SN14-256` / `SN14s`)** ([nnue.h](nnue.h), [nnue.c](nnue.c), [train/train_nnue_v12.py](train/train_nnue_v12.py)):
  - **Frontend (`2,280` binary features/perspective)**: `SNN6` (`0..1231`) + incremental `us_tail`/`them_tail` (`1232..1473`) + leaf own/opp tail `(dx, dy, manhattan)` (`1474..1599`) + leaf `7×7` vacate-time thermometer `vac==1, <=4, <=10, <=20` (`1600..1795`) + leaf full-board `us/them × (vac<=4, vac<=10)` (`1796..2279`).
  - **Backend**: shared FT (`2280 → 256`, `i8` on disk, `FT_CLAMP=0.40`, `|w_q| <= 50`) → `u8` `(lo*hi)>>7` pairwise (`256 → 128×2 = 256`) → `PSQT[22]` linear shortcut (`i32`, transposed at load) → **`22` phase stacks** (`11` total-len bins `(w+b-6)/8` splitting `62–69, 70–77, 78–85, 86+`, × `{connected, tv_separated}`) → **`256 → 64`** (`CReLU ⊕ SqrCReLU = 128`) → **`64`** (`h1` skip `⊕ h2 = 128`) → `1` (AVX-512 VNNI `dpbusd`).
  - **Leaf optimizations** (verified `AVX-512 VNNI == AVX2 == scalar == Python`, `max_abs_diff=0`): `rows11_pad` 11-bit rank extraction + `NNUE_WIN_WALL_MASK[121]` + `ctzll` emit (shared with `SNN2`–`SN14`), fused `compute_v6_topo_and_vac_state` (`vac_at[1..20]`), shared per-position `nnue_v12_rows`, AVX-512 `k+=4` `vpaddb` pairs (guarded by `net->v12_ft_le63`), and 4-way horizontal vector reduce in `eval_v8s_head_avx512` / `eval_v11s_head_avx512`.
  - **Quantization**: `QA=127`, `QB=64`, `EVAL_SCALE=400`.
  - **Prior champions**: `SN12-256` (`32×32, 16b`, `899 KB`) and `SNN6-256` (`1,232` features, `879 KB`) kept for reference and `gen14` cross-play.

---

## Live Games Snapshot (Battlesnake Duels)

- `logs/live_games/live_games.jsonl`: **49 games** (**46 real** excluding 3 `Opponent 1` test games): **24W–10D–12L (63.0%)**, `15,543` `TRV2` records.
- **Key diagnostic findings**:
  - Real top-10 games routinely run far past `SNN6`'s `w+b >= 62` top bucket (`Big Rino`: 761t `56+55=111`, `UwuTek`: 658t `52+55=107`, `Odidev` losses: `36+50=86` and `34+42=76`, `Pea Eater` loss: `34+49=83`, `Odiodin` loss: `34+47=81`).
  - Classic failure mode in the first batch of losses (`Odidev`, `Stroopwafel 🧇`, `UwuTek`, `Odiodin`): holding a `+112` to `+649` lead before entering an edge/pocket and collapsing in `2–17` turns once sealed off.
  - 5 of 6 new losses also fell behind early (`t=5–27` to `-148`..`-214`) before getting squeezed in long endgames.
  - `Tensor Terror` (80t, `11v10`) died right after `t=79` (`score=+230`, `W=(6,4)` with 3 open exits, `B=(7,9)`) — suspect server timeout/stall/log anomaly to check in server stdout.

---

## Search Experiments

### Kept
| Change | Verification | Result |
| --- | --- | --- |
| Baseline `0x7E8` (`asp+asp_tight+tt_reuse+h2h+root_fl_cut+min_beta+root_pvs`) | `45` pos exact vs `0x0`; `400g` `10ms` vs `0x28` | `d=4` `1.48×`, `d=6` `2.32×`, `d=8` `3.84×` (`0` mm); `52.38%` (`+16.5 Elo`) |
| **`SEARCH_INNER_PVS`** (`1<<11`) | `80` live pos (`40 mid + 40 end`) `d=10` exact vs `0x7E8`; `400g` `5ms` arena | `0/80` mm; `35,481` vs `36,880` n/pos (**`1.039×`**, `1,732 vs 1,814 ms` = **`1.047×`**); `50.75%` (`+5.2 Elo`, `1.06M vs 1.05M nps`) |
| **2-way depth-preferred TT, `64 MB` SMP** (down from `512 MB` single-slot) | `20` threads, `300 ms`, 6 live turning points | `17.5–20.7M` → **`18.3–23.4M nps`** (`+32%` on `Odidev1_t493`, `d=18→19`; `UwuTek1_t298` `d=15→16`) |
| **`SEARCH_SMP_DIVERSE`** (`1<<12`, all plies + aspiration `{5,12,22,35}`) | `40` live pos (`20t`, `150 ms`); 6 turning points (`20t`, `300 ms`) | Avg depth **`13.82 → 14.40`** (`mid 12.40→12.65`, **`end 15.25→16.15` = `+0.90` ply**); turning points total **`93 → 99` plies** (`+1.00` avg) |
| **Default `--depth 32`** (up from `20`) | `20t`, `300 ms` `Odidev1_t493` | Endgames were already hitting the `d=20` ceiling inside `300 ms` |

### Rejected / Left Off
| Change | Result | Why Rejected / Left Off |
| --- | --- | --- |
| Global `resp_b[w_sq]` response ordering | `0.895×` before `tt_b`, `0.975×` after `tt_b` (`d=10`, `80` live pos) | Unrelated plies overwrite `resp_b[w_sq]`; `killer_b[ply]` is stronger |
| History malus (`-depth²` on non-cutoff moves) | `0.993×` (`d=10`, `80` live pos) | Slight slowdown vs positive-only `depth²` |
| `SEARCH_TACTICAL_EXT` (`1<<0`) | Left off (earlier fixed-depth & `300ms` tests) | Added branching cost in tactical nodes |
| `SEARCH_CORRIDOR_EXT` (`1<<1`) | `400g` `5ms`: `53W–298D–49L` (`50.50%`, `+3.5 Elo`) | Noise-level vs `0x1FE8` |
| `SEARCH_CORRIDOR_BOTH_EXT` (`1<<2`) | `400g` `5ms`: `57W–295D–48L` (`+7.8`); fresh `800g` `5ms`: `102W–580D–118L` (`-6.9`); **`1,200g` combined: `159W–875D–166L` (`49.71%`, `-2.0 Elo`)** | Confirmed null / slightly negative; left off |
| `SEARCH_NASH_ROOT` (`1<<4`) | Left off | Disables alpha-beta at root; too expensive |
| `SEARCH_TAC_ORDER`, `SEARCH_RESP_KILLER`, `MTD(f)` | Left off (earlier tests) | Did not beat exact minimax baseline |
| Branchy zero-chunk skipping in `a0` | Rejected | `a0` chunks are ~100% non-zero in trained nets |

---

## NNUE Architecture History (`SNN1`–`SNN10`)

| Arch | Features | FT | Buckets | Quant / Head | Size (`FT=256 / 384`) | Status / Notes |
| --- | ---: | --- | ---: | --- | --- | --- |
| `SNN1` | `940` global | `256` | `8` | `i16` FT, SCReLU `512→32→32→1` | `623 KB` | Initial baseline |
| `SNN2` | `1,312` (`+7×7` & rel) | `256` | `8` | `i16` FT, pairwise `256→32→32→1` | `748 KB` | Added head-centered window |
| `SNN3` | `1,126` (therm + reach/Vor) | `256` | `8` | `i16` FT, pairwise | `653 KB` | Added topology BFS |
| `SNN4` | `1,188` (`+exits/h2h/food BFS`) | `384` | `8` | `i16` FT, `PSQT[8]`, `CReLU+SqrCReLU`, `h1` skip | `1.07 MB` | `gen7` |
| `SNN5`/`5s` | `1,267` (`+vacate/tail BFS`) | `256`/`384` | `8` | Same as `SNN4` | `774 KB` / `1.13 MB` | `v5_384_ws_l55` beat `v4_g7_l40` (`59.88%`, `+69.5 Elo`) |
| **`SNN6`/`6s`** | `1,232` (fused single-wave BFS + parity + opp-tail) | **`256`**/`384` | `16` | `i16` FT (runtime `i8`), `PSQT[16]`, `CReLU+SqrCReLU`, `h1` skip | **`879 KB`** / `1.26 MB` | **Active champion (`g12w_l74`)**; `1.41–1.43M nps` (`10ms` arena `w=8`) |
| `SNN7`/`7s` | `1,285` (`+split-chamber/starve`) | `256`/`384` | `10` | Same as `SNN6` | `816 KB` / `1.19 MB` | Slower BFS (`1,004 ns` leaf vs `950 ns` `SNN6`) |
| `SNN8`/`8s` | `1,285` (`SNN7` features) | `256`/`384` | `10` | `i8` FT on disk, `u8` `(lo*hi)>>7` VNNI `dpbusd` head | `487 KB` / `692 KB` | Head was `1.53×` faster (`71.0 vs 108.7 ns`), trailed `SNN6-256` (`-19.1 Elo` in `g11` 10ms) due to `SNN7` BFS overhead |
| `SNN9`/`9s` | `1,232` (`SNN6` features) | `256`/`384` | `16` | `i8` FT on disk, `u8` `(lo*hi)>>7` VNNI `dpbusd` head | `564 KB` / `—` | Implemented + 3-ISA bit-exact (`max_abs_diff=0`); `+2.3–3.0%` faster than `SNN6-256`, tied Elo (`g12w_l74`: `d4` `+10.4`, `cal10` `-11.3`, `live>=62` `-5.2`) |
| `SN10`/`10s` | `1,232` (`SNN6` features) | `256`/`384` | `22` | `SNN9` + split upper bins (`62–69`, `70–77`, `78–85`, `86+`) × `{conn, sep}` | `657 KB` / `—` | Implemented + 3-ISA bit-exact (`max_abs_diff=0`); crushed `SNN9` on endgame data (`+37.1` `d4`, `+13.0` H2H `live>=62`), tied `SNN6-256` with `eg_lam=0.55` |

---

## Promotion & Tournament History (Key Benchmarks)

- **`gen12` gauntlet** (`83.51M` `TRV2` pos `gen7–gen12`, recency/depth weighted, `gen12` `lambda=0.74`, anchored `g11w_l72 = 0`):
  - `v6_256_g12w_l74`: `d4` `+12.1` (`51.75%`), `cal10` **`+13.9`** (`52.00%`), fresh-seed `16k` `400g` `44W–325D–31L` (`51.62%`, `+11.3 Elo`; `1,000g` combined `51.80%`, `+12.5 Elo`).
  - `v6_384_g12w_l74`: `d4` `+10.4`, `cal10` `+6.1`.
  - `v6_256_g12s_l74` (`gen9–12` sliding): `d4` `+3.5`, `cal10` `+6.1`.
  - `v8_256_g12w_l74`: `d4` `-15.5`, `cal10` `+2.6`.
- **`gen11` equal-time finals** (`10 ms`, `400g/pair`, `w=8`, anchored `g10_l55 = 0`):
  - `v6_256_g11w_l72` **`+42.4`** (`1.42M nps`), `v8_256_g11w_l72` `+32.9` (`1.32M nps`), `v6_384_g11w_l72` `+27.4` (`1.21M nps`).
- **Prior promotions**: `v6_384_g10_l55` vs `v8_256_g10_l55` `+16.5`; `v6_256_g9_l55` vs `v6_384_g8_l55` `+34.0`; `v6_384_g8_l70` vs `v5_384_ws_l55` `+35.7`; `v5_384_ws_l55` vs `v4_g7_l40` `+69.5`.

---

## Completed Wave Results (Options 1, 2, 3)

### Option 1 — `SEARCH_CORRIDOR_BOTH_EXT` (`0x1FEC` vs `0x1FE8`, `5 ms`, 20 shards)
- Fresh `800g`: `102W–580D–118L` (`49.00%`, `-6.9 Elo`, `1.05M vs 1.05M nps`)
- `1,200g` combined (with prior `400g`): `159W–875D–166L` (**`49.71%`**, **`-2.0 Elo`**) → **left off**.

### Option 2 — `SNN9-256` (`data/nnue_v9_256_g12w_l74.bin`, `563,816` B, `16` buckets, `i8` FT + `u8` VNNI `dpbusd`)
- Trained on `gen7–gen12` (`83.51M` `TRV2` pos, same recency weights & lambdas as `g12w_l74`, `12` ep, `val_loss=0.59312`, `max_abs_diff=0`, AVX-512/AVX2/scalar bit-exact).
- Throughput: `arena --bench` `1.705M` vs `1.659M nps` (**`+2.8%`**); `cal10` in-game `1.045M` vs `1.015M nps` (`+3.0%`).
- vs `nnue_v6_256_g12w_l74`:
  - `d=4` (`400g`): `83W–246D–71L` (`51.50%`, **`+10.4 Elo`**)
  - `cal10` (`400g`): `36W–315D–49L` (`48.38%`, `-11.3 Elo`)
  - `live_seeds >= 62` (`400g`, `seed_arena`): `191W–12D–197L` (`49.25%`, `-5.2 Elo`, `avg_turns=75.9`)
  - `live_games.bin` calibration (`15,543` pos; `2,148` with `w+b>=62`): `all_bce 0.5684 → 0.5660`, `eg62_bce 0.3806 → 0.3558`.
- **Result**: parity in Elo (`-0.4` on `d4+cal10`), `+2.8%` faster, `36%` smaller. Kept `g12w_l74` active until a clear Elo win clears promotion.

### Option 3 — `gen13_eg_d10` Endgame Rollouts + `SN10-256` (`22` buckets) + Endgame Boost/Lambda
- Seed pack (`data/eg_seedpack_g13.bin`): `15,748` seeds (`14,000` food-boosted `d=4` self-play + `1,748` `live_seeds.bin` `w+b>=46`; `w+b>=50`: `13,408`, `>=62`: `6,539`, `>=78`: `1,081`, `>=86`: `202`).
- Rollouts (`data/gen13_eg_d10/`, `12` shards, `d=10`, `9m16s`): **`860,831` `TRV2` pos** (`84.6%` `w+b>=62`, `51.2%` `>=78`, `36.5%` `>=86`, `16.4%` `>=102`), cached in `data/.topo_cache_v6`.
- Trained (`84.38M` pos, `gen13_eg_d10` `w=2.5`, `eg_min=56`, `eg_boost=1.4`, `eg_lam=0.55`, `12` ep, `max_abs_diff=0` for both):
  - `nnue_v9_256_g13_eg` (`563,816` B, `16` buckets, `val_loss=0.59040`): `d4` (`400g`) `-20.7 Elo` (`68W–240D–92L`), `cal10` (`400g`) `0.0` (`42W–316D–42L`, `19,523` n/mv after high bench variance), `live>=62` (`400g`) `-14.8 Elo` (`185W–13D–202L`).
  - `nnue_v10_256_g13_eg` (`656,768` B, **`22` buckets**, `val_loss=0.59040`):
    - `d4` (`400g`): **`+16.4 Elo`** (`76W–267D–57L`, `52.38%`) — **`+37.1 Elo` above `v9_g13_eg`**
    - `cal10` (`400g`): `-6.1 Elo` (`34W–325D–41L`, `49.12%`, **`1.12M vs 1.03M nps`**)
    - `5ms` (`800g`): `-2.6 Elo` (`92W–610D–98L`, `49.62% ± 3.46%`, **`1.08M vs 1.06M nps`**)
    - `live>=62` (`400g`): vs `v6_g12w` `+0.9 Elo` (`196W–9D–195L`); **H2H vs `v9_g13_eg` `+13.0 Elo` (`204W–7D–189L`, `51.88%`)**
    - `eg70>=70` (`400g`): `-6.9 Elo` (`191W–10D–199L`, `49.00%`)
    - Combined vs `v6_g12w` across `2,400g`: `589W–1,221D–590L` (**`49.98%`, `-0.1 Elo`**).
  - `live_games.bin` calibration (`eg62_bce`): `0.3806` (`v6_g12w`) → `0.3450` (`v10_g13_eg`) / `0.3340` (`v9_g13_eg`).
- **`nnue_v10_256_g13_l74`** (`SN10-256`, `656,768` B, **`22` buckets**, `gen13_eg_d10` `w=2.5, lam=0.80`, **no** `--endgame-lambda` cap, `--endgame-boost 1.0`, `14m27s`, `val_loss=0.59153`, `max_abs_diff=0`):
  - `d=4` (`400g`): `64W–278D–58L` (`50.75%`, `+5.2 Elo`, `916K vs 918K nps`)
  - `cal10` (`400g`): `44W–311D–45L` (`49.88%`, `-0.9 Elo`, `1.040M vs 1.029M nps`)
  - `5ms` (`800g`): `81W–625D–94L` (`49.19% ± 3.46%`, `-5.6 Elo`, `1.05M vs 1.04M nps`)
  - `live_seeds >= 62` (`400g` + fresh `800g` = `1,200g`): `207W–9D–184L` (`+20.0`) + `374W–24D–402L` (`-12.2`) = `581W–33D–586L` (`49.79%`, `-1.5 Elo`)
  - `eg62 >= 62` (`800g` fresh): `392W–27D–381L` (`50.69%`, `+4.8 Elo`)
  - `eg70 >= 70` (`400g`): `198W–10D–192L` (`50.75%`, `+5.2 Elo`)
  - **Combined endgame (`2,400g`)**: `1,171W–70D–1,159L` (`50.25% ± 2.00%`, `+1.7 Elo`)
  - **Grand total vs `v6_g12w_l74` (`4,000g`)**: `1,360W–1,284D–1,356L` (**`50.05%`, `+0.3 Elo`**)
  - H2H `live>=62` (`400g`) vs `v10_g13_eg`: `190W–10D–200L` (`48.75%`, `-8.7 Elo`)
  - `live_games.bin` calibration: `all_bce=0.5648`, `eg62_bce=0.3595` (vs `v6_g12w` `0.5684` / `0.3806`, `v10_g13_eg` `0.5633` / `0.3450`).
- **Key conclusion**: across `SNN9-256`, `SN10-256` (`eg_lam=0.55`), and `SN10-256` (`l74`), **all variants landed within `±2 Elo` of `v6_g12w_l74`** — showing we've plateaued on the `SNN6` handcrafted-feature + shallow-MLP (`32→32→1`) + `d=4/6` corpus regime. Note: `SN10-256` clearly outperformed `SNN9-256` when fed extra endgame data (`+37.1` `d4`, `+13.0` H2H `live>=62`), and `eg62_bce` dropped sharply (`0.3806 → 0.3450/0.3595`), so `SN10-256` is the better foundation for a true full-scale `gen13` data wave or architectural leap.
- **Active champion unchanged**: `data/nnue_v6_256_g12w_l74.bin` (paired with the new exact search upgrades `SEARCH_DEFAULT_FLAGS = 0x1FE8`, 2-way `64 MB` SMP TT, and `--depth 32`).

### True Cross-Play Collector Upgrade (Used for `gen13`, Updated with `--max-jobs` Completion Tracking)
- `selfplay.c` + `train/run_selfplay.py`: added `--nnue-b PATH` (alternates white/black by `game_id & 1`, dual TT slots `0`/`1`, always labels `score` from primary `--nnue` in white's view).
- `train/collector_server.py`: added `--nnue-pool PATH[:WEIGHT] ...` (GCD-reduced exact weighted schedule + `GET /eval/<sha256>`), `--seed-pack-pct N`, and `wave_jobs_completed` (so aborted/Ctrl+C/`--dry-run` jobs never burn `--max-jobs`; backwards-compatible `state.json` migration).
- `train/contributor_worker.py` & `train/verify_shard.py`: auto-fetch & SHA-cache pooled opponents via `/eval/<sha256>`; `verify_shard.py --nnue-pool ...` replays both `game_id=0` and `1` for cross-play shards (when `worker 0` ran `>= 2` games).
- Verified end-to-end: `make tools` + `make test` (`34/34`), localhost 4-job wave (`4 passed, 0 failed`), and aborted-job `--max-jobs` test (`PASS 1–5`).

---

## `gen13` Full Wave (`28.09M` `d=8/10` Cross-Play) + 2×2 `g13all × lambda × SN11`

### Data & Critical Bug Fix (`selfplay.c`)
- **`data/gen13_approved/`**: `218` shards, **`28,089,123` `TRV2` pos** (`109,000` games, `5.39 GB`, `0` bad shards), `d=8 / depth_hi=10 / depth_hi_len=30`, `open_noise_turns=6, open_eps=0.30, mid_eps=0.0`.
  - Mix: `self` (`g12w_l74`) `14.96M` (`53.3%`), `g11w_l72` `6.91M` (`24.6%`), `g10_l55` `6.22M` (`22.1%`); `seed_pack` (`15%` jobs) `919,621` pos (`85.8%` `w+b>=62`).
  - Length jump vs `gen12`: `med=38, p90=72, p99=108, max=122`, **`w+b>=62`: `5.10M` (`18.1%`)** (even non-seed alone: `med=37, p90=69, p99=104, 4.31M >=62`).
- **Bug caught via `-70 Elo` `d=4` crash**: `selfplay.c` line `371` had `swap_colors ? -b_score : w_score`, double-negating `b_score` because `sim_pick_move(gs, 1, ...)` in `sim.h` already returns white's view. All `109` cross-play shards had `odd`-game `corr(score, outcome) ≈ -0.22` (`6,566,875` rows flipped). `self` (`109` shards) and `gen7–12` + `eg_d10` were clean.
  - **Fix**: changed `selfplay.c` to `swap_colors ? b_score : w_score`, rebuilt `make tools`, passed `make test` (`34/34`), verified positive even/odd correlations (`+0.139/+0.194`). *(Rebuild `./selfplay` on server/contributors before `gen14` cross-play.)*
  - **Repair**: built `data/gen13_fixed/` (`109` self-play shards hardlinked, `109` cross-play shards negated on odd `game_id`; raw `data/gen13_approved/` untouched), verified `bad=0` across all `218` shards (`g11: +0.240/+0.247`, `self: +0.223/+0.224`, `g10: +0.234/+0.237`). `val_loss` immediately dropped `-0.028` (`0.6067 → 0.5784`).
- Also lowered init/`searchsorted` VRAM spikes in `train/train_nnue_v6.py` & `train/train_nnue_v9.py` (chunked `8M` `uint8`/in-place + `int32` `order_t`, saving `~2.9 GiB`) so `112.46M` pos (`344` files) streams straight to VRAM in `9.6s` (`9,975 MiB`, `1.32 GiB` spare on RTX 5080).

### `gen13` Suite (`data/gen13_fixed/`, `12` ep, all `max_abs_diff=0`, anchored `g12w_l74 = 0.0`)
- Weights: `g9=0.20/0.55, g10=0.30/0.55, g11=0.50/0.72, g12=0.70/0.74, eg_d10=2.00/0.80, g13=1.00/0.78` (`g13s`: `g11–13 + eg_d10`).
| Model | Corpus | `val_loss` | `d=4` (`400g`) | `cal10` (`1,200g`) | `16k` (`400g`) | `live>=62` (`800g`) | `eg>=70` (`800g`) | Combined | `live_games.bin` BCE (`all / eg>=62 / eg>=70`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v6_256_g12w_l74` (champ) | `gen7–12` (`83.5M`) | — | `+0.0` | `+0.0` | `+0.0` | `+0.0` | `+0.0` | — | `0.5684 / 0.3806 / 0.3900` |
| `v6_384_g13w_l78` | `gen9–13` (`101.0M`) | **`0.57819`** | `-27.8` | `-3.8` *(`13.6k/16.7k`)* | `0.0` | `+0.4` *(`13.2k/16k`)* | **`+4.3`** *(`13.2k/16k`)* | `49.53%` (`-3.3`, `3,600g`) | **`0.5595 / 0.3463 / 0.3476`** |
| `v6_256_g13w_l78` | `gen9–13` (`101.0M`) | `0.57842` | `-19.1` | `+6.1` *(`+2–9%` bench jitter)* | `0.0` | `-11.3` | `-9.1` | `49.33%` (`-4.6`, `3,600g`) | `0.5652 / 0.3558 / 0.3731` |
| `v10_256_g13w_l78` (`22b`) | `gen9–13` (`101.0M`) | `0.57845` | `-0.1` | `-16.5` | `-9.5` | **`+3.9`** | `+2.6` | `49.26%` (`-5.1`, `3,600g`) | `0.5609 / 0.3542 / 0.3559` |
| `v6_256_g13s_l78` | `gen11–13` (`83.3M`) | `0.57281` | `-40.0` | `-3.8` | — | `-4.3` | `-8.7` | `48.61%` (`-9.7`, `3,200g`) | `0.5601 / 0.3458 / 0.3542` |

### `SN11` (`SN11s`, Wider `L1=64, L2=64` VNNI Head) + 2×2 `g13all × lambda`
- Added **`SN11`/`SN11s`** (`magic="SN11"`, `v11`, `SNN6` `1,232` features, `FT=256` `i8`, `u8` `(lo*hi)>>7` VNNI `dpbusd`, **`L1=64, L2=64`** with `CReLU+SqrCReLU` `128` and `h1` skip `128`, `16` buckets, **`798,312` B**). Verified **`AVX-512 VNNI == AVX2 == scalar == Python` (`max_abs_diff=0`)** on `512` real `gen13` pos; `make test` `34/34`.
- Idle `arena --bench` throughput: `v6_g12w 1.501M`, `v6_g13all_l74 1.481M`, `v11_l74 1.474M` (`-1.7%`), `v11_l50 1.490M` (`-0.7%`). In-game `5ms`/`16k` NPS on `SN11` ran `~6–9%` lower (`913k–964k` vs `1.01–1.08M`).
- Corpus: full **`gen7–13 + eg_d10`** (`112,464,326` pos, `498,407` games, `344` files), weights `g7=0.12, g8=0.16, g9=0.22, g10=0.32, g11=0.52, g12=0.72, eg_d10=2.00, g13=1.00`. `l74`: `0.40..0.74 (eg10=0.76)`; `l50`: `0.35..0.50 (eg10=0.55)`.
| Model | `val_loss` | `d=4` (`400g`) | `cal10` (`400g`) | `5ms` (`800g`) | `16k` (`1,200g`) | `live>=62` (`800g`) | `eg>=70` (`800g`) | Endgame (`1,600g`) | Grand Total | `live_games.bin` BCE (`all / mid / eg>=62 / eg>=70`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v6_256_g13all_l74` | `0.58109` | **`-7.0`** | **`+8.6`** | **`-2.7`** | **`+4.9`** | `-9.1` | **`+12.2`** | `+1.5` | **`50.23%` (`+1.6`, `4,400g`)** | `0.5615 / 0.6357 / 0.3458 /` **`0.3532`** |
| `v11_256_g13all_l74` (`64→64`) | `0.58088` | `-8.7` | `+0.9` | `-14.7` | `+2.0` | `+9.1` | `+6.1` | **`+7.6`** | `49.99%` (`-0.1`, `4,400g`) | `0.5650 / 0.6365 / 0.3661 / 0.3745` |
| `v11_256_g13all_l50` (`64→64`) | **`0.57473`** | `-17.3` | `+6.9` | `-12.1` | `-10.4` | **`+16.1`** | `-4.8` | `+5.6` | `49.43%` (`-3.9`, `4,400g`) | **`0.5572 / 0.6340 / 0.3454`** `/ 0.3589` |
| `v6_256_g13all_l50` | `0.57500` | `-11.3` | `-13.8` | — | `-9.5` | `-6.9` | `+8.7` | `+0.9` | `49.36%` (`-4.5`, `2,800g`) | `0.5586 / 0.6369 / 0.3561 / 0.3697` |

- **Takeaways**:
  - Keeping `gen7+gen8` helped (`g13all_l74` beat `g13w_l78` across `d=4`, `16k`, endgame, and `live_games.bin` BCE).
  - Lowering `lambda` to `0.50` hurt playing strength on both `SNN6` (`+1.6 → -4.5`) and `SN11` (`-0.1 → -3.9`), despite record `all_bce` (`0.5572`). Keep `l74`.
  - Widening `L1/L2` to `64→64` (`SN11`) beat `32→32` in `val_loss` and endgames (`+7.6` vs `+1.5`), but tied overall (`-0.1`) and trailed at `5ms` (`-14.7`).
  - **Plateau broken by `SN12` below** (every `SNN6` / `SNN9` / `SN10` / `SN11` / `lambda` / corpus variant sat within `±5 Elo` of `g12w_l74`).
- **Active champion unchanged (pending promotion confirmation)**: `data/nnue_v6_256_g12w_l74.bin`.

---

## `SN12` (`SN12s`, Vacate-Time & Tail Spatial Planes — **Breakthrough**)

- **Architecture** ([nnue.h](nnue.h), [nnue.c](nnue.c), [train/train_nnue_v12.py](train/train_nnue_v12.py)):
  - `magic="SN12"`, `version=12`, **`2,280` features/perspective**, `FT=256` `i8` (`FT_CLAMP=0.40`, `|w_q| <= 50`), `u8` `(lo*hi)>>7` VNNI `dpbusd` head (`L1=32, L2=32`), `PSQT[16]`, `16` phase buckets, **`899,176` B** (`878 KB`).
  - Adds **`+1,048` spatial/temporal features** on top of `SNN6` (`0..1231`):
    - Incremental global (`1232..1473`, `+242`, only `2` deltas/move): `us_tail` (`121`), `them_tail` (`121`)
    - Leaf tail vectors (`1474..1599`, `+126`): own-tail & opp-tail `(dx, dy, manhattan)`
    - Leaf `7×7` vacate-time thermometer (`1600..1795`, `+196`): `vac==1`, `1..4`, `1..10`, `1..20`
    - Leaf full-board ownership × vacate-time (`1796..2279`, `+484`): `us_body & vac<=4`, `them_body & vac<=4`, `us_body & vac<=10`, `them_body & vac<=10`
- **Verification**:
  - `make test`: **`34/34` passed** (ASan + UBSan).
  - 3-ISA parity: **`AVX-512 VNNI == AVX2 == scalar == Python` (`max_abs_diff=0`)** on `512` real `gen13` pos.
  - GPU vs NumPy encoder: **bit-for-bit identical**.
  - ASan + UBSan live-game test: **`incremental == refresh == TRV2 vacate path`** across `1,351` states (food, growth, stacked tails).
- **Training** (`data/nnue_v12_256_g13all_l74.bin`, exact same `gen7–13 + eg_d10` `112.46M` pos, `l74` recipe, `seed=42`, `data/.vac_cache_v12/` cached in `13.2s`, `7.08 GiB` host RAM, `9,975 MiB` VRAM, `20m37s`):
  - **`val_loss=0.57975`** vs `SNN6` `0.58109` (**`-0.00134`**, **`6.4×`** larger than `SN11`'s `64→64` gain), `max_abs_diff=0`.
  - Idle `arena --bench`: `1.145M nps` vs `g12w 1.531M` / `g13all 1.510M` (`-25%`, unoptimized — `vac` scans `body_ring` a second time).
- **`live_games.bin` BCE** (`15,543` real Duels pos):
  - `v6_256_g12w_l74`: `all=0.5684  mid<40=0.6372  eg>=62=0.3806  eg>=70=0.3900`
  - `v6_256_g13all_l74`: `all=0.5615  mid<40=0.6357  eg>=62=0.3458  eg>=70=0.3532`
  - **`v12_256_g13all_l74`**: **`all=0.5580  mid<40=0.6348  eg>=62=0.3345  eg>=70=0.3347`** (**`-0.0553`** on `eg>=70`!)
- **3-way RR + endgame results (`max_abs_diff=0`, anchored `g12w_l74 = 0.0`)**:
| Benchmark | `v12_256_g13all_l74` vs `v6_256_g12w_l74` (champ) | `v12_256_g13all_l74` vs `v6_256_g13all_l74` (same `112.5M` data) |
| --- | --- | --- |
| `d=4` (`400g/pair`) | **`88W–256D–56L` (`54.00%`, `+27.8` H2H, `+22.9` RR)** | **`84W–255D–61L` (`52.88%`, `+20.0` H2H, `+24.9` RR)** |
| `nodes=16k` (`800g/pair`) | **`115W–644D–41L` (`54.62% ± 3.45%`, `+32.2` H2H, `+25.8` RR)** | **`120W–608D–72L` (`53.00%`, `+20.9` H2H, `+27.2` RR)** |
| `5 ms` real-time (`800g/pair`, `4,398` vs `5,277/5,603` n/mv) | **`120W–607D–73L` (`52.94%`, `+20.4` H2H, `+21.3` RR)** | **`118W–605D–77L` (`52.56%`, `+17.8` H2H, `+17.0` RR)** |
| `live_seeds >= 62` (`800g`, `16k/16k`) | **`403W–26D–371L` (`52.00%`, `+13.9`)** *(handicapped `12k/16k`: `50.38%`, `+2.6`)* | **`415W–26D–359L` (`53.50%`, `+24.4`)** |
| `eg_seedpack_g13 >= 70` (`800g`, `16k/16k`) | **`390W–24D–386L` (`50.25%`, `+1.7`)** *(handicapped `12k/16k`: `50.25%`, `+1.7`)* | **`411W–16D–373L` (`52.38%`, `+16.5`)** |
| **Combined (`3,600g` H2H)** | **`1,116W–1,557D–927L` (`52.62%`, `+18.3 Elo`)** *(full-game `2,000g`: `53.82%`, **`+26.6 Elo`**)* | **`1,148W–1,510D–942L` (`52.86%`, `+19.9 Elo`)** *(full-game `2,000g`: `52.80%`, **`+19.5 Elo`**)* |

- **Promoted & Leaf-Optimized** ([main.c](main.c), [nnue.h](nnue.h), [nnue.c](nnue.c)):
  - Promoted `data/nnue_v12_256_g13all_l74.bin` as `DEFAULT_NNUE_PATH` in `main.c` (`./snake`).
  - Optimized leaf evaluation (bitboard `rows11_pad` + `NNUE_WIN_WALL_MASK` + `ctzll` emit shared with `extract_ego_and_rel`; `SN12` fused `compute_v6_topo_and_vac_state`, shared `nnue_v12_rows`, AVX-512 `k+=4` `vpaddb` pairs guarded by `net->v12_ft_le63`, and 4-way horizontal reduce in `eval_v8s_head_avx512`). Rejected software prefetching (`+60–90 ns` slower on L2-resident `584 KB` `ft_weight`).
  - Verified: `make test` `34/34` (ASan + UBSan), **`AVX-512 VNNI == AVX2 == scalar == Python` (`max_abs_diff=0`)** on `512` `logs/live_games/live_games.bin` + `512` `gen13_fixed` pos (plus `SNN6` & `SNN8` 3-ISA exact).
  - **`prof_sn12` leaf latency** (`512` `live_seeds` / `512` `eg>=62`):
    - `SN12-256`: `1,618.1 →` **`1,199.3 ns`** (`LIVE`, **`1.35×`**, `-418.8 ns`) and `2,121.3 →` **`1,473.9 ns`** (`EG>=62`, **`1.44×`**, `-647.4 ns`, faster than unoptimized `SNN6` `1,485.2 ns`).
    - `SNN6-256`: `1,026.4 →` **`842.5 ns`** (`LIVE`, `1.22×`) and `1,485.2 →` **`1,135.1 ns`** (`EG>=62`, `1.31×`).
  - **Idle `arena --bench`** (median of 3): `SN12-256` `1.145M →` **`1.319M nps`** (`+15.2%`); `SNN6-256` `g12w` `1.531M →` **`1.617M nps`** (`+5.6%`), `g13all` `1.510M →` **`1.651M nps`** (`+9.3%`).
  - **Post-opt `5 ms` real-time gauntlet** (`800g/pair`, `depth=20`, `workers=8`, fresh `--seed 772233`):
    - `v12_g13all`: **`1.331M nps`** (`7,058` n/mv) vs `g12w` `1.626M nps` (`8,519` n/mv) and `v6_g13all` `1.640M nps` (`8,579` n/mv).
    - `v12_g13all` vs `g12w`: **`97W–625D–78L` (`51.19% ± 3.46%`, `+8.3 Elo`)** (`1,600g` combined `5 ms`: `217W–1,232D–151L` = **`52.06%`, `+14.3 Elo`**).
    - `v12_g13all` vs `v6_g13all`: **`106W–615D–79L` (`51.69% ± 3.46%`, `+11.7 Elo`)** (`1,600g` combined `5 ms`: `224W–1,220D–156L` = **`52.12%`, `+14.8 Elo`**).
- **Next high-ROI follow-ups**: (1) test `SN12` + `L1=64, L2=64` / `22` buckets, (2) run `gen14` cross-play with `SN12` (after rebuilding `./selfplay` and `./snake` with the sign fix and `SN12` support).

---

## `SN13` (`64×64, 16b`) & `SN14` (`64×64, 22b`) Capacity Ablation

- **Setup** ([nnue.h](nnue.h), [nnue.c](nnue.c), [nnue_check.c](nnue_check.c), [train/train_nnue_v12.py](train/train_nnue_v12.py)):
  - Added `SN13` (`magic="SN13"`, `v13`, `2,280` features, `L1=64, L2=64`, `16` buckets, **`1,133,672` B**) and `SN14` (`magic="SN14"`, `v14`, `2,280` features, `L1=64, L2=64`, `22` buckets splitting `w+b >= 62` into `62–69, 70–77, 78–85, 86+` × `{conn, sep}`, **`1,339,712` B**). Added 4-way horizontal vector reduce to `eval_v11s_head_avx512`.
  - Verified: `make test` `34/34` (ASan + UBSan), **`AVX-512 VNNI == AVX2 == scalar == Python` (`max_abs_diff=0`)** on `512` `live_games.bin` pos for both `SN13` and `SN14` (fixed missing `V13S || V14S` branch in `nnue_check.c`).
  - Trained on exact same `gen7–13 + eg_d10` (`112.46M` `TRV2` pos, `l74` recipe, `seed=42`): `SN13` `1,284.5s` (`val_loss=0.57950`, `-0.00025` vs `SN12` `0.57975`), `SN14` `1,461.8s` (`val_loss=0.57943`, `-0.00032`).
  - Idle `arena --bench` (median of 3): `SN12` `1.257M nps`, `SN13` `1.205M nps` (`-4.1%`), `SN14` `1.189M nps` (`-5.4%`).
  - `live_games.bin` BCE (`all / mid<40 / eg>=62 / eg>=70`):
    - `v12_16b` (`32×32, 16b`): **`0.5630 / 0.6337 / 0.3337 / 0.3339`**
    - `v13_64_16b` (`64×64, 16b`): `0.5651 / 0.6348 / 0.3352 / 0.3353`
    - `v14_64_22b` (`64×64, 22b`): `0.5657 / 0.6348 / 0.3385 / 0.3356`
- **Results (vs `SN12-256` `data/nnue_v12_256_g13all_l74.bin`)**:
| Benchmark | `SN13-256` (`64×64, 16b`) vs `SN12` | `SN14-256` (`64×64, 22b`) vs `SN12` |
| --- | --- | --- |
| `d=4` (`400g`, `w=20`) | `69W–249D–82L` (`48.38%`, `-11.3` H2H, `-2.3` RR) | **`88W–249D–63L` (`53.12%`, `+21.7` H2H, `+12.7` RR)** |
| `nodes=16k` (`800g`, `w=20`) | `75W–659D–66L` (`50.56%`, `+3.9` H2H, `+5.9` RR) | **`87W–650D–63L` (`51.50%`, `+10.4` H2H, `+8.4` RR)** |
| `5 ms` real-time (`800g`, `w=8`, `6,506/6,462` vs `6,960` n/mv) | `77W–648D–75L` (`50.12%`, `+0.9`) | **`89W–640D–71L` (`51.12%`, `+7.8`)** |
| **Full-game (`2,000g`)** | `221W–1,556D–223L` (`49.95%`, `-0.3 Elo`) | **`264W–1,539D–197L` (`51.68%`, `+11.6 Elo`, `z=+3.12`, `p=0.0018`)** |
| `live>=62` (`800g`, `16k/16k`, `2,185` seeds) | **`396W–25D–379L` (`51.06%`, `+7.4`)** | `393W–20D–387L` (`50.38%`, `+2.6`) |
| `eg>=70` (`800g`, `16k/16k`, `3,198` seeds) | **`398W–15D–387L` (`50.69%`, `+4.8`)** | `383W–14D–403L` (`48.75%`, `-8.7`) |
| **Grand total (`3,600g` H2H)** | `1,015W–1,596D–989L` (`50.36%`, `+2.5 Elo`) | **`1,040W–1,573D–987L` (`50.74%`, `+5.1 Elo`)** |
  - 3-way RR H2H (`v13` vs `v14`): `d=4` `67W–259D–74L` (`49.12%` for `v13`), `16k` `85W–629D–86L` (`49.94%` for `v13`).
- **Takeaways**:
  - `L1=64, L2=64` alone (`SN13`) mirrors `SN11`: modest endgame edge (`+7.4` / `+4.8`), `-6.5%` NPS (`1.220M` vs `1.307M`), dead heat overall (`49.95%` full-game).
  - Adding **`22` buckets (`SN14`)** drove a clear, statistically significant full-game gain (`+21.7 / +10.4 / +7.8`, **`2,000g` `+11.6 Elo`, `z=+3.12`**) despite `-7.2%` NPS (`1.213M` vs `1.307M`), while `eg>=70` dipped (`-8.7`, `z=-0.71`) due to sparser upper buckets (`62–69: 6.4M`, `70–77: 4.2M`, `78–85: 2.4M`, `86+: 3.9M`; separated upper bins `27k–66k`).
  - **Promoted to default in [main.c](main.c)** (`data/nnue_v14_256_g13all_l74.bin`). Next up: **`gen14` cross-play** anchored on `SN14-256` (rebuild `./selfplay` and `./snake` on Proxmox/contributors for the `selfplay.c` sign fix + `SN12`/`SN13`/`SN14` support; optional quick follow-up later: `32×32 + 22b` to test keeping `SN12`'s speed with `22` buckets).

---

## `gen14` Cross-Play Wave (`138.33M` Corpus, `d=8/10`)

- **Data audit (`data/gen14_approved/`)**:
  - `221` shards, **`25,868,572` `TRV2` pos**, **`109,702` games**, `4.97 GB`, **`bad=0`** (`my_pc`: `21.69M`, `server`: `4.18M`, `seed_pack`: `901,182` / `3.5%`).
  - Cross-play mix & score↔outcome correlation (confirms `selfplay.c` fix): `self` (`111` shards, `13.35M`: `even=+0.2231 / odd=+0.2227`), `v12_g13all` (`55` shards, `6.07M`: `+0.2430 / +0.2466`), `v6_g12w` (`55` shards, `6.45M`: `+0.2383 / +0.2416`).
  - Length mix: `med=38, p90=73, p99=109, max=121` (`w+b>=62`: `19.2%`, `>=70`: `12.3%`, `>=78`: `7.3%`, `>=86`: `4.4%`).
- **Training** ([train/train_nnue_v12.py](train/train_nnue_v12.py) updated to keep sampling weights, lambdas, `train_bk_cpu`, and `order_cpu` in host RAM + `8M`-chunked `bincount` so `138.33M` pos fits in `12,269 MiB` VRAM; all `max_abs_diff=0`):
  - `all` (`gen7–14 + eg_d10`, `565` files, `138.33M` pos, `608,109` games; `w=0.08..0.80, eg10=1.80, g14=1.00`, `l74`):
    - `v14_256_g14all_l74` (`SN14-256`, `64×64, 22b`, `2,094.7s`): `val_loss=0.57519`
    - `v12_256_g14all_l74` (`SN12-256`, `32×32, 16b`, `1,797.9s`): `val_loss=0.57551`
  - `s` sliding (`gen10–14 + eg_d10`, `555` files, `118.60M` pos, `481,030` games):
    - `v14_256_g14s_l74` (`SN14-256`, `64×64, 22b`, `1,796.5s`): `val_loss=0.56888` *(excludes `gen7–9` val)*
- **`live_games.bin` BCE** (`24,985` pos; `all / mid<40 / eg>=62 / eg>=70`):
  - `v14_256_g13all_l74` (champ): `0.5897 / 0.6420 / 0.4541 / 0.4736`
  - `v12_256_g13all_l74`: `0.5883 / 0.6416 / 0.4539 / 0.4781`
  - `v14_256_g14all_l74`: `0.5899 /` **`0.6402`** `/ 0.4645 / 0.4933`
  - **`v12_256_g14all_l74`**: **`0.5879`** `/ 0.6422 /` **`0.4417 / 0.4646`**
  - `v14_256_g14s_l74`: `0.5902 / 0.6427 / 0.4638 / 0.4943`
- **Benchmarks (vs active champ `v14_256_g13all_l74`)**:
| Benchmark | `v14_g14all` (`64×64, 22b`, `138.3M`) | `v12_g14all` (`32×32, 16b`, `138.3M`) | `v14_g14s` (`64×64, 22b`, `gen10–14`) |
| --- | --- | --- | --- |
| `d=4` (`400g`, `w=20`) | `67W–249D–84L` (`47.88%`, `-14.8`) | `64W–253D–83L` (`47.62%`, `-16.5`) | `53W–245D–102L` (`43.88%`, `-42.8`) |
| `nodes=16k` (`800g`, `w=20`) | **`75W–662D–63L` (`50.75%`, `+5.2`)** | `74W–629D–97L` (`48.56%`, `-10.0`) | `77W–630D–93L` (`49.00%`, `-6.9`) |
| `5 ms` real-time (`800g`, `w=8`) | **`87W–629D–84L` (`50.19%`, `+1.2`, `1.232M` / `6,555`)** | `79W–621D–100L` (`48.69%`, `-9.1`, `1.333M` / `7,076`) | `66W–631D–103L` (`47.69%`, `-16.0`, `1.236M` / `6,572`) |
| **Full-game (`2,000g`)** | `229W–1,540D–231L` (`49.95%`, `-0.3 Elo`) | `217W–1,503D–280L` (`48.42%`, `-10.9 Elo`) | `196W–1,506D–298L` (`47.45%`, `-17.7 Elo`) |
| `live>=62` (`800g`, `16k/16k`, `4,471` seeds) | `386W–32D–382L` (`50.25%`, `+1.7`) | **`398W–23D–379L` (`51.19%`, `+8.3`)** | `391W–17D–392L` (`49.94%`, `-0.4`) |
| `eg>=70` (`800g`, `16k/16k`, `3,198` seeds) | **`402W–15D–383L` (`51.19%`, `+8.3`)** | `398W–11D–391L` (`50.44%`, `+3.0`) | `391W–13D–396L` (`49.69%`, `-2.2`) |
| **Grand total (`3,600g` H2H)** | **`1,017W–1,587D–996L` (`50.29%`, `+2.0 Elo`)** | `1,013W–1,537D–1,050L` (`49.49%`, `-3.6 Elo`) | `978W–1,536D–1,086L` (`48.50%`, `-10.4 Elo`) |
  - `d=4` 4-way RR cross-matches: `v14_g14all` vs `v12_g14all` `48.6%`, `v14_g14all` vs `v14_g14s` `51.8%`, `v12_g14all` vs `v14_g14s` `51.4%`. Champ `v14_g13` `5 ms` was `1.231M nps` (`6,552` n/mv).
- **Takeaways**:
  - **Active champion unchanged**: keep **`data/nnue_v14_256_g13all_l74.bin`** (`v14_g14all` is a statistical tie overall at `+2.0 Elo`, `49.95%` full-game, though `+8.3` on `eg>=70` recovered `SN14`'s endgame dip).
  - **`SN14` (`64×64, 22b`) beat `SN12` (`32×32, 16b`) again** in full games (`49.95%` vs `48.42%`, **`~+10.6 Elo`** gap, matching `gen13`'s `+11.6` gap!).
  - **Dropping `gen7–9` (`v14_g14s`) hurt decisively** (`-17.7` full-game, `-42.8` at `d=4`): older `open_noise`/`food_boost` blunder diversity remains essential.
  - **Self-play data on the current `SN14`/`2,280`-feat/`FT=256` recipe has plateaued** (`gen13`: flat, `gen14`: `+2.0 Elo`). Biggest remaining levers: (1) **`FT=384` `i8`** for the `2,280`-feature frontend (nearly doubled features without growing `FT`), (2) **new `SN15` spatial/topological features** (choke/degree/articulation planes, longer vacate horizons `<=30/<=50`, danger/reach-1..3 maps), (3) **analyze the expanded `24,985`-pos `live_games.bin` losses** (BCE jumped from `0.56` to `0.59` on newer live opponents!).

---

## `SN15-256` Feature Expansion (`2,865` Features, `FT=256 i8`, `64×64, 22b`)

- **Architecture (`NNUE_ARCH_V15S`, magic `SN15`, version `15`, `1,540,952` B)**:
  - `SN14-256` (`2,280` features, `L1=64/L2=64`, `22` buckets) + **`585` extra spatial/temporal planes**:
    - `7×7` egocentric `deg_le1` (`2280`), `deg_eq2` (`2329`), `opp_lethal_1` (`2378`), `us_vor3` (`2427`), `them_vor3` (`2476`), `vac_le30` (`2525`), `vac_le50` (`2574`)
    - Global `us_vac_le20` (`2623`) & `them_vac_le20` (`2744`)
  - `FT=256 i8` quantized at `V15_FT_QMAX=46` (`FT_CLAMP=0.36`, `665*46+508 = 31,098 < INT16_MAX`, keeps AVX-512 `vpaddb` pairs).
  - Files: [nnue.h](nnue.h), [nnue.c](nnue.c), [nnue_check.c](nnue_check.c), [train/train_nnue_v15.py](train/train_nnue_v15.py), cache `data/.vac_cache_v15/` (`565` files, `138.33M` pos, `32 B/row`, built in `10.0s`).
- **Verification**:
  - `make tools server local && make test` → **`34/34` passed** (ASan + UBSan), zero warnings in `nnue.{h,c}` / `nnue_check.c`.
  - Synthetic `SN15` (`1,540,952` B) on `512` `live_games.bin` pos (`tot=6..116`, `98` `>=62`, `28` `>=86`, max active `476/483`): **`AVX-512 == AVX2 == scalar == Python` (`max_abs_diff=0`)**; `SN14` regression check `0`.
  - GPU `V15ExtraEncoder` == NumPy `encode_batch_v15_np`: **bit-exact** across `128` pos × `8` D4 symmetries × `2` color swaps (`2,048` checks).
  - ASan + UBSan incremental check (`6,157` pos, `100` simulated games): `nnue_update == nnue_refresh == nnue_eval_v5_with_vacate` (`0` mismatches).
- **Training** (exact `gen7–14 + eg_d10`, `138.33M` pos, `l74`, `seed=42`, `12` ep, `2,347.4s`, `12,269 MiB` VRAM, `12,929 MiB` host RAM vac+vac15+tail):
  - `data/nnue_v15_256_g14all_l74.bin` (`1,540,952` B): `train_loss=0.55472`, **`val_loss=0.57486`** (**`-0.00033`** vs `v14_256_g14all_l74` `0.57519`), `max_abs_diff=0`.
- **`live_games.bin` BCE** (`24,985` pos: `all=24,985 / mid<40=13,197 / eg>=62=4,471 / eg>=70=2,958`):
  - `v14_g13` (champ): `0.5897 / 0.6420 / 0.4541 / 0.4736`
  - `v14_g14all`: `0.5899 /` **`0.6402`** `/ 0.4645 / 0.4933`
  - **`v15_g14all`**: **`0.5862`** `/ 0.6431 /` **`0.4417 / 0.4647`** (`-0.0035` all vs champ, `-0.0228 / -0.0286` `eg>=62 / >=70` vs `v14_g14all`).
- **Throughput**:
  - Idle `arena --bench` (3× avg): `v14_g13` `1.190M`, `v14_g14all` `1.196M`, `v15_g14all` **`0.957M nps` (`-19.9%` vs `v14_g14all`)**.
  - `5 ms` arena (`w=8`): `v14_g13` `1.229M` (`6,544` n/mv), `v14_g14all` `1.234M` (`6,568`), `v15_g14all` **`954k` (`5,172`, `-22.7%` vs `v14_g14all`)**.
- **Benchmarks (`3-way RR` + endgame seed arenas, `w=20` except `5 ms` `w=8`)**:
| Benchmark | `v15_g14all` vs `v14_g14all` (pure feature A/B) | `v15_g14all` vs `v14_g13` (champ) |
| --- | --- | --- |
| `d=4` (`400g`, `--seed 1337`) | `66W–269D–65L` (`50.12%`, `+0.9`) | `63W–243D–94L` (`46.12%`, `-27.0`) |
| `nodes=16k` (`800g`, `--seed 77777`) | `81W–643D–76L` (`50.31%`, `+2.2`, `avg_turns=200.9`) | `81W–640D–79L` (`50.12%`, `+0.9`, `avg_turns=185.9`) |
| `live>=62` (`800g`, `16k/16k`, `4,471` seeds) | `393W–23D–384L` (`50.56%`, `+3.9`) | `387W–29D–384L` (`50.19%`, `+1.3`) |
| `eg>=70` (`800g`, `16k/16k`, `3,198` seeds) | `392W–16D–392L` (`50.00%`, `0.0`) | `383W–17D–400L` (`48.94%`, `-7.4`) |
| **Equal-node subtotal (`2,800g`)** | **`932W–951D–917L` (`50.27%`, `+1.9 Elo`)** | — |
| `5 ms` real-time (`800g`, `--seed 772233`) | `76W–627D–97L` (`48.69%`, `-9.1`) | `79W–619D–102L` (`48.56%`, `-10.0`) |
| **Grand total (`3,600g` H2H)** | `1,008W–1,578D–1,014L` (`49.92%`, `-0.6 Elo`) | `993W–1,548D–1,059L` (`49.08%`, `-6.4 Elo`) |
  - 3-way RR `v14_g14all` vs `v14_g13`: `d=4` `47.88%`, `16k` `50.75%`, `5 ms` `50.81%` (`2,000g` full-game: `230W–1,548D–222L`, `50.20%`, `+1.4 Elo`; `avg_turns=164.2`).
- **Takeaways**:
  - **Active champion unchanged**: keep **`data/nnue_v14_256_g13all_l74.bin`** (do **not** promote `SN15-256`).
  - `SN15` delivered clean offline gains (`-0.00033` `val_loss`, best `live_games.bin` BCE `0.5862`, and `-0.023` to `-0.029` lower endgame BCE vs `v14_g14all`), and notably produced much longer games (`avg_turns=200.9` vs `164.2`).
  - However, **equal-node playing strength stayed flat (`+1.9 Elo` over `2,800g`)** while unoptimized leaf cost dropped throughput **`-22.7%`** (`-9.1 Elo` at `5 ms`). Likely bottleneck: squeezing `2,865` features into the same **`FT=256 i8` (`±46` QMAX)** frontend (tighter quantization + redundant planes vs `v6_topo` / `SN12`).
  - **Next best options**: (1) **`FT=384 i8` on `SN14` (`2,280` feats, `±50` QMAX)** — widens the frontend directly without bloating features or shrinking `FT_QMAX`, (2) **analyze `live_games.bin` blunders** (Option 3: pinpoint whether losses come from search/depth, specific endgame traps, or `contempt=80` rather than eval features), (3) **leaf-optimize `SN15` only if paired with a wider FT**, since `256`-wide `SN15` isn't ahead even at equal nodes.

---

## Post-`79bae35` Re-Baseline, Contempt Sweep, Lazy SMP & Live-Loss Forensics

### Harness & Code Changes (uncommitted)
- [search.h](search.h) / [search.c](search.c): added `iterative_deepening_opts_ct(..., threads)`, fixed `tt_set_slot()` / `search_set_threads()` so both TT slots resize for SMP, upgraded TT to **4-way 64B cache-line buckets** (`TT_DEFAULT_SIZE = 16 MB`, `TT_SMP_SIZE = 64 MB` L3-resident; in-place replacement without slot-demotion churn), added opt-in `SEARCH_RESP_ORDER` (`1u << 13`, kept **off**), replaced helper skip cadence with gentle `mod ∈ {3..6}` + `dtab[8]` aspiration spread + TT-move-first inner ordering, and added Stockfish-style best-move voting (with exact fixed-depth fast path).
- [arena.c](arena.c) / [train/tournament.py](train/tournament.py): added `--threads-a`/`--threads-b`, timed `--bench` reporting `avg_depth`, and per-contender `@c=...,t=...,f=...` overrides.
- [main.c](main.c): updated live server default `--contempt` from `80` → **`40`** (`search.c` global default stays `0`).
- Verification: `make tools server && make test` → **`39/39` passed** (ASan + UBSan, includes `SEARCH_RESP_ORDER` exactness check).

### 1. Live `--contempt` Sweep (`SN14-256`, `nodes=16000`, `max-turns=1000`, `400g/pair`, `w=20`)
- **Equal-strength 4-way RR (`--seed 202701`, `2,400g`)**:
  - `c0`: **`50.96%`** (`+0.0 Elo`, `195W–833D–172L`)
  - **`c40`**: **`50.62%`** (`-1.7 Elo`, `242W–731D–227L`)
  - `c20`: `50.08%` (`-4.6 Elo`, `227W–748D–225L`)
  - `c80`: `48.33%` (`-13.7 Elo`, `241W–678D–281L`)
  - Key H2H: `c0 vs c80` **`52.75% ± 2.69%` (`z=+2.01`, `avg_turns=168.6`)**, `c40 vs c80` **`52.38% ± 3.00%` (`z=+1.55`, `avg_turns=212.0`)**, `c0 vs c20` `49.62%` (`avg_turns=124.9`).
- **Gauntlet vs `SN12-256` (`c=0`, `--seed 202702`, `1,600g`)**:
  - `c20`: **`50.75%`** (`+5.2 Elo`, `57W–292D–51L`, `avg_turns=129.7`)
  - **`c40`**: **`50.62%`** (`+4.3 Elo`, `70W–265D–65L`, `avg_turns=156.1`)
  - `c0`: `49.88%` (`-0.9 Elo`, `34W–331D–35L`, `avg_turns=82.9`)
  - `c80`: `49.88%` (`-0.9 Elo`, `82W–235D–83L`, `avg_turns=192.0`)
- **Decision**: changed `main.c` live default `--contempt` `80 → 40` (`+12.0 Elo` over `c80` in equal-strength RR, `+5.2 Elo` over `c80` vs `SN12`, substantially fewer draws than `c0`).

### 2. Clean Post-`79bae35` `SN14-256` vs `SN12-256` Baseline (`max-turns=1000`, `contempt=0`)
| Benchmark | Result (`SN14` vs `SN12`) | Elo | `z` | `avg_turns` |
| --- | --- | --- | --- | --- |
| `d=4` (`400g`, `seed=1337`, `w=20`) | `38W–309D–53L` (`48.12% ± 2.35%`) | `-13.0` | `-1.56` | `87.1` |
| `nodes=16k` (`800g`, `seed=77777`, `w=20`) | `87W–631D–82L` (`50.31% ± 1.66%`) | `+2.2` | `+0.37` | `104.4` |
| `calibrate-ms=10` (`800g`, `seed=55555`, `13,513` vs `14,444` n/mv) | **`112W–607D–81L` (`51.94% ± 1.67%`)** | **`+13.5`** | **`+2.28`** | `115.7` |
| **Combined (`2,000g`)** | **`237W–1,547D–216L` (`50.52%`)** | **`+3.6`** | — | — |

*(Note: under the fixed real-opening `1,000`-turn harness, `SN14`'s old `d=4` lead reversed `-13.0 Elo`, while equal-calibrated-time `10 ms` confirmed `SN14` ahead at `+13.5 Elo`, `z=+2.28`.)*

### 3. `SEARCH_RESP_ORDER`, 4-Way TT, Lazy SMP Scaling & Extensions (Ryzen 9 9900X 12c/24t, `2×32 MB` L3)
- **`SEARCH_RESP_ORDER` (`0x3FE8` vs `0x1FE8`, `48` live positions, `0/48` mismatches)**:
  - `d=4`: `286.0 → 283.8` (`-0.80%`), `d=6`: `1,848.4 → 1,925.2` (**`+4.16%`**), `d=8`: `11,044.3 → 11,842.4` (**`+7.23%`**) → kept **off** in `SEARCH_DEFAULT_FLAGS`.
- **`50 ms` Lazy SMP bench (`SN14-256`, median of 3, `--depth 32 --seed 91337`)**:
| Threads | Pre (2-way 64MB) | 4-way 256MB (aggr skip) | **4-way 64MB (gentle skip)** | NPS vs Pre | Depth vs Pre |
| --- | --- | --- | --- | --- | --- |
| `1t` | `1.551M` (`10.48`) | `1.615M` (`10.63`) | **`1.624M` (`10.65`)** | **`+4.7%`** | **`+0.17 ply`** |
| `4t` | `5.868M` (`11.22`) | `5.650M` (`11.02`) | **`6.304M` (`11.52`)** | **`+7.4%`** | **`+0.30 ply`** |
| `8t` | — | `10.500M` (`10.85`) | **`12.075M` (`12.07`)** | — | — |
| **`12t`** | `15.637M` (`11.38`) | `14.830M` (`11.05`) | **`17.174M` (`12.60`)** | **`+9.8%`** | **`+1.22 ply`** |
| `16t` | — | `15.964M` (`10.73`) | **`18.598M` (`12.08`)** | — | — |
| **`20t`** | `18.050M` (`11.02`) | `17.006M` (`10.78`) | **`19.741M` (`11.88`)** | **`+9.4%`** | **`+0.86 ply`** |
  - **Key finding**: `256 MB` TT spilled 4× past the `64 MB` L3 (`-3.7%` to `-5.8%` NPS). Returning to L3-resident `64 MB` 4-way TT + gentle skip schedule (`mod ∈ {3..6}`, keeping TT-move first) recovered and beat the baseline everywhere — **`+1.22 ply` at `12t`**, and `12t` hits **`+0.72 ply` deeper than `20t`** on this 12c/24t Zen 5 CPU (SMT contention!).
- **Wall-clock SMP Elo (`SN14-256`, `max-turns=1000`, `depth=32`)**:
  - Pre-upgrade: `t4 vs t1` (`200g@15ms`, `w=4`) `26W–155D–19L` (`51.75% ± 3.50%`, `+12.2`, `z=+0.98`); `t12 vs t4` (`100g@20ms`, `w=1`) `8W–83D–9L` (`49.50% ± 4.31%`, `-3.5`, `z=-0.23`).
  - Post-upgrade: `t4 vs t1` (`200g@15ms`, `w=4`) `21W–156D–23L` (`49.50% ± 3.41%`, `-3.5`, `z=-0.29`); `t12 vs t4` (`100g@20ms`, `w=1`) `11W–80D–9L` (`51.00% ± 4.84%`, **`+6.9`**, `z=+0.40`); `t20 vs t12` (`100g@20ms`, `w=1`) `9W–82D–9L` (`50.00% ± 4.20%`, `0.0`, `z=0.00`).
  - Live recommendation: keep `main.c` default `--threads 20` portable, and pass `--threads 12` on 12-core Zen 5 hosts where uncontended `12t` reaches `+0.72 ply` deeper.
- **Selective extensions gauntlet (`SN14-256`, `400g/pair`, `14k` nodes, `max-turns=1000`, `w=20`, `--seed 30301`)**:
  - `cboth` (`|0x4`): `50.25%` (`+1.7`, `z=+0.26`), `base` (`0x1FE8`): `50.12%` (`0.0`), `tac` (`|0x1`): `50.00%` (`0.0`, `z=0.00`), `cor` (`|0x2`): `49.38%` (`-4.3`, `z=-0.69`). All remain **off**.

### 4. Turns `20..140` Forensics on 4 Non-Timeout Live `SN14` Losses (`#56, #66, #71, #72`)
| Game | First `len_diff <= -2 / -4 / -6` | `t140` (`w/b`) | Eats (`t20..140`) | Food Opp (`wbfs<=3`) | Passed (`d1_skip / d1_food / d8_ovr`) | `c0 != c80` |
| --- | --- | --- | --- | --- | --- | --- |
| `#56` vs Natrix Bianca (`t=637`, `50/60`) | `t=40 / 130 / 149` | `12/17 (-5)` | `8 / 12` | `31` | `8` (`5 / 3 / 1`) | `5` |
| `#66` vs yNaught (`t=942`, `54/62`) | `t=22 / 204 / 475` | `17/18 (-1)` | `13 / 12` | `41` | `8` (`2 / 6 / 6`) | `2` |
| `#71` vs Odidev (`t=647`, `39/54`) | `t=27 / 56 / 90` | `10/17 (-7)` | `5 / 11` | `38` | `14` (`9 / 5 / 3`) | `4` |
| `#72` vs yNaught (`t=776`, `40/57`) | `t=62 / 101 / 178` | `13/18 (-5)` | `8 / 13` | `27` | `4` (`3 / 1 / 0`) | `3` |
- **Aggregate (`220` analyzed turns, `137` food opportunities, `103` taken, `34` passed)**:
  - `d=1` NNUE already preferred **NON-food**: **`19/34` (`55.9%`)** (5 were H2H traps `gap=+99xxx`; **14/29 = `48.3%`** were safe skips with `gap=+3..+13`, `hp=80..93`!).
  - `d=1` NNUE preferred **FOOD** (overridden deeper): **`15/34` (`44.1%`)**; **`d=8` overrode `d=1` away from food**: **`10/34` (`29.4%`)** (`6/8` in `#66`).
  - `d=4` preferred non-food: `21/34` (`61.8%`); `d=8` preferred non-food: `26/34` (`76.5%`).
  - `150 ms` `20t` `contempt=0` vs `80` differed on **`14/220` (`6.4%`)** turns — secondary to the early food/length-race deficit.
  - **Root cause for Phase 3 (`gen15`)**: both **NNUE eval bias** (undervaluing safe early food while already trailing `-2..-7` length and already scoring `-250..-350` by `t=40..47`) **and** **search horizon effects** (no modeled food spawns in search) contribute to the length deficit that compounds into `93–116` total-length endgame losses.
