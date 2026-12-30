# Experiments & Active Engine Configuration

Tracks everything **currently active** in the Battlesnake Duels engine (`search` + `NNUE`), every experiment **kept**, and every experiment **tested & rejected/reverted**, so we never re-run dead ends or lose track of what drove Elo gains.

*(See [AGENTS.md](AGENTS.md) for engine invariants & baseline commands, and [README.md](README.md) for distributed collector & naming conventions.)*

---

## Currently Active Production Configuration

- **Binary defaults** ([main.c](main.c)):
  - Evaluator: **`SNN6-256`** (`data/nnue_v6_256_g12w_l74.bin`, `879,208` B)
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
- **Active NNUE Architecture (`SNN6-256` / `SNN6s`)** ([nnue.h](nnue.h), [train/train_nnue_v6.py](train/train_nnue_v6.py)):
  - **Frontend (`1,232` binary features/perspective)**:
    - Incremental global (`0..697`): 5 board planes × 121 (`605`), health exact `0..15` + 8 therm (`24×2`), length 16 therm (`16×2`), `len_diff` (`11`), `tail_stuck` (`2`)
    - Leaf egocentric/rel (`698..1069`): 7×7 head-centered window (`5×49=245`), relative enemy & nearest-food `(dx, dy, manhattan)` (`21+21+21`, `21+21+22`)
    - Leaf fused single-wave time-aware uncoiling BFS (`1070..1231`): exits (`4×2`), `h2h` threat (`3`), tail-vacate-aware reach (`16×2`), reach diff (`11`), Voronoi diff (`13`), `tv_separated` (`1`), reach/Voronoi/checkerboard-parity margins (`5×6`), parity waste (`5×2`), food race (`4`), food BFS (`8×2`), food count (`5`), Voronoi food diff (`5`), own-tail & opp-tail BFS (`5×4`) + reachability flags (`4`)
  - **Backend**: shared FT (`1232 → 256`, `i16` on disk / runtime `i8` AVX-512BW loads, `CReLU`) → pairwise mul (`256 → 128×2 = 256`) → `PSQT[16]` linear shortcut (`i32`, transposed at load) → **16 phase stacks** (`8` total-len bins `(w+b-6)/8` capped at `>=62`, × `{connected, tv_separated}`) → `256 → 32` (`CReLU ⊕ SqrCReLU = 64`) → `32` (`h1` skip `⊕ h2 = 64`) → `1`.
  - **Quantization**: `QA=127`, `QB=64`, `EVAL_SCALE=400`, FT float clamp `[-0.52, 0.52]` (`|w_q| <= 66`).
  - **SIMD**: AVX-512BW/VNNI, AVX2, and scalar paths verified bit-exact (`max_abs_diff=0`).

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

### True Cross-Play Collector Upgrade (Ready for `gen13`)
- `selfplay.c` + `train/run_selfplay.py`: added `--nnue-b PATH` (alternates white/black by `game_id & 1`, dual TT slots `0`/`1`, always labels `score` from the primary `--nnue` in white's view).
- `train/collector_server.py`: added `--nnue-pool PATH[:WEIGHT] ...` (GCD-reduced exact weighted schedule + `GET /eval/<sha256>`) and `--seed-pack-pct N` (`0..100`, deterministic spread across jobs).
- `train/contributor_worker.py` & `train/verify_shard.py`: auto-fetch & SHA-cache pooled opponents via `/eval/<sha256>`; `verify_shard.py --nnue-pool ...` replays both `game_id=0` and `1` for cross-play shards (when `worker 0` ran `>= 2` games).
- Verified end-to-end: `make tools` + `make test` (`34/34`), localhost 4-job wave (`50%` `g12` self-play, `25%` vs `g11`, `25%` vs `g10`, `50%` seed-pack) → `4 passed, 0 failed` byte-exact replay.
