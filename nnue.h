#pragma once

#include <stddef.h>

#include "position.h"

/*
 * Stockfish-inspired NNUE for Battlesnake Duels (11x11, 2 snakes).
 *
 * Supported formats (auto-detected by magic/version in nnue_load):
 *   SNN1 (v1): 940 global -> 256x2 SCReLU -> 8 phase stacks (512->32->32->1)
 *   SNN2 (v2): 940 global incremental + 372 leaf (7x7 window + rel enemy/food)
 *              -> pairwise 256->128x2 -> 8 phase stacks (256->32->32->1)
 *   SNN3 (v3): 698 global incremental (thermometer health/len/len_diff)
 *              + 428 leaf (7x7 window + rel enemy/food + bitboard reach/Voronoi/sep/margin)
 *              -> pairwise 256->128x2 -> 8 phase stacks (256->32->32->1)
 *   SNN4 (v4): 698 global incremental + 490 leaf (v3 + exits/h2h/reach_diff/vor_margin/
 *              BFS food-race/food-count/vor-food-diff) + incremental PSQT[8] head
 *              -> pairwise 384->192x2 -> 8 phase stacks (384->32 [CReLU+SqrCReLU] -> 32 + skip -> 1)
 *   SNN5 (v5): 698 global incremental + 569 leaf (v4 + time-aware uncoiling reach/Voronoi/
 *              tail reachability + own-tail BFS distance) + incremental PSQT[8] head
 *              -> pairwise FT (256 or 384) -> 8 phase stacks (CReLU+SqrCReLU + h1 skip)
 */

constexpr u32 NNUE_MAGIC = 0x314E4E53u;    /* "SNN1" little-endian */
constexpr u32 NNUE_VERSION = 1u;
constexpr u32 NNUE_V2_MAGIC = 0x324E4E53u; /* "SNN2" little-endian */
constexpr u32 NNUE_V2_VERSION = 2u;
constexpr u32 NNUE_V3_MAGIC = 0x334E4E53u; /* "SNN3" little-endian */
constexpr u32 NNUE_V3_VERSION = 3u;
constexpr u32 NNUE_V4_MAGIC = 0x344E4E53u; /* "SNN4" little-endian */
constexpr u32 NNUE_V4_VERSION = 4u;
constexpr u32 NNUE_V5_MAGIC = 0x354E4E53u; /* "SNN5" little-endian */
constexpr u32 NNUE_V5_VERSION = 5u;
constexpr u32 NNUE_V6_MAGIC = 0x364E4E53u; /* "SNN6" little-endian */
constexpr u32 NNUE_V6_VERSION = 6u;
constexpr u32 NNUE_V7_MAGIC = 0x374E4E53u; /* "SNN7" little-endian */
constexpr u32 NNUE_V7_VERSION = 7u;
constexpr u32 NNUE_V8_MAGIC = 0x384E4E53u; /* "SNN8" little-endian */
constexpr u32 NNUE_V8_VERSION = 8u;
constexpr u32 NNUE_V9_MAGIC = 0x394E4E53u; /* "SNN9" little-endian */
constexpr u32 NNUE_V9_VERSION = 9u;
constexpr u32 NNUE_V10_MAGIC = 0x30314E53u; /* "SN10" little-endian */
constexpr u32 NNUE_V10_VERSION = 10u;
constexpr u32 NNUE_V11_MAGIC = 0x31314E53u; /* "SN11" little-endian */
constexpr u32 NNUE_V11_VERSION = 11u;
constexpr u32 NNUE_V12_MAGIC = 0x32314E53u; /* "SN12" little-endian */
constexpr u32 NNUE_V12_VERSION = 12u;
constexpr u32 NNUE_V13_MAGIC = 0x33314E53u; /* "SN13" little-endian */
constexpr u32 NNUE_V13_VERSION = 13u;
constexpr u32 NNUE_V14_MAGIC = 0x34314E53u; /* "SN14" little-endian */
constexpr u32 NNUE_V14_VERSION = 14u;
constexpr u32 NNUE_V15_MAGIC = 0x35314E53u; /* "SN15" little-endian */
constexpr u32 NNUE_V15_VERSION = 15u;

/* Global feature offsets per perspective ("us" vs "them") — shared by v1 and v2. */
constexpr i32 NNUE_PLANE_US_HEAD = 0;
constexpr i32 NNUE_PLANE_US_BODY = NNUE_PLANE_US_HEAD + SQUARE_NB;
constexpr i32 NNUE_PLANE_THEM_HEAD = NNUE_PLANE_US_BODY + SQUARE_NB;
constexpr i32 NNUE_PLANE_THEM_BODY = NNUE_PLANE_THEM_HEAD + SQUARE_NB;
constexpr i32 NNUE_PLANE_FOOD = NNUE_PLANE_THEM_BODY + SQUARE_NB;
constexpr i32 NNUE_FEAT_US_HEALTH = NNUE_PLANE_FOOD + SQUARE_NB;
constexpr i32 NNUE_FEAT_THEM_HEALTH = NNUE_FEAT_US_HEALTH + (MAX_HEALTH + 1);
constexpr i32 NNUE_LEN_BUCKETS = 64;
constexpr i32 NNUE_FEAT_US_LEN = NNUE_FEAT_THEM_HEALTH + (MAX_HEALTH + 1);
constexpr i32 NNUE_FEAT_THEM_LEN = NNUE_FEAT_US_LEN + NNUE_LEN_BUCKETS;
constexpr i32 NNUE_FEAT_LEN_CMP = NNUE_FEAT_THEM_LEN + NNUE_LEN_BUCKETS;
constexpr i32 NNUE_FEAT_US_TAIL_STUCK = NNUE_FEAT_LEN_CMP + 3;
constexpr i32 NNUE_FEAT_THEM_TAIL_STUCK = NNUE_FEAT_US_TAIL_STUCK + 1;
constexpr i32 NNUE_NUM_FEATURES = NNUE_FEAT_THEM_TAIL_STUCK + 1;

static_assert(NNUE_NUM_FEATURES == 940);

/* SNN2 extra egocentric + relative feature offsets (computed at leaf eval). */
constexpr i32 NNUE_V2_WIN_RADIUS = 3;
constexpr i32 NNUE_V2_WIN_SIDE = 7;
constexpr i32 NNUE_V2_WIN_CELLS = NNUE_V2_WIN_SIDE * NNUE_V2_WIN_SIDE; /* 49 */
constexpr i32 NNUE_V2_WIN_WALL = NNUE_NUM_FEATURES;
constexpr i32 NNUE_V2_WIN_US_BODY = NNUE_V2_WIN_WALL + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V2_WIN_THEM_HEAD = NNUE_V2_WIN_US_BODY + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V2_WIN_THEM_BODY = NNUE_V2_WIN_THEM_HEAD + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V2_WIN_FOOD = NNUE_V2_WIN_THEM_BODY + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V2_ENEMY_DX = NNUE_V2_WIN_FOOD + NNUE_V2_WIN_CELLS; /* 21: [-10,10] */
constexpr i32 NNUE_V2_ENEMY_DY = NNUE_V2_ENEMY_DX + 21;                  /* 21: [-10,10] */
constexpr i32 NNUE_V2_ENEMY_DIST = NNUE_V2_ENEMY_DY + 21;                /* 21: [0,20]   */
constexpr i32 NNUE_V2_FOOD_DX = NNUE_V2_ENEMY_DIST + 21;                 /* 21: [-10,10] */
constexpr i32 NNUE_V2_FOOD_DY = NNUE_V2_FOOD_DX + 21;                    /* 21: [-10,10] */
constexpr i32 NNUE_V2_FOOD_DIST = NNUE_V2_FOOD_DY + 21;                  /* 22: [0,20], 21=none */
constexpr i32 NNUE_V2_NUM_FEATURES = NNUE_V2_FOOD_DIST + 22;

static_assert(NNUE_V2_NUM_FEATURES == 1312);

/* SNN3 global incremental offsets (thermometer health, length, len_diff). */
constexpr i32 NNUE_V3_HP_EXACT = 16; /* 0..15 */
constexpr i32 NNUE_V3_HP_THRESH_NB = 8;
constexpr i32 NNUE_V3_HP_FEATS = NNUE_V3_HP_EXACT + NNUE_V3_HP_THRESH_NB; /* 24 */
constexpr i32 NNUE_V3_LEN_THRESH_NB = 16;
constexpr i32 NNUE_V3_LEN_DIFF_FEATS = 11;
constexpr i32 NNUE_V3_FEAT_US_HEALTH = 605;
constexpr i32 NNUE_V3_FEAT_THEM_HEALTH = NNUE_V3_FEAT_US_HEALTH + NNUE_V3_HP_FEATS;
constexpr i32 NNUE_V3_FEAT_US_LEN = NNUE_V3_FEAT_THEM_HEALTH + NNUE_V3_HP_FEATS;
constexpr i32 NNUE_V3_FEAT_THEM_LEN = NNUE_V3_FEAT_US_LEN + NNUE_V3_LEN_THRESH_NB;
constexpr i32 NNUE_V3_FEAT_LEN_DIFF = NNUE_V3_FEAT_THEM_LEN + NNUE_V3_LEN_THRESH_NB;
constexpr i32 NNUE_V3_FEAT_US_TAIL_STUCK = NNUE_V3_FEAT_LEN_DIFF + NNUE_V3_LEN_DIFF_FEATS;
constexpr i32 NNUE_V3_FEAT_THEM_TAIL_STUCK = NNUE_V3_FEAT_US_TAIL_STUCK + 1;
constexpr i32 NNUE_V3_GLOBAL_FEATURES = NNUE_V3_FEAT_THEM_TAIL_STUCK + 1;

static_assert(NNUE_V3_GLOBAL_FEATURES == 698);

/* SNN3 leaf features: 7x7 window + enemy/food rel + bitboard reach/Voronoi topology. */
constexpr i32 NNUE_V3_WIN_WALL = NNUE_V3_GLOBAL_FEATURES;
constexpr i32 NNUE_V3_WIN_US_BODY = NNUE_V3_WIN_WALL + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V3_WIN_THEM_HEAD = NNUE_V3_WIN_US_BODY + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V3_WIN_THEM_BODY = NNUE_V3_WIN_THEM_HEAD + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V3_WIN_FOOD = NNUE_V3_WIN_THEM_BODY + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V3_ENEMY_DX = NNUE_V3_WIN_FOOD + NNUE_V2_WIN_CELLS;
constexpr i32 NNUE_V3_ENEMY_DY = NNUE_V3_ENEMY_DX + 21;
constexpr i32 NNUE_V3_ENEMY_DIST = NNUE_V3_ENEMY_DY + 21;
constexpr i32 NNUE_V3_FOOD_DX = NNUE_V3_ENEMY_DIST + 21;
constexpr i32 NNUE_V3_FOOD_DY = NNUE_V3_FOOD_DX + 21;
constexpr i32 NNUE_V3_FOOD_DIST = NNUE_V3_FOOD_DY + 21;
constexpr i32 NNUE_V3_REACH_THRESH_NB = 16;
constexpr i32 NNUE_V3_VOR_DIFF_FEATS = 13;
constexpr i32 NNUE_V3_MARGIN_FEATS = 5;
constexpr i32 NNUE_V3_US_REACH = NNUE_V3_FOOD_DIST + 22;
constexpr i32 NNUE_V3_THEM_REACH = NNUE_V3_US_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V3_VOR_DIFF = NNUE_V3_THEM_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V3_SEPARATED = NNUE_V3_VOR_DIFF + NNUE_V3_VOR_DIFF_FEATS;
constexpr i32 NNUE_V3_US_MARGIN = NNUE_V3_SEPARATED + 1;
constexpr i32 NNUE_V3_THEM_MARGIN = NNUE_V3_US_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V3_NUM_FEATURES = NNUE_V3_THEM_MARGIN + NNUE_V3_MARGIN_FEATS;

static_assert(NNUE_V3_NUM_FEATURES == 1126);

/* SNN4 extra leaf features appended on top of SNN3 (all D4-invariant). */
constexpr i32 NNUE_V4_EXITS_NB = 4;        /* 0, 1, 2, 3 */
constexpr i32 NNUE_V4_H2H_NB = 3;          /* dist==2 & longer/equal/shorter */
constexpr i32 NNUE_V4_REACH_DIFF_NB = 11;  /* <=-32,-16,-8,-4,-1,0,1,4,8,16,32 */
constexpr i32 NNUE_V4_FOOD_RACE_NB = 4;    /* us_first, tie, them_first, none */
constexpr i32 NNUE_V4_FOOD_BFS_NB = 8;     /* ==1, <=2, <=3, <=4, <=6, <=9, <=13, reachable */
constexpr i32 NNUE_V4_FOOD_CNT_NB = 5;     /* 0, 1, 2, 3, >=4 */
constexpr i32 NNUE_V4_VOR_FOOD_DIFF_NB = 5;/* <=-2, -1, 0, +1, >=+2 */

constexpr i32 NNUE_V4_US_EXITS = NNUE_V3_NUM_FEATURES;
constexpr i32 NNUE_V4_THEM_EXITS = NNUE_V4_US_EXITS + NNUE_V4_EXITS_NB;
constexpr i32 NNUE_V4_H2H_THREAT = NNUE_V4_THEM_EXITS + NNUE_V4_EXITS_NB;
constexpr i32 NNUE_V4_REACH_DIFF = NNUE_V4_H2H_THREAT + NNUE_V4_H2H_NB;
constexpr i32 NNUE_V4_US_VOR_MARGIN = NNUE_V4_REACH_DIFF + NNUE_V4_REACH_DIFF_NB;
constexpr i32 NNUE_V4_THEM_VOR_MARGIN = NNUE_V4_US_VOR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V4_FOOD_RACE = NNUE_V4_THEM_VOR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V4_US_FOOD_BFS = NNUE_V4_FOOD_RACE + NNUE_V4_FOOD_RACE_NB;
constexpr i32 NNUE_V4_THEM_FOOD_BFS = NNUE_V4_US_FOOD_BFS + NNUE_V4_FOOD_BFS_NB;
constexpr i32 NNUE_V4_FOOD_CNT = NNUE_V4_THEM_FOOD_BFS + NNUE_V4_FOOD_BFS_NB;
constexpr i32 NNUE_V4_VOR_FOOD_DIFF = NNUE_V4_FOOD_CNT + NNUE_V4_FOOD_CNT_NB;
constexpr i32 NNUE_V4_NUM_FEATURES = NNUE_V4_VOR_FOOD_DIFF + NNUE_V4_VOR_FOOD_DIFF_NB;

static_assert(NNUE_V4_NUM_FEATURES == 1188);

/* SNN5 extra tail- and vacate-aware leaf features appended on top of SNN4 (all D4-invariant). */
constexpr i32 NNUE_V5_TAIL_BFS_NB = 5;  /* ==1, <=2, <=4, <=8, reachable */
constexpr i32 NNUE_V5_TV_MARGIN_NB = 4; /* <-4, <0, >=0, >=8 */

constexpr i32 NNUE_V5_US_TAIL_STATIC = NNUE_V4_NUM_FEATURES;
constexpr i32 NNUE_V5_THEM_TAIL_STATIC = NNUE_V5_US_TAIL_STATIC + 1;
constexpr i32 NNUE_V5_US_TV_REACH = NNUE_V5_THEM_TAIL_STATIC + 1;
constexpr i32 NNUE_V5_THEM_TV_REACH = NNUE_V5_US_TV_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V5_TV_REACH_DIFF = NNUE_V5_THEM_TV_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V5_US_TAIL_BFS = NNUE_V5_TV_REACH_DIFF + NNUE_V4_REACH_DIFF_NB;
constexpr i32 NNUE_V5_THEM_TAIL_BFS = NNUE_V5_US_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V5_TV_US_CAN_TAIL = NNUE_V5_THEM_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V5_TV_THEM_CAN_TAIL = NNUE_V5_TV_US_CAN_TAIL + 1;
constexpr i32 NNUE_V5_TV_SEPARATED = NNUE_V5_TV_THEM_CAN_TAIL + 1;
constexpr i32 NNUE_V5_TV_US_MARGIN = NNUE_V5_TV_SEPARATED + 1;
constexpr i32 NNUE_V5_TV_THEM_MARGIN = NNUE_V5_TV_US_MARGIN + NNUE_V5_TV_MARGIN_NB;
constexpr i32 NNUE_V5_TV_VOR_DIFF = NNUE_V5_TV_THEM_MARGIN + NNUE_V5_TV_MARGIN_NB;
constexpr i32 NNUE_V5_NUM_FEATURES = NNUE_V5_TV_VOR_DIFF + NNUE_V3_VOR_DIFF_FEATS;

static_assert(NNUE_V5_NUM_FEATURES == 1267);

/* SNN6 fused time-aware uncoiling + parity + food + tail/opp-tail leaf features (all D4-invariant). */
constexpr i32 NNUE_V6_PAR_WASTE_NB = 5; /* >=1, >=2, >=4, >=8, >=16 */
constexpr i32 NNUE_V6_LOCAL_BASE = NNUE_V3_FOOD_DIST + 22;

constexpr i32 NNUE_V6_US_EXITS = NNUE_V6_LOCAL_BASE;
constexpr i32 NNUE_V6_THEM_EXITS = NNUE_V6_US_EXITS + NNUE_V4_EXITS_NB;
constexpr i32 NNUE_V6_H2H_THREAT = NNUE_V6_THEM_EXITS + NNUE_V4_EXITS_NB;
constexpr i32 NNUE_V6_TV_US_REACH = NNUE_V6_H2H_THREAT + NNUE_V4_H2H_NB;
constexpr i32 NNUE_V6_TV_THEM_REACH = NNUE_V6_TV_US_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V6_TV_REACH_DIFF = NNUE_V6_TV_THEM_REACH + NNUE_V3_REACH_THRESH_NB;
constexpr i32 NNUE_V6_TV_VOR_DIFF = NNUE_V6_TV_REACH_DIFF + NNUE_V4_REACH_DIFF_NB;
constexpr i32 NNUE_V6_TV_SEPARATED = NNUE_V6_TV_VOR_DIFF + NNUE_V3_VOR_DIFF_FEATS;
constexpr i32 NNUE_V6_TV_US_MARGIN = NNUE_V6_TV_SEPARATED + 1;
constexpr i32 NNUE_V6_TV_THEM_MARGIN = NNUE_V6_TV_US_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_TV_US_VOR_MARGIN = NNUE_V6_TV_THEM_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_TV_THEM_VOR_MARGIN = NNUE_V6_TV_US_VOR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_TV_US_PAR_MARGIN = NNUE_V6_TV_THEM_VOR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_TV_THEM_PAR_MARGIN = NNUE_V6_TV_US_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_US_PAR_WASTE = NNUE_V6_TV_THEM_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V6_THEM_PAR_WASTE = NNUE_V6_US_PAR_WASTE + NNUE_V6_PAR_WASTE_NB;
constexpr i32 NNUE_V6_TV_FOOD_RACE = NNUE_V6_THEM_PAR_WASTE + NNUE_V6_PAR_WASTE_NB;
constexpr i32 NNUE_V6_TV_US_FOOD_BFS = NNUE_V6_TV_FOOD_RACE + NNUE_V4_FOOD_RACE_NB;
constexpr i32 NNUE_V6_TV_THEM_FOOD_BFS = NNUE_V6_TV_US_FOOD_BFS + NNUE_V4_FOOD_BFS_NB;
constexpr i32 NNUE_V6_FOOD_CNT = NNUE_V6_TV_THEM_FOOD_BFS + NNUE_V4_FOOD_BFS_NB;
constexpr i32 NNUE_V6_TV_VOR_FOOD_DIFF = NNUE_V6_FOOD_CNT + NNUE_V4_FOOD_CNT_NB;
constexpr i32 NNUE_V6_US_TAIL_BFS = NNUE_V6_TV_VOR_FOOD_DIFF + NNUE_V4_VOR_FOOD_DIFF_NB;
constexpr i32 NNUE_V6_THEM_TAIL_BFS = NNUE_V6_US_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V6_US_OPP_TAIL_BFS = NNUE_V6_THEM_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V6_THEM_OPP_TAIL_BFS = NNUE_V6_US_OPP_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V6_TV_US_CAN_TAIL = NNUE_V6_THEM_OPP_TAIL_BFS + NNUE_V5_TAIL_BFS_NB;
constexpr i32 NNUE_V6_TV_THEM_CAN_TAIL = NNUE_V6_TV_US_CAN_TAIL + 1;
constexpr i32 NNUE_V6_TV_US_CAN_OPP_TAIL = NNUE_V6_TV_THEM_CAN_TAIL + 1;
constexpr i32 NNUE_V6_TV_THEM_CAN_OPP_TAIL = NNUE_V6_TV_US_CAN_OPP_TAIL + 1;
constexpr i32 NNUE_V6_NUM_FEATURES = NNUE_V6_TV_THEM_CAN_OPP_TAIL + 1;

static_assert(NNUE_V6_LOCAL_BASE == 1070);
static_assert(NNUE_V6_NUM_FEATURES == 1232);

/* SNN7 extra articulation/split-chamber, Voronoi parity, and starvation leaf features (D4-invariant). */
constexpr i32 NNUE_V7_STARVE_NB = 4; /* no_food, hp<food, hp-food<=2, hp-food<=5 */
constexpr i32 NNUE_V7_US_SPLIT = NNUE_V6_NUM_FEATURES;
constexpr i32 NNUE_V7_THEM_SPLIT = NNUE_V7_US_SPLIT + 1;
constexpr i32 NNUE_V7_US_CHAMBER_MARGIN = NNUE_V7_THEM_SPLIT + 1;
constexpr i32 NNUE_V7_THEM_CHAMBER_MARGIN = NNUE_V7_US_CHAMBER_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_US_CHAMBER_PAR_MARGIN = NNUE_V7_THEM_CHAMBER_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_THEM_CHAMBER_PAR_MARGIN = NNUE_V7_US_CHAMBER_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_CHAMBER_DIFF = NNUE_V7_THEM_CHAMBER_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_US_VOR_PAR_MARGIN = NNUE_V7_CHAMBER_DIFF + NNUE_V4_REACH_DIFF_NB;
constexpr i32 NNUE_V7_THEM_VOR_PAR_MARGIN = NNUE_V7_US_VOR_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_US_STARVE = NNUE_V7_THEM_VOR_PAR_MARGIN + NNUE_V3_MARGIN_FEATS;
constexpr i32 NNUE_V7_THEM_STARVE = NNUE_V7_US_STARVE + NNUE_V7_STARVE_NB;
constexpr i32 NNUE_V7_US_CHAMBER_TAIL = NNUE_V7_THEM_STARVE + NNUE_V7_STARVE_NB;
constexpr i32 NNUE_V7_THEM_CHAMBER_TAIL = NNUE_V7_US_CHAMBER_TAIL + 1;
constexpr i32 NNUE_V7_NUM_FEATURES = NNUE_V7_THEM_CHAMBER_TAIL + 1;

static_assert(NNUE_V7_NUM_FEATURES == 1285);

/* SN12: SNN6 (0..1231) + incremental tail planes + leaf tail rel + 7x7/global vacate planes. */
constexpr i32 NNUE_V12_US_TAIL = NNUE_V6_NUM_FEATURES;                 /* 121 (incremental) */
constexpr i32 NNUE_V12_THEM_TAIL = NNUE_V12_US_TAIL + SQUARE_NB;       /* 121 (incremental) */
constexpr i32 NNUE_V12_OWN_TAIL_DX = NNUE_V12_THEM_TAIL + SQUARE_NB;   /* 21: [-10,10] */
constexpr i32 NNUE_V12_OWN_TAIL_DY = NNUE_V12_OWN_TAIL_DX + 21;        /* 21: [-10,10] */
constexpr i32 NNUE_V12_OWN_TAIL_DIST = NNUE_V12_OWN_TAIL_DY + 21;      /* 21: [0,20] */
constexpr i32 NNUE_V12_OPP_TAIL_DX = NNUE_V12_OWN_TAIL_DIST + 21;      /* 21: [-10,10] */
constexpr i32 NNUE_V12_OPP_TAIL_DY = NNUE_V12_OPP_TAIL_DX + 21;        /* 21: [-10,10] */
constexpr i32 NNUE_V12_OPP_TAIL_DIST = NNUE_V12_OPP_TAIL_DY + 21;      /* 21: [0,20] */
constexpr i32 NNUE_V12_WIN_VAC_EQ1 = NNUE_V12_OPP_TAIL_DIST + 21;      /* 49: vac == 1 */
constexpr i32 NNUE_V12_WIN_VAC_LE4 = NNUE_V12_WIN_VAC_EQ1 + NNUE_V2_WIN_CELLS;   /* 49: 1..4 */
constexpr i32 NNUE_V12_WIN_VAC_LE10 = NNUE_V12_WIN_VAC_LE4 + NNUE_V2_WIN_CELLS;  /* 49: 1..10 */
constexpr i32 NNUE_V12_WIN_VAC_LE20 = NNUE_V12_WIN_VAC_LE10 + NNUE_V2_WIN_CELLS; /* 49: 1..20 */
constexpr i32 NNUE_V12_US_VAC_LE4 = NNUE_V12_WIN_VAC_LE20 + NNUE_V2_WIN_CELLS;   /* 121 */
constexpr i32 NNUE_V12_THEM_VAC_LE4 = NNUE_V12_US_VAC_LE4 + SQUARE_NB;           /* 121 */
constexpr i32 NNUE_V12_US_VAC_LE10 = NNUE_V12_THEM_VAC_LE4 + SQUARE_NB;          /* 121 */
constexpr i32 NNUE_V12_THEM_VAC_LE10 = NNUE_V12_US_VAC_LE10 + SQUARE_NB;         /* 121 */
constexpr i32 NNUE_V12_NUM_FEATURES = NNUE_V12_THEM_VAC_LE10 + SQUARE_NB;

static_assert(NNUE_V12_OWN_TAIL_DX == 1474);
static_assert(NNUE_V12_WIN_VAC_EQ1 == 1600);
static_assert(NNUE_V12_US_VAC_LE4 == 1796);
static_assert(NNUE_V12_NUM_FEATURES == 2280);

constexpr i32 NNUE_V12_MAX_LOCAL_ACTIVE = 512;

/* SN15: SN14 (0..2279) + 7x7 geometry/danger/Voronoi-3/vac<=30,50 + global us/them vac<=20. */
constexpr i32 NNUE_V15_WIN_DEG_LE1 = NNUE_V12_NUM_FEATURES;                       /* 49: empty, <=1 empty nbr */
constexpr i32 NNUE_V15_WIN_DEG_EQ2 = NNUE_V15_WIN_DEG_LE1 + NNUE_V2_WIN_CELLS;    /* 49: empty, ==2 empty nbr */
constexpr i32 NNUE_V15_WIN_OPP_LETHAL_1 = NNUE_V15_WIN_DEG_EQ2 + NNUE_V2_WIN_CELLS;/* 49: them step-1 if len>=us */
constexpr i32 NNUE_V15_WIN_US_VOR3 = NNUE_V15_WIN_OPP_LETHAL_1 + NNUE_V2_WIN_CELLS;/* 49: 3-step empty Voronoi */
constexpr i32 NNUE_V15_WIN_THEM_VOR3 = NNUE_V15_WIN_US_VOR3 + NNUE_V2_WIN_CELLS;  /* 49: 3-step empty Voronoi */
constexpr i32 NNUE_V15_WIN_VAC_LE30 = NNUE_V15_WIN_THEM_VOR3 + NNUE_V2_WIN_CELLS; /* 49: 1..30 */
constexpr i32 NNUE_V15_WIN_VAC_LE50 = NNUE_V15_WIN_VAC_LE30 + NNUE_V2_WIN_CELLS;  /* 49: 1..50 */
constexpr i32 NNUE_V15_US_VAC_LE20 = NNUE_V15_WIN_VAC_LE50 + NNUE_V2_WIN_CELLS;   /* 121 */
constexpr i32 NNUE_V15_THEM_VAC_LE20 = NNUE_V15_US_VAC_LE20 + SQUARE_NB;          /* 121 */
constexpr i32 NNUE_V15_NUM_FEATURES = NNUE_V15_THEM_VAC_LE20 + SQUARE_NB;

static_assert(NNUE_V15_WIN_VAC_LE30 == 2525);
static_assert(NNUE_V15_US_VAC_LE20 == 2623);
static_assert(NNUE_V15_NUM_FEATURES == 2865);

constexpr i32 NNUE_V15_MAX_LOCAL_ACTIVE = 640;

constexpr i32 NNUE_MAX_ACTIVE = 320;
constexpr i32 NNUE_V2_MAX_LOCAL_ACTIVE = 128;
constexpr i32 NNUE_V3_MAX_LOCAL_ACTIVE = 192;
constexpr i32 NNUE_V4_MAX_LOCAL_ACTIVE = 256;
constexpr i32 NNUE_V5_MAX_LOCAL_ACTIVE = 320;
constexpr i32 NNUE_V6_MAX_LOCAL_ACTIVE = 256;
constexpr i32 NNUE_V7_MAX_LOCAL_ACTIVE = 288;

/* Network dimensions (aligned for AVX-512BW SIMD). */
constexpr i32 NNUE_FT_SIZE = 256;
constexpr i32 NNUE_L1_IN = NNUE_FT_SIZE * 2;        /* v1: 512 */
constexpr i32 NNUE_V2_PAIR_OUT = NNUE_FT_SIZE / 2;  /* 128 per perspective */
constexpr i32 NNUE_V2_L1_IN = NNUE_V2_PAIR_OUT * 2; /* v2/v3: 256 */
constexpr i32 NNUE_V4_FT_SIZE = 384;
constexpr i32 NNUE_V4_PAIR_OUT = NNUE_V4_FT_SIZE / 2;  /* 192 per perspective */
constexpr i32 NNUE_V4_L1_IN = NNUE_V4_PAIR_OUT * 2;    /* v4: 384 */
constexpr i32 NNUE_L1_SIZE = 32;
constexpr i32 NNUE_L2_SIZE = 32;
constexpr i32 NNUE_V4_L2_IN = NNUE_L1_SIZE * 2;        /* CReLU + SqrCReLU: 64 */
constexpr i32 NNUE_V4_L3_IN = NNUE_L1_SIZE + NNUE_L2_SIZE; /* h1 skip + h2: 64 */
constexpr i32 NNUE_V11_L1_SIZE = 64;
constexpr i32 NNUE_V11_L2_SIZE = 64;
constexpr i32 NNUE_V11_L2_IN = NNUE_V11_L1_SIZE * 2;           /* CReLU + SqrCReLU: 128 */
constexpr i32 NNUE_V11_L3_IN = NNUE_V11_L1_SIZE + NNUE_V11_L2_SIZE; /* h1 skip + h2: 128 */
constexpr i32 NNUE_NUM_BUCKETS = 8;
constexpr i32 NNUE_V6_NUM_BUCKETS = 16; /* 8 total-len bins x {connected, tv_separated} */
constexpr i32 NNUE_V7_NUM_BUCKETS = 10; /* 8 connected len bins + 2 separated bins (<46, >=46) */
constexpr i32 NNUE_V10_LEN_BINS = 11;   /* <14,14-21,22-29,30-37,38-45,46-53,54-61,62-69,70-77,78-85,86+ */
constexpr i32 NNUE_V10_NUM_BUCKETS = NNUE_V10_LEN_BINS * 2; /* 22: 11 len bins x {conn, sep} */

/*
 * Quantization constants (matching Stockfish's integer pipeline).
 * v1: clamp float FT weights to [-1.0, 1.0] (|w_q| <= 127).
 * v2: clamp float FT weights to [-0.65, 0.65] (|w_q| <= 83).
 * v3: clamp float FT weights to [-0.55, 0.55] (|w_q| <= 70; 449*70 + 508 < INT16_MAX).
 * v4: clamp float FT weights to [-0.52, 0.52] (|w_q| <= 66; 483*66 + 508 < INT16_MAX).
 * v5: clamp float FT weights to [-0.46, 0.46] (|w_q| <= 58; 545*58 + 508 < INT16_MAX).
 * v6: clamp float FT weights to [-0.52, 0.52] (|w_q| <= 66; 450*66 + 508 < INT16_MAX).
 * All: clamp float L1/L2/L3 weights to [-127/QB, 127/QB] (~[-1.984, 1.984]).
 * v4/v5/v6 PSQT: float weights in [-2.0, 2.0] quantized as i32 round(w * QA * QB).
 */
constexpr i32 NNUE_QA = 127;
constexpr i32 NNUE_QB = 64;
constexpr i32 NNUE_EVAL_SCALE = 400;

enum nnue_arch : u8 {
	NNUE_ARCH_V1 = 1,
	NNUE_ARCH_V2 = 2,
	NNUE_ARCH_V3 = 3,
	NNUE_ARCH_V4 = 4,
	NNUE_ARCH_V5 = 5,  /* FT=384 */
	NNUE_ARCH_V5S = 6, /* FT=256 */
	NNUE_ARCH_V6 = 7,  /* FT=384, 16 buckets */
	NNUE_ARCH_V6S = 8, /* FT=256, 16 buckets */
	NNUE_ARCH_V7 = 9,  /* FT=384, 10 buckets */
	NNUE_ARCH_V7S = 10,/* FT=256, 10 buckets */
	NNUE_ARCH_V8 = 11, /* FT=384 i8, u8 L1 dpbusd, 10 buckets */
	NNUE_ARCH_V8S = 12,/* FT=256 i8, u8 L1 dpbusd, 10 buckets */
	NNUE_ARCH_V9 = 13, /* SNN6 feats, FT=384 i8, u8 L1 dpbusd, 16 buckets */
	NNUE_ARCH_V9S = 14,/* SNN6 feats, FT=256 i8, u8 L1 dpbusd, 16 buckets */
	NNUE_ARCH_V10 = 15,/* SNN6 feats, FT=384 i8, u8 L1 dpbusd, 22 buckets */
	NNUE_ARCH_V10S = 16,/* SNN6 feats, FT=256 i8, u8 L1 dpbusd, 22 buckets */
	NNUE_ARCH_V11S = 17,/* SNN6 feats, FT=256 i8, u8 L1=64/L2=64 dpbusd, 16 buckets */
	NNUE_ARCH_V12S = 18,/* SNN6 + tail/vacate planes (2280), FT=256 i8, u8 L1=32 dpbusd, 16 buckets */
	NNUE_ARCH_V13S = 19,/* SN12 feats (2280), FT=256 i8, u8 L1=64/L2=64 dpbusd, 16 buckets */
	NNUE_ARCH_V14S = 20,/* SN12 feats (2280), FT=256 i8, u8 L1=64/L2=64 dpbusd, 22 buckets */
	NNUE_ARCH_V15S = 21,/* SN14 + deg/lethal/vor3/vac30,50/gvac20 (2865), FT=256 i8, 64x64, 22b */
};

struct nnue_header {
	u32 magic;
	u32 version;
	u32 num_features;
	u32 ft_size;
	u32 l1_size;
	u32 l2_size;
	u32 num_buckets;
	u32 qa;
	u32 qb;
	u32 eval_scale;
};

static_assert(sizeof(struct nnue_header) == 40);

struct nnue_layer_stack {
	i8 l1_weight[NNUE_L1_SIZE][NNUE_L1_IN];
	i32 l1_bias[NNUE_L1_SIZE];
	i8 l2_weight[NNUE_L2_SIZE][NNUE_L1_SIZE];
	i32 l2_bias[NNUE_L2_SIZE];
	i8 l3_weight[NNUE_L2_SIZE];
	i32 l3_bias;
};

static_assert(sizeof(struct nnue_layer_stack) == 17700);

struct nnue_v2_layer_stack {
	i8 l1_weight[NNUE_L1_SIZE][NNUE_V2_L1_IN];
	i32 l1_bias[NNUE_L1_SIZE];
	i8 l2_weight[NNUE_L2_SIZE][NNUE_L1_SIZE];
	i32 l2_bias[NNUE_L2_SIZE];
	i8 l3_weight[NNUE_L2_SIZE];
	i32 l3_bias;
};

static_assert(sizeof(struct nnue_v2_layer_stack) == 9508);

struct nnue_v4_layer_stack {
	i8 l1_weight[NNUE_L1_SIZE][NNUE_V4_L1_IN];
	i32 l1_bias[NNUE_L1_SIZE];
	i8 l2_weight[NNUE_L2_SIZE][NNUE_V4_L2_IN];
	i32 l2_bias[NNUE_L2_SIZE];
	i8 l3_weight[NNUE_V4_L3_IN];
	i32 l3_bias;
};

static_assert(sizeof(struct nnue_v4_layer_stack) == 14660);

struct nnue_v1_data {
	alignas(64) i16 ft_weight[NNUE_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) struct nnue_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v2_data {
	alignas(64) i16 ft_weight[NNUE_V2_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) struct nnue_v2_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v3_data {
	alignas(64) i16 ft_weight[NNUE_V3_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) struct nnue_v2_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v4_data {
	alignas(64) i16 ft_weight[NNUE_V4_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V4_NUM_FEATURES][NNUE_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v5s_layer_stack {
	i8 l1_weight[NNUE_L1_SIZE][NNUE_V2_L1_IN];
	i32 l1_bias[NNUE_L1_SIZE];
	i8 l2_weight[NNUE_L2_SIZE][NNUE_V4_L2_IN];
	i32 l2_bias[NNUE_L2_SIZE];
	i8 l3_weight[NNUE_V4_L3_IN];
	i32 l3_bias;
};

static_assert(sizeof(struct nnue_v5s_layer_stack) == 10564);

struct nnue_v5_data {
	alignas(64) i16 ft_weight[NNUE_V5_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V5_NUM_FEATURES][NNUE_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v5s_data {
	alignas(64) i16 ft_weight[NNUE_V5_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V5_NUM_FEATURES][NNUE_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_NUM_BUCKETS];
};

struct nnue_v6_data {
	alignas(64) i16 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v6s_data {
	alignas(64) i16 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v7_data {
	alignas(64) i16 ft_weight[NNUE_V7_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V7_NUM_FEATURES][NNUE_V7_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_V7_NUM_BUCKETS];
};

struct nnue_v7s_data {
	alignas(64) i16 ft_weight[NNUE_V7_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V7_NUM_FEATURES][NNUE_V7_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V7_NUM_BUCKETS];
};

struct nnue_v8_data {
	alignas(64) i8 ft_weight[NNUE_V7_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V7_NUM_FEATURES][NNUE_V7_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_V7_NUM_BUCKETS];
};

struct nnue_v8s_data {
	alignas(64) i8 ft_weight[NNUE_V7_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V7_NUM_FEATURES][NNUE_V7_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V7_NUM_BUCKETS];
};

struct nnue_v9_data {
	alignas(64) i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v9s_data {
	alignas(64) i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v10_data {
	alignas(64) i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_V4_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V10_NUM_BUCKETS];
	alignas(64) struct nnue_v4_layer_stack stacks[NNUE_V10_NUM_BUCKETS];
};

struct nnue_v10s_data {
	alignas(64) i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V10_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V10_NUM_BUCKETS];
};

struct nnue_v11s_layer_stack {
	i8 l1_weight[NNUE_V11_L1_SIZE][NNUE_V2_L1_IN];
	i32 l1_bias[NNUE_V11_L1_SIZE];
	i8 l2_weight[NNUE_V11_L2_SIZE][NNUE_V11_L2_IN];
	i32 l2_bias[NNUE_V11_L2_SIZE];
	i8 l3_weight[NNUE_V11_L3_IN];
	i32 l3_bias;
};

static_assert(sizeof(struct nnue_v11s_layer_stack) == 25220);

struct nnue_v11s_data {
	alignas(64) i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V6_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v11s_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v12s_data {
	alignas(64) i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V12_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v5s_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v13s_data {
	alignas(64) i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V12_NUM_FEATURES][NNUE_V6_NUM_BUCKETS];
	alignas(64) struct nnue_v11s_layer_stack stacks[NNUE_V6_NUM_BUCKETS];
};

struct nnue_v14s_data {
	alignas(64) i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V12_NUM_FEATURES][NNUE_V10_NUM_BUCKETS];
	alignas(64) struct nnue_v11s_layer_stack stacks[NNUE_V10_NUM_BUCKETS];
};

struct nnue_v15s_data {
	alignas(64) i8 ft_weight[NNUE_V15_NUM_FEATURES][NNUE_FT_SIZE];
	alignas(64) i16 ft_bias[NNUE_FT_SIZE];
	alignas(64) i32 psqt_weight[NNUE_V15_NUM_FEATURES][NNUE_V10_NUM_BUCKETS];
	alignas(64) struct nnue_v11s_layer_stack stacks[NNUE_V10_NUM_BUCKETS];
};

struct nnue_net {
	enum nnue_arch arch;
	union {
		struct nnue_v1_data v1;
		struct nnue_v2_data v2;
		struct nnue_v3_data v3;
		struct nnue_v4_data v4;
		struct nnue_v5_data v5;
		struct nnue_v5s_data v5s;
		struct nnue_v6_data v6;
		struct nnue_v6s_data v6s;
		struct nnue_v7_data v7;
		struct nnue_v7s_data v7s;
		struct nnue_v8_data v8;
		struct nnue_v8s_data v8s;
		struct nnue_v9_data v9;
		struct nnue_v9s_data v9s;
		struct nnue_v10_data v10;
		struct nnue_v10s_data v10s;
		struct nnue_v11s_data v11s;
		struct nnue_v12s_data v12s;
		struct nnue_v13s_data v13s;
		struct nnue_v14s_data v14s;
		struct nnue_v15s_data v15s;
	};
	/* Runtime-only transposed PSQT [bucket][feature] for L1-friendly leaf gather (SNN6-SN15). */
	union {
		alignas(64) i32 v6[NNUE_V6_NUM_BUCKETS][NNUE_V6_NUM_FEATURES];
		alignas(64) i32 v7[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES];
		alignas(64) i32 v10[NNUE_V10_NUM_BUCKETS][NNUE_V6_NUM_FEATURES];
		alignas(64) i32 v12[NNUE_V6_NUM_BUCKETS][NNUE_V12_NUM_FEATURES];
		alignas(64) i32 v14[NNUE_V10_NUM_BUCKETS][NNUE_V12_NUM_FEATURES];
		alignas(64) i32 v15[NNUE_V10_NUM_BUCKETS][NNUE_V15_NUM_FEATURES];
	} psqt_t;
	/* Runtime-only i8 copy of FT weights ([-128,127]) for half-bandwidth AVX-512BW loads (SNN6/SNN7). */
	union {
		alignas(64) i8 v6[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE];
		alignas(64) i8 v6s[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE];
		alignas(64) i8 v7[NNUE_V7_NUM_FEATURES][NNUE_V4_FT_SIZE];
		alignas(64) i8 v7s[NNUE_V7_NUM_FEATURES][NNUE_FT_SIZE];
	} ft_i8;
	bool ft_i8_ready;
	bool v12_ft_le63;
};

struct nnue_accumulator {
	union {
		alignas(64) i16 v[2][NNUE_FT_SIZE];
		alignas(64) i16 v4[2][NNUE_V4_FT_SIZE];
	};
	alignas(32) i32 psqt[2][NNUE_V10_NUM_BUCKETS];
};

static inline i32 nnue_bucket(const struct gamestate *state)
{
	i32 total_len = (i32)state->white.length + (i32)state->black.length;
	i32 b = (total_len - 6) / 6;

	if (b < 0)
		return 0;
	if (b >= NNUE_NUM_BUCKETS)
		return NNUE_NUM_BUCKETS - 1;
	return b;
}

static inline i32 nnue_v6_bucket(const struct gamestate *state, bool tv_separated)
{
	i32 total_len = (i32)state->white.length + (i32)state->black.length;
	i32 b = (total_len - 6) / 8;

	if (b < 0)
		b = 0;
	if (b >= NNUE_NUM_BUCKETS)
		b = NNUE_NUM_BUCKETS - 1;
	return tv_separated ? (NNUE_NUM_BUCKETS + b) : b;
}

static inline i32 nnue_v10_bucket(const struct gamestate *state, bool tv_separated)
{
	i32 total_len = (i32)state->white.length + (i32)state->black.length;
	i32 b = (total_len - 6) / 8;

	if (b < 0)
		b = 0;
	if (b >= NNUE_V10_LEN_BINS)
		b = NNUE_V10_LEN_BINS - 1;
	return tv_separated ? (NNUE_V10_LEN_BINS + b) : b;
}

static inline i32 nnue_v7_bucket(const struct gamestate *state, bool tv_separated)
{
	i32 total_len = (i32)state->white.length + (i32)state->black.length;

	if (tv_separated)
		return total_len >= 46 ? 9 : 8;
	i32 b = (total_len - 6) / 8;

	if (b < 0)
		b = 0;
	if (b >= NNUE_NUM_BUCKETS)
		b = NNUE_NUM_BUCKETS - 1;
	return b;
}

/* Extract global active feature indices for perspective (0 = white, 1 = black). */
size_t nnue_extract_features(const struct gamestate *state, int perspective, i32 out[NNUE_MAX_ACTIVE]);
size_t nnue_extract_v3_global_features(const struct gamestate *state, int perspective,
				       i32 out[NNUE_MAX_ACTIVE]);

/* Extract local egocentric + relative (+ topology for v3) leaf features. */
size_t nnue_extract_v2_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V2_MAX_LOCAL_ACTIVE]);
size_t nnue_extract_v3_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V3_MAX_LOCAL_ACTIVE]);
size_t nnue_extract_v4_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V4_MAX_LOCAL_ACTIVE]);
size_t nnue_extract_v5_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V5_MAX_LOCAL_ACTIVE]);
size_t nnue_extract_v6_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V6_MAX_LOCAL_ACTIVE],
				      bool *out_tv_sep);
size_t nnue_extract_v7_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V7_MAX_LOCAL_ACTIVE],
				      i32 *out_bucket);

/* Compute global accumulator from scratch for both perspectives. */
void nnue_refresh(const struct nnue_net *net, struct nnue_accumulator *acc, const struct gamestate *state);

/* Incrementally update global accumulator from prev -> curr for both perspectives. */
void nnue_update(const struct nnue_net *net, struct nnue_accumulator *dst,
		 const struct nnue_accumulator *src, const struct gamestate *prev,
		 const struct gamestate *curr);

/* Evaluate using a precomputed global accumulator (output is from white's perspective). */
i32 nnue_eval_from_acc(const struct nnue_net *net, const struct nnue_accumulator *acc,
		       const struct gamestate *state);

/* Stateless drop-in matching eval(state) signature once weights are loaded. */
i32 nnue_eval(const struct nnue_net *net, const struct gamestate *state);

/* Evaluate SNN5/SNN5s/SNN6/SNN6s directly from TRV2 vacate/tail arrays (used by nnue-check & tests). */
i32 nnue_eval_v5_with_vacate(const struct nnue_net *net, const struct gamestate *state,
			     const u8 vacate[SQUARE_NB], enum square w_tail, enum square b_tail);

/* Allocate a 64-byte-aligned nnue_net (prevents ZMM cache-line splits in FT loads). */
struct nnue_net *nnue_alloc(void);

/* Populate runtime transposed PSQT and i8 FT caches after filling weights directly (called by nnue_load). */
void nnue_prepare_psqt(struct nnue_net *net);

/* Load an SNN1..SNN8 binary file into net; returns false on mismatch or I/O error. */
bool nnue_load(struct nnue_net *net, const char *path);
