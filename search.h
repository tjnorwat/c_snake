#pragma once

#include "position.h"
#include "nnue.h"

enum tt_flag : u8 {
	TT_EXACT,
	TT_LOWER,
	TT_UPPER,
};

enum search_flag : u32 {
	SEARCH_TACTICAL_EXT = 1u << 0,
	SEARCH_CORRIDOR_EXT = 1u << 1,
	SEARCH_CORRIDOR_BOTH_EXT = 1u << 2,
	SEARCH_ASPIRATION = 1u << 3,
	SEARCH_NASH_ROOT = 1u << 4,
	SEARCH_TT_REUSE = 1u << 5,
	SEARCH_H2H_ORDER = 1u << 6,
	SEARCH_ROOT_FL_CUT = 1u << 7,
	SEARCH_ASP_TIGHT = 1u << 8,
	SEARCH_MIN_BETA = 1u << 9,
	SEARCH_ROOT_PVS = 1u << 10,
	SEARCH_INNER_PVS = 1u << 11,
	SEARCH_SMP_DIVERSE = 1u << 12,
	SEARCH_RESP_ORDER = 1u << 13,
};

constexpr u32 SEARCH_DEFAULT_FLAGS = SEARCH_ASPIRATION | SEARCH_TT_REUSE | SEARCH_H2H_ORDER |
				     SEARCH_ROOT_FL_CUT | SEARCH_ASP_TIGHT | SEARCH_MIN_BETA |
				     SEARCH_ROOT_PVS | SEARCH_INNER_PVS | SEARCH_SMP_DIVERSE;

struct search_result {
	enum square best_move;
	i32 score;
	i32 depth;
};

void tt_init(void);
void tt_clear(void);
void tt_set_slot(i32 slot);
void search_set_threads(i32 threads);
i32 search_get_threads(void);
void search_set_tactical_ext(bool enable);
bool search_get_tactical_ext(void);
void search_set_default_flags(u32 flags);
u32 search_get_default_flags(void);
void search_set_contempt(i32 contempt);
i32 search_get_contempt(void);
u64 hash_gamestate(const struct gamestate *state);

i32 maximin(struct gamestate *state, i32 depth, i32 alpha, i32 beta, i32 ply);
struct search_result iterative_deepening(struct gamestate *state, i32 max_depth);
struct search_result iterative_deepening_ex(struct gamestate *state, i32 max_depth,
					    const struct nnue_net *net, u64 *out_nodes, i64 node_limit);
struct search_result iterative_deepening_timed(struct gamestate *state, i32 max_depth,
					       const struct nnue_net *net, u64 *out_nodes,
					       i64 node_limit, i32 time_limit_ms);
struct search_result iterative_deepening_opts(struct gamestate *state, i32 max_depth,
					      const struct nnue_net *net, u64 *out_nodes,
					      i64 node_limit, i32 time_limit_ms, u32 flags);
struct search_result iterative_deepening_opts_c(struct gamestate *state, i32 max_depth,
						const struct nnue_net *net, u64 *out_nodes,
						i64 node_limit, i32 time_limit_ms, u32 flags,
						i32 contempt);
struct search_result iterative_deepening_opts_ct(struct gamestate *state, i32 max_depth,
						 const struct nnue_net *net, u64 *out_nodes,
						 i64 node_limit, i32 time_limit_ms, u32 flags,
						 i32 contempt, i32 threads);
