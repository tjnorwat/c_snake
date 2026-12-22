#pragma once

#include "position.h"

enum tt_flag : u8 {
	TT_EXACT,
	TT_LOWER,
	TT_UPPER,
};

struct search_result {
	enum square best_move;
	i32 score;
	i32 depth;
};

void tt_init(void);
void tt_clear(void);
u64 hash_gamestate(const struct gamestate *state);

i32 maximin(struct gamestate *state, i32 depth, i32 alpha, i32 beta, i32 ply);
struct search_result iterative_deepening(struct gamestate *state, i32 max_depth);
