#include <stdio.h>

#include "types.h"
#include "bitboard.h"
#include "position.h"
#include "search.h"

static void print_sq(enum square sq)
{
	if (sq >= SQUARE_NB) {
		printf("none");
		return;
	}
	printf("%s%s", file_names[file_of(sq)], rank_names[rank_of(sq)]);
}

void set_start_pos(struct gamestate *state)
{
	struct player *white = &state->white;
	struct player *black = &state->black;
	struct bitboard *food = &state->food;

	init_gamestate(state);

	set_player_sq(white, SQ_B2);
	white->dir = DIR_N;

	set_player_sq(black, SQ_J10);
	black->dir = DIR_S;

	bb_set_sq(food, SQ_F6);
	bb_set_sq(food, SQ_C1);
	bb_set_sq(food, SQ_I11);
}

int main(void)
{
	struct gamestate state;
	struct search_result result;

	init_pseudo_moves();
	init_scores();
	tt_init();
	set_start_pos(&state);

	print_gamestate(&state);

	result = iterative_deepening(&state, 6);

	printf("depth %d  score %d  best move ", result.depth, result.score);
	print_sq(result.best_move);
	printf("\n");

	return 0;
}
