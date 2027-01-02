#pragma once

#include "types.h"
#include "bitboard.h"

constexpr u8 MAX_SIZE = 128;
constexpr u8 MAX_HEALTH = 100;
constexpr u8 MAX_PSEUDO_MOVES = 4;

constexpr i32 SCORE_MATE = 100000;
constexpr i32 SCORE_INF = 1000000;

/* Soft "prefer center" table: rim low, flat plateau around mid-board. */
extern i32 score_board[SQUARE_NB];

struct move_list {
	enum square sq[MAX_PSEUDO_MOVES];
	u8 count;
};

extern struct move_list pseudo_moves[SQUARE_NB][DIR_STATE_NB];

struct player {
	enum square body_ring[MAX_SIZE];
	struct bitboard body;
	enum square head;
	enum direction dir;
	i8 health;
	u8 ring_head, ring_tail;
	u8 length;
	u8 grow;
};

struct gamestate {
	struct player white, black;
	struct bitboard food;
};

struct joint_move {
	enum square white;
	enum square black;
};

struct undo_turn {
	struct player white;
	struct player black;
	struct bitboard food;
};

static inline void ring_next(u8 *idx)
{
	*idx = (*idx + 1) & (MAX_SIZE - 1);
}

static inline bool can_step_in_dir(enum square sq, enum direction d)
{
	switch (d) {
	case DIR_N:
		return rank_of(sq) != RANK_11;
	case DIR_S:
		return rank_of(sq) != RANK_1;
	case DIR_E:
		return file_of(sq) != FILE_K;
	case DIR_W:
		return file_of(sq) != FILE_A;
	default:
		return false;
	}
}

static inline enum direction dir_from_step(enum square from, enum square to)
{
	i32 d = (i32)to - (i32)from;

	if (d == dir_delta[DIR_N])
		return DIR_N;
	if (d == dir_delta[DIR_E])
		return DIR_E;
	if (d == dir_delta[DIR_S])
		return DIR_S;
	if (d == dir_delta[DIR_W])
		return DIR_W;
	return DIR_N;
}

static inline bool is_head_collision(const struct player *p1, const struct player *p2)
{
	return p1->head == p2->head;
}

static inline bool is_collide_with_self(const struct player *p)
{
	return bb_test_sq(&p->body, p->head);
}

static inline bool is_collide_with_other(const struct player *p1, const struct player *p2)
{
	return bb_test_sq(&p2->body, p1->head);
}

static inline bool tail_vacates(const struct player *p)
{
	if (p->grow > 0)
		return false;
	if (p->ring_tail == p->ring_head)
		return true;

	u8 next = p->ring_tail;
	ring_next(&next);
	if (next == p->ring_head)
		return p->body_ring[p->ring_tail] != p->head;
	return p->body_ring[p->ring_tail] != p->body_ring[next];
}

static inline enum square player_tail_sq(const struct player *p)
{
	if (p->ring_tail == p->ring_head)
		return p->head;
	return p->body_ring[p->ring_tail];
}

/* Fill static turns-to-vacate countdown per square (1 = vacates next turn; keeps max for stacked tails). */
static inline void fill_player_vacate(const struct player *p, u8 vacate[SQUARE_NB])
{
	u8 grow_off = p->grow;
	u8 idx = p->ring_tail;
	u8 count = (u8)((p->ring_head - p->ring_tail) & (MAX_SIZE - 1));

	for (u8 k = 0; k < count; k++) {
		enum square sq = p->body_ring[idx];
		if (sq < SQUARE_NB) {
			i32 val = (i32)k + 1 + (i32)grow_off;
			u8 v = val > 127 ? 127 : (u8)val;
			if (v > vacate[sq])
				vacate[sq] = v;
		}
		ring_next(&idx);
	}
	if (p->head < SQUARE_NB) {
		i32 val = (i32)count + 1 + (i32)grow_off;
		u8 v = val > 127 ? 127 : (u8)val;
		if (v > vacate[p->head])
			vacate[p->head] = v;
	}
}

void init_player(struct player *p);
void init_gamestate(struct gamestate *state);
void init_pseudo_moves(void);
void init_scores(void);
void set_player_sq(struct player *p, enum square sq);

void apply_snake(struct player *p, enum square move_sq, bool ate);
void do_move(struct gamestate *state, struct player *p, enum square move_sq);
void do_turn(struct gamestate *state, struct joint_move m, struct undo_turn *u);
void undo_turn(struct gamestate *state, const struct undo_turn *u);

u8 gen_safe_moves(const struct gamestate *state, const struct player *self, const struct player *other,
		  struct move_list *out);
void gen_legal_moves(const struct gamestate *state, const struct player *self, const struct player *other,
		     struct move_list *out);

bool is_terminal(const struct gamestate *state);
bool terminal_score(const struct gamestate *state, i32 ply, i32 *score);
i32 eval(const struct gamestate *state);

void print_gamestate(const struct gamestate *state);
