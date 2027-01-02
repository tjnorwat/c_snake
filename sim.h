#pragma once

#include <string.h>

#include "position.h"
#include "search.h"

/*
 * Exact 64-byte training sample written by selfplay and read by train/train_nnue.py.
 * NumPy dtype: "<6Q7BbHhI"
 */
struct train_record {
	u64 white_body_lo;
	u64 white_body_hi;
	u64 black_body_lo;
	u64 black_body_hi;
	u64 food_lo;
	u64 food_hi;
	u8 white_head;
	u8 black_head;
	u8 white_health;
	u8 black_health;
	u8 white_len;
	u8 black_len;
	u8 flags; /* bit0: !tail_vacates(white), bit1: !tail_vacates(black) */
	i8 outcome; /* -1 black win, 0 draw, +1 white win (white's view) */
	i16 score; /* clamped white-view search score */
	u16 pad;
	u32 game_id;
};

static_assert(sizeof(struct train_record) == 64);

/*
 * 192-byte tail- and vacate-aware training sample (TRV2, selfplay --format v2).
 * NumPy dtype: "<6Q7BbH2BI121B7B"
 */
struct train_record_v2 {
	u64 white_body_lo;
	u64 white_body_hi;
	u64 black_body_lo;
	u64 black_body_hi;
	u64 food_lo;
	u64 food_hi;
	u8 white_head;
	u8 black_head;
	u8 white_health;
	u8 black_health;
	u8 white_len;
	u8 black_len;
	u8 flags;      /* bit0: !tail_vacates(white), bit1: !tail_vacates(black) */
	i8 outcome;    /* -1 black win, 0 draw, +1 white win (white's view) */
	i16 score;     /* clamped white-view search score */
	u8 white_tail; /* player_tail_sq(&white) */
	u8 black_tail; /* player_tail_sq(&black) */
	u32 game_id;
	u8 vacate[SQUARE_NB];
	u8 pad2[7];
};

static_assert(sizeof(struct train_record_v2) == 192);

/*
 * Exact 296-byte lossless game-state snapshot for seeding endgame rollouts (BSLD).
 * Body arrays store squares head -> tail (matching Battlesnake API body order).
 * NumPy dtype: "<2QIH4B2b4BbB6B128B128B"
 */
constexpr u8 SEED_FLAG_ONLINE = 1u << 0;
constexpr u8 SEED_FLAG_LOSS = 1u << 1;

struct seed_position {
	u64 food_lo;
	u64 food_hi;
	u32 game_id;
	u16 turn;
	u8 w_len;
	u8 b_len;
	u8 w_body_n;
	u8 b_body_n;
	i8 w_health;
	i8 b_health;
	u8 w_dir;
	u8 b_dir;
	u8 w_grow;
	u8 b_grow;
	i8 outcome; /* -1 black win, 0 draw, +1 white win (white's view), 2 unknown */
	u8 flags;   /* SEED_FLAG_* */
	u8 pad[6];
	u8 w_body[MAX_SIZE]; /* [0]=head .. [w_body_n-1]=tail */
	u8 b_body[MAX_SIZE]; /* [0]=head .. [b_body_n-1]=tail */
};

static_assert(sizeof(struct seed_position) == 296);

static inline bool sim_pack_player_seed(const struct player *p, u8 out_body[MAX_SIZE], u8 *out_n)
{
	if (p->head >= SQUARE_NB)
		return false;
	u8 count = (u8)((p->ring_head - p->ring_tail) & (MAX_SIZE - 1));
	if ((u32)count + 1u > MAX_SIZE)
		return false;
	out_body[0] = (u8)p->head;
	for (u8 k = 0; k < count; k++) {
		u8 idx = (u8)((p->ring_head - 1u - k) & (MAX_SIZE - 1));
		enum square sq = p->body_ring[idx];
		if (sq >= SQUARE_NB)
			return false;
		out_body[k + 1] = (u8)sq;
	}
	*out_n = (u8)(count + 1u);
	return true;
}

static inline bool sim_fill_seed(struct seed_position *s, const struct gamestate *gs, u32 game_id,
				 u16 turn, i8 outcome, u8 flags)
{
	u8 wn = 0, bn = 0;

	memset(s, 0, sizeof(*s));
	if (!sim_pack_player_seed(&gs->white, s->w_body, &wn) ||
	    !sim_pack_player_seed(&gs->black, s->b_body, &bn))
		return false;
	s->food_lo = gs->food.lo;
	s->food_hi = gs->food.hi;
	s->game_id = game_id;
	s->turn = turn;
	s->w_len = gs->white.length;
	s->b_len = gs->black.length;
	s->w_body_n = wn;
	s->b_body_n = bn;
	s->w_health = gs->white.health;
	s->b_health = gs->black.health;
	s->w_dir = (u8)(gs->white.dir < DIR_STATE_NB ? gs->white.dir : DIR_NONE);
	s->b_dir = (u8)(gs->black.dir < DIR_STATE_NB ? gs->black.dir : DIR_NONE);
	s->w_grow = gs->white.grow;
	s->b_grow = gs->black.grow;
	s->outcome = outcome;
	s->flags = flags;
	return true;
}

static inline bool sim_unpack_player_seed(struct player *p, const u8 body[MAX_SIZE], u8 n, u8 len,
					  i8 health, u8 dir, u8 grow)
{
	if (n < 1 || n > MAX_SIZE || len < 1 || len > SQUARE_NB || health < 1 || health > MAX_HEALTH ||
	    dir >= DIR_STATE_NB || grow > 127)
		return false;
	init_player(p);
	if (body[0] >= SQUARE_NB)
		return false;
	p->head = (enum square)body[0];
	bool all_head_from_tail = true;
	for (i32 i = (i32)n - 1; i >= 1; i--) {
		if (body[i] >= SQUARE_NB)
			return false;
		enum square sq = (enum square)body[i];
		p->body_ring[p->ring_head] = sq;
		if (sq != p->head) {
			all_head_from_tail = false;
			bb_set_sq(&p->body, sq);
		} else if (!all_head_from_tail) {
			return false;
		}
		ring_next(&p->ring_head);
	}
	p->length = len;
	p->health = health;
	p->dir = all_head_from_tail ? DIR_NONE : (enum direction)dir;
	p->grow = grow;
	return true;
}

static inline bool sim_load_seed(struct gamestate *gs, const struct seed_position *s)
{
	if ((s->food_hi & ~0x01ffffffffffffffULL) != 0)
		return false;
	init_gamestate(gs);
	if (!sim_unpack_player_seed(&gs->white, s->w_body, s->w_body_n, s->w_len, s->w_health, s->w_dir,
				    s->w_grow) ||
	    !sim_unpack_player_seed(&gs->black, s->b_body, s->b_body_n, s->b_len, s->b_health, s->b_dir,
				    s->b_grow))
		return false;
	gs->food.lo = s->food_lo;
	gs->food.hi = s->food_hi;
	if (is_terminal(gs))
		return false;
	return true;
}

struct sim_rng {
	u64 s;
};

static inline u64 sim_rng_u64(struct sim_rng *rng)
{
	u64 z = (rng->s += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

static inline u32 sim_rng_below(struct sim_rng *rng, u32 bound)
{
	return bound ? (u32)(sim_rng_u64(rng) % (u64)bound) : 0;
}

static inline i32 sim_food_count(const struct bitboard *food)
{
	return __builtin_popcountll(food->lo) + __builtin_popcountll(food->hi);
}

static inline void sim_place_food_random(struct gamestate *gs, struct sim_rng *rng, i32 count)
{
	enum square empty[SQUARE_NB];

	for (i32 k = 0; k < count; k++) {
		i32 n = 0;

		for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
			if (gs->white.head == sq || gs->black.head == sq)
				continue;
			if (bb_test_sq(&gs->white.body, sq) || bb_test_sq(&gs->black.body, sq))
				continue;
			if (bb_test_sq(&gs->food, sq))
				continue;
			empty[n++] = sq;
		}
		if (n == 0)
			return;
		bb_set_sq(&gs->food, empty[sim_rng_below(rng, (u32)n)]);
	}
}

/*
 * Official Battlesnake Standard 11x11 starting food placement:
 * 1 food diagonally adjacent to each snake, never strictly closer to center (F6)
 * and never on a board corner (A1/A11/K1/K11) -> exact 2 valid outer diagonals per spawn.
 */
static inline void sim_place_start_food(struct gamestate *gs, enum square start, struct sim_rng *rng)
{
	enum square cands[4];
	u32 nc = 0;
	i32 f = (i32)file_of(start);
	i32 r = (i32)rank_of(start);
	i32 d_start = (f > FILE_F ? f - FILE_F : FILE_F - f) + (r > RANK_6 ? r - RANK_6 : RANK_6 - r);

	for (i32 df = -1; df <= 1; df += 2) {
		for (i32 dr = -1; dr <= 1; dr += 2) {
			i32 nf = f + df;
			i32 nr = r + dr;
			if (nf < 0 || nf >= FILE_NB || nr < 0 || nr >= RANK_NB)
				continue;
			/* Exclude the 4 outer board corners (matches standard.go placeFoodFixed). */
			if ((nf == 0 || nf == FILE_NB - 1) && (nr == 0 || nr == RANK_NB - 1))
				continue;
			i32 d_food = (nf > FILE_F ? nf - FILE_F : FILE_F - nf) +
				     (nr > RANK_6 ? nr - RANK_6 : RANK_6 - nr);
			if (d_food < d_start)
				continue;
			enum square sq = make_sq((enum rank)nr, (enum file)nf);
			if (sq == gs->white.head || sq == gs->black.head || bb_test_sq(&gs->food, sq))
				continue;
			cands[nc++] = sq;
		}
	}

	if (nc > 0)
		bb_set_sq(&gs->food, cands[sim_rng_below(rng, nc)]);
}

/*
 * Standard 11x11 Battlesnake Duels opening:
 * 50% corner-vs-corner, 50% edge-vs-edge (never corner-vs-edge),
 * stacked turn-0 snakes with all 4 moves legal (DIR_NONE),
 * plus 1 outer-diagonal food per snake and center food at F6.
 */
static inline void sim_init_opening(struct gamestate *gs, struct sim_rng *rng)
{
	static const enum square corner_spawns[4] = {
		SQ_B2, SQ_B10, SQ_J2, SQ_J10,
	};
	static const enum square edge_spawns[4] = {
		SQ_B6, SQ_F2, SQ_F10, SQ_J6,
	};
	const enum square *pool = sim_rng_below(rng, 2) == 0 ? corner_spawns : edge_spawns;
	u32 wi = sim_rng_below(rng, 4);
	u32 bi = sim_rng_below(rng, 3);

	if (bi >= wi)
		bi++;

	init_gamestate(gs);
	set_player_sq(&gs->white, pool[wi]);
	set_player_sq(&gs->black, pool[bi]);

	sim_place_start_food(gs, pool[wi], rng);
	sim_place_start_food(gs, pool[bi], rng);
	if (gs->white.head != SQ_F6 && gs->black.head != SQ_F6)
		bb_set_sq(&gs->food, SQ_F6);
}

static inline void sim_spawn_food_custom(struct gamestate *gs, struct sim_rng *rng,
					 i32 min_food, i32 spawn_chance_pct)
{
	i32 count = sim_food_count(&gs->food);

	if (count < min_food)
		sim_place_food_random(gs, rng, min_food - count);
	else if (sim_rng_below(rng, 100) < (u32)spawn_chance_pct)
		sim_place_food_random(gs, rng, 1);
}

/* Battlesnake Standard defaults: minimumFood=1, foodSpawnChance=15. */
static inline void sim_spawn_food(struct gamestate *gs, struct sim_rng *rng)
{
	sim_spawn_food_custom(gs, rng, 1, 15);
}

static inline enum square sim_pick_move_timed(const struct gamestate *gs, int side, i32 depth,
					      const struct nnue_net *net, i32 *out_score, u64 *out_nodes,
					      i64 node_limit, i32 time_limit_ms)
{
	struct gamestate view = *gs;
	struct search_result res;

	if (side == 1) {
		view.white = gs->black;
		view.black = gs->white;
	}

	res = iterative_deepening_timed(&view, depth, net, out_nodes, node_limit, time_limit_ms);

	if (out_score)
		*out_score = side == 0 ? res.score : -res.score;

	if (res.best_move == SQ_NONE) {
		const struct player *p = side == 0 ? &gs->white : &gs->black;
		enum direction d = p->dir < DIR_STATE_NB ? p->dir : DIR_NONE;
		const struct move_list *pseudo = &pseudo_moves[p->head][d];

		return pseudo->count ? pseudo->sq[0] : p->head;
	}
	return res.best_move;
}

static inline enum square sim_pick_move(const struct gamestate *gs, int side, i32 depth,
					const struct nnue_net *net, i32 *out_score, u64 *out_nodes,
					i64 node_limit)
{
	return sim_pick_move_timed(gs, side, depth, net, out_score, out_nodes, node_limit, 0);
}

static inline enum square sim_random_legal_move(const struct gamestate *gs, int side, struct sim_rng *rng)
{
	struct move_list ml;
	const struct player *self = side == 0 ? &gs->white : &gs->black;
	const struct player *other = side == 0 ? &gs->black : &gs->white;

	gen_legal_moves(gs, self, other, &ml);
	if (ml.count == 0)
		return self->head;
	return ml.sq[sim_rng_below(rng, ml.count)];
}

/* Returns -1 (black win), 0 (draw), +1 (white win), or 2 (ongoing). */
static inline i8 sim_outcome(const struct gamestate *gs, i32 turn, i32 max_turns)
{
	i32 score;

	if (terminal_score(gs, 0, &score)) {
		if (score > 0)
			return 1;
		if (score < 0)
			return -1;
		return 0;
	}
	if (turn >= max_turns)
		return 0;
	return 2;
}

static inline void sim_fill_record(struct train_record *rec, const struct gamestate *gs, i32 score,
				   u32 game_id)
{
	memset(rec, 0, sizeof(*rec));
	rec->white_body_lo = gs->white.body.lo;
	rec->white_body_hi = gs->white.body.hi;
	rec->black_body_lo = gs->black.body.lo;
	rec->black_body_hi = gs->black.body.hi;
	rec->food_lo = gs->food.lo;
	rec->food_hi = gs->food.hi;
	rec->white_head = (u8)gs->white.head;
	rec->black_head = (u8)gs->black.head;
	rec->white_health = gs->white.health < 0 ? 0 : (u8)gs->white.health;
	rec->black_health = gs->black.health < 0 ? 0 : (u8)gs->black.health;
	rec->white_len = gs->white.length;
	rec->black_len = gs->black.length;
	rec->flags = (u8)((tail_vacates(&gs->white) ? 0u : 1u) | (tail_vacates(&gs->black) ? 0u : 2u));
	if (score > 32000)
		score = 32000;
	if (score < -32000)
		score = -32000;
	rec->score = (i16)score;
	rec->game_id = game_id;
}

static inline void sim_fill_record_v2(struct train_record_v2 *rec, const struct gamestate *gs, i32 score,
				      u32 game_id)
{
	memset(rec, 0, sizeof(*rec));
	rec->white_body_lo = gs->white.body.lo;
	rec->white_body_hi = gs->white.body.hi;
	rec->black_body_lo = gs->black.body.lo;
	rec->black_body_hi = gs->black.body.hi;
	rec->food_lo = gs->food.lo;
	rec->food_hi = gs->food.hi;
	rec->white_head = (u8)gs->white.head;
	rec->black_head = (u8)gs->black.head;
	rec->white_health = gs->white.health < 0 ? 0 : (u8)gs->white.health;
	rec->black_health = gs->black.health < 0 ? 0 : (u8)gs->black.health;
	rec->white_len = gs->white.length;
	rec->black_len = gs->black.length;
	rec->flags = (u8)((tail_vacates(&gs->white) ? 0 : 1) | (tail_vacates(&gs->black) ? 0 : 2));
	rec->score = score > 32767 ? 32767 : (score < -32768 ? -32768 : (i16)score);
	rec->white_tail = (u8)player_tail_sq(&gs->white);
	rec->black_tail = (u8)player_tail_sq(&gs->black);
	rec->game_id = game_id;
	fill_player_vacate(&gs->white, rec->vacate);
	fill_player_vacate(&gs->black, rec->vacate);
}
