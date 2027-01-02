#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "position.h"

struct move_list pseudo_moves[SQUARE_NB][DIR_STATE_NB];
i32 score_board[SQUARE_NB];

void init_player(struct player *p)
{
	memset(p->body_ring, SQ_NONE, sizeof(p->body_ring));
	p->body = (struct bitboard){
		.lo = 0ULL,
		.hi = 0ULL,
	};
	p->ring_head = 0;
	p->ring_tail = 0;
	p->head = SQ_NONE;
	p->health = 100;
	p->length = 3;
	p->grow = 0;
	p->dir = DIR_N;
}

void init_gamestate(struct gamestate *state)
{
	init_player(&state->white);
	init_player(&state->black);
	state->food = (struct bitboard){
		.lo = 0ULL,
		.hi = 0ULL,
	};
}

void init_pseudo_moves(void)
{
	struct move_list *m_list;
	enum direction reverse;

	for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
		for (enum direction facing = DIR_N; facing < DIR_NB; facing++) {
			m_list = &pseudo_moves[sq][facing];
			reverse = opp[facing];

			m_list->count = 0;

			for (enum direction cand = DIR_N; cand < DIR_NB; cand++) {
				if (cand == reverse)
					continue;
				if (!can_step_in_dir(sq, cand))
					continue;
				m_list->sq[m_list->count++] = (enum square)(sq + dir_delta[cand]);
			}
		}

		/* Turn-0 stacked start (no neck direction): all in-bounds orthogonal moves are legal. */
		m_list = &pseudo_moves[sq][DIR_NONE];
		m_list->count = 0;
		for (enum direction cand = DIR_N; cand < DIR_NB; cand++) {
			if (!can_step_in_dir(sq, cand))
				continue;
			m_list->sq[m_list->count++] = (enum square)(sq + dir_delta[cand]);
		}
	}
}

/*
 * Prefer mid-board without forcing the exact center.
 *
 * Chebyshev distance from board center (F6):
 *   d <= 2  → flat max (bounding box D4–H8)
 *   d  > 2  → fall off linearly to 0 on the outer rim (A/K and ranks 1/11)
 */
void init_scores(void)
{
	constexpr i32 CENTER_FILE = FILE_F;
	constexpr i32 CENTER_RANK = RANK_6;
	constexpr i32 PLATEAU_RADIUS = 2;
	constexpr i32 CENTER_SCORE = 20;
	constexpr i32 MAX_DIST = FILE_NB / 2; /* 5 on 11x11 */

	for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
		i32 df = abs((i32)file_of(sq) - CENTER_FILE);
		i32 dr = abs((i32)rank_of(sq) - CENTER_RANK);
		i32 d = df > dr ? df : dr;

		if (d <= PLATEAU_RADIUS)
			score_board[sq] = CENTER_SCORE;
		else
			/* d == 5 on the rim → 0 */
			score_board[sq] = CENTER_SCORE * (MAX_DIST - d) / (MAX_DIST - PLATEAU_RADIUS);
	}
}

void set_player_sq(struct player *p, enum square sq)
{
	p->head = sq;
	p->dir = DIR_NONE;

	/* coiled start: ring placeholders; head is not on the body bitboard */
	p->body_ring[p->ring_head] = sq;
	ring_next(&p->ring_head);
	p->body_ring[p->ring_head] = sq;
	ring_next(&p->ring_head);
}

void apply_snake(struct player *p, enum square move_sq, bool ate)
{
	const bool keep_tail = p->grow > 0;
	enum square old_head = p->head;

	if (keep_tail)
		p->grow--;

	bb_set_sq(&p->body, old_head);
	p->body_ring[p->ring_head] = old_head;
	ring_next(&p->ring_head);

	p->dir = dir_from_step(old_head, move_sq);
	p->head = move_sq;

	if (ate) {
		p->grow++;
		p->length++;
		p->health = MAX_HEALTH;
	} else {
		p->health--;
	}

	if (!keep_tail) {
		enum square tail = p->body_ring[p->ring_tail];

		ring_next(&p->ring_tail);
		/* Keep bit set if another copy of this segment remains at the new tail (stacked start/post-eat). */
		if (p->ring_tail == p->ring_head || tail != p->body_ring[p->ring_tail])
			bb_clear_sq(&p->body, tail);
	}
}

void do_move(struct gamestate *state, struct player *p, enum square move_sq)
{
	bool ate = bb_test_sq(&state->food, move_sq);

	if (ate)
		bb_clear_sq(&state->food, move_sq);

	apply_snake(p, move_sq, ate);
}

void do_turn(struct gamestate *state, struct joint_move m, struct undo_turn *u)
{
	bool w_eat = bb_test_sq(&state->food, m.white);
	bool b_eat = bb_test_sq(&state->food, m.black);

	u->white = state->white;
	u->black = state->black;
	u->food = state->food;

	if (w_eat)
		bb_clear_sq(&state->food, m.white);
	if (b_eat && m.black != m.white)
		bb_clear_sq(&state->food, m.black);

	apply_snake(&state->white, m.white, w_eat);
	apply_snake(&state->black, m.black, b_eat);
}

void undo_turn(struct gamestate *state, const struct undo_turn *u)
{
	state->white = u->white;
	state->black = u->black;
	state->food = u->food;
}

u8 gen_safe_moves(const struct gamestate *state, const struct player *self, const struct player *other,
		  struct move_list *out)
{
	enum direction d = self->dir < DIR_STATE_NB ? self->dir : DIR_NONE;
	const struct move_list *pseudo = &pseudo_moves[self->head][d];
	enum square self_tail = self->body_ring[self->ring_tail];
	enum square other_tail = other->body_ring[other->ring_tail];
	bool self_tail_vacates = tail_vacates(self);
	bool other_tail_vacates = tail_vacates(other);

	(void)state;
	out->count = 0;

	for (u8 i = 0; i < pseudo->count; i++) {
		enum square sq = pseudo->sq[i];
		bool blocked = false;

		if (bb_test_sq(&self->body, sq)) {
			if (!(self_tail_vacates && sq == self_tail))
				blocked = true;
		}
		if (!blocked && bb_test_sq(&other->body, sq)) {
			if (!(other_tail_vacates && sq == other_tail))
				blocked = true;
		}

		if (!blocked)
			out->sq[out->count++] = sq;
	}

	return out->count;
}

void gen_legal_moves(const struct gamestate *state, const struct player *self, const struct player *other,
		     struct move_list *out)
{
	if (gen_safe_moves(state, self, other, out) == 0) {
		enum direction d = self->dir < DIR_STATE_NB ? self->dir : DIR_NONE;
		/* no safe squares: still emit pseudos so search can score deaths */
		*out = pseudo_moves[self->head][d];
	}
}

static void death_flags(const struct gamestate *state, bool *white_dead, bool *black_dead)
{
	const struct player *w = &state->white;
	const struct player *b = &state->black;

	*white_dead = false;
	*black_dead = false;

	if (is_head_collision(w, b)) {
		if (w->length > b->length)
			*black_dead = true;
		else if (b->length > w->length)
			*white_dead = true;
		else {
			*white_dead = true;
			*black_dead = true;
		}
	} else {
		if (is_collide_with_self(w) || is_collide_with_other(w, b))
			*white_dead = true;
		if (is_collide_with_self(b) || is_collide_with_other(b, w))
			*black_dead = true;
	}

	if (w->health <= 0)
		*white_dead = true;
	if (b->health <= 0)
		*black_dead = true;
}

bool is_terminal(const struct gamestate *state)
{
	bool white_dead, black_dead;

	death_flags(state, &white_dead, &black_dead);
	return white_dead || black_dead;
}

bool terminal_score(const struct gamestate *state, i32 ply, i32 *score)
{
	bool white_dead, black_dead;

	death_flags(state, &white_dead, &black_dead);

	if (!white_dead && !black_dead)
		return false;

	if (white_dead && black_dead)
		*score = 0;
	else if (white_dead)
		*score = -SCORE_MATE + ply;
	else
		*score = SCORE_MATE - ply;

	return true;
}

static i32 manhattan(enum square a, enum square b)
{
	return abs((i32)rank_of(a) - (i32)rank_of(b)) + abs((i32)file_of(a) - (i32)file_of(b));
}

/* Large if no food left. */
static i32 nearest_food_dist(const struct gamestate *state, enum square head)
{
	struct bitboard food = state->food;
	i32 best = FILE_NB + RANK_NB;

	if (!food.lo && !food.hi)
		return best;

	while (food.lo || food.hi) {
		enum square sq = lsb(&food);
		i32 d = manhattan(head, sq);

		if (d < best)
			best = d;
		bb_clear_sq(&food, sq);
	}

	return best;
}

static i32 low_health_penalty(i8 health)
{
	if (health >= 40)
		return 0;
	return (40 - health) * 25;
}

i32 eval(const struct gamestate *state)
{
	const struct player *w = &state->white;
	const struct player *b = &state->black;
	i32 score = 0;
	i32 w_food = nearest_food_dist(state, w->head);
	i32 b_food = nearest_food_dist(state, b->head);

	/* Length is the main goal; catch-up/eating must beat tiny health quirks. */
	score += ((i32)w->length - (i32)b->length) * 500;

	/*
	 * Health only matters when low. Using raw health-diff made the search
	 * delay eating so the opponent burned a couple HP first ("circling").
	 */
	score -= low_health_penalty(w->health);
	score += low_health_penalty(b->health);

	/* Prefer being closer to food than the opponent. */
	score += (b_food - w_food) * 40;

	/* Soft center preference (rim bad, mid plateau flat). */
	if (w->head < SQUARE_NB)
		score += score_board[w->head];
	if (b->head < SQUARE_NB)
		score -= score_board[b->head];

	return score;
}

void print_gamestate(const struct gamestate *state)
{
	enum square sq;

	for (enum rank r = RANK_11; r >= RANK_1; r--) {
		printf("%s ", rank_names[r]);
		for (enum file f = FILE_A; f < FILE_NB; f++) {
			sq = make_sq(r, f);

			if (state->white.head == sq)
				printf(" W ");
			else if (state->black.head == sq)
				printf(" B ");
			else if (bb_test_sq(&state->white.body, sq))
				printf(" 1 ");
			else if (bb_test_sq(&state->black.body, sq))
				printf(" 2 ");
			else if (bb_test_sq(&state->food, sq))
				printf(" F ");
			else
				printf(" . ");
		}
		printf("\n");
	}

	printf("   ");
	for (enum file f = FILE_A; f < FILE_NB; f++)
		printf(" %s ", file_names[f]);
	printf("\n\n");
}
