#include <string.h>

#include "search.h"

/* ~1M entries; each is 16 bytes → ~16MB */
constexpr u32 TT_SIZE = 1u << 20;
constexpr u32 TT_MASK = TT_SIZE - 1;
constexpr i32 MATE_BOUND = SCORE_MATE - 1000;

enum {
	ZOB_WHITE_BODY,
	ZOB_BLACK_BODY,
	ZOB_FOOD,
	ZOB_KIND_NB,
};

struct tt_entry {
	u64 key;
	i32 score;
	i16 depth;
	u8 flag;
	u8 pad;
};

static_assert(sizeof(struct tt_entry) == 16);

static struct tt_entry tt[TT_SIZE];

static u64 zob_sq[ZOB_KIND_NB][SQUARE_NB];
static u64 zob_head[2][SQUARE_NB];
static u64 zob_dir[2][DIR_NB];
static u64 zob_health[2][MAX_HEALTH + 1];
static u64 zob_length[2][MAX_SIZE + 1];
static u64 zob_tail_stuck[2][2];

static u64 splitmix64(u64 *state)
{
	u64 z = (*state += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

void tt_init(void)
{
	u64 rng = 0xc0ffeeull ^ 0x9e3779b97f4a7c15ULL;

	for (int k = 0; k < ZOB_KIND_NB; k++)
		for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++)
			zob_sq[k][sq] = splitmix64(&rng);

	for (int side = 0; side < 2; side++) {
		for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++)
			zob_head[side][sq] = splitmix64(&rng);
		for (enum direction d = DIR_N; d < DIR_NB; d++)
			zob_dir[side][d] = splitmix64(&rng);
		for (int h = 0; h <= MAX_HEALTH; h++)
			zob_health[side][h] = splitmix64(&rng);
		for (int len = 0; len <= MAX_SIZE; len++)
			zob_length[side][len] = splitmix64(&rng);
		zob_tail_stuck[side][0] = splitmix64(&rng);
		zob_tail_stuck[side][1] = splitmix64(&rng);
	}

	tt_clear();
}

void tt_clear(void)
{
	memset(tt, 0, sizeof(tt));
}

static void xor_bb(u64 *key, const struct bitboard *bb, int kind)
{
	u64 lo = bb->lo;
	u64 hi = bb->hi;

	while (lo) {
		i32 bit = __builtin_ctzll(lo);
		*key ^= zob_sq[kind][bit];
		lo &= lo - 1;
	}
	while (hi) {
		i32 bit = __builtin_ctzll(hi);
		*key ^= zob_sq[kind][64 + bit];
		hi &= hi - 1;
	}
}

static void xor_player(u64 *key, const struct player *p, int side)
{
	u8 tail_stuck = tail_vacates(p) ? 0 : 1;
	i8 health = p->health;
	u8 length = p->length;

	if (health < 0)
		health = 0;
	if (health > MAX_HEALTH)
		health = MAX_HEALTH;
	if (length > MAX_SIZE)
		length = MAX_SIZE;

	xor_bb(key, &p->body, side == 0 ? ZOB_WHITE_BODY : ZOB_BLACK_BODY);

	if (p->head < SQUARE_NB)
		*key ^= zob_head[side][p->head];
	if (p->dir < DIR_NB)
		*key ^= zob_dir[side][p->dir];

	*key ^= zob_health[side][health];
	*key ^= zob_length[side][length];
	*key ^= zob_tail_stuck[side][tail_stuck];
}

u64 hash_gamestate(const struct gamestate *state)
{
	u64 key = 0;

	xor_player(&key, &state->white, 0);
	xor_player(&key, &state->black, 1);
	xor_bb(&key, &state->food, ZOB_FOOD);
	return key;
}

static i32 min_i32(i32 a, i32 b)
{
	return a < b ? a : b;
}

static i32 max_i32(i32 a, i32 b)
{
	return a > b ? a : b;
}

static i32 score_to_tt(i32 score, i32 ply)
{
	if (score >= MATE_BOUND)
		return score + ply;
	if (score <= -MATE_BOUND)
		return score - ply;
	return score;
}

static i32 score_from_tt(i32 score, i32 ply)
{
	if (score >= MATE_BOUND)
		return score - ply;
	if (score <= -MATE_BOUND)
		return score + ply;
	return score;
}

static bool tt_probe(u64 key, i32 depth, i32 alpha, i32 beta, i32 ply, i32 *score)
{
	struct tt_entry *e = &tt[key & TT_MASK];

	if (e->key != key || e->depth < depth)
		return false;

	i32 s = score_from_tt(e->score, ply);

	if (e->flag == TT_EXACT) {
		*score = s;
		return true;
	}
	if (e->flag == TT_LOWER && s >= beta) {
		*score = s;
		return true;
	}
	if (e->flag == TT_UPPER && s <= alpha) {
		*score = s;
		return true;
	}
	return false;
}

static void tt_store(u64 key, i32 depth, i32 score, u8 flag, i32 ply)
{
	struct tt_entry *e = &tt[key & TT_MASK];

	/* prefer deeper entries; replace same-key always */
	if (e->key == key && e->depth > depth)
		return;

	e->key = key;
	e->depth = (i16)depth;
	e->score = score_to_tt(score, ply);
	e->flag = flag;
}

i32 maximin(struct gamestate *state, i32 depth, i32 alpha, i32 beta, i32 ply)
{
	struct move_list wmoves, bmoves;
	struct undo_turn undo;
	i32 score;
	i32 best;
	i32 alpha_orig = alpha;
	u64 key = hash_gamestate(state);

	if (terminal_score(state, ply, &score))
		return score;

	if (depth == 0)
		return eval(state);

	if (tt_probe(key, depth, alpha, beta, ply, &score))
		return score;

	gen_legal_moves(state, &state->white, &state->black, &wmoves);
	gen_legal_moves(state, &state->black, &state->white, &bmoves);

	if (wmoves.count == 0)
		return -SCORE_MATE + ply;
	if (bmoves.count == 0)
		return SCORE_MATE - ply;

	best = -SCORE_INF;

	for (u8 wi = 0; wi < wmoves.count; wi++) {
		i32 worst = SCORE_INF;

		for (u8 bi = 0; bi < bmoves.count; bi++) {
			struct joint_move m = {
				.white = wmoves.sq[wi],
				.black = bmoves.sq[bi],
			};

			do_turn(state, m, &undo);
			score = maximin(state, depth - 1, alpha, beta, ply + 1);
			undo_turn(state, &undo);

			worst = min_i32(worst, score);
			if (worst <= alpha)
				break;
		}

		best = max_i32(best, worst);
		alpha = max_i32(alpha, best);
		if (alpha >= beta)
			break;
	}

	u8 flag = TT_EXACT;
	if (best <= alpha_orig)
		flag = TT_UPPER;
	else if (best >= beta)
		flag = TT_LOWER;

	tt_store(key, depth, best, flag, ply);
	return best;
}

static enum square root_search(struct gamestate *state, i32 depth, i32 *out_score)
{
	struct move_list wmoves, bmoves;
	struct undo_turn undo;
	enum square best_move = SQ_NONE;
	i32 best = -SCORE_INF;
	i32 alpha = -SCORE_INF;
	i32 beta = SCORE_INF;

	gen_legal_moves(state, &state->white, &state->black, &wmoves);
	gen_legal_moves(state, &state->black, &state->white, &bmoves);

	if (wmoves.count == 0) {
		*out_score = -SCORE_MATE;
		return SQ_NONE;
	}

	best_move = wmoves.sq[0];

	for (u8 wi = 0; wi < wmoves.count; wi++) {
		i32 worst = SCORE_INF;

		if (bmoves.count == 0) {
			worst = SCORE_MATE - 1;
		} else {
			for (u8 bi = 0; bi < bmoves.count; bi++) {
				struct joint_move m = {
					.white = wmoves.sq[wi],
					.black = bmoves.sq[bi],
				};
				i32 score;

				do_turn(state, m, &undo);
				score = maximin(state, depth - 1, alpha, beta, 1);
				undo_turn(state, &undo);

				worst = min_i32(worst, score);
			}
		}

		if (worst > best) {
			best = worst;
			best_move = wmoves.sq[wi];
		}
		alpha = max_i32(alpha, best);
	}

	*out_score = best;
	return best_move;
}

struct search_result iterative_deepening(struct gamestate *state, i32 max_depth)
{
	struct search_result result = {
		.best_move = SQ_NONE,
		.score = 0,
		.depth = 0,
	};

	if (max_depth < 1)
		max_depth = 1;

	tt_clear();

	for (i32 depth = 1; depth <= max_depth; depth++) {
		i32 score;
		enum square move = root_search(state, depth, &score);

		result.best_move = move;
		result.score = score;
		result.depth = depth;

		if (score >= SCORE_MATE - depth || score <= -SCORE_MATE + depth)
			break;
	}

	return result;
}
