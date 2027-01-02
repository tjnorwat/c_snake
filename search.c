#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "search.h"

static u64 search_now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}

/* Default 256K 4-way 64B buckets (16 MB); auto-grows to 1M 4-way buckets (64 MB, L3-resident) for Lazy SMP threads >= 4. */
constexpr u32 TT_DEFAULT_SIZE = 1u << 18;
constexpr u32 TT_SMP_SIZE = 1u << 20;
constexpr i32 MATE_BOUND = SCORE_MATE - 1000;
constexpr i32 MAX_SEARCH_PLY = 128;
constexpr i32 MAX_SEARCH_THREADS = 32;
constexpr i32 HIST_MAX = 1 << 28;

enum {
	ZOB_WHITE_BODY,
	ZOB_BLACK_BODY,
	ZOB_FOOD,
	ZOB_KIND_NB,
};

/*
 * Lockless XOR-keyed 16-byte TT entry (Stockfish-style):
 *   key  stores (hash_key ^ data)
 *   data packs:
 *     bits  0..31: score (i32)
 *     bits 32..39: depth (0..127)
 *     bits 40..41: flag  (TT_EXACT/LOWER/UPPER)
 *     bits 42..49: gen   (1..255)
 *     bits 50..56: best_w (0..121, SQ_NONE=121)
 *     bits 57..63: best_b (0..121, SQ_NONE=121)
 */
struct tt_entry {
	_Atomic u64 key;
	_Atomic u64 data;
};

static_assert(sizeof(struct tt_entry) == 16);

struct tt_bucket {
	struct tt_entry slot[4]; /* 4-way 64B cache-line bucket */
};

static_assert(sizeof(struct tt_bucket) == 64);

struct tt_slot {
	struct tt_bucket *table;
	u32 size;
	u32 mask;
	u8 gen;
	const struct nnue_net *owner_net;
	u32 owner_flags;
	i32 owner_contempt;
	bool reuse_valid;
};

static struct tt_slot g_tt_slots[2];
static i32 g_tt_cur_slot = 0;
static i32 g_num_threads = 1;

static struct tt_bucket *tt = nullptr;
static u32 tt_size = 0;
static u32 tt_mask = 0;
static u8 tt_gen = 1;
static bool g_tt_atexit = false;
static u32 g_default_flags = 0;
static i32 g_default_contempt = 0;
static const struct nnue_net *g_tt_owner_net = nullptr;
static u32 g_tt_owner_flags = 0;
static i32 g_tt_owner_contempt = 0;
static bool g_tt_reuse_valid = false;

static void tt_save_slot(void)
{
	struct tt_slot *s = &g_tt_slots[g_tt_cur_slot];
	s->table = tt;
	s->size = tt_size;
	s->mask = tt_mask;
	s->gen = tt_gen;
	s->owner_net = g_tt_owner_net;
	s->owner_flags = g_tt_owner_flags;
	s->owner_contempt = g_tt_owner_contempt;
	s->reuse_valid = g_tt_reuse_valid;
}

static void tt_load_slot(i32 slot)
{
	struct tt_slot *s = &g_tt_slots[slot];
	g_tt_cur_slot = slot;
	tt = s->table;
	tt_size = s->size;
	tt_mask = s->mask;
	tt_gen = s->gen ? s->gen : 1;
	g_tt_owner_net = s->owner_net;
	g_tt_owner_flags = s->owner_flags;
	g_tt_owner_contempt = s->owner_contempt;
	g_tt_reuse_valid = s->reuse_valid;
}

static void tt_free(void)
{
	tt_save_slot();
	for (int i = 0; i < 2; i++) {
		free(g_tt_slots[i].table);
		g_tt_slots[i] = (struct tt_slot){ 0 };
	}
	tt = nullptr;
	tt_size = 0;
	tt_mask = 0;
}

static void tt_ensure_size(u32 wanted)
{
	if (tt && tt_size >= wanted)
		return;
	struct tt_bucket *new_tt = calloc(wanted, sizeof(*new_tt));
	if (!new_tt)
		return;
	free(tt);
	tt = new_tt;
	tt_size = wanted;
	tt_mask = wanted - 1;
	tt_gen = 1;
	g_tt_reuse_valid = false;
	tt_save_slot();
	if (!g_tt_atexit) {
		atexit(tt_free);
		g_tt_atexit = true;
	}
}

void tt_set_slot(i32 slot)
{
	if (slot < 0 || slot > 1)
		return;
	if (slot != g_tt_cur_slot) {
		tt_save_slot();
		tt_load_slot(slot);
	}
	u32 wanted = g_num_threads >= 4 ? TT_SMP_SIZE : TT_DEFAULT_SIZE;
	if (!tt || tt_size < wanted)
		tt_ensure_size(wanted);
}

static inline u64 tt_pack(i32 score, i32 depth, u8 flag, u8 gen, enum square best_w, enum square best_b)
{
	u32 d = depth < 0 ? 0u : (depth > 127 ? 127u : (u32)depth);
	u32 bw = best_w <= SQ_NONE ? (u32)best_w : (u32)SQ_NONE;
	u32 bb = best_b <= SQ_NONE ? (u32)best_b : (u32)SQ_NONE;

	return ((u64)(u32)score) | ((u64)d << 32) | ((u64)(flag & 3u) << 40) | ((u64)gen << 42) |
	       ((u64)(bw & 0x7fu) << 50) | ((u64)(bb & 0x7fu) << 57);
}

static inline i32 tt_data_score(u64 d)
{
	return (i32)(u32)(d & 0xffffffffULL);
}

static inline i32 tt_data_depth(u64 d)
{
	return (i32)((d >> 32) & 0xffULL);
}

static inline u8 tt_data_flag(u64 d)
{
	return (u8)((d >> 40) & 0x3ULL);
}

static inline u8 tt_data_gen(u64 d)
{
	return (u8)((d >> 42) & 0xffULL);
}

static inline enum square tt_data_best_w(u64 d)
{
	return (enum square)((d >> 50) & 0x7fULL);
}

static inline enum square tt_data_best_b(u64 d)
{
	return (enum square)((d >> 57) & 0x7fULL);
}

static u64 zob_sq[ZOB_KIND_NB][SQUARE_NB];
static u64 zob_head[2][SQUARE_NB];
static u64 zob_dir[2][DIR_STATE_NB];
static u64 zob_health[2][MAX_HEALTH + 1];
static u64 zob_length[2][MAX_SIZE + 1];
static u64 zob_tail_stuck[2][2];
static u64 zob_vac[2][MAX_SIZE + 1];

static u64 splitmix64(u64 *state)
{
	u64 z = (*state += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

static inline void tt_zero_all(void)
{
	if (!tt)
		return;
	for (u32 i = 0; i < tt_size; i++) {
		for (int s = 0; s < 4; s++) {
			atomic_store_explicit(&tt[i].slot[s].key, 0ULL, memory_order_relaxed);
			atomic_store_explicit(&tt[i].slot[s].data, 0ULL, memory_order_relaxed);
		}
	}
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
		for (u8 d = 0; d < DIR_STATE_NB; d++)
			zob_dir[side][d] = splitmix64(&rng);
		for (int h = 0; h <= MAX_HEALTH; h++)
			zob_health[side][h] = splitmix64(&rng);
		for (int len = 0; len <= MAX_SIZE; len++) {
			zob_length[side][len] = splitmix64(&rng);
			zob_vac[side][len] = splitmix64(&rng);
		}
		zob_tail_stuck[side][0] = splitmix64(&rng);
		zob_tail_stuck[side][1] = splitmix64(&rng);
	}

	tt_ensure_size(TT_DEFAULT_SIZE);
	tt_zero_all();
	tt_gen = 1;
}

void tt_clear(void)
{
	tt_gen++;
	g_tt_reuse_valid = false;
	if (tt_gen == 0) {
		tt_zero_all();
		tt_gen = 1;
	}
}

static void tt_prepare(const struct nnue_net *net, u32 flags, i32 contempt)
{
	u32 key_flags = flags & (SEARCH_TACTICAL_EXT | SEARCH_CORRIDOR_EXT | SEARCH_CORRIDOR_BOTH_EXT |
				 SEARCH_NASH_ROOT);

	if ((flags & SEARCH_TT_REUSE) && g_tt_reuse_valid && net == g_tt_owner_net &&
	    key_flags == g_tt_owner_flags && contempt == g_tt_owner_contempt) {
		tt_gen++;
		if (tt_gen == 0) {
			tt_zero_all();
			tt_gen = 1;
		}
		return;
	}
	/* Full clear when switching evaluators/extension/contempt semantics under reuse mode. */
	if (flags & SEARCH_TT_REUSE) {
		tt_zero_all();
		tt_gen = 1;
		g_tt_owner_net = net;
		g_tt_owner_flags = key_flags;
		g_tt_owner_contempt = contempt;
		g_tt_reuse_valid = true;
		return;
	}
	tt_clear();
	g_tt_owner_net = net;
	g_tt_owner_flags = key_flags;
	g_tt_owner_contempt = contempt;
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
	int kind = side == 0 ? ZOB_WHITE_BODY : ZOB_BLACK_BODY;

	if (health < 0)
		health = 0;
	if (health > MAX_HEALTH)
		health = MAX_HEALTH;
	if (length > MAX_SIZE)
		length = MAX_SIZE;

	/*
	 * Hash canonical (square, turns-to-vacate) for every occupied body segment.
	 * Distinguishes body winding order and tail location (preventing TT aliases on
	 * identical occupancy bitboards) while staying identical between engine grow>0
	 * and Battlesnake API duplicated-tail representations.
	 */
	u8 idx = p->ring_tail;
	u8 count = (u8)((p->ring_head - p->ring_tail) & (MAX_SIZE - 1));
	for (u8 k = 0; k < count; k++) {
		enum square sq = p->body_ring[idx];
		u8 next = idx;
		ring_next(&next);
		if (sq < SQUARE_NB && bb_test_sq(&p->body, sq)) {
			if (k + 1u == count || p->body_ring[next] != sq) {
				i32 vac = (i32)k + 1 + (i32)p->grow;
				if (vac > MAX_SIZE)
					vac = MAX_SIZE;
				u64 x = zob_sq[kind][sq] + zob_vac[side][vac];
				x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
				*key ^= x ^ (x >> 27);
			}
		}
		idx = next;
	}

	if (p->head < SQUARE_NB)
		*key ^= zob_head[side][p->head];
	if (p->dir < DIR_STATE_NB)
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

static bool tt_probe(u64 key, i32 depth, i32 alpha, i32 beta, i32 ply, bool allow_stale, i32 *score,
		     enum square *out_w, enum square *out_b)
{
	struct tt_bucket *b = &tt[key & tt_mask];

	for (int s = 0; s < 4; s++) {
		struct tt_entry *e = &b->slot[s];
		u64 d = atomic_load_explicit(&e->data, memory_order_relaxed);
		u64 k = atomic_load_explicit(&e->key, memory_order_relaxed);
		u8 egen = tt_data_gen(d);

		if ((k ^ d) != key || (!allow_stale && egen != tt_gen) || egen == 0)
			continue;

		*out_w = tt_data_best_w(d);
		*out_b = tt_data_best_b(d);

		if (tt_data_depth(d) < depth)
			return false;

		i32 sc = score_from_tt(tt_data_score(d), ply);
		u8 flag = tt_data_flag(d);

		if (flag == TT_EXACT || (flag == TT_LOWER && sc >= beta) || (flag == TT_UPPER && sc <= alpha)) {
			*score = sc;
			return true;
		}
		return false;
	}
	return false;
}

static void tt_store(u64 key, i32 depth, i32 score, u8 flag, i32 ply, enum square best_w, enum square best_b)
{
	struct tt_bucket *b = &tt[key & tt_mask];
	int best_s = 0;
	i32 best_prio = 0x7fffffff;

	for (int s = 0; s < 4; s++) {
		u64 d = atomic_load_explicit(&b->slot[s].data, memory_order_relaxed);
		u64 k = atomic_load_explicit(&b->slot[s].key, memory_order_relaxed);
		u8 egen = tt_data_gen(d);

		if (egen != 0 && (k ^ d) == key) {
			if (egen == tt_gen) {
				if (tt_data_depth(d) > depth)
					return;
				if (best_w == SQ_NONE)
					best_w = tt_data_best_w(d);
				if (best_b == SQ_NONE)
					best_b = tt_data_best_b(d);
			}
			u64 nd = tt_pack(score_to_tt(score, ply), depth, flag, tt_gen, best_w, best_b);
			atomic_store_explicit(&b->slot[s].key, key ^ nd, memory_order_relaxed);
			atomic_store_explicit(&b->slot[s].data, nd, memory_order_relaxed);
			return;
		}

		i32 prio;
		if (egen == 0)
			prio = -1;
		else if (egen != tt_gen)
			prio = tt_data_depth(d);
		else
			prio = 1000 + tt_data_depth(d) * 2 + (tt_data_flag(d) == TT_EXACT ? 1 : 0);

		if (prio < best_prio) {
			best_prio = prio;
			best_s = s;
		}
	}

	u64 nd = tt_pack(score_to_tt(score, ply), depth, flag, tt_gen, best_w, best_b);
	atomic_store_explicit(&b->slot[best_s].key, key ^ nd, memory_order_relaxed);
	atomic_store_explicit(&b->slot[best_s].data, nd, memory_order_relaxed);
}

static inline void promote_sq(enum square *arr, u8 count, u8 *pos, enum square sq)
{
	if (sq >= SQUARE_NB || *pos >= count)
		return;
	for (u8 i = *pos; i < count; i++) {
		if (arr[i] == sq) {
			for (u8 j = i; j > *pos; j--)
				arr[j] = arr[j - 1];
			arr[*pos] = sq;
			(*pos)++;
			return;
		}
	}
}

static inline void order_moves(struct move_list *ml, enum square first, enum square second, const i32 *hist,
			       i32 rot)
{
	u8 placed = 0;

	if (ml->count <= 1)
		return;

	if (first < SQUARE_NB) {
		for (u8 i = 0; i < ml->count; i++) {
			if (ml->sq[i] == first) {
				enum square tmp = ml->sq[0];
				ml->sq[0] = ml->sq[i];
				ml->sq[i] = tmp;
				placed = 1;
				break;
			}
		}
	}

	if (second < SQUARE_NB && second != first) {
		for (u8 i = placed; i < ml->count; i++) {
			if (ml->sq[i] == second) {
				enum square tmp = ml->sq[placed];
				ml->sq[placed] = ml->sq[i];
				ml->sq[i] = tmp;
				placed++;
				break;
			}
		}
	}

	if (hist && ml->count - placed >= 2) {
		for (u8 i = placed; i < ml->count; i++) {
			for (u8 j = (u8)(i + 1); j < ml->count; j++) {
				if (hist[ml->sq[j]] > hist[ml->sq[i]]) {
					enum square tmp = ml->sq[i];
					ml->sq[i] = ml->sq[j];
					ml->sq[j] = tmp;
				}
			}
		}
	}

	if (rot > 0 && ml->count >= 3) {
		if ((rot & 3) == 1) {
			enum square tmp = ml->sq[1];
			ml->sq[1] = ml->sq[2];
			ml->sq[2] = tmp;
		} else if ((rot & 3) == 2) {
			enum square tmp = ml->sq[1];
			for (u8 i = 1; i + 1 < ml->count; i++)
				ml->sq[i] = ml->sq[i + 1];
			ml->sq[ml->count - 1] = tmp;
		}
	}
}

struct search_ctx {
	const struct nnue_net *net;
	u64 nodes;
	i64 node_limit;
	u64 deadline_ns;
	_Atomic bool *stop_flag;
	u32 flags;
	i32 contempt;
	bool aborted;
	enum square killer_w[MAX_SEARCH_PLY];
	enum square killer_b[MAX_SEARCH_PLY];
	enum square resp_b[SQUARE_NB];
	i32 hist_w[SQUARE_NB];
	i32 hist_b[SQUARE_NB];
	i32 tid;
};

static inline void hist_bump(i32 *hist, enum square sq, i32 depth)
{
	if (sq >= SQUARE_NB)
		return;
	i32 bonus = depth * depth;
	if (hist[sq] < HIST_MAX - bonus)
		hist[sq] += bonus;
	else
		hist[sq] = HIST_MAX;
}

static inline void search_ctx_init_killers(struct search_ctx *ctx)
{
	for (i32 i = 0; i < MAX_SEARCH_PLY; i++) {
		ctx->killer_w[i] = SQ_NONE;
		ctx->killer_b[i] = SQ_NONE;
	}
	for (i32 i = 0; i < SQUARE_NB; i++)
		ctx->resp_b[i] = SQ_NONE;
	memset(ctx->hist_w, 0, sizeof(ctx->hist_w));
	memset(ctx->hist_b, 0, sizeof(ctx->hist_b));
}

static inline bool is_tactical_node(const struct gamestate *state, const struct move_list *wm,
				    const struct move_list *bm)
{
	if (wm->count <= 1 || bm->count <= 1)
		return true;
	if (state->white.health <= 15 || state->black.health <= 15)
		return true;
	if (state->white.head < SQUARE_NB && state->black.head < SQUARE_NB) {
		i32 d = abs((i32)file_of(state->white.head) - (i32)file_of(state->black.head)) +
			abs((i32)rank_of(state->white.head) - (i32)rank_of(state->black.head));
		if (d == 2)
			return true;
	}
	return false;
}

static inline bool search_should_abort(struct search_ctx *ctx)
{
	if (ctx->node_limit > 0 && ctx->nodes >= (u64)ctx->node_limit) {
		if (ctx->stop_flag)
			atomic_store_explicit(ctx->stop_flag, true, memory_order_relaxed);
		return true;
	}
	if ((ctx->nodes & 1023u) == 0) {
		if (ctx->stop_flag && atomic_load_explicit(ctx->stop_flag, memory_order_relaxed))
			return true;
		if (ctx->deadline_ns > 0 && search_now_ns() >= ctx->deadline_ns) {
			if (ctx->stop_flag)
				atomic_store_explicit(ctx->stop_flag, true, memory_order_relaxed);
			return true;
		}
	}
	return false;
}

static inline bool term_score_c(const struct gamestate *state, i32 ply, i32 contempt, i32 *score)
{
	if (!terminal_score(state, ply, score))
		return false;
	if (*score == 0 && contempt != 0) {
		if (contempt > 0) {
			i32 bonus = ply < contempt - 1 ? ply : contempt - 1;
			*score = -contempt + bonus;
		} else {
			i32 pen = ply < (-contempt) - 1 ? ply : (-contempt) - 1;
			*score = -contempt - pen;
		}
	}
	return true;
}

static i32 maximin_ex(struct gamestate *state, i32 depth, i32 alpha, i32 beta, i32 ply, i32 ext_used,
		      struct search_ctx *ctx, const struct nnue_accumulator *acc)
{
	struct move_list wmoves = { 0 }, bmoves = { 0 };
	struct undo_turn undo;
	struct nnue_accumulator child_acc;
	enum square tt_w = SQ_NONE, tt_b = SQ_NONE;
	enum square best_w = SQ_NONE, best_b = SQ_NONE;
	i32 score;
	i32 best;
	i32 alpha_orig = alpha;
	u64 key;

	ctx->nodes++;
	if (search_should_abort(ctx)) {
		ctx->aborted = true;
		return 0;
	}

	if (term_score_c(state, ply, ctx->contempt, &score))
		return score;

	if (depth == 0)
		return ctx->net ? nnue_eval_from_acc(ctx->net, acc, state) : eval(state);

	key = hash_gamestate(state);
	if (tt_probe(key, depth, alpha, beta, ply, (ctx->flags & SEARCH_TT_REUSE) != 0, &score, &tt_w, &tt_b))
		return score;

	gen_legal_moves(state, &state->white, &state->black, &wmoves);
	gen_legal_moves(state, &state->black, &state->white, &bmoves);

	if (wmoves.count == 0)
		return -SCORE_MATE + ply;
	if (bmoves.count == 0)
		return SCORE_MATE - ply;

	i32 ext = 0;
	if (depth == 1 && ply < MAX_SEARCH_PLY - 4) {
		if ((ctx->flags & SEARCH_TACTICAL_EXT) && ext_used < 2 &&
		    is_tactical_node(state, &wmoves, &bmoves))
			ext = 1;
		else if ((ctx->flags & SEARCH_CORRIDOR_EXT) && ext_used < 4 &&
			 (wmoves.count == 1 || bmoves.count == 1))
			ext = 1;
		else if ((ctx->flags & SEARCH_CORRIDOR_BOTH_EXT) && ext_used < 6 && wmoves.count == 1 &&
			 bmoves.count == 1)
			ext = 1;
	}
	i32 child_depth = depth - 1 + ext;

	enum square kw = ply < MAX_SEARCH_PLY ? ctx->killer_w[ply] : SQ_NONE;
	enum square kb = ply < MAX_SEARCH_PLY ? ctx->killer_b[ply] : SQ_NONE;
	i32 rot = ((ctx->flags & SEARCH_SMP_DIVERSE) && ctx->tid > 0) ? (ctx->tid + ply) : 0;
	order_moves(&wmoves, tt_w, kw, ctx->hist_w, rot);
	order_moves(&bmoves, tt_b, kb, ctx->hist_b, rot);

	bool use_h2h = (ctx->flags & SEARCH_H2H_ORDER) != 0 && state->black.length > state->white.length;
	bool use_min_beta = (ctx->flags & SEARCH_MIN_BETA) != 0;
	bool use_inner_pvs = (ctx->flags & SEARCH_INNER_PVS) != 0;

	best = -SCORE_INF;

	for (u8 wi = 0; wi < wmoves.count; wi++) {
		enum square w_sq = wmoves.sq[wi];
		const enum square *b_seq = bmoves.sq;
		enum square b_ord[MAX_PSEUDO_MOVES];
		bool use_resp = (ctx->flags & SEARCH_RESP_ORDER) != 0 && (wi > 0 || tt_b >= SQUARE_NB) &&
				ctx->resp_b[w_sq] < SQUARE_NB;
		if ((use_h2h || use_resp) && bmoves.count > 1) {
			for (u8 i = 0; i < bmoves.count; i++)
				b_ord[i] = bmoves.sq[i];
			u8 pos = 0;
			if (use_h2h)
				promote_sq(b_ord, bmoves.count, &pos, w_sq);
			if (use_resp)
				promote_sq(b_ord, bmoves.count, &pos, ctx->resp_b[w_sq]);
			b_seq = b_ord;
		}

		i32 worst = SCORE_INF;
		enum square worst_b = b_seq[0];

		for (u8 bi = 0; bi < bmoves.count; bi++) {
			enum square b_sq = b_seq[bi];
			struct joint_move m = {
				.white = w_sq,
				.black = b_sq,
			};

			do_turn(state, m, &undo);
			if (term_score_c(state, ply + 1, ctx->contempt, &score)) {
				ctx->nodes++;
				if (search_should_abort(ctx))
					ctx->aborted = true;
			} else {
				if (ctx->net) {
					struct gamestate prev = {
						.white = undo.white,
						.black = undo.black,
						.food = undo.food,
					};
					nnue_update(ctx->net, &child_acc, acc, &prev, state);
				}
				i32 child_b = (use_min_beta && worst < beta) ? worst : beta;
				if (use_inner_pvs && wi > 0 && child_depth >= 1 && child_b > alpha + 1) {
					score = maximin_ex(state, child_depth, alpha, alpha + 1, ply + 1,
							   ext_used + ext, ctx, &child_acc);
					if (!ctx->aborted && score > alpha && score < child_b)
						score = maximin_ex(state, child_depth, alpha, child_b, ply + 1,
								   ext_used + ext, ctx, &child_acc);
				} else {
					score = maximin_ex(state, child_depth, alpha, child_b, ply + 1,
							   ext_used + ext, ctx, &child_acc);
				}
			}
			undo_turn(state, &undo);

			if (ctx->aborted)
				return 0;

			if (score < worst) {
				worst = score;
				worst_b = b_sq;
			}
			if (worst <= alpha) {
				if (ply < MAX_SEARCH_PLY)
					ctx->killer_b[ply] = b_sq;
				if (ctx->flags & SEARCH_RESP_ORDER)
					ctx->resp_b[w_sq] = b_sq;
				hist_bump(ctx->hist_b, b_sq, depth);
				break;
			}
		}

		if (worst > best) {
			best = worst;
			best_w = w_sq;
			best_b = worst_b;
		}
		alpha = max_i32(alpha, best);
		if (alpha >= beta) {
			if (ply < MAX_SEARCH_PLY)
				ctx->killer_w[ply] = w_sq;
			hist_bump(ctx->hist_w, w_sq, depth);
			break;
		}
	}

	u8 flag = TT_EXACT;
	if (best <= alpha_orig)
		flag = TT_UPPER;
	else if (best >= beta)
		flag = TT_LOWER;

	tt_store(key, depth, best, flag, ply, best_w, best_b);
	return best;
}

i32 maximin(struct gamestate *state, i32 depth, i32 alpha, i32 beta, i32 ply)
{
	struct search_ctx ctx = {
		.net = nullptr,
		.nodes = 0,
		.node_limit = 0,
		.deadline_ns = 0,
		.stop_flag = nullptr,
		.aborted = false,
	};

	search_ctx_init_killers(&ctx);
	return maximin_ex(state, depth, alpha, beta, ply, 0, &ctx, nullptr);
}

/* Solve small (<=3x3) zero-sum matrix game via deterministic regret-matching. */
static i32 solve_matrix_nash(const i32 m[MAX_PSEUDO_MOVES][MAX_PSEUDO_MOVES], u8 nr, u8 nc, u8 *out_best)
{
	if (nr == 1) {
		i32 worst = m[0][0];
		for (u8 j = 1; j < nc; j++)
			if (m[0][j] < worst)
				worst = m[0][j];
		*out_best = 0;
		return worst;
	}

	double reg_r[MAX_PSEUDO_MOVES] = { 0 };
	double reg_c[MAX_PSEUDO_MOVES] = { 0 };
	double sum_r[MAX_PSEUDO_MOVES] = { 0 };
	double sum_c[MAX_PSEUDO_MOVES] = { 0 };
	constexpr i32 ITERS = 256;

	for (i32 it = 0; it < ITERS; it++) {
		double sr = 0.0, sc = 0.0;
		double pr[MAX_PSEUDO_MOVES] = { 0 };
		double pc[MAX_PSEUDO_MOVES] = { 0 };

		for (u8 i = 0; i < nr; i++)
			if (reg_r[i] > 0.0)
				sr += reg_r[i];
		for (u8 j = 0; j < nc; j++)
			if (reg_c[j] > 0.0)
				sc += reg_c[j];

		for (u8 i = 0; i < nr; i++)
			pr[i] = sr > 0.0 ? (reg_r[i] > 0.0 ? reg_r[i] / sr : 0.0) : (1.0 / (double)nr);
		for (u8 j = 0; j < nc; j++)
			pc[j] = sc > 0.0 ? (reg_c[j] > 0.0 ? reg_c[j] / sc : 0.0) : (1.0 / (double)nc);

		double ev_r[MAX_PSEUDO_MOVES] = { 0 };
		double ev_c[MAX_PSEUDO_MOVES] = { 0 };
		double v = 0.0;
		for (u8 i = 0; i < nr; i++) {
			sum_r[i] += pr[i];
			for (u8 j = 0; j < nc; j++) {
				ev_r[i] += pc[j] * (double)m[i][j];
				ev_c[j] += pr[i] * (double)m[i][j];
			}
			v += pr[i] * ev_r[i];
		}
		for (u8 j = 0; j < nc; j++)
			sum_c[j] += pc[j];

		for (u8 i = 0; i < nr; i++)
			reg_r[i] += ev_r[i] - v;
		for (u8 j = 0; j < nc; j++)
			reg_c[j] += v - ev_c[j];
	}

	u8 best = 0;
	double tot_r = 0.0, tot_c = 0.0;
	for (u8 i = 0; i < nr; i++) {
		tot_r += sum_r[i];
		if (sum_r[i] > sum_r[best])
			best = i;
	}
	for (u8 j = 0; j < nc; j++)
		tot_c += sum_c[j];

	double min_ev = 1e18;
	for (u8 j = 0; j < nc; j++) {
		double ev = 0.0;
		for (u8 i = 0; i < nr; i++)
			ev += (sum_r[i] / tot_r) * (double)m[i][j];
		if (ev < min_ev)
			min_ev = ev;
	}
	(void)tot_c;
	*out_best = best;
	return (i32)min_ev;
}

static enum square root_search_ex(struct gamestate *state, i32 depth, enum square prev_best, i32 alpha_in,
				  i32 beta_in, i32 rot, i32 *out_score, bool *out_partial_improved,
				  struct search_ctx *ctx, const struct nnue_accumulator *acc)
{
	struct move_list wmoves = { 0 }, bmoves = { 0 };
	struct undo_turn undo;
	struct nnue_accumulator child_acc;
	enum square tt_w = SQ_NONE, tt_b = SQ_NONE;
	enum square best_move = SQ_NONE;
	enum square best_b = SQ_NONE;
	i32 dummy_score = 0;
	i32 best = -SCORE_INF;
	i64 best_reply_sum = INT64_MIN;
	i32 alpha = alpha_in;
	i32 beta = beta_in;
	bool use_nash = (ctx->flags & SEARCH_NASH_ROOT) != 0 && alpha_in <= -SCORE_INF &&
			beta_in >= SCORE_INF;
	i32 nash_mat[MAX_PSEUDO_MOVES][MAX_PSEUDO_MOVES] = { 0 };
	u64 key = hash_gamestate(state);

	if (out_partial_improved)
		*out_partial_improved = false;

	(void)tt_probe(key, depth + 128, alpha, beta, 0, (ctx->flags & SEARCH_TT_REUSE) != 0, &dummy_score,
		       &tt_w, &tt_b);

	gen_legal_moves(state, &state->white, &state->black, &wmoves);
	gen_legal_moves(state, &state->black, &state->white, &bmoves);

	if (wmoves.count == 0) {
		*out_score = -SCORE_MATE;
		return SQ_NONE;
	}

	enum square first_w = prev_best < SQUARE_NB ? prev_best : tt_w;
	enum square second_w = prev_best < SQUARE_NB ? tt_w : SQ_NONE;
	order_moves(&wmoves, first_w, second_w, ctx->hist_w, rot);
	order_moves(&bmoves, tt_b, ctx->killer_b[0], ctx->hist_b, rot);

	bool use_h2h = !use_nash && (ctx->flags & SEARCH_H2H_ORDER) != 0 &&
		       state->black.length > state->white.length;
	bool use_min_beta = !use_nash && (ctx->flags & SEARCH_MIN_BETA) != 0;
	bool use_root_pvs = !use_nash && (ctx->flags & SEARCH_ROOT_PVS) != 0;

	best_move = wmoves.sq[0];

	for (u8 wi = 0; wi < wmoves.count; wi++) {
		enum square w_sq = wmoves.sq[wi];
		const enum square *b_seq = bmoves.sq;
		enum square b_ord[MAX_PSEUDO_MOVES];
		bool loss_tie_mode = !use_nash && (best <= -MATE_BOUND);
		bool can_cut_b = !use_nash &&
				 (wi > 0 || ((ctx->flags & SEARCH_ROOT_FL_CUT) && alpha > -SCORE_INF));
		bool use_resp = !use_nash && (ctx->flags & SEARCH_RESP_ORDER) != 0 &&
				(wi > 0 || tt_b >= SQUARE_NB) && ctx->resp_b[w_sq] < SQUARE_NB;
		if ((use_h2h || use_resp) && can_cut_b && bmoves.count > 1) {
			for (u8 i = 0; i < bmoves.count; i++)
				b_ord[i] = bmoves.sq[i];
			u8 pos = 0;
			if (use_h2h)
				promote_sq(b_ord, bmoves.count, &pos, w_sq);
			if (use_resp)
				promote_sq(b_ord, bmoves.count, &pos, ctx->resp_b[w_sq]);
			b_seq = b_ord;
		}

		i32 worst = SCORE_INF;
		i64 reply_sum = 0;
		enum square worst_b = bmoves.count ? b_seq[0] : SQ_NONE;

		if (bmoves.count == 0) {
			worst = SCORE_MATE - 1;
			reply_sum = worst;
		} else {
			for (u8 bi = 0; bi < bmoves.count; bi++) {
				enum square b_sq = b_seq[bi];
				struct joint_move m = {
					.white = w_sq,
					.black = b_sq,
				};
				i32 score;

				do_turn(state, m, &undo);
				if (term_score_c(state, 1, ctx->contempt, &score)) {
					ctx->nodes++;
					if (search_should_abort(ctx))
						ctx->aborted = true;
				} else {
					if (ctx->net) {
						struct gamestate prev = {
							.white = undo.white,
							.black = undo.black,
							.food = undo.food,
						};
						nnue_update(ctx->net, &child_acc, acc, &prev, state);
					}
					i32 child_a = use_nash ? -SCORE_INF : alpha;
					i32 child_b =
						use_nash ? SCORE_INF :
							   ((use_min_beta && worst < beta && worst > alpha) ?
								    worst :
								    beta);
					if (use_root_pvs && !loss_tie_mode && wi > 0 && child_b > child_a + 1) {
						score = maximin_ex(state, depth - 1, child_a, child_a + 1, 1,
								   0, ctx, &child_acc);
						if (!ctx->aborted && score > child_a && score < child_b)
							score = maximin_ex(state, depth - 1, child_a, child_b,
									   1, 0, ctx, &child_acc);
					} else {
						score = maximin_ex(state, depth - 1, child_a, child_b, 1, 0,
								   ctx, &child_acc);
					}
				}
				undo_turn(state, &undo);

				if (ctx->aborted) {
					*out_score = best;
					return best_move;
				}

				if (use_nash)
					nash_mat[wi][bi] = score;
				reply_sum += (i64)score;
				if (score < worst) {
					worst = score;
					worst_b = b_sq;
				}
				if (can_cut_b && (loss_tie_mode ? (worst < alpha) : (worst <= alpha))) {
					ctx->killer_b[0] = b_sq;
					if (ctx->flags & SEARCH_RESP_ORDER)
						ctx->resp_b[w_sq] = b_sq;
					hist_bump(ctx->hist_b, b_sq, depth);
					break;
				}
			}
		}

		if (worst > best || (loss_tie_mode && worst == best && reply_sum > best_reply_sum)) {
			if (wi > 0 && worst > best && worst > alpha_in && out_partial_improved)
				*out_partial_improved = true;
			best = worst;
			best_move = w_sq;
			best_b = worst_b;
			best_reply_sum = reply_sum;
		}
		if (!use_nash) {
			alpha = max_i32(alpha, best);
			if (alpha >= beta)
				break;
		}
	}

	if (use_nash && bmoves.count > 0) {
		u8 nidx = 0;
		i32 nval = solve_matrix_nash(nash_mat, wmoves.count, bmoves.count, &nidx);
		/* Keep pure maximin result if forced mate/loss is strictly visible. */
		if (best > -MATE_BOUND && best < MATE_BOUND) {
			best_move = wmoves.sq[nidx];
			best = nval;
		}
		tt_store(key, depth, best, TT_EXACT, 0, best_move, best_b);
		*out_score = best;
		return best_move;
	}

	u8 flag = TT_EXACT;
	if (best <= alpha_in)
		flag = TT_UPPER;
	else if (best >= beta_in)
		flag = TT_LOWER;

	tt_store(key, depth, best, flag, 0, best_move, best_b);
	*out_score = best;
	return best_move;
}

static struct search_result run_worker_id(i32 tid, struct gamestate *state, i32 max_depth,
					  const struct nnue_net *net, u64 *out_nodes, i64 node_limit,
					  u64 deadline_ns, _Atomic bool *stop_flag, u32 flags, i32 contempt)
{
	struct search_result result = {
		.best_move = SQ_NONE,
		.score = 0,
		.depth = 0,
	};
	struct search_ctx ctx = {
		.net = net,
		.nodes = 0,
		.node_limit = 0,
		.deadline_ns = 0,
		.stop_flag = nullptr,
		.flags = flags,
		.contempt = contempt,
		.aborted = false,
		.tid = tid,
	};
	struct nnue_accumulator root_acc;

	search_ctx_init_killers(&ctx);
	if (net)
		nnue_refresh(net, &root_acc, state);

	/* Stockfish-style gentle depth skip schedule across helper threads. */
	static const i32 skip_mod[MAX_SEARCH_THREADS] = {
		1, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6,
		6, 6, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 4,
	};
	static const i32 skip_phase[MAX_SEARCH_THREADS] = {
		0, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2,
		3, 4, 5, 1, 2, 3, 4, 2, 3, 4, 5, 0, 1, 2, 3, 0,
	};
	i32 root_rot = ((flags & SEARCH_SMP_DIVERSE) && tid > 0) ? tid : 0;

	for (i32 depth = 1; depth <= max_depth; depth++) {
		/* Lazy SMP depth diversification for helper threads so they fill distinct TT depths. */
		if (tid > 0 && depth > 1 && depth < max_depth) {
			i32 t_idx = tid < MAX_SEARCH_THREADS ? tid : (tid & (MAX_SEARCH_THREADS - 1));
			if (((depth + skip_phase[t_idx]) % skip_mod[t_idx]) == 0)
				continue;
		}

		i32 score = 0;
		enum square move = SQ_NONE;
		bool partial_improved = false;
		ctx.node_limit = (tid == 0 && depth >= 2) ? node_limit : 0;
		ctx.deadline_ns = (tid > 0 || depth >= 2) ? deadline_ns : 0;
		ctx.stop_flag = (tid > 0 || depth >= 2) ? stop_flag : nullptr;

		i32 asp_min_depth = (flags & SEARCH_ASP_TIGHT) ? 3 : 4;
		i32 init_delta = (flags & SEARCH_ASP_TIGHT) ? 5 : 35;
		if ((flags & SEARCH_SMP_DIVERSE) && tid > 0) {
			static const i32 dtab[8] = { 5, 8, 12, 16, 22, 28, 35, 50 };
			init_delta = dtab[tid & 7];
		}
		if ((flags & SEARCH_ASPIRATION) && !(flags & SEARCH_NASH_ROOT) && depth >= asp_min_depth &&
		    result.score > -MATE_BOUND && result.score < MATE_BOUND) {
			i32 delta = init_delta;
			i32 alpha = result.score - delta;
			i32 beta = result.score + delta;

			for (;;) {
				partial_improved = false;
				move = root_search_ex(state, depth, result.best_move, alpha, beta, root_rot,
						      &score, &partial_improved, &ctx,
						      net ? &root_acc : nullptr);
				if (ctx.aborted)
					break;
				if (score <= alpha && alpha > -SCORE_INF) {
					delta *= 2;
					alpha = delta >= 200 ? -SCORE_INF : result.score - delta;
				} else if (score >= beta && beta < SCORE_INF) {
					delta *= 2;
					beta = delta >= 200 ? SCORE_INF : result.score + delta;
				} else {
					break;
				}
			}
		} else {
			move = root_search_ex(state, depth, result.best_move, -SCORE_INF, SCORE_INF, root_rot,
					      &score, &partial_improved, &ctx, net ? &root_acc : nullptr);
		}
		if (ctx.aborted) {
			if (partial_improved && move != SQ_NONE) {
				result.best_move = move;
				result.score = score;
			}
			break;
		}

		result.best_move = move;
		result.score = score;
		result.depth = depth;

		if (score >= SCORE_MATE - depth || score <= -SCORE_MATE + depth) {
			if (tid == 0 && stop_flag)
				atomic_store_explicit(stop_flag, true, memory_order_relaxed);
			break;
		}
		if (deadline_ns > 0 && search_now_ns() >= deadline_ns) {
			if (stop_flag)
				atomic_store_explicit(stop_flag, true, memory_order_relaxed);
			break;
		}
		if (stop_flag && atomic_load_explicit(stop_flag, memory_order_relaxed))
			break;
	}

	if (out_nodes)
		*out_nodes = ctx.nodes;
	return result;
}

/* Persistent Lazy SMP worker pool (main thread runs as tid=0). */
struct smp_job {
	const struct gamestate *root_state;
	i32 max_depth;
	const struct nnue_net *net;
	i64 node_limit;
	u64 deadline_ns;
	u32 flags;
	i32 contempt;
	i32 active_threads;
	_Atomic bool stop;
	_Atomic u64 total_nodes;
	struct search_result results[MAX_SEARCH_THREADS];
};

static pthread_mutex_t g_smp_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_smp_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_smp_done = PTHREAD_COND_INITIALIZER;
static pthread_t g_workers[MAX_SEARCH_THREADS];
static i32 g_worker_ids[MAX_SEARCH_THREADS];
static u64 g_worker_seen_seq[MAX_SEARCH_THREADS];
static i32 g_spawned_workers = 0;
static u64 g_job_seq = 0;
static i32 g_active_workers = 0;
static bool g_smp_shutdown = false;
static bool g_atexit_registered = false;
static struct smp_job g_job;

static void *smp_worker_main(void *arg)
{
	i32 tid = *(const i32 *)arg;
	u64 seen_seq;

	pthread_mutex_lock(&g_smp_mu);
	seen_seq = g_worker_seen_seq[tid];
	for (;;) {
		while (!g_smp_shutdown && g_job_seq == seen_seq)
			pthread_cond_wait(&g_smp_start, &g_smp_mu);
		if (g_smp_shutdown) {
			pthread_mutex_unlock(&g_smp_mu);
			break;
		}
		seen_seq = g_job_seq;
		i32 active_threads = g_job.active_threads;
		if (tid >= active_threads)
			continue;
		struct gamestate local_state = *g_job.root_state;
		i32 max_depth = g_job.max_depth;
		const struct nnue_net *net = g_job.net;
		i64 node_limit = g_job.node_limit;
		u64 deadline_ns = g_job.deadline_ns;
		u32 flags = g_job.flags;
		i32 contempt = g_job.contempt;
		pthread_mutex_unlock(&g_smp_mu);

		u64 nodes = 0;
		struct search_result res = run_worker_id(tid, &local_state, max_depth, net, &nodes,
							 node_limit, deadline_ns, &g_job.stop, flags,
							 contempt);
		g_job.results[tid] = res;
		atomic_fetch_add_explicit(&g_job.total_nodes, nodes, memory_order_relaxed);

		pthread_mutex_lock(&g_smp_mu);
		g_active_workers--;
		if (g_active_workers == 0)
			pthread_cond_signal(&g_smp_done);
	}
	return nullptr;
}

static void smp_destroy_pool(void)
{
	if (g_spawned_workers <= 0)
		return;
	pthread_mutex_lock(&g_smp_mu);
	g_smp_shutdown = true;
	pthread_cond_broadcast(&g_smp_start);
	pthread_mutex_unlock(&g_smp_mu);

	for (i32 i = 0; i < g_spawned_workers; i++)
		pthread_join(g_workers[i], nullptr);
	g_spawned_workers = 0;
	g_smp_shutdown = false;
	g_num_threads = 1;
}

void search_set_threads(i32 threads)
{
	if (threads < 1)
		threads = 1;
	if (threads > MAX_SEARCH_THREADS)
		threads = MAX_SEARCH_THREADS;
	if (threads == g_num_threads)
		return;

	smp_destroy_pool();
	if (threads == 1)
		return;

	if (!g_atexit_registered) {
		atexit(smp_destroy_pool);
		g_atexit_registered = true;
	}

	pthread_mutex_lock(&g_smp_mu);
	g_smp_shutdown = false;
	for (i32 t = 1; t < threads; t++) {
		g_worker_ids[t] = t;
		g_worker_seen_seq[t] = g_job_seq;
		if (pthread_create(&g_workers[t - 1], nullptr, smp_worker_main, &g_worker_ids[t]) != 0) {
			g_spawned_workers = t - 1;
			pthread_mutex_unlock(&g_smp_mu);
			smp_destroy_pool();
			return;
		}
		g_spawned_workers = t;
	}
	pthread_mutex_unlock(&g_smp_mu);
	if (threads >= 4) {
		tt_ensure_size(TT_SMP_SIZE);
		i32 saved = g_tt_cur_slot;
		tt_save_slot();
		for (i32 s = 0; s < 2; s++) {
			tt_load_slot(s);
			if (tt && tt_size < TT_SMP_SIZE)
				tt_ensure_size(TT_SMP_SIZE);
		}
		tt_load_slot(saved);
	}
	g_num_threads = threads;
}

i32 search_get_threads(void)
{
	return g_num_threads;
}

void search_set_tactical_ext(bool enable)
{
	if (enable)
		g_default_flags |= SEARCH_TACTICAL_EXT;
	else
		g_default_flags &= ~SEARCH_TACTICAL_EXT;
}

bool search_get_tactical_ext(void)
{
	return (g_default_flags & SEARCH_TACTICAL_EXT) != 0;
}

void search_set_default_flags(u32 flags)
{
	g_default_flags = flags;
}

u32 search_get_default_flags(void)
{
	return g_default_flags;
}

void search_set_contempt(i32 contempt)
{
	g_default_contempt = contempt;
}

i32 search_get_contempt(void)
{
	return g_default_contempt;
}

struct search_result iterative_deepening_opts_ct(struct gamestate *state, i32 max_depth,
						 const struct nnue_net *net, u64 *out_nodes, i64 node_limit,
						 i32 time_limit_ms, u32 flags, i32 contempt, i32 threads)
{
	u64 deadline_ns = time_limit_ms > 0 ? search_now_ns() + (u64)time_limit_ms * 1000000ULL : 0;

	if (max_depth < 1)
		max_depth = 1;

	i32 active_threads = threads;
	if (active_threads < 1)
		active_threads = 1;
	if (active_threads > g_num_threads)
		active_threads = g_num_threads;

	tt_prepare(net, flags, contempt);

	if (active_threads <= 1)
		return run_worker_id(0, state, max_depth, net, out_nodes, node_limit, deadline_ns, nullptr,
				     flags, contempt);

	pthread_mutex_lock(&g_smp_mu);
	g_job.root_state = state;
	g_job.max_depth = max_depth;
	g_job.net = net;
	g_job.node_limit = node_limit;
	g_job.deadline_ns = deadline_ns;
	g_job.flags = flags;
	g_job.contempt = contempt;
	g_job.active_threads = active_threads;
	atomic_store_explicit(&g_job.stop, false, memory_order_relaxed);
	atomic_store_explicit(&g_job.total_nodes, 0ULL, memory_order_relaxed);
	g_active_workers = active_threads - 1;
	g_job_seq++;
	pthread_cond_broadcast(&g_smp_start);
	pthread_mutex_unlock(&g_smp_mu);

	struct gamestate main_state = *state;
	u64 main_nodes = 0;
	struct search_result main_res = run_worker_id(0, &main_state, max_depth, net, &main_nodes, node_limit,
						      deadline_ns, &g_job.stop, flags, contempt);
	g_job.results[0] = main_res;
	atomic_fetch_add_explicit(&g_job.total_nodes, main_nodes, memory_order_relaxed);

	pthread_mutex_lock(&g_smp_mu);
	while (g_active_workers > 0)
		pthread_cond_wait(&g_smp_done, &g_smp_mu);
	pthread_mutex_unlock(&g_smp_mu);

	struct search_result best = g_job.results[0];
	if (time_limit_ms == 0 && node_limit == 0 && g_job.results[0].depth == max_depth) {
		best = g_job.results[0];
	} else {
		i32 mate_t = -1;
		for (i32 t = 0; t < active_threads; t++) {
			const struct search_result *cand = &g_job.results[t];
			if (cand->best_move != SQ_NONE && cand->depth > 0 && cand->score >= MATE_BOUND) {
				if (mate_t < 0 || cand->score > g_job.results[mate_t].score ||
				    (cand->score == g_job.results[mate_t].score &&
				     cand->depth > g_job.results[mate_t].depth))
					mate_t = t;
			}
		}

		if (mate_t >= 0) {
			best = g_job.results[mate_t];
		} else {
			i32 min_sc = SCORE_INF;
			bool any_valid = false;
			for (i32 t = 0; t < active_threads; t++) {
				const struct search_result *cand = &g_job.results[t];
				if (cand->best_move != SQ_NONE && cand->depth > 0) {
					any_valid = true;
					if (cand->score < min_sc)
						min_sc = cand->score;
				}
			}

			if (any_valid) {
				i64 vote[SQUARE_NB] = { 0 };
				for (i32 t = 0; t < active_threads; t++) {
					const struct search_result *cand = &g_job.results[t];
					if (cand->best_move == SQ_NONE || cand->depth <= 0 ||
					    cand->best_move >= SQUARE_NB)
						continue;
					i64 sd = (i64)cand->score - (i64)min_sc + 14;
					if (sd < 1)
						sd = 1;
					i64 w = sd * (i64)cand->depth * (i64)cand->depth;
					if (t == 0)
						w += w / 4;
					vote[cand->best_move] += w;
				}

				enum square win_mv = SQ_NONE;
				i64 best_vote = -1;
				for (i32 sq = 0; sq < SQUARE_NB; sq++) {
					if (vote[sq] > best_vote) {
						best_vote = vote[sq];
						win_mv = (enum square)sq;
					}
				}

				i32 pick_t = -1;
				for (i32 t = 0; t < active_threads; t++) {
					const struct search_result *cand = &g_job.results[t];
					if (cand->best_move != win_mv || cand->depth <= 0)
						continue;
					if (pick_t < 0 || cand->depth > g_job.results[pick_t].depth ||
					    (cand->depth == g_job.results[pick_t].depth &&
					     cand->score > g_job.results[pick_t].score))
						pick_t = t;
				}
				if (pick_t >= 0)
					best = g_job.results[pick_t];
			}
		}
	}

	if (out_nodes)
		*out_nodes = atomic_load_explicit(&g_job.total_nodes, memory_order_relaxed);
	return best;
}

struct search_result iterative_deepening_opts_c(struct gamestate *state, i32 max_depth,
						const struct nnue_net *net, u64 *out_nodes, i64 node_limit,
						i32 time_limit_ms, u32 flags, i32 contempt)
{
	return iterative_deepening_opts_ct(state, max_depth, net, out_nodes, node_limit, time_limit_ms,
					   flags, contempt, g_num_threads);
}

struct search_result iterative_deepening_opts(struct gamestate *state, i32 max_depth,
					      const struct nnue_net *net, u64 *out_nodes, i64 node_limit,
					      i32 time_limit_ms, u32 flags)
{
	return iterative_deepening_opts_c(state, max_depth, net, out_nodes, node_limit, time_limit_ms,
					  flags, g_default_contempt);
}

struct search_result iterative_deepening_timed(struct gamestate *state, i32 max_depth,
					       const struct nnue_net *net, u64 *out_nodes, i64 node_limit,
					       i32 time_limit_ms)
{
	return iterative_deepening_opts(state, max_depth, net, out_nodes, node_limit, time_limit_ms,
					g_default_flags);
}

struct search_result iterative_deepening_ex(struct gamestate *state, i32 max_depth,
					    const struct nnue_net *net, u64 *out_nodes, i64 node_limit)
{
	return iterative_deepening_timed(state, max_depth, net, out_nodes, node_limit, 0);
}

struct search_result iterative_deepening(struct gamestate *state, i32 max_depth)
{
	return iterative_deepening_ex(state, max_depth, nullptr, nullptr, 0);
}
