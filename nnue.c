#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "nnue.h"

/* Compile-time 11x11 board masks so SNN3 needs no bb_masks_init() call. */
static constexpr u64 BB_HI_MASK = (1ULL << 57) - 1ULL;
static constexpr u64 BB_EVEN_LO = 0x5555555555555555ULL;
static constexpr u64 BB_EVEN_HI = 0x0155555555555555ULL & BB_HI_MASK;
static constexpr u64 BB_FILE_A_LO = (1ULL << 0) | (1ULL << 11) | (1ULL << 22) | (1ULL << 33) |
				    (1ULL << 44) | (1ULL << 55);
static constexpr u64 BB_FILE_A_HI = (1ULL << 2) | (1ULL << 13) | (1ULL << 24) | (1ULL << 35) |
				    (1ULL << 46);
static constexpr u64 BB_FILE_K_LO = (1ULL << 10) | (1ULL << 21) | (1ULL << 32) | (1ULL << 43) |
				    (1ULL << 54);
static constexpr u64 BB_FILE_K_HI = (1ULL << 1) | (1ULL << 12) | (1ULL << 23) | (1ULL << 34) |
				    (1ULL << 45) | (1ULL << 56);
static constexpr u64 BB_NOT_FILE_A_LO = ~BB_FILE_A_LO;
static constexpr u64 BB_NOT_FILE_A_HI = (~BB_FILE_A_HI) & BB_HI_MASK;
static constexpr u64 BB_NOT_FILE_K_LO = ~BB_FILE_K_LO;
static constexpr u64 BB_NOT_FILE_K_HI = (~BB_FILE_K_HI) & BB_HI_MASK;

static constexpr i32 V3_HP_THRESH[NNUE_V3_HP_THRESH_NB] = { 20, 30, 40, 50, 60, 75, 90, 100 };
static constexpr i32 V3_LEN_THRESH[NNUE_V3_LEN_THRESH_NB] = {
	4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, 48, 56, 64,
};
static constexpr i32 V3_REACH_THRESH[NNUE_V3_REACH_THRESH_NB] = {
	1, 2, 4, 6, 8, 12, 16, 20, 26, 32, 40, 50, 62, 76, 92, 110,
};

static inline i32 clamp_i32(i32 x, i32 lo, i32 hi)
{
	if (x < lo)
		return lo;
	if (x > hi)
		return hi;
	return x;
}

static inline i32 health_idx(i8 health)
{
	return clamp_i32((i32)health, 0, MAX_HEALTH);
}

static inline i32 len_idx(u8 length)
{
	return clamp_i32((i32)length, 0, NNUE_LEN_BUCKETS - 1);
}

static inline i32 len_cmp_idx(u8 us_len, u8 them_len)
{
	if (us_len < them_len)
		return 0;
	if (us_len > them_len)
		return 2;
	return 1;
}

static inline const i16 *net_ft_weight(const struct nnue_net *net, i32 feat)
{
	if (net->arch == NNUE_ARCH_V3)
		return net->v3.ft_weight[feat];
	if (net->arch == NNUE_ARCH_V2)
		return net->v2.ft_weight[feat];
	return net->v1.ft_weight[feat];
}

static inline const i16 *net_ft_bias(const struct nnue_net *net)
{
	if (net->arch == NNUE_ARCH_V3)
		return net->v3.ft_bias;
	if (net->arch == NNUE_ARCH_V2)
		return net->v2.ft_bias;
	return net->v1.ft_bias;
}

static inline i32 bb_popcount(struct bitboard bb)
{
	return __builtin_popcountll(bb.lo) + __builtin_popcountll(bb.hi);
}

static inline bool bb_nonzero(struct bitboard bb)
{
	return (bb.lo | bb.hi) != 0ULL;
}

static inline struct bitboard bb_expand(struct bitboard bb)
{
	u64 e_lo = bb.lo & BB_NOT_FILE_K_LO;
	u64 e_hi = bb.hi & BB_NOT_FILE_K_HI;
	u64 w_lo = bb.lo & BB_NOT_FILE_A_LO;
	u64 w_hi = bb.hi & BB_NOT_FILE_A_HI;

	u64 lo = (bb.lo << 11) | (bb.lo >> 11) | (bb.hi << 53) | (e_lo << 1) | (w_lo >> 1) | (w_hi << 63);
	u64 hi = ((bb.hi << 11) | (bb.lo >> 53) | (bb.hi >> 11) | (e_hi << 1) | (e_lo >> 63) | (w_hi >> 1)) &
		 BB_HI_MASK;

	return (struct bitboard){ .lo = lo, .hi = hi };
}

static inline struct bitboard bb_lsb_bit(struct bitboard bb)
{
	if (bb.lo)
		return (struct bitboard){ .lo = bb.lo & (0ULL - bb.lo), .hi = 0ULL };
	if (bb.hi)
		return (struct bitboard){ .lo = 0ULL, .hi = bb.hi & (0ULL - bb.hi) };
	return (struct bitboard){ 0ULL, 0ULL };
}

static struct bitboard bb_flood_from(struct bitboard seed, struct bitboard passable)
{
	struct bitboard reached = { .lo = seed.lo & passable.lo, .hi = seed.hi & passable.hi };
	struct bitboard frontier = reached;

	while (bb_nonzero(frontier)) {
		struct bitboard exp = bb_expand(frontier);
		frontier.lo = exp.lo & passable.lo & ~reached.lo;
		frontier.hi = exp.hi & passable.hi & ~reached.hi;
		reached.lo |= frontier.lo;
		reached.hi |= frontier.hi;
	}
	return reached;
}

struct nnue_v3_topo {
	i32 us_reach;
	i32 them_reach;
	i32 us_vor;
	i32 them_vor;
	i32 us_exits;
	i32 them_exits;
	i32 us_food_bfs;
	i32 them_food_bfs;
	i32 us_vor_food;
	i32 them_vor_food;
	i32 food_cnt;
	bool separated;
};

static struct nnue_v3_topo compute_v3_topo_ex(const struct gamestate *state, const struct player *us,
					      const struct player *them,
					      struct bitboard *out_u_reach,
					      struct bitboard *out_t_reach)
{
	struct nnue_v3_topo res = { .separated = true };
	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	struct bitboard u_head = { 0, 0 };
	struct bitboard t_head = { 0, 0 };

	if (us->head < SQUARE_NB) {
		bb_set_sq(&u_head, us->head);
		occ.lo |= u_head.lo;
		occ.hi |= u_head.hi;
	}
	if (them->head < SQUARE_NB) {
		bb_set_sq(&t_head, them->head);
		occ.lo |= t_head.lo;
		occ.hi |= t_head.hi;
	}

	struct bitboard passable = {
		.lo = ~occ.lo,
		.hi = (~occ.hi) & BB_HI_MASK,
	};

	struct bitboard u_adj = bb_expand(u_head);
	u_adj.lo &= passable.lo;
	u_adj.hi &= passable.hi;
	struct bitboard t_adj = bb_expand(t_head);
	t_adj.lo &= passable.lo;
	t_adj.hi &= passable.hi;
	res.us_exits = bb_popcount(u_adj);
	res.them_exits = bb_popcount(t_adj);
	res.food_cnt = bb_popcount(state->food);

	/* Flood one seed square of u_adj first; reuse for t_reach only when u_adj is
	 * a single connected component containing all of non-empty t_adj. */
	struct bitboard u_first = bb_lsb_bit(u_adj);
	struct bitboard u_reach = bb_flood_from(u_first, passable);
	struct bitboard u_rem = { .lo = u_adj.lo & ~u_reach.lo, .hi = u_adj.hi & ~u_reach.hi };
	bool u_single = !bb_nonzero(u_rem);
	if (!u_single) {
		struct bitboard extra = bb_flood_from(u_rem, passable);
		u_reach.lo |= extra.lo;
		u_reach.hi |= extra.hi;
	}

	struct bitboard t_reach;
	if (u_single && bb_nonzero(t_adj) &&
	    (((t_adj.lo & ~u_reach.lo) | (t_adj.hi & ~u_reach.hi)) == 0ULL)) {
		res.separated = false;
		t_reach = u_reach;
	} else {
		t_reach = bb_flood_from(t_adj, passable);
		res.separated = ((u_reach.lo & t_reach.lo) | (u_reach.hi & t_reach.hi)) == 0ULL;
	}

	if (out_u_reach)
		*out_u_reach = u_reach;
	if (out_t_reach)
		*out_t_reach = t_reach;
	res.us_reach = bb_popcount(u_reach);
	res.them_reach = bb_popcount(t_reach);

	/* Simultaneous BFS Voronoi wave (ties are claimed without giving either side credit). */
	struct bitboard uf = u_adj;
	struct bitboard tf = t_adj;
	struct bitboard claimed = { 0, 0 };
	struct bitboard u_vor = { 0, 0 };
	struct bitboard t_vor = { 0, 0 };
	struct bitboard food = state->food;
	i32 step = 1;

	while (bb_nonzero(uf) || bb_nonzero(tf)) {
		if (res.us_food_bfs == 0 && (((uf.lo & food.lo) | (uf.hi & food.hi)) != 0ULL))
			res.us_food_bfs = step;
		if (res.them_food_bfs == 0 && (((tf.lo & food.lo) | (tf.hi & food.hi)) != 0ULL))
			res.them_food_bfs = step;

		u_vor.lo |= uf.lo & ~tf.lo;
		u_vor.hi |= uf.hi & ~tf.hi;
		t_vor.lo |= tf.lo & ~uf.lo;
		t_vor.hi |= tf.hi & ~uf.hi;
		claimed.lo |= uf.lo | tf.lo;
		claimed.hi |= uf.hi | tf.hi;

		struct bitboard ue = bb_expand(uf);
		struct bitboard te = bb_expand(tf);
		uf.lo = ue.lo & passable.lo & ~claimed.lo;
		uf.hi = ue.hi & passable.hi & ~claimed.hi;
		tf.lo = te.lo & passable.lo & ~claimed.lo;
		tf.hi = te.hi & passable.hi & ~claimed.hi;
		step++;
	}

	res.us_vor = bb_popcount(u_vor);
	res.them_vor = bb_popcount(t_vor);
	res.us_vor_food = bb_popcount((struct bitboard){ u_vor.lo & food.lo, u_vor.hi & food.hi });
	res.them_vor_food = bb_popcount((struct bitboard){ t_vor.lo & food.lo, t_vor.hi & food.hi });
	return res;
}

static inline struct nnue_v3_topo compute_v3_topo(const struct gamestate *state, const struct player *us,
						  const struct player *them)
{
	return compute_v3_topo_ex(state, us, them, nullptr, nullptr);
}

static inline struct nnue_v3_topo swap_topo(const struct nnue_v3_topo *t)
{
	return (struct nnue_v3_topo){
		.us_reach = t->them_reach,
		.them_reach = t->us_reach,
		.us_vor = t->them_vor,
		.them_vor = t->us_vor,
		.us_exits = t->them_exits,
		.them_exits = t->us_exits,
		.us_food_bfs = t->them_food_bfs,
		.them_food_bfs = t->us_food_bfs,
		.us_vor_food = t->them_vor_food,
		.them_vor_food = t->us_vor_food,
		.food_cnt = t->food_cnt,
		.separated = t->separated,
	};
}

struct nnue_v5_topo {
	struct nnue_v3_topo v4;
	i32 us_tv_reach;
	i32 them_tv_reach;
	i32 us_tv_vor;
	i32 them_tv_vor;
	i32 us_tail_static;
	i32 them_tail_static;
	i32 us_tail_bfs;
	i32 them_tail_bfs;
	i32 tv_us_can_tail;
	i32 tv_them_can_tail;
	bool tv_separated;
};

static inline struct nnue_v5_topo swap_v5_topo(const struct nnue_v5_topo *t)
{
	return (struct nnue_v5_topo){
		.v4 = swap_topo(&t->v4),
		.us_tv_reach = t->them_tv_reach,
		.them_tv_reach = t->us_tv_reach,
		.us_tv_vor = t->them_tv_vor,
		.them_tv_vor = t->us_tv_vor,
		.us_tail_static = t->them_tail_static,
		.them_tail_static = t->us_tail_static,
		.us_tail_bfs = t->them_tail_bfs,
		.them_tail_bfs = t->us_tail_bfs,
		.tv_us_can_tail = t->tv_them_can_tail,
		.tv_them_can_tail = t->tv_us_can_tail,
		.tv_separated = t->tv_separated,
	};
}

static inline void vac_at_set(struct bitboard vac_at[128], u64 *used_lo, u64 *used_hi,
			      i32 v, struct bitboard bit)
{
	if (v < 64) {
		u64 m = 1ULL << v;
		if ((*used_lo & m) == 0ULL) {
			vac_at[v] = bit;
			*used_lo |= m;
		} else {
			vac_at[v].lo |= bit.lo;
			vac_at[v].hi |= bit.hi;
		}
	} else {
		u64 m = 1ULL << (v - 64);
		if ((*used_hi & m) == 0ULL) {
			vac_at[v] = bit;
			*used_hi |= m;
		} else {
			vac_at[v].lo |= bit.lo;
			vac_at[v].hi |= bit.hi;
		}
	}
}

static inline void vac_at_add_player_disjoint(const struct player *p, struct bitboard vac_at[128],
					      u64 *used_lo, u64 *used_hi)
{
	struct bitboard seen = { 0, 0 };
	u8 grow_off = p->grow;
	u8 count = (u8)((p->ring_head - p->ring_tail) & (MAX_SIZE - 1));

	if (p->head < SQUARE_NB) {
		struct bitboard bit = { 0, 0 };
		bb_set_sq(&bit, p->head);
		i32 val = (i32)count + 1 + (i32)grow_off;
		if (val > 127)
			val = 127;
		vac_at_set(vac_at, used_lo, used_hi, val, bit);
		seen = bit;
	}

	u8 idx = p->ring_head;
	for (u8 k = count; k > 0; k--) {
		idx = (u8)((idx - 1) & (MAX_SIZE - 1));
		enum square sq = p->body_ring[idx];
		if (sq >= SQUARE_NB || bb_test_sq(&seen, sq))
			continue;
		struct bitboard bit = { 0, 0 };
		bb_set_sq(&bit, sq);
		i32 val = (i32)k + (i32)grow_off;
		if (val > 127)
			val = 127;
		vac_at_set(vac_at, used_lo, used_hi, val, bit);
		seen.lo |= bit.lo;
		seen.hi |= bit.hi;
	}
}

static struct nnue_v5_topo compute_v5_topo_core(const struct gamestate *state, const struct player *us,
						const struct player *them,
						const struct bitboard vac_at[128],
						u64 used_lo, u64 used_hi,
						enum square u_tail, enum square t_tail)
{
	struct nnue_v5_topo res = { 0 };
	struct bitboard u_reach_s = { 0, 0 }, t_reach_s = { 0, 0 };

	res.v4 = compute_v3_topo_ex(state, us, them, &u_reach_s, &t_reach_s);

	struct bitboard u_tail_bb = { 0, 0 }, t_tail_bb = { 0, 0 };
	if (u_tail < SQUARE_NB)
		bb_set_sq(&u_tail_bb, u_tail);
	if (t_tail < SQUARE_NB)
		bb_set_sq(&t_tail_bb, t_tail);

	struct bitboard u_tail_adj = bb_expand(u_tail_bb);
	struct bitboard t_tail_adj = bb_expand(t_tail_bb);
	res.us_tail_static = ((u_reach_s.lo & u_tail_adj.lo) | (u_reach_s.hi & u_tail_adj.hi)) != 0ULL ? 1 : 0;
	res.them_tail_static = ((t_reach_s.lo & t_tail_adj.lo) | (t_reach_s.hi & t_tail_adj.hi)) != 0ULL ? 1 : 0;

	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	struct bitboard u_head = { 0, 0 }, t_head = { 0, 0 };
	if (us->head < SQUARE_NB) {
		bb_set_sq(&u_head, us->head);
		occ.lo |= u_head.lo;
		occ.hi |= u_head.hi;
	}
	if (them->head < SQUARE_NB) {
		bb_set_sq(&t_head, them->head);
		occ.lo |= t_head.lo;
		occ.hi |= t_head.hi;
	}

	struct bitboard pass_s = {
		.lo = ~occ.lo,
		.hi = (~occ.hi) & BB_HI_MASK,
	};
	if (used_lo & (1ULL << 1)) {
		pass_s.lo |= vac_at[1].lo;
		pass_s.hi |= vac_at[1].hi;
	}
	/* Keep living heads blocked on step 1 even in degenerate length-1 test states. */
	pass_s.lo &= ~(u_head.lo | t_head.lo);
	pass_s.hi &= ~(u_head.hi | t_head.hi);

	struct bitboard uf = bb_expand(u_head);
	uf.lo &= pass_s.lo;
	uf.hi &= pass_s.hi;
	struct bitboard tf = bb_expand(t_head);
	tf.lo &= pass_s.lo;
	tf.hi &= pass_s.hi;

	struct bitboard u_reached = uf;
	struct bitboard t_reached = tf;
	struct bitboard claimed = { 0, 0 };
	struct bitboard u_vor = { 0, 0 };
	struct bitboard t_vor = { 0, 0 };
	i32 step = 1;

	while (bb_nonzero(uf) || bb_nonzero(tf)) {
		if (res.us_tail_bfs == 0 && (((uf.lo & u_tail_bb.lo) | (uf.hi & u_tail_bb.hi)) != 0ULL))
			res.us_tail_bfs = step;
		if (res.them_tail_bfs == 0 && (((tf.lo & t_tail_bb.lo) | (tf.hi & t_tail_bb.hi)) != 0ULL))
			res.them_tail_bfs = step;

		u_vor.lo |= uf.lo & ~tf.lo & ~claimed.lo;
		u_vor.hi |= uf.hi & ~tf.hi & ~claimed.hi;
		t_vor.lo |= tf.lo & ~uf.lo & ~claimed.lo;
		t_vor.hi |= tf.hi & ~uf.hi & ~claimed.hi;
		claimed.lo |= uf.lo | tf.lo;
		claimed.hi |= uf.hi | tf.hi;

		step++;
		if (step < 128) {
			bool has_v = step < 64 ? ((used_lo & (1ULL << step)) != 0ULL)
					       : ((used_hi & (1ULL << (step - 64))) != 0ULL);
			if (has_v) {
				pass_s.lo |= vac_at[step].lo;
				pass_s.hi |= vac_at[step].hi;
			}
		}
		struct bitboard ue = bb_expand(uf);
		struct bitboard te = bb_expand(tf);
		uf.lo = ue.lo & pass_s.lo & ~u_reached.lo;
		uf.hi = ue.hi & pass_s.hi & ~u_reached.hi;
		tf.lo = te.lo & pass_s.lo & ~t_reached.lo;
		tf.hi = te.hi & pass_s.hi & ~t_reached.hi;
		u_reached.lo |= uf.lo;
		u_reached.hi |= uf.hi;
		t_reached.lo |= tf.lo;
		t_reached.hi |= tf.hi;
	}

	res.us_tv_reach = bb_popcount(u_reached);
	res.them_tv_reach = bb_popcount(t_reached);
	res.us_tv_vor = bb_popcount(u_vor);
	res.them_tv_vor = bb_popcount(t_vor);
	res.tv_us_can_tail = res.us_tail_bfs > 0 ? 1 : 0;
	res.tv_them_can_tail = res.them_tail_bfs > 0 ? 1 : 0;
	res.tv_separated = ((u_reached.lo & t_reached.lo) | (u_reached.hi & t_reached.hi)) == 0ULL;
	return res;
}

static struct nnue_v5_topo compute_v5_topo(const struct gamestate *state, const struct player *us,
					   const struct player *them, const u8 vacate[SQUARE_NB],
					   enum square u_tail, enum square t_tail)
{
	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	if (us->head < SQUARE_NB)
		bb_set_sq(&occ, us->head);
	if (them->head < SQUARE_NB)
		bb_set_sq(&occ, them->head);

	u64 lo = occ.lo;
	while (lo) {
		i32 sq = __builtin_ctzll(lo);
		u8 v = vacate[sq];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 1ULL << sq, 0ULL });
		lo &= lo - 1;
	}
	u64 hi = occ.hi;
	while (hi) {
		i32 b = __builtin_ctzll(hi);
		u8 v = vacate[64 + b];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 0ULL, 1ULL << b });
		hi &= hi - 1;
	}

	return compute_v5_topo_core(state, us, them, vac_at, used_lo, used_hi, u_tail, t_tail);
}

static struct nnue_v5_topo compute_v5_topo_state(const struct gamestate *state)
{
	struct bitboard u_all = state->white.body;
	struct bitboard t_all = state->black.body;
	if (state->white.head < SQUARE_NB)
		bb_set_sq(&u_all, state->white.head);
	if (state->black.head < SQUARE_NB)
		bb_set_sq(&t_all, state->black.head);

	if (((u_all.lo & t_all.lo) | (u_all.hi & t_all.hi)) != 0ULL) {
		u8 vacate[SQUARE_NB] = { 0 };
		fill_player_vacate(&state->white, vacate);
		fill_player_vacate(&state->black, vacate);
		return compute_v5_topo(state, &state->white, &state->black, vacate,
				       player_tail_sq(&state->white), player_tail_sq(&state->black));
	}

	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	vac_at_add_player_disjoint(&state->white, vac_at, &used_lo, &used_hi);
	vac_at_add_player_disjoint(&state->black, vac_at, &used_lo, &used_hi);
	return compute_v5_topo_core(state, &state->white, &state->black, vac_at, used_lo, used_hi,
				    player_tail_sq(&state->white), player_tail_sq(&state->black));
}

static void append_bb_features(const struct bitboard *bb, i32 base, i32 out[NNUE_MAX_ACTIVE], size_t *count)
{
	u64 lo = bb->lo;
	u64 hi = bb->hi;

	while (lo && *count < NNUE_MAX_ACTIVE) {
		i32 bit = __builtin_ctzll(lo);
		out[(*count)++] = base + bit;
		lo &= lo - 1;
	}
	while (hi && *count < NNUE_MAX_ACTIVE) {
		i32 bit = __builtin_ctzll(hi);
		out[(*count)++] = base + 64 + bit;
		hi &= hi - 1;
	}
}

size_t nnue_extract_features(const struct gamestate *state, int perspective, i32 out[NNUE_MAX_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = 0;

	if (us->head < SQUARE_NB && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_PLANE_US_HEAD + (i32)us->head;
	append_bb_features(&us->body, NNUE_PLANE_US_BODY, out, &n);

	if (them->head < SQUARE_NB && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_PLANE_THEM_HEAD + (i32)them->head;
	append_bb_features(&them->body, NNUE_PLANE_THEM_BODY, out, &n);

	append_bb_features(&state->food, NNUE_PLANE_FOOD, out, &n);

	if (n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_US_HEALTH + health_idx(us->health);
	if (n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_THEM_HEALTH + health_idx(them->health);
	if (n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_US_LEN + len_idx(us->length);
	if (n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_THEM_LEN + len_idx(them->length);
	if (n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_LEN_CMP + len_cmp_idx(us->length, them->length);
	if (!tail_vacates(us) && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_US_TAIL_STUCK;
	if (!tail_vacates(them) && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_FEAT_THEM_TAIL_STUCK;

	return n;
}

static inline void append_v3_health_feats(i8 health, i32 base, i32 out[NNUE_MAX_ACTIVE], size_t *n)
{
	i32 hp = health_idx(health);

	if (hp < NNUE_V3_HP_EXACT && *n < NNUE_MAX_ACTIVE)
		out[(*n)++] = base + hp;
	for (i32 i = 0; i < NNUE_V3_HP_THRESH_NB; i++) {
		if (hp >= V3_HP_THRESH[i] && *n < NNUE_MAX_ACTIVE)
			out[(*n)++] = base + NNUE_V3_HP_EXACT + i;
	}
}

static inline void append_v3_len_feats(u8 length, i32 base, i32 out[NNUE_MAX_ACTIVE], size_t *n)
{
	i32 len = (i32)length;

	for (i32 i = 0; i < NNUE_V3_LEN_THRESH_NB; i++) {
		if (len >= V3_LEN_THRESH[i] && *n < NNUE_MAX_ACTIVE)
			out[(*n)++] = base + i;
	}
}

static inline void append_v3_len_diff_feats(i32 diff, i32 base, i32 *out, size_t *n)
{
	if (diff <= -16)
		out[(*n)++] = base + 0;
	if (diff <= -8)
		out[(*n)++] = base + 1;
	if (diff <= -4)
		out[(*n)++] = base + 2;
	if (diff <= -2)
		out[(*n)++] = base + 3;
	if (diff <= -1)
		out[(*n)++] = base + 4;
	if (diff == 0)
		out[(*n)++] = base + 5;
	if (diff >= 1)
		out[(*n)++] = base + 6;
	if (diff >= 2)
		out[(*n)++] = base + 7;
	if (diff >= 4)
		out[(*n)++] = base + 8;
	if (diff >= 8)
		out[(*n)++] = base + 9;
	if (diff >= 16)
		out[(*n)++] = base + 10;
}

size_t nnue_extract_v3_global_features(const struct gamestate *state, int perspective,
				       i32 out[NNUE_MAX_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = 0;

	if (us->head < SQUARE_NB && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_PLANE_US_HEAD + (i32)us->head;
	append_bb_features(&us->body, NNUE_PLANE_US_BODY, out, &n);

	if (them->head < SQUARE_NB && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_PLANE_THEM_HEAD + (i32)them->head;
	append_bb_features(&them->body, NNUE_PLANE_THEM_BODY, out, &n);

	append_bb_features(&state->food, NNUE_PLANE_FOOD, out, &n);

	append_v3_health_feats(us->health, NNUE_V3_FEAT_US_HEALTH, out, &n);
	append_v3_health_feats(them->health, NNUE_V3_FEAT_THEM_HEALTH, out, &n);
	append_v3_len_feats(us->length, NNUE_V3_FEAT_US_LEN, out, &n);
	append_v3_len_feats(them->length, NNUE_V3_FEAT_THEM_LEN, out, &n);
	append_v3_len_diff_feats((i32)us->length - (i32)them->length, NNUE_V3_FEAT_LEN_DIFF, out, &n);
	if (!tail_vacates(us) && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_V3_FEAT_US_TAIL_STUCK;
	if (!tail_vacates(them) && n < NNUE_MAX_ACTIVE)
		out[n++] = NNUE_V3_FEAT_THEM_TAIL_STUCK;

	return n;
}

static const i8 NNUE_SQ_X[SQUARE_NB] = {
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
};

static const i8 NNUE_SQ_Y[SQUARE_NB] = {
	0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
	2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
	3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
	4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
	5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
	6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
	7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
	8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
	9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
	10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
};

static const u64 NNUE_WIN_WALL_MASK[SQUARE_NB] = {
	0x01C3870FFFFFFULL, 0x00C18307FFFFFULL, 0x00408103FFFFFULL, 0x00000001FFFFFULL,
	0x00000001FFFFFULL, 0x00000001FFFFFULL, 0x00000001FFFFFULL, 0x00000001FFFFFULL,
	0x10204081FFFFFULL, 0x183060C1FFFFFULL, 0x1C3870E1FFFFFULL, 0x01C3870E1FFFFULL,
	0x00C183060FFFFULL, 0x0040810207FFFULL, 0x0000000003FFFULL, 0x0000000003FFFULL,
	0x0000000003FFFULL, 0x0000000003FFFULL, 0x0000000003FFFULL, 0x1020408103FFFULL,
	0x183060C183FFFULL, 0x1C3870E1C3FFFULL, 0x01C3870E1C3FFULL, 0x00C183060C1FFULL,
	0x00408102040FFULL, 0x000000000007FULL, 0x000000000007FULL, 0x000000000007FULL,
	0x000000000007FULL, 0x000000000007FULL, 0x102040810207FULL, 0x183060C18307FULL,
	0x1C3870E1C387FULL, 0x01C3870E1C387ULL, 0x00C183060C183ULL, 0x0040810204081ULL,
	0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL,
	0x0000000000000ULL, 0x1020408102040ULL, 0x183060C183060ULL, 0x1C3870E1C3870ULL,
	0x01C3870E1C387ULL, 0x00C183060C183ULL, 0x0040810204081ULL, 0x0000000000000ULL,
	0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL,
	0x1020408102040ULL, 0x183060C183060ULL, 0x1C3870E1C3870ULL, 0x01C3870E1C387ULL,
	0x00C183060C183ULL, 0x0040810204081ULL, 0x0000000000000ULL, 0x0000000000000ULL,
	0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL, 0x1020408102040ULL,
	0x183060C183060ULL, 0x1C3870E1C3870ULL, 0x01C3870E1C387ULL, 0x00C183060C183ULL,
	0x0040810204081ULL, 0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL,
	0x0000000000000ULL, 0x0000000000000ULL, 0x1020408102040ULL, 0x183060C183060ULL,
	0x1C3870E1C3870ULL, 0x01C3870E1C387ULL, 0x00C183060C183ULL, 0x0040810204081ULL,
	0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL, 0x0000000000000ULL,
	0x0000000000000ULL, 0x1020408102040ULL, 0x183060C183060ULL, 0x1C3870E1C3870ULL,
	0x1FC3870E1C387ULL, 0x1FC183060C183ULL, 0x1FC0810204081ULL, 0x1FC0000000000ULL,
	0x1FC0000000000ULL, 0x1FC0000000000ULL, 0x1FC0000000000ULL, 0x1FC0000000000ULL,
	0x1FE0408102040ULL, 0x1FF060C183060ULL, 0x1FF870E1C3870ULL, 0x1FFF870E1C387ULL,
	0x1FFF83060C183ULL, 0x1FFF810204081ULL, 0x1FFF800000000ULL, 0x1FFF800000000ULL,
	0x1FFF800000000ULL, 0x1FFF800000000ULL, 0x1FFF800000000ULL, 0x1FFFC08102040ULL,
	0x1FFFE0C183060ULL, 0x1FFFF0E1C3870ULL, 0x1FFFFF0E1C387ULL, 0x1FFFFF060C183ULL,
	0x1FFFFF0204081ULL, 0x1FFFFF0000000ULL, 0x1FFFFF0000000ULL, 0x1FFFFF0000000ULL,
	0x1FFFFF0000000ULL, 0x1FFFFF0000000ULL, 0x1FFFFF8102040ULL, 0x1FFFFFC183060ULL,
	0x1FFFFFE1C3870ULL,
};

static inline void bb_to_rows11_pad(struct bitboard bb, u16 rows[17])
{
	rows[0] = rows[1] = rows[2] = 0;
	rows[3]  = (u16)(((bb.lo >> 0)  & 0x7FFu) << 3);
	rows[4]  = (u16)(((bb.lo >> 11) & 0x7FFu) << 3);
	rows[5]  = (u16)(((bb.lo >> 22) & 0x7FFu) << 3);
	rows[6]  = (u16)(((bb.lo >> 33) & 0x7FFu) << 3);
	rows[7]  = (u16)(((bb.lo >> 44) & 0x7FFu) << 3);
	rows[8]  = (u16)((((bb.lo >> 55) | (bb.hi << 9)) & 0x7FFu) << 3);
	rows[9]  = (u16)(((bb.hi >> 2)  & 0x7FFu) << 3);
	rows[10] = (u16)(((bb.hi >> 13) & 0x7FFu) << 3);
	rows[11] = (u16)(((bb.hi >> 24) & 0x7FFu) << 3);
	rows[12] = (u16)(((bb.hi >> 35) & 0x7FFu) << 3);
	rows[13] = (u16)(((bb.hi >> 46) & 0x7FFu) << 3);
	rows[14] = rows[15] = rows[16] = 0;
}

static inline u64 pack_win7_pad(const u16 r[17], i32 hx, i32 hy)
{
	const u16 *p = r + hy;
	return ((u64)((p[0] >> hx) & 0x7Fu) << 0)  |
	       ((u64)((p[1] >> hx) & 0x7Fu) << 7)  |
	       ((u64)((p[2] >> hx) & 0x7Fu) << 14) |
	       ((u64)((p[3] >> hx) & 0x7Fu) << 21) |
	       ((u64)((p[4] >> hx) & 0x7Fu) << 28) |
	       ((u64)((p[5] >> hx) & 0x7Fu) << 35) |
	       ((u64)((p[6] >> hx) & 0x7Fu) << 42);
}

static inline void emit_u64(u64 m, i32 base, i32 *out, size_t *n)
{
	size_t idx = *n;
	while (m) {
		out[idx++] = base + __builtin_ctzll(m);
		m &= m - 1;
	}
	*n = idx;
}

static size_t extract_ego_and_rel(const struct gamestate *state, const struct player *us,
				  const struct player *them, i32 win_wall, i32 win_ub, i32 win_th,
				  i32 win_tb, i32 win_food, i32 edx_base, i32 edy_base, i32 edist_base,
				  i32 fdx_base, i32 fdy_base, i32 fdist_base, i32 *out, size_t n)
{
	if (us->head >= SQUARE_NB) {
		out[n++] = fdist_base + 21;
		return n;
	}

	i32 hx = NNUE_SQ_X[us->head];
	i32 hy = NNUE_SQ_Y[us->head];
	u16 r_ub[17], r_tb[17], r_fd[17];

	bb_to_rows11_pad(us->body, r_ub);
	bb_to_rows11_pad(them->body, r_tb);
	bb_to_rows11_pad(state->food, r_fd);

	emit_u64(NNUE_WIN_WALL_MASK[us->head], win_wall, out, &n);
	emit_u64(pack_win7_pad(r_ub, hx, hy), win_ub, out, &n);

	if (them->head < SQUARE_NB) {
		i32 edx = NNUE_SQ_X[them->head] - hx;
		i32 edy = NNUE_SQ_Y[them->head] - hy;
		if ((unsigned)(edx + 3) < 7u && (unsigned)(edy + 3) < 7u)
			out[n++] = win_th + (edy + 3) * NNUE_V2_WIN_SIDE + (edx + 3);
		emit_u64(pack_win7_pad(r_tb, hx, hy), win_tb, out, &n);
		emit_u64(pack_win7_pad(r_fd, hx, hy), win_food, out, &n);
		out[n++] = edx_base + edx + 10;
		out[n++] = edy_base + edy + 10;
		out[n++] = edist_base + abs(edx) + abs(edy);
	} else {
		emit_u64(pack_win7_pad(r_tb, hx, hy), win_tb, out, &n);
		emit_u64(pack_win7_pad(r_fd, hx, hy), win_food, out, &n);
	}

	i32 best_d = 999;
	enum square best_sq = SQ_NONE;
	u64 flo = state->food.lo, fhi = state->food.hi;

	while (flo) {
		i32 sq = __builtin_ctzll(flo);
		i32 d = abs(NNUE_SQ_X[sq] - hx) + abs(NNUE_SQ_Y[sq] - hy);
		if (d < best_d) {
			best_d = d;
			best_sq = (enum square)sq;
		}
		flo &= flo - 1;
	}
	while (fhi) {
		i32 sq = 64 + __builtin_ctzll(fhi);
		i32 d = abs(NNUE_SQ_X[sq] - hx) + abs(NNUE_SQ_Y[sq] - hy);
		if (d < best_d) {
			best_d = d;
			best_sq = (enum square)sq;
		}
		fhi &= fhi - 1;
	}

	if (best_sq < SQUARE_NB) {
		out[n++] = fdx_base + NNUE_SQ_X[best_sq] - hx + 10;
		out[n++] = fdy_base + NNUE_SQ_Y[best_sq] - hy + 10;
		out[n++] = fdist_base + best_d;
	} else {
		out[n++] = fdist_base + 21;
	}

	return n;
}

size_t nnue_extract_v2_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V2_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;

	return extract_ego_and_rel(state, us, them, NNUE_V2_WIN_WALL, NNUE_V2_WIN_US_BODY,
				   NNUE_V2_WIN_THEM_HEAD, NNUE_V2_WIN_THEM_BODY, NNUE_V2_WIN_FOOD,
				   NNUE_V2_ENEMY_DX, NNUE_V2_ENEMY_DY, NNUE_V2_ENEMY_DIST,
				   NNUE_V2_FOOD_DX, NNUE_V2_FOOD_DY, NNUE_V2_FOOD_DIST, out, 0);
}

static inline void append_margin_feats(i32 margin, i32 base, i32 *out, size_t *n)
{
	if (margin < -8)
		out[(*n)++] = base + 0;
	if (margin < -3)
		out[(*n)++] = base + 1;
	if (margin < 0)
		out[(*n)++] = base + 2;
	if (margin >= 0)
		out[(*n)++] = base + 3;
	if (margin >= 6)
		out[(*n)++] = base + 4;
}

static size_t append_v3_topo_features(const struct nnue_v3_topo *topo, const struct player *us,
				      const struct player *them, i32 *out, size_t n)
{
	for (i32 i = 0; i < NNUE_V3_REACH_THRESH_NB; i++) {
		if (topo->us_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V3_US_REACH + i;
		if (topo->them_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V3_THEM_REACH + i;
	}

	i32 vdiff = topo->us_vor - topo->them_vor;
	if (vdiff <= -25)
		out[n++] = NNUE_V3_VOR_DIFF + 0;
	if (vdiff <= -16)
		out[n++] = NNUE_V3_VOR_DIFF + 1;
	if (vdiff <= -10)
		out[n++] = NNUE_V3_VOR_DIFF + 2;
	if (vdiff <= -6)
		out[n++] = NNUE_V3_VOR_DIFF + 3;
	if (vdiff <= -3)
		out[n++] = NNUE_V3_VOR_DIFF + 4;
	if (vdiff <= -1)
		out[n++] = NNUE_V3_VOR_DIFF + 5;
	if (vdiff == 0)
		out[n++] = NNUE_V3_VOR_DIFF + 6;
	if (vdiff >= 1)
		out[n++] = NNUE_V3_VOR_DIFF + 7;
	if (vdiff >= 3)
		out[n++] = NNUE_V3_VOR_DIFF + 8;
	if (vdiff >= 6)
		out[n++] = NNUE_V3_VOR_DIFF + 9;
	if (vdiff >= 10)
		out[n++] = NNUE_V3_VOR_DIFF + 10;
	if (vdiff >= 16)
		out[n++] = NNUE_V3_VOR_DIFF + 11;
	if (vdiff >= 25)
		out[n++] = NNUE_V3_VOR_DIFF + 12;

	if (topo->separated)
		out[n++] = NNUE_V3_SEPARATED;

	append_margin_feats(topo->us_reach - (i32)us->length, NNUE_V3_US_MARGIN, out, &n);
	append_margin_feats(topo->them_reach - (i32)them->length, NNUE_V3_THEM_MARGIN, out, &n);

	return n;
}

static size_t extract_v3_local_with_topo(const struct gamestate *state, int perspective,
					 const struct nnue_v3_topo *topo,
					 i32 out[NNUE_V3_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = extract_ego_and_rel(state, us, them, NNUE_V3_WIN_WALL, NNUE_V3_WIN_US_BODY,
				       NNUE_V3_WIN_THEM_HEAD, NNUE_V3_WIN_THEM_BODY, NNUE_V3_WIN_FOOD,
				       NNUE_V3_ENEMY_DX, NNUE_V3_ENEMY_DY, NNUE_V3_ENEMY_DIST,
				       NNUE_V3_FOOD_DX, NNUE_V3_FOOD_DY, NNUE_V3_FOOD_DIST, out, 0);

	return append_v3_topo_features(topo, us, them, out, n);
}

size_t nnue_extract_v3_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V3_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	struct nnue_v3_topo topo = compute_v3_topo(state, us, them);

	return extract_v3_local_with_topo(state, perspective, &topo, out);
}

static inline void ft_add(i16 acc[NNUE_FT_SIZE], const i16 col[NNUE_FT_SIZE])
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	for (i32 i = 0; i < NNUE_FT_SIZE; i += 32) {
		__m512i a = _mm512_loadu_si512((const __m512i *)(acc + i));
		__m512i b = _mm512_loadu_si512((const __m512i *)(col + i));

		_mm512_storeu_si512((__m512i *)(acc + i), _mm512_add_epi16(a, b));
	}
#elif defined(__AVX2__)
	for (i32 i = 0; i < NNUE_FT_SIZE; i += 16) {
		__m256i a = _mm256_loadu_si256((const __m256i *)(acc + i));
		__m256i b = _mm256_loadu_si256((const __m256i *)(col + i));

		_mm256_storeu_si256((__m256i *)(acc + i), _mm256_add_epi16(a, b));
	}
#else
	for (i32 i = 0; i < NNUE_FT_SIZE; i++)
		acc[i] = (i16)(acc[i] + col[i]);
#endif
}

static inline void ft_sub(i16 acc[NNUE_FT_SIZE], const i16 col[NNUE_FT_SIZE])
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	for (i32 i = 0; i < NNUE_FT_SIZE; i += 32) {
		__m512i a = _mm512_loadu_si512((const __m512i *)(acc + i));
		__m512i b = _mm512_loadu_si512((const __m512i *)(col + i));

		_mm512_storeu_si512((__m512i *)(acc + i), _mm512_sub_epi16(a, b));
	}
#elif defined(__AVX2__)
	for (i32 i = 0; i < NNUE_FT_SIZE; i += 16) {
		__m256i a = _mm256_loadu_si256((const __m256i *)(acc + i));
		__m256i b = _mm256_loadu_si256((const __m256i *)(col + i));

		_mm256_storeu_si256((__m256i *)(acc + i), _mm256_sub_epi16(a, b));
	}
#else
	for (i32 i = 0; i < NNUE_FT_SIZE; i++)
		acc[i] = (i16)(acc[i] - col[i]);
#endif
}

static inline void collect_bb_diff(const struct bitboard *prev, const struct bitboard *curr, i32 base,
				   i32 rem[NNUE_MAX_ACTIVE], size_t *n_rem,
				   i32 add[NNUE_MAX_ACTIVE], size_t *n_add)
{
	u64 rem_lo = prev->lo & ~curr->lo;
	u64 rem_hi = prev->hi & ~curr->hi;
	u64 add_lo = curr->lo & ~prev->lo;
	u64 add_hi = curr->hi & ~prev->hi;

	while (rem_lo) {
		i32 bit = __builtin_ctzll(rem_lo);
		rem[(*n_rem)++] = base + bit;
		rem_lo &= rem_lo - 1;
	}
	while (rem_hi) {
		i32 bit = __builtin_ctzll(rem_hi);
		rem[(*n_rem)++] = base + 64 + bit;
		rem_hi &= rem_hi - 1;
	}
	while (add_lo) {
		i32 bit = __builtin_ctzll(add_lo);
		add[(*n_add)++] = base + bit;
		add_lo &= add_lo - 1;
	}
	while (add_hi) {
		i32 bit = __builtin_ctzll(add_hi);
		add[(*n_add)++] = base + 64 + bit;
		add_hi &= add_hi - 1;
	}
}

static inline void collect_scalar_diff(i32 prev_feat, i32 curr_feat,
				       i32 rem[NNUE_MAX_ACTIVE], size_t *n_rem,
				       i32 add[NNUE_MAX_ACTIVE], size_t *n_add)
{
	if (prev_feat == curr_feat)
		return;
	if (prev_feat >= 0)
		rem[(*n_rem)++] = prev_feat;
	if (curr_feat >= 0)
		add[(*n_add)++] = curr_feat;
}

static inline void diff_v3_health(i8 ph, i8 ch, i32 base, i32 *rem, size_t *n_rem, i32 *add, size_t *n_add)
{
	i32 p = health_idx(ph);
	i32 c = health_idx(ch);

	if (p == c)
		return;
	collect_scalar_diff(p < NNUE_V3_HP_EXACT ? base + p : -1, c < NNUE_V3_HP_EXACT ? base + c : -1,
			    rem, n_rem, add, n_add);
	for (i32 i = 0; i < NNUE_V3_HP_THRESH_NB; i++) {
		bool pb = p >= V3_HP_THRESH[i];
		bool cb = c >= V3_HP_THRESH[i];
		if (pb && !cb)
			rem[(*n_rem)++] = base + NNUE_V3_HP_EXACT + i;
		else if (!pb && cb)
			add[(*n_add)++] = base + NNUE_V3_HP_EXACT + i;
	}
}

static inline void diff_v3_len(u8 pl, u8 cl, i32 base, i32 *rem, size_t *n_rem, i32 *add, size_t *n_add)
{
	if (pl == cl)
		return;
	for (i32 i = 0; i < NNUE_V3_LEN_THRESH_NB; i++) {
		bool pb = (i32)pl >= V3_LEN_THRESH[i];
		bool cb = (i32)cl >= V3_LEN_THRESH[i];
		if (pb && !cb)
			rem[(*n_rem)++] = base + i;
		else if (!pb && cb)
			add[(*n_add)++] = base + i;
	}
}

static inline void diff_v3_len_diff(i32 pd, i32 cd, i32 base, i32 *rem, size_t *n_rem, i32 *add, size_t *n_add)
{
	if (pd == cd)
		return;
	i32 pf[NNUE_V3_LEN_DIFF_FEATS], cf[NNUE_V3_LEN_DIFF_FEATS];
	size_t np = 0, nc = 0;
	bool has_p[NNUE_V3_LEN_DIFF_FEATS] = { 0 };
	bool has_c[NNUE_V3_LEN_DIFF_FEATS] = { 0 };

	append_v3_len_diff_feats(pd, 0, pf, &np);
	append_v3_len_diff_feats(cd, 0, cf, &nc);
	for (size_t i = 0; i < np; i++)
		has_p[pf[i]] = true;
	for (size_t i = 0; i < nc; i++)
		has_c[cf[i]] = true;
	for (i32 i = 0; i < NNUE_V3_LEN_DIFF_FEATS; i++) {
		if (has_p[i] && !has_c[i])
			rem[(*n_rem)++] = base + i;
		else if (!has_p[i] && has_c[i])
			add[(*n_add)++] = base + i;
	}
}

static inline void apply_ft_deltas(const struct nnue_net *net, i16 dst[NNUE_FT_SIZE],
				   const i16 src[NNUE_FT_SIZE],
				   const i32 *rem, size_t n_rem,
				   const i32 *add, size_t n_add)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
	__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
	__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
	__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
	__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
	__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
	__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
	__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));

	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = net_ft_weight(net, rem[k]);
		r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = net_ft_weight(net, add[k]);
		r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
	}

	_mm512_storeu_si512((__m512i *)(dst + 0), r0);
	_mm512_storeu_si512((__m512i *)(dst + 32), r1);
	_mm512_storeu_si512((__m512i *)(dst + 64), r2);
	_mm512_storeu_si512((__m512i *)(dst + 96), r3);
	_mm512_storeu_si512((__m512i *)(dst + 128), r4);
	_mm512_storeu_si512((__m512i *)(dst + 160), r5);
	_mm512_storeu_si512((__m512i *)(dst + 192), r6);
	_mm512_storeu_si512((__m512i *)(dst + 224), r7);
#elif defined(__AVX2__)
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++)
		ft_sub(dst, net_ft_weight(net, rem[k]));
	for (size_t k = 0; k < n_add; k++)
		ft_add(dst, net_ft_weight(net, add[k]));
#else
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++)
		ft_sub(dst, net_ft_weight(net, rem[k]));
	for (size_t k = 0; k < n_add; k++)
		ft_add(dst, net_ft_weight(net, add[k]));
#endif
}

static inline void append_food_bfs_feats(i32 d, i32 base, i32 *out, size_t *n)
{
	if (d <= 0)
		return;
	if (d == 1)
		out[(*n)++] = base + 0;
	if (d <= 2)
		out[(*n)++] = base + 1;
	if (d <= 3)
		out[(*n)++] = base + 2;
	if (d <= 4)
		out[(*n)++] = base + 3;
	if (d <= 6)
		out[(*n)++] = base + 4;
	if (d <= 9)
		out[(*n)++] = base + 5;
	if (d <= 13)
		out[(*n)++] = base + 6;
	out[(*n)++] = base + 7;
}

static size_t append_v4_extra_features(const struct nnue_v3_topo *topo, const struct player *us,
				       const struct player *them, i32 *out, size_t n)
{
	out[n++] = NNUE_V4_US_EXITS + clamp_i32(topo->us_exits, 0, 3);
	out[n++] = NNUE_V4_THEM_EXITS + clamp_i32(topo->them_exits, 0, 3);

	if (us->head < SQUARE_NB && them->head < SQUARE_NB) {
		i32 d = abs((i32)file_of(us->head) - (i32)file_of(them->head)) +
			abs((i32)rank_of(us->head) - (i32)rank_of(them->head));
		if (d == 2) {
			if (us->length > them->length)
				out[n++] = NNUE_V4_H2H_THREAT + 0;
			else if (us->length == them->length)
				out[n++] = NNUE_V4_H2H_THREAT + 1;
			else
				out[n++] = NNUE_V4_H2H_THREAT + 2;
		}
	}

	i32 rdiff = topo->us_reach - topo->them_reach;
	if (rdiff <= -32)
		out[n++] = NNUE_V4_REACH_DIFF + 0;
	if (rdiff <= -16)
		out[n++] = NNUE_V4_REACH_DIFF + 1;
	if (rdiff <= -8)
		out[n++] = NNUE_V4_REACH_DIFF + 2;
	if (rdiff <= -4)
		out[n++] = NNUE_V4_REACH_DIFF + 3;
	if (rdiff <= -1)
		out[n++] = NNUE_V4_REACH_DIFF + 4;
	if (rdiff == 0)
		out[n++] = NNUE_V4_REACH_DIFF + 5;
	if (rdiff >= 1)
		out[n++] = NNUE_V4_REACH_DIFF + 6;
	if (rdiff >= 4)
		out[n++] = NNUE_V4_REACH_DIFF + 7;
	if (rdiff >= 8)
		out[n++] = NNUE_V4_REACH_DIFF + 8;
	if (rdiff >= 16)
		out[n++] = NNUE_V4_REACH_DIFF + 9;
	if (rdiff >= 32)
		out[n++] = NNUE_V4_REACH_DIFF + 10;

	append_margin_feats(topo->us_vor - (i32)us->length, NNUE_V4_US_VOR_MARGIN, out, &n);
	append_margin_feats(topo->them_vor - (i32)them->length, NNUE_V4_THEM_VOR_MARGIN, out, &n);

	i32 uf = topo->us_food_bfs > 0 ? topo->us_food_bfs : 999;
	i32 tf = topo->them_food_bfs > 0 ? topo->them_food_bfs : 999;
	if (uf == 999 && tf == 999)
		out[n++] = NNUE_V4_FOOD_RACE + 3;
	else if (uf < tf)
		out[n++] = NNUE_V4_FOOD_RACE + 0;
	else if (uf == tf)
		out[n++] = NNUE_V4_FOOD_RACE + 1;
	else
		out[n++] = NNUE_V4_FOOD_RACE + 2;

	append_food_bfs_feats(topo->us_food_bfs, NNUE_V4_US_FOOD_BFS, out, &n);
	append_food_bfs_feats(topo->them_food_bfs, NNUE_V4_THEM_FOOD_BFS, out, &n);

	out[n++] = NNUE_V4_FOOD_CNT + clamp_i32(topo->food_cnt, 0, 4);

	i32 vfdiff = topo->us_vor_food - topo->them_vor_food;
	if (vfdiff <= -2)
		out[n++] = NNUE_V4_VOR_FOOD_DIFF + 0;
	else if (vfdiff == -1)
		out[n++] = NNUE_V4_VOR_FOOD_DIFF + 1;
	else if (vfdiff == 0)
		out[n++] = NNUE_V4_VOR_FOOD_DIFF + 2;
	else if (vfdiff == 1)
		out[n++] = NNUE_V4_VOR_FOOD_DIFF + 3;
	else
		out[n++] = NNUE_V4_VOR_FOOD_DIFF + 4;

	return n;
}

static size_t extract_v4_local_with_topo(const struct gamestate *state, int perspective,
					 const struct nnue_v3_topo *topo,
					 i32 out[NNUE_V4_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = extract_ego_and_rel(state, us, them, NNUE_V3_WIN_WALL, NNUE_V3_WIN_US_BODY,
				       NNUE_V3_WIN_THEM_HEAD, NNUE_V3_WIN_THEM_BODY, NNUE_V3_WIN_FOOD,
				       NNUE_V3_ENEMY_DX, NNUE_V3_ENEMY_DY, NNUE_V3_ENEMY_DIST,
				       NNUE_V3_FOOD_DX, NNUE_V3_FOOD_DY, NNUE_V3_FOOD_DIST, out, 0);

	n = append_v3_topo_features(topo, us, them, out, n);
	return append_v4_extra_features(topo, us, them, out, n);
}

size_t nnue_extract_v4_local_features(const struct gamestate *state, int perspective,
				      i32 out[NNUE_V4_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	struct nnue_v3_topo topo = compute_v3_topo(state, us, them);

	return extract_v4_local_with_topo(state, perspective, &topo, out);
}

static inline void append_v5_tail_bfs_feats(i32 d, i32 base, i32 *out, size_t *n)
{
	if (d <= 0)
		return;
	if (d == 1)
		out[(*n)++] = base + 0;
	if (d <= 2)
		out[(*n)++] = base + 1;
	if (d <= 4)
		out[(*n)++] = base + 2;
	if (d <= 8)
		out[(*n)++] = base + 3;
	out[(*n)++] = base + 4;
}

static inline void append_v5_tv_margin_feats(i32 margin, i32 base, i32 *out, size_t *n)
{
	if (margin < -4)
		out[(*n)++] = base + 0;
	if (margin < 0)
		out[(*n)++] = base + 1;
	if (margin >= 0)
		out[(*n)++] = base + 2;
	if (margin >= 8)
		out[(*n)++] = base + 3;
}

static size_t append_v5_extra_features(const struct nnue_v5_topo *topo, const struct player *us,
				       const struct player *them, i32 *out, size_t n)
{
	if (topo->us_tail_static)
		out[n++] = NNUE_V5_US_TAIL_STATIC;
	if (topo->them_tail_static)
		out[n++] = NNUE_V5_THEM_TAIL_STATIC;

	for (i32 i = 0; i < NNUE_V3_REACH_THRESH_NB; i++) {
		if (topo->us_tv_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V5_US_TV_REACH + i;
		if (topo->them_tv_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V5_THEM_TV_REACH + i;
	}

	i32 rdiff = topo->us_tv_reach - topo->them_tv_reach;
	if (rdiff <= -32)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 0;
	if (rdiff <= -16)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 1;
	if (rdiff <= -8)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 2;
	if (rdiff <= -4)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 3;
	if (rdiff <= -1)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 4;
	if (rdiff == 0)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 5;
	if (rdiff >= 1)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 6;
	if (rdiff >= 4)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 7;
	if (rdiff >= 8)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 8;
	if (rdiff >= 16)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 9;
	if (rdiff >= 32)
		out[n++] = NNUE_V5_TV_REACH_DIFF + 10;

	append_v5_tail_bfs_feats(topo->us_tail_bfs, NNUE_V5_US_TAIL_BFS, out, &n);
	append_v5_tail_bfs_feats(topo->them_tail_bfs, NNUE_V5_THEM_TAIL_BFS, out, &n);
	if (topo->tv_us_can_tail)
		out[n++] = NNUE_V5_TV_US_CAN_TAIL;
	if (topo->tv_them_can_tail)
		out[n++] = NNUE_V5_TV_THEM_CAN_TAIL;
	if (topo->tv_separated)
		out[n++] = NNUE_V5_TV_SEPARATED;

	append_v5_tv_margin_feats(topo->us_tv_reach - (i32)us->length, NNUE_V5_TV_US_MARGIN, out, &n);
	append_v5_tv_margin_feats(topo->them_tv_reach - (i32)them->length, NNUE_V5_TV_THEM_MARGIN, out, &n);

	i32 vdiff = topo->us_tv_vor - topo->them_tv_vor;
	if (vdiff <= -25)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 0;
	if (vdiff <= -16)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 1;
	if (vdiff <= -10)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 2;
	if (vdiff <= -6)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 3;
	if (vdiff <= -3)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 4;
	if (vdiff <= -1)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 5;
	if (vdiff == 0)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 6;
	if (vdiff >= 1)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 7;
	if (vdiff >= 3)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 8;
	if (vdiff >= 6)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 9;
	if (vdiff >= 10)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 10;
	if (vdiff >= 16)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 11;
	if (vdiff >= 25)
		out[n++] = NNUE_V5_TV_VOR_DIFF + 12;

	return n;
}

static size_t extract_v5_local_with_topo(const struct gamestate *state, int perspective,
					 const struct nnue_v5_topo *topo,
					 i32 out[NNUE_V5_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = extract_ego_and_rel(state, us, them, NNUE_V3_WIN_WALL, NNUE_V3_WIN_US_BODY,
				       NNUE_V3_WIN_THEM_HEAD, NNUE_V3_WIN_THEM_BODY, NNUE_V3_WIN_FOOD,
				       NNUE_V3_ENEMY_DX, NNUE_V3_ENEMY_DY, NNUE_V3_ENEMY_DIST,
				       NNUE_V3_FOOD_DX, NNUE_V3_FOOD_DY, NNUE_V3_FOOD_DIST, out, 0);

	n = append_v3_topo_features(&topo->v4, us, them, out, n);
	n = append_v4_extra_features(&topo->v4, us, them, out, n);
	return append_v5_extra_features(topo, us, them, out, n);
}

size_t nnue_extract_v5_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V5_MAX_LOCAL_ACTIVE])
{
	struct nnue_v5_topo topo_w = compute_v5_topo(state, &state->white, &state->black, vacate, w_tail, b_tail);
	struct nnue_v5_topo tp = perspective == 0 ? topo_w : swap_v5_topo(&topo_w);

	return extract_v5_local_with_topo(state, perspective, &tp, out);
}

/* SNN6: fused single-wave time-aware uncoiling BFS + checkerboard parity + food + tail/opp-tail. */
struct nnue_v6_topo {
	i32 us_tv_reach;
	i32 them_tv_reach;
	i32 us_tv_vor;
	i32 them_tv_vor;
	i32 us_exits;
	i32 them_exits;
	i32 us_max_steps;
	i32 them_max_steps;
	i32 us_food_bfs;
	i32 them_food_bfs;
	i32 us_vor_food;
	i32 them_vor_food;
	i32 food_cnt;
	i32 us_tail_bfs;
	i32 them_tail_bfs;
	i32 us_opp_tail_bfs;
	i32 them_opp_tail_bfs;
	bool tv_separated;
};

static inline struct nnue_v6_topo swap_v6_topo(const struct nnue_v6_topo *t)
{
	return (struct nnue_v6_topo){
		.us_tv_reach = t->them_tv_reach,
		.them_tv_reach = t->us_tv_reach,
		.us_tv_vor = t->them_tv_vor,
		.them_tv_vor = t->us_tv_vor,
		.us_exits = t->them_exits,
		.them_exits = t->us_exits,
		.us_max_steps = t->them_max_steps,
		.them_max_steps = t->us_max_steps,
		.us_food_bfs = t->them_food_bfs,
		.them_food_bfs = t->us_food_bfs,
		.us_vor_food = t->them_vor_food,
		.them_vor_food = t->us_vor_food,
		.food_cnt = t->food_cnt,
		.us_tail_bfs = t->them_tail_bfs,
		.them_tail_bfs = t->us_tail_bfs,
		.us_opp_tail_bfs = t->them_opp_tail_bfs,
		.them_opp_tail_bfs = t->us_opp_tail_bfs,
		.tv_separated = t->tv_separated,
	};
}

static inline i32 parity_max_steps(struct bitboard reached, i32 reach, enum square head)
{
	if (head >= SQUARE_NB || reach <= 0)
		return 0;
	i32 n_even = __builtin_popcountll(reached.lo & BB_EVEN_LO) +
		     __builtin_popcountll(reached.hi & BB_EVEN_HI);
	i32 n_odd = reach - n_even;
	bool h_even = ((i32)head & 1) == 0;
	i32 n_same = h_even ? n_even : n_odd;
	i32 n_opp = h_even ? n_odd : n_even;

	return n_opp > n_same ? (2 * n_same + 1) : (2 * n_opp);
}

struct nnue_v7_topo {
	struct nnue_v6_topo v6;
	i32 us_best_chamber;
	i32 them_best_chamber;
	i32 us_best_chamber_par;
	i32 them_best_chamber_par;
	i32 us_vor_max_steps;
	i32 them_vor_max_steps;
	bool us_split;
	bool them_split;
	bool us_chamber_tail;
	bool them_chamber_tail;
};

static inline struct nnue_v7_topo swap_v7_topo(const struct nnue_v7_topo *t)
{
	return (struct nnue_v7_topo){
		.v6 = swap_v6_topo(&t->v6),
		.us_best_chamber = t->them_best_chamber,
		.them_best_chamber = t->us_best_chamber,
		.us_best_chamber_par = t->them_best_chamber_par,
		.them_best_chamber_par = t->us_best_chamber_par,
		.us_vor_max_steps = t->them_vor_max_steps,
		.them_vor_max_steps = t->us_vor_max_steps,
		.us_split = t->them_split,
		.them_split = t->us_split,
		.us_chamber_tail = t->them_chamber_tail,
		.them_chamber_tail = t->us_chamber_tail,
	};
}

static void compute_best_chamber(struct bitboard reached, i32 reach_cnt,
				 struct bitboard exits_bb, i32 exits_cnt,
				 enum square head, struct bitboard tail_bb,
				 i32 *out_best_reach, i32 *out_best_max_steps,
				 bool *out_split, bool *out_has_tail)
{
	if (reach_cnt <= 0 || exits_cnt <= 0) {
		*out_best_reach = 0;
		*out_best_max_steps = 0;
		*out_split = false;
		*out_has_tail = false;
		return;
	}
	if (exits_cnt == 1) {
		*out_best_reach = reach_cnt;
		*out_best_max_steps = parity_max_steps(reached, reach_cnt, head);
		*out_split = false;
		*out_has_tail = ((reached.lo & tail_bb.lo) | (reached.hi & tail_bb.hi)) != 0ULL;
		return;
	}

	struct bitboard rem_exits = exits_bb;
	i32 best_reach = 0;
	i32 best_par = 0;
	bool best_tail = false;
	bool split = false;
	bool first = true;

	while (bb_nonzero(rem_exits)) {
		struct bitboard seed = { 0, 0 };
		if (rem_exits.lo)
			seed.lo = rem_exits.lo & (~rem_exits.lo + 1ULL);
		else
			seed.hi = rem_exits.hi & (~rem_exits.hi + 1ULL);

		struct bitboard comp = seed;
		struct bitboard frontier = seed;

		while (bb_nonzero(frontier)) {
			struct bitboard ex = bb_expand(frontier);
			frontier.lo = ex.lo & reached.lo & ~comp.lo;
			frontier.hi = ex.hi & reached.hi & ~comp.hi;
			comp.lo |= frontier.lo;
			comp.hi |= frontier.hi;
			if (first &&
			    (comp.lo & exits_bb.lo) == exits_bb.lo &&
			    (comp.hi & exits_bb.hi) == exits_bb.hi) {
				*out_best_reach = reach_cnt;
				*out_best_max_steps = parity_max_steps(reached, reach_cnt, head);
				*out_split = false;
				*out_has_tail = ((reached.lo & tail_bb.lo) | (reached.hi & tail_bb.hi)) != 0ULL;
				return;
			}
		}

		if (first)
			split = true;
		first = false;

		i32 c_cnt = bb_popcount(comp);
		i32 c_par = parity_max_steps(comp, c_cnt, head);
		bool c_tail = ((comp.lo & tail_bb.lo) | (comp.hi & tail_bb.hi)) != 0ULL;
		if (c_cnt > best_reach) {
			best_reach = c_cnt;
			best_tail = c_tail;
		} else if (c_cnt == best_reach && c_tail) {
			best_tail = true;
		}
		if (c_par > best_par)
			best_par = c_par;

		rem_exits.lo &= ~comp.lo;
		rem_exits.hi &= ~comp.hi;
	}

	*out_best_reach = best_reach;
	*out_best_max_steps = best_par;
	*out_split = split;
	*out_has_tail = best_tail;
}

static struct nnue_v6_topo compute_v6_topo_core_ex(const struct gamestate *state, const struct player *us,
						   const struct player *them,
						   const struct bitboard vac_at[128],
						   u64 used_lo, u64 used_hi,
						   enum square u_tail, enum square t_tail,
						   struct nnue_v7_topo *v7_out)
{
	struct nnue_v6_topo res = { 0 };
	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	struct bitboard u_head = { 0, 0 }, t_head = { 0, 0 };
	struct bitboard u_tail_bb = { 0, 0 }, t_tail_bb = { 0, 0 };

	if (us->head < SQUARE_NB) {
		bb_set_sq(&u_head, us->head);
		occ.lo |= u_head.lo;
		occ.hi |= u_head.hi;
	}
	if (them->head < SQUARE_NB) {
		bb_set_sq(&t_head, them->head);
		occ.lo |= t_head.lo;
		occ.hi |= t_head.hi;
	}
	if (u_tail < SQUARE_NB)
		bb_set_sq(&u_tail_bb, u_tail);
	if (t_tail < SQUARE_NB)
		bb_set_sq(&t_tail_bb, t_tail);

	struct bitboard pass_s = {
		.lo = ~occ.lo,
		.hi = (~occ.hi) & BB_HI_MASK,
	};
	if (used_lo & (1ULL << 1)) {
		pass_s.lo |= vac_at[1].lo;
		pass_s.hi |= vac_at[1].hi;
	}
	pass_s.lo &= ~(u_head.lo | t_head.lo);
	pass_s.hi &= ~(u_head.hi | t_head.hi);

	struct bitboard uf = bb_expand(u_head);
	uf.lo &= pass_s.lo;
	uf.hi &= pass_s.hi;
	struct bitboard tf = bb_expand(t_head);
	tf.lo &= pass_s.lo;
	tf.hi &= pass_s.hi;
	struct bitboard u_exits_bb = uf;
	struct bitboard t_exits_bb = tf;

	res.us_exits = bb_popcount(uf);
	res.them_exits = bb_popcount(tf);
	res.food_cnt = bb_popcount(state->food);

	struct bitboard u_reached = uf;
	struct bitboard t_reached = tf;
	struct bitboard claimed = { 0, 0 };
	struct bitboard u_vor = { 0, 0 };
	struct bitboard t_vor = { 0, 0 };
	struct bitboard food = state->food;
	i32 step = 1;

	while (bb_nonzero(uf) || bb_nonzero(tf)) {
		if (res.us_food_bfs == 0 && (((uf.lo & food.lo) | (uf.hi & food.hi)) != 0ULL))
			res.us_food_bfs = step;
		if (res.them_food_bfs == 0 && (((tf.lo & food.lo) | (tf.hi & food.hi)) != 0ULL))
			res.them_food_bfs = step;
		if (res.us_tail_bfs == 0 && (((uf.lo & u_tail_bb.lo) | (uf.hi & u_tail_bb.hi)) != 0ULL))
			res.us_tail_bfs = step;
		if (res.them_tail_bfs == 0 && (((tf.lo & t_tail_bb.lo) | (tf.hi & t_tail_bb.hi)) != 0ULL))
			res.them_tail_bfs = step;
		if (res.us_opp_tail_bfs == 0 && (((uf.lo & t_tail_bb.lo) | (uf.hi & t_tail_bb.hi)) != 0ULL))
			res.us_opp_tail_bfs = step;
		if (res.them_opp_tail_bfs == 0 && (((tf.lo & u_tail_bb.lo) | (tf.hi & u_tail_bb.hi)) != 0ULL))
			res.them_opp_tail_bfs = step;

		u_vor.lo |= uf.lo & ~tf.lo & ~claimed.lo;
		u_vor.hi |= uf.hi & ~tf.hi & ~claimed.hi;
		t_vor.lo |= tf.lo & ~uf.lo & ~claimed.lo;
		t_vor.hi |= tf.hi & ~uf.hi & ~claimed.hi;
		claimed.lo |= uf.lo | tf.lo;
		claimed.hi |= uf.hi | tf.hi;

		step++;
		if (step < 128) {
			bool has_v = step < 64 ? ((used_lo & (1ULL << step)) != 0ULL)
					       : ((used_hi & (1ULL << (step - 64))) != 0ULL);
			if (has_v) {
				pass_s.lo |= vac_at[step].lo;
				pass_s.hi |= vac_at[step].hi;
			}
		}
		struct bitboard ue = bb_expand(uf);
		struct bitboard te = bb_expand(tf);
		uf.lo = ue.lo & pass_s.lo & ~u_reached.lo;
		uf.hi = ue.hi & pass_s.hi & ~u_reached.hi;
		tf.lo = te.lo & pass_s.lo & ~t_reached.lo;
		tf.hi = te.hi & pass_s.hi & ~t_reached.hi;
		u_reached.lo |= uf.lo;
		u_reached.hi |= uf.hi;
		t_reached.lo |= tf.lo;
		t_reached.hi |= tf.hi;
	}

	res.us_tv_reach = bb_popcount(u_reached);
	res.them_tv_reach = bb_popcount(t_reached);
	res.us_tv_vor = bb_popcount(u_vor);
	res.them_tv_vor = bb_popcount(t_vor);
	res.us_max_steps = parity_max_steps(u_reached, res.us_tv_reach, us->head);
	res.them_max_steps = parity_max_steps(t_reached, res.them_tv_reach, them->head);
	res.us_vor_food = bb_popcount((struct bitboard){ u_vor.lo & food.lo, u_vor.hi & food.hi });
	res.them_vor_food = bb_popcount((struct bitboard){ t_vor.lo & food.lo, t_vor.hi & food.hi });
	res.tv_separated = ((u_reached.lo & t_reached.lo) | (u_reached.hi & t_reached.hi)) == 0ULL;
	if (v7_out) {
		v7_out->v6 = res;
		v7_out->us_vor_max_steps = parity_max_steps(u_vor, res.us_tv_vor, us->head);
		v7_out->them_vor_max_steps = parity_max_steps(t_vor, res.them_tv_vor, them->head);
		compute_best_chamber(u_reached, res.us_tv_reach, u_exits_bb, res.us_exits,
				     us->head, u_tail_bb, &v7_out->us_best_chamber,
				     &v7_out->us_best_chamber_par, &v7_out->us_split,
				     &v7_out->us_chamber_tail);
		compute_best_chamber(t_reached, res.them_tv_reach, t_exits_bb, res.them_exits,
				     them->head, t_tail_bb, &v7_out->them_best_chamber,
				     &v7_out->them_best_chamber_par, &v7_out->them_split,
				     &v7_out->them_chamber_tail);
	}
	return res;
}

static inline struct nnue_v6_topo compute_v6_topo_core(const struct gamestate *state,
						       const struct player *us,
						       const struct player *them,
						       const struct bitboard vac_at[128],
						       u64 used_lo, u64 used_hi,
						       enum square u_tail, enum square t_tail)
{
	return compute_v6_topo_core_ex(state, us, them, vac_at, used_lo, used_hi, u_tail, t_tail, nullptr);
}

static struct nnue_v6_topo compute_v6_topo(const struct gamestate *state, const struct player *us,
					   const struct player *them, const u8 vacate[SQUARE_NB],
					   enum square u_tail, enum square t_tail)
{
	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	if (us->head < SQUARE_NB)
		bb_set_sq(&occ, us->head);
	if (them->head < SQUARE_NB)
		bb_set_sq(&occ, them->head);

	u64 lo = occ.lo;
	while (lo) {
		i32 sq = __builtin_ctzll(lo);
		u8 v = vacate[sq];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 1ULL << sq, 0ULL });
		lo &= lo - 1;
	}
	u64 hi = occ.hi;
	while (hi) {
		i32 b = __builtin_ctzll(hi);
		u8 v = vacate[64 + b];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 0ULL, 1ULL << b });
		hi &= hi - 1;
	}

	return compute_v6_topo_core(state, us, them, vac_at, used_lo, used_hi, u_tail, t_tail);
}

static struct nnue_v6_topo compute_v6_topo_state(const struct gamestate *state)
{
	struct bitboard u_all = state->white.body;
	struct bitboard t_all = state->black.body;
	if (state->white.head < SQUARE_NB)
		bb_set_sq(&u_all, state->white.head);
	if (state->black.head < SQUARE_NB)
		bb_set_sq(&t_all, state->black.head);

	if (((u_all.lo & t_all.lo) | (u_all.hi & t_all.hi)) != 0ULL) {
		u8 vacate[SQUARE_NB] = { 0 };
		fill_player_vacate(&state->white, vacate);
		fill_player_vacate(&state->black, vacate);
		return compute_v6_topo(state, &state->white, &state->black, vacate,
				       player_tail_sq(&state->white), player_tail_sq(&state->black));
	}

	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	vac_at_add_player_disjoint(&state->white, vac_at, &used_lo, &used_hi);
	vac_at_add_player_disjoint(&state->black, vac_at, &used_lo, &used_hi);
	return compute_v6_topo_core(state, &state->white, &state->black, vac_at, used_lo, used_hi,
				    player_tail_sq(&state->white), player_tail_sq(&state->black));
}

static inline void append_par_waste_feats(i32 waste, i32 base, i32 *out, size_t *n)
{
	if (waste >= 1)
		out[(*n)++] = base + 0;
	if (waste >= 2)
		out[(*n)++] = base + 1;
	if (waste >= 4)
		out[(*n)++] = base + 2;
	if (waste >= 8)
		out[(*n)++] = base + 3;
	if (waste >= 16)
		out[(*n)++] = base + 4;
}

static inline void append_signed_11(i32 diff, i32 base, i32 *out, size_t *n)
{
	if (diff <= -32)
		out[(*n)++] = base + 0;
	if (diff <= -16)
		out[(*n)++] = base + 1;
	if (diff <= -8)
		out[(*n)++] = base + 2;
	if (diff <= -4)
		out[(*n)++] = base + 3;
	if (diff <= -1)
		out[(*n)++] = base + 4;
	if (diff == 0)
		out[(*n)++] = base + 5;
	if (diff >= 1)
		out[(*n)++] = base + 6;
	if (diff >= 4)
		out[(*n)++] = base + 7;
	if (diff >= 8)
		out[(*n)++] = base + 8;
	if (diff >= 16)
		out[(*n)++] = base + 9;
	if (diff >= 32)
		out[(*n)++] = base + 10;
}

static inline void append_vor_13(i32 vdiff, i32 base, i32 *out, size_t *n)
{
	if (vdiff <= -25)
		out[(*n)++] = base + 0;
	if (vdiff <= -16)
		out[(*n)++] = base + 1;
	if (vdiff <= -10)
		out[(*n)++] = base + 2;
	if (vdiff <= -6)
		out[(*n)++] = base + 3;
	if (vdiff <= -3)
		out[(*n)++] = base + 4;
	if (vdiff <= -1)
		out[(*n)++] = base + 5;
	if (vdiff == 0)
		out[(*n)++] = base + 6;
	if (vdiff >= 1)
		out[(*n)++] = base + 7;
	if (vdiff >= 3)
		out[(*n)++] = base + 8;
	if (vdiff >= 6)
		out[(*n)++] = base + 9;
	if (vdiff >= 10)
		out[(*n)++] = base + 10;
	if (vdiff >= 16)
		out[(*n)++] = base + 11;
	if (vdiff >= 25)
		out[(*n)++] = base + 12;
}

static size_t append_v6_topo_features(const struct nnue_v6_topo *topo, const struct player *us,
				      const struct player *them, i32 *out, size_t n)
{
	out[n++] = NNUE_V6_US_EXITS + clamp_i32(topo->us_exits, 0, 3);
	out[n++] = NNUE_V6_THEM_EXITS + clamp_i32(topo->them_exits, 0, 3);

	if (us->head < SQUARE_NB && them->head < SQUARE_NB) {
		i32 d = abs((i32)file_of(us->head) - (i32)file_of(them->head)) +
			abs((i32)rank_of(us->head) - (i32)rank_of(them->head));
		if (d == 2) {
			if (us->length > them->length)
				out[n++] = NNUE_V6_H2H_THREAT + 0;
			else if (us->length == them->length)
				out[n++] = NNUE_V6_H2H_THREAT + 1;
			else
				out[n++] = NNUE_V6_H2H_THREAT + 2;
		}
	}

	for (i32 i = 0; i < NNUE_V3_REACH_THRESH_NB; i++) {
		if (topo->us_tv_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V6_TV_US_REACH + i;
		if (topo->them_tv_reach >= V3_REACH_THRESH[i])
			out[n++] = NNUE_V6_TV_THEM_REACH + i;
	}

	append_signed_11(topo->us_tv_reach - topo->them_tv_reach, NNUE_V6_TV_REACH_DIFF, out, &n);
	append_vor_13(topo->us_tv_vor - topo->them_tv_vor, NNUE_V6_TV_VOR_DIFF, out, &n);
	if (topo->tv_separated)
		out[n++] = NNUE_V6_TV_SEPARATED;

	append_margin_feats(topo->us_tv_reach - (i32)us->length, NNUE_V6_TV_US_MARGIN, out, &n);
	append_margin_feats(topo->them_tv_reach - (i32)them->length, NNUE_V6_TV_THEM_MARGIN, out, &n);
	append_margin_feats(topo->us_tv_vor - (i32)us->length, NNUE_V6_TV_US_VOR_MARGIN, out, &n);
	append_margin_feats(topo->them_tv_vor - (i32)them->length, NNUE_V6_TV_THEM_VOR_MARGIN, out, &n);
	append_margin_feats(topo->us_max_steps - (i32)us->length, NNUE_V6_TV_US_PAR_MARGIN, out, &n);
	append_margin_feats(topo->them_max_steps - (i32)them->length, NNUE_V6_TV_THEM_PAR_MARGIN, out, &n);
	append_par_waste_feats(topo->us_tv_reach - topo->us_max_steps, NNUE_V6_US_PAR_WASTE, out, &n);
	append_par_waste_feats(topo->them_tv_reach - topo->them_max_steps, NNUE_V6_THEM_PAR_WASTE, out, &n);

	i32 uf = topo->us_food_bfs > 0 ? topo->us_food_bfs : 999;
	i32 tf = topo->them_food_bfs > 0 ? topo->them_food_bfs : 999;
	if (uf == 999 && tf == 999)
		out[n++] = NNUE_V6_TV_FOOD_RACE + 3;
	else if (uf < tf)
		out[n++] = NNUE_V6_TV_FOOD_RACE + 0;
	else if (uf == tf)
		out[n++] = NNUE_V6_TV_FOOD_RACE + 1;
	else
		out[n++] = NNUE_V6_TV_FOOD_RACE + 2;

	append_food_bfs_feats(topo->us_food_bfs, NNUE_V6_TV_US_FOOD_BFS, out, &n);
	append_food_bfs_feats(topo->them_food_bfs, NNUE_V6_TV_THEM_FOOD_BFS, out, &n);
	out[n++] = NNUE_V6_FOOD_CNT + clamp_i32(topo->food_cnt, 0, 4);

	i32 vfdiff = topo->us_vor_food - topo->them_vor_food;
	if (vfdiff <= -2)
		out[n++] = NNUE_V6_TV_VOR_FOOD_DIFF + 0;
	else if (vfdiff == -1)
		out[n++] = NNUE_V6_TV_VOR_FOOD_DIFF + 1;
	else if (vfdiff == 0)
		out[n++] = NNUE_V6_TV_VOR_FOOD_DIFF + 2;
	else if (vfdiff == 1)
		out[n++] = NNUE_V6_TV_VOR_FOOD_DIFF + 3;
	else
		out[n++] = NNUE_V6_TV_VOR_FOOD_DIFF + 4;

	append_v5_tail_bfs_feats(topo->us_tail_bfs, NNUE_V6_US_TAIL_BFS, out, &n);
	append_v5_tail_bfs_feats(topo->them_tail_bfs, NNUE_V6_THEM_TAIL_BFS, out, &n);
	append_v5_tail_bfs_feats(topo->us_opp_tail_bfs, NNUE_V6_US_OPP_TAIL_BFS, out, &n);
	append_v5_tail_bfs_feats(topo->them_opp_tail_bfs, NNUE_V6_THEM_OPP_TAIL_BFS, out, &n);
	if (topo->us_tail_bfs > 0)
		out[n++] = NNUE_V6_TV_US_CAN_TAIL;
	if (topo->them_tail_bfs > 0)
		out[n++] = NNUE_V6_TV_THEM_CAN_TAIL;
	if (topo->us_opp_tail_bfs > 0)
		out[n++] = NNUE_V6_TV_US_CAN_OPP_TAIL;
	if (topo->them_opp_tail_bfs > 0)
		out[n++] = NNUE_V6_TV_THEM_CAN_OPP_TAIL;
	return n;
}

static size_t extract_v6_local_with_topo(const struct gamestate *state, int perspective,
					 const struct nnue_v6_topo *topo,
					 i32 out[NNUE_V6_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = extract_ego_and_rel(state, us, them, NNUE_V3_WIN_WALL, NNUE_V3_WIN_US_BODY,
				       NNUE_V3_WIN_THEM_HEAD, NNUE_V3_WIN_THEM_BODY, NNUE_V3_WIN_FOOD,
				       NNUE_V3_ENEMY_DX, NNUE_V3_ENEMY_DY, NNUE_V3_ENEMY_DIST,
				       NNUE_V3_FOOD_DX, NNUE_V3_FOOD_DY, NNUE_V3_FOOD_DIST, out, 0);

	return append_v6_topo_features(topo, us, them, out, n);
}

struct nnue_v12_vac {
	struct bitboard eq1;
	struct bitboard le4;
	struct bitboard le10;
	struct bitboard le20;
};

static inline void compute_v12_vac_from_array(const struct gamestate *state,
					      const u8 vacate[SQUARE_NB], struct nnue_v12_vac *v)
{
	*v = (struct nnue_v12_vac){ 0 };
	u64 lo = state->white.body.lo | state->black.body.lo;
	u64 hi = state->white.body.hi | state->black.body.hi;
	if (state->white.head < SQUARE_NB) {
		if (state->white.head < 64) lo |= 1ULL << state->white.head;
		else hi |= 1ULL << (state->white.head - 64);
	}
	if (state->black.head < SQUARE_NB) {
		if (state->black.head < 64) lo |= 1ULL << state->black.head;
		else hi |= 1ULL << (state->black.head - 64);
	}
	while (lo) {
		i32 sq = __builtin_ctzll(lo);
		u8 val = vacate[sq];
		u64 b = 1ULL << sq;
		if (val >= 1 && val <= 20) {
			v->le20.lo |= b;
			if (val <= 10) {
				v->le10.lo |= b;
				if (val <= 4) {
					v->le4.lo |= b;
					if (val == 1) v->eq1.lo |= b;
				}
			}
		}
		lo &= lo - 1;
	}
	while (hi) {
		i32 idx = __builtin_ctzll(hi);
		u8 val = vacate[64 + idx];
		u64 b = 1ULL << idx;
		if (val >= 1 && val <= 20) {
			v->le20.hi |= b;
			if (val <= 10) {
				v->le10.hi |= b;
				if (val <= 4) {
					v->le4.hi |= b;
					if (val == 1) v->eq1.hi |= b;
				}
			}
		}
		hi &= hi - 1;
	}
}

static inline void emit_bb_feats(u64 lo, u64 hi, i32 base, i32 *out, size_t *n)
{
	size_t idx = *n;
	while (lo) {
		out[idx++] = base + __builtin_ctzll(lo);
		lo &= lo - 1;
	}
	while (hi) {
		out[idx++] = base + 64 + __builtin_ctzll(hi);
		hi &= hi - 1;
	}
	*n = idx;
}

static inline void compute_v12_vac_from_vac_at(const struct bitboard vac_at[128], u64 used_lo,
					       struct nnue_v12_vac *v)
{
	struct bitboard eq1 = { 0, 0 }, le4 = { 0, 0 }, le10 = { 0, 0 }, le20 = { 0, 0 };
	u64 m = used_lo & 0x1EULL; /* bits 1..4 */
	if (used_lo & (1ULL << 1))
		eq1 = vac_at[1];
	while (m) {
		i32 t = __builtin_ctzll(m);
		le4.lo |= vac_at[t].lo;
		le4.hi |= vac_at[t].hi;
		m &= m - 1;
	}
	le10 = le4;
	m = used_lo & 0x7E0ULL; /* bits 5..10 */
	while (m) {
		i32 t = __builtin_ctzll(m);
		le10.lo |= vac_at[t].lo;
		le10.hi |= vac_at[t].hi;
		m &= m - 1;
	}
	le20 = le10;
	m = used_lo & 0x1FF800ULL; /* bits 11..20 */
	while (m) {
		i32 t = __builtin_ctzll(m);
		le20.lo |= vac_at[t].lo;
		le20.hi |= vac_at[t].hi;
		m &= m - 1;
	}
	v->eq1 = eq1;
	v->le4 = le4;
	v->le10 = le10;
	v->le20 = le20;
}

static struct nnue_v6_topo compute_v6_topo_and_vac_state(const struct gamestate *state,
							 struct nnue_v12_vac *vac)
{
	struct bitboard u_all = state->white.body;
	struct bitboard t_all = state->black.body;
	if (state->white.head < SQUARE_NB)
		bb_set_sq(&u_all, state->white.head);
	if (state->black.head < SQUARE_NB)
		bb_set_sq(&t_all, state->black.head);

	if (((u_all.lo & t_all.lo) | (u_all.hi & t_all.hi)) != 0ULL) {
		u8 vacate[SQUARE_NB] = { 0 };
		fill_player_vacate(&state->white, vacate);
		fill_player_vacate(&state->black, vacate);
		compute_v12_vac_from_array(state, vacate, vac);
		return compute_v6_topo(state, &state->white, &state->black, vacate,
				       player_tail_sq(&state->white), player_tail_sq(&state->black));
	}

	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	vac_at_add_player_disjoint(&state->white, vac_at, &used_lo, &used_hi);
	vac_at_add_player_disjoint(&state->black, vac_at, &used_lo, &used_hi);
	compute_v12_vac_from_vac_at(vac_at, used_lo, vac);
	return compute_v6_topo_core(state, &state->white, &state->black, vac_at, used_lo, used_hi,
				    player_tail_sq(&state->white), player_tail_sq(&state->black));
}

struct nnue_v12_rows {
	u16 wb[17], bb[17], fd[17];
	u16 v1[17], v4[17], v10[17], v20[17];
	u64 w4lo, w4hi, b4lo, b4hi;
	u64 w10lo, w10hi, b10lo, b10hi;
};

static inline void init_v12_rows(const struct gamestate *state, const struct nnue_v12_vac *vac,
				 struct nnue_v12_rows *r)
{
	bb_to_rows11_pad(state->white.body, r->wb);
	bb_to_rows11_pad(state->black.body, r->bb);
	bb_to_rows11_pad(state->food, r->fd);
	bb_to_rows11_pad(vac->eq1, r->v1);
	bb_to_rows11_pad(vac->le4, r->v4);
	bb_to_rows11_pad(vac->le10, r->v10);
	bb_to_rows11_pad(vac->le20, r->v20);
	r->w4lo = state->white.body.lo & vac->le4.lo;
	r->w4hi = state->white.body.hi & vac->le4.hi;
	r->b4lo = state->black.body.lo & vac->le4.lo;
	r->b4hi = state->black.body.hi & vac->le4.hi;
	r->w10lo = state->white.body.lo & vac->le10.lo;
	r->w10hi = state->white.body.hi & vac->le10.hi;
	r->b10lo = state->black.body.lo & vac->le10.lo;
	r->b10hi = state->black.body.hi & vac->le10.hi;
}

static size_t extract_v12_local_with_rows(const struct gamestate *state, int perspective,
					  const struct nnue_v6_topo *topo,
					  const struct nnue_v12_rows *r,
					  enum square u_tail, enum square t_tail,
					  i32 out[NNUE_V12_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = 0;

	if (us->head >= SQUARE_NB) {
		out[n++] = NNUE_V3_FOOD_DIST + 21;
		n = append_v6_topo_features(topo, us, them, out, n);
	} else {
		i32 hx = NNUE_SQ_X[us->head];
		i32 hy = NNUE_SQ_Y[us->head];
		const u16 *ru = perspective == 0 ? r->wb : r->bb;
		const u16 *rt = perspective == 0 ? r->bb : r->wb;

		emit_u64(NNUE_WIN_WALL_MASK[us->head], NNUE_V3_WIN_WALL, out, &n);
		emit_u64(pack_win7_pad(ru, hx, hy), NNUE_V3_WIN_US_BODY, out, &n);
		if (them->head < SQUARE_NB) {
			i32 tdx = NNUE_SQ_X[them->head] - hx;
			i32 tdy = NNUE_SQ_Y[them->head] - hy;
			if ((unsigned)(tdx + 3) < 7u && (unsigned)(tdy + 3) < 7u)
				out[n++] = NNUE_V3_WIN_THEM_HEAD + (tdy + 3) * NNUE_V2_WIN_SIDE + (tdx + 3);
			out[n++] = NNUE_V3_ENEMY_DX + tdx + 10;
			out[n++] = NNUE_V3_ENEMY_DY + tdy + 10;
			out[n++] = NNUE_V3_ENEMY_DIST + abs(tdx) + abs(tdy);
		}
		emit_u64(pack_win7_pad(rt, hx, hy), NNUE_V3_WIN_THEM_BODY, out, &n);
		emit_u64(pack_win7_pad(r->fd, hx, hy), NNUE_V3_WIN_FOOD, out, &n);
		emit_u64(pack_win7_pad(r->v1, hx, hy), NNUE_V12_WIN_VAC_EQ1, out, &n);
		emit_u64(pack_win7_pad(r->v4, hx, hy), NNUE_V12_WIN_VAC_LE4, out, &n);
		emit_u64(pack_win7_pad(r->v10, hx, hy), NNUE_V12_WIN_VAC_LE10, out, &n);
		emit_u64(pack_win7_pad(r->v20, hx, hy), NNUE_V12_WIN_VAC_LE20, out, &n);

		i32 best_d = 999;
		enum square best_sq = SQ_NONE;
		u64 flo = state->food.lo, fhi = state->food.hi;
		while (flo) {
			i32 sq = __builtin_ctzll(flo);
			i32 d = abs(NNUE_SQ_X[sq] - hx) + abs(NNUE_SQ_Y[sq] - hy);
			if (d < best_d) {
				best_d = d;
				best_sq = (enum square)sq;
			}
			flo &= flo - 1;
		}
		while (fhi) {
			i32 sq = 64 + __builtin_ctzll(fhi);
			i32 d = abs(NNUE_SQ_X[sq] - hx) + abs(NNUE_SQ_Y[sq] - hy);
			if (d < best_d) {
				best_d = d;
				best_sq = (enum square)sq;
			}
			fhi &= fhi - 1;
		}
		if (best_sq < SQUARE_NB) {
			out[n++] = NNUE_V3_FOOD_DX + NNUE_SQ_X[best_sq] - hx + 10;
			out[n++] = NNUE_V3_FOOD_DY + NNUE_SQ_Y[best_sq] - hy + 10;
			out[n++] = NNUE_V3_FOOD_DIST + best_d;
		} else {
			out[n++] = NNUE_V3_FOOD_DIST + 21;
		}

		n = append_v6_topo_features(topo, us, them, out, n);

		if (u_tail < SQUARE_NB) {
			i32 tx = NNUE_SQ_X[u_tail], ty = NNUE_SQ_Y[u_tail];
			out[n++] = NNUE_V12_OWN_TAIL_DX + tx - hx + 10;
			out[n++] = NNUE_V12_OWN_TAIL_DY + ty - hy + 10;
			out[n++] = NNUE_V12_OWN_TAIL_DIST + abs(tx - hx) + abs(ty - hy);
		}
		if (t_tail < SQUARE_NB) {
			i32 tx = NNUE_SQ_X[t_tail], ty = NNUE_SQ_Y[t_tail];
			out[n++] = NNUE_V12_OPP_TAIL_DX + tx - hx + 10;
			out[n++] = NNUE_V12_OPP_TAIL_DY + ty - hy + 10;
			out[n++] = NNUE_V12_OPP_TAIL_DIST + abs(tx - hx) + abs(ty - hy);
		}
	}

	if (perspective == 0) {
		emit_bb_feats(r->w4lo, r->w4hi, NNUE_V12_US_VAC_LE4, out, &n);
		emit_bb_feats(r->b4lo, r->b4hi, NNUE_V12_THEM_VAC_LE4, out, &n);
		emit_bb_feats(r->w10lo, r->w10hi, NNUE_V12_US_VAC_LE10, out, &n);
		emit_bb_feats(r->b10lo, r->b10hi, NNUE_V12_THEM_VAC_LE10, out, &n);
	} else {
		emit_bb_feats(r->b4lo, r->b4hi, NNUE_V12_US_VAC_LE4, out, &n);
		emit_bb_feats(r->w4lo, r->w4hi, NNUE_V12_THEM_VAC_LE4, out, &n);
		emit_bb_feats(r->b10lo, r->b10hi, NNUE_V12_US_VAC_LE10, out, &n);
		emit_bb_feats(r->w10lo, r->w10hi, NNUE_V12_THEM_VAC_LE10, out, &n);
	}
	return n;
}

struct nnue_v15_vac {
	struct nnue_v12_vac base;
	struct bitboard le30;
	struct bitboard le50;
};

static inline void compute_v15_vac_from_vac_at(const struct bitboard vac_at[128], u64 used_lo,
					       struct nnue_v15_vac *v)
{
	compute_v12_vac_from_vac_at(vac_at, used_lo, &v->base);
	struct bitboard le30 = v->base.le20;
	u64 m = used_lo & 0x000000007FE00000ULL; /* bits 21..30 */
	while (m) {
		i32 t = __builtin_ctzll(m);
		le30.lo |= vac_at[t].lo;
		le30.hi |= vac_at[t].hi;
		m &= m - 1;
	}
	struct bitboard le50 = le30;
	m = used_lo & 0x0007FFFF80000000ULL; /* bits 31..50 */
	while (m) {
		i32 t = __builtin_ctzll(m);
		le50.lo |= vac_at[t].lo;
		le50.hi |= vac_at[t].hi;
		m &= m - 1;
	}
	v->le30 = le30;
	v->le50 = le50;
}

static inline void compute_v15_vac_from_array(const struct gamestate *state,
					      const u8 vacate[SQUARE_NB], struct nnue_v15_vac *v)
{
	compute_v12_vac_from_array(state, vacate, &v->base);
	v->le30 = v->base.le20;
	v->le50 = v->base.le20;
	u64 lo = state->white.body.lo | state->black.body.lo;
	u64 hi = state->white.body.hi | state->black.body.hi;
	if (state->white.head < SQUARE_NB) {
		if (state->white.head < 64) lo |= 1ULL << state->white.head;
		else hi |= 1ULL << (state->white.head - 64);
	}
	if (state->black.head < SQUARE_NB) {
		if (state->black.head < 64) lo |= 1ULL << state->black.head;
		else hi |= 1ULL << (state->black.head - 64);
	}
	while (lo) {
		i32 sq = __builtin_ctzll(lo);
		u8 val = vacate[sq];
		if (val >= 21 && val <= 50) {
			u64 b = 1ULL << sq;
			v->le50.lo |= b;
			if (val <= 30) v->le30.lo |= b;
		}
		lo &= lo - 1;
	}
	while (hi) {
		i32 idx = __builtin_ctzll(hi);
		u8 val = vacate[64 + idx];
		if (val >= 21 && val <= 50) {
			u64 b = 1ULL << idx;
			v->le50.hi |= b;
			if (val <= 30) v->le30.hi |= b;
		}
		hi &= hi - 1;
	}
}

static struct nnue_v6_topo compute_v6_topo_and_vac_v15_state(const struct gamestate *state,
							     struct nnue_v15_vac *vac)
{
	struct bitboard u_all = state->white.body;
	struct bitboard t_all = state->black.body;
	if (state->white.head < SQUARE_NB)
		bb_set_sq(&u_all, state->white.head);
	if (state->black.head < SQUARE_NB)
		bb_set_sq(&t_all, state->black.head);

	if (((u_all.lo & t_all.lo) | (u_all.hi & t_all.hi)) != 0ULL) {
		u8 vacate[SQUARE_NB] = { 0 };
		fill_player_vacate(&state->white, vacate);
		fill_player_vacate(&state->black, vacate);
		compute_v15_vac_from_array(state, vacate, vac);
		return compute_v6_topo(state, &state->white, &state->black, vacate,
				       player_tail_sq(&state->white), player_tail_sq(&state->black));
	}

	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	vac_at_add_player_disjoint(&state->white, vac_at, &used_lo, &used_hi);
	vac_at_add_player_disjoint(&state->black, vac_at, &used_lo, &used_hi);
	compute_v15_vac_from_vac_at(vac_at, used_lo, vac);
	return compute_v6_topo_core(state, &state->white, &state->black, vac_at, used_lo, used_hi,
				    player_tail_sq(&state->white), player_tail_sq(&state->black));
}

struct nnue_v15_rows {
	struct nnue_v12_rows base;
	u16 deg_le1[17], deg_eq2[17];
	u16 w_vor3[17], b_vor3[17];
	u16 w_r1[17], b_r1[17];
	u16 v30[17], v50[17];
	u64 w20lo, w20hi, b20lo, b20hi;
};

static inline void init_v15_rows(const struct gamestate *state, const struct nnue_v15_vac *vac,
				 struct nnue_v15_rows *r)
{
	init_v12_rows(state, &vac->base, &r->base);
	struct bitboard wh = { 0, 0 }, bh = { 0, 0 };
	u64 occ_lo = state->white.body.lo | state->black.body.lo;
	u64 occ_hi = state->white.body.hi | state->black.body.hi;
	if (state->white.head < SQUARE_NB) { bb_set_sq(&wh, state->white.head); occ_lo |= wh.lo; occ_hi |= wh.hi; }
	if (state->black.head < SQUARE_NB) { bb_set_sq(&bh, state->black.head); occ_lo |= bh.lo; occ_hi |= bh.hi; }
	struct bitboard empty = { .lo = ~occ_lo, .hi = (~occ_hi) & BB_HI_MASK };

	/* Exact 4-neighbor empty degree masks (no wrap across A/K files). */
	u64 u_lo = (empty.lo >> 11) | (empty.hi << 53), u_hi = empty.hi >> 11;
	u64 d_lo = empty.lo << 11, d_hi = ((empty.hi << 11) | (empty.lo >> 53)) & BB_HI_MASK;
	u64 na_lo = empty.lo & BB_NOT_FILE_A_LO, na_hi = empty.hi & BB_NOT_FILE_A_HI;
	u64 nk_lo = empty.lo & BB_NOT_FILE_K_LO, nk_hi = empty.hi & BB_NOT_FILE_K_HI;
	u64 e_lo = (na_lo >> 1) | (na_hi << 63), e_hi = na_hi >> 1;
	u64 w_lo = nk_lo << 1, w_hi = ((nk_hi << 1) | (nk_lo >> 63)) & BB_HI_MASK;

	u64 c1_lo = u_lo | d_lo, x1_lo = u_lo & d_lo, c2_lo = e_lo | w_lo, x2_lo = e_lo & w_lo;
	u64 ge2_lo = x1_lo | x2_lo | (c1_lo & c2_lo), ge3_lo = (x1_lo & c2_lo) | (x2_lo & c1_lo);
	u64 c1_hi = u_hi | d_hi, x1_hi = u_hi & d_hi, c2_hi = e_hi | w_hi, x2_hi = e_hi & w_hi;
	u64 ge2_hi = x1_hi | x2_hi | (c1_hi & c2_hi), ge3_hi = (x1_hi & c2_hi) | (x2_hi & c1_hi);
	bb_to_rows11_pad((struct bitboard){ empty.lo & ~ge2_lo, empty.hi & ~ge2_hi }, r->deg_le1);
	bb_to_rows11_pad((struct bitboard){ empty.lo & ge2_lo & ~ge3_lo, empty.hi & ge2_hi & ~ge3_hi }, r->deg_eq2);

	/* 3-step simultaneous empty-board BFS Voronoi (ties excluded, expanded normally). */
	struct bitboard we = bb_expand(wh), be = bb_expand(bh);
	struct bitboard wf = { we.lo & empty.lo, we.hi & empty.hi };
	struct bitboard bf = { be.lo & empty.lo, be.hi & empty.hi };
	bb_to_rows11_pad(wf, r->w_r1);
	bb_to_rows11_pad(bf, r->b_r1);
	struct bitboard wv = { wf.lo & ~bf.lo, wf.hi & ~bf.hi };
	struct bitboard bv = { bf.lo & ~wf.lo, bf.hi & ~wf.hi };
	struct bitboard cl = { wf.lo | bf.lo, wf.hi | bf.hi };
	for (int st = 1; st < 3; st++) {
		we = bb_expand(wf);
		be = bb_expand(bf);
		wf = (struct bitboard){ we.lo & empty.lo & ~cl.lo, we.hi & empty.hi & ~cl.hi };
		bf = (struct bitboard){ be.lo & empty.lo & ~cl.lo, be.hi & empty.hi & ~cl.hi };
		wv.lo |= wf.lo & ~bf.lo; wv.hi |= wf.hi & ~bf.hi;
		bv.lo |= bf.lo & ~wf.lo; bv.hi |= bf.hi & ~wf.hi;
		cl.lo |= wf.lo | bf.lo;  cl.hi |= wf.hi | bf.hi;
	}
	bb_to_rows11_pad(wv, r->w_vor3);
	bb_to_rows11_pad(bv, r->b_vor3);
	bb_to_rows11_pad(vac->le30, r->v30);
	bb_to_rows11_pad(vac->le50, r->v50);
	r->w20lo = state->white.body.lo & vac->base.le20.lo;
	r->w20hi = state->white.body.hi & vac->base.le20.hi;
	r->b20lo = state->black.body.lo & vac->base.le20.lo;
	r->b20hi = state->black.body.hi & vac->base.le20.hi;
}

static size_t extract_v15_local_with_rows(const struct gamestate *state, int perspective,
					  const struct nnue_v6_topo *topo,
					  const struct nnue_v15_rows *r,
					  enum square u_tail, enum square t_tail,
					  i32 out[NNUE_V15_MAX_LOCAL_ACTIVE])
{
	size_t n = extract_v12_local_with_rows(state, perspective, topo, &r->base, u_tail, t_tail, out);
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;

	if (us->head < SQUARE_NB) {
		i32 hx = NNUE_SQ_X[us->head];
		i32 hy = NNUE_SQ_Y[us->head];
		emit_u64(pack_win7_pad(r->deg_le1, hx, hy), NNUE_V15_WIN_DEG_LE1, out, &n);
		emit_u64(pack_win7_pad(r->deg_eq2, hx, hy), NNUE_V15_WIN_DEG_EQ2, out, &n);
		if (them->head < SQUARE_NB && them->length >= us->length) {
			const u16 *tr1 = perspective == 0 ? r->b_r1 : r->w_r1;
			emit_u64(pack_win7_pad(tr1, hx, hy), NNUE_V15_WIN_OPP_LETHAL_1, out, &n);
		}
		emit_u64(pack_win7_pad(perspective == 0 ? r->w_vor3 : r->b_vor3, hx, hy),
			 NNUE_V15_WIN_US_VOR3, out, &n);
		emit_u64(pack_win7_pad(perspective == 0 ? r->b_vor3 : r->w_vor3, hx, hy),
			 NNUE_V15_WIN_THEM_VOR3, out, &n);
		emit_u64(pack_win7_pad(r->v30, hx, hy), NNUE_V15_WIN_VAC_LE30, out, &n);
		emit_u64(pack_win7_pad(r->v50, hx, hy), NNUE_V15_WIN_VAC_LE50, out, &n);
	}
	if (perspective == 0) {
		emit_bb_feats(r->w20lo, r->w20hi, NNUE_V15_US_VAC_LE20, out, &n);
		emit_bb_feats(r->b20lo, r->b20hi, NNUE_V15_THEM_VAC_LE20, out, &n);
	} else {
		emit_bb_feats(r->b20lo, r->b20hi, NNUE_V15_US_VAC_LE20, out, &n);
		emit_bb_feats(r->w20lo, r->w20hi, NNUE_V15_THEM_VAC_LE20, out, &n);
	}
	return n;
}

static struct nnue_v7_topo compute_v7_topo(const struct gamestate *state, const struct player *us,
					   const struct player *them, const u8 vacate[SQUARE_NB],
					   enum square u_tail, enum square t_tail)
{
	struct nnue_v7_topo out = { 0 };
	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	struct bitboard occ = {
		.lo = us->body.lo | them->body.lo,
		.hi = us->body.hi | them->body.hi,
	};
	if (us->head < SQUARE_NB)
		bb_set_sq(&occ, us->head);
	if (them->head < SQUARE_NB)
		bb_set_sq(&occ, them->head);

	u64 lo = occ.lo;
	while (lo) {
		i32 sq = __builtin_ctzll(lo);
		u8 v = vacate[sq];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 1ULL << sq, 0ULL });
		lo &= lo - 1;
	}
	u64 hi = occ.hi;
	while (hi) {
		i32 b = __builtin_ctzll(hi);
		u8 v = vacate[64 + b];
		if (v >= 1 && v < 128)
			vac_at_set(vac_at, &used_lo, &used_hi, v, (struct bitboard){ 0ULL, 1ULL << b });
		hi &= hi - 1;
	}

	(void)compute_v6_topo_core_ex(state, us, them, vac_at, used_lo, used_hi, u_tail, t_tail, &out);
	return out;
}

static struct nnue_v7_topo compute_v7_topo_state(const struct gamestate *state)
{
	struct nnue_v7_topo out = { 0 };
	struct bitboard u_all = state->white.body;
	struct bitboard t_all = state->black.body;
	if (state->white.head < SQUARE_NB)
		bb_set_sq(&u_all, state->white.head);
	if (state->black.head < SQUARE_NB)
		bb_set_sq(&t_all, state->black.head);

	if (((u_all.lo & t_all.lo) | (u_all.hi & t_all.hi)) != 0ULL) {
		u8 vacate[SQUARE_NB] = { 0 };
		fill_player_vacate(&state->white, vacate);
		fill_player_vacate(&state->black, vacate);
		return compute_v7_topo(state, &state->white, &state->black, vacate,
				       player_tail_sq(&state->white), player_tail_sq(&state->black));
	}

	struct bitboard vac_at[128];
	u64 used_lo = 0, used_hi = 0;
	vac_at_add_player_disjoint(&state->white, vac_at, &used_lo, &used_hi);
	vac_at_add_player_disjoint(&state->black, vac_at, &used_lo, &used_hi);
	(void)compute_v6_topo_core_ex(state, &state->white, &state->black, vac_at, used_lo, used_hi,
				      player_tail_sq(&state->white), player_tail_sq(&state->black), &out);
	return out;
}

static inline void append_v7_starve(i32 hp, i32 food_bfs, i32 base, i32 *out, size_t *n)
{
	i32 h = clamp_i32(hp, 0, MAX_HEALTH);
	if (food_bfs <= 0) {
		out[(*n)++] = base + 0;
		out[(*n)++] = base + 1;
	} else {
		i32 gap = h - food_bfs;
		if (gap < 0)
			out[(*n)++] = base + 1;
		if (gap <= 2)
			out[(*n)++] = base + 2;
		if (gap <= 5)
			out[(*n)++] = base + 3;
	}
}

static size_t extract_v7_local_with_topo(const struct gamestate *state, int perspective,
					 const struct nnue_v7_topo *topo,
					 i32 out[NNUE_V7_MAX_LOCAL_ACTIVE])
{
	const struct player *us = perspective == 0 ? &state->white : &state->black;
	const struct player *them = perspective == 0 ? &state->black : &state->white;
	size_t n = extract_ego_and_rel(state, us, them, NNUE_V3_WIN_WALL, NNUE_V3_WIN_US_BODY,
				       NNUE_V3_WIN_THEM_HEAD, NNUE_V3_WIN_THEM_BODY, NNUE_V3_WIN_FOOD,
				       NNUE_V3_ENEMY_DX, NNUE_V3_ENEMY_DY, NNUE_V3_ENEMY_DIST,
				       NNUE_V3_FOOD_DX, NNUE_V3_FOOD_DY, NNUE_V3_FOOD_DIST, out, 0);

	n = append_v6_topo_features(&topo->v6, us, them, out, n);
	if (topo->us_split)
		out[n++] = NNUE_V7_US_SPLIT;
	if (topo->them_split)
		out[n++] = NNUE_V7_THEM_SPLIT;
	append_margin_feats(topo->us_best_chamber - (i32)us->length, NNUE_V7_US_CHAMBER_MARGIN, out, &n);
	append_margin_feats(topo->them_best_chamber - (i32)them->length, NNUE_V7_THEM_CHAMBER_MARGIN, out, &n);
	append_margin_feats(topo->us_best_chamber_par - (i32)us->length, NNUE_V7_US_CHAMBER_PAR_MARGIN, out, &n);
	append_margin_feats(topo->them_best_chamber_par - (i32)them->length, NNUE_V7_THEM_CHAMBER_PAR_MARGIN, out, &n);
	append_signed_11(topo->us_best_chamber - topo->them_best_chamber, NNUE_V7_CHAMBER_DIFF, out, &n);
	append_margin_feats(topo->us_vor_max_steps - (i32)us->length, NNUE_V7_US_VOR_PAR_MARGIN, out, &n);
	append_margin_feats(topo->them_vor_max_steps - (i32)them->length, NNUE_V7_THEM_VOR_PAR_MARGIN, out, &n);
	append_v7_starve(us->health, topo->v6.us_food_bfs, NNUE_V7_US_STARVE, out, &n);
	append_v7_starve(them->health, topo->v6.them_food_bfs, NNUE_V7_THEM_STARVE, out, &n);
	if (topo->us_chamber_tail)
		out[n++] = NNUE_V7_US_CHAMBER_TAIL;
	if (topo->them_chamber_tail)
		out[n++] = NNUE_V7_THEM_CHAMBER_TAIL;
	return n;
}

size_t nnue_extract_v7_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V7_MAX_LOCAL_ACTIVE],
				      i32 *out_bucket)
{
	struct nnue_v7_topo topo_w = compute_v7_topo(state, &state->white, &state->black, vacate, w_tail, b_tail);
	struct nnue_v7_topo tp = perspective == 0 ? topo_w : swap_v7_topo(&topo_w);

	if (out_bucket)
		*out_bucket = nnue_v7_bucket(state, topo_w.v6.tv_separated);
	return extract_v7_local_with_topo(state, perspective, &tp, out);
}

size_t nnue_extract_v6_local_features(const struct gamestate *state, int perspective,
				      const u8 vacate[SQUARE_NB], enum square w_tail,
				      enum square b_tail, i32 out[NNUE_V6_MAX_LOCAL_ACTIVE],
				      bool *out_tv_sep)
{
	struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black, vacate, w_tail, b_tail);
	struct nnue_v6_topo tp = perspective == 0 ? topo_w : swap_v6_topo(&topo_w);

	if (out_tv_sep)
		*out_tv_sep = topo_w.tv_separated;
	return extract_v6_local_with_topo(state, perspective, &tp, out);
}

static inline void apply_ft_deltas_256_raw(const i16 (*ft_w)[NNUE_FT_SIZE], i16 dst[NNUE_FT_SIZE],
					   const i16 src[NNUE_FT_SIZE],
					   const i32 *rem, size_t n_rem,
					   const i32 *add, size_t n_add)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
	__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
	__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
	__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
	__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
	__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
	__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
	__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));

	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
	}

	_mm512_storeu_si512((__m512i *)(dst + 0), r0);
	_mm512_storeu_si512((__m512i *)(dst + 32), r1);
	_mm512_storeu_si512((__m512i *)(dst + 64), r2);
	_mm512_storeu_si512((__m512i *)(dst + 96), r3);
	_mm512_storeu_si512((__m512i *)(dst + 128), r4);
	_mm512_storeu_si512((__m512i *)(dst + 160), r5);
	_mm512_storeu_si512((__m512i *)(dst + 192), r6);
	_mm512_storeu_si512((__m512i *)(dst + 224), r7);
#elif defined(__AVX2__)
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_loadu_si256((const __m256i *)(col + i))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_loadu_si256((const __m256i *)(col + i))));
	}
#else
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] - col[i]);
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] + col[i]);
	}
#endif
}

static inline void apply_ft_deltas_384_raw(const i16 (*ft_w)[NNUE_V4_FT_SIZE], i16 dst[NNUE_V4_FT_SIZE],
					   const i16 src[NNUE_V4_FT_SIZE],
					   const i32 *rem, size_t n_rem,
					   const i32 *add, size_t n_add)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
	__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
	__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
	__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
	__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
	__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
	__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
	__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
	__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
	__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
	__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
	__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));

	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
		r8 = _mm512_sub_epi16(r8, _mm512_loadu_si512((const __m512i *)(col + 256)));
		r9 = _mm512_sub_epi16(r9, _mm512_loadu_si512((const __m512i *)(col + 288)));
		r10 = _mm512_sub_epi16(r10, _mm512_loadu_si512((const __m512i *)(col + 320)));
		r11 = _mm512_sub_epi16(r11, _mm512_loadu_si512((const __m512i *)(col + 352)));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
		r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
		r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
		r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
		r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
		r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
		r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
		r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
		r8 = _mm512_add_epi16(r8, _mm512_loadu_si512((const __m512i *)(col + 256)));
		r9 = _mm512_add_epi16(r9, _mm512_loadu_si512((const __m512i *)(col + 288)));
		r10 = _mm512_add_epi16(r10, _mm512_loadu_si512((const __m512i *)(col + 320)));
		r11 = _mm512_add_epi16(r11, _mm512_loadu_si512((const __m512i *)(col + 352)));
	}

	_mm512_storeu_si512((__m512i *)(dst + 0), r0);
	_mm512_storeu_si512((__m512i *)(dst + 32), r1);
	_mm512_storeu_si512((__m512i *)(dst + 64), r2);
	_mm512_storeu_si512((__m512i *)(dst + 96), r3);
	_mm512_storeu_si512((__m512i *)(dst + 128), r4);
	_mm512_storeu_si512((__m512i *)(dst + 160), r5);
	_mm512_storeu_si512((__m512i *)(dst + 192), r6);
	_mm512_storeu_si512((__m512i *)(dst + 224), r7);
	_mm512_storeu_si512((__m512i *)(dst + 256), r8);
	_mm512_storeu_si512((__m512i *)(dst + 288), r9);
	_mm512_storeu_si512((__m512i *)(dst + 320), r10);
	_mm512_storeu_si512((__m512i *)(dst + 352), r11);
#elif defined(__AVX2__)
	if (dst != src)
		memcpy(dst, src, NNUE_V4_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_loadu_si256((const __m256i *)(col + i))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_loadu_si256((const __m256i *)(col + i))));
	}
#else
	if (dst != src)
		memcpy(dst, src, NNUE_V4_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i16 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] - col[i]);
	}
	for (size_t k = 0; k < n_add; k++) {
		const i16 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] + col[i]);
	}
#endif
}

static inline void apply_ft_deltas_256_i8_raw(const i8 (*ft_w)[NNUE_FT_SIZE], i16 dst[NNUE_FT_SIZE],
					      const i16 src[NNUE_FT_SIZE],
					      const i32 *rem, size_t n_rem,
					      const i32 *add, size_t n_add)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
	__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
	__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
	__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
	__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
	__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
	__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
	__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));

	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		r0 = _mm512_sub_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
		r1 = _mm512_sub_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
		r2 = _mm512_sub_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
		r3 = _mm512_sub_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
		r4 = _mm512_sub_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
		r5 = _mm512_sub_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
		r6 = _mm512_sub_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
		r7 = _mm512_sub_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
		r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
		r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
		r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
		r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
		r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
		r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
		r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
	}

	_mm512_storeu_si512((__m512i *)(dst + 0), r0);
	_mm512_storeu_si512((__m512i *)(dst + 32), r1);
	_mm512_storeu_si512((__m512i *)(dst + 64), r2);
	_mm512_storeu_si512((__m512i *)(dst + 96), r3);
	_mm512_storeu_si512((__m512i *)(dst + 128), r4);
	_mm512_storeu_si512((__m512i *)(dst + 160), r5);
	_mm512_storeu_si512((__m512i *)(dst + 192), r6);
	_mm512_storeu_si512((__m512i *)(dst + 224), r7);
#elif defined(__AVX2__)
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(col + i)))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(col + i)))));
	}
#else
	if (dst != src)
		memcpy(dst, src, NNUE_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] - (i16)col[i]);
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] + (i16)col[i]);
	}
#endif
}

static inline void apply_ft_deltas_384_i8_raw(const i8 (*ft_w)[NNUE_V4_FT_SIZE], i16 dst[NNUE_V4_FT_SIZE],
					      const i16 src[NNUE_V4_FT_SIZE],
					      const i32 *rem, size_t n_rem,
					      const i32 *add, size_t n_add)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
	__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
	__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
	__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
	__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
	__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
	__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
	__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
	__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
	__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
	__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
	__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
	__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));

	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		r0 = _mm512_sub_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
		r1 = _mm512_sub_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
		r2 = _mm512_sub_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
		r3 = _mm512_sub_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
		r4 = _mm512_sub_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
		r5 = _mm512_sub_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
		r6 = _mm512_sub_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
		r7 = _mm512_sub_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		r8 = _mm512_sub_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
		r9 = _mm512_sub_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
		r10 = _mm512_sub_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
		r11 = _mm512_sub_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
		r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
		r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
		r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
		r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
		r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
		r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
		r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		r8 = _mm512_add_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
		r9 = _mm512_add_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
		r10 = _mm512_add_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
		r11 = _mm512_add_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
	}

	_mm512_storeu_si512((__m512i *)(dst + 0), r0);
	_mm512_storeu_si512((__m512i *)(dst + 32), r1);
	_mm512_storeu_si512((__m512i *)(dst + 64), r2);
	_mm512_storeu_si512((__m512i *)(dst + 96), r3);
	_mm512_storeu_si512((__m512i *)(dst + 128), r4);
	_mm512_storeu_si512((__m512i *)(dst + 160), r5);
	_mm512_storeu_si512((__m512i *)(dst + 192), r6);
	_mm512_storeu_si512((__m512i *)(dst + 224), r7);
	_mm512_storeu_si512((__m512i *)(dst + 256), r8);
	_mm512_storeu_si512((__m512i *)(dst + 288), r9);
	_mm512_storeu_si512((__m512i *)(dst + 320), r10);
	_mm512_storeu_si512((__m512i *)(dst + 352), r11);
#elif defined(__AVX2__)
	if (dst != src)
		memcpy(dst, src, NNUE_V4_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(col + i)))));
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i += 16)
			_mm256_storeu_si256((__m256i *)(dst + i),
					    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)(dst + i)),
							     _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(col + i)))));
	}
#else
	if (dst != src)
		memcpy(dst, src, NNUE_V4_FT_SIZE * sizeof(i16));
	for (size_t k = 0; k < n_rem; k++) {
		const i8 *col = ft_w[rem[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] - (i16)col[i]);
	}
	for (size_t k = 0; k < n_add; k++) {
		const i8 *col = ft_w[add[k]];
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++)
			dst[i] = (i16)(dst[i] + (i16)col[i]);
	}
#endif
}

static inline void apply_psqt_deltas_raw(const i32 (*psqt_w)[NNUE_NUM_BUCKETS],
					 i32 dst[NNUE_NUM_BUCKETS],
					 const i32 src[NNUE_NUM_BUCKETS],
					 const i32 *rem, size_t n_rem,
					 const i32 *add, size_t n_add)
{
	i32 tmp[NNUE_NUM_BUCKETS];

	if (src) {
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++)
			tmp[b] = src[b];
	} else {
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++)
			tmp[b] = 0;
	}
	for (size_t k = 0; k < n_rem; k++) {
		const i32 *p = psqt_w[rem[k]];
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++)
			tmp[b] -= p[b];
	}
	for (size_t k = 0; k < n_add; k++) {
		const i32 *p = psqt_w[add[k]];
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++)
			tmp[b] += p[b];
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++)
		dst[b] = tmp[b];
}

static inline void apply_psqt_deltas_16_raw(const i32 (*psqt_w)[NNUE_V6_NUM_BUCKETS],
					    i32 dst[NNUE_V6_NUM_BUCKETS],
					    const i32 src[NNUE_V6_NUM_BUCKETS],
					    const i32 *rem, size_t n_rem,
					    const i32 *add, size_t n_add)
{
	i32 tmp[NNUE_V6_NUM_BUCKETS];

	if (src) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			tmp[b] = src[b];
	} else {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			tmp[b] = 0;
	}
	for (size_t k = 0; k < n_rem; k++) {
		const i32 *p = psqt_w[rem[k]];
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			tmp[b] -= p[b];
	}
	for (size_t k = 0; k < n_add; k++) {
		const i32 *p = psqt_w[add[k]];
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			tmp[b] += p[b];
	}
	for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
		dst[b] = tmp[b];
}

static inline void apply_psqt_deltas_10_raw(const i32 (*psqt_w)[NNUE_V7_NUM_BUCKETS],
					    i32 dst[NNUE_V6_NUM_BUCKETS],
					    const i32 src[NNUE_V6_NUM_BUCKETS],
					    const i32 *rem, size_t n_rem,
					    const i32 *add, size_t n_add)
{
	i32 tmp[NNUE_V7_NUM_BUCKETS];

	if (src) {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			tmp[b] = src[b];
	} else {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			tmp[b] = 0;
	}
	for (size_t k = 0; k < n_rem; k++) {
		const i32 *p = psqt_w[rem[k]];
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			tmp[b] -= p[b];
	}
	for (size_t k = 0; k < n_add; k++) {
		const i32 *p = psqt_w[add[k]];
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			tmp[b] += p[b];
	}
	for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
		dst[b] = tmp[b];
}

static inline void apply_psqt_deltas_22_raw(const i32 (*psqt_w)[NNUE_V10_NUM_BUCKETS],
					    i32 dst[NNUE_V10_NUM_BUCKETS],
					    const i32 src[NNUE_V10_NUM_BUCKETS],
					    const i32 *rem, size_t n_rem,
					    const i32 *add, size_t n_add)
{
	i32 tmp[NNUE_V10_NUM_BUCKETS];

	if (src) {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			tmp[b] = src[b];
	} else {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			tmp[b] = 0;
	}
	for (size_t k = 0; k < n_rem; k++) {
		const i32 *p = psqt_w[rem[k]];
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			tmp[b] -= p[b];
	}
	for (size_t k = 0; k < n_add; k++) {
		const i32 *p = psqt_w[add[k]];
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			tmp[b] += p[b];
	}
	for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
		dst[b] = tmp[b];
}

static void nnue_refresh_v12_with_tails(const struct nnue_net *net, struct nnue_accumulator *acc,
					const struct gamestate *state, enum square w_tail,
					enum square b_tail)
{
	i32 feats[NNUE_MAX_ACTIVE];

	for (int p = 0; p < 2; p++) {
		size_t count = nnue_extract_v3_global_features(state, p, feats);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		if (u_tail < SQUARE_NB)
			feats[count++] = NNUE_V12_US_TAIL + (i32)u_tail;
		if (t_tail < SQUARE_NB)
			feats[count++] = NNUE_V12_THEM_TAIL + (i32)t_tail;
		if (net->arch == NNUE_ARCH_V15S) {
			apply_ft_deltas_256_i8_raw(net->v15s.ft_weight, acc->v[p], net->v15s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_22_raw(net->v15s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		} else if (net->arch == NNUE_ARCH_V14S) {
			apply_ft_deltas_256_i8_raw(net->v14s.ft_weight, acc->v[p], net->v14s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_22_raw(net->v14s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		} else if (net->arch == NNUE_ARCH_V13S) {
			apply_ft_deltas_256_i8_raw(net->v13s.ft_weight, acc->v[p], net->v13s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v13s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		} else {
			apply_ft_deltas_256_i8_raw(net->v12s.ft_weight, acc->v[p], net->v12s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v12s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
	}
}

void nnue_refresh(const struct nnue_net *net, struct nnue_accumulator *acc, const struct gamestate *state)
{
	i32 feats[NNUE_MAX_ACTIVE];

	if (net->arch == NNUE_ARCH_V12S || net->arch == NNUE_ARCH_V13S ||
	    net->arch == NNUE_ARCH_V14S || net->arch == NNUE_ARCH_V15S) {
		nnue_refresh_v12_with_tails(net, acc, state, player_tail_sq(&state->white),
					    player_tail_sq(&state->black));
		return;
	}
	if (net->arch == NNUE_ARCH_V11S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_256_i8_raw(net->v11s.ft_weight, acc->v[p], net->v11s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v11s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V10) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_384_i8_raw(net->v10.ft_weight, acc->v4[p], net->v10.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_22_raw(net->v10.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V10S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_256_i8_raw(net->v10s.ft_weight, acc->v[p], net->v10s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_22_raw(net->v10s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V9) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_384_i8_raw(net->v9.ft_weight, acc->v4[p], net->v9.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v9.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V9S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_256_i8_raw(net->v9s.ft_weight, acc->v[p], net->v9s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v9s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V8) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_384_i8_raw(net->v8.ft_weight, acc->v4[p], net->v8.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_10_raw(net->v8.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V8S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_256_i8_raw(net->v8s.ft_weight, acc->v[p], net->v8s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_10_raw(net->v8s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V7) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			if (net->ft_i8_ready)
				apply_ft_deltas_384_i8_raw(net->ft_i8.v7, acc->v4[p], net->v7.ft_bias, nullptr, 0, feats, count);
			else
				apply_ft_deltas_384_raw(net->v7.ft_weight, acc->v4[p], net->v7.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_10_raw(net->v7.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V7S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			if (net->ft_i8_ready)
				apply_ft_deltas_256_i8_raw(net->ft_i8.v7s, acc->v[p], net->v7s.ft_bias, nullptr, 0, feats, count);
			else
				apply_ft_deltas_256_raw(net->v7s.ft_weight, acc->v[p], net->v7s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_10_raw(net->v7s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V6) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			if (net->ft_i8_ready)
				apply_ft_deltas_384_i8_raw(net->ft_i8.v6, acc->v4[p], net->v6.ft_bias, nullptr, 0, feats, count);
			else
				apply_ft_deltas_384_raw(net->v6.ft_weight, acc->v4[p], net->v6.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v6.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V6S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			if (net->ft_i8_ready)
				apply_ft_deltas_256_i8_raw(net->ft_i8.v6s, acc->v[p], net->v6s.ft_bias, nullptr, 0, feats, count);
			else
				apply_ft_deltas_256_raw(net->v6s.ft_weight, acc->v[p], net->v6s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_16_raw(net->v6s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}

	if (net->arch == NNUE_ARCH_V4) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_384_raw(net->v4.ft_weight, acc->v4[p], net->v4.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_raw(net->v4.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V5) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_384_raw(net->v5.ft_weight, acc->v4[p], net->v5.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_raw(net->v5.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}
	if (net->arch == NNUE_ARCH_V5S) {
		for (int p = 0; p < 2; p++) {
			size_t count = nnue_extract_v3_global_features(state, p, feats);
			apply_ft_deltas_256_raw(net->v5s.ft_weight, acc->v[p], net->v5s.ft_bias, nullptr, 0, feats, count);
			apply_psqt_deltas_raw(net->v5s.psqt_weight, acc->psqt[p], nullptr, nullptr, 0, feats, count);
		}
		return;
	}

	const i16 *bias = net_ft_bias(net);
	for (int p = 0; p < 2; p++) {
		size_t count = net->arch == NNUE_ARCH_V3
				       ? nnue_extract_v3_global_features(state, p, feats)
				       : nnue_extract_features(state, p, feats);

		apply_ft_deltas(net, acc->v[p], bias, nullptr, 0, feats, count);
	}
}

void nnue_update(const struct nnue_net *net, struct nnue_accumulator *dst,
		 const struct nnue_accumulator *src, const struct gamestate *prev,
		 const struct gamestate *curr)
{
	bool v3_global = net->arch == NNUE_ARCH_V3 || net->arch == NNUE_ARCH_V4 ||
			 net->arch == NNUE_ARCH_V5 || net->arch == NNUE_ARCH_V5S ||
			 net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S ||
			 net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S ||
			 net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S ||
			 net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S ||
			 net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S ||
			 net->arch == NNUE_ARCH_V11S || net->arch == NNUE_ARCH_V12S ||
			 net->arch == NNUE_ARCH_V13S || net->arch == NNUE_ARCH_V14S ||
			 net->arch == NNUE_ARCH_V15S;

	for (int p = 0; p < 2; p++) {
		const struct player *pu = p == 0 ? &prev->white : &prev->black;
		const struct player *pt = p == 0 ? &prev->black : &prev->white;
		const struct player *cu = p == 0 ? &curr->white : &curr->black;
		const struct player *ct = p == 0 ? &curr->black : &curr->white;
		i32 rem[NNUE_MAX_ACTIVE];
		i32 add[NNUE_MAX_ACTIVE];
		size_t n_rem = 0, n_add = 0;

		collect_scalar_diff(pu->head < SQUARE_NB ? NNUE_PLANE_US_HEAD + (i32)pu->head : -1,
				    cu->head < SQUARE_NB ? NNUE_PLANE_US_HEAD + (i32)cu->head : -1,
				    rem, &n_rem, add, &n_add);
		collect_bb_diff(&pu->body, &cu->body, NNUE_PLANE_US_BODY, rem, &n_rem, add, &n_add);

		collect_scalar_diff(pt->head < SQUARE_NB ? NNUE_PLANE_THEM_HEAD + (i32)pt->head : -1,
				    ct->head < SQUARE_NB ? NNUE_PLANE_THEM_HEAD + (i32)ct->head : -1,
				    rem, &n_rem, add, &n_add);
		collect_bb_diff(&pt->body, &ct->body, NNUE_PLANE_THEM_BODY, rem, &n_rem, add, &n_add);

		collect_bb_diff(&prev->food, &curr->food, NNUE_PLANE_FOOD, rem, &n_rem, add, &n_add);

		if (v3_global) {
			diff_v3_health(pu->health, cu->health, NNUE_V3_FEAT_US_HEALTH, rem, &n_rem, add, &n_add);
			diff_v3_health(pt->health, ct->health, NNUE_V3_FEAT_THEM_HEALTH, rem, &n_rem, add, &n_add);
			diff_v3_len(pu->length, cu->length, NNUE_V3_FEAT_US_LEN, rem, &n_rem, add, &n_add);
			diff_v3_len(pt->length, ct->length, NNUE_V3_FEAT_THEM_LEN, rem, &n_rem, add, &n_add);
			diff_v3_len_diff((i32)pu->length - (i32)pt->length, (i32)cu->length - (i32)ct->length,
					 NNUE_V3_FEAT_LEN_DIFF, rem, &n_rem, add, &n_add);
			collect_scalar_diff(tail_vacates(pu) ? -1 : NNUE_V3_FEAT_US_TAIL_STUCK,
					    tail_vacates(cu) ? -1 : NNUE_V3_FEAT_US_TAIL_STUCK,
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(tail_vacates(pt) ? -1 : NNUE_V3_FEAT_THEM_TAIL_STUCK,
					    tail_vacates(ct) ? -1 : NNUE_V3_FEAT_THEM_TAIL_STUCK,
					    rem, &n_rem, add, &n_add);
		} else {
			collect_scalar_diff(NNUE_FEAT_US_HEALTH + health_idx(pu->health),
					    NNUE_FEAT_US_HEALTH + health_idx(cu->health),
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(NNUE_FEAT_THEM_HEALTH + health_idx(pt->health),
					    NNUE_FEAT_THEM_HEALTH + health_idx(ct->health),
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(NNUE_FEAT_US_LEN + len_idx(pu->length),
					    NNUE_FEAT_US_LEN + len_idx(cu->length),
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(NNUE_FEAT_THEM_LEN + len_idx(pt->length),
					    NNUE_FEAT_THEM_LEN + len_idx(ct->length),
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(NNUE_FEAT_LEN_CMP + len_cmp_idx(pu->length, pt->length),
					    NNUE_FEAT_LEN_CMP + len_cmp_idx(cu->length, ct->length),
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(tail_vacates(pu) ? -1 : NNUE_FEAT_US_TAIL_STUCK,
					    tail_vacates(cu) ? -1 : NNUE_FEAT_US_TAIL_STUCK,
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(tail_vacates(pt) ? -1 : NNUE_FEAT_THEM_TAIL_STUCK,
					    tail_vacates(ct) ? -1 : NNUE_FEAT_THEM_TAIL_STUCK,
					    rem, &n_rem, add, &n_add);
		}

		if (net->arch == NNUE_ARCH_V12S || net->arch == NNUE_ARCH_V13S ||
		    net->arch == NNUE_ARCH_V14S || net->arch == NNUE_ARCH_V15S) {
			enum square put = player_tail_sq(pu), cut = player_tail_sq(cu);
			enum square ptt = player_tail_sq(pt), ctt = player_tail_sq(ct);
			collect_scalar_diff(put < SQUARE_NB ? NNUE_V12_US_TAIL + (i32)put : -1,
					    cut < SQUARE_NB ? NNUE_V12_US_TAIL + (i32)cut : -1,
					    rem, &n_rem, add, &n_add);
			collect_scalar_diff(ptt < SQUARE_NB ? NNUE_V12_THEM_TAIL + (i32)ptt : -1,
					    ctt < SQUARE_NB ? NNUE_V12_THEM_TAIL + (i32)ctt : -1,
					    rem, &n_rem, add, &n_add);
			if (net->arch == NNUE_ARCH_V15S) {
				apply_ft_deltas_256_i8_raw(net->v15s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
				apply_psqt_deltas_22_raw(net->v15s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
			} else if (net->arch == NNUE_ARCH_V14S) {
				apply_ft_deltas_256_i8_raw(net->v14s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
				apply_psqt_deltas_22_raw(net->v14s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
			} else if (net->arch == NNUE_ARCH_V13S) {
				apply_ft_deltas_256_i8_raw(net->v13s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
				apply_psqt_deltas_16_raw(net->v13s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
			} else {
				apply_ft_deltas_256_i8_raw(net->v12s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
				apply_psqt_deltas_16_raw(net->v12s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
			}
		} else if (net->arch == NNUE_ARCH_V11S) {
			apply_ft_deltas_256_i8_raw(net->v11s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_16_raw(net->v11s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V10) {
			apply_ft_deltas_384_i8_raw(net->v10.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_22_raw(net->v10.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V10S) {
			apply_ft_deltas_256_i8_raw(net->v10s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_22_raw(net->v10s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V9) {
			apply_ft_deltas_384_i8_raw(net->v9.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_16_raw(net->v9.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V9S) {
			apply_ft_deltas_256_i8_raw(net->v9s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_16_raw(net->v9s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V8) {
			apply_ft_deltas_384_i8_raw(net->v8.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_10_raw(net->v8.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V8S) {
			apply_ft_deltas_256_i8_raw(net->v8s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_10_raw(net->v8s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V7) {
			if (net->ft_i8_ready)
				apply_ft_deltas_384_i8_raw(net->ft_i8.v7, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			else
				apply_ft_deltas_384_raw(net->v7.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_10_raw(net->v7.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V7S) {
			if (net->ft_i8_ready)
				apply_ft_deltas_256_i8_raw(net->ft_i8.v7s, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			else
				apply_ft_deltas_256_raw(net->v7s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_10_raw(net->v7s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V6) {
			if (net->ft_i8_ready)
				apply_ft_deltas_384_i8_raw(net->ft_i8.v6, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			else
				apply_ft_deltas_384_raw(net->v6.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_16_raw(net->v6.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V6S) {
			if (net->ft_i8_ready)
				apply_ft_deltas_256_i8_raw(net->ft_i8.v6s, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			else
				apply_ft_deltas_256_raw(net->v6s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_16_raw(net->v6s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V4) {
			apply_ft_deltas_384_raw(net->v4.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_raw(net->v4.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V5) {
			apply_ft_deltas_384_raw(net->v5.ft_weight, dst->v4[p], src->v4[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_raw(net->v5.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else if (net->arch == NNUE_ARCH_V5S) {
			apply_ft_deltas_256_raw(net->v5s.ft_weight, dst->v[p], src->v[p], rem, n_rem, add, n_add);
			apply_psqt_deltas_raw(net->v5s.psqt_weight, dst->psqt[p], src->psqt[p], rem, n_rem, add, n_add);
		} else {
			apply_ft_deltas(net, dst->v[p], src->v[p], rem, n_rem, add, n_add);
		}
	}
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
static i32 eval_pairwise_stack(const struct nnue_v2_layer_stack *s, const i16 a0[NNUE_V2_L1_IN])
{
	const __m512i zero = _mm512_setzero_si512();
	alignas(64) i16 h1[NNUE_L1_SIZE];
	alignas(64) i16 h2[NNUE_L2_SIZE];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 8) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		__m512i s4 = zero, s5 = zero, s6 = zero, s7 = zero;

		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 32) {
			__m512i in = _mm512_load_si512((const __m512i *)(a0 + i));

			s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i)))));
			s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 4] + i)))));
			s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 5] + i)))));
			s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 6] + i)))));
			s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 7] + i)))));
		}

		i32 sums[8] = {
			s->l1_bias[j + 0] + _mm512_reduce_add_epi32(s0),
			s->l1_bias[j + 1] + _mm512_reduce_add_epi32(s1),
			s->l1_bias[j + 2] + _mm512_reduce_add_epi32(s2),
			s->l1_bias[j + 3] + _mm512_reduce_add_epi32(s3),
			s->l1_bias[j + 4] + _mm512_reduce_add_epi32(s4),
			s->l1_bias[j + 5] + _mm512_reduce_add_epi32(s5),
			s->l1_bias[j + 6] + _mm512_reduce_add_epi32(s6),
			s->l1_bias[j + 7] + _mm512_reduce_add_epi32(s7),
		};
		for (int k = 0; k < 8; k++)
			h1[j + k] = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	}

	const __m512i h1_vec = _mm512_load_si512((const __m512i *)h1);
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		__m512i prod = _mm512_madd_epi16(h1_vec, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)s->l2_weight[j])));
		h2[j] = (i16)clamp_i32((s->l2_bias[j] + _mm512_reduce_add_epi32(prod)) / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i h2_vec = _mm512_load_si512((const __m512i *)h2);
	__m512i l3_prod = _mm512_madd_epi16(h2_vec, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)s->l3_weight)));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(l3_prod);

	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v1_from_acc(const struct nnue_v1_data *v1, const struct nnue_accumulator *acc,
			    const struct gamestate *state)
{
	const struct nnue_layer_stack *s = &v1->stacks[nnue_bucket(state)];
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_L1_IN];
	alignas(64) i16 h1[NNUE_L1_SIZE];
	alignas(64) i16 h2[NNUE_L2_SIZE];

	for (i32 i = 0; i < NNUE_FT_SIZE; i += 32) {
		__m512i vw = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512((const __m512i *)(acc->v[0] + i)), zero), qa);
		__m512i vb = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512((const __m512i *)(acc->v[1] + i)), zero), qa);

		_mm512_store_si512((__m512i *)(a0 + i), _mm512_mullo_epi16(vw, vw));
		_mm512_store_si512((__m512i *)(a0 + NNUE_FT_SIZE + i), _mm512_mullo_epi16(vb, vb));
	}

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 8) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		__m512i s4 = zero, s5 = zero, s6 = zero, s7 = zero;

		for (i32 i = 0; i < NNUE_L1_IN; i += 32) {
			__m512i in = _mm512_load_si512((const __m512i *)(a0 + i));

			s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i)))));
			s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 4] + i)))));
			s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 5] + i)))));
			s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 6] + i)))));
			s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 7] + i)))));
		}

		i32 sums[8] = {
			s->l1_bias[j + 0] + _mm512_reduce_add_epi32(s0),
			s->l1_bias[j + 1] + _mm512_reduce_add_epi32(s1),
			s->l1_bias[j + 2] + _mm512_reduce_add_epi32(s2),
			s->l1_bias[j + 3] + _mm512_reduce_add_epi32(s3),
			s->l1_bias[j + 4] + _mm512_reduce_add_epi32(s4),
			s->l1_bias[j + 5] + _mm512_reduce_add_epi32(s5),
			s->l1_bias[j + 6] + _mm512_reduce_add_epi32(s6),
			s->l1_bias[j + 7] + _mm512_reduce_add_epi32(s7),
		};
		for (int k = 0; k < 8; k++)
			h1[j + k] = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	}

	const __m512i h1_vec = _mm512_load_si512((const __m512i *)h1);
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		__m512i prod = _mm512_madd_epi16(h1_vec, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)s->l2_weight[j])));
		h2[j] = (i16)clamp_i32((s->l2_bias[j] + _mm512_reduce_add_epi32(prod)) / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i h2_vec = _mm512_load_si512((const __m512i *)h2);
	__m512i l3_prod = _mm512_madd_epi16(h2_vec, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)s->l3_weight)));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(l3_prod);

	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_local_pairwise_from_acc(const struct nnue_net *net, const struct nnue_accumulator *acc,
					const struct gamestate *state, const struct nnue_v2_layer_stack *s)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V2_L1_IN];

	struct nnue_v3_topo topo_w = { 0 };
	if (net->arch == NNUE_ARCH_V3)
		topo_w = compute_v3_topo(state, &state->white, &state->black);

	for (int p = 0; p < 2; p++) {
		alignas(64) i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V3_MAX_LOCAL_ACTIVE];
		size_t n_local;

		if (net->arch == NNUE_ARCH_V3) {
			struct nnue_v3_topo tp = p == 0 ? topo_w
							: (struct nnue_v3_topo){
								  .us_reach = topo_w.them_reach,
								  .them_reach = topo_w.us_reach,
								  .us_vor = topo_w.them_vor,
								  .them_vor = topo_w.us_vor,
								  .separated = topo_w.separated,
							  };
			n_local = extract_v3_local_with_topo(state, p, &tp, local);
		} else {
			n_local = nnue_extract_v2_local_features(state, p, local);
		}

		apply_ft_deltas(net, full, acc->v[p], nullptr, 0, local, n_local);

		i16 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i += 32) {
			__m512i lo = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + i)), zero), qa);
			__m512i hi = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + NNUE_V2_PAIR_OUT + i)), zero), qa);

			_mm512_store_si512((__m512i *)(dst + i), _mm512_mullo_epi16(lo, hi));
		}
	}

	return eval_pairwise_stack(s, a0);
}

static i32 eval_v4_head_avx512(const struct nnue_v4_layer_stack *s, const i16 a0[NNUE_V4_L1_IN],
				 i32 psqt_diff)
{
	const __m512i zero = _mm512_setzero_si512();
	alignas(64) i16 h1_cat[NNUE_V4_L2_IN];
	alignas(64) i16 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 8) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		__m512i s4 = zero, s5 = zero, s6 = zero, s7 = zero;

		for (i32 i = 0; i < NNUE_V4_L1_IN; i += 32) {
			__m512i in = _mm512_load_si512((const __m512i *)(a0 + i));

			s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i)))));
			s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 4] + i)))));
			s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 5] + i)))));
			s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 6] + i)))));
			s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 7] + i)))));
		}

		i32 sums[8] = {
			s->l1_bias[j + 0] + _mm512_reduce_add_epi32(s0),
			s->l1_bias[j + 1] + _mm512_reduce_add_epi32(s1),
			s->l1_bias[j + 2] + _mm512_reduce_add_epi32(s2),
			s->l1_bias[j + 3] + _mm512_reduce_add_epi32(s3),
			s->l1_bias[j + 4] + _mm512_reduce_add_epi32(s4),
			s->l1_bias[j + 5] + _mm512_reduce_add_epi32(s5),
			s->l1_bias[j + 6] + _mm512_reduce_add_epi32(s6),
			s->l1_bias[j + 7] + _mm512_reduce_add_epi32(s7),
		};
		for (int k = 0; k < 8; k++) {
			i16 v = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
			h1_cat[j + k] = v;
			h1_cat[NNUE_L1_SIZE + j + k] = (i16)(((i32)v * (i32)v) / NNUE_QA);
			h2_cat[j + k] = v;
		}
	}

	const __m512i hc0 = _mm512_load_si512((const __m512i *)h1_cat);
	const __m512i hc1 = _mm512_load_si512((const __m512i *)(h1_cat + 32));
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		__m512i p0 = _mm512_madd_epi16(hc0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l2_weight[j] + 0))));
		__m512i p1 = _mm512_madd_epi16(hc1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l2_weight[j] + 32))));
		h2_cat[NNUE_L1_SIZE + j] = (i16)clamp_i32((s->l2_bias[j] + _mm512_reduce_add_epi32(_mm512_add_epi32(p0, p1))) / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i l3_0 = _mm512_load_si512((const __m512i *)h2_cat);
	const __m512i l3_1 = _mm512_load_si512((const __m512i *)(h2_cat + 32));
	__m512i q0 = _mm512_madd_epi16(l3_0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l3_weight + 0))));
	__m512i q1 = _mm512_madd_epi16(l3_1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l3_weight + 32))));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v5s_head_avx512(const struct nnue_v5s_layer_stack *s, const i16 a0[NNUE_V2_L1_IN],
				  i32 psqt_diff)
{
	const __m512i zero = _mm512_setzero_si512();
	alignas(64) i16 h1_cat[NNUE_V4_L2_IN];
	alignas(64) i16 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 8) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		__m512i s4 = zero, s5 = zero, s6 = zero, s7 = zero;

		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 32) {
			__m512i in = _mm512_load_si512((const __m512i *)(a0 + i));

			s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i)))));
			s4 = _mm512_add_epi32(s4, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 4] + i)))));
			s5 = _mm512_add_epi32(s5, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 5] + i)))));
			s6 = _mm512_add_epi32(s6, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 6] + i)))));
			s7 = _mm512_add_epi32(s7, _mm512_madd_epi16(in, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 7] + i)))));
		}

		i32 sums[8] = {
			s->l1_bias[j + 0] + _mm512_reduce_add_epi32(s0),
			s->l1_bias[j + 1] + _mm512_reduce_add_epi32(s1),
			s->l1_bias[j + 2] + _mm512_reduce_add_epi32(s2),
			s->l1_bias[j + 3] + _mm512_reduce_add_epi32(s3),
			s->l1_bias[j + 4] + _mm512_reduce_add_epi32(s4),
			s->l1_bias[j + 5] + _mm512_reduce_add_epi32(s5),
			s->l1_bias[j + 6] + _mm512_reduce_add_epi32(s6),
			s->l1_bias[j + 7] + _mm512_reduce_add_epi32(s7),
		};
		for (int k = 0; k < 8; k++) {
			i16 v = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
			h1_cat[j + k] = v;
			h1_cat[NNUE_L1_SIZE + j + k] = (i16)(((i32)v * (i32)v) / NNUE_QA);
			h2_cat[j + k] = v;
		}
	}

	const __m512i hc0 = _mm512_load_si512((const __m512i *)h1_cat);
	const __m512i hc1 = _mm512_load_si512((const __m512i *)(h1_cat + 32));
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		__m512i p0 = _mm512_madd_epi16(hc0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l2_weight[j] + 0))));
		__m512i p1 = _mm512_madd_epi16(hc1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l2_weight[j] + 32))));
		h2_cat[NNUE_L1_SIZE + j] = (i16)clamp_i32((s->l2_bias[j] + _mm512_reduce_add_epi32(_mm512_add_epi32(p0, p1))) / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i l3_0 = _mm512_load_si512((const __m512i *)h2_cat);
	const __m512i l3_1 = _mm512_load_si512((const __m512i *)(h2_cat + 32));
	__m512i q0 = _mm512_madd_epi16(l3_0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l3_weight + 0))));
	__m512i q1 = _mm512_madd_epi16(l3_1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(s->l3_weight + 32))));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v4_from_acc(const struct nnue_v4_data *v4, const struct nnue_accumulator *acc,
			    const struct gamestate *state)
{
	i32 bucket = nnue_bucket(state);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };
	struct nnue_v3_topo topo_w = compute_v3_topo(state, &state->white, &state->black);

	for (int p = 0; p < 2; p++) {
		alignas(64) i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V4_MAX_LOCAL_ACTIVE];
		struct nnue_v3_topo tp = p == 0 ? topo_w : swap_topo(&topo_w);
		size_t n_local = extract_v4_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v4->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v4->psqt_weight[local[k]][bucket];

		i16 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i += 32) {
			__m512i lo = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + i)), zero), qa);
			__m512i hi = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + NNUE_V4_PAIR_OUT + i)), zero), qa);

			_mm512_store_si512((__m512i *)(dst + i), _mm512_mullo_epi16(lo, hi));
		}
	}

	return eval_v4_head_avx512(&v4->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5_with_topo(const struct nnue_v5_data *v5, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		alignas(64) i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v5->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5->psqt_weight[local[k]][bucket];

		i16 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i += 32) {
			__m512i lo = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + i)), zero), qa);
			__m512i hi = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + NNUE_V4_PAIR_OUT + i)), zero), qa);

			_mm512_store_si512((__m512i *)(dst + i), _mm512_mullo_epi16(lo, hi));
		}
	}

	return eval_v4_head_avx512(&v5->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5s_with_topo(const struct nnue_v5s_data *v5s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		alignas(64) i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_raw(v5s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5s->psqt_weight[local[k]][bucket];

		i16 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i += 32) {
			__m512i lo = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + i)), zero), qa);
			__m512i hi = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const __m512i *)(full + NNUE_V2_PAIR_OUT + i)), zero), qa);

			_mm512_store_si512((__m512i *)(dst + i), _mm512_mullo_epi16(lo, hi));
		}
	}

	return eval_v5s_head_avx512(&v5s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6_with_topo(const struct nnue_v6_data *v6,
			     const i8 ft_i8[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const i32 psqt_t[NNUE_V6_NUM_BUCKETS][NNUE_V6_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V4_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v4[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
		__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
		__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
		__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_i8) {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_i8[f0];
				const i8 *c1 = ft_i8[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
				r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 256))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 256)))));
				r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 288))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 288)))));
				r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 320))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 320)))));
				r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 352))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 352)))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i8 *col = ft_i8[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
				r8 = _mm512_add_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
				r9 = _mm512_add_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
				r10 = _mm512_add_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
				r11 = _mm512_add_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i16 *c0 = v6->ft_weight[f0];
				const i16 *c1 = v6->ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 0)), _mm512_loadu_si512((const __m512i *)(c1 + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 32)), _mm512_loadu_si512((const __m512i *)(c1 + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 64)), _mm512_loadu_si512((const __m512i *)(c1 + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 96)), _mm512_loadu_si512((const __m512i *)(c1 + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 128)), _mm512_loadu_si512((const __m512i *)(c1 + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 160)), _mm512_loadu_si512((const __m512i *)(c1 + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 192)), _mm512_loadu_si512((const __m512i *)(c1 + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 224)), _mm512_loadu_si512((const __m512i *)(c1 + 224))));
				r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 256)), _mm512_loadu_si512((const __m512i *)(c1 + 256))));
				r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 288)), _mm512_loadu_si512((const __m512i *)(c1 + 288))));
				r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 320)), _mm512_loadu_si512((const __m512i *)(c1 + 320))));
				r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 352)), _mm512_loadu_si512((const __m512i *)(c1 + 352))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i16 *col = v6->ft_weight[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
				r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
				r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
				r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
				r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
				r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
				r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
				r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
				r8 = _mm512_add_epi16(r8, _mm512_loadu_si512((const __m512i *)(col + 256)));
				r9 = _mm512_add_epi16(r9, _mm512_loadu_si512((const __m512i *)(col + 288)));
				r10 = _mm512_add_epi16(r10, _mm512_loadu_si512((const __m512i *)(col + 320)));
				r11 = _mm512_add_epi16(r11, _mm512_loadu_si512((const __m512i *)(col + 352)));
			}
		}
		psqt_sum[p] = ps;

		i16 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r8 = _mm512_min_epi16(_mm512_max_epi16(r8, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r9 = _mm512_min_epi16(_mm512_max_epi16(r9, zero), qa);
		r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa); r10 = _mm512_min_epi16(_mm512_max_epi16(r10, zero), qa);
		r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa); r11 = _mm512_min_epi16(_mm512_max_epi16(r11, zero), qa);
		_mm512_store_si512((__m512i *)(dst + 0), _mm512_mullo_epi16(r0, r6));
		_mm512_store_si512((__m512i *)(dst + 32), _mm512_mullo_epi16(r1, r7));
		_mm512_store_si512((__m512i *)(dst + 64), _mm512_mullo_epi16(r2, r8));
		_mm512_store_si512((__m512i *)(dst + 96), _mm512_mullo_epi16(r3, r9));
		_mm512_store_si512((__m512i *)(dst + 128), _mm512_mullo_epi16(r4, r10));
		_mm512_store_si512((__m512i *)(dst + 160), _mm512_mullo_epi16(r5, r11));
	}

	return eval_v4_head_avx512(&v6->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6s_with_topo(const struct nnue_v6s_data *v6s,
			      const i8 ft_i8[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			      const i32 psqt_t[NNUE_V6_NUM_BUCKETS][NNUE_V6_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V2_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_i8) {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_i8[f0];
				const i8 *c1 = ft_i8[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i8 *col = ft_i8[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i16 *c0 = v6s->ft_weight[f0];
				const i16 *c1 = v6s->ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 0)), _mm512_loadu_si512((const __m512i *)(c1 + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 32)), _mm512_loadu_si512((const __m512i *)(c1 + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 64)), _mm512_loadu_si512((const __m512i *)(c1 + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 96)), _mm512_loadu_si512((const __m512i *)(c1 + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 128)), _mm512_loadu_si512((const __m512i *)(c1 + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 160)), _mm512_loadu_si512((const __m512i *)(c1 + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 192)), _mm512_loadu_si512((const __m512i *)(c1 + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 224)), _mm512_loadu_si512((const __m512i *)(c1 + 224))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i16 *col = v6s->ft_weight[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
				r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
				r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
				r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
				r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
				r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
				r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
				r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
			}
		}
		psqt_sum[p] = ps;

		i16 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm512_store_si512((__m512i *)(dst + 0), _mm512_mullo_epi16(r0, r4));
		_mm512_store_si512((__m512i *)(dst + 32), _mm512_mullo_epi16(r1, r5));
		_mm512_store_si512((__m512i *)(dst + 64), _mm512_mullo_epi16(r2, r6));
		_mm512_store_si512((__m512i *)(dst + 96), _mm512_mullo_epi16(r3, r7));
	}

	return eval_v5s_head_avx512(&v6s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7_with_topo(const struct nnue_v7_data *v7,
			     const i8 ft_i8[NNUE_V7_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V4_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v4[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
		__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
		__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
		__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_i8) {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_i8[f0];
				const i8 *c1 = ft_i8[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
				r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 256))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 256)))));
				r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 288))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 288)))));
				r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 320))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 320)))));
				r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 352))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 352)))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i8 *col = ft_i8[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
				r8 = _mm512_add_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
				r9 = _mm512_add_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
				r10 = _mm512_add_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
				r11 = _mm512_add_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i16 *c0 = v7->ft_weight[f0];
				const i16 *c1 = v7->ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 0)), _mm512_loadu_si512((const __m512i *)(c1 + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 32)), _mm512_loadu_si512((const __m512i *)(c1 + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 64)), _mm512_loadu_si512((const __m512i *)(c1 + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 96)), _mm512_loadu_si512((const __m512i *)(c1 + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 128)), _mm512_loadu_si512((const __m512i *)(c1 + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 160)), _mm512_loadu_si512((const __m512i *)(c1 + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 192)), _mm512_loadu_si512((const __m512i *)(c1 + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 224)), _mm512_loadu_si512((const __m512i *)(c1 + 224))));
				r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 256)), _mm512_loadu_si512((const __m512i *)(c1 + 256))));
				r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 288)), _mm512_loadu_si512((const __m512i *)(c1 + 288))));
				r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 320)), _mm512_loadu_si512((const __m512i *)(c1 + 320))));
				r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 352)), _mm512_loadu_si512((const __m512i *)(c1 + 352))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i16 *col = v7->ft_weight[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
				r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
				r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
				r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
				r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
				r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
				r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
				r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
				r8 = _mm512_add_epi16(r8, _mm512_loadu_si512((const __m512i *)(col + 256)));
				r9 = _mm512_add_epi16(r9, _mm512_loadu_si512((const __m512i *)(col + 288)));
				r10 = _mm512_add_epi16(r10, _mm512_loadu_si512((const __m512i *)(col + 320)));
				r11 = _mm512_add_epi16(r11, _mm512_loadu_si512((const __m512i *)(col + 352)));
			}
		}
		psqt_sum[p] = ps;

		i16 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r8 = _mm512_min_epi16(_mm512_max_epi16(r8, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r9 = _mm512_min_epi16(_mm512_max_epi16(r9, zero), qa);
		r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa); r10 = _mm512_min_epi16(_mm512_max_epi16(r10, zero), qa);
		r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa); r11 = _mm512_min_epi16(_mm512_max_epi16(r11, zero), qa);
		_mm512_store_si512((__m512i *)(dst + 0), _mm512_mullo_epi16(r0, r6));
		_mm512_store_si512((__m512i *)(dst + 32), _mm512_mullo_epi16(r1, r7));
		_mm512_store_si512((__m512i *)(dst + 64), _mm512_mullo_epi16(r2, r8));
		_mm512_store_si512((__m512i *)(dst + 96), _mm512_mullo_epi16(r3, r9));
		_mm512_store_si512((__m512i *)(dst + 128), _mm512_mullo_epi16(r4, r10));
		_mm512_store_si512((__m512i *)(dst + 160), _mm512_mullo_epi16(r5, r11));
	}

	return eval_v4_head_avx512(&v7->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7s_with_topo(const struct nnue_v7s_data *v7s,
			      const i8 ft_i8[NNUE_V7_NUM_FEATURES][NNUE_FT_SIZE],
			      const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) i16 a0[NNUE_V2_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_i8) {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_i8[f0];
				const i8 *c1 = ft_i8[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i8 *col = ft_i8[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i16 *c0 = v7s->ft_weight[f0];
				const i16 *c1 = v7s->ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 0)), _mm512_loadu_si512((const __m512i *)(c1 + 0))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 32)), _mm512_loadu_si512((const __m512i *)(c1 + 32))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 64)), _mm512_loadu_si512((const __m512i *)(c1 + 64))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 96)), _mm512_loadu_si512((const __m512i *)(c1 + 96))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 128)), _mm512_loadu_si512((const __m512i *)(c1 + 128))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 160)), _mm512_loadu_si512((const __m512i *)(c1 + 160))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 192)), _mm512_loadu_si512((const __m512i *)(c1 + 192))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_loadu_si512((const __m512i *)(c0 + 224)), _mm512_loadu_si512((const __m512i *)(c1 + 224))));
			}
			for (; k < n_local; k++) {
				i32 fi = local[k];
				const i16 *col = v7s->ft_weight[fi];
				ps += pt[fi];
				r0 = _mm512_add_epi16(r0, _mm512_loadu_si512((const __m512i *)(col + 0)));
				r1 = _mm512_add_epi16(r1, _mm512_loadu_si512((const __m512i *)(col + 32)));
				r2 = _mm512_add_epi16(r2, _mm512_loadu_si512((const __m512i *)(col + 64)));
				r3 = _mm512_add_epi16(r3, _mm512_loadu_si512((const __m512i *)(col + 96)));
				r4 = _mm512_add_epi16(r4, _mm512_loadu_si512((const __m512i *)(col + 128)));
				r5 = _mm512_add_epi16(r5, _mm512_loadu_si512((const __m512i *)(col + 160)));
				r6 = _mm512_add_epi16(r6, _mm512_loadu_si512((const __m512i *)(col + 192)));
				r7 = _mm512_add_epi16(r7, _mm512_loadu_si512((const __m512i *)(col + 224)));
			}
		}
		psqt_sum[p] = ps;

		i16 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm512_store_si512((__m512i *)(dst + 0), _mm512_mullo_epi16(r0, r4));
		_mm512_store_si512((__m512i *)(dst + 32), _mm512_mullo_epi16(r1, r5));
		_mm512_store_si512((__m512i *)(dst + 64), _mm512_mullo_epi16(r2, r6));
		_mm512_store_si512((__m512i *)(dst + 96), _mm512_mullo_epi16(r3, r7));
	}

	return eval_v5s_head_avx512(&v7s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static inline __m512i dpbusd_i32(__m512i acc, __m512i a_u8, __m512i b_i8)
{
#if defined(__AVX512VNNI__)
	return _mm512_dpbusd_epi32(acc, a_u8, b_i8);
#else
	const __m512i ones = _mm512_set1_epi16(1);
	return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(a_u8, b_i8), ones));
#endif
}

static i32 eval_v8_head_avx512(const struct nnue_v4_layer_stack *s, const u8 a0[NNUE_V4_L1_IN],
				 i32 psqt_diff)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i in0 = _mm512_load_si512((const __m512i *)(a0 + 0));
	const __m512i in1 = _mm512_load_si512((const __m512i *)(a0 + 64));
	const __m512i in2 = _mm512_load_si512((const __m512i *)(a0 + 128));
	const __m512i in3 = _mm512_load_si512((const __m512i *)(a0 + 192));
	const __m512i in4 = _mm512_load_si512((const __m512i *)(a0 + 256));
	const __m512i in5 = _mm512_load_si512((const __m512i *)(a0 + 320));
	alignas(64) u8 h1_cat[NNUE_V4_L2_IN];
	alignas(64) u8 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		const i8 *w0 = s->l1_weight[j + 0];
		const i8 *w1 = s->l1_weight[j + 1];
		const i8 *w2 = s->l1_weight[j + 2];
		const i8 *w3 = s->l1_weight[j + 3];

		s0 = dpbusd_i32(s0, in0, _mm512_loadu_si512((const __m512i *)(w0 + 0)));
		s1 = dpbusd_i32(s1, in0, _mm512_loadu_si512((const __m512i *)(w1 + 0)));
		s2 = dpbusd_i32(s2, in0, _mm512_loadu_si512((const __m512i *)(w2 + 0)));
		s3 = dpbusd_i32(s3, in0, _mm512_loadu_si512((const __m512i *)(w3 + 0)));
		s0 = dpbusd_i32(s0, in1, _mm512_loadu_si512((const __m512i *)(w0 + 64)));
		s1 = dpbusd_i32(s1, in1, _mm512_loadu_si512((const __m512i *)(w1 + 64)));
		s2 = dpbusd_i32(s2, in1, _mm512_loadu_si512((const __m512i *)(w2 + 64)));
		s3 = dpbusd_i32(s3, in1, _mm512_loadu_si512((const __m512i *)(w3 + 64)));
		s0 = dpbusd_i32(s0, in2, _mm512_loadu_si512((const __m512i *)(w0 + 128)));
		s1 = dpbusd_i32(s1, in2, _mm512_loadu_si512((const __m512i *)(w1 + 128)));
		s2 = dpbusd_i32(s2, in2, _mm512_loadu_si512((const __m512i *)(w2 + 128)));
		s3 = dpbusd_i32(s3, in2, _mm512_loadu_si512((const __m512i *)(w3 + 128)));
		s0 = dpbusd_i32(s0, in3, _mm512_loadu_si512((const __m512i *)(w0 + 192)));
		s1 = dpbusd_i32(s1, in3, _mm512_loadu_si512((const __m512i *)(w1 + 192)));
		s2 = dpbusd_i32(s2, in3, _mm512_loadu_si512((const __m512i *)(w2 + 192)));
		s3 = dpbusd_i32(s3, in3, _mm512_loadu_si512((const __m512i *)(w3 + 192)));
		s0 = dpbusd_i32(s0, in4, _mm512_loadu_si512((const __m512i *)(w0 + 256)));
		s1 = dpbusd_i32(s1, in4, _mm512_loadu_si512((const __m512i *)(w1 + 256)));
		s2 = dpbusd_i32(s2, in4, _mm512_loadu_si512((const __m512i *)(w2 + 256)));
		s3 = dpbusd_i32(s3, in4, _mm512_loadu_si512((const __m512i *)(w3 + 256)));
		s0 = dpbusd_i32(s0, in5, _mm512_loadu_si512((const __m512i *)(w0 + 320)));
		s1 = dpbusd_i32(s1, in5, _mm512_loadu_si512((const __m512i *)(w1 + 320)));
		s2 = dpbusd_i32(s2, in5, _mm512_loadu_si512((const __m512i *)(w2 + 320)));
		s3 = dpbusd_i32(s3, in5, _mm512_loadu_si512((const __m512i *)(w3 + 320)));

		__m512i t0 = _mm512_unpacklo_epi32(s0, s1);
		__m512i t1 = _mm512_unpackhi_epi32(s0, s1);
		__m512i t2 = _mm512_unpacklo_epi32(s2, s3);
		__m512i t3 = _mm512_unpackhi_epi32(s2, s3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l1_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}

	const __m512i hc = _mm512_load_si512((const __m512i *)h1_cat);
	for (i32 j = 0; j < NNUE_L2_SIZE; j += 4) {
		__m512i s0 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 0]));
		__m512i s1 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 1]));
		__m512i s2 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 2]));
		__m512i s3 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 3]));
		__m512i t0 = _mm512_unpacklo_epi32(s0, s1);
		__m512i t1 = _mm512_unpackhi_epi32(s0, s1);
		__m512i t2 = _mm512_unpacklo_epi32(s2, s3);
		__m512i t3 = _mm512_unpackhi_epi32(s2, s3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l2_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++)
			h2_cat[NNUE_L1_SIZE + j + k] = (u8)clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i l3_in = _mm512_load_si512((const __m512i *)h2_cat);
	__m512i q = dpbusd_i32(zero, l3_in, _mm512_loadu_si512((const __m512i *)s->l3_weight));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(q);

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8s_head_avx512(const struct nnue_v5s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
				  i32 psqt_diff)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i in0 = _mm512_load_si512((const __m512i *)(a0 + 0));
	const __m512i in1 = _mm512_load_si512((const __m512i *)(a0 + 64));
	const __m512i in2 = _mm512_load_si512((const __m512i *)(a0 + 128));
	const __m512i in3 = _mm512_load_si512((const __m512i *)(a0 + 192));
	alignas(64) u8 h1_cat[NNUE_V4_L2_IN];
	alignas(64) u8 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		const i8 *w0 = s->l1_weight[j + 0];
		const i8 *w1 = s->l1_weight[j + 1];
		const i8 *w2 = s->l1_weight[j + 2];
		const i8 *w3 = s->l1_weight[j + 3];

		s0 = dpbusd_i32(s0, in0, _mm512_loadu_si512((const __m512i *)(w0 + 0)));
		s1 = dpbusd_i32(s1, in0, _mm512_loadu_si512((const __m512i *)(w1 + 0)));
		s2 = dpbusd_i32(s2, in0, _mm512_loadu_si512((const __m512i *)(w2 + 0)));
		s3 = dpbusd_i32(s3, in0, _mm512_loadu_si512((const __m512i *)(w3 + 0)));
		s0 = dpbusd_i32(s0, in1, _mm512_loadu_si512((const __m512i *)(w0 + 64)));
		s1 = dpbusd_i32(s1, in1, _mm512_loadu_si512((const __m512i *)(w1 + 64)));
		s2 = dpbusd_i32(s2, in1, _mm512_loadu_si512((const __m512i *)(w2 + 64)));
		s3 = dpbusd_i32(s3, in1, _mm512_loadu_si512((const __m512i *)(w3 + 64)));
		s0 = dpbusd_i32(s0, in2, _mm512_loadu_si512((const __m512i *)(w0 + 128)));
		s1 = dpbusd_i32(s1, in2, _mm512_loadu_si512((const __m512i *)(w1 + 128)));
		s2 = dpbusd_i32(s2, in2, _mm512_loadu_si512((const __m512i *)(w2 + 128)));
		s3 = dpbusd_i32(s3, in2, _mm512_loadu_si512((const __m512i *)(w3 + 128)));
		s0 = dpbusd_i32(s0, in3, _mm512_loadu_si512((const __m512i *)(w0 + 192)));
		s1 = dpbusd_i32(s1, in3, _mm512_loadu_si512((const __m512i *)(w1 + 192)));
		s2 = dpbusd_i32(s2, in3, _mm512_loadu_si512((const __m512i *)(w2 + 192)));
		s3 = dpbusd_i32(s3, in3, _mm512_loadu_si512((const __m512i *)(w3 + 192)));

		__m512i t0 = _mm512_unpacklo_epi32(s0, s1);
		__m512i t1 = _mm512_unpackhi_epi32(s0, s1);
		__m512i t2 = _mm512_unpacklo_epi32(s2, s3);
		__m512i t3 = _mm512_unpackhi_epi32(s2, s3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l1_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}

	const __m512i hc = _mm512_load_si512((const __m512i *)h1_cat);
	for (i32 j = 0; j < NNUE_L2_SIZE; j += 4) {
		__m512i s0 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 0]));
		__m512i s1 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 1]));
		__m512i s2 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 2]));
		__m512i s3 = dpbusd_i32(zero, hc, _mm512_loadu_si512((const __m512i *)s->l2_weight[j + 3]));
		__m512i t0 = _mm512_unpacklo_epi32(s0, s1);
		__m512i t1 = _mm512_unpackhi_epi32(s0, s1);
		__m512i t2 = _mm512_unpacklo_epi32(s2, s3);
		__m512i t3 = _mm512_unpackhi_epi32(s2, s3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l2_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++)
			h2_cat[NNUE_L1_SIZE + j + k] = (u8)clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i l3_in = _mm512_load_si512((const __m512i *)h2_cat);
	__m512i q = dpbusd_i32(zero, l3_in, _mm512_loadu_si512((const __m512i *)s->l3_weight));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(q);

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8_with_topo(const struct nnue_v8_data *v8,
			     const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V4_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v4[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
		__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
		__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
		__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		for (; k + 1 < n_local; k += 2) {
			i32 f0 = local[k], f1 = local[k + 1];
			const i8 *c0 = v8->ft_weight[f0];
			const i8 *c1 = v8->ft_weight[f1];
			ps += pt[f0] + pt[f1];
			r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
			r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
			r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
			r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
			r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
			r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
			r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
			r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 256))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 256)))));
			r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 288))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 288)))));
			r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 320))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 320)))));
			r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 352))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 352)))));
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = v8->ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
			r8 = _mm512_add_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
			r9 = _mm512_add_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
			r10 = _mm512_add_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
			r11 = _mm512_add_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r8 = _mm512_min_epi16(_mm512_max_epi16(r8, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r9 = _mm512_min_epi16(_mm512_max_epi16(r9, zero), qa);
		r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa); r10 = _mm512_min_epi16(_mm512_max_epi16(r10, zero), qa);
		r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa); r11 = _mm512_min_epi16(_mm512_max_epi16(r11, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r7), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r8), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r9), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 128), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r4, r10), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 160), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r5, r11), 7)));
	}

	return eval_v8_head_avx512(&v8->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v8s_with_topo(const struct nnue_v8s_data *v8s,
			      const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V2_L1_IN];
	const i32 *pt = psqt_t[bucket];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		for (; k + 1 < n_local; k += 2) {
			i32 f0 = local[k], f1 = local[k + 1];
			const i8 *c0 = v8s->ft_weight[f0];
			const i8 *c1 = v8s->ft_weight[f1];
			ps += pt[f0] + pt[f1];
			r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
			r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
			r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
			r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
			r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
			r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
			r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
			r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = v8s->ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r4), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r5), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r7), 7)));
	}

	return eval_v8s_head_avx512(&v8s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const struct nnue_v4_layer_stack *stack,
			     const i32 *pt, i32 bucket,
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v4[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		__m512i r8 = _mm512_loadu_si512((const __m512i *)(src + 256));
		__m512i r9 = _mm512_loadu_si512((const __m512i *)(src + 288));
		__m512i r10 = _mm512_loadu_si512((const __m512i *)(src + 320));
		__m512i r11 = _mm512_loadu_si512((const __m512i *)(src + 352));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		for (; k + 1 < n_local; k += 2) {
			i32 f0 = local[k], f1 = local[k + 1];
			const i8 *c0 = ft_weight[f0];
			const i8 *c1 = ft_weight[f1];
			ps += pt[f0] + pt[f1];
			r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
			r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
			r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
			r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
			r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
			r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
			r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
			r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			r8 = _mm512_add_epi16(r8, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 256))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 256)))));
			r9 = _mm512_add_epi16(r9, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 288))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 288)))));
			r10 = _mm512_add_epi16(r10, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 320))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 320)))));
			r11 = _mm512_add_epi16(r11, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 352))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 352)))));
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
			r8 = _mm512_add_epi16(r8, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 256))));
			r9 = _mm512_add_epi16(r9, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 288))));
			r10 = _mm512_add_epi16(r10, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 320))));
			r11 = _mm512_add_epi16(r11, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 352))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V4_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r8 = _mm512_min_epi16(_mm512_max_epi16(r8, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r9 = _mm512_min_epi16(_mm512_max_epi16(r9, zero), qa);
		r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa); r10 = _mm512_min_epi16(_mm512_max_epi16(r10, zero), qa);
		r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa); r11 = _mm512_min_epi16(_mm512_max_epi16(r11, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r7), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r8), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r9), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 128), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r4, r10), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 160), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r5, r11), 7)));
	}

	return eval_v8_head_avx512(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			      const struct nnue_v5s_layer_stack *stack,
			      const i32 *pt, i32 bucket,
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		for (; k + 1 < n_local; k += 2) {
			i32 f0 = local[k], f1 = local[k + 1];
			const i8 *c0 = ft_weight[f0];
			const i8 *c1 = ft_weight[f1];
			ps += pt[f0] + pt[f1];
			r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
			r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
			r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
			r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
			r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
			r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
			r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
			r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r4), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r5), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r7), 7)));
	}

	return eval_v8s_head_avx512(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v11s_head_avx512(const struct nnue_v11s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
				   i32 psqt_diff)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i in0 = _mm512_load_si512((const __m512i *)(a0 + 0));
	const __m512i in1 = _mm512_load_si512((const __m512i *)(a0 + 64));
	const __m512i in2 = _mm512_load_si512((const __m512i *)(a0 + 128));
	const __m512i in3 = _mm512_load_si512((const __m512i *)(a0 + 192));
	alignas(64) u8 h1_cat[NNUE_V11_L2_IN];
	alignas(64) u8 h2_cat[NNUE_V11_L3_IN];

	for (i32 j = 0; j < NNUE_V11_L1_SIZE; j += 4) {
		__m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
		const i8 *w0 = s->l1_weight[j + 0];
		const i8 *w1 = s->l1_weight[j + 1];
		const i8 *w2 = s->l1_weight[j + 2];
		const i8 *w3 = s->l1_weight[j + 3];

		s0 = dpbusd_i32(s0, in0, _mm512_loadu_si512((const __m512i *)(w0 + 0)));
		s1 = dpbusd_i32(s1, in0, _mm512_loadu_si512((const __m512i *)(w1 + 0)));
		s2 = dpbusd_i32(s2, in0, _mm512_loadu_si512((const __m512i *)(w2 + 0)));
		s3 = dpbusd_i32(s3, in0, _mm512_loadu_si512((const __m512i *)(w3 + 0)));
		s0 = dpbusd_i32(s0, in1, _mm512_loadu_si512((const __m512i *)(w0 + 64)));
		s1 = dpbusd_i32(s1, in1, _mm512_loadu_si512((const __m512i *)(w1 + 64)));
		s2 = dpbusd_i32(s2, in1, _mm512_loadu_si512((const __m512i *)(w2 + 64)));
		s3 = dpbusd_i32(s3, in1, _mm512_loadu_si512((const __m512i *)(w3 + 64)));
		s0 = dpbusd_i32(s0, in2, _mm512_loadu_si512((const __m512i *)(w0 + 128)));
		s1 = dpbusd_i32(s1, in2, _mm512_loadu_si512((const __m512i *)(w1 + 128)));
		s2 = dpbusd_i32(s2, in2, _mm512_loadu_si512((const __m512i *)(w2 + 128)));
		s3 = dpbusd_i32(s3, in2, _mm512_loadu_si512((const __m512i *)(w3 + 128)));
		s0 = dpbusd_i32(s0, in3, _mm512_loadu_si512((const __m512i *)(w0 + 192)));
		s1 = dpbusd_i32(s1, in3, _mm512_loadu_si512((const __m512i *)(w1 + 192)));
		s2 = dpbusd_i32(s2, in3, _mm512_loadu_si512((const __m512i *)(w2 + 192)));
		s3 = dpbusd_i32(s3, in3, _mm512_loadu_si512((const __m512i *)(w3 + 192)));

		__m512i t0 = _mm512_unpacklo_epi32(s0, s1);
		__m512i t1 = _mm512_unpackhi_epi32(s0, s1);
		__m512i t2 = _mm512_unpacklo_epi32(s2, s3);
		__m512i t3 = _mm512_unpackhi_epi32(s2, s3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l1_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_V11_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}

	const __m512i hc0 = _mm512_load_si512((const __m512i *)(h1_cat + 0));
	const __m512i hc1 = _mm512_load_si512((const __m512i *)(h1_cat + 64));
	for (i32 j = 0; j < NNUE_V11_L2_SIZE; j += 4) {
		__m512i p0 = dpbusd_i32(zero, hc0, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 0] + 0)));
		__m512i p1 = dpbusd_i32(zero, hc0, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 1] + 0)));
		__m512i p2 = dpbusd_i32(zero, hc0, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 2] + 0)));
		__m512i p3 = dpbusd_i32(zero, hc0, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 3] + 0)));
		p0 = dpbusd_i32(p0, hc1, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 0] + 64)));
		p1 = dpbusd_i32(p1, hc1, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 1] + 64)));
		p2 = dpbusd_i32(p2, hc1, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 2] + 64)));
		p3 = dpbusd_i32(p3, hc1, _mm512_loadu_si512((const __m512i *)(s->l2_weight[j + 3] + 64)));
		__m512i t0 = _mm512_unpacklo_epi32(p0, p1);
		__m512i t1 = _mm512_unpackhi_epi32(p0, p1);
		__m512i t2 = _mm512_unpacklo_epi32(p2, p3);
		__m512i t3 = _mm512_unpackhi_epi32(p2, p3);
		__m512i a = _mm512_add_epi32(t0, t1);
		__m512i b = _mm512_add_epi32(t2, t3);
		__m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
		__m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti32x8_epi32(c, 1));
		__m128i e = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
		e = _mm_add_epi32(e, _mm_loadu_si128((const __m128i *)(s->l2_bias + j)));
		alignas(16) i32 sums[4];
		_mm_store_si128((__m128i *)sums, e);
		for (int k = 0; k < 4; k++)
			h2_cat[NNUE_V11_L1_SIZE + j + k] = (u8)clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
	}

	const __m512i l3_in0 = _mm512_load_si512((const __m512i *)(h2_cat + 0));
	const __m512i l3_in1 = _mm512_load_si512((const __m512i *)(h2_cat + 64));
	__m512i q = dpbusd_i32(zero, l3_in0, _mm512_loadu_si512((const __m512i *)(s->l3_weight + 0)));
	q = dpbusd_i32(q, l3_in1, _mm512_loadu_si512((const __m512i *)(s->l3_weight + 64)));
	i32 sum = s->l3_bias + _mm512_reduce_add_epi32(q);

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v11s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			       const struct nnue_v11s_layer_stack *stack,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		for (; k + 1 < n_local; k += 2) {
			i32 f0 = local[k], f1 = local[k + 1];
			const i8 *c0 = ft_weight[f0];
			const i8 *c1 = ft_weight[f1];
			ps += pt[f0] + pt[f1];
			r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
			r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
			r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
			r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
			r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
			r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
			r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
			r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r4), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r5), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r7), 7)));
	}

	return eval_v11s_head_avx512(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

#define V12_ADD_I8_PAIR(r, c0, c1, off) \
	(r) = _mm512_add_epi16((r), _mm512_cvtepi8_epi16(_mm256_add_epi8( \
		_mm256_loadu_si256((const __m256i *)((c0) + (off))), \
		_mm256_loadu_si256((const __m256i *)((c1) + (off))))))

static i32 eval_v12s_with_topo(const i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v5s_layer_stack *stack,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v12_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V2_L1_IN];
	struct nnue_v12_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v12_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V12_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v12_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_le63) {
			for (; k + 3 < n_local; k += 4) {
				i32 f0 = local[k], f1 = local[k + 1], f2 = local[k + 2], f3 = local[k + 3];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				const i8 *c2 = ft_weight[f2], *c3 = ft_weight[f3];
				ps += pt[f0] + pt[f1] + pt[f2] + pt[f3];
				V12_ADD_I8_PAIR(r0, c0, c1, 0);   V12_ADD_I8_PAIR(r0, c2, c3, 0);
				V12_ADD_I8_PAIR(r1, c0, c1, 32);  V12_ADD_I8_PAIR(r1, c2, c3, 32);
				V12_ADD_I8_PAIR(r2, c0, c1, 64);  V12_ADD_I8_PAIR(r2, c2, c3, 64);
				V12_ADD_I8_PAIR(r3, c0, c1, 96);  V12_ADD_I8_PAIR(r3, c2, c3, 96);
				V12_ADD_I8_PAIR(r4, c0, c1, 128); V12_ADD_I8_PAIR(r4, c2, c3, 128);
				V12_ADD_I8_PAIR(r5, c0, c1, 160); V12_ADD_I8_PAIR(r5, c2, c3, 160);
				V12_ADD_I8_PAIR(r6, c0, c1, 192); V12_ADD_I8_PAIR(r6, c2, c3, 192);
				V12_ADD_I8_PAIR(r7, c0, c1, 224); V12_ADD_I8_PAIR(r7, c2, c3, 224);
			}
			if (k + 1 < n_local) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				ps += pt[f0] + pt[f1];
				V12_ADD_I8_PAIR(r0, c0, c1, 0);
				V12_ADD_I8_PAIR(r1, c0, c1, 32);
				V12_ADD_I8_PAIR(r2, c0, c1, 64);
				V12_ADD_I8_PAIR(r3, c0, c1, 96);
				V12_ADD_I8_PAIR(r4, c0, c1, 128);
				V12_ADD_I8_PAIR(r5, c0, c1, 160);
				V12_ADD_I8_PAIR(r6, c0, c1, 192);
				V12_ADD_I8_PAIR(r7, c0, c1, 224);
				k += 2;
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			}
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r4), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r5), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r7), 7)));
	}

	i32 pdiff = (psqt_sum[0] - psqt_sum[1]) / 2;
	return stack64 ? eval_v11s_head_avx512(stack64, a0, pdiff)
		       : eval_v8s_head_avx512(stack, a0, pdiff);
}

static i32 eval_v15s_with_topo(const i8 ft_weight[NNUE_V15_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v15_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	const __m512i zero = _mm512_setzero_si512();
	const __m512i qa = _mm512_set1_epi16((i16)NNUE_QA);
	alignas(64) u8 a0[NNUE_V2_L1_IN];
	struct nnue_v15_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v15_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i32 local[NNUE_V15_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v15_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		const i16 *src = acc->v[p];
		__m512i r0 = _mm512_loadu_si512((const __m512i *)(src + 0));
		__m512i r1 = _mm512_loadu_si512((const __m512i *)(src + 32));
		__m512i r2 = _mm512_loadu_si512((const __m512i *)(src + 64));
		__m512i r3 = _mm512_loadu_si512((const __m512i *)(src + 96));
		__m512i r4 = _mm512_loadu_si512((const __m512i *)(src + 128));
		__m512i r5 = _mm512_loadu_si512((const __m512i *)(src + 160));
		__m512i r6 = _mm512_loadu_si512((const __m512i *)(src + 192));
		__m512i r7 = _mm512_loadu_si512((const __m512i *)(src + 224));
		i32 ps = psqt_sum[p];
		size_t k = 0;

		if (ft_le63) {
			for (; k + 3 < n_local; k += 4) {
				i32 f0 = local[k], f1 = local[k + 1], f2 = local[k + 2], f3 = local[k + 3];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				const i8 *c2 = ft_weight[f2], *c3 = ft_weight[f3];
				ps += pt[f0] + pt[f1] + pt[f2] + pt[f3];
				V12_ADD_I8_PAIR(r0, c0, c1, 0);   V12_ADD_I8_PAIR(r0, c2, c3, 0);
				V12_ADD_I8_PAIR(r1, c0, c1, 32);  V12_ADD_I8_PAIR(r1, c2, c3, 32);
				V12_ADD_I8_PAIR(r2, c0, c1, 64);  V12_ADD_I8_PAIR(r2, c2, c3, 64);
				V12_ADD_I8_PAIR(r3, c0, c1, 96);  V12_ADD_I8_PAIR(r3, c2, c3, 96);
				V12_ADD_I8_PAIR(r4, c0, c1, 128); V12_ADD_I8_PAIR(r4, c2, c3, 128);
				V12_ADD_I8_PAIR(r5, c0, c1, 160); V12_ADD_I8_PAIR(r5, c2, c3, 160);
				V12_ADD_I8_PAIR(r6, c0, c1, 192); V12_ADD_I8_PAIR(r6, c2, c3, 192);
				V12_ADD_I8_PAIR(r7, c0, c1, 224); V12_ADD_I8_PAIR(r7, c2, c3, 224);
			}
			if (k + 1 < n_local) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				ps += pt[f0] + pt[f1];
				V12_ADD_I8_PAIR(r0, c0, c1, 0);
				V12_ADD_I8_PAIR(r1, c0, c1, 32);
				V12_ADD_I8_PAIR(r2, c0, c1, 64);
				V12_ADD_I8_PAIR(r3, c0, c1, 96);
				V12_ADD_I8_PAIR(r4, c0, c1, 128);
				V12_ADD_I8_PAIR(r5, c0, c1, 160);
				V12_ADD_I8_PAIR(r6, c0, c1, 192);
				V12_ADD_I8_PAIR(r7, c0, c1, 224);
				k += 2;
			}
		} else {
			for (; k + 1 < n_local; k += 2) {
				i32 f0 = local[k], f1 = local[k + 1];
				const i8 *c0 = ft_weight[f0], *c1 = ft_weight[f1];
				ps += pt[f0] + pt[f1];
				r0 = _mm512_add_epi16(r0, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 0))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 0)))));
				r1 = _mm512_add_epi16(r1, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 32))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 32)))));
				r2 = _mm512_add_epi16(r2, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 64))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 64)))));
				r3 = _mm512_add_epi16(r3, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 96))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 96)))));
				r4 = _mm512_add_epi16(r4, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 128))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 128)))));
				r5 = _mm512_add_epi16(r5, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 160))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 160)))));
				r6 = _mm512_add_epi16(r6, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 192))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 192)))));
				r7 = _mm512_add_epi16(r7, _mm512_add_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c0 + 224))), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(c1 + 224)))));
			}
		}
		for (; k < n_local; k++) {
			i32 fi = local[k];
			const i8 *col = ft_weight[fi];
			ps += pt[fi];
			r0 = _mm512_add_epi16(r0, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 0))));
			r1 = _mm512_add_epi16(r1, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 32))));
			r2 = _mm512_add_epi16(r2, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 64))));
			r3 = _mm512_add_epi16(r3, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 96))));
			r4 = _mm512_add_epi16(r4, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 128))));
			r5 = _mm512_add_epi16(r5, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 160))));
			r6 = _mm512_add_epi16(r6, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 192))));
			r7 = _mm512_add_epi16(r7, _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(col + 224))));
		}
		psqt_sum[p] = ps;

		u8 *dst = a0 + p * NNUE_V2_PAIR_OUT;
		r0 = _mm512_min_epi16(_mm512_max_epi16(r0, zero), qa); r4 = _mm512_min_epi16(_mm512_max_epi16(r4, zero), qa);
		r1 = _mm512_min_epi16(_mm512_max_epi16(r1, zero), qa); r5 = _mm512_min_epi16(_mm512_max_epi16(r5, zero), qa);
		r2 = _mm512_min_epi16(_mm512_max_epi16(r2, zero), qa); r6 = _mm512_min_epi16(_mm512_max_epi16(r6, zero), qa);
		r3 = _mm512_min_epi16(_mm512_max_epi16(r3, zero), qa); r7 = _mm512_min_epi16(_mm512_max_epi16(r7, zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + 0), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r0, r4), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 32), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r1, r5), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 64), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r2, r6), 7)));
		_mm256_storeu_si256((__m256i *)(dst + 96), _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_mullo_epi16(r3, r7), 7)));
	}

	return eval_v11s_head_avx512(stack64, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

#undef V12_ADD_I8_PAIR

i32 nnue_eval_from_acc(const struct nnue_net *net, const struct nnue_accumulator *acc,
		       const struct gamestate *state)
{
	if (net->arch == NNUE_ARCH_V15S) {
		struct nnue_v15_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_v15_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v15s_with_topo(net->v15s.ft_weight, net->v12_ft_le63,
					   &net->v15s.stacks[bucket],
					   net->psqt_t.v15[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V14S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v14s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v14s.stacks[bucket],
					   net->psqt_t.v14[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V13S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v13s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v13s.stacks[bucket],
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V12S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v12s.ft_weight, net->v12_ft_le63,
					   &net->v12s.stacks[bucket], nullptr,
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V11S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v11s_with_topo(net->v11s.ft_weight, &net->v11s.stacks[bucket],
					   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V10
			       ? eval_v9_with_topo(net->v10.ft_weight, &net->v10.stacks[bucket],
						   net->psqt_t.v10[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v10s.ft_weight, &net->v10s.stacks[bucket],
						    net->psqt_t.v10[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V9
			       ? eval_v9_with_topo(net->v9.ft_weight, &net->v9.stacks[bucket],
						   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v9s.ft_weight, &net->v9s.stacks[bucket],
						    net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V8
			       ? eval_v8_with_topo(&net->v8, net->psqt_t.v7, acc, state, &topo_w)
			       : eval_v8s_with_topo(&net->v8s, net->psqt_t.v7, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V7
			       ? eval_v7_with_topo(&net->v7, net->ft_i8_ready ? net->ft_i8.v7 : nullptr,
						   net->psqt_t.v7, acc, state, &topo_w)
			       : eval_v7s_with_topo(&net->v7s, net->ft_i8_ready ? net->ft_i8.v7s : nullptr,
						    net->psqt_t.v7, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		return net->arch == NNUE_ARCH_V6
			       ? eval_v6_with_topo(&net->v6, net->ft_i8_ready ? net->ft_i8.v6 : nullptr,
						   net->psqt_t.v6, acc, state, &topo_w)
			       : eval_v6s_with_topo(&net->v6s, net->ft_i8_ready ? net->ft_i8.v6s : nullptr,
						    net->psqt_t.v6, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V5 || net->arch == NNUE_ARCH_V5S) {
		struct nnue_v5_topo topo_w = compute_v5_topo_state(state);
		return net->arch == NNUE_ARCH_V5
			       ? eval_v5_with_topo(&net->v5, acc, state, &topo_w)
			       : eval_v5s_with_topo(&net->v5s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V4)
		return eval_v4_from_acc(&net->v4, acc, state);
	if (net->arch == NNUE_ARCH_V3)
		return eval_local_pairwise_from_acc(net, acc, state, &net->v3.stacks[nnue_bucket(state)]);
	if (net->arch == NNUE_ARCH_V2)
		return eval_local_pairwise_from_acc(net, acc, state, &net->v2.stacks[nnue_bucket(state)]);
	return eval_v1_from_acc(&net->v1, acc, state);
}
#elif defined(__AVX2__)
static inline i32 hsum_epi32_avx2(__m256i v)
{
	__m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
	s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
	return _mm_cvtsi128_si32(s);
}

static inline void pairwise_i16_avx2(i16 *dst, const i16 *full, i32 pair_out)
{
	const __m256i zero = _mm256_setzero_si256();
	const __m256i qa = _mm256_set1_epi16((i16)NNUE_QA);

	for (i32 i = 0; i < pair_out; i += 16) {
		__m256i lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + i)), zero), qa);
		__m256i hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + pair_out + i)), zero), qa);
		_mm256_storeu_si256((__m256i *)(dst + i), _mm256_mullo_epi16(lo, hi));
	}
}

static inline void pairwise_u8_avx2(u8 *dst, const i16 *full, i32 pair_out)
{
	const __m256i zero = _mm256_setzero_si256();
	const __m256i qa = _mm256_set1_epi16((i16)NNUE_QA);

	for (i32 i = 0; i < pair_out; i += 32) {
		__m256i lo0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + i)), zero), qa);
		__m256i hi0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + pair_out + i)), zero), qa);
		__m256i lo1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + i + 16)), zero), qa);
		__m256i hi1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(full + pair_out + i + 16)), zero), qa);
		__m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(lo0, hi0), 7);
		__m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(lo1, hi1), 7);
		_mm256_storeu_si256((__m256i *)(dst + i), _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8));
	}
}

static inline i32 dot_i16_i8_avx2(const i16 *in, const i8 *w, i32 len)
{
	__m256i sum = _mm256_setzero_si256();
	for (i32 i = 0; i < len; i += 16)
		sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_load_si256((const __m256i *)(in + i)),
							      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + i)))));
	return hsum_epi32_avx2(sum);
}

static inline i32 dot_u8_i8_avx2(const u8 *in, const i8 *w, i32 len)
{
	const __m256i ones = _mm256_set1_epi16(1);
	__m256i sum = _mm256_setzero_si256();
	for (i32 i = 0; i < len; i += 32) {
		__m256i prod = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(in + i)),
						    _mm256_loadu_si256((const __m256i *)(w + i)));
		sum = _mm256_add_epi32(sum, _mm256_madd_epi16(prod, ones));
	}
	return hsum_epi32_avx2(sum);
}

static i32 eval_v1_from_acc_avx2(const struct nnue_v1_data *v1, const struct nnue_accumulator *acc,
				 const struct gamestate *state)
{
	const struct nnue_layer_stack *s = &v1->stacks[nnue_bucket(state)];
	const __m256i zero = _mm256_setzero_si256();
	const __m256i qa = _mm256_set1_epi16((i16)NNUE_QA);
	alignas(32) i16 a0[NNUE_L1_IN];
	alignas(32) i16 h1[NNUE_L1_SIZE];
	alignas(32) i16 h2[NNUE_L2_SIZE];

	for (int p = 0; p < 2; p++) {
		i16 *dst = a0 + p * NNUE_FT_SIZE;
		for (i32 i = 0; i < NNUE_FT_SIZE; i += 16) {
			__m256i x = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i *)(acc->v[p] + i)), zero), qa);
			_mm256_storeu_si256((__m256i *)(dst + i), _mm256_mullo_epi16(x, x));
		}
	}
	for (i32 j = 0; j < NNUE_L1_SIZE; j++)
		h1[j] = (i16)clamp_i32((s->l1_bias[j] + dot_i16_i8_avx2(a0, s->l1_weight[j], NNUE_L1_IN)) / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2[j] = (i16)clamp_i32((s->l2_bias[j] + dot_i16_i8_avx2(h1, s->l2_weight[j], NNUE_L1_SIZE)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_i16_i8_avx2(h2, s->l3_weight, NNUE_L2_SIZE);
	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_pairwise_stack_avx2(const struct nnue_v2_layer_stack *s, const i16 a0[NNUE_V2_L1_IN])
{
	alignas(32) i16 h1[NNUE_L1_SIZE];
	alignas(32) i16 h2[NNUE_L2_SIZE];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 16) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 3] + i)))));
		}
		h1[j + 0] = (i16)clamp_i32((s->l1_bias[j + 0] + hsum_epi32_avx2(s0)) / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
		h1[j + 1] = (i16)clamp_i32((s->l1_bias[j + 1] + hsum_epi32_avx2(s1)) / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
		h1[j + 2] = (i16)clamp_i32((s->l1_bias[j + 2] + hsum_epi32_avx2(s2)) / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
		h1[j + 3] = (i16)clamp_i32((s->l1_bias[j + 3] + hsum_epi32_avx2(s3)) / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2[j] = (i16)clamp_i32((s->l2_bias[j] + dot_i16_i8_avx2(h1, s->l2_weight[j], NNUE_L1_SIZE)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_i16_i8_avx2(h2, s->l3_weight, NNUE_L2_SIZE);
	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v4_head_avx2(const struct nnue_v4_layer_stack *s, const i16 a0[NNUE_V4_L1_IN],
			     i32 psqt_diff)
{
	alignas(32) i16 h1_cat[NNUE_V4_L2_IN];
	alignas(32) i16 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V4_L1_IN; i += 16) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 3] + i)))));
		}
		i32 sums[4] = {
			s->l1_bias[j + 0] + hsum_epi32_avx2(s0),
			s->l1_bias[j + 1] + hsum_epi32_avx2(s1),
			s->l1_bias[j + 2] + hsum_epi32_avx2(s2),
			s->l1_bias[j + 3] + hsum_epi32_avx2(s3),
		};
		for (int k = 0; k < 4; k++) {
			i16 v = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
			h1_cat[j + k] = v;
			h1_cat[NNUE_L1_SIZE + j + k] = (i16)(((i32)v * (i32)v) / NNUE_QA);
			h2_cat[j + k] = v;
		}
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2_cat[NNUE_L1_SIZE + j] = (i16)clamp_i32((s->l2_bias[j] + dot_i16_i8_avx2(h1_cat, s->l2_weight[j], NNUE_V4_L2_IN)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_i16_i8_avx2(h2_cat, s->l3_weight, NNUE_V4_L3_IN);
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v5s_head_avx2(const struct nnue_v5s_layer_stack *s, const i16 a0[NNUE_V2_L1_IN],
			      i32 psqt_diff)
{
	alignas(32) i16 h1_cat[NNUE_V4_L2_IN];
	alignas(32) i16 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 16) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 0] + i)))));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 1] + i)))));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 2] + i)))));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(in, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(s->l1_weight[j + 3] + i)))));
		}
		i32 sums[4] = {
			s->l1_bias[j + 0] + hsum_epi32_avx2(s0),
			s->l1_bias[j + 1] + hsum_epi32_avx2(s1),
			s->l1_bias[j + 2] + hsum_epi32_avx2(s2),
			s->l1_bias[j + 3] + hsum_epi32_avx2(s3),
		};
		for (int k = 0; k < 4; k++) {
			i16 v = (i16)clamp_i32(sums[k] / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
			h1_cat[j + k] = v;
			h1_cat[NNUE_L1_SIZE + j + k] = (i16)(((i32)v * (i32)v) / NNUE_QA);
			h2_cat[j + k] = v;
		}
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2_cat[NNUE_L1_SIZE + j] = (i16)clamp_i32((s->l2_bias[j] + dot_i16_i8_avx2(h1_cat, s->l2_weight[j], NNUE_V4_L2_IN)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_i16_i8_avx2(h2_cat, s->l3_weight, NNUE_V4_L3_IN);
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8_head_avx2(const struct nnue_v4_layer_stack *s, const u8 a0[NNUE_V4_L1_IN],
			     i32 psqt_diff)
{
	const __m256i ones = _mm256_set1_epi16(1);
	alignas(32) u8 h1_cat[NNUE_V4_L2_IN];
	alignas(32) u8 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V4_L1_IN; i += 32) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i))), ones));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i))), ones));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i))), ones));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i))), ones));
		}
		i32 sums[4] = {
			s->l1_bias[j + 0] + hsum_epi32_avx2(s0),
			s->l1_bias[j + 1] + hsum_epi32_avx2(s1),
			s->l1_bias[j + 2] + hsum_epi32_avx2(s2),
			s->l1_bias[j + 3] + hsum_epi32_avx2(s3),
		};
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2_cat[NNUE_L1_SIZE + j] = (u8)clamp_i32((s->l2_bias[j] + dot_u8_i8_avx2(h1_cat, s->l2_weight[j], NNUE_V4_L2_IN)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_u8_i8_avx2(h2_cat, s->l3_weight, NNUE_V4_L3_IN);
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8s_head_avx2(const struct nnue_v5s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
			      i32 psqt_diff)
{
	const __m256i ones = _mm256_set1_epi16(1);
	alignas(32) u8 h1_cat[NNUE_V4_L2_IN];
	alignas(32) u8 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 32) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i))), ones));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i))), ones));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i))), ones));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i))), ones));
		}
		i32 sums[4] = {
			s->l1_bias[j + 0] + hsum_epi32_avx2(s0),
			s->l1_bias[j + 1] + hsum_epi32_avx2(s1),
			s->l1_bias[j + 2] + hsum_epi32_avx2(s2),
			s->l1_bias[j + 3] + hsum_epi32_avx2(s3),
		};
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++)
		h2_cat[NNUE_L1_SIZE + j] = (u8)clamp_i32((s->l2_bias[j] + dot_u8_i8_avx2(h1_cat, s->l2_weight[j], NNUE_V4_L2_IN)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_u8_i8_avx2(h2_cat, s->l3_weight, NNUE_V4_L3_IN);
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_local_pairwise_avx2(const struct nnue_net *net, const struct nnue_accumulator *acc,
				    const struct gamestate *state, const struct nnue_v2_layer_stack *s)
{
	alignas(32) i16 a0[NNUE_V2_L1_IN];
	struct nnue_v3_topo topo_w = { 0 };
	bool is_v3 = net->arch == NNUE_ARCH_V3;

	if (is_v3)
		topo_w = compute_v3_topo(state, &state->white, &state->black);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V3_MAX_LOCAL_ACTIVE];
		size_t n_local;

		if (is_v3) {
			struct nnue_v3_topo tp = p == 0 ? topo_w : swap_topo(&topo_w);
			n_local = extract_v3_local_with_topo(state, p, &tp, local);
		} else {
			n_local = nnue_extract_v2_local_features(state, p, local);
		}
		apply_ft_deltas(net, full, acc->v[p], nullptr, 0, local, n_local);
		pairwise_i16_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_pairwise_stack_avx2(s, a0);
}

static i32 eval_v4_avx2(const struct nnue_v4_data *v4, const struct nnue_accumulator *acc,
			const struct gamestate *state)
{
	i32 bucket = nnue_bucket(state);
	struct nnue_v3_topo topo_w = compute_v3_topo(state, &state->white, &state->black);
	alignas(32) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V4_MAX_LOCAL_ACTIVE];
		struct nnue_v3_topo tp = p == 0 ? topo_w : swap_topo(&topo_w);
		size_t n_local = extract_v4_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v4->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v4->psqt_weight[local[k]][bucket];
		pairwise_i16_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v4_head_avx2(&v4->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5_with_topo(const struct nnue_v5_data *v5, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	alignas(32) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v5->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5->psqt_weight[local[k]][bucket];
		pairwise_i16_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v4_head_avx2(&v5->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5s_with_topo(const struct nnue_v5s_data *v5s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	alignas(32) i16 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_raw(v5s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5s->psqt_weight[local[k]][bucket];
		pairwise_i16_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v5s_head_avx2(&v5s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6_with_topo(const struct nnue_v6_data *v6,
			     const i8 ft_i8[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const i32 psqt_t[NNUE_V6_NUM_BUCKETS][NNUE_V6_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		if (ft_i8)
			apply_ft_deltas_384_i8_raw(ft_i8, full, acc->v4[p], nullptr, 0, local, n_local);
		else
			apply_ft_deltas_384_raw(v6->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_i16_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v4_head_avx2(&v6->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6s_with_topo(const struct nnue_v6s_data *v6s,
			      const i8 ft_i8[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			      const i32 psqt_t[NNUE_V6_NUM_BUCKETS][NNUE_V6_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) i16 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		if (ft_i8)
			apply_ft_deltas_256_i8_raw(ft_i8, full, acc->v[p], nullptr, 0, local, n_local);
		else
			apply_ft_deltas_256_raw(v6s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_i16_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v5s_head_avx2(&v6s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7_with_topo(const struct nnue_v7_data *v7,
			     const i8 ft_i8[NNUE_V7_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) i16 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		if (ft_i8)
			apply_ft_deltas_384_i8_raw(ft_i8, full, acc->v4[p], nullptr, 0, local, n_local);
		else
			apply_ft_deltas_384_raw(v7->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_i16_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v4_head_avx2(&v7->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7s_with_topo(const struct nnue_v7s_data *v7s,
			      const i8 ft_i8[NNUE_V7_NUM_FEATURES][NNUE_FT_SIZE],
			      const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) i16 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		if (ft_i8)
			apply_ft_deltas_256_i8_raw(ft_i8, full, acc->v[p], nullptr, 0, local, n_local);
		else
			apply_ft_deltas_256_raw(v7s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_i16_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v5s_head_avx2(&v7s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v8_with_topo(const struct nnue_v8_data *v8,
			     const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) u8 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_i8_raw(v8->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v8_head_avx2(&v8->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v8s_with_topo(const struct nnue_v8s_data *v8s,
			      const i32 psqt_t[NNUE_V7_NUM_BUCKETS][NNUE_V7_NUM_FEATURES],
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	const i32 *pt = psqt_t[bucket];
	alignas(32) u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(v8s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v8s_head_avx2(&v8s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const struct nnue_v4_layer_stack *stack,
			     const i32 *pt, i32 bucket,
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	alignas(32) u8 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_i8_raw(ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V4_PAIR_OUT, full, NNUE_V4_PAIR_OUT);
	}
	return eval_v8_head_avx2(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			      const struct nnue_v5s_layer_stack *stack,
			      const i32 *pt, i32 bucket,
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	alignas(32) u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v8s_head_avx2(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v11s_head_avx2(const struct nnue_v11s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
			       i32 psqt_diff)
{
	const __m256i ones = _mm256_set1_epi16(1);
	alignas(32) u8 h1_cat[NNUE_V11_L2_IN];
	alignas(32) u8 h2_cat[NNUE_V11_L3_IN];

	for (i32 j = 0; j < NNUE_V11_L1_SIZE; j += 4) {
		__m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
		__m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
		for (i32 i = 0; i < NNUE_V2_L1_IN; i += 32) {
			__m256i in = _mm256_load_si256((const __m256i *)(a0 + i));
			s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 0] + i))), ones));
			s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 1] + i))), ones));
			s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 2] + i))), ones));
			s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_loadu_si256((const __m256i *)(s->l1_weight[j + 3] + i))), ones));
		}
		i32 sums[4] = {
			s->l1_bias[j + 0] + hsum_epi32_avx2(s0),
			s->l1_bias[j + 1] + hsum_epi32_avx2(s1),
			s->l1_bias[j + 2] + hsum_epi32_avx2(s2),
			s->l1_bias[j + 3] + hsum_epi32_avx2(s3),
		};
		for (int k = 0; k < 4; k++) {
			i32 v = clamp_i32(sums[k] / NNUE_QB, 0, NNUE_QA);
			h1_cat[j + k] = (u8)v;
			h1_cat[NNUE_V11_L1_SIZE + j + k] = (u8)((v * v) / NNUE_QA);
			h2_cat[j + k] = (u8)v;
		}
	}
	for (i32 j = 0; j < NNUE_V11_L2_SIZE; j++)
		h2_cat[NNUE_V11_L1_SIZE + j] = (u8)clamp_i32((s->l2_bias[j] + dot_u8_i8_avx2(h1_cat, s->l2_weight[j], NNUE_V11_L2_IN)) / NNUE_QB, 0, NNUE_QA);
	i32 sum = s->l3_bias + dot_u8_i8_avx2(h2_cat, s->l3_weight, NNUE_V11_L3_IN);
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v11s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			       const struct nnue_v11s_layer_stack *stack,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	alignas(32) u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v11s_head_avx2(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v12s_with_topo(const i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v5s_layer_stack *stack,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v12_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	(void)ft_le63;
	alignas(32) u8 a0[NNUE_V2_L1_IN];
	struct nnue_v12_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v12_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V12_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v12_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	i32 pdiff = (psqt_sum[0] - psqt_sum[1]) / 2;
	return stack64 ? eval_v11s_head_avx2(stack64, a0, pdiff)
		       : eval_v8s_head_avx2(stack, a0, pdiff);
}

static i32 eval_v15s_with_topo(const i8 ft_weight[NNUE_V15_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v15_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	(void)ft_le63;
	alignas(32) u8 a0[NNUE_V2_L1_IN];
	struct nnue_v15_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v15_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V15_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v15_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];
		pairwise_u8_avx2(a0 + p * NNUE_V2_PAIR_OUT, full, NNUE_V2_PAIR_OUT);
	}
	return eval_v11s_head_avx2(stack64, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

i32 nnue_eval_from_acc(const struct nnue_net *net, const struct nnue_accumulator *acc,
		       const struct gamestate *state)
{
	if (net->arch == NNUE_ARCH_V15S) {
		struct nnue_v15_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_v15_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v15s_with_topo(net->v15s.ft_weight, net->v12_ft_le63,
					   &net->v15s.stacks[bucket],
					   net->psqt_t.v15[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V14S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v14s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v14s.stacks[bucket],
					   net->psqt_t.v14[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V13S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v13s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v13s.stacks[bucket],
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V12S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v12s.ft_weight, net->v12_ft_le63,
					   &net->v12s.stacks[bucket], nullptr,
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V11S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v11s_with_topo(net->v11s.ft_weight, &net->v11s.stacks[bucket],
					   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V10
			       ? eval_v9_with_topo(net->v10.ft_weight, &net->v10.stacks[bucket],
						   net->psqt_t.v10[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v10s.ft_weight, &net->v10s.stacks[bucket],
						    net->psqt_t.v10[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V9
			       ? eval_v9_with_topo(net->v9.ft_weight, &net->v9.stacks[bucket],
						   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v9s.ft_weight, &net->v9s.stacks[bucket],
						    net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V8
			       ? eval_v8_with_topo(&net->v8, net->psqt_t.v7, acc, state, &topo_w)
			       : eval_v8s_with_topo(&net->v8s, net->psqt_t.v7, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V7
			       ? eval_v7_with_topo(&net->v7, net->ft_i8_ready ? net->ft_i8.v7 : nullptr,
						   net->psqt_t.v7, acc, state, &topo_w)
			       : eval_v7s_with_topo(&net->v7s, net->ft_i8_ready ? net->ft_i8.v7s : nullptr,
						    net->psqt_t.v7, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		return net->arch == NNUE_ARCH_V6
			       ? eval_v6_with_topo(&net->v6, net->ft_i8_ready ? net->ft_i8.v6 : nullptr,
						   net->psqt_t.v6, acc, state, &topo_w)
			       : eval_v6s_with_topo(&net->v6s, net->ft_i8_ready ? net->ft_i8.v6s : nullptr,
						    net->psqt_t.v6, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V5 || net->arch == NNUE_ARCH_V5S) {
		struct nnue_v5_topo topo_w = compute_v5_topo_state(state);
		return net->arch == NNUE_ARCH_V5
			       ? eval_v5_with_topo(&net->v5, acc, state, &topo_w)
			       : eval_v5s_with_topo(&net->v5s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V4)
		return eval_v4_avx2(&net->v4, acc, state);
	if (net->arch == NNUE_ARCH_V3)
		return eval_local_pairwise_avx2(net, acc, state, &net->v3.stacks[nnue_bucket(state)]);
	if (net->arch == NNUE_ARCH_V2)
		return eval_local_pairwise_avx2(net, acc, state, &net->v2.stacks[nnue_bucket(state)]);
	return eval_v1_from_acc_avx2(&net->v1, acc, state);
}
#else
static i32 eval_v1_scalar(const struct nnue_v1_data *v1, const struct nnue_accumulator *acc,
			  const struct gamestate *state)
{
	const struct nnue_layer_stack *s = &v1->stacks[nnue_bucket(state)];
	i32 a0[NNUE_L1_IN];
	i32 h1[NNUE_L1_SIZE];
	i32 h2[NNUE_L2_SIZE];

	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		i32 w = clamp_i32((i32)acc->v[0][i], 0, NNUE_QA);
		i32 b = clamp_i32((i32)acc->v[1][i], 0, NNUE_QA);

		a0[i] = w * w;
		a0[NNUE_FT_SIZE + i] = b * b;
	}

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];

		for (i32 i = 0; i < NNUE_L1_IN; i++)
			sum += a0[i] * (i32)s->l1_weight[j][i];

		h1[j] = clamp_i32(sum / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	}

	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];

		for (i32 i = 0; i < NNUE_L1_SIZE; i++)
			sum += h1[i] * (i32)s->l2_weight[j][i];

		h2[j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}

	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_L2_SIZE; i++)
		sum += h2[i] * (i32)s->l3_weight[i];

	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_local_pairwise_scalar(const struct nnue_net *net, const struct nnue_accumulator *acc,
				      const struct gamestate *state, const struct nnue_v2_layer_stack *s)
{
	i32 a0[NNUE_V2_L1_IN];
	i32 h1[NNUE_L1_SIZE];
	i32 h2[NNUE_L2_SIZE];

	struct nnue_v3_topo topo_w = { 0 };
	if (net->arch == NNUE_ARCH_V3)
		topo_w = compute_v3_topo(state, &state->white, &state->black);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V3_MAX_LOCAL_ACTIVE];
		size_t n_local;

		if (net->arch == NNUE_ARCH_V3) {
			struct nnue_v3_topo tp = p == 0 ? topo_w
							: (struct nnue_v3_topo){
								  .us_reach = topo_w.them_reach,
								  .them_reach = topo_w.us_reach,
								  .us_vor = topo_w.them_vor,
								  .them_vor = topo_w.us_vor,
								  .separated = topo_w.separated,
							  };
			n_local = extract_v3_local_with_topo(state, p, &tp, local);
		} else {
			n_local = nnue_extract_v2_local_features(state, p, local);
		}

		apply_ft_deltas(net, full, acc->v[p], nullptr, 0, local, n_local);
		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V2_PAIR_OUT + i] = lo * hi;
		}
	}

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];

		for (i32 i = 0; i < NNUE_V2_L1_IN; i++)
			sum += a0[i] * (i32)s->l1_weight[j][i];

		h1[j] = clamp_i32(sum / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
	}

	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];

		for (i32 i = 0; i < NNUE_L1_SIZE; i++)
			sum += h1[i] * (i32)s->l2_weight[j][i];

		h2[j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}

	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_L2_SIZE; i++)
		sum += h2[i] * (i32)s->l3_weight[i];

	return (i32)(((i64)sum * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v4_head_scalar(const struct nnue_v4_layer_stack *s, const i32 a0[NNUE_V4_L1_IN],
				 i32 psqt_diff)
{
	i32 h1_cat[NNUE_V4_L2_IN];
	i32 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];

		for (i32 i = 0; i < NNUE_V4_L1_IN; i++)
			sum += a0[i] * (i32)s->l1_weight[j][i];

		i32 v = clamp_i32(sum / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
		h1_cat[j] = v;
		h1_cat[NNUE_L1_SIZE + j] = (v * v) / NNUE_QA;
		h2_cat[j] = v;
	}

	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];

		for (i32 i = 0; i < NNUE_V4_L2_IN; i++)
			sum += h1_cat[i] * (i32)s->l2_weight[j][i];

		h2_cat[NNUE_L1_SIZE + j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}

	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_V4_L3_IN; i++)
		sum += h2_cat[i] * (i32)s->l3_weight[i];

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v5s_head_scalar(const struct nnue_v5s_layer_stack *s, const i32 a0[NNUE_V2_L1_IN],
				  i32 psqt_diff)
{
	i32 h1_cat[NNUE_V4_L2_IN];
	i32 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];

		for (i32 i = 0; i < NNUE_V2_L1_IN; i++)
			sum += a0[i] * (i32)s->l1_weight[j][i];

		i32 v = clamp_i32(sum / (NNUE_QA * NNUE_QB), 0, NNUE_QA);
		h1_cat[j] = v;
		h1_cat[NNUE_L1_SIZE + j] = (v * v) / NNUE_QA;
		h2_cat[j] = v;
	}

	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];

		for (i32 i = 0; i < NNUE_V4_L2_IN; i++)
			sum += h1_cat[i] * (i32)s->l2_weight[j][i];

		h2_cat[NNUE_L1_SIZE + j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}

	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_V4_L3_IN; i++)
		sum += h2_cat[i] * (i32)s->l3_weight[i];

	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v4_scalar(const struct nnue_v4_data *v4, const struct nnue_accumulator *acc,
			  const struct gamestate *state)
{
	i32 bucket = nnue_bucket(state);
	i32 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };
	struct nnue_v3_topo topo_w = compute_v3_topo(state, &state->white, &state->black);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V4_MAX_LOCAL_ACTIVE];
		struct nnue_v3_topo tp = p == 0 ? topo_w : swap_topo(&topo_w);
		size_t n_local = extract_v4_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v4->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v4->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V4_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v4_head_scalar(&v4->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5_with_topo(const struct nnue_v5_data *v5, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	i32 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v5->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V4_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v4_head_scalar(&v5->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v5s_with_topo(const struct nnue_v5s_data *v5s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v5_topo *topo_w)
{
	i32 bucket = nnue_bucket(state);
	i32 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
		struct nnue_v5_topo tp = p == 0 ? *topo_w : swap_v5_topo(topo_w);
		size_t n_local = extract_v5_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_raw(v5s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v5s->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V2_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v5s_head_scalar(&v5s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6_with_topo(const struct nnue_v6_data *v6, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	i32 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v6->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v6->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V4_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v4_head_scalar(&v6->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v6s_with_topo(const struct nnue_v6s_data *v6s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	i32 bucket = nnue_v6_bucket(state, topo_w->tv_separated);
	i32 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_raw(v6s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v6s->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V2_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v5s_head_scalar(&v6s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7_with_topo(const struct nnue_v7_data *v7, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	i32 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_raw(v7->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v7->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V4_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v4_head_scalar(&v7->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v7s_with_topo(const struct nnue_v7s_data *v7s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	i32 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_raw(v7s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v7s->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);

			a0[p * NNUE_V2_PAIR_OUT + i] = lo * hi;
		}
	}

	return eval_v5s_head_scalar(&v7s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v8_head_scalar(const struct nnue_v4_layer_stack *s, const u8 a0[NNUE_V4_L1_IN],
				 i32 psqt_diff)
{
	i32 h1_cat[NNUE_V4_L2_IN];
	i32 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];
		for (i32 i = 0; i < NNUE_V4_L1_IN; i++)
			sum += (i32)a0[i] * (i32)s->l1_weight[j][i];
		i32 v = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
		h1_cat[j] = v;
		h1_cat[NNUE_L1_SIZE + j] = (v * v) / NNUE_QA;
		h2_cat[j] = v;
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];
		for (i32 i = 0; i < NNUE_V4_L2_IN; i++)
			sum += h1_cat[i] * (i32)s->l2_weight[j][i];
		h2_cat[NNUE_L1_SIZE + j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}
	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_V4_L3_IN; i++)
		sum += h2_cat[i] * (i32)s->l3_weight[i];
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8s_head_scalar(const struct nnue_v5s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
				  i32 psqt_diff)
{
	i32 h1_cat[NNUE_V4_L2_IN];
	i32 h2_cat[NNUE_V4_L3_IN];

	for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];
		for (i32 i = 0; i < NNUE_V2_L1_IN; i++)
			sum += (i32)a0[i] * (i32)s->l1_weight[j][i];
		i32 v = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
		h1_cat[j] = v;
		h1_cat[NNUE_L1_SIZE + j] = (v * v) / NNUE_QA;
		h2_cat[j] = v;
	}
	for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];
		for (i32 i = 0; i < NNUE_V4_L2_IN; i++)
			sum += h1_cat[i] * (i32)s->l2_weight[j][i];
		h2_cat[NNUE_L1_SIZE + j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}
	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_V4_L3_IN; i++)
		sum += h2_cat[i] * (i32)s->l3_weight[i];
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v8_with_topo(const struct nnue_v8_data *v8, const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	u8 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_i8_raw(v8->ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v8->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V4_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v8_head_scalar(&v8->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v8s_with_topo(const struct nnue_v8s_data *v8s, const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v7_topo *topo_w)
{
	i32 bucket = nnue_v7_bucket(state, topo_w->v6.tv_separated);
	u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
		struct nnue_v7_topo tp = p == 0 ? *topo_w : swap_v7_topo(topo_w);
		size_t n_local = extract_v7_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(v8s->ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += v8s->psqt_weight[local[k]][bucket];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V2_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v8s_head_scalar(&v8s->stacks[bucket], a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_V4_FT_SIZE],
			     const struct nnue_v4_layer_stack *stack,
			     const i32 *pt, i32 bucket,
			     const struct nnue_accumulator *acc,
			     const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	u8 a0[NNUE_V4_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_V4_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_384_i8_raw(ft_weight, full, acc->v4[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];

		for (i32 i = 0; i < NNUE_V4_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V4_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V4_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v8_head_scalar(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v9s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			      const struct nnue_v5s_layer_stack *stack,
			      const i32 *pt, i32 bucket,
			      const struct nnue_accumulator *acc,
			      const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V2_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v8s_head_scalar(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v11s_head_scalar(const struct nnue_v11s_layer_stack *s, const u8 a0[NNUE_V2_L1_IN],
				 i32 psqt_diff)
{
	i32 h1_cat[NNUE_V11_L2_IN];
	i32 h2_cat[NNUE_V11_L3_IN];

	for (i32 j = 0; j < NNUE_V11_L1_SIZE; j++) {
		i32 sum = s->l1_bias[j];
		for (i32 i = 0; i < NNUE_V2_L1_IN; i++)
			sum += (i32)a0[i] * (i32)s->l1_weight[j][i];
		i32 v = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
		h1_cat[j] = v;
		h1_cat[NNUE_V11_L1_SIZE + j] = (v * v) / NNUE_QA;
		h2_cat[j] = v;
	}
	for (i32 j = 0; j < NNUE_V11_L2_SIZE; j++) {
		i32 sum = s->l2_bias[j];
		for (i32 i = 0; i < NNUE_V11_L2_IN; i++)
			sum += h1_cat[i] * (i32)s->l2_weight[j][i];
		h2_cat[NNUE_V11_L1_SIZE + j] = clamp_i32(sum / NNUE_QB, 0, NNUE_QA);
	}
	i32 sum = s->l3_bias;
	for (i32 i = 0; i < NNUE_V11_L3_IN; i++)
		sum += h2_cat[i] * (i32)s->l3_weight[i];
	return (i32)(((i64)(sum + psqt_diff) * (i64)NNUE_EVAL_SCALE) / (i64)(NNUE_QA * NNUE_QB));
}

static i32 eval_v11s_with_topo(const i8 ft_weight[NNUE_V6_NUM_FEATURES][NNUE_FT_SIZE],
			       const struct nnue_v11s_layer_stack *stack,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w)
{
	u8 a0[NNUE_V2_L1_IN];
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		size_t n_local = extract_v6_local_with_topo(state, p, &tp, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V2_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v11s_head_scalar(stack, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

static i32 eval_v12s_with_topo(const i8 ft_weight[NNUE_V12_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v5s_layer_stack *stack,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v12_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	(void)ft_le63;
	u8 a0[NNUE_V2_L1_IN];
	struct nnue_v12_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v12_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V12_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v12_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V2_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	i32 pdiff = (psqt_sum[0] - psqt_sum[1]) / 2;
	return stack64 ? eval_v11s_head_scalar(stack64, a0, pdiff)
		       : eval_v8s_head_scalar(stack, a0, pdiff);
}

static i32 eval_v15s_with_topo(const i8 ft_weight[NNUE_V15_NUM_FEATURES][NNUE_FT_SIZE],
			       bool ft_le63,
			       const struct nnue_v11s_layer_stack *stack64,
			       const i32 *pt, i32 bucket,
			       const struct nnue_accumulator *acc,
			       const struct gamestate *state, const struct nnue_v6_topo *topo_w,
			       const struct nnue_v15_vac *vac,
			       enum square w_tail, enum square b_tail)
{
	(void)ft_le63;
	u8 a0[NNUE_V2_L1_IN];
	struct nnue_v15_rows rows;
	i32 psqt_sum[2] = { acc->psqt[0][bucket], acc->psqt[1][bucket] };

	init_v15_rows(state, vac, &rows);

	for (int p = 0; p < 2; p++) {
		i16 full[NNUE_FT_SIZE];
		i32 local[NNUE_V15_MAX_LOCAL_ACTIVE];
		struct nnue_v6_topo tp = p == 0 ? *topo_w : swap_v6_topo(topo_w);
		enum square u_tail = p == 0 ? w_tail : b_tail;
		enum square t_tail = p == 0 ? b_tail : w_tail;
		size_t n_local = extract_v15_local_with_rows(state, p, &tp, &rows, u_tail, t_tail, local);

		apply_ft_deltas_256_i8_raw(ft_weight, full, acc->v[p], nullptr, 0, local, n_local);
		for (size_t k = 0; k < n_local; k++)
			psqt_sum[p] += pt[local[k]];

		for (i32 i = 0; i < NNUE_V2_PAIR_OUT; i++) {
			i32 lo = clamp_i32((i32)full[i], 0, NNUE_QA);
			i32 hi = clamp_i32((i32)full[NNUE_V2_PAIR_OUT + i], 0, NNUE_QA);
			a0[p * NNUE_V2_PAIR_OUT + i] = (u8)((lo * hi) >> 7);
		}
	}

	return eval_v11s_head_scalar(stack64, a0, (psqt_sum[0] - psqt_sum[1]) / 2);
}

i32 nnue_eval_from_acc(const struct nnue_net *net, const struct nnue_accumulator *acc,
		       const struct gamestate *state)
{
	if (net->arch == NNUE_ARCH_V15S) {
		struct nnue_v15_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_v15_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v15s_with_topo(net->v15s.ft_weight, net->v12_ft_le63,
					   &net->v15s.stacks[bucket],
					   net->psqt_t.v15[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V14S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v14s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v14s.stacks[bucket],
					   net->psqt_t.v14[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V13S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v13s.ft_weight, net->v12_ft_le63,
					   nullptr, &net->v13s.stacks[bucket],
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V12S) {
		struct nnue_v12_vac vac;
		struct nnue_v6_topo topo_w = compute_v6_topo_and_vac_state(state, &vac);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v12s.ft_weight, net->v12_ft_le63,
					   &net->v12s.stacks[bucket], nullptr,
					   net->psqt_t.v12[bucket], bucket, acc, state, &topo_w, &vac,
					   player_tail_sq(&state->white), player_tail_sq(&state->black));
	}
	if (net->arch == NNUE_ARCH_V11S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v11s_with_topo(net->v11s.ft_weight, &net->v11s.stacks[bucket],
					   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V10
			       ? eval_v9_with_topo(net->v10.ft_weight, &net->v10.stacks[bucket],
						   net->psqt_t.v10[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v10s.ft_weight, &net->v10s.stacks[bucket],
						    net->psqt_t.v10[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V9
			       ? eval_v9_with_topo(net->v9.ft_weight, &net->v9.stacks[bucket],
						   net->psqt_t.v6[bucket], bucket, acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v9s.ft_weight, &net->v9s.stacks[bucket],
						    net->psqt_t.v6[bucket], bucket, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V8
			       ? eval_v8_with_topo(&net->v8, acc, state, &topo_w)
			       : eval_v8s_with_topo(&net->v8s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S) {
		struct nnue_v7_topo topo_w = compute_v7_topo_state(state);
		return net->arch == NNUE_ARCH_V7
			       ? eval_v7_with_topo(&net->v7, acc, state, &topo_w)
			       : eval_v7s_with_topo(&net->v7s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S) {
		struct nnue_v6_topo topo_w = compute_v6_topo_state(state);
		return net->arch == NNUE_ARCH_V6
			       ? eval_v6_with_topo(&net->v6, acc, state, &topo_w)
			       : eval_v6s_with_topo(&net->v6s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V5 || net->arch == NNUE_ARCH_V5S) {
		struct nnue_v5_topo topo_w = compute_v5_topo_state(state);
		return net->arch == NNUE_ARCH_V5
			       ? eval_v5_with_topo(&net->v5, acc, state, &topo_w)
			       : eval_v5s_with_topo(&net->v5s, acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V4)
		return eval_v4_scalar(&net->v4, acc, state);
	if (net->arch == NNUE_ARCH_V3)
		return eval_local_pairwise_scalar(net, acc, state, &net->v3.stacks[nnue_bucket(state)]);
	if (net->arch == NNUE_ARCH_V2)
		return eval_local_pairwise_scalar(net, acc, state, &net->v2.stacks[nnue_bucket(state)]);
	return eval_v1_scalar(&net->v1, acc, state);
}
#endif

i32 nnue_eval(const struct nnue_net *net, const struct gamestate *state)
{
	struct nnue_accumulator acc;

	nnue_refresh(net, &acc, state);
	return nnue_eval_from_acc(net, &acc, state);
}

i32 nnue_eval_v5_with_vacate(const struct nnue_net *net, const struct gamestate *state,
			     const u8 vacate[SQUARE_NB], enum square w_tail, enum square b_tail)
{
	struct nnue_accumulator acc;
	if (net->arch == NNUE_ARCH_V15S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
		struct nnue_v15_vac vac;
		nnue_refresh_v12_with_tails(net, &acc, state, w_tail, b_tail);
		compute_v15_vac_from_array(state, vacate, &vac);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return eval_v15s_with_topo(net->v15s.ft_weight, net->v12_ft_le63,
					   &net->v15s.stacks[bucket],
					   net->psqt_t.v15[bucket], bucket, &acc, state, &topo_w, &vac,
					   w_tail, b_tail);
	}
	if (net->arch == NNUE_ARCH_V12S || net->arch == NNUE_ARCH_V13S || net->arch == NNUE_ARCH_V14S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
		struct nnue_v12_vac vac;
		nnue_refresh_v12_with_tails(net, &acc, state, w_tail, b_tail);
		compute_v12_vac_from_array(state, vacate, &vac);
		if (net->arch == NNUE_ARCH_V14S) {
			i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
			return eval_v12s_with_topo(net->v14s.ft_weight, net->v12_ft_le63,
						   nullptr, &net->v14s.stacks[bucket],
						   net->psqt_t.v14[bucket], bucket, &acc, state, &topo_w, &vac,
						   w_tail, b_tail);
		}
		if (net->arch == NNUE_ARCH_V13S) {
			i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
			return eval_v12s_with_topo(net->v13s.ft_weight, net->v12_ft_le63,
						   nullptr, &net->v13s.stacks[bucket],
						   net->psqt_t.v12[bucket], bucket, &acc, state, &topo_w, &vac,
						   w_tail, b_tail);
		}
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v12s_with_topo(net->v12s.ft_weight, net->v12_ft_le63,
					   &net->v12s.stacks[bucket], nullptr,
					   net->psqt_t.v12[bucket], bucket, &acc, state, &topo_w, &vac,
					   w_tail, b_tail);
	}
	nnue_refresh(net, &acc, state);

	if (net->arch == NNUE_ARCH_V11S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return eval_v11s_with_topo(net->v11s.ft_weight, &net->v11s.stacks[bucket],
					   net->psqt_t.v6[bucket], bucket, &acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
		i32 bucket = nnue_v10_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V10
			       ? eval_v9_with_topo(net->v10.ft_weight, &net->v10.stacks[bucket],
						   net->psqt_t.v10[bucket], bucket, &acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v10s.ft_weight, &net->v10s.stacks[bucket],
						    net->psqt_t.v10[bucket], bucket, &acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
		i32 bucket = nnue_v6_bucket(state, topo_w.tv_separated);
		return net->arch == NNUE_ARCH_V9
			       ? eval_v9_with_topo(net->v9.ft_weight, &net->v9.stacks[bucket],
						   net->psqt_t.v6[bucket], bucket, &acc, state, &topo_w)
			       : eval_v9s_with_topo(net->v9s.ft_weight, &net->v9s.stacks[bucket],
						    net->psqt_t.v6[bucket], bucket, &acc, state, &topo_w);
	}
	if (net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S) {
		struct nnue_v7_topo topo_w = compute_v7_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || defined(__AVX2__)
		return net->arch == NNUE_ARCH_V8
			       ? eval_v8_with_topo(&net->v8, net->psqt_t.v7, &acc, state, &topo_w)
			       : eval_v8s_with_topo(&net->v8s, net->psqt_t.v7, &acc, state, &topo_w);
#else
		return net->arch == NNUE_ARCH_V8
			       ? eval_v8_with_topo(&net->v8, &acc, state, &topo_w)
			       : eval_v8s_with_topo(&net->v8s, &acc, state, &topo_w);
#endif
	}
	if (net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S) {
		struct nnue_v7_topo topo_w = compute_v7_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || defined(__AVX2__)
		return net->arch == NNUE_ARCH_V7
			       ? eval_v7_with_topo(&net->v7, net->ft_i8_ready ? net->ft_i8.v7 : nullptr,
						   net->psqt_t.v7, &acc, state, &topo_w)
			       : eval_v7s_with_topo(&net->v7s, net->ft_i8_ready ? net->ft_i8.v7s : nullptr,
						    net->psqt_t.v7, &acc, state, &topo_w);
#else
		return net->arch == NNUE_ARCH_V7
			       ? eval_v7_with_topo(&net->v7, &acc, state, &topo_w)
			       : eval_v7s_with_topo(&net->v7s, &acc, state, &topo_w);
#endif
	}
	if (net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S) {
		struct nnue_v6_topo topo_w = compute_v6_topo(state, &state->white, &state->black,
							     vacate, w_tail, b_tail);
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || defined(__AVX2__)
		return net->arch == NNUE_ARCH_V6
			       ? eval_v6_with_topo(&net->v6, net->ft_i8_ready ? net->ft_i8.v6 : nullptr,
						   net->psqt_t.v6, &acc, state, &topo_w)
			       : eval_v6s_with_topo(&net->v6s, net->ft_i8_ready ? net->ft_i8.v6s : nullptr,
						    net->psqt_t.v6, &acc, state, &topo_w);
#else
		return net->arch == NNUE_ARCH_V6
			       ? eval_v6_with_topo(&net->v6, &acc, state, &topo_w)
			       : eval_v6s_with_topo(&net->v6s, &acc, state, &topo_w);
#endif
	}

	struct nnue_v5_topo topo_w = compute_v5_topo(state, &state->white, &state->black,
						     vacate, w_tail, b_tail);

	if (net->arch == NNUE_ARCH_V5)
		return eval_v5_with_topo(&net->v5, &acc, state, &topo_w);
	return eval_v5s_with_topo(&net->v5s, &acc, state, &topo_w);
}

struct nnue_net *nnue_alloc(void)
{
	size_t sz = (sizeof(struct nnue_net) + 63u) & ~(size_t)63u;
	struct nnue_net *net = aligned_alloc(64, sz);
	if (net) {
		net->ft_i8_ready = false;
		net->v12_ft_le63 = false;
	}
	return net;
}

void nnue_prepare_psqt(struct nnue_net *net)
{
	bool ok = true;

	net->ft_i8_ready = false;
	net->v12_ft_le63 = false;
	if (net->arch == NNUE_ARCH_V15S) {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V15_NUM_FEATURES; f++)
				net->psqt_t.v15[b][f] = net->v15s.psqt_weight[f][b];
		bool le63 = true;
		for (i32 f = 0; f < NNUE_V15_NUM_FEATURES && le63; f++)
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i8 w = net->v15s.ft_weight[f][i];
				if (w > 63 || w < -63) {
					le63 = false;
					break;
				}
			}
		net->v12_ft_le63 = le63;
	} else if (net->arch == NNUE_ARCH_V14S) {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V12_NUM_FEATURES; f++)
				net->psqt_t.v14[b][f] = net->v14s.psqt_weight[f][b];
		bool le63 = true;
		for (i32 f = 0; f < NNUE_V12_NUM_FEATURES && le63; f++)
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i8 w = net->v14s.ft_weight[f][i];
				if (w > 63 || w < -63) {
					le63 = false;
					break;
				}
			}
		net->v12_ft_le63 = le63;
	} else if (net->arch == NNUE_ARCH_V13S) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V12_NUM_FEATURES; f++)
				net->psqt_t.v12[b][f] = net->v13s.psqt_weight[f][b];
		bool le63 = true;
		for (i32 f = 0; f < NNUE_V12_NUM_FEATURES && le63; f++)
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i8 w = net->v13s.ft_weight[f][i];
				if (w > 63 || w < -63) {
					le63 = false;
					break;
				}
			}
		net->v12_ft_le63 = le63;
	} else if (net->arch == NNUE_ARCH_V12S) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V12_NUM_FEATURES; f++)
				net->psqt_t.v12[b][f] = net->v12s.psqt_weight[f][b];
		bool le63 = true;
		for (i32 f = 0; f < NNUE_V12_NUM_FEATURES && le63; f++)
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i8 w = net->v12s.ft_weight[f][i];
				if (w > 63 || w < -63) {
					le63 = false;
					break;
				}
			}
		net->v12_ft_le63 = le63;
	} else if (net->arch == NNUE_ARCH_V11S) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v6[b][f] = net->v11s.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V10) {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v10[b][f] = net->v10.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V10S) {
		for (i32 b = 0; b < NNUE_V10_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v10[b][f] = net->v10s.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V9) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v6[b][f] = net->v9.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V9S) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v6[b][f] = net->v9s.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V8) {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++)
				net->psqt_t.v7[b][f] = net->v8.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V8S) {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++)
				net->psqt_t.v7[b][f] = net->v8s.psqt_weight[f][b];
	} else if (net->arch == NNUE_ARCH_V6) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v6[b][f] = net->v6.psqt_weight[f][b];
		for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++) {
			for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
				i16 w = net->v6.ft_weight[f][i];
				if (w < -128 || w > 127) {
					ok = false;
					break;
				}
				net->ft_i8.v6[f][i] = (i8)w;
			}
			if (!ok)
				break;
		}
		net->ft_i8_ready = ok;
	} else if (net->arch == NNUE_ARCH_V6S) {
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++)
				net->psqt_t.v6[b][f] = net->v6s.psqt_weight[f][b];
		for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++) {
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i16 w = net->v6s.ft_weight[f][i];
				if (w < -128 || w > 127) {
					ok = false;
					break;
				}
				net->ft_i8.v6s[f][i] = (i8)w;
			}
			if (!ok)
				break;
		}
		net->ft_i8_ready = ok;
	} else if (net->arch == NNUE_ARCH_V7) {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++)
				net->psqt_t.v7[b][f] = net->v7.psqt_weight[f][b];
		for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
			for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
				i16 w = net->v7.ft_weight[f][i];
				if (w < -128 || w > 127) {
					ok = false;
					break;
				}
				net->ft_i8.v7[f][i] = (i8)w;
			}
			if (!ok)
				break;
		}
		net->ft_i8_ready = ok;
	} else if (net->arch == NNUE_ARCH_V7S) {
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++)
			for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++)
				net->psqt_t.v7[b][f] = net->v7s.psqt_weight[f][b];
		for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
			for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
				i16 w = net->v7s.ft_weight[f][i];
				if (w < -128 || w > 127) {
					ok = false;
					break;
				}
				net->ft_i8.v7s[f][i] = (i8)w;
			}
			if (!ok)
				break;
		}
		net->ft_i8_ready = ok;
	}
}

static bool nnue_common_valid(const struct nnue_header *h)
{
	return h->l1_size == (u32)NNUE_L1_SIZE && h->l2_size == (u32)NNUE_L2_SIZE &&
	       h->qa == (u32)NNUE_QA && h->qb == (u32)NNUE_QB &&
	       h->eval_scale == (u32)NNUE_EVAL_SCALE;
}

bool nnue_load(struct nnue_net *net, const char *path)
{
	FILE *fp = fopen(path, "rb");
	struct nnue_header h;
	bool ok = false;

	if (!fp)
		return false;

	if (fread(&h, sizeof(h), 1, fp) != 1)
		goto done;

	if (h.magic == NNUE_V15_MAGIC && h.version == NNUE_V15_VERSION &&
	    h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
	    h.num_features == (u32)NNUE_V15_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE &&
	    h.l1_size == (u32)NNUE_V11_L1_SIZE && h.l2_size == (u32)NNUE_V11_L2_SIZE &&
	    h.qa == (u32)NNUE_QA && h.qb == (u32)NNUE_QB &&
	    h.eval_scale == (u32)NNUE_EVAL_SCALE) {
		net->arch = NNUE_ARCH_V15S;
		if (fread(net->v15s.ft_weight, sizeof(net->v15s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v15s.ft_bias, sizeof(net->v15s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v15s.psqt_weight, sizeof(net->v15s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v15s.stacks, sizeof(net->v15s.stacks), 1, fp) != 1)
			goto done;
		if (fgetc(fp) != EOF)
			goto done;
		nnue_prepare_psqt(net);
		ok = true;
		goto done;
	}

	if (h.magic == NNUE_V14_MAGIC && h.version == NNUE_V14_VERSION &&
	    h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
	    h.num_features == (u32)NNUE_V12_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE &&
	    h.l1_size == (u32)NNUE_V11_L1_SIZE && h.l2_size == (u32)NNUE_V11_L2_SIZE &&
	    h.qa == (u32)NNUE_QA && h.qb == (u32)NNUE_QB &&
	    h.eval_scale == (u32)NNUE_EVAL_SCALE) {
		net->arch = NNUE_ARCH_V14S;
		if (fread(net->v14s.ft_weight, sizeof(net->v14s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v14s.ft_bias, sizeof(net->v14s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v14s.psqt_weight, sizeof(net->v14s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v14s.stacks, sizeof(net->v14s.stacks), 1, fp) != 1)
			goto done;
		if (fgetc(fp) != EOF)
			goto done;
		nnue_prepare_psqt(net);
		ok = true;
		goto done;
	}

	if (h.magic == NNUE_V13_MAGIC && h.version == NNUE_V13_VERSION &&
	    h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
	    h.num_features == (u32)NNUE_V12_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE &&
	    h.l1_size == (u32)NNUE_V11_L1_SIZE && h.l2_size == (u32)NNUE_V11_L2_SIZE &&
	    h.qa == (u32)NNUE_QA && h.qb == (u32)NNUE_QB &&
	    h.eval_scale == (u32)NNUE_EVAL_SCALE) {
		net->arch = NNUE_ARCH_V13S;
		if (fread(net->v13s.ft_weight, sizeof(net->v13s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v13s.ft_bias, sizeof(net->v13s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v13s.psqt_weight, sizeof(net->v13s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v13s.stacks, sizeof(net->v13s.stacks), 1, fp) != 1)
			goto done;
		if (fgetc(fp) != EOF)
			goto done;
		nnue_prepare_psqt(net);
		ok = true;
		goto done;
	}

	if (h.magic == NNUE_V12_MAGIC && h.version == NNUE_V12_VERSION &&
	    h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
	    h.num_features == (u32)NNUE_V12_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE &&
	    h.l1_size == (u32)NNUE_L1_SIZE && h.l2_size == (u32)NNUE_L2_SIZE &&
	    h.qa == (u32)NNUE_QA && h.qb == (u32)NNUE_QB &&
	    h.eval_scale == (u32)NNUE_EVAL_SCALE) {
		net->arch = NNUE_ARCH_V12S;
		if (fread(net->v12s.ft_weight, sizeof(net->v12s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v12s.ft_bias, sizeof(net->v12s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v12s.psqt_weight, sizeof(net->v12s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v12s.stacks, sizeof(net->v12s.stacks), 1, fp) != 1)
			goto done;
		if (fgetc(fp) != EOF)
			goto done;
		nnue_prepare_psqt(net);
		ok = true;
		goto done;
	}

	if (h.magic == NNUE_V11_MAGIC && h.version == NNUE_V11_VERSION &&
	    h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
	    h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE &&
	    h.l1_size == (u32)NNUE_V11_L1_SIZE && h.l2_size == (u32)NNUE_V11_L2_SIZE &&
	    h.qa == (u32)NNUE_QA && h.qb == (u32)NNUE_QB &&
	    h.eval_scale == (u32)NNUE_EVAL_SCALE) {
		net->arch = NNUE_ARCH_V11S;
		if (fread(net->v11s.ft_weight, sizeof(net->v11s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v11s.ft_bias, sizeof(net->v11s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v11s.psqt_weight, sizeof(net->v11s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v11s.stacks, sizeof(net->v11s.stacks), 1, fp) != 1)
			goto done;
		if (fgetc(fp) != EOF)
			goto done;
		nnue_prepare_psqt(net);
		ok = true;
		goto done;
	}

	if (!nnue_common_valid(&h))
		goto done;

	if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
	    h.magic == NNUE_MAGIC && h.version == NNUE_VERSION &&
	    h.num_features == (u32)NNUE_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V1;
		if (fread(net->v1.ft_weight, sizeof(net->v1.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v1.ft_bias, sizeof(net->v1.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v1.stacks, sizeof(net->v1.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
		   h.magic == NNUE_V2_MAGIC && h.version == NNUE_V2_VERSION &&
		   h.num_features == (u32)NNUE_V2_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V2;
		if (fread(net->v2.ft_weight, sizeof(net->v2.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v2.ft_bias, sizeof(net->v2.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v2.stacks, sizeof(net->v2.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
		   h.magic == NNUE_V3_MAGIC && h.version == NNUE_V3_VERSION &&
		   h.num_features == (u32)NNUE_V3_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V3;
		if (fread(net->v3.ft_weight, sizeof(net->v3.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v3.ft_bias, sizeof(net->v3.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v3.stacks, sizeof(net->v3.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
		   h.magic == NNUE_V4_MAGIC && h.version == NNUE_V4_VERSION &&
		   h.num_features == (u32)NNUE_V4_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V4;
		if (fread(net->v4.ft_weight, sizeof(net->v4.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v4.ft_bias, sizeof(net->v4.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v4.psqt_weight, sizeof(net->v4.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v4.stacks, sizeof(net->v4.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
		   h.magic == NNUE_V5_MAGIC && h.version == NNUE_V5_VERSION &&
		   h.num_features == (u32)NNUE_V5_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V5;
		if (fread(net->v5.ft_weight, sizeof(net->v5.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v5.ft_bias, sizeof(net->v5.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v5.psqt_weight, sizeof(net->v5.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v5.stacks, sizeof(net->v5.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_NUM_BUCKETS &&
		   h.magic == NNUE_V5_MAGIC && h.version == NNUE_V5_VERSION &&
		   h.num_features == (u32)NNUE_V5_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V5S;
		if (fread(net->v5s.ft_weight, sizeof(net->v5s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v5s.ft_bias, sizeof(net->v5s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v5s.psqt_weight, sizeof(net->v5s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v5s.stacks, sizeof(net->v5s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V6_MAGIC && h.version == NNUE_V6_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V6;
		if (fread(net->v6.ft_weight, sizeof(net->v6.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v6.ft_bias, sizeof(net->v6.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v6.psqt_weight, sizeof(net->v6.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v6.stacks, sizeof(net->v6.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V6_MAGIC && h.version == NNUE_V6_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V6S;
		if (fread(net->v6s.ft_weight, sizeof(net->v6s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v6s.ft_bias, sizeof(net->v6s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v6s.psqt_weight, sizeof(net->v6s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v6s.stacks, sizeof(net->v6s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V10;
		if (fread(net->v10.ft_weight, sizeof(net->v10.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.ft_bias, sizeof(net->v10.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10.psqt_weight, sizeof(net->v10.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.stacks, sizeof(net->v10.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V10S;
		if (fread(net->v10s.ft_weight, sizeof(net->v10s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.ft_bias, sizeof(net->v10s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.psqt_weight, sizeof(net->v10s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.stacks, sizeof(net->v10s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V9;
		if (fread(net->v9.ft_weight, sizeof(net->v9.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.ft_bias, sizeof(net->v9.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9.psqt_weight, sizeof(net->v9.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.stacks, sizeof(net->v9.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V9S;
		if (fread(net->v9s.ft_weight, sizeof(net->v9s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.ft_bias, sizeof(net->v9s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.psqt_weight, sizeof(net->v9s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.stacks, sizeof(net->v9s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V7_NUM_BUCKETS &&
		   h.magic == NNUE_V8_MAGIC && h.version == NNUE_V8_VERSION &&
		   h.num_features == (u32)NNUE_V7_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V8;
		if (fread(net->v8.ft_weight, sizeof(net->v8.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v8.ft_bias, sizeof(net->v8.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v8.psqt_weight, sizeof(net->v8.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v8.stacks, sizeof(net->v8.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V10;
		if (fread(net->v10.ft_weight, sizeof(net->v10.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.ft_bias, sizeof(net->v10.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10.psqt_weight, sizeof(net->v10.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.stacks, sizeof(net->v10.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V10S;
		if (fread(net->v10s.ft_weight, sizeof(net->v10s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.ft_bias, sizeof(net->v10s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.psqt_weight, sizeof(net->v10s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.stacks, sizeof(net->v10s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V9;
		if (fread(net->v9.ft_weight, sizeof(net->v9.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.ft_bias, sizeof(net->v9.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9.psqt_weight, sizeof(net->v9.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.stacks, sizeof(net->v9.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V9S;
		if (fread(net->v9s.ft_weight, sizeof(net->v9s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.ft_bias, sizeof(net->v9s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.psqt_weight, sizeof(net->v9s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.stacks, sizeof(net->v9s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V7_NUM_BUCKETS &&
		   h.magic == NNUE_V8_MAGIC && h.version == NNUE_V8_VERSION &&
		   h.num_features == (u32)NNUE_V7_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V8S;
		if (fread(net->v8s.ft_weight, sizeof(net->v8s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v8s.ft_bias, sizeof(net->v8s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v8s.psqt_weight, sizeof(net->v8s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v8s.stacks, sizeof(net->v8s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V10;
		if (fread(net->v10.ft_weight, sizeof(net->v10.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.ft_bias, sizeof(net->v10.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10.psqt_weight, sizeof(net->v10.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.stacks, sizeof(net->v10.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V10S;
		if (fread(net->v10s.ft_weight, sizeof(net->v10s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.ft_bias, sizeof(net->v10s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.psqt_weight, sizeof(net->v10s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.stacks, sizeof(net->v10s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V9;
		if (fread(net->v9.ft_weight, sizeof(net->v9.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.ft_bias, sizeof(net->v9.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9.psqt_weight, sizeof(net->v9.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.stacks, sizeof(net->v9.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V9S;
		if (fread(net->v9s.ft_weight, sizeof(net->v9s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.ft_bias, sizeof(net->v9s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.psqt_weight, sizeof(net->v9s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.stacks, sizeof(net->v9s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V7_NUM_BUCKETS &&
		   h.magic == NNUE_V7_MAGIC && h.version == NNUE_V7_VERSION &&
		   h.num_features == (u32)NNUE_V7_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V7;
		if (fread(net->v7.ft_weight, sizeof(net->v7.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v7.ft_bias, sizeof(net->v7.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v7.psqt_weight, sizeof(net->v7.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v7.stacks, sizeof(net->v7.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V10;
		if (fread(net->v10.ft_weight, sizeof(net->v10.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.ft_bias, sizeof(net->v10.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10.psqt_weight, sizeof(net->v10.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10.stacks, sizeof(net->v10.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V10_NUM_BUCKETS &&
		   h.magic == NNUE_V10_MAGIC && h.version == NNUE_V10_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V10S;
		if (fread(net->v10s.ft_weight, sizeof(net->v10s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.ft_bias, sizeof(net->v10s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.psqt_weight, sizeof(net->v10s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v10s.stacks, sizeof(net->v10s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_V4_FT_SIZE) {
		net->arch = NNUE_ARCH_V9;
		if (fread(net->v9.ft_weight, sizeof(net->v9.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.ft_bias, sizeof(net->v9.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9.psqt_weight, sizeof(net->v9.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9.stacks, sizeof(net->v9.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V6_NUM_BUCKETS &&
		   h.magic == NNUE_V9_MAGIC && h.version == NNUE_V9_VERSION &&
		   h.num_features == (u32)NNUE_V6_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V9S;
		if (fread(net->v9s.ft_weight, sizeof(net->v9s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.ft_bias, sizeof(net->v9s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.psqt_weight, sizeof(net->v9s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v9s.stacks, sizeof(net->v9s.stacks), 1, fp) != 1)
			goto done;
	} else if (h.num_buckets == (u32)NNUE_V7_NUM_BUCKETS &&
		   h.magic == NNUE_V7_MAGIC && h.version == NNUE_V7_VERSION &&
		   h.num_features == (u32)NNUE_V7_NUM_FEATURES && h.ft_size == (u32)NNUE_FT_SIZE) {
		net->arch = NNUE_ARCH_V7S;
		if (fread(net->v7s.ft_weight, sizeof(net->v7s.ft_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v7s.ft_bias, sizeof(net->v7s.ft_bias), 1, fp) != 1)
			goto done;
		if (fread(net->v7s.psqt_weight, sizeof(net->v7s.psqt_weight), 1, fp) != 1)
			goto done;
		if (fread(net->v7s.stacks, sizeof(net->v7s.stacks), 1, fp) != 1)
			goto done;
	} else {
		goto done;
	}

	if (fgetc(fp) != EOF)
		goto done;

	nnue_prepare_psqt(net);
	ok = true;

done:
	fclose(fp);
	return ok;
}
