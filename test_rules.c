#include <stdio.h>
#include <string.h>

#include "server.c"

static int g_tests_run = 0;
static int g_tests_failed = 0;
static int g_current_failed = 0;

#define CHECK(cond, ...)                                                                        \
	do {                                                                                    \
		if (!(cond)) {                                                                  \
			if (!g_current_failed)                                                  \
				printf("FAIL\n");                                               \
			g_current_failed = 1;                                                   \
			printf("  [%s:%d] check failed: %s", __FILE__, __LINE__, #cond);        \
			__VA_OPT__(printf(__VA_ARGS__);)                                        \
			printf("\n");                                                           \
		}                                                                               \
	} while (0)

#define RUN_TEST(fn)                                                                            \
	do {                                                                                    \
		g_tests_run++;                                                                  \
		g_current_failed = 0;                                                           \
		printf("%-46s ", #fn);                                                          \
		fn();                                                                           \
		if (g_current_failed)                                                           \
			g_tests_failed++;                                                       \
		else                                                                            \
			printf("PASS\n");                                                       \
	} while (0)

static bool bb_equals(const struct bitboard *bb, const enum square *sqs, size_t count)
{
	struct bitboard expected;

	init_bb(&expected);
	for (size_t i = 0; i < count; i++)
		bb_set_sq(&expected, sqs[i]);

	return bb->lo == expected.lo && bb->hi == expected.hi;
}

static bool move_list_contains(const struct move_list *ml, enum square sq)
{
	for (u8 i = 0; i < ml->count; i++) {
		if (ml->sq[i] == sq)
			return true;
	}
	return false;
}

/* Build a snake from head -> tail coordinates (matching Battlesnake API order). */
static void make_snake(struct player *p, const enum square *segs, size_t n, i8 health, u8 grow)
{
	init_player(p);
	p->head = segs[0];
	p->length = (u8)n;
	p->health = health;
	p->grow = grow;

	for (size_t i = n; i > 1; i--) {
		enum square sq = segs[i - 1];

		p->body_ring[p->ring_head] = sq;
		if (sq != p->head)
			bb_set_sq(&p->body, sq);
		ring_next(&p->ring_head);
	}

	if (n >= 2)
		p->dir = dir_from_step(segs[1], segs[0]);
}

/* Standard case: move, eat, and grow (2-snake subset of standardCaseMoveEatAndGrow). */
static void test_move_eat_and_grow(void)
{
	struct gamestate gs;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B3 };
	const enum square b_segs[] = { SQ_D5, SQ_D4 };
	const enum square w_body_exp[] = { SQ_B2 };
	const enum square b_body_exp[] = { SQ_D5 };
	const enum square food_exp[] = { SQ_A1 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 2, 100, 0);
	make_snake(&gs.black, b_segs, 2, 100, 0);
	bb_set_sq(&gs.food, SQ_A1);
	bb_set_sq(&gs.food, SQ_B1);

	do_turn(&gs, (struct joint_move){ .white = SQ_B1, .black = SQ_D6 }, &u);

	CHECK(!is_terminal(&gs));
	CHECK(gs.white.head == SQ_B1, " got=%d", gs.white.head);
	CHECK(gs.white.length == 3, " got=%u", gs.white.length);
	CHECK(gs.white.health == 100, " got=%d", gs.white.health);
	CHECK(gs.white.grow == 1, " got=%u", gs.white.grow);
	CHECK(bb_equals(&gs.white.body, w_body_exp, 1));

	CHECK(gs.black.head == SQ_D6, " got=%d", gs.black.head);
	CHECK(gs.black.length == 2, " got=%u", gs.black.length);
	CHECK(gs.black.health == 99, " got=%d", gs.black.health);
	CHECK(gs.black.grow == 0, " got=%u", gs.black.grow);
	CHECK(bb_equals(&gs.black.body, b_body_exp, 1));

	CHECK(bb_equals(&gs.food, food_exp, 1));
}

/* Standard case: two length-2 snakes swap heads/necks -> mutual destruction (draw). */
static void test_move_and_collide_mad(void)
{
	struct gamestate gs;
	struct undo_turn u;
	i32 score = 999;
	const enum square w_segs[] = { SQ_B2, SQ_C2 };
	const enum square b_segs[] = { SQ_B3, SQ_C3 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 2, 99, 0);
	make_snake(&gs.black, b_segs, 2, 99, 0);

	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_B2 }, &u);

	CHECK(terminal_score(&gs, 1, &score));
	CHECK(score == 0, " expected draw=0 got=%d", score);
	CHECK(gs.white.health == 98, " got=%d", gs.white.health);
	CHECK(gs.black.health == 98, " got=%d", gs.black.health);
}

/* TestEatingOnLastMove: eating at health=1 survives; missing food at health=1 starves. */
static void test_eating_on_last_move(void)
{
	struct gamestate gs;
	struct undo_turn u;
	i32 score = 999;
	const enum square w_segs[] = { SQ_A3, SQ_A2, SQ_A1 };
	const enum square b_segs[] = { SQ_D3, SQ_D4, SQ_D5 };
	const enum square food_exp[] = { SQ_J10 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 1, 0);
	make_snake(&gs.black, b_segs, 3, 1, 0);
	bb_set_sq(&gs.food, SQ_A4);
	bb_set_sq(&gs.food, SQ_J10);

	do_turn(&gs, (struct joint_move){ .white = SQ_A4, .black = SQ_D2 }, &u);

	CHECK(gs.white.health == 100, " got=%d", gs.white.health);
	CHECK(gs.white.length == 4, " got=%u", gs.white.length);
	CHECK(gs.black.health == 0, " got=%d", gs.black.health);
	CHECK(bb_equals(&gs.food, food_exp, 1));
	CHECK(terminal_score(&gs, 1, &score));
	CHECK(score == SCORE_MATE - 1, " expected=%d got=%d", SCORE_MATE - 1, score);
}

/* TestHeadToHeadOnFood: both feed before H2H comparison; food removed once. */
static void test_head_to_head_on_food(void)
{
	struct gamestate gs;
	struct undo_turn u;
	i32 score = 999;
	const enum square w_segs[] = { SQ_A3, SQ_A2, SQ_A1 };
	const enum square b_eq[] = { SQ_A5, SQ_A6, SQ_A7 };
	const enum square b_long[] = { SQ_A5, SQ_A6, SQ_A7, SQ_A8 };
	const enum square food_exp[] = { SQ_J10 };

	/* Equal length -> draw, both fed, food cleared. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 10, 0);
	make_snake(&gs.black, b_eq, 3, 10, 0);
	bb_set_sq(&gs.food, SQ_A4);
	bb_set_sq(&gs.food, SQ_J10);

	do_turn(&gs, (struct joint_move){ .white = SQ_A4, .black = SQ_A4 }, &u);
	CHECK(gs.white.health == 100 && gs.black.health == 100, " w=%d b=%d", gs.white.health, gs.black.health);
	CHECK(gs.white.length == 4 && gs.black.length == 4, " w=%u b=%u", gs.white.length, gs.black.length);
	CHECK(bb_equals(&gs.food, food_exp, 1));
	CHECK(terminal_score(&gs, 2, &score) && score == 0, " got=%d", score);

	/* Shorter white vs longer black -> white loses, both fed, food cleared. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 10, 0);
	make_snake(&gs.black, b_long, 4, 10, 0);
	bb_set_sq(&gs.food, SQ_A4);
	bb_set_sq(&gs.food, SQ_J10);

	do_turn(&gs, (struct joint_move){ .white = SQ_A4, .black = SQ_A4 }, &u);
	CHECK(gs.white.health == 100 && gs.black.health == 100, " w=%d b=%d", gs.white.health, gs.black.health);
	CHECK(gs.white.length == 4 && gs.black.length == 5, " w=%u b=%u", gs.white.length, gs.black.length);
	CHECK(bb_equals(&gs.food, food_exp, 1));
	CHECK(terminal_score(&gs, 3, &score) && score == -SCORE_MATE + 3, " got=%d", score);
}

/* TestMaybeFeedSnakes (2-snake subset): food under body is not eaten. */
static void test_food_under_body_not_eaten(void)
{
	struct gamestate gs;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B3, SQ_B2, SQ_B1 };
	const enum square b_segs[] = { SQ_J9, SQ_J10, SQ_J11 };
	const enum square food_exp[] = { SQ_B3 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 50, 0);
	bb_set_sq(&gs.food, SQ_B3);

	do_turn(&gs, (struct joint_move){ .white = SQ_B4, .black = SQ_J8 }, &u);

	CHECK(gs.white.health == 49, " got=%d", gs.white.health);
	CHECK(gs.white.length == 3, " got=%u", gs.white.length);
	CHECK(bb_equals(&gs.food, food_exp, 1));
}

/* TestSnakeIsOutOfHealth: health=1 alive, health<=0 eliminated. */
static void test_starvation_boundary(void)
{
	struct gamestate gs;
	struct undo_turn u;
	i32 score = 999;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 2, 0);
	make_snake(&gs.black, b_segs, 3, 1, 0);
	CHECK(!is_terminal(&gs));

	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
	CHECK(gs.white.health == 1 && gs.black.health == 0, " w=%d b=%d", gs.white.health, gs.black.health);
	CHECK(terminal_score(&gs, 1, &score) && score == SCORE_MATE - 1, " got=%d", score);

	/* Both reach 0 -> draw. */
	do_turn(&gs, (struct joint_move){ .white = SQ_B4, .black = SQ_J8 }, &u);
	CHECK(terminal_score(&gs, 2, &score) && score == 0, " got=%d", score);
}

/* TestSnakeIsOutOfBounds (adapted to 11x11) + pseudo move bounds/no-reverse. */
static void test_bounds_and_pseudo_moves(void)
{
	CHECK(sq_from_xy(0, 0) == SQ_A1);
	CHECK(sq_from_xy(10, 0) == SQ_K1);
	CHECK(sq_from_xy(0, 10) == SQ_A11);
	CHECK(sq_from_xy(10, 10) == SQ_K11);
	CHECK(sq_from_xy(5, 5) == SQ_F6);
	CHECK(sq_from_xy(-1, 0) == SQ_NONE);
	CHECK(sq_from_xy(0, -1) == SQ_NONE);
	CHECK(sq_from_xy(11, 0) == SQ_NONE);
	CHECK(sq_from_xy(0, 11) == SQ_NONE);

	/* Corner A1 facing S: only E (B1) and N (A2) possible? Wait: reverse of S is N, so only E (B1). */
	const struct move_list *ml = &pseudo_moves[SQ_A1][DIR_S];
	CHECK(ml->count == 1 && ml->sq[0] == SQ_B1, " count=%u", ml->count);

	/* Center F6 facing N: E, W, N (3 moves, never S). */
	ml = &pseudo_moves[SQ_F6][DIR_N];
	CHECK(ml->count == 3, " count=%u", ml->count);
	CHECK(move_list_contains(ml, SQ_F7));
	CHECK(move_list_contains(ml, SQ_G6));
	CHECK(move_list_contains(ml, SQ_E6));
	CHECK(!move_list_contains(ml, SQ_F5));

	/* No square/direction emits out-of-bounds or reverse. */
	for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
		for (enum direction d = DIR_N; d < DIR_NB; d++) {
			const struct move_list *p = &pseudo_moves[sq][d];
			for (u8 i = 0; i < p->count; i++) {
				CHECK(p->sq[i] < SQUARE_NB, " sq=%d d=%d", sq, d);
				CHECK(dir_from_step(sq, p->sq[i]) != opp[d], " sq=%d d=%d", sq, d);
			}
		}
	}
}

/* TestSnakeHasBodyCollidedSelf + vacating vs non-vacating tail chase. */
static void test_self_collision_and_tail_chase(void)
{
	struct gamestate gs;
	struct move_list ml;
	struct undo_turn u;
	i32 score = 999;
	/* 4-segment square loop: head=B2, neck=B3, mid=C3, tail=C2. */
	const enum square w_loop[] = { SQ_B2, SQ_B3, SQ_C3, SQ_C2 };
	const enum square b_far[] = { SQ_J10, SQ_J11, SQ_I11 };

	/* grow == 0: tail C2 vacates, so moving onto C2 is legal and non-terminal. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_loop, 4, 50, 0);
	make_snake(&gs.black, b_far, 3, 50, 0);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(move_list_contains(&ml, SQ_C2), " expected vacating tail C2 to be legal");
	do_turn(&gs, (struct joint_move){ .white = SQ_C2, .black = SQ_J9 }, &u);
	CHECK(!is_terminal(&gs));

	/* grow == 1: tail C2 stays, so moving onto C2 is illegal and self-collides. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_loop, 4, 100, 1);
	make_snake(&gs.black, b_far, 3, 50, 0);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(!move_list_contains(&ml, SQ_C2), " expected non-vacating tail C2 to be blocked");
	do_turn(&gs, (struct joint_move){ .white = SQ_C2, .black = SQ_J9 }, &u);
	CHECK(terminal_score(&gs, 1, &score) && score == -SCORE_MATE + 1, " got=%d", score);

	/* 5-segment loop hitting mid-body (always lethal). */
	const enum square w_mid[] = { SQ_B2, SQ_B3, SQ_C3, SQ_C2, SQ_C1 };
	init_gamestate(&gs);
	make_snake(&gs.white, w_mid, 5, 50, 0);
	make_snake(&gs.black, b_far, 3, 50, 0);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(!move_list_contains(&ml, SQ_C2), " mid-body C2 must be blocked");
	do_turn(&gs, (struct joint_move){ .white = SQ_C2, .black = SQ_J9 }, &u);
	CHECK(terminal_score(&gs, 1, &score) && score == -SCORE_MATE + 1, " got=%d", score);
}

/* TestSnakeHasBodyCollidedOther + opponent tail chase. */
static void test_other_body_collision_and_tail_chase(void)
{
	struct gamestate gs;
	struct move_list ml;
	struct undo_turn u;
	i32 score = 999;
	const enum square w_segs[] = { SQ_D4, SQ_D3, SQ_D2 };
	const enum square b_segs[] = { SQ_E6, SQ_E5, SQ_E4 };

	/* Opponent tail E4 vacates when black grow==0 and black moves to E7. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 50, 0);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(move_list_contains(&ml, SQ_E4), " expected opponent vacating tail E4 to be legal");

	/* Hit opponent mid-body E5 -> white dies. */
	init_gamestate(&gs);
	const enum square w_mid[] = { SQ_D5, SQ_D4, SQ_D3 };
	make_snake(&gs.white, w_mid, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 50, 0);
	do_turn(&gs, (struct joint_move){ .white = SQ_E5, .black = SQ_E7 }, &u);
	CHECK(terminal_score(&gs, 1, &score) && score == -SCORE_MATE + 1, " mid-body E5 got=%d", score);

	/* White moves onto opponent's vacating tail E4 -> survives. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 50, 0);
	do_turn(&gs, (struct joint_move){ .white = SQ_E4, .black = SQ_E7 }, &u);
	CHECK(!is_terminal(&gs), " vacating opponent tail E4 should survive");

	/* White moves onto opponent's non-vacating tail E4 (black grow==1) -> white dies. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 100, 1);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(!move_list_contains(&ml, SQ_E4), " non-vacating opponent tail E4 must be blocked");
	do_turn(&gs, (struct joint_move){ .white = SQ_E4, .black = SQ_E7 }, &u);
	CHECK(terminal_score(&gs, 1, &score) && score == -SCORE_MATE + 1, " got=%d", score);
}

/* TestSnakeHasLostHeadToHead: shorter loses, equal draws, longer wins (symmetric). */
static void test_head_to_head_resolution(void)
{
	struct gamestate gs;
	struct undo_turn u;
	i32 score = 999;
	const enum square w3[] = { SQ_E4, SQ_E3, SQ_E2 };
	const enum square b3[] = { SQ_E6, SQ_E7, SQ_E8 };
	const enum square w4[] = { SQ_E4, SQ_E3, SQ_E2, SQ_E1 };
	const enum square b4[] = { SQ_E6, SQ_E7, SQ_E8, SQ_E9 };

	/* Equal -> draw */
	init_gamestate(&gs);
	make_snake(&gs.white, w3, 3, 50, 0);
	make_snake(&gs.black, b3, 3, 50, 0);
	do_turn(&gs, (struct joint_move){ .white = SQ_E5, .black = SQ_E5 }, &u);
	CHECK(terminal_score(&gs, 4, &score) && score == 0, " got=%d", score);

	/* White longer -> white wins */
	init_gamestate(&gs);
	make_snake(&gs.white, w4, 4, 50, 0);
	make_snake(&gs.black, b3, 3, 50, 0);
	do_turn(&gs, (struct joint_move){ .white = SQ_E5, .black = SQ_E5 }, &u);
	CHECK(terminal_score(&gs, 4, &score) && score == SCORE_MATE - 4, " got=%d", score);

	/* Black longer -> white loses */
	init_gamestate(&gs);
	make_snake(&gs.white, w3, 3, 50, 0);
	make_snake(&gs.black, b4, 4, 50, 0);
	do_turn(&gs, (struct joint_move){ .white = SQ_E5, .black = SQ_E5 }, &u);
	CHECK(terminal_score(&gs, 4, &score) && score == -SCORE_MATE + 4, " got=%d", score);
}

/* TestGetDefaultMove (non-wrapped subset) via dir_from_step and load_snake. */
static void test_default_direction(void)
{
	struct player p;
	cJSON *s;

	CHECK(dir_from_step(SQ_F5, SQ_F6) == DIR_N);
	CHECK(dir_from_step(SQ_F7, SQ_F6) == DIR_S);
	CHECK(dir_from_step(SQ_E6, SQ_F6) == DIR_E);
	CHECK(dir_from_step(SQ_G6, SQ_F6) == DIR_W);

	/* Single segment -> DIR_N */
	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2}],\"health\":100,\"length\":1}");
	CHECK(load_snake(&p, s, 0) && p.dir == DIR_N, " dir=%d", p.dir);
	cJSON_Delete(s);

	/* Stacked start segments -> DIR_N */
	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2},{\"x\":2,\"y\":2},{\"x\":2,\"y\":2}],\"health\":100,\"length\":3}");
	CHECK(load_snake(&p, s, 0) && p.dir == DIR_N, " dir=%d", p.dir);
	cJSON_Delete(s);

	/* Neck below head -> DIR_N; neck right of head -> DIR_W */
	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2},{\"x\":2,\"y\":1}],\"health\":99,\"length\":2}");
	CHECK(load_snake(&p, s, 1) && p.dir == DIR_N, " dir=%d", p.dir);
	cJSON_Delete(s);

	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2},{\"x\":3,\"y\":2}],\"health\":99,\"length\":2}");
	CHECK(load_snake(&p, s, 1) && p.dir == DIR_W, " dir=%d", p.dir);
	cJSON_Delete(s);
}

/* soloCaseNotOver: single snake picks down onto adjacent food. */
static void test_solo_move_eats_food(void)
{
	struct gamestate gs;
	const enum square w_segs[] = { SQ_B2, SQ_B3 };
	const char *move;

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 2, 100, 0);
	bb_set_sq(&gs.food, SQ_A1);
	bb_set_sq(&gs.food, SQ_B1);

	move = choose_solo_move(&gs);
	CHECK(strcmp(move, "down") == 0, " expected=down got=%s", move);
}

/*
 * Turn 0 stacked start [F6, F6, F6] loaded via load_snake:
 *   after F6 -> F7: body MUST be {F6}
 *   after F7 -> F8: body MUST be {F6, F7}
 *   after F8 -> F9: body MUST be {F7, F8}
 */
static void test_load_snake_turn0_stacked_start(void)
{
	struct player p;
	cJSON *s = cJSON_Parse(
		"{\"body\":[{\"x\":5,\"y\":5},{\"x\":5,\"y\":5},{\"x\":5,\"y\":5}],\"health\":100,\"length\":3}");
	const enum square exp1[] = { SQ_F6 };
	const enum square exp2[] = { SQ_F6, SQ_F7 };
	const enum square exp3[] = { SQ_F7, SQ_F8 };

	CHECK(load_snake(&p, s, 0));
	cJSON_Delete(s);
	CHECK(!bb_test_sq(&p.body, p.head), " head must not be on body bb");

	apply_snake(&p, SQ_F7, false);
	CHECK(bb_equals(&p.body, exp1, 1), " after move 1 expected body={F6}");

	apply_snake(&p, SQ_F8, false);
	CHECK(bb_equals(&p.body, exp2, 2), " after move 2 expected body={F6,F7}");

	apply_snake(&p, SQ_F9, false);
	CHECK(bb_equals(&p.body, exp3, 2), " after move 3 expected body={F7,F8}");
}

/*
 * Turn 1 API state [F7, F6, F6], health=99:
 *   after F7 -> F8: body MUST be {F6, F7}
 *   after F8 -> F9: body MUST be {F7, F8}
 */
static void test_load_snake_turn1_stacked_tail(void)
{
	struct player p;
	cJSON *s = cJSON_Parse(
		"{\"body\":[{\"x\":5,\"y\":6},{\"x\":5,\"y\":5},{\"x\":5,\"y\":5}],\"health\":99,\"length\":3}");
	const enum square exp1[] = { SQ_F6, SQ_F7 };
	const enum square exp2[] = { SQ_F7, SQ_F8 };

	CHECK(load_snake(&p, s, 1));
	cJSON_Delete(s);

	apply_snake(&p, SQ_F8, false);
	CHECK(bb_equals(&p.body, exp1, 2), " after move 1 expected body={F6,F7}");

	apply_snake(&p, SQ_F9, false);
	CHECK(bb_equals(&p.body, exp2, 2), " after move 2 expected body={F7,F8}");
}

/*
 * Post-eat API state [C3, B3, A3, A3], health=100, length=4, turn=5:
 *   Per standard.go growSnake(), the API already duplicated A3.
 *   Next move C3 -> D3 pops one A3: body MUST be {C3, B3, A3} (tail A3 still occupied).
 *   Following move D3 -> E3 pops the second A3: body MUST be {D3, C3, B3} (A3 vacated).
 */
static void test_load_snake_post_eat_no_double_grow(void)
{
	struct player p;
	cJSON *s = cJSON_Parse(
		"{\"body\":[{\"x\":2,\"y\":2},{\"x\":1,\"y\":2},{\"x\":0,\"y\":2},{\"x\":0,\"y\":2}],"
		"\"health\":100,\"length\":4}");
	const enum square exp1[] = { SQ_C3, SQ_B3, SQ_A3 };
	const enum square exp2[] = { SQ_D3, SQ_C3, SQ_B3 };

	CHECK(load_snake(&p, s, 5));
	cJSON_Delete(s);

	apply_snake(&p, SQ_D3, false);
	CHECK(bb_equals(&p.body, exp1, 3), " after move 1 expected body={C3,B3,A3}");

	apply_snake(&p, SQ_E3, false);
	CHECK(bb_equals(&p.body, exp2, 3), " after move 2 expected body={D3,C3,B3}");

	/* Verify ring didn't retain an extra A3 (5 segments total). */
	apply_snake(&p, SQ_F3, false);
	const enum square exp3[] = { SQ_E3, SQ_D3, SQ_C3 };
	CHECK(bb_equals(&p.body, exp3, 3), " after move 3 expected body={E3,D3,C3}");

	/* Stacked post-eat tail must NOT look vacating to gen_legal_moves either. */
	struct gamestate gs;
	struct move_list ml;
	const enum square b_far[] = { SQ_J10, SQ_J11, SQ_I11 };

	init_gamestate(&gs);
	s = cJSON_Parse(
		"{\"body\":[{\"x\":0,\"y\":1},{\"x\":1,\"y\":1},{\"x\":1,\"y\":2},{\"x\":0,\"y\":2},{\"x\":0,\"y\":2}],"
		"\"health\":100,\"length\":5}");
	CHECK(load_snake(&gs.white, s, 5));
	cJSON_Delete(s);
	make_snake(&gs.black, b_far, 3, 50, 0);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(!move_list_contains(&ml, SQ_A3), " stacked post-eat tail A3 must not vacate yet");
	apply_snake(&gs.white, SQ_A1, false);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(gs.white.body_ring[gs.white.ring_tail] == SQ_A3);
	CHECK(bb_test_sq(&gs.white.body, SQ_A3), " tail A3 must remain occupied after move 1");
}

/*
 * Regression check for set_player_sq() hardcoding SQ_F6 placeholders:
 * if black starts at SQ_E6 and walks across SQ_F6 -> SQ_G6 -> SQ_H6,
 * SQ_F6 is black's MID-body (not its tail!), so white must NOT treat SQ_F6 as vacating.
 */
static void test_set_player_sq_placeholder_collision(void)
{
	struct gamestate gs;
	struct move_list ml;
	const enum square w_segs[] = { SQ_F5, SQ_F4, SQ_F3 };

	/* Move black E6 -> F6 -> G6 while white approaches F5. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	set_player_sq(&gs.black, SQ_E6);
	gs.black.dir = DIR_E;
	apply_snake(&gs.black, SQ_F6, false);
	apply_snake(&gs.black, SQ_G6, false);
	/* Black now has head=G6, neck=F6, tail=E6, but popping placeholder SQ_F6 wiped F6 from black.body. */
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(!move_list_contains(&ml, SQ_F6),
	      " F6 is black's neck, not its vacating tail (ring_tail=%d)", gs.black.body_ring[gs.black.ring_tail]);
}

/* do_turn / undo_turn round-trip preserves full state and Zobrist hash. */
static void test_do_undo_round_trip(void)
{
	struct gamestate gs, before;
	struct undo_turn u;
	u64 h_before, h_after;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 50, 0);
	make_snake(&gs.black, b_segs, 3, 40, 1);
	bb_set_sq(&gs.food, SQ_B3);
	bb_set_sq(&gs.food, SQ_J9);

	before = gs;
	h_before = hash_gamestate(&gs);

	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
	undo_turn(&gs, &u);

	h_after = hash_gamestate(&gs);
	CHECK(memcmp(&gs, &before, sizeof(gs)) == 0, " gamestate mismatch after undo");
	CHECK(h_before == h_after, " hash mismatch after undo");
}

/* All squares blocked -> gen_legal_moves falls back to pseudo moves so search can score deaths. */
static void test_gen_legal_moves_fallback_when_trapped(void)
{
	struct gamestate gs;
	struct move_list ml;
	const enum square w_segs[] = { SQ_A1, SQ_A2, SQ_B2, SQ_B1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 4, 100, 1); /* B1 does not vacate; A1 corner only has B1. */
	make_snake(&gs.black, b_segs, 3, 50, 0);
	gs.white.dir = DIR_S; /* pseudo move from A1 facing S is [B1] */

	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(ml.count == 1 && ml.sq[0] == SQ_B1, " count=%u", ml.count);
}

/* parse_move_request parses a 2-snake 11x11 payload and rejects non-11x11 boards. */
static void test_parse_move_request_duel(void)
{
	struct gamestate gs;
	bool has_opp = false;
	cJSON *root = cJSON_Parse(
		"{"
		"  \"turn\": 3,"
		"  \"board\": {"
		"    \"width\": 11, \"height\": 11,"
		"    \"food\": [{\"x\": 5, \"y\": 5}],"
		"    \"snakes\": ["
		"      {\"id\": \"me\", \"health\": 97, \"length\": 3,"
		"       \"body\": [{\"x\":1,\"y\":2},{\"x\":1,\"y\":1},{\"x\":1,\"y\":0}]},"
		"      {\"id\": \"opp\", \"health\": 96, \"length\": 3,"
		"       \"body\": [{\"x\":9,\"y\":8},{\"x\":9,\"y\":9},{\"x\":9,\"y\":10}]}"
		"    ]"
		"  },"
		"  \"you\": {\"id\": \"me\", \"health\": 97, \"length\": 3,"
		"            \"body\": [{\"x\":1,\"y\":2},{\"x\":1,\"y\":1},{\"x\":1,\"y\":0}]}"
		"}");

	CHECK(parse_move_request(root, &gs, &has_opp));
	CHECK(has_opp);
	CHECK(gs.white.head == SQ_B3 && gs.white.dir == DIR_N && gs.white.health == 97);
	CHECK(gs.black.head == SQ_J9 && gs.black.dir == DIR_S && gs.black.health == 96);
	CHECK(bb_test_sq(&gs.food, SQ_F6));
	cJSON_Delete(root);

	root = cJSON_Parse(
		"{\"turn\":0,\"board\":{\"width\":7,\"height\":7,\"food\":[],\"snakes\":[]},"
		"\"you\":{\"id\":\"me\",\"health\":100,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":1},{\"x\":1,\"y\":1},{\"x\":1,\"y\":1}]}}");
	CHECK(!parse_move_request(root, &gs, &has_opp), " expected non-11x11 rejection");
	cJSON_Delete(root);
}

/* init_scores(): flat max plateau for d<=2 (D4-H8), linear falloff to 0 on rim (d==5). */
static void test_init_scores_plateau_and_rim(void)
{
	CHECK(score_board[SQ_F6] == 20, " got=%d", score_board[SQ_F6]);
	CHECK(score_board[SQ_D4] == 20, " got=%d", score_board[SQ_D4]);
	CHECK(score_board[SQ_H8] == 20, " got=%d", score_board[SQ_H8]);
	CHECK(score_board[SQ_C3] == 13, " got=%d", score_board[SQ_C3]);
	CHECK(score_board[SQ_B2] == 6, " got=%d", score_board[SQ_B2]);
	CHECK(score_board[SQ_A1] == 0, " got=%d", score_board[SQ_A1]);
	CHECK(score_board[SQ_K11] == 0, " got=%d", score_board[SQ_K11]);
	CHECK(score_board[SQ_F1] == 0, " got=%d", score_board[SQ_F1]);
	CHECK(score_board[SQ_A6] == 0, " got=%d", score_board[SQ_A6]);
}

/* Zobrist hash encodes tail-vacating semantics consistently for grow=1 and stacked tails. */
static void test_hash_matches_tail_vacating(void)
{
	struct gamestate g_free, g_grow, g_stacked;
	const enum square s_normal[] = { SQ_C3, SQ_B3, SQ_A3 };
	const enum square s_stacked[] = { SQ_C3, SQ_B3, SQ_A3, SQ_A3 };
	const enum square b_far[] = { SQ_J10, SQ_J11, SQ_I11 };

	init_gamestate(&g_free);
	make_snake(&g_free.white, s_normal, 3, 100, 0);
	g_free.white.length = 4;
	make_snake(&g_free.black, b_far, 3, 50, 0);

	init_gamestate(&g_grow);
	make_snake(&g_grow.white, s_normal, 3, 100, 1);
	g_grow.white.length = 4;
	make_snake(&g_grow.black, b_far, 3, 50, 0);

	init_gamestate(&g_stacked);
	make_snake(&g_stacked.white, s_stacked, 4, 100, 0);
	make_snake(&g_stacked.black, b_far, 3, 50, 0);

	CHECK(hash_gamestate(&g_grow) == hash_gamestate(&g_stacked),
	      " grow=1 and stacked tail with same occupancy should share hash");
	CHECK(hash_gamestate(&g_free) != hash_gamestate(&g_stacked),
	      " vacating tail must differ from non-vacating tail");
}

int main(void)
{
	init_pseudo_moves();
	init_scores();
	tt_init();

	RUN_TEST(test_move_eat_and_grow);
	RUN_TEST(test_move_and_collide_mad);
	RUN_TEST(test_eating_on_last_move);
	RUN_TEST(test_head_to_head_on_food);
	RUN_TEST(test_food_under_body_not_eaten);
	RUN_TEST(test_starvation_boundary);
	RUN_TEST(test_bounds_and_pseudo_moves);
	RUN_TEST(test_self_collision_and_tail_chase);
	RUN_TEST(test_other_body_collision_and_tail_chase);
	RUN_TEST(test_head_to_head_resolution);
	RUN_TEST(test_default_direction);
	RUN_TEST(test_solo_move_eats_food);
	RUN_TEST(test_load_snake_turn0_stacked_start);
	RUN_TEST(test_load_snake_turn1_stacked_tail);
	RUN_TEST(test_load_snake_post_eat_no_double_grow);
	RUN_TEST(test_set_player_sq_placeholder_collision);
	RUN_TEST(test_do_undo_round_trip);
	RUN_TEST(test_gen_legal_moves_fallback_when_trapped);
	RUN_TEST(test_parse_move_request_duel);
	RUN_TEST(test_init_scores_plateau_and_rim);
	RUN_TEST(test_hash_matches_tail_vacating);

	printf("\n%d/%d tests passed (%d failed)\n", g_tests_run - g_tests_failed, g_tests_run, g_tests_failed);
	return g_tests_failed ? 1 : 0;
}
