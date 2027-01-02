#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nnue.h"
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

	/* Turn-0 DIR_NONE: all orthogonal neighbors legal (4 interior, 3 edge, 2 corner). */
	ml = &pseudo_moves[SQ_F6][DIR_NONE];
	CHECK(ml->count == 4, " count=%u", ml->count);
	CHECK(move_list_contains(ml, SQ_F7) && move_list_contains(ml, SQ_G6) &&
	      move_list_contains(ml, SQ_F5) && move_list_contains(ml, SQ_E6));
	CHECK(pseudo_moves[SQ_A1][DIR_NONE].count == 2);
	CHECK(pseudo_moves[SQ_F1][DIR_NONE].count == 3);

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

	/* Single segment -> DIR_NONE (all 4 moves legal) */
	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2}],\"health\":100,\"length\":1}");
	CHECK(load_snake(&p, s, 0) && p.dir == DIR_NONE, " dir=%d", p.dir);
	cJSON_Delete(s);

	/* Stacked start segments -> DIR_NONE (all 4 moves legal on turn 0) */
	s = cJSON_Parse("{\"body\":[{\"x\":2,\"y\":2},{\"x\":2,\"y\":2},{\"x\":2,\"y\":2}],\"health\":100,\"length\":3}");
	CHECK(load_snake(&p, s, 0) && p.dir == DIR_NONE, " dir=%d", p.dir);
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

static void fill_dummy_nnue(struct nnue_net *net)
{
	u64 rng = 0x123456789abcdef0ULL;

	net->arch = NNUE_ARCH_V1;
	for (i32 f = 0; f < NNUE_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v1.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 255) - 127);
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v1.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_layer_stack *s = &net->v1.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_L1_SIZE; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_L2_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static void fill_dummy_nnue_v2(struct nnue_net *net)
{
	u64 rng = 0xfedcba9876543210ULL;

	net->arch = NNUE_ARCH_V2;
	for (i32 f = 0; f < NNUE_V2_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v2.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 165) - 82);
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v2.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_v2_layer_stack *s = &net->v2.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_L1_SIZE; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_L2_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static void test_nnue_features_bounds_and_symmetry(void)
{
	struct gamestate gs, swapped;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11, SQ_H11 };
	i32 fw[NNUE_MAX_ACTIVE], fb[NNUE_MAX_ACTIVE];
	i32 sw[NNUE_MAX_ACTIVE], sb[NNUE_MAX_ACTIVE];
	bool seen[NNUE_NUM_FEATURES] = { 0 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 95, 1);
	make_snake(&gs.black, b_segs, 4, 80, 0);
	bb_set_sq(&gs.food, SQ_F6);

	size_t nw = nnue_extract_features(&gs, 0, fw);
	size_t nb = nnue_extract_features(&gs, 1, fb);
	CHECK(nw == nb && nw > 0 && nw <= NNUE_MAX_ACTIVE, " nw=%zu nb=%zu", nw, nb);

	for (size_t i = 0; i < nw; i++) {
		CHECK(fw[i] >= 0 && fw[i] < NNUE_NUM_FEATURES, " feat=%d", fw[i]);
		CHECK(!seen[fw[i]], " duplicate feat=%d", fw[i]);
		seen[fw[i]] = true;
	}

	swapped = gs;
	swapped.white = gs.black;
	swapped.black = gs.white;
	size_t nsw = nnue_extract_features(&swapped, 0, sw);
	size_t nsb = nnue_extract_features(&swapped, 1, sb);
	CHECK(nsw == nb && nsb == nw);
	CHECK(memcmp(sw, fb, nb * sizeof(i32)) == 0, " white(swapped) must match black(orig)");
	CHECK(memcmp(sb, fw, nw * sizeof(i32)) == 0, " black(swapped) must match white(orig)");
}

static void test_nnue_incremental_matches_refresh(void)
{
	struct nnue_net *net = malloc(sizeof(*net));
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	const struct joint_move moves[] = {
		{ .white = SQ_B3, .black = SQ_J9 }, /* normal move */
		{ .white = SQ_B4, .black = SQ_J8 }, /* white eats, len_cmp flips to '>' */
		{ .white = SQ_B5, .black = SQ_J7 }, /* black eats, len_cmp flips back to '='; white grows */
		{ .white = SQ_B6, .black = SQ_J6 }, /* black grows */
	};

	CHECK(net != NULL);
	fill_dummy_nnue(net);

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 99, 0);
	make_snake(&gs.black, b_segs, 3, 99, 0);
	bb_set_sq(&gs.food, SQ_B4);
	bb_set_sq(&gs.food, SQ_J8);

	nnue_refresh(net, &acc, &gs);

	for (size_t i = 0; i < sizeof(moves) / sizeof(moves[0]); i++) {
		prev = gs;
		do_turn(&gs, moves[i], &u);
		nnue_update(net, &inc, &acc, &prev, &gs);
		nnue_refresh(net, &ref, &gs);
		CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0, " mismatch at ply %zu", i + 1);
		CHECK(nnue_eval_from_acc(net, &inc, &gs) == nnue_eval(net, &gs), " eval mismatch at ply %zu", i + 1);
		acc = inc;
	}

	/* In-place update (dst == src) must also match refresh. */
	prev = gs;
	do_turn(&gs, (struct joint_move){ .white = SQ_C6, .black = SQ_I6 }, &u);
	nnue_update(net, &acc, &acc, &prev, &gs);
	nnue_refresh(net, &ref, &gs);
	CHECK(memcmp(acc.v, ref.v, sizeof(acc.v)) == 0, " in-place mismatch");

	free(net);
}

static void test_nnue_bucket_bounds(void)
{
	struct gamestate gs;

	init_gamestate(&gs);
	gs.white.length = 3;
	gs.black.length = 3;
	CHECK(nnue_bucket(&gs) == 0);

	gs.white.length = 6;
	gs.black.length = 6;
	CHECK(nnue_bucket(&gs) == 1);

	gs.white.length = 60;
	gs.black.length = 60;
	CHECK(nnue_bucket(&gs) == NNUE_NUM_BUCKETS - 1);
}

static void test_nnue_load_roundtrip_and_reject_bad(void)
{
	const char *path = "/tmp/test_snake_nnue.bin";
	struct nnue_net *src = malloc(sizeof(*src));
	struct nnue_net *dst = calloc(1, sizeof(*dst));
	struct nnue_header h = {
		.magic = NNUE_MAGIC,
		.version = NNUE_VERSION,
		.num_features = (u32)NNUE_NUM_FEATURES,
		.ft_size = (u32)NNUE_FT_SIZE,
		.l1_size = (u32)NNUE_L1_SIZE,
		.l2_size = (u32)NNUE_L2_SIZE,
		.num_buckets = (u32)NNUE_NUM_BUCKETS,
		.qa = (u32)NNUE_QA,
		.qb = (u32)NNUE_QB,
		.eval_scale = (u32)NNUE_EVAL_SCALE,
	};
	struct gamestate gs;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	FILE *fp;

	CHECK(src != NULL && dst != NULL);
	fill_dummy_nnue(src);

	fp = fopen(path, "wb");
	CHECK(fp != NULL);
	CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
	CHECK(fwrite(src->v1.ft_weight, sizeof(src->v1.ft_weight), 1, fp) == 1);
	CHECK(fwrite(src->v1.ft_bias, sizeof(src->v1.ft_bias), 1, fp) == 1);
	CHECK(fwrite(src->v1.stacks, sizeof(src->v1.stacks), 1, fp) == 1);
	fclose(fp);

	CHECK(nnue_load(dst, path), " valid SNN1 file must load");

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 90, 0);
	make_snake(&gs.black, b_segs, 3, 90, 0);
	bb_set_sq(&gs.food, SQ_F6);
	CHECK(nnue_eval(src, &gs) == nnue_eval(dst, &gs), " loaded eval mismatch");

	/* Trailing byte must be rejected. */
	fp = fopen(path, "ab");
	fputc(0x55, fp);
	fclose(fp);
	CHECK(!nnue_load(dst, path), " trailing byte must fail");

	/* Bad magic must be rejected. */
	h.magic = 0xDEADBEEFu;
	fp = fopen(path, "wb");
	fwrite(&h, sizeof(h), 1, fp);
	fclose(fp);
	CHECK(!nnue_load(dst, path), " bad magic must fail");

	remove(path);
	free(src);
	free(dst);
}

static i32 ref_nnue_search(struct gamestate *gs, const struct nnue_net *net, i32 depth, i32 ply,
			   enum square *out_move);

static void test_nnue_v2_features_search_and_load(void)
{
	const char *path = "/tmp/test_snake_nnue_v2.bin";
	struct nnue_net *net = malloc(sizeof(*net));
	struct nnue_net *dst = calloc(1, sizeof(*dst));
	struct nnue_header h = {
		.magic = NNUE_V2_MAGIC,
		.version = NNUE_V2_VERSION,
		.num_features = (u32)NNUE_V2_NUM_FEATURES,
		.ft_size = (u32)NNUE_FT_SIZE,
		.l1_size = (u32)NNUE_L1_SIZE,
		.l2_size = (u32)NNUE_L2_SIZE,
		.num_buckets = (u32)NNUE_NUM_BUCKETS,
		.qa = (u32)NNUE_QA,
		.qb = (u32)NNUE_QB,
		.eval_scale = (u32)NNUE_EVAL_SCALE,
	};
	struct gamestate gs, prev;
	struct nnue_accumulator acc, inc, ref;
	struct undo_turn u;
	i32 local[NNUE_V2_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V2_NUM_FEATURES] = { 0 };
	const enum square w_segs[] = { SQ_A1, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_D3, SQ_E3, SQ_F3 };

	CHECK(net != NULL && dst != NULL);
	fill_dummy_nnue_v2(net);

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 95, 0);
	make_snake(&gs.black, b_segs, 3, 90, 0);
	bb_set_sq(&gs.food, SQ_B2);

	size_t n_loc = nnue_extract_v2_local_features(&gs, 0, local);
	CHECK(n_loc > 0 && n_loc <= NNUE_V2_MAX_LOCAL_ACTIVE);
	for (size_t i = 0; i < n_loc; i++) {
		CHECK(local[i] >= NNUE_NUM_FEATURES && local[i] < NNUE_V2_NUM_FEATURES, " local=%d", local[i]);
		CHECK(!seen[local[i]], " dup local=%d", local[i]);
		seen[local[i]] = true;
	}

	/* Incremental global acc + leaf local eval matches full refresh and brute-force search. */
	nnue_refresh(net, &acc, &gs);
	prev = gs;
	do_turn(&gs, (struct joint_move){ .white = SQ_A2, .black = SQ_D4 }, &u);
	nnue_update(net, &inc, &acc, &prev, &gs);
	nnue_refresh(net, &ref, &gs);
	CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
	CHECK(nnue_eval_from_acc(net, &inc, &gs) == nnue_eval(net, &gs));

	enum square ref_move = SQ_NONE;
	u64 nodes = 0;
	i32 ref_score = ref_nnue_search(&gs, net, 3, 0, &ref_move);
	struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
	/* Verify exact minimax score and that chosen best_move achieves it (ties may break differently). */
	struct move_list bm_chk;
	gen_legal_moves(&gs, &gs.black, &gs.white, &bm_chk);
	i32 chosen_worst = SCORE_INF;
	for (u8 bi = 0; bi < bm_chk.count; bi++) {
		struct undo_turn ut;
		do_turn(&gs, (struct joint_move){ .white = res.best_move, .black = bm_chk.sq[bi] }, &ut);
		i32 s = ref_nnue_search(&gs, net, 2, 1, nullptr);
		undo_turn(&gs, &ut);
		if (s < chosen_worst)
			chosen_worst = s;
	}
	CHECK(res.depth == 3 && res.score == ref_score && chosen_worst == ref_score,
	      " depth=%d score=%d (ref=%d) chosen_worst=%d move=%d (ref=%d)",
	      res.depth, res.score, ref_score, chosen_worst, res.best_move, ref_move);

	/* Verify Lazy SMP (4 threads) matches exact minimax score under ASan + UBSan. */
	u64 mt_nodes = 0;
	search_set_threads(4);
	struct search_result res_mt = iterative_deepening_ex(&gs, 3, net, &mt_nodes, 0);
	search_set_threads(1);
	i32 mt_worst = SCORE_INF;
	for (u8 bi = 0; bi < bm_chk.count; bi++) {
		struct undo_turn ut;
		do_turn(&gs, (struct joint_move){ .white = res_mt.best_move, .black = bm_chk.sq[bi] }, &ut);
		i32 s = ref_nnue_search(&gs, net, 2, 1, nullptr);
		undo_turn(&gs, &ut);
		if (s < mt_worst)
			mt_worst = s;
	}
	CHECK(res_mt.depth == 3 && res_mt.score == ref_score && mt_worst == ref_score && mt_nodes > 0,
	      " mt depth=%d score=%d (ref=%d) worst=%d nodes=%llu",
	      res_mt.depth, res_mt.score, ref_score, mt_worst, (unsigned long long)mt_nodes);

	/* SNN2 round-trip load. */
	FILE *fp = fopen(path, "wb");
	CHECK(fp != NULL);
	CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
	CHECK(fwrite(net->v2.ft_weight, sizeof(net->v2.ft_weight), 1, fp) == 1);
	CHECK(fwrite(net->v2.ft_bias, sizeof(net->v2.ft_bias), 1, fp) == 1);
	CHECK(fwrite(net->v2.stacks, sizeof(net->v2.stacks), 1, fp) == 1);
	fclose(fp);
	CHECK(nnue_load(dst, path) && dst->arch == NNUE_ARCH_V2);
	CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

	remove(path);
	free(net);
	free(dst);
}

static void fill_dummy_nnue_v3(struct nnue_net *net)
{
	u64 rng = 0x0badc0de12345678ULL;

	net->arch = NNUE_ARCH_V3;
	for (i32 f = 0; f < NNUE_V3_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v3.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 141) - 70);
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v3.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_v2_layer_stack *s = &net->v3.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_L1_SIZE; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_L2_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static void test_nnue_v3_features_search_and_load(void)
{
	const char *path = "/tmp/test_snake_nnue_v3.bin";
	struct nnue_net *net = malloc(sizeof(*net));
	struct nnue_net *dst = calloc(1, sizeof(*dst));
	struct nnue_header h = {
		.magic = NNUE_V3_MAGIC,
		.version = NNUE_V3_VERSION,
		.num_features = (u32)NNUE_V3_NUM_FEATURES,
		.ft_size = (u32)NNUE_FT_SIZE,
		.l1_size = (u32)NNUE_L1_SIZE,
		.l2_size = (u32)NNUE_L2_SIZE,
		.num_buckets = (u32)NNUE_NUM_BUCKETS,
		.qa = (u32)NNUE_QA,
		.qb = (u32)NNUE_QB,
		.eval_scale = (u32)NNUE_EVAL_SCALE,
	};
	struct gamestate gs, prev;
	struct nnue_accumulator acc, inc, ref;
	struct undo_turn u;
	i32 glob[NNUE_MAX_ACTIVE];
	i32 local[NNUE_V3_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V3_NUM_FEATURES] = { 0 };
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	CHECK(net != NULL && dst != NULL);
	fill_dummy_nnue_v3(net);

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 55, 0);
	make_snake(&gs.black, b_segs, 3, 12, 0);
	gs.white.length = 52; /* exercise high-length thermometer bins */
	bb_set_sq(&gs.food, SQ_B3);
	bb_set_sq(&gs.food, SQ_F6);

	size_t n_g = nnue_extract_v3_global_features(&gs, 0, glob);
	size_t n_l = nnue_extract_v3_local_features(&gs, 0, local);
	CHECK(n_g > 0 && n_g <= NNUE_MAX_ACTIVE);
	CHECK(n_l > 0 && n_l <= NNUE_V3_MAX_LOCAL_ACTIVE);
	for (size_t i = 0; i < n_g; i++) {
		CHECK(glob[i] >= 0 && glob[i] < NNUE_V3_GLOBAL_FEATURES, " g=%d", glob[i]);
		CHECK(!seen[glob[i]], " dup g=%d", glob[i]);
		seen[glob[i]] = true;
	}
	for (size_t i = 0; i < n_l; i++) {
		CHECK(local[i] >= NNUE_V3_GLOBAL_FEATURES && local[i] < NNUE_V3_NUM_FEATURES, " l=%d", local[i]);
		CHECK(!seen[local[i]], " dup l=%d", local[i]);
		seen[local[i]] = true;
	}

	/* Incremental global update + leaf local/topo eval matches full refresh and brute-force search. */
	nnue_refresh(net, &acc, &gs);
	prev = gs;
	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
	nnue_update(net, &inc, &acc, &prev, &gs);
	nnue_refresh(net, &ref, &gs);
	CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
	CHECK(nnue_eval_from_acc(net, &inc, &gs) == nnue_eval(net, &gs));

	enum square ref_move = SQ_NONE;
	u64 nodes = 0;
	i32 ref_score = ref_nnue_search(&gs, net, 3, 0, &ref_move);
	struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
	/* Verify exact minimax score and that chosen best_move achieves it (ties may break differently). */
	struct move_list bm_chk;
	gen_legal_moves(&gs, &gs.black, &gs.white, &bm_chk);
	i32 chosen_worst = SCORE_INF;
	for (u8 bi = 0; bi < bm_chk.count; bi++) {
		struct undo_turn ut;
		do_turn(&gs, (struct joint_move){ .white = res.best_move, .black = bm_chk.sq[bi] }, &ut);
		i32 s = ref_nnue_search(&gs, net, 2, 1, nullptr);
		undo_turn(&gs, &ut);
		if (s < chosen_worst)
			chosen_worst = s;
	}
	CHECK(res.depth == 3 && res.score == ref_score && chosen_worst == ref_score,
	      " depth=%d score=%d (ref=%d) chosen_worst=%d move=%d (ref=%d)",
	      res.depth, res.score, ref_score, chosen_worst, res.best_move, ref_move);

	/* Verify Lazy SMP (4 threads) matches exact minimax score under ASan + UBSan. */
	u64 mt_nodes = 0;
	search_set_threads(4);
	struct search_result res_mt = iterative_deepening_ex(&gs, 3, net, &mt_nodes, 0);
	search_set_threads(1);
	i32 mt_worst = SCORE_INF;
	for (u8 bi = 0; bi < bm_chk.count; bi++) {
		struct undo_turn ut;
		do_turn(&gs, (struct joint_move){ .white = res_mt.best_move, .black = bm_chk.sq[bi] }, &ut);
		i32 s = ref_nnue_search(&gs, net, 2, 1, nullptr);
		undo_turn(&gs, &ut);
		if (s < mt_worst)
			mt_worst = s;
	}
	CHECK(res_mt.depth == 3 && res_mt.score == ref_score && mt_worst == ref_score && mt_nodes > 0,
	      " mt depth=%d score=%d (ref=%d) worst=%d nodes=%llu",
	      res_mt.depth, res_mt.score, ref_score, mt_worst, (unsigned long long)mt_nodes);

	/* Test SNN3 round-trip load and separated-pocket detection. */
	FILE *fp = fopen(path, "wb");
	CHECK(fp != NULL);
	CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
	CHECK(fwrite(net->v3.ft_weight, sizeof(net->v3.ft_weight), 1, fp) == 1);
	CHECK(fwrite(net->v3.ft_bias, sizeof(net->v3.ft_bias), 1, fp) == 1);
	CHECK(fwrite(net->v3.stacks, sizeof(net->v3.stacks), 1, fp) == 1);
	fclose(fp);
	CHECK(nnue_load(dst, path) && dst->arch == NNUE_ARCH_V3);
	CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

	/* Vertical wall across file F splits board -> separated feature must fire. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 80, 0);
	make_snake(&gs.black, b_segs, 3, 80, 0);
	for (enum rank r = RANK_1; r < RANK_NB; r++)
		bb_set_sq(&gs.white.body, make_sq(r, FILE_F));
	n_l = nnue_extract_v3_local_features(&gs, 0, local);
	bool found_sep = false;
	for (size_t i = 0; i < n_l; i++) {
		if (local[i] == NNUE_V3_SEPARATED)
			found_sep = true;
	}
	CHECK(found_sep, " expected separated bit across vertical wall");

	/* Pinch-point head: Black's head at F6 seals a vertical wall on file F, touching
	 * both left (52) and right (53) components while White (B2) only reaches left (52). */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 80, 0);
	const enum square b_pinch[] = { SQ_F6, SQ_F5, SQ_F4 };
	make_snake(&gs.black, b_pinch, 3, 80, 0);
	for (enum rank r = RANK_1; r < RANK_NB; r++) {
		if (r != RANK_6)
			bb_set_sq(&gs.white.body, make_sq(r, FILE_F));
	}
	i32 lw[NNUE_V3_MAX_LOCAL_ACTIVE], lb[NNUE_V3_MAX_LOCAL_ACTIVE];
	size_t n_lw = nnue_extract_v3_local_features(&gs, 0, lw);
	size_t n_lb = nnue_extract_v3_local_features(&gs, 1, lb);
	bool w_us_62 = false, w_them_92 = false, b_us_92 = false, b_them_62 = false, pinch_sep = false;
	for (size_t i = 0; i < n_lw; i++) {
		if (lw[i] == NNUE_V3_US_REACH + 12)
			w_us_62 = true;
		if (lw[i] == NNUE_V3_THEM_REACH + 14)
			w_them_92 = true;
		if (lw[i] == NNUE_V3_SEPARATED)
			pinch_sep = true;
	}
	for (size_t i = 0; i < n_lb; i++) {
		if (lb[i] == NNUE_V3_US_REACH + 14)
			b_us_92 = true;
		if (lb[i] == NNUE_V3_THEM_REACH + 12)
			b_them_62 = true;
	}
	CHECK(!pinch_sep && !w_us_62 && w_them_92 && b_us_92 && !b_them_62,
	      " pinch-point reachability mismatch (sep=%d w62=%d wt92=%d b92=%d bt62=%d)",
	      pinch_sep, w_us_62, w_them_92, b_us_92, b_them_62);

	remove(path);
	free(net);
	free(dst);
}

static void fill_dummy_nnue_v4(struct nnue_net *net)
{
	u64 rng = 0x9e3779b97f4a7c15ULL;

	net->arch = NNUE_ARCH_V4;
	for (i32 f = 0; f < NNUE_V4_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v4.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 133) - 66);
		}
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v4.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v4.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_v4_layer_stack *s = &net->v4.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static void test_nnue_v4_features_search_and_load(void)
{
	struct nnue_net *net = malloc(sizeof(*net));
	struct nnue_net *dst = malloc(sizeof(*dst));
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	i32 local[NNUE_V4_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V4_NUM_FEATURES] = { 0 };
	const char *path = "/tmp/test_snn4.bin";
	struct nnue_header h = {
		.magic = NNUE_V4_MAGIC,
		.version = NNUE_V4_VERSION,
		.num_features = NNUE_V4_NUM_FEATURES,
		.ft_size = NNUE_V4_FT_SIZE,
		.l1_size = NNUE_L1_SIZE,
		.l2_size = NNUE_L2_SIZE,
		.num_buckets = NNUE_NUM_BUCKETS,
		.qa = NNUE_QA,
		.qb = NNUE_QB,
		.eval_scale = NNUE_EVAL_SCALE,
	};

	CHECK(net != NULL && dst != NULL);
	fill_dummy_nnue_v4(net);

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 95, 0);
	make_snake(&gs.black, b_segs, 3, 95, 0);
	bb_set_sq(&gs.food, SQ_B4);
	bb_set_sq(&gs.food, SQ_F6);

	size_t n_l = nnue_extract_v4_local_features(&gs, 0, local);
	CHECK(n_l > 0 && n_l <= NNUE_V4_MAX_LOCAL_ACTIVE);
	for (size_t i = 0; i < n_l; i++) {
		CHECK(local[i] >= NNUE_V3_GLOBAL_FEATURES && local[i] < NNUE_V4_NUM_FEATURES, " l=%d", local[i]);
		CHECK(!seen[local[i]], " dup l=%d", local[i]);
		seen[local[i]] = true;
	}

	nnue_refresh(net, &acc, &gs);
	prev = gs;
	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
	nnue_update(net, &inc, &acc, &prev, &gs);
	nnue_refresh(net, &ref, &gs);
	CHECK(memcmp(inc.v4, ref.v4, sizeof(inc.v4)) == 0);
	CHECK(memcmp(inc.psqt, ref.psqt, sizeof(inc.psqt)) == 0);
	CHECK(nnue_eval_from_acc(net, &inc, &gs) == nnue_eval(net, &gs));

	/* SNN4 round-trip load and 4-thread Lazy SMP exact minimax parity. */
	FILE *fp = fopen(path, "wb");
	CHECK(fp != NULL);
	CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
	CHECK(fwrite(net->v4.ft_weight, sizeof(net->v4.ft_weight), 1, fp) == 1);
	CHECK(fwrite(net->v4.ft_bias, sizeof(net->v4.ft_bias), 1, fp) == 1);
	CHECK(fwrite(net->v4.psqt_weight, sizeof(net->v4.psqt_weight), 1, fp) == 1);
	CHECK(fwrite(net->v4.stacks, sizeof(net->v4.stacks), 1, fp) == 1);
	fclose(fp);
	CHECK(nnue_load(dst, path) && dst->arch == NNUE_ARCH_V4);
	CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

	i32 ref_score = ref_nnue_search(&gs, net, 3, 0, nullptr);
	u64 nodes = 0;
	search_set_threads(4);
	struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
	search_set_threads(1);
	CHECK(res.depth == 3 && res.score == ref_score && nodes > 0,
	      " v4 depth=%d score=%d ref=%d", res.depth, res.score, ref_score);

	remove(path);
	free(net);
	free(dst);
}

static void fill_dummy_nnue_v5(struct nnue_net *net)
{
	u64 rng = 0x517cc1b727220a95ULL;

	net->arch = NNUE_ARCH_V5;
	for (i32 f = 0; f < NNUE_V5_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v5.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 117) - 58);
		}
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v5.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v5.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_v4_layer_stack *s = &net->v5.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static void fill_dummy_nnue_v5s(struct nnue_net *net)
{
	u64 rng = 0xd6e8feb86659fd93ULL;

	net->arch = NNUE_ARCH_V5S;
	for (i32 f = 0; f < NNUE_V5_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v5s.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 117) - 58);
		}
		for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v5s.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v5s.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_NUM_BUCKETS; b++) {
		struct nnue_v5s_layer_stack *s = &net->v5s.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
}

static bool has_feat(const i32 *arr, size_t n, i32 target)
{
	for (size_t i = 0; i < n; i++) {
		if (arr[i] == target)
			return true;
	}
	return false;
}

static void test_nnue_v5_features_search_and_load(void)
{
	struct nnue_net *net = malloc(sizeof(*net));
	struct nnue_net *dst = malloc(sizeof(*dst));
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	i32 glob[NNUE_MAX_ACTIVE];
	i32 local[NNUE_V5_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V5_NUM_FEATURES] = { 0 };
	u8 vacate[SQUARE_NB] = { 0 };

	CHECK(net != NULL && dst != NULL);

	/* Tail-chase uncoiling: head A1 walled in by A2 and own tail B1. */
	const enum square w_coil[] = { SQ_A1, SQ_A2, SQ_B2, SQ_B1 };
	init_gamestate(&gs);
	make_snake(&gs.white, w_coil, 4, 90, 0);
	make_snake(&gs.black, b_segs, 3, 90, 0);
	fill_player_vacate(&gs.white, vacate);
	fill_player_vacate(&gs.black, vacate);
	CHECK(vacate[SQ_B1] == 1 && vacate[SQ_B2] == 2 && vacate[SQ_A2] == 3);

	size_t n_g = nnue_extract_v3_global_features(&gs, 0, glob);
	size_t n_l = nnue_extract_v5_local_features(&gs, 0, vacate, player_tail_sq(&gs.white),
						    player_tail_sq(&gs.black), local);
	CHECK(n_g > 0 && n_g <= NNUE_MAX_ACTIVE);
	CHECK(n_l > 0 && n_l <= NNUE_V5_MAX_LOCAL_ACTIVE);
	for (size_t i = 0; i < n_g; i++) {
		CHECK(glob[i] >= 0 && glob[i] < NNUE_V3_GLOBAL_FEATURES, " g=%d", glob[i]);
		CHECK(!seen[glob[i]], " dup g=%d", glob[i]);
		seen[glob[i]] = true;
	}
	for (size_t i = 0; i < n_l; i++) {
		CHECK(local[i] >= NNUE_V3_GLOBAL_FEATURES && local[i] < NNUE_V5_NUM_FEATURES, " l=%d", local[i]);
		CHECK(!seen[local[i]], " dup l=%d", local[i]);
		seen[local[i]] = true;
	}
	/* Static reach=0 while time-aware reach escapes past vacating tail at step 1. */
	CHECK(!has_feat(local, n_l, NNUE_V3_US_REACH + 0));
	CHECK(!has_feat(local, n_l, NNUE_V5_US_TAIL_STATIC));
	CHECK(has_feat(local, n_l, NNUE_V5_US_TAIL_BFS + 0));
	CHECK(has_feat(local, n_l, NNUE_V5_TV_US_CAN_TAIL));
	CHECK(has_feat(local, n_l, NNUE_V5_US_TV_REACH + 15));

	/* With grow=1, tail stays stuck on step 1 -> cannot escape. */
	memset(vacate, 0, sizeof(vacate));
	gs.white.grow = 1;
	fill_player_vacate(&gs.white, vacate);
	fill_player_vacate(&gs.black, vacate);
	CHECK(vacate[SQ_B1] == 2);
	n_l = nnue_extract_v5_local_features(&gs, 0, vacate, player_tail_sq(&gs.white),
					     player_tail_sq(&gs.black), local);
	CHECK(!has_feat(local, n_l, NNUE_V5_TV_US_CAN_TAIL));
	CHECK(!has_feat(local, n_l, NNUE_V5_US_TV_REACH + 0));

	/* Test both SNN5 (FT=384) and SNN5s (FT=256): incremental, vacate parity, load, Lazy SMP. */
	for (int variant = 0; variant < 2; variant++) {
		bool is_small = variant == 1;
		const char *path = is_small ? "/tmp/test_snn5s.bin" : "/tmp/test_snn5.bin";
		struct nnue_header h = {
			.magic = NNUE_V5_MAGIC,
			.version = NNUE_V5_VERSION,
			.num_features = NNUE_V5_NUM_FEATURES,
			.ft_size = is_small ? NNUE_FT_SIZE : NNUE_V4_FT_SIZE,
			.l1_size = NNUE_L1_SIZE,
			.l2_size = NNUE_L2_SIZE,
			.num_buckets = NNUE_NUM_BUCKETS,
			.qa = NNUE_QA,
			.qb = NNUE_QB,
			.eval_scale = NNUE_EVAL_SCALE,
		};

		if (is_small)
			fill_dummy_nnue_v5s(net);
		else
			fill_dummy_nnue_v5(net);

		init_gamestate(&gs);
		make_snake(&gs.white, w_segs, 3, 95, 0);
		make_snake(&gs.black, b_segs, 3, 95, 0);
		bb_set_sq(&gs.food, SQ_B3);
		bb_set_sq(&gs.food, SQ_F6);

		nnue_refresh(net, &acc, &gs);
		prev = gs;
		do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
		nnue_update(net, &inc, &acc, &prev, &gs);
		nnue_refresh(net, &ref, &gs);
		if (is_small)
			CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
		else
			CHECK(memcmp(inc.v4, ref.v4, sizeof(inc.v4)) == 0);
		CHECK(memcmp(inc.psqt, ref.psqt, sizeof(inc.psqt)) == 0);

		memset(vacate, 0, sizeof(vacate));
		fill_player_vacate(&gs.white, vacate);
		fill_player_vacate(&gs.black, vacate);
		i32 e_inc = nnue_eval_from_acc(net, &inc, &gs);
		i32 e_ref = nnue_eval(net, &gs);
		i32 e_vac = nnue_eval_v5_with_vacate(net, &gs, vacate, player_tail_sq(&gs.white),
						     player_tail_sq(&gs.black));
		CHECK(e_inc == e_ref && e_ref == e_vac, " v=%d %d/%d/%d", variant, e_inc, e_ref, e_vac);

		FILE *fp = fopen(path, "wb");
		CHECK(fp != NULL);
		CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
		if (is_small) {
			CHECK(fwrite(net->v5s.ft_weight, sizeof(net->v5s.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v5s.ft_bias, sizeof(net->v5s.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v5s.psqt_weight, sizeof(net->v5s.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v5s.stacks, sizeof(net->v5s.stacks), 1, fp) == 1);
		} else {
			CHECK(fwrite(net->v5.ft_weight, sizeof(net->v5.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v5.ft_bias, sizeof(net->v5.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v5.psqt_weight, sizeof(net->v5.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v5.stacks, sizeof(net->v5.stacks), 1, fp) == 1);
		}
		fclose(fp);
		CHECK(nnue_load(dst, path) && dst->arch == (is_small ? NNUE_ARCH_V5S : NNUE_ARCH_V5));
		CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

		i32 ref_score = ref_nnue_search(&gs, net, 3, 0, nullptr);
		u64 nodes = 0;
		search_set_threads(4);
		struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
		search_set_threads(1);
		CHECK(res.depth == 3 && res.score == ref_score && nodes > 0,
		      " v=%d depth=%d score=%d ref=%d", variant, res.depth, res.score, ref_score);
		remove(path);
	}

	free(net);
	free(dst);
}

static void fill_dummy_nnue_v6(struct nnue_net *net)
{
	u64 rng = 0x243f6a8885a308d3ULL;

	net->arch = NNUE_ARCH_V6;
	for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v6.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 133) - 66);
		}
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v6.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v6.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++) {
		struct nnue_v4_layer_stack *s = &net->v6.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void fill_dummy_nnue_v6s(struct nnue_net *net)
{
	u64 rng = 0x13198a2e03707344ULL;

	net->arch = NNUE_ARCH_V6S;
	for (i32 f = 0; f < NNUE_V6_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v6s.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 133) - 66);
		}
		for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v6s.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v6s.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V6_NUM_BUCKETS; b++) {
		struct nnue_v5s_layer_stack *s = &net->v6s.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void test_nnue_v6_features_search_and_load(void)
{
	struct nnue_net *net = nnue_alloc();
	struct nnue_net *dst = nnue_alloc();
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	i32 glob[NNUE_MAX_ACTIVE];
	i32 local[NNUE_V6_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V6_NUM_FEATURES] = { 0 };
	u8 vacate[SQUARE_NB] = { 0 };
	bool tv_sep = false;

	CHECK(net != NULL && dst != NULL);

	/* Checkerboard parity trap: head B2 (even) surrounded so only {A2, B3, C2, B1} (4 odd) are reachable. */
	const enum square w_par[] = { SQ_B2, SQ_A1, SQ_A3, SQ_C3, SQ_C1, SQ_D2, SQ_B4, SQ_A4 };
	init_gamestate(&gs);
	make_snake(&gs.white, w_par, 3, 90, 0);
	gs.white.body = (struct bitboard){ 0, 0 };
	for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
		if (sq != SQ_B2 && sq != SQ_A2 && sq != SQ_B3 && sq != SQ_C2 && sq != SQ_B1)
			bb_set_sq(&gs.white.body, sq);
	}
	make_snake(&gs.black, b_segs, 3, 90, 0);
	gs.black.body = (struct bitboard){ 0, 0 };
	gs.white.head = SQ_B2;
	gs.black.head = SQ_J10;
	gs.white.length = 3;
	/* Fill vacate with 127 so walls stay blocked during parity check. */
	memset(vacate, 127, sizeof(vacate));
	size_t n_g = nnue_extract_v3_global_features(&gs, 0, glob);
	size_t n_l = nnue_extract_v6_local_features(&gs, 0, vacate, SQ_NONE, SQ_NONE, local, &tv_sep);
	CHECK(n_g > 0 && n_g <= NNUE_MAX_ACTIVE);
	CHECK(n_l > 0 && n_l <= NNUE_V6_MAX_LOCAL_ACTIVE);
	for (size_t i = 0; i < n_g; i++) {
		CHECK(glob[i] >= 0 && glob[i] < NNUE_V3_GLOBAL_FEATURES, " g=%d", glob[i]);
		CHECK(!seen[glob[i]], " dup g=%d", glob[i]);
		seen[glob[i]] = true;
	}
	for (size_t i = 0; i < n_l; i++) {
		CHECK(local[i] >= NNUE_V3_GLOBAL_FEATURES && local[i] < NNUE_V6_NUM_FEATURES, " l=%d", local[i]);
		CHECK(!seen[local[i]], " dup l=%d", local[i]);
		seen[local[i]] = true;
	}
	/* reach=4 >= len=3 (margin=+1), but max_steps=1 < len=3 (par_margin=-2, waste=3). */
	CHECK(tv_sep);
	CHECK(has_feat(local, n_l, NNUE_V6_TV_SEPARATED));
	CHECK(has_feat(local, n_l, NNUE_V6_TV_US_MARGIN + 3));
	CHECK(has_feat(local, n_l, NNUE_V6_TV_US_PAR_MARGIN + 2));
	CHECK(has_feat(local, n_l, NNUE_V6_US_PAR_WASTE + 0));
	CHECK(has_feat(local, n_l, NNUE_V6_US_PAR_WASTE + 1));
	CHECK(!has_feat(local, n_l, NNUE_V6_US_PAR_WASTE + 2));

	/* Opponent tail reachability: White head C1 is adjacent to vacating Black tail D1 (step 1). */
	const enum square w_cut[] = { SQ_C1, SQ_B1, SQ_A1 };
	const enum square b_cut[] = { SQ_D3, SQ_D2, SQ_D1 };
	init_gamestate(&gs);
	make_snake(&gs.white, w_cut, 3, 90, 0);
	make_snake(&gs.black, b_cut, 3, 90, 0);
	memset(vacate, 0, sizeof(vacate));
	fill_player_vacate(&gs.white, vacate);
	fill_player_vacate(&gs.black, vacate);
	n_l = nnue_extract_v6_local_features(&gs, 0, vacate, player_tail_sq(&gs.white),
					     player_tail_sq(&gs.black), local, &tv_sep);
	CHECK(!tv_sep);
	CHECK(has_feat(local, n_l, NNUE_V6_US_OPP_TAIL_BFS + 0));
	CHECK(has_feat(local, n_l, NNUE_V6_TV_US_CAN_OPP_TAIL));

	/* Both SNN6 (FT=384) and SNN6s (FT=256): incremental, vacate parity, load, Lazy SMP. */
	for (int variant = 0; variant < 2; variant++) {
		bool is_small = variant == 1;
		const char *path = is_small ? "/tmp/test_snn6s.bin" : "/tmp/test_snn6.bin";
		struct nnue_header h = {
			.magic = NNUE_V6_MAGIC,
			.version = NNUE_V6_VERSION,
			.num_features = NNUE_V6_NUM_FEATURES,
			.ft_size = is_small ? NNUE_FT_SIZE : NNUE_V4_FT_SIZE,
			.l1_size = NNUE_L1_SIZE,
			.l2_size = NNUE_L2_SIZE,
			.num_buckets = NNUE_V6_NUM_BUCKETS,
			.qa = NNUE_QA,
			.qb = NNUE_QB,
			.eval_scale = NNUE_EVAL_SCALE,
		};

		if (is_small)
			fill_dummy_nnue_v6s(net);
		else
			fill_dummy_nnue_v6(net);

		init_gamestate(&gs);
		make_snake(&gs.white, w_segs, 3, 95, 0);
		make_snake(&gs.black, b_segs, 3, 95, 0);
		bb_set_sq(&gs.food, SQ_B3);
		bb_set_sq(&gs.food, SQ_F6);

		nnue_refresh(net, &acc, &gs);
		prev = gs;
		do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
		nnue_update(net, &inc, &acc, &prev, &gs);
		nnue_refresh(net, &ref, &gs);
		if (is_small)
			CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
		else
			CHECK(memcmp(inc.v4, ref.v4, sizeof(inc.v4)) == 0);
		CHECK(memcmp(inc.psqt, ref.psqt, sizeof(inc.psqt)) == 0);

		memset(vacate, 0, sizeof(vacate));
		fill_player_vacate(&gs.white, vacate);
		fill_player_vacate(&gs.black, vacate);
		i32 e_inc = nnue_eval_from_acc(net, &inc, &gs);
		i32 e_ref = nnue_eval(net, &gs);
		i32 e_vac = nnue_eval_v5_with_vacate(net, &gs, vacate, player_tail_sq(&gs.white),
						     player_tail_sq(&gs.black));
		CHECK(e_inc == e_ref && e_ref == e_vac, " v=%d %d/%d/%d", variant, e_inc, e_ref, e_vac);

		FILE *fp = fopen(path, "wb");
		CHECK(fp != NULL);
		CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
		if (is_small) {
			CHECK(fwrite(net->v6s.ft_weight, sizeof(net->v6s.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v6s.ft_bias, sizeof(net->v6s.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v6s.psqt_weight, sizeof(net->v6s.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v6s.stacks, sizeof(net->v6s.stacks), 1, fp) == 1);
		} else {
			CHECK(fwrite(net->v6.ft_weight, sizeof(net->v6.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v6.ft_bias, sizeof(net->v6.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v6.psqt_weight, sizeof(net->v6.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v6.stacks, sizeof(net->v6.stacks), 1, fp) == 1);
		}
		fclose(fp);
		CHECK(nnue_load(dst, path) && dst->arch == (is_small ? NNUE_ARCH_V6S : NNUE_ARCH_V6));
		CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

		i32 ref_score = ref_nnue_search(&gs, net, 3, 0, nullptr);
		u64 nodes = 0;
		search_set_threads(4);
		struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
		search_set_threads(1);
		CHECK(res.depth == 3 && res.score == ref_score && nodes > 0,
		      " v=%d depth=%d score=%d ref=%d", variant, res.depth, res.score, ref_score);
		remove(path);
	}

	free(net);
	free(dst);
}

static void fill_dummy_nnue_v7(struct nnue_net *net)
{
	u64 rng = 0x9e3779b97f4a7c15ULL;

	net->arch = NNUE_ARCH_V7;
	for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v7.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 127) - 63);
		}
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v7.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v7.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
		struct nnue_v4_layer_stack *s = &net->v7.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void fill_dummy_nnue_v7s(struct nnue_net *net)
{
	u64 rng = 0xd1b54a32d192ed03ULL;

	net->arch = NNUE_ARCH_V7S;
	for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v7s.ft_weight[f][i] = (i16)((i32)((rng >> 56) % 127) - 63);
		}
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v7s.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v7s.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
		struct nnue_v5s_layer_stack *s = &net->v7s.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QA * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void test_nnue_v7_features_search_and_load(void)
{
	struct nnue_net *net = nnue_alloc();
	struct nnue_net *dst = nnue_alloc();
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	i32 glob[NNUE_MAX_ACTIVE];
	i32 local[NNUE_V7_MAX_LOCAL_ACTIVE];
	bool seen[NNUE_V7_NUM_FEATURES] = { 0 };
	u8 vacate[SQUARE_NB];
	i32 bucket = -1;

	CHECK(net != NULL && dst != NULL);

	/* Split-chamber pinch trap: White head C2 separates {B2, A2} (2 squares, tail at A2) and {D2} (1 square). */
	init_gamestate(&gs);
	gs.white.body = (struct bitboard){ 0, 0 };
	gs.black.body = (struct bitboard){ 0, 0 };
	for (enum square sq = SQ_A1; sq < SQUARE_NB; sq++) {
		if (sq != SQ_A2 && sq != SQ_B2 && sq != SQ_C2 && sq != SQ_D2 && sq != SQ_J10 && sq != SQ_J9)
			bb_set_sq(&gs.white.body, sq);
	}
	gs.white.head = SQ_C2;
	gs.white.length = 4;
	gs.white.health = 2;
	gs.black.head = SQ_J10;
	gs.black.length = 3;
	gs.black.health = 50;
	memset(vacate, 127, sizeof(vacate));
	size_t n_g = nnue_extract_v3_global_features(&gs, 0, glob);
	size_t n_l = nnue_extract_v7_local_features(&gs, 0, vacate, SQ_A2, SQ_NONE, local, &bucket);
	CHECK(n_g > 0 && n_g <= NNUE_MAX_ACTIVE);
	CHECK(n_l > 0 && n_l <= NNUE_V7_MAX_LOCAL_ACTIVE);
	CHECK(bucket == 8, " expected sep_mid bucket 8 for tot_len=7, got %d", bucket);
	for (size_t i = 0; i < n_g; i++) {
		CHECK(glob[i] >= 0 && glob[i] < NNUE_V3_GLOBAL_FEATURES, " g=%d", glob[i]);
		CHECK(!seen[glob[i]], " dup g=%d", glob[i]);
		seen[glob[i]] = true;
	}
	for (size_t i = 0; i < n_l; i++) {
		CHECK(local[i] >= NNUE_V3_GLOBAL_FEATURES && local[i] < NNUE_V7_NUM_FEATURES, " l=%d", local[i]);
		CHECK(!seen[local[i]], " dup l=%d", local[i]);
		seen[local[i]] = true;
	}
	/* Total reach=3 (margin=-1), best chamber=2 (margin=-2, <0 and >=-3), split=1, tail in best chamber=1, no food=1. */
	CHECK(has_feat(local, n_l, NNUE_V7_US_SPLIT));
	CHECK(has_feat(local, n_l, NNUE_V7_US_CHAMBER_MARGIN + 2));
	CHECK(!has_feat(local, n_l, NNUE_V7_US_CHAMBER_MARGIN + 1));
	CHECK(has_feat(local, n_l, NNUE_V7_US_CHAMBER_TAIL));
	CHECK(has_feat(local, n_l, NNUE_V7_US_STARVE + 0));
	CHECK(has_feat(local, n_l, NNUE_V7_US_STARVE + 1));

	/* Check late separated bucket 9 (tot_len >= 46) and exact food starvation boundary (hp=1, bfs=1 survives). */
	bb_set_sq(&gs.food, SQ_D2);
	gs.white.health = 1;
	gs.white.length = 26;
	gs.black.length = 20;
	n_l = nnue_extract_v7_local_features(&gs, 0, vacate, SQ_A2, SQ_NONE, local, &bucket);
	CHECK(bucket == 9, " expected sep_late bucket 9 for tot_len=46, got %d", bucket);
	CHECK(!has_feat(local, n_l, NNUE_V7_US_STARVE + 0));
	CHECK(!has_feat(local, n_l, NNUE_V7_US_STARVE + 1));
	CHECK(has_feat(local, n_l, NNUE_V7_US_STARVE + 2));

	/* Both SNN7 (FT=384) and SNN7s (FT=256): incremental, vacate parity, load, Lazy SMP. */
	for (int variant = 0; variant < 2; variant++) {
		bool is_small = variant == 1;
		const char *path = is_small ? "/tmp/test_snn7s.bin" : "/tmp/test_snn7.bin";
		struct nnue_header h = {
			.magic = NNUE_V7_MAGIC,
			.version = NNUE_V7_VERSION,
			.num_features = NNUE_V7_NUM_FEATURES,
			.ft_size = is_small ? NNUE_FT_SIZE : NNUE_V4_FT_SIZE,
			.l1_size = NNUE_L1_SIZE,
			.l2_size = NNUE_L2_SIZE,
			.num_buckets = NNUE_V7_NUM_BUCKETS,
			.qa = NNUE_QA,
			.qb = NNUE_QB,
			.eval_scale = NNUE_EVAL_SCALE,
		};

		if (is_small)
			fill_dummy_nnue_v7s(net);
		else
			fill_dummy_nnue_v7(net);

		init_gamestate(&gs);
		make_snake(&gs.white, w_segs, 3, 95, 0);
		make_snake(&gs.black, b_segs, 3, 95, 0);
		bb_set_sq(&gs.food, SQ_B3);
		bb_set_sq(&gs.food, SQ_F6);

		nnue_refresh(net, &acc, &gs);
		prev = gs;
		do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
		nnue_update(net, &inc, &acc, &prev, &gs);
		nnue_refresh(net, &ref, &gs);
		if (is_small)
			CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
		else
			CHECK(memcmp(inc.v4, ref.v4, sizeof(inc.v4)) == 0);
		CHECK(memcmp(inc.psqt, ref.psqt, sizeof(inc.psqt)) == 0);

		memset(vacate, 0, sizeof(vacate));
		fill_player_vacate(&gs.white, vacate);
		fill_player_vacate(&gs.black, vacate);
		i32 e_inc = nnue_eval_from_acc(net, &inc, &gs);
		i32 e_ref = nnue_eval(net, &gs);
		i32 e_vac = nnue_eval_v5_with_vacate(net, &gs, vacate, player_tail_sq(&gs.white),
						     player_tail_sq(&gs.black));
		CHECK(e_inc == e_ref && e_ref == e_vac, " v=%d %d/%d/%d", variant, e_inc, e_ref, e_vac);

		FILE *fp = fopen(path, "wb");
		CHECK(fp != NULL);
		CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
		if (is_small) {
			CHECK(fwrite(net->v7s.ft_weight, sizeof(net->v7s.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v7s.ft_bias, sizeof(net->v7s.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v7s.psqt_weight, sizeof(net->v7s.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v7s.stacks, sizeof(net->v7s.stacks), 1, fp) == 1);
		} else {
			CHECK(fwrite(net->v7.ft_weight, sizeof(net->v7.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v7.ft_bias, sizeof(net->v7.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v7.psqt_weight, sizeof(net->v7.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v7.stacks, sizeof(net->v7.stacks), 1, fp) == 1);
		}
		fclose(fp);
		CHECK(nnue_load(dst, path) && dst->arch == (is_small ? NNUE_ARCH_V7S : NNUE_ARCH_V7));
		CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

		i32 ref_score = ref_nnue_search(&gs, net, 3, 0, nullptr);
		u64 nodes = 0;
		search_set_threads(4);
		struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
		search_set_threads(1);
		CHECK(res.depth == 3 && res.score == ref_score && nodes > 0,
		      " v=%d depth=%d score=%d ref=%d", variant, res.depth, res.score, ref_score);
		remove(path);
	}

	free(net);
	free(dst);
}

static void fill_dummy_nnue_v8(struct nnue_net *net)
{
	u64 rng = 0x517cc1b727220a95ULL;

	net->arch = NNUE_ARCH_V8;
	for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v8.ft_weight[f][i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v8.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_V4_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v8.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
		struct nnue_v4_layer_stack *s = &net->v8.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void fill_dummy_nnue_v8s(struct nnue_net *net)
{
	u64 rng = 0xa24baed4963ee407ULL;

	net->arch = NNUE_ARCH_V8S;
	for (i32 f = 0; f < NNUE_V7_NUM_FEATURES; f++) {
		for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v8s.ft_weight[f][i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			net->v8s.psqt_weight[f][b] = (i32)((rng >> 48) % 16000) - 8000;
		}
	}
	for (i32 i = 0; i < NNUE_FT_SIZE; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		net->v8s.ft_bias[i] = (i16)((i32)((rng >> 56) % 129) - 64);
	}
	for (i32 b = 0; b < NNUE_V7_NUM_BUCKETS; b++) {
		struct nnue_v5s_layer_stack *s = &net->v8s.stacks[b];

		for (i32 j = 0; j < NNUE_L1_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V2_L1_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l1_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l1_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 j = 0; j < NNUE_L2_SIZE; j++) {
			for (i32 i = 0; i < NNUE_V4_L2_IN; i++) {
				rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
				s->l2_weight[j][i] = (i8)((i32)((rng >> 56) % 127) - 63);
			}
			s->l2_bias[j] = (j - 16) * NNUE_QB;
		}
		for (i32 i = 0; i < NNUE_V4_L3_IN; i++) {
			rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
			s->l3_weight[i] = (i8)((i32)((rng >> 56) % 127) - 63);
		}
		s->l3_bias = b * NNUE_QB;
	}
	nnue_prepare_psqt(net);
}

static void test_nnue_v8_features_search_and_load(void)
{
	struct nnue_net *net = nnue_alloc();
	struct nnue_net *dst = nnue_alloc();
	struct nnue_accumulator acc, inc, ref;
	struct gamestate gs, prev;
	struct undo_turn u;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };
	u8 vacate[SQUARE_NB];

	CHECK(net != NULL && dst != NULL);

	for (int variant = 0; variant < 2; variant++) {
		bool is_small = variant == 1;
		const char *path = is_small ? "/tmp/test_snn8s.bin" : "/tmp/test_snn8.bin";
		struct nnue_header h = {
			.magic = NNUE_V8_MAGIC,
			.version = NNUE_V8_VERSION,
			.num_features = NNUE_V7_NUM_FEATURES,
			.ft_size = is_small ? NNUE_FT_SIZE : NNUE_V4_FT_SIZE,
			.l1_size = NNUE_L1_SIZE,
			.l2_size = NNUE_L2_SIZE,
			.num_buckets = NNUE_V7_NUM_BUCKETS,
			.qa = NNUE_QA,
			.qb = NNUE_QB,
			.eval_scale = NNUE_EVAL_SCALE,
		};

		if (is_small)
			fill_dummy_nnue_v8s(net);
		else
			fill_dummy_nnue_v8(net);

		init_gamestate(&gs);
		make_snake(&gs.white, w_segs, 3, 95, 0);
		make_snake(&gs.black, b_segs, 3, 95, 0);
		bb_set_sq(&gs.food, SQ_B3);
		bb_set_sq(&gs.food, SQ_F6);

		nnue_refresh(net, &acc, &gs);
		prev = gs;
		do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
		nnue_update(net, &inc, &acc, &prev, &gs);
		nnue_refresh(net, &ref, &gs);
		if (is_small)
			CHECK(memcmp(inc.v, ref.v, sizeof(inc.v)) == 0);
		else
			CHECK(memcmp(inc.v4, ref.v4, sizeof(inc.v4)) == 0);
		CHECK(memcmp(inc.psqt, ref.psqt, sizeof(inc.psqt)) == 0);

		memset(vacate, 0, sizeof(vacate));
		fill_player_vacate(&gs.white, vacate);
		fill_player_vacate(&gs.black, vacate);
		i32 e_inc = nnue_eval_from_acc(net, &inc, &gs);
		i32 e_ref = nnue_eval(net, &gs);
		i32 e_vac = nnue_eval_v5_with_vacate(net, &gs, vacate, player_tail_sq(&gs.white),
						     player_tail_sq(&gs.black));
		CHECK(e_inc == e_ref && e_ref == e_vac, " v=%d %d/%d/%d", variant, e_inc, e_ref, e_vac);

		FILE *fp = fopen(path, "wb");
		CHECK(fp != NULL);
		CHECK(fwrite(&h, sizeof(h), 1, fp) == 1);
		if (is_small) {
			CHECK(fwrite(net->v8s.ft_weight, sizeof(net->v8s.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v8s.ft_bias, sizeof(net->v8s.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v8s.psqt_weight, sizeof(net->v8s.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v8s.stacks, sizeof(net->v8s.stacks), 1, fp) == 1);
		} else {
			CHECK(fwrite(net->v8.ft_weight, sizeof(net->v8.ft_weight), 1, fp) == 1);
			CHECK(fwrite(net->v8.ft_bias, sizeof(net->v8.ft_bias), 1, fp) == 1);
			CHECK(fwrite(net->v8.psqt_weight, sizeof(net->v8.psqt_weight), 1, fp) == 1);
			CHECK(fwrite(net->v8.stacks, sizeof(net->v8.stacks), 1, fp) == 1);
		}
		fclose(fp);
		CHECK(nnue_load(dst, path) && dst->arch == (is_small ? NNUE_ARCH_V8S : NNUE_ARCH_V8));
		CHECK(nnue_eval(net, &gs) == nnue_eval(dst, &gs));

		i32 ref_score = ref_nnue_search(&gs, net, 3, 0, nullptr);
		u64 nodes = 0;
		search_set_threads(4);
		struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
		search_set_threads(1);
		CHECK(res.depth == 3 && res.score == ref_score && nodes > 0,
		      " v=%d depth=%d score=%d ref=%d", variant, res.depth, res.score, ref_score);
		remove(path);
	}

	free(net);
	free(dst);
}

/* Brute-force depth-2 minimax using stateless nnue_eval to verify incremental search parity. */
static i32 ref_nnue_search(struct gamestate *gs, const struct nnue_net *net, i32 depth, i32 ply,
			   enum square *out_move)
{
	struct move_list wm, bm;
	struct undo_turn u;
	i32 score;

	if (terminal_score(gs, ply, &score))
		return score;
	if (depth == 0)
		return nnue_eval(net, gs);

	gen_legal_moves(gs, &gs->white, &gs->black, &wm);
	gen_legal_moves(gs, &gs->black, &gs->white, &bm);

	i32 best = -SCORE_INF;
	enum square best_m = wm.sq[0];
	for (u8 wi = 0; wi < wm.count; wi++) {
		i32 worst = SCORE_INF;
		for (u8 bi = 0; bi < bm.count; bi++) {
			do_turn(gs, (struct joint_move){ .white = wm.sq[wi], .black = bm.sq[bi] }, &u);
			i32 s = ref_nnue_search(gs, net, depth - 1, ply + 1, nullptr);
			undo_turn(gs, &u);
			if (s < worst)
				worst = s;
		}
		if (worst > best) {
			best = worst;
			best_m = wm.sq[wi];
		}
	}
	if (out_move)
		*out_move = best_m;
	return best;
}

static void test_nnue_search_matches_ref_and_hce_limit(void)
{
	struct nnue_net *net = malloc(sizeof(*net));
	struct gamestate gs;
	u64 nodes = 0;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	CHECK(net != NULL);
	fill_dummy_nnue(net);

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 99, 0);
	make_snake(&gs.black, b_segs, 3, 99, 0);
	bb_set_sq(&gs.food, SQ_B4);
	bb_set_sq(&gs.food, SQ_F6);

	enum square ref_move = SQ_NONE;
	i32 ref_score = ref_nnue_search(&gs, net, 3, 0, &ref_move);
	struct search_result res = iterative_deepening_ex(&gs, 3, net, &nodes, 0);
	CHECK(res.depth == 3 && res.score == ref_score && res.best_move == ref_move,
	      " depth=%d score=%d (ref=%d) move=%d (ref=%d)", res.depth, res.score, ref_score,
	      res.best_move, ref_move);
	CHECK(nodes > 0);

	/* Node limit aborts cleanly after depth >= 1 without corrupting result or state. */
	struct gamestate before = gs;
	struct search_result hce_full = iterative_deepening(&gs, 4);
	struct search_result hce_ex = iterative_deepening_ex(&gs, 4, nullptr, &nodes, 0);
	CHECK(hce_full.best_move == hce_ex.best_move && hce_full.score == hce_ex.score);

	struct search_result limited = iterative_deepening_ex(&gs, 8, nullptr, &nodes, 15);
	CHECK(limited.depth >= 1 && limited.best_move != SQ_NONE);
	CHECK(memcmp(&gs, &before, sizeof(gs)) == 0, " state mutated after node-limit abort");

	/* Aspiration windows, TT reuse, min-beta, H2H ordering, root FL cut, and root PVS must preserve exact minimax score. */
	u32 full_opts = SEARCH_ASPIRATION | SEARCH_TT_REUSE | SEARCH_H2H_ORDER |
			SEARCH_ROOT_FL_CUT | SEARCH_ASP_TIGHT | SEARCH_MIN_BETA | SEARCH_ROOT_PVS |
			SEARCH_INNER_PVS | SEARCH_SMP_DIVERSE | SEARCH_RESP_ORDER;
	struct search_result asp = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0,
							    SEARCH_ASPIRATION | SEARCH_TT_REUSE);
	CHECK(asp.depth == 4 && asp.score == ref_nnue_search(&gs, net, 4, 0, nullptr));
	struct search_result asp2 = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0,
							     SEARCH_ASPIRATION | SEARCH_TT_REUSE);
	CHECK(asp2.depth == 4 && asp2.score == asp.score && asp2.best_move == asp.best_move);
	struct search_result full_r = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0, full_opts);
	CHECK(full_r.depth == 4 && full_r.score == asp.score);
	struct search_result full_r2 = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0, full_opts);
	CHECK(full_r2.depth == 4 && full_r2.score == asp.score && full_r2.best_move == full_r.best_move);
	search_set_threads(4);
	struct search_result full_smp = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0, full_opts);
	search_set_threads(1);
	CHECK(full_smp.depth == 4 && full_smp.score == asp.score);
	/* Guard against inverted window when SEARCH_MIN_BETA runs without SEARCH_ROOT_FL_CUT. */
	struct search_result mb_only = iterative_deepening_opts(&gs, 4, net, &nodes, 0, 0,
								SEARCH_ASPIRATION | SEARCH_MIN_BETA |
									SEARCH_ASP_TIGHT);
	CHECK(mb_only.depth == 4 && mb_only.score == asp.score);

	/* Extensions and Nash root run cleanly without UB/mutation. */
	struct search_result ext_res = iterative_deepening_opts(&gs, 3, net, &nodes, 0, 0,
								SEARCH_CORRIDOR_EXT | SEARCH_CORRIDOR_BOTH_EXT);
	CHECK(ext_res.depth == 3 && ext_res.best_move != SQ_NONE);
	struct search_result nash_res = iterative_deepening_opts(&gs, 3, net, &nodes, 0, 0, SEARCH_NASH_ROOT);
	CHECK(nash_res.depth == 3 && nash_res.best_move != SQ_NONE);
	CHECK(memcmp(&gs, &before, sizeof(gs)) == 0, " state mutated after search opts");

	free(net);
}

static void test_seed_roundtrip_and_live_log(void)
{
	struct gamestate gs, rt;
	struct undo_turn u;
	struct seed_position sp, bad;
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_J10, SQ_J11, SQ_I11 };

	/* Post-eat duplicated tail round-trip preserves hash and tail_vacates(). */
	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 90, 0);
	make_snake(&gs.black, b_segs, 3, 90, 0);
	bb_set_sq(&gs.food, SQ_B3);
	bb_set_sq(&gs.food, SQ_F6);
	do_turn(&gs, (struct joint_move){ .white = SQ_B3, .black = SQ_J9 }, &u);
	CHECK(!tail_vacates(&gs.white));
	CHECK(sim_fill_seed(&sp, &gs, 77, 1, 2, SEED_FLAG_ONLINE));
	CHECK(sim_load_seed(&rt, &sp));
	CHECK(hash_gamestate(&rt) == hash_gamestate(&gs));
	CHECK(!tail_vacates(&rt.white) && tail_vacates(&rt.black));

	/* Turn-0 stacked start passes; mid-body self-overlap and stray food bits fail. */
	init_gamestate(&gs);
	set_player_sq(&gs.white, SQ_B2);
	set_player_sq(&gs.black, SQ_J10);
	CHECK(sim_fill_seed(&sp, &gs, 78, 0, 2, 0));
	CHECK(sim_load_seed(&rt, &sp));

	bad = sp;
	bad.w_body_n = 4;
	bad.w_body[0] = SQ_B2;
	bad.w_body[1] = SQ_B3;
	bad.w_body[2] = SQ_B2;
	bad.w_body[3] = SQ_B4;
	CHECK(!sim_load_seed(&rt, &bad), " mid-body self-overlap should fail");

	bad = sp;
	bad.food_hi |= (1ULL << 60);
	CHECK(!sim_load_seed(&rt, &bad), " stray food_hi bit should fail");

	/* Live-game logger: record turns, dedup retry turn, flush on /end with outcome=-1. */
	const char *dir = "/tmp/test_bs_live_log";
	const char *p_trv2 = "/tmp/test_bs_live_log/live_games.bin";
	const char *p_seed = "/tmp/test_bs_live_log/live_seeds.bin";
	const char *p_meta = "/tmp/test_bs_live_log/live_games.jsonl";
	remove(p_trv2);
	remove(p_seed);
	remove(p_meta);

	struct server_cfg saved_cfg = g_cfg;
	g_cfg.log_dir = dir;
	g_cfg.eval_label = "SNN6-384";

	const char *req1_json =
		"{\"game\":{\"id\":\"g-test-1\"},\"turn\":1,"
		"\"board\":{\"width\":11,\"height\":11,\"food\":[{\"x\":5,\"y\":5}],"
		"\"snakes\":[{\"id\":\"me\",\"name\":\"me\",\"health\":99,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":2},{\"x\":1,\"y\":1},{\"x\":1,\"y\":1}]},"
		"{\"id\":\"op\",\"name\":\"Top\\\"Opp\",\"health\":99,\"length\":3,"
		"\"body\":[{\"x\":9,\"y\":8},{\"x\":9,\"y\":9},{\"x\":9,\"y\":9}]}]},"
		"\"you\":{\"id\":\"me\",\"name\":\"me\",\"health\":99,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":2},{\"x\":1,\"y\":1},{\"x\":1,\"y\":1}]}}";
	const char *req2_json =
		"{\"game\":{\"id\":\"g-test-1\"},\"turn\":2,"
		"\"board\":{\"width\":11,\"height\":11,\"food\":[{\"x\":5,\"y\":5}],"
		"\"snakes\":[{\"id\":\"me\",\"name\":\"me\",\"health\":98,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":3},{\"x\":1,\"y\":2},{\"x\":1,\"y\":1}]},"
		"{\"id\":\"op\",\"name\":\"Top\\\"Opp\",\"health\":98,\"length\":3,"
		"\"body\":[{\"x\":9,\"y\":7},{\"x\":9,\"y\":8},{\"x\":9,\"y\":9}]}]},"
		"\"you\":{\"id\":\"me\",\"name\":\"me\",\"health\":98,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":3},{\"x\":1,\"y\":2},{\"x\":1,\"y\":1}]}}";
	const char *end_json =
		"{\"game\":{\"id\":\"g-test-1\"},\"turn\":3,"
		"\"board\":{\"width\":11,\"height\":11,\"food\":[{\"x\":5,\"y\":5}],"
		"\"snakes\":[{\"id\":\"op\",\"name\":\"Top\\\"Opp\",\"health\":97,\"length\":3,"
		"\"body\":[{\"x\":9,\"y\":6},{\"x\":9,\"y\":7},{\"x\":9,\"y\":8}]}]},"
		"\"you\":{\"id\":\"me\",\"name\":\"me\",\"health\":0,\"length\":3,"
		"\"body\":[{\"x\":1,\"y\":4},{\"x\":1,\"y\":3},{\"x\":1,\"y\":2}]}}";

	cJSON *r1 = cJSON_Parse(req1_json);
	cJSON *r2 = cJSON_Parse(req2_json);
	cJSON *re = cJSON_Parse(end_json);
	struct gamestate s1, s2;
	bool ho1 = false, ho2 = false;
	CHECK(r1 && r2 && re);
	CHECK(parse_move_request(r1, &s1, &ho1) && ho1);
	CHECK(parse_move_request(r2, &s2, &ho2) && ho2);
	live_record_turn(r1, &s1, 1, 12);
	live_record_turn(r1, &s1, 1, 15); /* retry overwrites turn 1 */
	live_record_turn(r2, &s2, 2, -20);
	live_flush_game(re);
	cJSON_Delete(r1);
	cJSON_Delete(r2);
	cJSON_Delete(re);
	live_log_cleanup();
	g_cfg = saved_cfg;

	FILE *f1 = fopen(p_trv2, "rb");
	FILE *f2 = fopen(p_seed, "rb");
	FILE *fm = fopen(p_meta, "r");
	CHECK(f1 && f2 && fm);
	struct train_record_v2 recs[3];
	struct seed_position sps[3];
	size_t n1 = fread(recs, sizeof(recs[0]), 3, f1);
	size_t n2 = fread(sps, sizeof(sps[0]), 3, f2);
	char line[512] = { 0 };
	CHECK(fgets(line, sizeof(line), fm) != NULL);
	fclose(f1);
	fclose(f2);
	fclose(fm);
	CHECK(n1 == 2 && n2 == 2, " n1=%zu n2=%zu", n1, n2);
	CHECK(recs[0].outcome == -1 && recs[0].score == 15);
	CHECK(recs[1].outcome == -1 && recs[1].score == -20);
	CHECK(sps[0].outcome == -1 && (sps[0].flags & (SEED_FLAG_ONLINE | SEED_FLAG_LOSS)) == (SEED_FLAG_ONLINE | SEED_FLAG_LOSS));
	CHECK(strstr(line, "\"outcome\":-1") != NULL);
	CHECK(strstr(line, "Top_Opp") != NULL);
	CHECK(sim_load_seed(&rt, &sps[1]) && hash_gamestate(&rt) == hash_gamestate(&s2));

	remove(p_trv2);
	remove(p_seed);
	remove(p_meta);
	rmdir(dir);
}

/* Zobrist hash must distinguish different body winding orders sharing the same occupancy bitboard. */
static void test_hash_distinguishes_body_order(void)
{
	struct gamestate g1, g2;
	/* Same head (F6), neck (F5), dir (N), length (6), health (80), body bitboard {F5,G5,G6,H6,H5},
	 * but different tail squares (H5 vs G6) and winding order -> distinct future vacates! */
	const enum square w1[] = { SQ_F6, SQ_F5, SQ_G5, SQ_G6, SQ_H6, SQ_H5 };
	const enum square w2[] = { SQ_F6, SQ_F5, SQ_G5, SQ_H5, SQ_H6, SQ_G6 };
	const enum square b_far[] = { SQ_A10, SQ_A11, SQ_B11 };

	init_gamestate(&g1);
	make_snake(&g1.white, w1, 6, 80, 0);
	make_snake(&g1.black, b_far, 3, 80, 0);

	init_gamestate(&g2);
	make_snake(&g2.white, w2, 6, 80, 0);
	make_snake(&g2.black, b_far, 3, 80, 0);

	CHECK(g1.white.body.lo == g2.white.body.lo && g1.white.body.hi == g2.white.body.hi);
	CHECK(g1.white.head == g2.white.head && g1.white.dir == g2.white.dir);
	CHECK(hash_gamestate(&g1) != hash_gamestate(&g2),
	      " identical body bitboard with different tail/order must NOT collide in TT");
}

/* Turn-0 stacked snakes (set_player_sq, load_snake, legacy seed) expose all 4 orthogonal moves. */
static void test_turn0_four_legal_moves(void)
{
	struct gamestate gs, rt;
	struct move_list ml;

	init_gamestate(&gs);
	set_player_sq(&gs.white, SQ_B2);
	set_player_sq(&gs.black, SQ_J10);
	CHECK(gs.white.dir == DIR_NONE && gs.black.dir == DIR_NONE);
	gen_legal_moves(&gs, &gs.white, &gs.black, &ml);
	CHECK(ml.count == 4, " expected 4 turn-0 moves from B2, got=%u", ml.count);
	CHECK(move_list_contains(&ml, SQ_B3) && move_list_contains(&ml, SQ_C2) &&
	      move_list_contains(&ml, SQ_B1) && move_list_contains(&ml, SQ_A2));

	/* Legacy seed with stacked turn-0 body and old dir=DIR_N normalizes to DIR_NONE on load. */
	struct seed_position sp;
	sim_fill_seed(&sp, &gs, 0, 0, 0, 0);
	sp.w_dir = DIR_N;
	sp.b_dir = DIR_S;
	CHECK(sim_load_seed(&rt, &sp));
	CHECK(rt.white.dir == DIR_NONE && rt.black.dir == DIR_NONE);
	gen_legal_moves(&rt, &rt.white, &rt.black, &ml);
	CHECK(ml.count == 4, " expected 4 moves from normalized legacy seed, got=%u", ml.count);
}

/* sim_init_opening matches official Battlesnake Standard 11x11 duel spawns and starting food. */
static void test_sim_init_opening_matches_battlesnake(void)
{
	struct sim_rng rng = { .s = 0x123456789abcdef1ULL };
	int n_corner = 0, n_edge = 0;

	for (int i = 0; i < 400; i++) {
		struct gamestate gs;
		sim_init_opening(&gs, &rng);

		CHECK(gs.white.dir == DIR_NONE && gs.black.dir == DIR_NONE);
		CHECK(gs.white.length == 3 && gs.black.length == 3);
		CHECK(gs.white.health == 100 && gs.black.health == 100);
		CHECK(gs.white.head != gs.black.head);

		bool wc = (gs.white.head == SQ_B2 || gs.white.head == SQ_B10 ||
			   gs.white.head == SQ_J2 || gs.white.head == SQ_J10);
		bool bc = (gs.black.head == SQ_B2 || gs.black.head == SQ_B10 ||
			   gs.black.head == SQ_J2 || gs.black.head == SQ_J10);
		bool we = (gs.white.head == SQ_B6 || gs.white.head == SQ_F2 ||
			   gs.white.head == SQ_F10 || gs.white.head == SQ_J6);
		bool be = (gs.black.head == SQ_B6 || gs.black.head == SQ_F2 ||
			   gs.black.head == SQ_F10 || gs.black.head == SQ_J6);
		CHECK((wc && bc) || (we && be), " invalid spawn pair w=%d b=%d",
		      gs.white.head, gs.black.head);
		if (wc)
			n_corner++;
		else
			n_edge++;

		/* Exact 3 foods: center F6 + 1 valid outer diagonal per snake (not corner, not closer to center). */
		int fcnt = __builtin_popcountll(gs.food.lo) + __builtin_popcountll(gs.food.hi);
		CHECK(fcnt == 3, " food_cnt=%d", fcnt);
		CHECK(bb_test_sq(&gs.food, SQ_F6));

		enum square heads[2] = { gs.white.head, gs.black.head };
		for (int s = 0; s < 2; s++) {
			int hx = (int)file_of(heads[s]);
			int hy = (int)rank_of(heads[s]);
			int h_dist = (hx > 5 ? hx - 5 : 5 - hx) + (hy > 5 ? hy - 5 : 5 - hy);
			int found = 0;
			const int dxy[4][2] = { { -1, -1 }, { -1, 1 }, { 1, -1 }, { 1, 1 } };
			for (int k = 0; k < 4; k++) {
				int fx = hx + dxy[k][0];
				int fy = hy + dxy[k][1];
				enum square fsq = sq_from_xy(fx, fy);
				if (fsq == SQ_NONE || !bb_test_sq(&gs.food, fsq))
					continue;
				bool is_corner = (fx == 0 || fx == 10) && (fy == 0 || fy == 10);
				int f_dist = (fx > 5 ? fx - 5 : 5 - fx) + (fy > 5 ? fy - 5 : 5 - fy);
				CHECK(!is_corner, " starting food placed on board corner (%d,%d)", fx, fy);
				CHECK(f_dist >= h_dist, " starting food closer to center (%d,%d)", fx, fy);
				found++;
			}
			CHECK(found == 1, " expected 1 outer-diag food for head=%d got=%d", heads[s], found);
		}
	}
	CHECK(n_corner > 120 && n_edge > 120, " skewed spawn classes corner=%d edge=%d", n_corner, n_edge);
}

/* Ply-discounted draw contempt, latency-aware move budgeting, and instant forced-move response. */
static void test_contempt_budget_and_forced_move(void)
{
	struct gamestate gs;
	const enum square w_draw[] = { SQ_B2, SQ_B1 };
	const enum square b_draw[] = { SQ_J10, SQ_J11 };
	u64 nodes = 0;

	/* Mutual starvation at ply=1 vs ply=2 verifies ply-discounted draw contempt through search. */
	init_gamestate(&gs);
	make_snake(&gs.white, w_draw, 2, 1, 0);
	make_snake(&gs.black, b_draw, 2, 1, 0);
	search_set_contempt(0);
	struct search_result r1_0 = iterative_deepening_ex(&gs, 2, nullptr, &nodes, 0);
	search_set_contempt(80);
	struct search_result r1_p = iterative_deepening_ex(&gs, 2, nullptr, &nodes, 0);
	search_set_contempt(-80);
	struct search_result r1_n = iterative_deepening_ex(&gs, 2, nullptr, &nodes, 0);
	CHECK(r1_0.score == 0, " ply1 c=0 got=%d", r1_0.score);
	CHECK(r1_p.score == -79, " ply1 c=+80 got=%d", r1_p.score);
	CHECK(r1_n.score == 79, " ply1 c=-80 got=%d", r1_n.score);

	init_gamestate(&gs);
	make_snake(&gs.white, w_draw, 2, 2, 0);
	make_snake(&gs.black, b_draw, 2, 2, 0);
	search_set_contempt(0);
	struct search_result r2_0 = iterative_deepening_ex(&gs, 3, nullptr, &nodes, 0);
	search_set_contempt(80);
	struct search_result r2_p = iterative_deepening_ex(&gs, 3, nullptr, &nodes, 0);
	search_set_contempt(-80);
	struct search_result r2_n = iterative_deepening_ex(&gs, 3, nullptr, &nodes, 0);
	search_set_contempt(0);
	CHECK(r2_0.score == 0, " ply2 c=0 got=%d", r2_0.score);
	CHECK(r2_p.score == -78 && r2_p.score > r1_p.score, " ply2 c=+80 got=%d", r2_p.score);
	CHECK(r2_n.score == 78 && r2_n.score < r1_n.score, " ply2 c=-80 got=%d", r2_n.score);

	/* Latency-aware budget capping. */
	CHECK(compute_move_budget_ms(300, 500, 40, 2) == 300);
	CHECK(compute_move_budget_ms(300, 500, 200, 10) == 200); /* 500 - (200+90) - 10 */
	CHECK(compute_move_budget_ms(300, 500, 450, 20) == 15);  /* floored at 15ms */
	CHECK(compute_move_budget_ms(300, 250, 50, 5) == 105);   /* 250 - 140 - 5 */

	/* Forced single safe move replies immediately without search. */
	init_gamestate(&gs);
	const enum square w_one[] = { SQ_A1, SQ_A2, SQ_A3 };
	const enum square b_far[] = { SQ_J10, SQ_J11, SQ_I11 };
	make_snake(&gs.white, w_one, 3, 50, 0);
	make_snake(&gs.black, b_far, 3, 50, 0);
	struct move_list ml;
	CHECK(gen_safe_moves(&gs, &gs.white, &gs.black, &ml) == 1 && ml.sq[0] == SQ_B1);

	struct search_result sr = { .best_move = SQ_NONE, .score = 123, .depth = 9 };
	bool searched = true, forced = false;
	i32 bud = -1;
	double sms = -1.0;
	nodes = 999;
	const char *mv = choose_move_budgeted(&gs, true, server_now_ns(), 500, 20, &sr, &nodes, &searched,
					      &forced, &bud, &sms);
	CHECK(forced && !searched && strcmp(mv, "right") == 0 && nodes == 0 && sr.depth == 0,
	      " mv=%s forced=%d searched=%d nodes=%llu depth=%d", mv, forced, searched,
	      (unsigned long long)nodes, sr.depth);
}

/* Forced-loss swindle tie-breaking: among tied forced-loss moves, prefer the one surviving most opp replies. */
static void test_forced_loss_swindle_tiebreak(void)
{
	struct gamestate gs;
	/* White (len 3) at C1 facing S (neck C2, tail C3):
	 *   - Left (B1): B1 is adjacent to Black's body on B2? No, put White at B1 facing W (neck C1, tail C2):
	 *     Safe moves for White: A1 (west) or B2 (north).
	 *   - Black (len 4) at B3 facing S (neck B4, mid B5, tail B6):
	 *     Black moves: B2 (kills White if White goes B2!), A3 (west), C3 (east).
	 *   - Block A2 with White's own body? Simpler:
	 *     Put White (len 3) at A2 facing W (neck B2, tail C2). Safe moves: A1 (south) or A3 (north).
	 *     Wait: if White is at A1 facing S (neck A2), only 1 safe move.
	 *     Put White (len 3, health=1!) at B1 facing N (neck B0 impossible).
	 *     Use health=1 starvation!
	 *     White (len 3, health=1) at B2 facing N (neck B1, tail C1): safe moves A2, B3, C2.
	 *     Food at B3 ONLY!
	 *     Black (len 4, health=80) at B4 facing S (neck B5, mid B6, tail B7):
	 *       Black legal moves: B3 (eats food & wins H2H vs White!), A4, C4.
	 *     Now trace ply 1 from White's perspective:
	 *       - White plays A2 or C2: White starves against ALL 3 Black replies (reply_sum = 3 * (-MATE+1)).
	 *       - White plays B3: against Black B3 -> White loses H2H (-MATE+1); against Black A4 or C4 ->
	 *         White eats food (health=100, survives!) -> much higher reply_sum!
	 *     Against optimal Black (B3), ALL White moves have minimax value = -SCORE_MATE + 1.
	 *     Swindle tie-breaker MUST pick B3 (the only move that survives if Black slips)! */
	const enum square w_segs[] = { SQ_B2, SQ_B1, SQ_C1 };
	const enum square b_segs[] = { SQ_B4, SQ_B5, SQ_B6, SQ_B7 };

	init_gamestate(&gs);
	make_snake(&gs.white, w_segs, 3, 1, 0);
	make_snake(&gs.black, b_segs, 4, 80, 0);
	bb_set_sq(&gs.food, SQ_B3);

	u64 nodes = 0;
	struct search_result res = iterative_deepening_ex(&gs, 2, nullptr, &nodes, 0);
	CHECK(res.score == -SCORE_MATE + 1, " expected forced loss -MATE+1, got=%d", res.score);
	CHECK(res.best_move == SQ_B3, " expected swindle move B3 (%d), got=%d", SQ_B3, res.best_move);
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
	RUN_TEST(test_nnue_features_bounds_and_symmetry);
	RUN_TEST(test_nnue_incremental_matches_refresh);
	RUN_TEST(test_nnue_bucket_bounds);
	RUN_TEST(test_nnue_load_roundtrip_and_reject_bad);
	RUN_TEST(test_nnue_search_matches_ref_and_hce_limit);
	RUN_TEST(test_nnue_v2_features_search_and_load);
	RUN_TEST(test_nnue_v3_features_search_and_load);
	RUN_TEST(test_nnue_v4_features_search_and_load);
	RUN_TEST(test_nnue_v5_features_search_and_load);
	RUN_TEST(test_nnue_v6_features_search_and_load);
	RUN_TEST(test_nnue_v7_features_search_and_load);
	RUN_TEST(test_nnue_v8_features_search_and_load);
	RUN_TEST(test_seed_roundtrip_and_live_log);
	RUN_TEST(test_hash_distinguishes_body_order);
	RUN_TEST(test_turn0_four_legal_moves);
	RUN_TEST(test_sim_init_opening_matches_battlesnake);
	RUN_TEST(test_contempt_budget_and_forced_move);
	RUN_TEST(test_forced_loss_swindle_tiebreak);

	printf("\n%d/%d tests passed (%d failed)\n", g_tests_run - g_tests_failed, g_tests_run, g_tests_failed);
	return g_tests_failed ? 1 : 0;
}
