#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bitboard.h"
#include "nnue.h"
#include "position.h"
#include "search.h"
#include "sim.h"

struct arena_cfg {
	const char *path_a;
	const char *path_b;
	i32 games;
	i32 depth;
	i32 max_turns;
	i64 node_limit;
	i64 node_limit_a;
	i64 node_limit_b;
	i32 time_limit_ms;
	i32 threads;
	i32 threads_a;
	i32 threads_b;
	u32 flags_a;
	u32 flags_b;
	i32 contempt_a;
	i32 contempt_b;
	bool bench;
	u64 seed;
};

static double now_sec(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool load_player(const char *spec, struct nnue_net **out)
{
	if (strcmp(spec, "hce") == 0) {
		*out = nullptr;
		return true;
	}

	struct nnue_net *net = nnue_alloc();
	if (!net || !nnue_load(net, spec)) {
		fprintf(stderr, "arena: failed to load NNUE weights from %s\n", spec);
		free(net);
		return false;
	}
	*out = net;
	return true;
}

static bool parse_args(int argc, char **argv, struct arena_cfg *cfg)
{
	*cfg = (struct arena_cfg){
		.path_a = nullptr,
		.path_b = "hce",
		.games = 200,
		.depth = 5,
		.max_turns = 1000,
		.node_limit = 0,
		.node_limit_a = -1,
		.node_limit_b = -1,
		.time_limit_ms = 0,
		.threads = 1,
		.threads_a = -1,
		.threads_b = -1,
		.flags_a = SEARCH_DEFAULT_FLAGS,
		.flags_b = SEARCH_DEFAULT_FLAGS,
		.contempt_a = 0,
		.contempt_b = 0,
		.bench = false,
		.seed = 1337,
	};

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--a") == 0 && i + 1 < argc)
			cfg->path_a = argv[++i];
		else if (strcmp(argv[i], "--b") == 0 && i + 1 < argc)
			cfg->path_b = argv[++i];
		else if (strcmp(argv[i], "--games") == 0 && i + 1 < argc)
			cfg->games = atoi(argv[++i]);
		else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc)
			cfg->depth = atoi(argv[++i]);
		else if (strcmp(argv[i], "--max-turns") == 0 && i + 1 < argc)
			cfg->max_turns = atoi(argv[++i]);
		else if (strcmp(argv[i], "--nodes") == 0 && i + 1 < argc)
			cfg->node_limit = strtoll(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--nodes-a") == 0 && i + 1 < argc)
			cfg->node_limit_a = strtoll(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--nodes-b") == 0 && i + 1 < argc)
			cfg->node_limit_b = strtoll(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--time-ms") == 0 && i + 1 < argc)
			cfg->time_limit_ms = atoi(argv[++i]);
		else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
			cfg->threads = atoi(argv[++i]);
		else if (strcmp(argv[i], "--threads-a") == 0 && i + 1 < argc)
			cfg->threads_a = atoi(argv[++i]);
		else if (strcmp(argv[i], "--threads-b") == 0 && i + 1 < argc)
			cfg->threads_b = atoi(argv[++i]);
		else if (strcmp(argv[i], "--flags-a") == 0 && i + 1 < argc)
			cfg->flags_a = (u32)strtoul(argv[++i], nullptr, 0);
		else if (strcmp(argv[i], "--flags-b") == 0 && i + 1 < argc)
			cfg->flags_b = (u32)strtoul(argv[++i], nullptr, 0);
		else if (strcmp(argv[i], "--contempt-a") == 0 && i + 1 < argc)
			cfg->contempt_a = atoi(argv[++i]);
		else if (strcmp(argv[i], "--contempt-b") == 0 && i + 1 < argc)
			cfg->contempt_b = atoi(argv[++i]);
		else if (strcmp(argv[i], "--bench") == 0)
			cfg->bench = true;
		else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
			cfg->seed = strtoull(argv[++i], nullptr, 10);
		else {
			fprintf(stderr,
				"Usage: %s --a <hce|weights.bin> [--b <hce|weights.bin>]\n"
				"          [--games N(even)] [--depth D] [--nodes N] [--nodes-a N] [--nodes-b N]\n"
				"          [--time-ms T] [--threads N] [--threads-a N] [--threads-b N] [--max-turns T]\n"
				"          [--flags-a MASK] [--flags-b MASK] [--contempt-a C] [--contempt-b C]\n"
				"          [--bench] [--seed S]\n",
				argv[0]);
			return false;
		}
	}

	if (cfg->node_limit_a < 0)
		cfg->node_limit_a = cfg->node_limit;
	if (cfg->node_limit_b < 0)
		cfg->node_limit_b = cfg->node_limit;
	if (cfg->threads_a < 0)
		cfg->threads_a = cfg->threads;
	if (cfg->threads_b < 0)
		cfg->threads_b = cfg->threads;

	if (!cfg->path_a || (!cfg->bench && (cfg->games < 2 || (cfg->games % 2) != 0)) || cfg->depth < 1 ||
	    cfg->max_turns < 1 || cfg->threads < 1 || cfg->threads > 32 ||
	    cfg->threads_a < 1 || cfg->threads_a > 32 ||
	    cfg->threads_b < 1 || cfg->threads_b > 32) {
		fprintf(stderr,
			"arena: require --a, even --games >= 2, --depth >= 1, --max-turns >= 1, --threads* 1..32\n");
		return false;
	}
	return true;
}

int main(int argc, char **argv)
{
	struct arena_cfg cfg;
	struct nnue_net *net_a = nullptr, *net_b = nullptr;
	i32 a_wins = 0, b_wins = 0, draws = 0;
	u64 total_turns = 0;
	u64 nodes_a = 0, nodes_b = 0, moves_a = 0, moves_b = 0;
	double sec_a = 0.0, sec_b = 0.0;

	if (!parse_args(argc, argv, &cfg))
		return 1;

	init_pseudo_moves();
	init_scores();
	tt_init();
	i32 max_threads = cfg.threads_a > cfg.threads_b ? cfg.threads_a : cfg.threads_b;
	if (cfg.bench)
		max_threads = cfg.threads_a;
	if (max_threads > 1)
		search_set_threads(max_threads);

	if (!load_player(cfg.path_a, &net_a) || (!cfg.bench && !load_player(cfg.path_b, &net_b))) {
		search_set_threads(1);
		free(net_a);
		free(net_b);
		return 1;
	}

	if (cfg.bench) {
		i32 b_time = cfg.time_limit_ms;
		i64 b_nodes = b_time > 0 ? 0 : (cfg.node_limit_a > 0 ? cfg.node_limit_a : 12000);
		i32 b_depth = cfg.depth > 1 ? cfg.depth : 20;
		u64 max_moves = b_time > 0 ? 60 : 160;
		u64 tot_n = 0, tot_m = 0, tot_d = 0;
		double tot_s = 0.0;
		for (i32 g = 0; g < 4 && tot_m < max_moves; g++) {
			struct sim_rng open_rng = { .s = cfg.seed + (u64)g * 17ULL };
			struct sim_rng food_rng = { .s = cfg.seed + (u64)g * 17ULL + 1ULL };
			struct gamestate gs;
			struct undo_turn u;
			sim_init_opening(&gs, &open_rng);
			tt_set_slot(0);
			tt_clear();
			tt_set_slot(1);
			tt_clear();
			for (i32 turn = 0; turn < 120 && tot_m < max_moves; turn++) {
				if (sim_outcome(&gs, turn, cfg.max_turns) != 2)
					break;
				u64 nw = 0, nb = 0;
				double t0 = now_sec();
				struct gamestate wview = gs;
				tt_set_slot(0);
				struct search_result wres = iterative_deepening_opts_ct(
					&wview, b_depth, net_a, &nw, b_nodes, b_time, cfg.flags_a, cfg.contempt_a,
					cfg.threads_a);
				double t1 = now_sec();
				struct gamestate bview = gs;
				bview.white = gs.black;
				bview.black = gs.white;
				tt_set_slot(1);
				struct search_result bres = iterative_deepening_opts_ct(
					&bview, b_depth, net_a, &nb, b_nodes, b_time, cfg.flags_a, cfg.contempt_a,
					cfg.threads_a);
				double t2 = now_sec();
				tot_n += nw + nb;
				tot_d += (u64)(wres.depth + bres.depth);
				tot_m += 2;
				tot_s += t2 - t0;
				(void)t1;
				enum square wm = wres.best_move != SQ_NONE ? wres.best_move : sim_random_legal_move(&gs, 0, &open_rng);
				enum square bm = bres.best_move != SQ_NONE ? bres.best_move : sim_random_legal_move(&gs, 1, &open_rng);
				do_turn(&gs, (struct joint_move){ .white = wm, .black = bm }, &u);
				if (sim_outcome(&gs, turn + 1, cfg.max_turns) == 2)
					sim_spawn_food(&gs, &food_rng);
			}
		}
		printf("bench: eval=%s threads=%d moves=%llu nodes=%llu avg_depth=%.2f sec=%.3f nps=%.0f\n",
		       cfg.path_a, cfg.threads_a, (unsigned long long)tot_m, (unsigned long long)tot_n,
		       tot_m ? (double)tot_d / (double)tot_m : 0.0, tot_s,
		       tot_s > 0.0 ? (double)tot_n / tot_s : 0.0);
		search_set_threads(1);
		free(net_a);
		return 0;
	}

	i32 pairs = cfg.games / 2;
	i32 death_draws = 0, cap_draws = 0;
	i32 pent[5] = { 0 }; /* 0=LL, 1=LD, 2=DD/WL, 3=WD, 4=WW */
	printf("arena: A=%s vs B=%s games=%d (%d mirrored pairs) depth=%d nodes=(%lld,%lld) time_ms=%d threads=(%d,%d) max_turns=%d contempt=(%d,%d)\n",
	       cfg.path_a, cfg.path_b, cfg.games, pairs, cfg.depth,
	       (long long)cfg.node_limit_a, (long long)cfg.node_limit_b,
	       cfg.time_limit_ms, cfg.threads_a, cfg.threads_b, cfg.max_turns, cfg.contempt_a, cfg.contempt_b);

	for (i32 p = 0; p < pairs; p++) {
		i32 pair_pts2 = 0;
		for (int leg = 0; leg < 2; leg++) {
			struct sim_rng open_rng = { .s = cfg.seed + (u64)p * 2ULL };
			struct sim_rng food_rng = { .s = cfg.seed + (u64)p * 2ULL + 1ULL };
			const struct nnue_net *w_net = leg == 0 ? net_a : net_b;
			const struct nnue_net *b_net = leg == 0 ? net_b : net_a;
			u32 w_flags = leg == 0 ? cfg.flags_a : cfg.flags_b;
			u32 b_flags = leg == 0 ? cfg.flags_b : cfg.flags_a;
			i64 w_nodes = leg == 0 ? cfg.node_limit_a : cfg.node_limit_b;
			i64 b_nodes = leg == 0 ? cfg.node_limit_b : cfg.node_limit_a;
			i32 w_contempt = leg == 0 ? cfg.contempt_a : cfg.contempt_b;
			i32 b_contempt = leg == 0 ? cfg.contempt_b : cfg.contempt_a;
			i32 w_threads = leg == 0 ? cfg.threads_a : cfg.threads_b;
			i32 b_threads = leg == 0 ? cfg.threads_b : cfg.threads_a;
			i32 w_slot = leg == 0 ? 0 : 1;
			i32 b_slot = leg == 0 ? 1 : 0;
			struct gamestate gs;
			struct undo_turn u;
			i32 turn = 0;
			i8 outcome = 2;
			bool hit_cap = false;

			tt_set_slot(0);
			tt_clear();
			tt_set_slot(1);
			tt_clear();
			sim_init_opening(&gs, &open_rng);

			while (turn < cfg.max_turns) {
				outcome = sim_outcome(&gs, turn, cfg.max_turns);
				if (outcome != 2)
					break;

				u64 nw = 0, nb = 0;
				double t0 = now_sec();
				struct gamestate wview = gs;
				tt_set_slot(w_slot);
				struct search_result wres = iterative_deepening_opts_ct(&wview, cfg.depth, w_net, &nw,
											w_nodes, cfg.time_limit_ms,
											w_flags, w_contempt, w_threads);
				enum square wm = wres.best_move != SQ_NONE ? wres.best_move : sim_random_legal_move(&gs, 0, &open_rng);
				double t1 = now_sec();
				struct gamestate bview = gs;
				bview.white = gs.black;
				bview.black = gs.white;
				tt_set_slot(b_slot);
				struct search_result bres = iterative_deepening_opts_ct(&bview, cfg.depth, b_net, &nb,
											b_nodes, cfg.time_limit_ms,
											b_flags, b_contempt, b_threads);
				enum square bm = bres.best_move != SQ_NONE ? bres.best_move : sim_random_legal_move(&gs, 1, &open_rng);
				double t2 = now_sec();

				if (leg == 0) {
					nodes_a += nw;
					moves_a++;
					sec_a += t1 - t0;
					nodes_b += nb;
					moves_b++;
					sec_b += t2 - t1;
				} else {
					nodes_b += nw;
					moves_b++;
					sec_b += t1 - t0;
					nodes_a += nb;
					moves_a++;
					sec_a += t2 - t1;
				}

				do_turn(&gs, (struct joint_move){ .white = wm, .black = bm }, &u);
				turn++;

				if (sim_outcome(&gs, turn, cfg.max_turns) == 2)
					sim_spawn_food(&gs, &food_rng);
			}

			if (outcome == 2) {
				i32 term_sc = 0;
				if (terminal_score(&gs, 0, &term_sc)) {
					outcome = term_sc > 0 ? 1 : (term_sc < 0 ? -1 : 0);
				} else {
					outcome = 0;
					hit_cap = true;
				}
			}

			/* Convert white-view outcome to A's perspective. */
			i8 a_res = leg == 0 ? outcome : (i8)(-outcome);
			if (a_res == 1) {
				a_wins++;
				pair_pts2 += 2;
			} else if (a_res == -1) {
				b_wins++;
			} else {
				draws++;
				pair_pts2 += 1;
				if (hit_cap)
					cap_draws++;
				else
					death_draws++;
			}

			total_turns += (u64)turn;
		}
		pent[pair_pts2]++;
	}

	double score = ((double)a_wins + 0.5 * (double)draws) / (double)cfg.games;
	double var_pair = 0.0;
	for (int k = 0; k < 5; k++) {
		double v = 0.25 * (double)k;
		double d = v - score;
		var_pair += (double)pent[k] * d * d;
	}
	double se = pairs > 1 ? sqrt(var_pair / ((double)pairs * (double)(pairs - 1)))
			      : sqrt(score * (1.0 - score) / (double)cfg.games);
	double ci95 = 1.96 * se;
	double z = se > 0.0 ? (score - 0.5) / se : 0.0;

	printf("result: A W=%d D=%d L=%d  score=%.2f%% +/- %.2f%% (95%% CI)\n",
	       a_wins, draws, b_wins, score * 100.0, ci95 * 100.0);
	printf("draws: death=%d cap=%d | pentanomial: WW=%d WD=%d DD/WL=%d LD=%d LL=%d  z=%+.2f\n",
	       death_draws, cap_draws, pent[4], pent[3], pent[2], pent[1], pent[0], z);
	printf("avg turns: %.1f\n", (double)total_turns / (double)cfg.games);
	printf("A speed: %.0f nodes/move, %.0f nodes/s\n",
	       moves_a ? (double)nodes_a / (double)moves_a : 0.0, sec_a > 0.0 ? (double)nodes_a / sec_a : 0.0);
	printf("B speed: %.0f nodes/move, %.0f nodes/s\n",
	       moves_b ? (double)nodes_b / (double)moves_b : 0.0, sec_b > 0.0 ? (double)nodes_b / sec_b : 0.0);

	search_set_threads(1);
	free(net_a);
	free(net_b);
	return 0;
}
