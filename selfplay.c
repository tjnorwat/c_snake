#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bitboard.h"
#include "nnue.h"
#include "position.h"
#include "search.h"
#include "sim.h"

struct selfplay_cfg {
	i32 games;
	i32 depth;
	i32 depth_hi;
	i32 depth_hi_len;
	i32 max_turns;
	i32 open_noise_turns;
	i32 food_boost_chance;
	i32 food_boost_min;
	i32 food_boost_until_len;
	i32 record_min_len;
	i32 format_v2;
	i32 save_seeds_min_len;
	i32 save_seeds_per_game;
	i32 save_seeds_stride;
	i64 node_limit;
	u64 seed;
	u32 game_offset;
	u64 seed_offset;
	double open_eps;
	double mid_eps;
	const char *out_path;
	const char *nnue_path;
	const char *nnue_b_path;
	const char *seed_file;
	const char *save_seeds_path;
};

static double now_sec(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool parse_args(int argc, char **argv, struct selfplay_cfg *cfg)
{
	*cfg = (struct selfplay_cfg){
		.games = 1000,
		.depth = 5,
		.depth_hi = 0,
		.depth_hi_len = 0,
		.max_turns = 400,
		.open_noise_turns = 6,
		.food_boost_chance = 0,
		.food_boost_min = 3,
		.food_boost_until_len = 0,
		.record_min_len = 0,
		.format_v2 = 0,
		.save_seeds_min_len = 30,
		.save_seeds_per_game = 1,
		.save_seeds_stride = 10,
		.node_limit = 0,
		.seed = 42,
		.game_offset = 0,
		.seed_offset = 0,
		.open_eps = 0.30,
		.mid_eps = 0.02,
		.out_path = "data/gen0.bin",
		.nnue_path = nullptr,
		.nnue_b_path = nullptr,
		.seed_file = nullptr,
		.save_seeds_path = nullptr,
	};

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--games") == 0 && i + 1 < argc)
			cfg->games = atoi(argv[++i]);
		else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc)
			cfg->depth = atoi(argv[++i]);
		else if (strcmp(argv[i], "--depth-hi") == 0 && i + 1 < argc)
			cfg->depth_hi = atoi(argv[++i]);
		else if (strcmp(argv[i], "--depth-hi-len") == 0 && i + 1 < argc)
			cfg->depth_hi_len = atoi(argv[++i]);
		else if (strcmp(argv[i], "--max-turns") == 0 && i + 1 < argc)
			cfg->max_turns = atoi(argv[++i]);
		else if (strcmp(argv[i], "--open-noise-turns") == 0 && i + 1 < argc)
			cfg->open_noise_turns = atoi(argv[++i]);
		else if (strcmp(argv[i], "--food-boost-chance") == 0 && i + 1 < argc)
			cfg->food_boost_chance = atoi(argv[++i]);
		else if (strcmp(argv[i], "--food-boost-min") == 0 && i + 1 < argc)
			cfg->food_boost_min = atoi(argv[++i]);
		else if (strcmp(argv[i], "--food-boost-until-len") == 0 && i + 1 < argc)
			cfg->food_boost_until_len = atoi(argv[++i]);
		else if (strcmp(argv[i], "--record-min-len") == 0 && i + 1 < argc)
			cfg->record_min_len = atoi(argv[++i]);
		else if (strcmp(argv[i], "--seed-file") == 0 && i + 1 < argc)
			cfg->seed_file = argv[++i];
		else if (strcmp(argv[i], "--save-seeds") == 0 && i + 1 < argc)
			cfg->save_seeds_path = argv[++i];
		else if (strcmp(argv[i], "--save-seeds-min-len") == 0 && i + 1 < argc)
			cfg->save_seeds_min_len = atoi(argv[++i]);
		else if (strcmp(argv[i], "--save-seeds-per-game") == 0 && i + 1 < argc)
			cfg->save_seeds_per_game = atoi(argv[++i]);
		else if (strcmp(argv[i], "--save-seeds-stride") == 0 && i + 1 < argc)
			cfg->save_seeds_stride = atoi(argv[++i]);
		else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
			const char *fmt = argv[++i];
			if (strcmp(fmt, "v2") == 0)
				cfg->format_v2 = 1;
			else if (strcmp(fmt, "v1") == 0)
				cfg->format_v2 = 0;
			else {
				fprintf(stderr, "selfplay: --format must be v1 or v2\n");
				return false;
			}
		} else if (strcmp(argv[i], "--nodes") == 0 && i + 1 < argc)
			cfg->node_limit = strtoll(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
			cfg->seed = strtoull(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--game-offset") == 0 && i + 1 < argc)
			cfg->game_offset = (u32)strtoul(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--seed-offset") == 0 && i + 1 < argc)
			cfg->seed_offset = strtoull(argv[++i], nullptr, 10);
		else if (strcmp(argv[i], "--open-eps") == 0 && i + 1 < argc)
			cfg->open_eps = strtod(argv[++i], nullptr);
		else if (strcmp(argv[i], "--mid-eps") == 0 && i + 1 < argc)
			cfg->mid_eps = strtod(argv[++i], nullptr);
		else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)
			cfg->out_path = argv[++i];
		else if (strcmp(argv[i], "--nnue") == 0 && i + 1 < argc)
			cfg->nnue_path = argv[++i];
		else if (strcmp(argv[i], "--nnue-b") == 0 && i + 1 < argc)
			cfg->nnue_b_path = argv[++i];
		else {
			fprintf(stderr,
				"Usage: %s [--games N] [--depth D] [--out PATH] [--nnue PATH] [--nnue-b PATH]\n"
				"          [--seed S] [--game-offset K] [--seed-offset K] [--max-turns T] [--nodes N]\n"
				"          [--open-noise-turns K] [--open-eps P] [--mid-eps P]\n"
				"          [--food-boost-chance PCT] [--food-boost-min N]\n"
				"          [--food-boost-until-len L] [--record-min-len L] [--format v1|v2]\n"
				"          [--depth-hi D] [--depth-hi-len L]\n"
				"          [--seed-file PATH] [--save-seeds PATH] [--save-seeds-min-len L]\n"
				"          [--save-seeds-per-game K] [--save-seeds-stride S]\n",
				argv[0]);
			return false;
		}
	}

	if (cfg->games < 1 || cfg->depth < 1 || cfg->max_turns < 1) {
		fprintf(stderr, "selfplay: games, depth, and max-turns must be >= 1\n");
		return false;
	}
	return true;
}

static bool rng_prob(struct sim_rng *rng, double p)
{
	if (p <= 0.0)
		return false;
	if (p >= 1.0)
		return true;
	return ((double)(sim_rng_u64(rng) >> 11) * (1.0 / 9007199254740992.0)) < p;
}

int main(int argc, char **argv)
{
	struct selfplay_cfg cfg;
	struct nnue_net *net = nullptr;
	struct nnue_net *net_b = nullptr;
	struct train_record *buf = nullptr;
	struct train_record_v2 *buf2 = nullptr;
	struct seed_position *seeds_in = nullptr;
	size_t n_seeds_in = 0;
	struct seed_position *seed_buf = nullptr;
	FILE *fp = nullptr;
	FILE *sfp = nullptr;
	struct sim_rng rng;
	u64 total_pos = 0;
	u64 total_seeds = 0;
	u64 total_turns = 0;
	u64 total_nodes = 0;
	i32 w_wins = 0, b_wins = 0, draws = 0;
	double t0;

	if (!parse_args(argc, argv, &cfg))
		return 1;

	init_pseudo_moves();
	init_scores();
	tt_init();
	search_set_default_flags(SEARCH_DEFAULT_FLAGS);

	if (cfg.seed_file) {
		FILE *inf = fopen(cfg.seed_file, "rb");
		if (!inf) {
			fprintf(stderr, "selfplay: cannot open seed file %s: %s\n", cfg.seed_file,
				strerror(errno));
			return 1;
		}
		if (fseek(inf, 0, SEEK_END) != 0) {
			fclose(inf);
			return 1;
		}
		long sz = ftell(inf);
		rewind(inf);
		if (sz <= 0 || ((size_t)sz % sizeof(struct seed_position)) != 0) {
			fprintf(stderr, "selfplay: invalid seed file size %ld (need multiple of %zu)\n", sz,
				sizeof(struct seed_position));
			fclose(inf);
			return 1;
		}
		n_seeds_in = (size_t)sz / sizeof(struct seed_position);
		seeds_in = malloc((size_t)sz);
		if (!seeds_in || fread(seeds_in, sizeof(struct seed_position), n_seeds_in, inf) != n_seeds_in) {
			fprintf(stderr, "selfplay: failed reading seed file %s\n", cfg.seed_file);
			free(seeds_in);
			fclose(inf);
			return 1;
		}
		fclose(inf);
	}

	if (cfg.nnue_path) {
		net = nnue_alloc();
		if (!net || !nnue_load(net, cfg.nnue_path)) {
			fprintf(stderr, "selfplay: failed to load NNUE weights from %s\n", cfg.nnue_path);
			free(seeds_in);
			free(net);
			return 1;
		}
	}
	if (cfg.nnue_b_path && (!cfg.nnue_path || strcmp(cfg.nnue_b_path, cfg.nnue_path) != 0)) {
		net_b = nnue_alloc();
		if (!net_b || !nnue_load(net_b, cfg.nnue_b_path)) {
			fprintf(stderr, "selfplay: failed to load opponent NNUE weights from %s\n",
				cfg.nnue_b_path);
			free(seeds_in);
			free(net_b);
			free(net);
			return 1;
		}
	}

	fp = fopen(cfg.out_path, "wb");
	if (!fp) {
		fprintf(stderr, "selfplay: cannot open %s: %s\n", cfg.out_path, strerror(errno));
		free(seeds_in);
		free(net_b);
		free(net);
		return 1;
	}

	if (cfg.save_seeds_path) {
		sfp = fopen(cfg.save_seeds_path, "wb");
		if (!sfp) {
			fprintf(stderr, "selfplay: cannot open %s: %s\n", cfg.save_seeds_path, strerror(errno));
			fclose(fp);
			free(seeds_in);
			free(net_b);
			free(net);
			return 1;
		}
		if (cfg.save_seeds_per_game < 1)
			cfg.save_seeds_per_game = 1;
		if (cfg.save_seeds_stride < 1)
			cfg.save_seeds_stride = 1;
		seed_buf = malloc((size_t)cfg.save_seeds_per_game * sizeof(*seed_buf));
	}

	if (cfg.format_v2)
		buf2 = malloc((size_t)cfg.max_turns * sizeof(*buf2));
	else
		buf = malloc((size_t)cfg.max_turns * sizeof(*buf));
	if ((cfg.format_v2 && !buf2) || (!cfg.format_v2 && !buf) || (cfg.save_seeds_path && !seed_buf)) {
		fprintf(stderr, "selfplay: out of memory\n");
		free(seed_buf);
		if (sfp)
			fclose(sfp);
		fclose(fp);
		free(seeds_in);
		free(net_b);
		free(net);
		return 1;
	}

	rng.s = cfg.seed;
	t0 = now_sec();

	printf("selfplay: eval=%s opp=%s games=%d depth=%d nodes=%lld out=%s seed=%llu\n",
	       net ? cfg.nnue_path : "HCE", net_b ? cfg.nnue_b_path : (net ? cfg.nnue_path : "HCE"),
	       cfg.games, cfg.depth, (long long)cfg.node_limit, cfg.out_path,
	       (unsigned long long)cfg.seed);

	for (i32 g = 0; g < cfg.games; g++) {
		struct gamestate gs;
		struct undo_turn u;
		u32 game_id = cfg.game_offset + (u32)g;
		bool cross = (net_b != nullptr);
		bool swap_colors = cross && ((game_id & 1u) != 0);
		const struct nnue_net *w_net = swap_colors ? net_b : net;
		const struct nnue_net *b_net = swap_colors ? net : (cross ? net_b : net);
		size_t n_rec = 0;
		size_t n_saved_seeds = 0;
		i32 last_seed_turn = -1;
		i32 turn = 0;
		i8 outcome = 2;

		if (cross) {
			tt_set_slot(0);
			tt_clear();
			tt_set_slot(1);
			tt_clear();
		}

		if (seeds_in) {
			size_t sp_idx = (size_t)((cfg.seed_offset + (u64)game_id) % (u64)n_seeds_in);
			const struct seed_position *sp = &seeds_in[sp_idx];
			if (!sim_load_seed(&gs, sp)) {
				fprintf(stderr, "selfplay: invalid seed position at index %zu\n", sp_idx);
				free(buf);
				free(buf2);
				free(seed_buf);
				if (sfp)
					fclose(sfp);
				fclose(fp);
				free(seeds_in);
				free(net_b);
				free(net);
				return 1;
			}
		} else {
			sim_init_opening(&gs, &rng);
		}

		while (turn < cfg.max_turns) {
			outcome = sim_outcome(&gs, turn, cfg.max_turns);
			if (outcome != 2)
				break;

			double eps = turn < cfg.open_noise_turns ? cfg.open_eps : cfg.mid_eps;
			bool w_rand = rng_prob(&rng, eps);
			bool b_rand = rng_prob(&rng, eps);
			i32 w_score = 0;
			i32 b_score = 0;
			u64 nodes_w = 0, nodes_b = 0;
			enum square wm, bm;

			i32 cur_max_len = gs.white.length > gs.black.length ? (i32)gs.white.length : (i32)gs.black.length;
			i32 use_depth = (cfg.depth_hi > 0 && cur_max_len >= cfg.depth_hi_len) ? cfg.depth_hi : cfg.depth;
			if (cross)
				tt_set_slot(0);
			if (w_rand) {
				wm = sim_random_legal_move(&gs, 0, &rng);
			} else {
				wm = sim_pick_move(&gs, 0, use_depth, w_net, &w_score, &nodes_w, cfg.node_limit);
			}

			if (cross)
				tt_set_slot(1);
			if (b_rand) {
				bm = sim_random_legal_move(&gs, 1, &rng);
			} else {
				bm = sim_pick_move(&gs, 1, use_depth, b_net, &b_score, &nodes_b, cfg.node_limit);
			}

			total_nodes += nodes_w + nodes_b;

			/* sim_pick_move() already returns white's view for side==1. */
			i32 label_score = swap_colors ? b_score : w_score;

			/* Record only non-exploratory states at or above record_min_len so labels stay clean. */
			if (!w_rand && !b_rand && cur_max_len >= cfg.record_min_len) {
				if (cfg.format_v2)
					sim_fill_record_v2(&buf2[n_rec++], &gs, label_score, game_id);
				else
					sim_fill_record(&buf[n_rec++], &gs, label_score, game_id);
			}
			if (sfp && !w_rand && !b_rand && cur_max_len >= cfg.save_seeds_min_len &&
			    n_saved_seeds < (size_t)cfg.save_seeds_per_game &&
			    (last_seed_turn < 0 || turn - last_seed_turn >= cfg.save_seeds_stride)) {
				if (sim_fill_seed(&seed_buf[n_saved_seeds], &gs, game_id, (u16)turn, 2, 0)) {
					n_saved_seeds++;
					last_seed_turn = turn;
				}
			}

			do_turn(&gs, (struct joint_move){ .white = wm, .black = bm }, &u);
			turn++;

			if (sim_outcome(&gs, turn, cfg.max_turns) == 2) {
				i32 next_max_len = gs.white.length > gs.black.length ? (i32)gs.white.length : (i32)gs.black.length;
				bool boost = cfg.food_boost_chance > 0 && turn < 160 &&
					     (cfg.food_boost_until_len <= 0 || next_max_len < cfg.food_boost_until_len);
				if (boost)
					sim_spawn_food_custom(&gs, &rng, cfg.food_boost_min, cfg.food_boost_chance);
				else
					sim_spawn_food(&gs, &rng);
			}
		}

		if (outcome == 2)
			outcome = sim_outcome(&gs, turn, cfg.max_turns);

		if (outcome == 1)
			w_wins++;
		else if (outcome == -1)
			b_wins++;
		else
			draws++;

		if (cfg.format_v2) {
			for (size_t i = 0; i < n_rec; i++)
				buf2[i].outcome = outcome;
			if (n_rec > 0 && fwrite(buf2, sizeof(*buf2), n_rec, fp) != n_rec) {
				fprintf(stderr, "selfplay: write failed on game %d\n", g);
				free(buf2);
				fclose(fp);
				free(net);
				return 1;
			}
		} else {
			for (size_t i = 0; i < n_rec; i++)
				buf[i].outcome = outcome;
			if (n_rec > 0 && fwrite(buf, sizeof(*buf), n_rec, fp) != n_rec) {
				fprintf(stderr, "selfplay: write failed on game %d\n", g);
				free(buf);
				fclose(fp);
				free(net);
				return 1;
			}
		}

		if (sfp && n_saved_seeds > 0) {
			for (size_t i = 0; i < n_saved_seeds; i++) {
				seed_buf[i].outcome = outcome;
				if (outcome == -1)
					seed_buf[i].flags |= SEED_FLAG_LOSS;
			}
			if (fwrite(seed_buf, sizeof(*seed_buf), n_saved_seeds, sfp) != n_saved_seeds) {
				fprintf(stderr, "selfplay: seed write failed on game %d\n", g);
				free(buf);
				free(buf2);
				free(seed_buf);
				fclose(sfp);
				fclose(fp);
				free(seeds_in);
				free(net);
				return 1;
			}
			total_seeds += n_saved_seeds;
		}

		total_pos += n_rec;
		total_turns += (u64)turn;

		i32 step = cfg.games >= 10 ? cfg.games / 10 : 1;
		if ((g + 1) % step == 0 || g + 1 == cfg.games) {
			double dt = now_sec() - t0;
			printf("  [%d/%d] pos=%llu W=%d D=%d L=%d %.1f games/s %.0f pos/s\n", g + 1, cfg.games,
			       (unsigned long long)total_pos, w_wins, draws, b_wins,
			       dt > 0.0 ? (double)(g + 1) / dt : 0.0, dt > 0.0 ? (double)total_pos / dt : 0.0);
			fflush(stdout);
		}
	}

	double elapsed = now_sec() - t0;
	if (sfp)
		printf("done: %llu positions (%llu seeds) across %d games (avg %.1f turns, %.0f nodes/s, %.2fs)\n",
		       (unsigned long long)total_pos, (unsigned long long)total_seeds, cfg.games,
		       (double)total_turns / (double)cfg.games,
		       elapsed > 0.0 ? (double)total_nodes / elapsed : 0.0, elapsed);
	else
		printf("done: %llu positions across %d games (avg %.1f turns, %.0f nodes/s, %.2fs)\n",
		       (unsigned long long)total_pos, cfg.games, (double)total_turns / (double)cfg.games,
		       elapsed > 0.0 ? (double)total_nodes / elapsed : 0.0, elapsed);

	free(buf);
	free(buf2);
	free(seed_buf);
	if (sfp)
		fclose(sfp);
	fclose(fp);
	free(seeds_in);
	free(net_b);
	free(net);
	return 0;
}
