#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "types.h"
#include "bitboard.h"
#include "position.h"
#include "search.h"
#include "nnue.h"
#include "server.h"

static const char DEFAULT_NNUE_PATH[] = "data/nnue_v14_256_g13all_l74.bin";

static void print_usage(const char *prog)
{
	fprintf(stderr,
		"Usage: %s [--nnue PATH | --hce] [--port PORT] [--depth D] [--time-ms MS] [--threads N]\n"
		"          [--contempt N] [--log-dir DIR | --no-log]\n"
		"  defaults: --nnue %s --port 8765 --time-ms 300 --depth 32 --threads 20 --contempt 40 --log-dir logs/live_games\n",
		prog, DEFAULT_NNUE_PATH);
}

int main(int argc, char **argv)
{
	const char *nnue_path = DEFAULT_NNUE_PATH;
	const char *log_dir = "logs/live_games";
	bool use_hce = false;
	bool depth_set = false;
	i32 port = 8765;
	i32 depth = 32;
	i32 time_ms = 300;
	i32 threads = 12;
	i32 contempt = 40;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--nnue") == 0 && i + 1 < argc) {
			nnue_path = argv[++i];
			use_hce = false;
		} else if (strcmp(argv[i], "--hce") == 0) {
			use_hce = true;
		} else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
			port = atoi(argv[++i]);
		} else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
			depth = atoi(argv[++i]);
			depth_set = true;
		} else if (strcmp(argv[i], "--time-ms") == 0 && i + 1 < argc) {
			time_ms = atoi(argv[++i]);
		} else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
			threads = atoi(argv[++i]);
		} else if (strcmp(argv[i], "--contempt") == 0 && i + 1 < argc) {
			contempt = atoi(argv[++i]);
		} else if (strcmp(argv[i], "--log-dir") == 0 && i + 1 < argc) {
			log_dir = argv[++i];
		} else if (strcmp(argv[i], "--no-log") == 0) {
			log_dir = nullptr;
		} else {
			print_usage(argv[0]);
			return 1;
		}
	}

	if (port < 1 || port > 65535 || depth < 1 || time_ms < 0 || threads < 1 || threads > 32 ||
	    contempt < -500 || contempt > 500) {
		print_usage(argv[0]);
		return 1;
	}
	if (!depth_set && time_ms == 0)
		depth = 11;

	struct nnue_net *net = nullptr;
	char label_buf[512];
	const char *eval_label = "HCE";

	if (!use_hce) {
		net = nnue_alloc();
		if (!net || !nnue_load(net, nnue_path)) {
			fprintf(stderr,
				"main: failed to load NNUE weights from %s (use --nnue PATH or --hce)\n",
				nnue_path);
			free(net);
			return 1;
		}
		const char *arch = net->arch == NNUE_ARCH_V15S ? "SN15-256" :
				   net->arch == NNUE_ARCH_V14S ? "SN14-256" :
				   net->arch == NNUE_ARCH_V13S ? "SN13-256" :
				   net->arch == NNUE_ARCH_V12S ? "SN12-256" :
				   net->arch == NNUE_ARCH_V11S ? "SN11-256" :
				   net->arch == NNUE_ARCH_V10  ? "SN10-384" :
				   net->arch == NNUE_ARCH_V10S ? "SN10-256" :
				   net->arch == NNUE_ARCH_V9   ? "SNN9-384" :
				   net->arch == NNUE_ARCH_V9S  ? "SNN9-256" :
				   net->arch == NNUE_ARCH_V8   ? "SNN8-384" :
				   net->arch == NNUE_ARCH_V8S  ? "SNN8-256" :
				   net->arch == NNUE_ARCH_V7   ? "SNN7-384" :
				   net->arch == NNUE_ARCH_V7S  ? "SNN7-256" :
				   net->arch == NNUE_ARCH_V6   ? "SNN6-384" :
				   net->arch == NNUE_ARCH_V6S  ? "SNN6-256" :
				   net->arch == NNUE_ARCH_V5   ? "SNN5-384" :
				   net->arch == NNUE_ARCH_V5S  ? "SNN5-256" :
				   net->arch == NNUE_ARCH_V4   ? "SNN4" :
				   net->arch == NNUE_ARCH_V3   ? "SNN3" :
				   net->arch == NNUE_ARCH_V2   ? "SNN2" :
								 "SNN1";
		snprintf(label_buf, sizeof(label_buf), "%s (%s)", arch, nnue_path);
		eval_label = label_buf;
	}

	init_pseudo_moves();
	init_scores();
	tt_init();
	search_set_default_flags(SEARCH_DEFAULT_FLAGS);
	search_set_contempt(contempt);

	struct server_cfg cfg = {
		.port = port,
		.depth = depth,
		.time_ms = time_ms,
		.threads = threads,
		.contempt = contempt,
		.net = net,
		.eval_label = eval_label,
		.log_dir = log_dir,
	};
	int rc = start_server(&cfg);

	search_set_threads(1);
	free(net);
	return rc;
}
