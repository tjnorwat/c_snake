#include <stdio.h>
#include <stdlib.h>

#include "nnue.h"
#include "position.h"
#include "sim.h"

/*
 * Loads an SNN1 model and prints nnue_eval() for up to max_count train_records
 * so train/train_nnue.py can verify exact C <-> Python parity.
 */
int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "Usage: %s <weights.bin> <records.bin> [max_count]\n", argv[0]);
		return 1;
	}

	const char *weights_path = argv[1];
	const char *records_path = argv[2];
	size_t max_count = argc >= 4 ? (size_t)strtoull(argv[3], nullptr, 10) : 128;

	struct nnue_net *net = nnue_alloc();
	if (!net || !nnue_load(net, weights_path)) {
		fprintf(stderr, "nnue-check: failed to load %s\n", weights_path);
		free(net);
		return 1;
	}

	FILE *fp = fopen(records_path, "rb");
	if (!fp) {
		fprintf(stderr, "nnue-check: failed to open %s\n", records_path);
		free(net);
		return 1;
	}

	size_t done = 0;

	if (net->arch == NNUE_ARCH_V5 || net->arch == NNUE_ARCH_V5S ||
	    net->arch == NNUE_ARCH_V6 || net->arch == NNUE_ARCH_V6S ||
	    net->arch == NNUE_ARCH_V7 || net->arch == NNUE_ARCH_V7S ||
	    net->arch == NNUE_ARCH_V8 || net->arch == NNUE_ARCH_V8S ||
	    net->arch == NNUE_ARCH_V9 || net->arch == NNUE_ARCH_V9S ||
	    net->arch == NNUE_ARCH_V10 || net->arch == NNUE_ARCH_V10S ||
	    net->arch == NNUE_ARCH_V11S || net->arch == NNUE_ARCH_V12S ||
	    net->arch == NNUE_ARCH_V13S || net->arch == NNUE_ARCH_V14S ||
	    net->arch == NNUE_ARCH_V15S) {
		struct train_record_v2 rec;

		while (done < max_count && fread(&rec, sizeof(rec), 1, fp) == 1) {
			struct gamestate gs;

			init_gamestate(&gs);
			gs.white.body = (struct bitboard){ .lo = rec.white_body_lo, .hi = rec.white_body_hi };
			gs.black.body = (struct bitboard){ .lo = rec.black_body_lo, .hi = rec.black_body_hi };
			gs.food = (struct bitboard){ .lo = rec.food_lo, .hi = rec.food_hi };
			gs.white.head = (enum square)rec.white_head;
			gs.black.head = (enum square)rec.black_head;
			gs.white.health = (i8)rec.white_health;
			gs.black.health = (i8)rec.black_health;
			gs.white.length = rec.white_len;
			gs.black.length = rec.black_len;
			gs.white.grow = (rec.flags & 1u) ? 1 : 0;
			gs.black.grow = (rec.flags & 2u) ? 1 : 0;

			printf("%d\n", nnue_eval_v5_with_vacate(net, &gs, rec.vacate,
								(enum square)rec.white_tail,
								(enum square)rec.black_tail));
			done++;
		}
	} else {
		struct train_record rec;

		while (done < max_count && fread(&rec, sizeof(rec), 1, fp) == 1) {
			struct gamestate gs;

			init_gamestate(&gs);
			gs.white.body = (struct bitboard){ .lo = rec.white_body_lo, .hi = rec.white_body_hi };
			gs.black.body = (struct bitboard){ .lo = rec.black_body_lo, .hi = rec.black_body_hi };
			gs.food = (struct bitboard){ .lo = rec.food_lo, .hi = rec.food_hi };
			gs.white.head = (enum square)rec.white_head;
			gs.black.head = (enum square)rec.black_head;
			gs.white.health = (i8)rec.white_health;
			gs.black.health = (i8)rec.black_health;
			gs.white.length = rec.white_len;
			gs.black.length = rec.black_len;
			/* Reconstruct tail_vacates() exactly from stored flags without needing body_ring. */
			gs.white.grow = (rec.flags & 1u) ? 1 : 0;
			gs.black.grow = (rec.flags & 2u) ? 1 : 0;

			printf("%d\n", nnue_eval(net, &gs));
			done++;
		}
	}

	fclose(fp);
	free(net);
	return 0;
}
