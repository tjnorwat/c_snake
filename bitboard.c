#include <stdio.h>

#include "bitboard.h"

struct bitboard rank_bb[RANK_NB];
struct bitboard file_bb[FILE_NB];

void print_bb(const struct bitboard *bb)
{
	(void)bb;
}

void bb_masks_init()
{
	struct bitboard *bb;
	enum square sq;
	enum rank r;
	enum file f;

	for (r = RANK_1; r < RANK_NB; r++) {
		bb = &rank_bb[r];
		init_bb(bb);
		for (f = FILE_A; f < FILE_NB; f++) {
			sq = make_sq(r, f);
			bb_set_sq(bb, sq);
		}
	}

	for (f = FILE_A; f < FILE_NB; f++) {
		bb = &file_bb[f];
		init_bb(bb);
		for (r = RANK_1; r < RANK_NB; r++) {
			sq = make_sq(r, f);
			bb_set_sq(bb, sq);
		}
	}
}