#pragma once

#include <assert.h>

#include "types.h"

struct bitboard {
	u64 lo;
	u64 hi;
};

extern struct bitboard rank_bb[RANK_NB];
extern struct bitboard file_bb[FILE_NB];

void bb_masks_init();

static inline void init_bb(struct bitboard *bb)
{
	bb->lo = 0ULL;
	bb->hi = 0ULL;
}

static inline enum square make_sq(enum rank rank, enum file file)
{
	return (enum square)(rank * FILE_NB + file);
}

static inline enum rank rank_of(enum square sq)
{
	return (enum rank)(sq / FILE_NB);
}

static inline enum file file_of(enum square sq)
{
	return (enum file)(sq % FILE_NB);
}

// bitboard has to be non zero
static inline enum square lsb(const struct bitboard *bb)
{
	assert(bb != nullptr);
	assert(bb->lo || bb->hi);

	i32 bit;

	if (bb->lo)
		bit = __builtin_ctzll(bb->lo);
	else
		bit = 64 + __builtin_ctzll(bb->hi);

	return (enum square)bit;
}

static inline struct bitboard bb_and(const struct bitboard *b1, const struct bitboard *b2)
{
	assert(b1 != nullptr);
	assert(b2 != nullptr);

	return (struct bitboard){
		.lo = b1->lo & b2->lo,
		.hi = b1->hi & b2->hi,
	};
}

static inline struct bitboard bb_or(const struct bitboard *b1, const struct bitboard *b2)
{
	assert(b1 != nullptr);
	assert(b2 != nullptr);

	return (struct bitboard){
		.lo = b1->lo | b2->lo,
		.hi = b1->hi | b2->hi,
	};
}

// call bb_and instead?
// this would mean we have an array for each bb based on the sq
static inline bool bb_test_sq(const struct bitboard *bb, enum square sq)
{
	assert(bb != nullptr);
	assert(sq < SQ_NONE);

	if (sq < 64)
		return (bb->lo >> sq) & 1ULL;

	return (bb->hi >> (sq - 64)) & 1ULL;
}

static inline void bb_set_sq(struct bitboard *bb, enum square sq)
{
	assert(bb != nullptr);
	assert(sq < SQ_NONE);

	if (sq < 64)
		bb->lo |= 1ULL << sq;
	else
		bb->hi |= 1ULL << (sq - 64);
}

static inline void bb_toggle_sq(struct bitboard *bb, enum square sq)
{
	assert(bb != nullptr);
	assert(sq < SQ_NONE);

	if (sq < 64)
		bb->lo ^= 1ULL << sq;
	else
		bb->hi ^= 1ULL << (sq - 64);
}

static inline void bb_clear_sq(struct bitboard *bb, enum square sq)
{
	assert(bb != nullptr);
	assert(sq < SQ_NONE);

	if (sq < 64)
		bb->lo &= ~(1ULL << sq);
	else
		bb->hi &= ~(1ULL << (sq - 64));
}

void print_bb(const struct bitboard *bb);