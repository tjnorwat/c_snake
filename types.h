#pragma once

#include <stdint.h>

typedef int8_t i8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

typedef float f32;
typedef double f64;

static const char *rank_names[] = {
	" 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9", "10", "11",
};

static const char *file_names[] = {
	"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K",
};

// clang-format off
enum square : u8 {
	SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1, SQ_I1, SQ_J1, SQ_K1,
	SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2, SQ_I2, SQ_J2, SQ_K2,
	SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3, SQ_I3, SQ_J3, SQ_K3,
	SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4, SQ_I4, SQ_J4, SQ_K4,
	SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5, SQ_I5, SQ_J5, SQ_K5,
	SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6, SQ_I6, SQ_J6, SQ_K6,
	SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7, SQ_I7, SQ_J7, SQ_K7,
	SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8, SQ_I8, SQ_J8, SQ_K8,
	SQ_A9, SQ_B9, SQ_C9, SQ_D9, SQ_E9, SQ_F9, SQ_G9, SQ_H9, SQ_I9, SQ_J9, SQ_K9,
	SQ_A10, SQ_B10, SQ_C10, SQ_D10, SQ_E10, SQ_F10, SQ_G10, SQ_H10, SQ_I10, SQ_J10, SQ_K10,
	SQ_A11, SQ_B11, SQ_C11, SQ_D11, SQ_E11, SQ_F11, SQ_G11, SQ_H11, SQ_I11, SQ_J11, SQ_K11,
	SQ_NONE,
	SQUARE_NB = 121
};
// clang-format on

enum direction : u8 {
	DIR_N,
	DIR_E,
	DIR_S,
	DIR_W,
	DIR_NB,
	DIR_NONE = DIR_NB,
};

constexpr u8 DIR_STATE_NB = 5;

// so we can use for loop correctly
enum rank : i8 {
	RANK_1,
	RANK_2,
	RANK_3,
	RANK_4,
	RANK_5,
	RANK_6,
	RANK_7,
	RANK_8,
	RANK_9,
	RANK_10,
	RANK_11,
	RANK_NB,
};

enum file : i8 {
	FILE_A,
	FILE_B,
	FILE_C,
	FILE_D,
	FILE_E,
	FILE_F,
	FILE_G,
	FILE_H,
	FILE_I,
	FILE_J,
	FILE_K,
	FILE_NB,
};

static const i8 dir_delta[DIR_NB] = {
	[DIR_N] = FILE_NB, /* +11 row-major */
	[DIR_E] = 1,
	[DIR_S] = -FILE_NB,
	[DIR_W] = -1,
};

static const enum direction opp[DIR_NB] = {
	[DIR_N] = DIR_S,
	[DIR_E] = DIR_W,
	[DIR_S] = DIR_N,
	[DIR_W] = DIR_E,
};