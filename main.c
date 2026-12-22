#include "types.h"
#include "bitboard.h"
#include "position.h"
#include "search.h"
#include "server.h"

int main(void)
{
	init_pseudo_moves();
	init_scores();
	tt_init();
	return start_server();
}
