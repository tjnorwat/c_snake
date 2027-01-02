#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>

#include "server.h"
#include "sim.h"

#define PORT 8765
#define BUFFER_SIZE 65536
#define SEARCH_DEPTH 11
#define MAX_LIVE_GAMES 32
#define MAX_LIVE_TURNS 1024

struct live_game_slot {
	bool active;
	u32 id_hash;
	u64 last_seen_sec;
	char game_id[64];
	char opp_name[64];
	u16 n_turns;
	u8 max_len;
	u8 last_you_len;
	u8 last_opp_len;
	struct train_record_v2 *trv2;
	struct seed_position *seeds;
};

static struct live_game_slot g_live_games[MAX_LIVE_GAMES];
static pthread_mutex_t g_live_log_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_search_mu = PTHREAD_MUTEX_INITIALIZER;

static u64 server_now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}

static struct server_cfg g_cfg = {
	.port = PORT,
	.depth = SEARCH_DEPTH,
	.time_ms = 0,
	.threads = 1,
	.net = nullptr,
	.eval_label = "HCE",
	.log_dir = nullptr,
};

static u32 fnv1a_32(const char *s)
{
	u32 h = 2166136261u;

	while (s && *s) {
		h ^= (u8)*s++;
		h *= 16777619u;
	}
	return h;
}

static void copy_sanitized_json(char *dst, size_t dst_sz, const char *src)
{
	size_t o = 0;

	if (dst_sz == 0)
		return;
	if (!src) {
		dst[0] = '\0';
		return;
	}
	for (size_t i = 0; src[i] != '\0' && o + 1 < dst_sz; i++) {
		unsigned char c = (unsigned char)src[i];
		if (c == '"' || c == '\\' || c < 0x20 || c == 0x7f)
			dst[o++] = '_';
		else
			dst[o++] = (char)c;
	}
	dst[o] = '\0';
}

static void live_slot_reset(struct live_game_slot *slot)
{
	free(slot->trv2);
	free(slot->seeds);
	memset(slot, 0, sizeof(*slot));
}

static void live_log_cleanup(void)
{
	pthread_mutex_lock(&g_live_log_mu);
	for (int i = 0; i < MAX_LIVE_GAMES; i++)
		live_slot_reset(&g_live_games[i]);
	pthread_mutex_unlock(&g_live_log_mu);
}

static bool mkdir_p(const char *dir)
{
	char tmp[512];
	size_t len;

	if (!dir || !dir[0])
		return false;
	len = strlen(dir);
	if (len >= sizeof(tmp))
		return false;
	memcpy(tmp, dir, len + 1);
	while (len > 1 && tmp[len - 1] == '/')
		tmp[--len] = '\0';

	for (char *p = tmp + 1; *p; p++) {
		if (*p == '/') {
			*p = '\0';
			if (mkdir(tmp, 0755) != 0 && errno != EEXIST)
				return false;
			*p = '/';
		}
	}
	return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

static const char *json_game_id(cJSON *root)
{
	cJSON *game = cJSON_GetObjectItemCaseSensitive(root, "game");
	cJSON *id = game ? cJSON_GetObjectItemCaseSensitive(game, "id") : nullptr;

	return cJSON_IsString(id) ? id->valuestring : nullptr;
}

static int json_snake_count(cJSON *root)
{
	cJSON *board = cJSON_GetObjectItemCaseSensitive(root, "board");
	cJSON *snakes = board ? cJSON_GetObjectItemCaseSensitive(board, "snakes") : nullptr;

	return cJSON_IsArray(snakes) ? cJSON_GetArraySize(snakes) : 0;
}

static const char *json_opp_name(cJSON *root)
{
	cJSON *you = cJSON_GetObjectItemCaseSensitive(root, "you");
	cJSON *you_id = you ? cJSON_GetObjectItemCaseSensitive(you, "id") : nullptr;
	cJSON *board = cJSON_GetObjectItemCaseSensitive(root, "board");
	cJSON *snakes = board ? cJSON_GetObjectItemCaseSensitive(board, "snakes") : nullptr;
	cJSON *s;

	if (!cJSON_IsArray(snakes))
		return "";
	cJSON_ArrayForEach(s, snakes)
	{
		cJSON *id = cJSON_GetObjectItemCaseSensitive(s, "id");
		if (cJSON_IsString(you_id) && cJSON_IsString(id) &&
		    strcmp(id->valuestring, you_id->valuestring) == 0)
			continue;
		cJSON *name = cJSON_GetObjectItemCaseSensitive(s, "name");
		if (cJSON_IsString(name) && name->valuestring[0])
			return name->valuestring;
		if (cJSON_IsString(id))
			return id->valuestring;
	}
	return "";
}

static struct live_game_slot *live_find_slot(const char *game_id, bool create)
{
	u64 now = (u64)time(nullptr);
	int free_idx = -1;
	int oldest_idx = 0;

	if (!game_id || !game_id[0])
		return nullptr;

	for (int i = 0; i < MAX_LIVE_GAMES; i++) {
		if (g_live_games[i].active && strcmp(g_live_games[i].game_id, game_id) == 0)
			return &g_live_games[i];
		if (!g_live_games[i].active && free_idx < 0)
			free_idx = i;
		if (g_live_games[i].last_seen_sec < g_live_games[oldest_idx].last_seen_sec)
			oldest_idx = i;
	}
	if (!create)
		return nullptr;

	int idx = free_idx >= 0 ? free_idx : oldest_idx;
	struct live_game_slot *slot = &g_live_games[idx];
	live_slot_reset(slot);
	slot->trv2 = malloc((size_t)MAX_LIVE_TURNS * sizeof(*slot->trv2));
	slot->seeds = malloc((size_t)MAX_LIVE_TURNS * sizeof(*slot->seeds));
	if (!slot->trv2 || !slot->seeds) {
		live_slot_reset(slot);
		return nullptr;
	}
	slot->active = true;
	slot->id_hash = fnv1a_32(game_id);
	slot->last_seen_sec = now;
	strncpy(slot->game_id, game_id, sizeof(slot->game_id) - 1);
	return slot;
}

static void live_record_turn(cJSON *root, const struct gamestate *state, int turn, i32 score)
{
	if (!g_cfg.log_dir || !g_cfg.log_dir[0] || turn < 0 || json_snake_count(root) != 2)
		return;
	const char *gid = json_game_id(root);
	if (!gid)
		return;

	pthread_mutex_lock(&g_live_log_mu);
	struct live_game_slot *slot = live_find_slot(gid, true);
	if (!slot) {
		pthread_mutex_unlock(&g_live_log_mu);
		return;
	}
	if (!slot->opp_name[0])
		copy_sanitized_json(slot->opp_name, sizeof(slot->opp_name), json_opp_name(root));

	u16 idx = slot->n_turns;
	if (idx > 0 && slot->seeds[idx - 1].turn == (u16)turn)
		idx--;
	else if (idx >= MAX_LIVE_TURNS) {
		pthread_mutex_unlock(&g_live_log_mu);
		return;
	}

	if (!sim_fill_seed(&slot->seeds[idx], state, slot->id_hash, (u16)turn, 2, SEED_FLAG_ONLINE)) {
		pthread_mutex_unlock(&g_live_log_mu);
		return;
	}
	sim_fill_record_v2(&slot->trv2[idx], state, score, slot->id_hash);
	slot->n_turns = (u16)(idx + 1);
	slot->last_seen_sec = (u64)time(nullptr);
	slot->last_you_len = state->white.length;
	slot->last_opp_len = state->black.length;
	if (state->white.length > slot->max_len)
		slot->max_len = state->white.length;
	if (state->black.length > slot->max_len)
		slot->max_len = state->black.length;
	pthread_mutex_unlock(&g_live_log_mu);
}

static i8 live_end_outcome(cJSON *root)
{
	cJSON *you = cJSON_GetObjectItemCaseSensitive(root, "you");
	cJSON *you_id = you ? cJSON_GetObjectItemCaseSensitive(you, "id") : nullptr;
	cJSON *board = cJSON_GetObjectItemCaseSensitive(root, "board");
	cJSON *snakes = board ? cJSON_GetObjectItemCaseSensitive(board, "snakes") : nullptr;
	bool you_alive = false;
	bool opp_alive = false;
	cJSON *s;

	if (cJSON_IsArray(snakes) && cJSON_IsString(you_id)) {
		cJSON_ArrayForEach(s, snakes)
		{
			cJSON *id = cJSON_GetObjectItemCaseSensitive(s, "id");
			if (!cJSON_IsString(id))
				continue;
			if (strcmp(id->valuestring, you_id->valuestring) == 0)
				you_alive = true;
			else
				opp_alive = true;
		}
	}
	if (you_alive && !opp_alive)
		return 1;
	if (!you_alive && opp_alive)
		return -1;
	return 0;
}

static void live_flush_game(cJSON *root)
{
	if (!g_cfg.log_dir || !g_cfg.log_dir[0])
		return;
	const char *gid = json_game_id(root);

	pthread_mutex_lock(&g_live_log_mu);
	struct live_game_slot *slot = live_find_slot(gid, false);
	if (!slot) {
		pthread_mutex_unlock(&g_live_log_mu);
		return;
	}

	if (slot->n_turns > 0 && mkdir_p(g_cfg.log_dir)) {
		i8 outcome = live_end_outcome(root);
		for (u16 i = 0; i < slot->n_turns; i++) {
			slot->trv2[i].outcome = outcome;
			slot->seeds[i].outcome = outcome;
			if (outcome == -1)
				slot->seeds[i].flags |= SEED_FLAG_LOSS;
		}

		char path_trv2[600], path_seed[600], path_meta[600];
		snprintf(path_trv2, sizeof(path_trv2), "%s/live_games.bin", g_cfg.log_dir);
		snprintf(path_seed, sizeof(path_seed), "%s/live_seeds.bin", g_cfg.log_dir);
		snprintf(path_meta, sizeof(path_meta), "%s/live_games.jsonl", g_cfg.log_dir);

		FILE *f1 = fopen(path_trv2, "ab");
		FILE *f2 = fopen(path_seed, "ab");
		bool ok = false;
		if (f1 && f2) {
			size_t w1 = fwrite(slot->trv2, sizeof(*slot->trv2), slot->n_turns, f1);
			size_t w2 = fwrite(slot->seeds, sizeof(*slot->seeds), slot->n_turns, f2);
			ok = (w1 == slot->n_turns && w2 == slot->n_turns);
		}
		if (f1)
			fclose(f1);
		if (f2)
			fclose(f2);

		if (ok) {
			FILE *fm = fopen(path_meta, "a");
			if (fm) {
				char clean_gid[64], clean_eval[128];
				copy_sanitized_json(clean_gid, sizeof(clean_gid), slot->game_id);
				copy_sanitized_json(clean_eval, sizeof(clean_eval),
						    g_cfg.eval_label ? g_cfg.eval_label : "HCE");
				fprintf(fm,
					"{\"game_id\":\"%s\",\"id_hash\":%u,\"ts\":%llu,"
					"\"turns\":%u,\"max_len\":%u,\"you_len\":%u,\"opp_len\":%u,"
					"\"opp_name\":\"%s\",\"outcome\":%d,\"records\":%u,\"eval\":\"%s\"}\n",
					clean_gid, slot->id_hash, (unsigned long long)time(nullptr),
					slot->n_turns, slot->max_len, slot->last_you_len, slot->last_opp_len,
					slot->opp_name, (int)outcome, slot->n_turns, clean_eval);
				fclose(fm);
			}
		} else {
			fprintf(stderr, "live-log: failed writing game %s to %s\n", slot->game_id, g_cfg.log_dir);
		}
	}
	live_slot_reset(slot);
	pthread_mutex_unlock(&g_live_log_mu);
}

static void send_response(int client_fd, int status, const char *status_text, const char *content_type,
			  const char *body)
{
	char header[512];
	int header_len = snprintf(header, sizeof(header),
				  "HTTP/1.1 %d %s\r\n"
				  "Content-Type: %s\r\n"
				  "Content-Length: %zu\r\n"
				  "Connection: close\r\n"
				  "\r\n",
				  status, status_text, content_type, strlen(body));

	send(client_fd, header, (size_t)header_len, 0);
	send(client_fd, body, strlen(body), 0);
}

static void send_json_response(int client_fd, int status, const char *status_text, cJSON *json)
{
	char *body = cJSON_PrintUnformatted(json);

	if (!body) {
		send_response(client_fd, 500, "Internal Server Error", "text/plain", "Internal Server Error");
		return;
	}

	send_response(client_fd, status, status_text, "application/json", body);
	free(body);
}

static cJSON *battlesnake_info_json(void)
{
	cJSON *root = cJSON_CreateObject();

	cJSON_AddStringToObject(root, "apiversion", "1");
	cJSON_AddStringToObject(root, "author", "Manager");
	cJSON_AddStringToObject(root, "color", "#3e5dc5");
	cJSON_AddStringToObject(root, "head", "rocket-helmet");
	cJSON_AddStringToObject(root, "tail", "rocket");
	cJSON_AddStringToObject(root, "version", "0.0.1");

	return root;
}

static cJSON *move_response_json(const char *move)
{
	cJSON *root = cJSON_CreateObject();

	cJSON_AddStringToObject(root, "move", move);
	return root;
}

static char *http_body(char *request)
{
	char *body = strstr(request, "\r\n\r\n");

	if (!body)
		return NULL;
	return body + 4;
}

/* Read a full HTTP request (headers + Content-Length body) into buffer. */
static ssize_t recv_http_request(int client_fd, char *buffer, size_t buf_size)
{
	ssize_t total = 0;
	char *header_end = NULL;
	long content_length = 0;
	size_t header_len;
	size_t body_got;

	while (total < (ssize_t)buf_size - 1) {
		ssize_t n = recv(client_fd, buffer + total, buf_size - 1 - (size_t)total, 0);

		if (n <= 0)
			break;
		total += n;
		buffer[total] = '\0';

		header_end = strstr(buffer, "\r\n\r\n");
		if (header_end)
			break;
	}

	if (total <= 0)
		return total;

	buffer[total] = '\0';
	header_end = strstr(buffer, "\r\n\r\n");
	if (!header_end)
		return total;

	header_len = (size_t)(header_end - buffer) + 4;

	{
		for (char *p = buffer; p < header_end; p++) {
			if (strncasecmp(p, "Content-Length:", 15) == 0) {
				content_length = strtol(p + 15, NULL, 10);
				break;
			}
		}
	}

	if (content_length < 0)
		content_length = 0;

	body_got = (size_t)total > header_len ? (size_t)total - header_len : 0;

	while (body_got < (size_t)content_length && total < (ssize_t)buf_size - 1) {
		ssize_t n = recv(client_fd, buffer + total, buf_size - 1 - (size_t)total, 0);

		if (n <= 0)
			break;
		total += n;
		body_got += (size_t)n;
	}

	buffer[total] = '\0';
	return total;
}

static enum square sq_from_xy(int x, int y)
{
	if (x < 0 || x >= FILE_NB || y < 0 || y >= RANK_NB)
		return SQ_NONE;
	return make_sq((enum rank)y, (enum file)x);
}

static bool coord_xy(cJSON *coord, int *x, int *y)
{
	cJSON *jx;
	cJSON *jy;

	if (!coord || !cJSON_IsObject(coord))
		return false;

	jx = cJSON_GetObjectItemCaseSensitive(coord, "x");
	jy = cJSON_GetObjectItemCaseSensitive(coord, "y");
	if (!cJSON_IsNumber(jx) || !cJSON_IsNumber(jy))
		return false;

	*x = jx->valueint;
	*y = jy->valueint;
	return true;
}

static bool load_snake(struct player *p, cJSON *snake, int turn)
{
	cJSON *body;
	cJSON *health;
	cJSON *length;
	int n;
	int x, y;

	if (!snake || !cJSON_IsObject(snake))
		return false;

	init_player(p);

	body = cJSON_GetObjectItemCaseSensitive(snake, "body");
	health = cJSON_GetObjectItemCaseSensitive(snake, "health");
	length = cJSON_GetObjectItemCaseSensitive(snake, "length");

	if (!cJSON_IsArray(body))
		return false;

	n = cJSON_GetArraySize(body);
	if (n < 1)
		return false;

	if (!coord_xy(cJSON_GetArrayItem(body, 0), &x, &y))
		return false;
	p->head = sq_from_xy(x, y);
	if (p->head == SQ_NONE)
		return false;

	/* ring order: tail -> neck (API body is head -> tail) */
	for (int i = n - 1; i >= 1; i--) {
		enum square sq;

		if (!coord_xy(cJSON_GetArrayItem(body, i), &x, &y))
			return false;
		sq = sq_from_xy(x, y);
		if (sq == SQ_NONE)
			return false;

		p->body_ring[p->ring_head] = sq;
		/* stacked start segments share the head square; keep head off body bb */
		if (sq != p->head)
			bb_set_sq(&p->body, sq);
		ring_next(&p->ring_head);
	}

	p->dir = DIR_NONE;
	if (n >= 2) {
		enum square neck;

		if (!coord_xy(cJSON_GetArrayItem(body, 1), &x, &y))
			return false;
		neck = sq_from_xy(x, y);
		if (neck != SQ_NONE && neck != p->head)
			p->dir = dir_from_step(neck, p->head);
	}

	p->health = cJSON_IsNumber(health) ? (i8)health->valueint : MAX_HEALTH;
	p->length = cJSON_IsNumber(length) ? (u8)length->valueint : (u8)n;
	/* API body already includes duplicated tail segments after eating. */
	(void)turn;
	p->grow = 0;

	return true;
}

static const char *dir_to_move_str(enum direction d)
{
	switch (d) {
	case DIR_N:
		return "up";
	case DIR_S:
		return "down";
	case DIR_E:
		return "right";
	case DIR_W:
		return "left";
	default:
		return "up";
	}
}

static const char *square_to_move_str(enum square from, enum square to)
{
	if (from == SQ_NONE || to == SQ_NONE)
		return "up";
	return dir_to_move_str(dir_from_step(from, to));
}

static const char *fallback_move(const struct player *self)
{
	enum direction d = self->dir < DIR_STATE_NB ? self->dir : DIR_NONE;
	const struct move_list *pseudo = &pseudo_moves[self->head][d];

	if (pseudo->count == 0)
		return "up";
	return square_to_move_str(self->head, pseudo->sq[0]);
}

static bool parse_move_request(cJSON *root, struct gamestate *state, bool *has_opponent)
{
	cJSON *board;
	cJSON *you;
	cJSON *snakes;
	cJSON *food;
	cJSON *turn_json;
	cJSON *width;
	cJSON *height;
	const char *you_id;
	int turn = 0;
	bool loaded_you = false;

	*has_opponent = false;
	init_gamestate(state);

	board = cJSON_GetObjectItemCaseSensitive(root, "board");
	you = cJSON_GetObjectItemCaseSensitive(root, "you");
	turn_json = cJSON_GetObjectItemCaseSensitive(root, "turn");

	if (!cJSON_IsObject(board) || !cJSON_IsObject(you)) {
		fprintf(stderr, "parse: missing board/you object\n");
		return false;
	}

	if (cJSON_IsNumber(turn_json))
		turn = turn_json->valueint;

	width = cJSON_GetObjectItemCaseSensitive(board, "width");
	height = cJSON_GetObjectItemCaseSensitive(board, "height");
	if (!cJSON_IsNumber(width) || !cJSON_IsNumber(height)) {
		fprintf(stderr, "parse: missing board width/height\n");
		return false;
	}
	if (width->valueint != FILE_NB || height->valueint != RANK_NB) {
		fprintf(stderr, "parse: unsupported board size %dx%d (need %dx%d)\n", width->valueint,
			height->valueint, FILE_NB, RANK_NB);
		return false;
	}

	if (!load_snake(&state->white, you, turn)) {
		fprintf(stderr, "parse: failed to load you snake\n");
		return false;
	}
	loaded_you = true;

	you_id = NULL;
	{
		cJSON *id = cJSON_GetObjectItemCaseSensitive(you, "id");
		if (cJSON_IsString(id))
			you_id = id->valuestring;
	}

	snakes = cJSON_GetObjectItemCaseSensitive(board, "snakes");
	if (cJSON_IsArray(snakes)) {
		cJSON *snake;

		cJSON_ArrayForEach(snake, snakes)
		{
			cJSON *id = cJSON_GetObjectItemCaseSensitive(snake, "id");

			if (you_id && cJSON_IsString(id) && strcmp(id->valuestring, you_id) == 0)
				continue;

			if (!*has_opponent) {
				if (load_snake(&state->black, snake, turn))
					*has_opponent = true;
			}
		}
	}

	food = cJSON_GetObjectItemCaseSensitive(board, "food");
	if (cJSON_IsArray(food)) {
		cJSON *f;

		cJSON_ArrayForEach(f, food)
		{
			int x, y;
			enum square sq;

			if (!coord_xy(f, &x, &y))
				continue;
			sq = sq_from_xy(x, y);
			if (sq != SQ_NONE)
				bb_set_sq(&state->food, sq);
		}
	}

	return loaded_you;
}

static void print_sq(enum square sq)
{
	if (sq >= SQUARE_NB) {
		printf("none");
		return;
	}
	printf("%s%s", file_names[file_of(sq)], rank_names[rank_of(sq)]);
}

static const char *dir_name(enum direction d)
{
	switch (d) {
	case DIR_N:
		return "N";
	case DIR_S:
		return "S";
	case DIR_E:
		return "E";
	case DIR_W:
		return "W";
	case DIR_NONE:
		return "NONE";
	default:
		return "?";
	}
}

static void print_player_pos(const char *label, const struct player *p)
{
	printf("  %s: head=", label);
	print_sq(p->head);
	printf(" dir=%s health=%d length=%u\n", dir_name(p->dir), p->health, p->length);
}

static int request_turn(cJSON *root)
{
	cJSON *turn = cJSON_GetObjectItemCaseSensitive(root, "turn");

	if (cJSON_IsNumber(turn))
		return turn->valueint;
	return -1;
}

static i32 request_timeout_ms(cJSON *root)
{
	cJSON *game = cJSON_GetObjectItemCaseSensitive(root, "game");
	cJSON *timeout = game ? cJSON_GetObjectItemCaseSensitive(game, "timeout") : nullptr;

	if (cJSON_IsNumber(timeout)) {
		i32 v = timeout->valueint;
		if (v < 100)
			v = 100;
		if (v > 10000)
			v = 10000;
		return v;
	}
	return 500;
}

static i32 request_latency_ms(cJSON *root)
{
	cJSON *you = cJSON_GetObjectItemCaseSensitive(root, "you");
	cJSON *lat = you ? cJSON_GetObjectItemCaseSensitive(you, "latency") : nullptr;
	i32 v = 0;

	if (cJSON_IsNumber(lat)) {
		v = lat->valueint;
	} else if (cJSON_IsString(lat) && lat->valuestring && lat->valuestring[0]) {
		char *end = nullptr;
		long parsed = strtol(lat->valuestring, &end, 10);
		if (end != lat->valuestring)
			v = (i32)parsed;
	}
	if (v < 0)
		v = 0;
	if (v > 400)
		v = 400;
	return v;
}

static i32 compute_move_budget_ms(i32 cfg_time_ms, i32 timeout_ms, i32 latency_ms, i32 elapsed_ms)
{
	if (cfg_time_ms <= 0)
		return 0;
	i32 margin = latency_ms + 90;
	if (margin < 140)
		margin = 140;
	i32 max_safe = timeout_ms - margin - elapsed_ms;
	if (max_safe < 15)
		max_safe = 15;
	return cfg_time_ms < max_safe ? cfg_time_ms : max_safe;
}

static const char *choose_solo_move(struct gamestate *state)
{
	struct move_list moves;
	struct player saved;
	enum square best = SQ_NONE;
	i32 best_score = -SCORE_INF;

	gen_legal_moves(state, &state->white, &state->black, &moves);
	if (moves.count == 0)
		return fallback_move(&state->white);

	saved = state->white;

	for (u8 i = 0; i < moves.count; i++) {
		enum square sq = moves.sq[i];
		bool ate = bb_test_sq(&state->food, sq);
		struct bitboard food_saved = state->food;
		i32 score;

		if (ate)
			bb_clear_sq(&state->food, sq);
		apply_snake(&state->white, sq, ate);
		score = g_cfg.net ? nnue_eval(g_cfg.net, state) : eval(state);
		/* prefer eating when eval ties */
		if (ate)
			score += 50;

		if (score > best_score) {
			best_score = score;
			best = sq;
		}

		state->white = saved;
		state->food = food_saved;
	}

	if (best == SQ_NONE)
		return fallback_move(&state->white);
	return square_to_move_str(saved.head, best);
}

static pthread_mutex_t g_stdout_mu = PTHREAD_MUTEX_INITIALIZER;

static const char *choose_move_budgeted(struct gamestate *state, bool has_opponent, u64 t_accept_ns,
					i32 timeout_ms, i32 latency_ms, struct search_result *out_res,
					u64 *out_nodes, bool *out_searched, bool *out_forced,
					i32 *out_budget_ms, double *out_search_ms)
{
	if (out_res) {
		out_res->best_move = SQ_NONE;
		out_res->score = 0;
		out_res->depth = 0;
	}
	if (out_nodes)
		*out_nodes = 0;
	if (out_searched)
		*out_searched = false;
	if (out_forced)
		*out_forced = false;
	if (out_budget_ms)
		*out_budget_ms = 0;
	if (out_search_ms)
		*out_search_ms = 0.0;
	if (!has_opponent)
		return choose_solo_move(state);

	/* Instant response when only 0 or 1 non-suicidal moves exist (avoids burning 300 ms on forced turns). */
	struct move_list safe_ml = { 0 };
	u8 safe_n = gen_safe_moves(state, &state->white, &state->black, &safe_ml);
	if (safe_n == 1) {
		if (out_res) {
			out_res->best_move = safe_ml.sq[0];
			out_res->depth = 0;
			out_res->score = g_cfg.net ? nnue_eval(g_cfg.net, state) : eval(state);
		}
		if (out_forced)
			*out_forced = true;
		return square_to_move_str(state->white.head, safe_ml.sq[0]);
	}
	if (safe_n == 0) {
		if (out_res) {
			out_res->best_move = SQ_NONE;
			out_res->depth = 0;
			out_res->score = -SCORE_MATE + 1;
		}
		if (out_forced)
			*out_forced = true;
		return fallback_move(&state->white);
	}

	u64 nodes = 0;
	pthread_mutex_lock(&g_search_mu);
	u64 t_search0 = server_now_ns();
	i32 elapsed_ms = t_accept_ns > 0 && t_search0 >= t_accept_ns
				 ? (i32)((t_search0 - t_accept_ns) / 1000000ULL)
				 : 0;
	i32 budget_ms = compute_move_budget_ms(g_cfg.time_ms, timeout_ms, latency_ms, elapsed_ms);
	struct search_result result =
		iterative_deepening_timed(state, g_cfg.depth, g_cfg.net, &nodes, 0, budget_ms);
	u64 t_search1 = server_now_ns();
	pthread_mutex_unlock(&g_search_mu);

	if (out_res)
		*out_res = result;
	if (out_nodes)
		*out_nodes = nodes;
	if (out_searched)
		*out_searched = true;
	if (out_budget_ms)
		*out_budget_ms = budget_ms;
	if (out_search_ms)
		*out_search_ms = (double)(t_search1 - t_search0) * 1e-6;

	if (result.best_move == SQ_NONE)
		return fallback_move(&state->white);

	return square_to_move_str(state->white.head, result.best_move);
}

static void handle_start(int client_fd, char *body)
{
	cJSON *root = cJSON_Parse(body ? body : "");
	struct gamestate state;
	bool has_opponent = false;

	send_response(client_fd, 200, "OK", "text/plain", "ok");

	pthread_mutex_lock(&g_stdout_mu);
	printf("\n=== GAME START ===\n");

	if (!body || !body[0]) {
		printf("  (empty request body)\n");
	} else if (!root) {
		printf("  (invalid JSON, body_len=%zu)\n", strlen(body));
	} else if (parse_move_request(root, &state, &has_opponent)) {
		print_player_pos("you (white)", &state.white);
		if (has_opponent)
			print_player_pos("opp (black)", &state.black);
		else
			printf("  opp (black): none\n");
		print_gamestate(&state);
	} else {
		printf("  (failed to parse start board)\n");
	}

	fflush(stdout);
	pthread_mutex_unlock(&g_stdout_mu);

	if (root)
		cJSON_Delete(root);
}

static void handle_move(int client_fd, char *body, u64 t_accept_ns)
{
	cJSON *root = cJSON_Parse(body);
	struct gamestate state;
	bool has_opponent = false;
	const char *move = "up";
	cJSON *resp;
	int turn = -1;

	if (!root) {
		resp = move_response_json(move);
		send_json_response(client_fd, 200, "OK", resp);
		cJSON_Delete(resp);
		pthread_mutex_lock(&g_stdout_mu);
		printf("turn ?: move %s (parse error)\n", move);
		fflush(stdout);
		pthread_mutex_unlock(&g_stdout_mu);
		return;
	}

	turn = request_turn(root);
	i32 timeout_ms = request_timeout_ms(root);
	i32 latency_ms = request_latency_ms(root);

	bool parsed = parse_move_request(root, &state, &has_opponent);
	struct search_result search_res = { 0 };
	u64 search_nodes = 0;
	bool did_search = false;
	bool was_forced = false;
	i32 budget_ms = 0;
	double search_ms = 0.0;

	if (parsed) {
		move = choose_move_budgeted(&state, has_opponent, t_accept_ns, timeout_ms, latency_ms,
					    &search_res, &search_nodes, &did_search, &was_forced, &budget_ms,
					    &search_ms);
	}

	/* Send HTTP response before logging/stdout so disk or stdio never adds move latency. */
	resp = move_response_json(move);
	send_json_response(client_fd, 200, "OK", resp);
	cJSON_Delete(resp);
	double total_ms = (double)(server_now_ns() - t_accept_ns) * 1e-6;

	if (parsed && has_opponent)
		live_record_turn(root, &state, turn, search_res.score);

	pthread_mutex_lock(&g_stdout_mu);
	if (parsed) {
		printf("turn %d:\n", turn);
		print_player_pos("you (white)", &state.white);
		if (has_opponent)
			print_player_pos("opp (black)", &state.black);
		print_gamestate(&state);
		if (did_search) {
			printf("  search: eval=%s depth=%d score=%d nodes=%llu threads=%d "
			       "budget=%dms search=%.1fms total=%.1fms timeout=%dms lat=%dms\n",
			       g_cfg.eval_label ? g_cfg.eval_label : (g_cfg.net ? "NNUE" : "HCE"),
			       search_res.depth, search_res.score, (unsigned long long)search_nodes,
			       search_get_threads(), budget_ms, search_ms, total_ms, timeout_ms, latency_ms);
		} else if (was_forced) {
			printf("  forced: instant move (safe<=1) score=%d total=%.1fms timeout=%dms lat=%dms\n",
			       search_res.score, total_ms, timeout_ms, latency_ms);
		}
		printf("  sending move \"%s\" (from ", move);
		print_sq(state.white.head);
		printf(")\n");
	} else {
		printf("turn %d: sending move \"%s\" (parse failed, total=%.1fms)\n", turn, move, total_ms);
	}
	fflush(stdout);
	pthread_mutex_unlock(&g_stdout_mu);
	cJSON_Delete(root);
}

static void handle_end(int client_fd, char *body)
{
	cJSON *root = cJSON_Parse(body ? body : "");
	int turn = root ? request_turn(root) : -1;

	send_response(client_fd, 200, "OK", "text/plain", "ok");

	pthread_mutex_lock(&g_stdout_mu);
	printf("=== GAME END === (turn %d)\n\n", turn);
	fflush(stdout);
	pthread_mutex_unlock(&g_stdout_mu);

	if (root) {
		live_flush_game(root);
		cJSON_Delete(root);
	}
}

static void handle_request(int client_fd, u64 t_accept_ns)
{
	char buffer[BUFFER_SIZE];
	ssize_t bytes_read = recv_http_request(client_fd, buffer, sizeof(buffer));
	char method[16] = { 0 };
	char path[256] = { 0 };
	char *body;

	if (bytes_read <= 0)
		return;

	if (sscanf(buffer, "%15s %255s", method, path) != 2) {
		send_response(client_fd, 400, "Bad Request", "text/plain", "Bad Request");
		return;
	}

	body = http_body(buffer);

	if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
		cJSON *root = battlesnake_info_json();
		send_json_response(client_fd, 200, "OK", root);
		cJSON_Delete(root);
	} else if (strcmp(method, "POST") == 0 && strcmp(path, "/start") == 0) {
		handle_start(client_fd, body);
	} else if (strcmp(method, "POST") == 0 && strcmp(path, "/move") == 0) {
		handle_move(client_fd, body ? body : "", t_accept_ns);
	} else if (strcmp(method, "POST") == 0 && strcmp(path, "/end") == 0) {
		handle_end(client_fd, body);
	} else {
		send_response(client_fd, 404, "Not Found", "text/plain", "Not Found");
	}
}

struct client_task {
	int fd;
	u64 accept_ns;
};

static void *client_thread_main(void *arg)
{
	struct client_task task = *(struct client_task *)arg;
	free(arg);
	handle_request(task.fd, task.accept_ns);
	close(task.fd);
	return nullptr;
}

int start_server(const struct server_cfg *cfg)
{
	if (cfg)
		g_cfg = *cfg;
	if (g_cfg.port <= 0)
		g_cfg.port = PORT;
	if (g_cfg.depth < 1)
		g_cfg.depth = SEARCH_DEPTH;
	if (!g_cfg.eval_label)
		g_cfg.eval_label = g_cfg.net ? "NNUE" : "HCE";
	if (g_cfg.threads < 1)
		g_cfg.threads = 1;
	search_set_threads(g_cfg.threads);
	search_set_contempt(g_cfg.contempt);
	signal(SIGPIPE, SIG_IGN);

	int server_fd = socket(AF_INET, SOCK_STREAM, 0);
	int opt = 1;
	struct sockaddr_in address = {
		.sin_family = AF_INET,
		.sin_addr.s_addr = INADDR_ANY,
		.sin_port = htons((uint16_t)g_cfg.port),
	};

	if (server_fd < 0) {
		perror("socket");
		return 1;
	}

	setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

	if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
		perror("bind");
		close(server_fd);
		return 1;
	}

	if (listen(server_fd, 32) < 0) {
		perror("listen");
		close(server_fd);
		return 1;
	}

	printf("Battlesnake server listening on http://0.0.0.0:%d\n", g_cfg.port);
	printf("  evaluator: %s (max_depth=%d, time_ms=%d, threads=%d, contempt=%d)\n", g_cfg.eval_label,
	       g_cfg.depth, g_cfg.time_ms, search_get_threads(), search_get_contempt());
	printf("  GET  /       -> snake info\n");
	printf("  POST /start  -> game start\n");
	printf("  POST /move   -> choose move\n");
	printf("  POST /end    -> game over\n");
	printf("Ping: curl http://localhost:%d/\n", g_cfg.port);

	while (true) {
		struct sockaddr_in client_addr;
		socklen_t client_len = sizeof(client_addr);
		int client_fd = accept(server_fd, (struct sockaddr *)&client_addr, &client_len);

		if (client_fd < 0) {
			if (errno == EINTR)
				continue;
			perror("accept");
			continue;
		}

		u64 t_accept_ns = server_now_ns();
		struct timeval tv = { .tv_sec = 1, .tv_usec = 0 };
		setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

		struct client_task *task = malloc(sizeof(*task));
		if (task) {
			task->fd = client_fd;
			task->accept_ns = t_accept_ns;
			pthread_t tid;
			if (pthread_create(&tid, nullptr, client_thread_main, task) == 0) {
				pthread_detach(tid);
				continue;
			}
			free(task);
		}
		handle_request(client_fd, t_accept_ns);
		close(client_fd);
	}

	close(server_fd);
	live_log_cleanup();
	return 0;
}
