#include "server.h"

#define PORT 8765
#define BUFFER_SIZE 65536
#define SEARCH_DEPTH 11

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
	cJSON_AddStringToObject(root, "color", "#4CAF50");
	cJSON_AddStringToObject(root, "head", "default");
	cJSON_AddStringToObject(root, "tail", "default");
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

	if (n >= 2) {
		enum square neck;

		if (!coord_xy(cJSON_GetArrayItem(body, 1), &x, &y))
			return false;
		neck = sq_from_xy(x, y);
		if (neck != SQ_NONE)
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
	const struct move_list *pseudo = &pseudo_moves[self->head][self->dir];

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
		score = eval(state);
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

static const char *choose_move(struct gamestate *state, bool has_opponent)
{
	if (!has_opponent)
		return choose_solo_move(state);

	struct search_result result = iterative_deepening(state, SEARCH_DEPTH);

	if (result.best_move == SQ_NONE)
		return fallback_move(&state->white);

	return square_to_move_str(state->white.head, result.best_move);
}

static void handle_start(int client_fd, char *body)
{
	cJSON *root = cJSON_Parse(body ? body : "");
	struct gamestate state;
	bool has_opponent = false;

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

	if (root)
		cJSON_Delete(root);

	send_response(client_fd, 200, "OK", "text/plain", "ok");
}

static void handle_move(int client_fd, char *body)
{
	cJSON *root = cJSON_Parse(body);
	struct gamestate state;
	bool has_opponent = false;
	const char *move = "up";
	cJSON *resp;
	int turn = -1;

	if (!root) {
		printf("turn ?: move %s (parse error)\n", move);
		fflush(stdout);
		resp = move_response_json(move);
		send_json_response(client_fd, 200, "OK", resp);
		cJSON_Delete(resp);
		return;
	}

	turn = request_turn(root);

	if (parse_move_request(root, &state, &has_opponent)) {
		printf("turn %d:\n", turn);
		print_player_pos("you (white)", &state.white);
		if (has_opponent)
			print_player_pos("opp (black)", &state.black);
		print_gamestate(&state);

		move = choose_move(&state, has_opponent);
		printf("  sending move \"%s\" (from ", move);
		print_sq(state.white.head);
		printf(")\n");
	} else {
		printf("turn %d: sending move \"%s\" (parse failed)\n", turn, move);
	}
	fflush(stdout);

	resp = move_response_json(move);
	send_json_response(client_fd, 200, "OK", resp);
	cJSON_Delete(resp);
	cJSON_Delete(root);
}

static void handle_end(int client_fd, char *body)
{
	cJSON *root = cJSON_Parse(body ? body : "");
	int turn = root ? request_turn(root) : -1;

	printf("=== GAME END === (turn %d)\n\n", turn);
	fflush(stdout);

	if (root)
		cJSON_Delete(root);

	send_response(client_fd, 200, "OK", "text/plain", "ok");
}

static void handle_request(int client_fd)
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
		handle_move(client_fd, body ? body : "");
	} else if (strcmp(method, "POST") == 0 && strcmp(path, "/end") == 0) {
		handle_end(client_fd, body);
	} else {
		send_response(client_fd, 404, "Not Found", "text/plain", "Not Found");
	}
}

int start_server(void)
{
	int server_fd = socket(AF_INET, SOCK_STREAM, 0);
	int opt = 1;
	struct sockaddr_in address = {
		.sin_family = AF_INET,
		.sin_addr.s_addr = INADDR_ANY,
		.sin_port = htons(PORT),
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

	if (listen(server_fd, 16) < 0) {
		perror("listen");
		close(server_fd);
		return 1;
	}

	printf("Battlesnake server listening on http://0.0.0.0:%d\n", PORT);
	printf("  GET  /       -> snake info\n");
	printf("  POST /start  -> game start\n");
	printf("  POST /move   -> choose move\n");
	printf("  POST /end    -> game over\n");
	printf("Ping: curl http://localhost:%d/\n", PORT);

	while (true) {
		struct sockaddr_in client_addr;
		socklen_t client_len = sizeof(client_addr);
		int client_fd = accept(server_fd, (struct sockaddr *)&client_addr, &client_len);

		if (client_fd < 0) {
			perror("accept");
			continue;
		}

		handle_request(client_fd);
		close(client_fd);
	}

	close(server_fd);
	return 0;
}
