#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <cjson/cJSON.h>
#include <sys/socket.h>
#include <unistd.h>

#include "types.h"
#include "position.h"
#include "search.h"
#include "nnue.h"

struct server_cfg {
	i32 port;
	i32 depth;
	i32 time_ms;
	i32 threads;
	i32 contempt;
	const struct nnue_net *net;
	const char *eval_label;
	const char *log_dir;
};

int start_server(const struct server_cfg *cfg);
