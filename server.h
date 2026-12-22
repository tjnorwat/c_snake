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

int start_server(void);
