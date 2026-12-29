CC = gcc
ARCH ?= native
CFLAGS_COMMON = -Wall -Wextra -std=c23 -O3 -march=$(ARCH) -flto -pthread
LDFLAGS = -L/usr/local/lib -Wl,-rpath,/usr/local/lib -lcjson

CORE_SRCS = position.c search.c bitboard.c nnue.c
SERVER_SRCS = $(CORE_SRCS) main.c server.c
LOCAL_SRCS = $(CORE_SRCS) main_local.c
TEST_SRCS = $(CORE_SRCS) test_rules.c

SERVER_BIN = snake
LOCAL_BIN = snake-local
TEST_BIN = test-rules
SELFPLAY_BIN = selfplay
ARENA_BIN = arena
NNUE_CHECK_BIN = nnue-check

# Server build: asserts disabled via NDEBUG
CFLAGS_SERVER = $(CFLAGS_COMMON) -DNDEBUG
# Local testing: asserts enabled
CFLAGS_LOCAL = $(CFLAGS_COMMON)
CFLAGS_TEST = -Wall -Wextra -Wpedantic -std=c23 -O0 -g -pthread -fsanitize=address,undefined

.PHONY: all server local test tools clean

all: server

server: $(SERVER_BIN)

local: $(LOCAL_BIN)

tools: $(SELFPLAY_BIN) $(ARENA_BIN) $(NNUE_CHECK_BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

$(SERVER_BIN): $(SERVER_SRCS)
	$(CC) $(CFLAGS_SERVER) -o $@ $(SERVER_SRCS) $(LDFLAGS)

$(LOCAL_BIN): $(LOCAL_SRCS)
	$(CC) $(CFLAGS_LOCAL) -o $@ $(LOCAL_SRCS)

$(SELFPLAY_BIN): $(CORE_SRCS) selfplay.c sim.h
	$(CC) $(CFLAGS_SERVER) -o $@ $(CORE_SRCS) selfplay.c

$(ARENA_BIN): $(CORE_SRCS) arena.c sim.h
	$(CC) $(CFLAGS_SERVER) -o $@ $(CORE_SRCS) arena.c -lm

$(NNUE_CHECK_BIN): $(CORE_SRCS) nnue_check.c sim.h
	$(CC) $(CFLAGS_SERVER) -o $@ $(CORE_SRCS) nnue_check.c

$(TEST_BIN): $(TEST_SRCS) server.c
	$(CC) $(CFLAGS_TEST) -o $@ $(TEST_SRCS) $(LDFLAGS)

clean:
	rm -f $(SERVER_BIN) $(LOCAL_BIN) $(TEST_BIN) $(SELFPLAY_BIN) $(ARENA_BIN) $(NNUE_CHECK_BIN)
