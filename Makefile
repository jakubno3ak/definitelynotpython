# definitelynotpython - build system
#
#   make run EX=examples/test_mlp.c    build & run an example (ARGS=... passes arguments)
#   make bench                         matrix multiplication benchmark
#   make test                          build & run all tests (needs make model)
#   make test-all                      tests in release, debug+sanitizers and BLAS=0 builds
#   make format / make format-check    clang-format all C files / only check
#   make MODE=debug run EX=...         -O0 -g + AddressSanitizer/UBSan
#   make BLAS=0 run EX=...             build without OpenBLAS
#   make data / make mnist             download datasets
#   make model                         download TinyStories 15M + tokenizer
#   make model SIZE=110M               download TinyStories 42M or 110M (same tokenizer)
#   make tinystories                   download TinyStories validation text (perplexity)
#   make clean

CC    ?= gcc
MODE  ?= release
BLAS  ?= 1

CFLAGS   := -std=c11 -Wall -Wextra -fopenmp -MMD -MP
CPPFLAGS := -Iinclude
LDLIBS   := -lm -fopenmp

ifeq ($(MODE),debug)
  CFLAGS  += -O0 -g -fsanitize=address,undefined
  LDFLAGS += -fsanitize=address,undefined
else
  CFLAGS  += -O3 -march=native
endif

ifeq ($(BLAS),1)
  LDLIBS += -lopenblas
else
  CPPFLAGS += -DNO_BLAS
endif

BUILD := build/$(MODE)$(if $(filter 0,$(BLAS)),-noblas)
SRCS  := $(wildcard src/*.c src/backends/*.c)
OBJS  := $(SRCS:%.c=$(BUILD)/%.o)

BOSTON_CSV := boston.csv
PIMA_CSV   := pima-indians-diabetes.csv
DATA       := $(BOSTON_CSV) $(PIMA_CSV)

MODEL_DIR  := models
SIZE       ?= 15M
SIZES      := 15M 42M 110M
ifeq ($(filter $(SIZE),$(SIZES)),)
$(error SIZE must be one of: $(SIZES))
endif
MODEL_BIN  := $(MODEL_DIR)/stories$(SIZE).bin
TOKENIZER  := $(MODEL_DIR)/tokenizer.bin

.PHONY: all run bench test test-all format format-check examples data mnist model tinystories clean help
.DEFAULT_GOAL := help

help:
	@sed -n '3,12p' Makefile | sed 's/^# \{0,1\}//'

# Library objects (compiled once, rebuilt only when changed)
$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

# Any example -> build/<mode>/bin/<path>
$(BUILD)/bin/%: $(BUILD)/%.o $(OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

EXAMPLES := $(wildcard examples/*.c examples/ops/*.c)
examples: $(EXAMPLES:%.c=$(BUILD)/bin/%)
all: examples

run: $(BUILD)/bin/$(basename $(EX)) $(DATA)
	@test -n "$(EX)" || { echo "Usage: make run EX=examples/<file>.c"; exit 1; }
	./$< $(ARGS)

bench: $(BUILD)/bin/examples/ops/matmul_bench
	./$<

TESTS := $(patsubst %.c,$(BUILD)/bin/%,$(wildcard tests/*.c))

test: $(TESTS) $(MODEL_BIN) $(TOKENIZER)
	@fail=0; for t in $(TESTS); do ./$$t || fail=1; done; exit $$fail

test-all:
	$(MAKE) test
	$(MAKE) MODE=debug test
	$(MAKE) BLAS=0 test

C_FILES := $(shell git ls-files '*.c' '*.h')

format:
	clang-format -i $(C_FILES)

format-check:
	clang-format --dry-run --Werror $(C_FILES)

data: $(DATA)

$(BOSTON_CSV):
	wget -q --show-progress https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv -O $@

$(PIMA_CSV):
	wget -q --show-progress https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv -O $@

mnist: mnist_train.csv mnist_test.csv
mnist_%.csv:
	wget -q --show-progress https://pjreddie.com/media/files/$@ -O $@

tinystories: data/TinyStories-valid.txt

data/TinyStories-valid.txt:
	@mkdir -p data
	wget -q --show-progress https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt -O $@

model: $(MODEL_BIN) $(TOKENIZER)

$(MODEL_DIR)/stories%.bin:
	@mkdir -p $(MODEL_DIR)
	wget -q --show-progress https://huggingface.co/karpathy/tinyllamas/resolve/main/stories$*.bin -O $@

$(TOKENIZER):
	@mkdir -p $(MODEL_DIR)
	wget -q --show-progress https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin -O $@

clean:
	rm -rf build

.SECONDARY:
-include $(shell find build -name '*.d' 2>/dev/null)
