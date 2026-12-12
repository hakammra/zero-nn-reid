CC ?= gcc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Werror
LDFLAGS ?= -lm

MAX_TRACKS ?= 32
MAX_DETS ?= 64
DEFS = -DZNN_MAX_TRACKS=$(MAX_TRACKS) -DZNN_MAX_DETS=$(MAX_DETS)

.PHONY: all lib bench test clean

all: lib bench

lib: c99/libzero_nn_mcu.so

c99/libzero_nn_mcu.so: c99/zero_nn_mcu.c c99/zero_nn_mcu.h
	$(CC) $(CFLAGS) $(DEFS) -shared -fPIC c99/zero_nn_mcu.c -o $@ $(LDFLAGS)

bench: c99/demo_benchmark

c99/demo_benchmark: c99/demo_benchmark.c c99/zero_nn_mcu.c c99/zero_nn_mcu.h
	$(CC) $(CFLAGS) $(DEFS) -Ic99 c99/demo_benchmark.c c99/zero_nn_mcu.c -o $@ $(LDFLAGS)

test: bench
	./c99/demo_benchmark

clean:
	rm -f c99/libzero_nn_mcu.so c99/demo_benchmark
