NASM ?= nasm
CC ?= gcc
NASMFLAGS ?= -f elf64
CFLAGS ?= -O2 -Wall -Wextra -std=c11
LDLIBS ?= -lm

.PHONY: all test clean synth

all: bin/run_decoder bin/decoder build/tiny.uvs build/tiny-q8.uvs build/tiny-q4.uvs

build bin:
	mkdir -p $@

build/kernels.o: asm/kernels.asm | build
	$(NASM) $(NASMFLAGS) -o $@ $<

build/decoder.o: asm/decoder.asm | build
	$(NASM) $(NASMFLAGS) -o $@ $<

build/run_decoder.o: src/run_decoder.c | build
	$(CC) $(CFLAGS) -c -o $@ $<

bin/run_decoder: build/kernels.o build/run_decoder.o | bin
	$(CC) -o $@ $^ $(LDLIBS)

# M3 freestanding engine: raw syscalls only, no libc / dynamic linker
bin/decoder: build/decoder.o build/kernels.o | bin
	ld -o $@ $^

bin/ktest: tests/ktest.c build/kernels.o | bin
	$(CC) $(CFLAGS) -o $@ tests/ktest.c build/kernels.o $(LDLIBS)

build/tiny.uvs: tools/make_synth.py tools/uvs.py | build
	python3 tools/make_synth.py $@ f32

build/tiny-q8.uvs: tools/make_synth.py tools/uvs.py | build
	python3 tools/make_synth.py $@ q8_0

build/tiny-q4.uvs: tools/make_synth.py tools/uvs.py | build
	python3 tools/make_synth.py $@ q4_0

test: all bin/ktest
	python3 tests/ktest.py
	python3 tests/parity.py build/tiny.uvs
	python3 tests/parity.py build/tiny-q8.uvs
	python3 tests/parity.py build/tiny-q4.uvs
	python3 tests/parity.py build/tiny.uvs --bin bin/decoder
	python3 tests/parity.py build/tiny-q8.uvs --bin bin/decoder
	python3 tests/parity.py build/tiny-q4.uvs --bin bin/decoder

test-f32: build/tiny.uvs bin/run_decoder
	python3 tests/parity.py build/tiny.uvs

synth: all

ktest: bin/ktest build/kernels.o
	python3 tests/ktest.py

clean:
	rm -rf build bin
