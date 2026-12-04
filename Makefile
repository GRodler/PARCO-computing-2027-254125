# PARCO Deliverable 1 - triangle counting
#
#   make          optimized builds       -> ./triangles ./triangles_par
#   make debug    sanitizer builds       -> ./triangles_debug ./triangles_par_debug
#   make test     run tests/ on both builds
#   make pytest   python suite (networkx oracle) on both builds
#   make clean    remove the binaries
#
# _POSIX_C_SOURCE (for getline/clock_gettime) is defined at the top of
# the source file, so it is not repeated here.

CC     = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra
DEBUG_FLAGS = -std=c11 -O0 -g -Wall -Wextra -fsanitize=address,undefined \
              -fno-omit-frame-pointer

SRC = src/seq_triangles.c
BIN = triangles
DBG = triangles_debug

# OpenMP version: same flags plus -fopenmp
PAR_SRC = src/par_triangles.c
PAR     = triangles_par
PAR_DBG = triangles_par_debug

.PHONY: all debug test pytest clean

PYTHON = scripts/.venv/bin/python

all: $(BIN) $(PAR)

$(BIN): $(SRC)
	$(CC) $(CFLAGS) $< -o $@

debug: $(DBG) $(PAR_DBG)

$(DBG): $(SRC)
	$(CC) $(DEBUG_FLAGS) $< -o $@

$(PAR): $(PAR_SRC)
	$(CC) $(CFLAGS) -fopenmp $< -o $@

$(PAR_DBG): $(PAR_SRC)
	$(CC) $(DEBUG_FLAGS) -fopenmp $< -o $@

# Run the suite on the optimized build (catches -O2-only problems) and on
# the sanitizer build (catches memory errors and undefined behaviour).
test: $(BIN) $(DBG)
	@echo "== tests on $(BIN) =="
	@./tests/run_tests.sh ./$(BIN)
	@echo "== tests on $(DBG) (address + undefined sanitizers) =="
	@UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	    ./tests/run_tests.sh ./$(DBG)

# Random and structured graphs checked against networkx
pytest: $(BIN) $(DBG)
	$(PYTHON) tests/test_triangles.py ./$(BIN) ./$(DBG)

clean:
	rm -f $(BIN) $(DBG) $(PAR) $(PAR_DBG)
