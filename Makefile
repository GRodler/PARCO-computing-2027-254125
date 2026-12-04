# PARCO Deliverable 1 - triangle counting
#
#   make          optimized builds       -> ./triangles ./triangles_par
#   make debug    sanitizer builds       -> ./triangles_debug ./triangles_par_debug
#   make test     run tests/ on both builds
#   make pytest   python suite (networkx oracle) on both builds
#   make test-par shell + python suites on the OpenMP builds,
#                 1..16 threads and static/dynamic/guided schedules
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

.PHONY: all debug test pytest test-par clean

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

# Every thread count and schedule must give the same exact count
THREADS   = 1,2,4,8,16
SCHEDULES = static dynamic,64 guided
# (each run's output is printed in full only if it fails)
test-par: $(PAR) $(PAR_DBG)
	@for s in $(SCHEDULES); do \
	    for t in 1 2 4 8 16; do \
	        out=$$(OMP_NUM_THREADS=$$t OMP_SCHEDULE=$$s ./tests/run_tests.sh ./$(PAR)) \
	            || { echo "$$out"; exit 1; }; \
	        echo "$(PAR) threads=$$t schedule=$$s: $$(echo "$$out" | tail -1)"; \
	    done; \
	    out=$$(OMP_SCHEDULE=$$s $(PYTHON) tests/test_triangles.py ./$(PAR) ./$(PAR_DBG) \
	        --threads $(THREADS) 2>&1) || { echo "$$out"; exit 1; }; \
	    echo "python suite schedule=$$s threads=$(THREADS): $$(echo "$$out" | tail -1)"; \
	done

# Benchmarks (needs the SNAP files in data/, see scripts/dataset_stats.py)
#   make stats    dataset table + networkx check -> results/datasets.csv
#   make bench    strong scaling, raw samples    -> results/raw_timings.csv
#   make plots    summary.csv + fig_*.png from the raw samples
#   make tune     tuning experiments E1-E4       -> results/tuning_*.csv, fig_tuning_*.png
.PHONY: stats bench plots tune
stats: $(BIN)
	$(PYTHON) scripts/dataset_stats.py

bench: $(BIN) $(PAR)
	$(PYTHON) scripts/bench.py

plots:
	$(PYTHON) scripts/plots.py

tune: $(BIN) $(PAR)
	$(PYTHON) scripts/tune.py

clean:
	rm -f $(BIN) $(DBG) $(PAR) $(PAR_DBG)
