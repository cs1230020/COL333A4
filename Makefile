# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall

# Target executables
LEARNER = learn
GENERATOR = generate_data

# Source files
LEARNER_SRC = solution.cpp
GENERATOR_SRC = generate_data.cpp

# Default data file for running tests
DATAFILE ?= records.dat

# Test case file names
TC_SMALL = testcase_small.dat
TC_LARGE = testcase_large.dat
TC_EXTREME = testcase_extreme.dat
TC_HIGH_MISSING = testcase_high_missing.dat

# Default target
all: $(LEARNER)

# Compile the main learner program
$(LEARNER): $(LEARNER_SRC) startup_code.cpp
	$(CXX) $(CXXFLAGS) -o $(LEARNER) $(LEARNER_SRC)

# Compile the data generator program
$(GENERATOR): $(GENERATOR_SRC) startup_code.cpp
	$(CXX) $(CXXFLAGS) -o $(GENERATOR) $(GENERATOR_SRC)

# --- Test Case Generation ---

# Generate a small dataset (1k records, 5% missing)
$(TC_SMALL): $(GENERATOR)
	./$(GENERATOR) -n 1000 -m 0.05 -o $(TC_SMALL)

# Generate a large dataset (20k records, 15% missing)
$(TC_LARGE): $(GENERATOR)
	./$(GENERATOR) -n 20000 -m 0.15 -o $(TC_LARGE)

# Generate an extreme weather dataset (10k records)
$(TC_EXTREME): $(GENERATOR)
	./$(GENERATOR) -n 10000 -e -o $(TC_EXTREME)

# Generate a dataset with high missing rate (10k records, 70% missing)
$(TC_HIGH_MISSING): $(GENERATOR)
	./$(GENERATOR) -n 10000 -m 0.95 -o $(TC_HIGH_MISSING)

# Target to generate all test cases at once
testcases: $(TC_SMALL) $(TC_LARGE) $(TC_EXTREME) $(TC_HIGH_MISSING)

# --- Running and Testing ---

# Run all tccc test cases and copy outputs
TCCC_TC_DIRS = tccc/tc1 tccc/tc2 tccc/tc3 tccc/tc4 tccc/tc5 tccc/tc6 tccc/tc7 tccc/tc8 tccc/tc9 tccc/tc10
TCCC_OUTPUT_DIR = tccc/output


tccc: $(LEARNER)
	@echo "Running all test cases in tccc/ and collecting outputs..."
	@mkdir -p $(TCCC_OUTPUT_DIR)
	@echo "CASE,FORMAT_STATUS,TE_VALUE,TOTAL_ERROR,ENTRY_COUNT,NOTES" > $(TCCC_OUTPUT_DIR)/summary.csv
	@for tc in $(TCCC_TC_DIRS); do \
	  if [ -d $$tc ]; then \
	    name=$$(basename $$tc); \
	    bif=$$(ls $$tc/*.bif 2>/dev/null | grep -v gold_ | grep -v solved_ | head -n1 || true); \
	    dat=$$(ls $$tc/*.dat 2>/dev/null | head -n1 || true); \
	    gold=$$(ls $$tc/gold_*.bif 2>/dev/null | head -n1 || true); \
	    outdir=$(TCCC_OUTPUT_DIR)/$$name; \
	    mkdir -p $$outdir; \
	    if [ -z "$$bif" ] || [ -z "$$dat" ]; then \
	      echo "$$name,ERROR,,,,Missing BIF or DAT" >> $(TCCC_OUTPUT_DIR)/summary.csv; \
	      echo "Skipping $$name (missing files)"; \
	      continue; \
	    fi; \
	    echo "\n--- $$name ---"; \
	    echo "Running: ./run.sh $$bif $$dat"; \
	    ./run.sh "$$bif" "$$dat"; \
	    if [ -f solved_hailfinder.bif ]; then \
	      mv -f solved_hailfinder.bif $$outdir/solved_hailfinder.bif; \
	      if [ -n "$$gold" ]; then \
	        python3 test_case_checker/Format_Checker.py "$$bif" "$$outdir/solved_hailfinder.bif" "$$gold" >> $(TCCC_OUTPUT_DIR)/summary.csv || true; \
	      else \
	        echo "$$name,NO_GOLD,,,,No gold file" >> $(TCCC_OUTPUT_DIR)/summary.csv; \
	      fi; \
	    else \
	      echo "$$name,NO_OUTPUT,,,,Learner did not produce solved_hailfinder.bif" >> $(TCCC_OUTPUT_DIR)/summary.csv; \
	      echo "Failed: solved_hailfinder.bif not created for $$name"; \
	    fi; \
	  fi; \
	done

# Run the program with a specified data file (default: records.dat)
# Usage: make run DATAFILE=testcase_small.dat
run: $(LEARNER)
	./$(LEARNER) hailfinder.bif $(DATAFILE)

# Check the output
check: solved_hailfinder.bif
	./check

# Run and check in one command
# Usage: make test DATAFILE=testcase_small.dat
test: run check

# --- Cleanup ---

# Clean build artifacts, output files, and generated data
clean:
	rm -f $(LEARNER) $(GENERATOR)
	rm -f solved_hailfinder.bif
	rm -f *.o *~
	rm -f testcase_*.dat

# Clean only the output file (keep executables)
cleanout:
	rm -f solved_hailfinder.bif

# Rebuild everything
rebuild: clean all

# --- Help ---

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Main Targets:"
	@echo "  all           - Compile the learner program ('learn')"
	@echo "  testcases     - Generate all predefined test data files"
	@echo "  rebuild       - Clean and recompile the learner"
	@echo ""
	@echo "Running Tests:"
	@echo "  run           - Run 'learn' on default 'records.dat'"
	@echo "  test          - Run 'learn' and check output for 'records.dat'"
	@echo "  run DATAFILE=<file>  - Run 'learn' on a specific data file"
	@echo "  test DATAFILE=<file> - Run and check for a specific data file"
	@echo ""
	@echo "Generating Data:"
	@echo "  make testcase_small.dat   - Generate a small dataset"
	@echo "  make testcase_large.dat   - Generate a large dataset"
	@echo "  make testcase_extreme.dat - Generate an extreme weather dataset"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean         - Remove all build artifacts and generated files"
	@echo "  cleanout      - Remove only the 'solved_hailfinder.bif' output"

.PHONY: all run check test clean cleanout rebuild help testcases tccc