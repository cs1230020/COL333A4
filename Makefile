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

.PHONY: all run check test clean cleanout rebuild help testcases