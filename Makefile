# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++11 -O2 -Wall

# Target executable
TARGET = learn

# Source file
SRC = solution.cpp

# Default target
all: $(TARGET)

# Compile the program
$(TARGET): $(SRC) startup_code.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# Run the program with default files
run: $(TARGET)
	./$(TARGET) hailfinder.bif records.dat

# Check the output
check: solved_hailfinder.bif
	./check

# Run and check in one command
test: run check

# Clean build artifacts and output files
clean:
	rm -f $(TARGET)
	rm -f solved_hailfinder.bif
	rm -f *.o
	rm -f *~

# Clean only the output file (keep executable)
cleanout:
	rm -f solved_hailfinder.bif

# Rebuild everything
rebuild: clean all

# Help message
help:
	@echo "Available targets:"
	@echo "  make          - Compile the program"
	@echo "  make run      - Compile and run with default files"
	@echo "  make check    - Run format checker"
	@echo "  make test     - Run program and check output"
	@echo "  make clean    - Remove all build artifacts and output"
	@echo "  make cleanout - Remove only solved_hailfinder.bif"
	@echo "  make rebuild  - Clean and recompile"
	@echo "  make help     - Show this help message"

.PHONY: all run check test clean cleanout rebuild help