# ReFIT RC-ARM Makefile
# Builds ESN inference for x86 (testing) and ARM (deployment)

# Compilers
CC_X86 := g++
CC_ARM := aarch64-linux-gnu-g++

# Compiler flags
CFLAGS := -std=c++11 -Wall -Wextra -O3
CFLAGS_DEBUG := -std=c++11 -Wall -Wextra -g -O0

# Libraries
LIBS := -lm

# Source files
SOURCES := esn_arm.cpp
HEADERS := esn_arm.h
TEST_SOURCE := test_esn_arm.cpp

# Output binaries
TARGET_X86 := test_esn_arm_x86
TARGET_ARM := test_esn_arm_arm

# Default target
.PHONY: all
all: x86

# Build for x86 (local testing)
.PHONY: x86
x86: $(TARGET_X86)

$(TARGET_X86): $(SOURCES) $(TEST_SOURCE) $(HEADERS)
	$(CC_X86) $(CFLAGS) -o $@ $(SOURCES) $(TEST_SOURCE) $(LIBS)
	@echo "Built x86 binary: $@"

# Build for x86 with debug symbols
.PHONY: debug
debug: $(SOURCES) $(TEST_SOURCE) $(HEADERS)
	$(CC_X86) $(CFLAGS_DEBUG) -o $(TARGET_X86)_debug $(SOURCES) $(TEST_SOURCE) $(LIBS)
	@echo "Built x86 debug binary: $(TARGET_X86)_debug"

# Build for ARM (cross-compile for KR260)
.PHONY: arm
arm: $(TARGET_ARM)

$(TARGET_ARM): $(SOURCES) $(TEST_SOURCE) $(HEADERS)
	@echo "Cross-compiling for ARM..."
	@if ! command -v $(CC_ARM) > /dev/null 2>&1; then \
		echo "Error: ARM cross-compiler not found"; \
		echo "Install with: sudo apt-get install g++-aarch64-linux-gnu"; \
		exit 1; \
	fi
	$(CC_ARM) $(CFLAGS) -o $@ $(SOURCES) $(TEST_SOURCE) $(LIBS)
	@echo "Built ARM binary: $@"

# Run tests
.PHONY: test
test: x86
	@echo "=== Running RC-ARM tests ==="
	./$(TARGET_X86)
	@echo ""
	@echo "=== Running benchmark (1000 runs, $(MODEL)) ==="
	./$(TARGET_X86) benchmark $(MODEL) 1000

# Test with golden vectors: make test-golden [MODEL=../artifacts/esn/a1-32 | ../artifacts/rnn]
MODEL ?= ../artifacts/esn/a1-64
.PHONY: test-golden
test-golden: x86
	./$(TARGET_X86) golden $(MODEL)

# Clean build artifacts
.PHONY: clean
clean:
	rm -f $(TARGET_X86) $(TARGET_X86)_debug $(TARGET_ARM)
	rm -f *.o

# Help
.PHONY: help
help:
	@echo "ReFIT RC-ARM Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all          - Build x86 binary (default)"
	@echo "  x86          - Build for x86 (local testing)"
	@echo "  debug        - Build x86 with debug symbols"
	@echo "  arm          - Cross-compile for ARM (KR260)"
	@echo "  test         - Run placeholder tests and benchmark"
	@echo "  test-golden  - Test against golden vectors (MODEL=../artifacts/esn/a1-64 default)"
	@echo "  clean        - Remove build artifacts"
	@echo ""
	@echo "Usage:"
	@echo "  make         # Build x86 binary"
	@echo "  make test    # Run tests"
	@echo "  make arm     # Build for ARM"
	@echo ""
	@echo "Note: ARM cross-compilation requires aarch64-linux-gnu-g++"
	@echo "      Install on Ubuntu: sudo apt-get install g++-aarch64-linux-gnu"
