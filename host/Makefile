# ReFIT Host Driver Makefile
# Builds ESN FPGA accelerator host software for ARM (KR260)

# Compilers
CC_ARM := aarch64-linux-gnu-g++
CC_X86 := g++

# Compiler flags
CFLAGS := -std=c++11 -Wall -Wextra -O3
CFLAGS_DEBUG := -std=c++11 -Wall -Wextra -g -O0

# Libraries
LIBS :=

# Source files
SOURCES := esn_accel.cpp
HEADERS := esn_accel.h
TEST_SOURCE := test_accel.cpp

# Output binaries
TARGET_X86 := test_accel_x86
TARGET_ARM := test_accel_arm

# Default target
.PHONY: all
all: arm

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

# Build for x86 (structure testing only, won't access hardware)
.PHONY: x86
x86: $(TARGET_X86)

$(TARGET_X86): $(SOURCES) $(TEST_SOURCE) $(HEADERS)
	$(CC_X86) $(CFLAGS) -o $@ $(SOURCES) $(TEST_SOURCE) $(LIBS)
	@echo "Built x86 binary: $@ (structure test only)"

# Build with debug symbols
.PHONY: debug
debug: $(SOURCES) $(TEST_SOURCE) $(HEADERS)
	$(CC_ARM) $(CFLAGS_DEBUG) -o $(TARGET_ARM)_debug $(SOURCES) $(TEST_SOURCE) $(LIBS)
	@echo "Built ARM debug binary: $(TARGET_ARM)_debug"

# Clean build artifacts
.PHONY: clean
clean:
	rm -f $(TARGET_X86) $(TARGET_ARM) $(TARGET_ARM)_debug
	rm -f *.o

# Help
.PHONY: help
help:
	@echo "ReFIT Host Driver Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all          - Build ARM binary (default)"
	@echo "  arm          - Cross-compile for ARM (KR260)"
	@echo "  x86          - Build for x86 (structure test only)"
	@echo "  debug        - Build ARM with debug symbols"
	@echo "  clean        - Remove build artifacts"
	@echo ""
	@echo "Deployment:"
	@echo "  make arm     # Build"
	@echo "  scp test_accel_arm ubuntu@kr260:/home/ubuntu/"
	@echo "  ssh ubuntu@kr260"
	@echo "  sudo ./test_accel_arm 0xA0000000 benchmark 1000"
	@echo ""
	@echo "Note: Requires aarch64-linux-gnu-g++ for cross-compilation"
	@echo "      Install on Ubuntu: sudo apt-get install g++-aarch64-linux-gnu"
