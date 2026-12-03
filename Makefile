# Shortcut for macOS / Linux. The real build is CMake (CMakeLists.txt), which
# also works on Windows; see README.md.
BUILD ?= build

.PHONY: all test clean
all:
	cmake -S . -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD) -j

test: all
	ctest --test-dir $(BUILD) --output-on-failure

clean:
	rm -rf $(BUILD) bin
