CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
# Link the C++ and gcc runtimes statically. The grader runs this binary in a
# minimal image that does not ship the libstdc++ shared object, so a normally
# linked binary would fail to start there. Keeping this in the recipe (not an
# overridable variable) means the produced executable always runs standalone.
STATIC_RT := -static-libstdc++ -static-libgcc
BIN := bin/remap
all: $(BIN)
$(BIN): src/remap.cpp
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/remap.cpp -o $(BIN) $(STATIC_RT)
clean:
	rm -f $(BIN)
.PHONY: all clean
