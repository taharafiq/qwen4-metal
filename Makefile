# Qwen4-35B-A3B Native Metal 4 Engine (Apple Silicon)
CXX        := clang++
CXXFLAGS   := -std=c++20 -O3 -fobjc-arc -ObjC++
FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics

BUILD_DIR  := build
ENGINE_SRC := engine/qwen4_metal4.mm
METAL_SRCS := $(wildcard engine/*.metal) $(wildcard engine/*.hpp)

.PHONY: all engine dashboard clean help

all: engine

engine: $(BUILD_DIR)/qwen4_metal4 $(BUILD_DIR)/libqwen4_metal4.dylib

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/qwen4_metal4: $(ENGINE_SRC) $(METAL_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $(ENGINE_SRC) -o $@

$(BUILD_DIR)/libqwen4_metal4.dylib: $(ENGINE_SRC) $(METAL_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC -DQWEN4_SHARED_LIB $(FRAMEWORKS) $(ENGINE_SRC) -o $@

dashboard:
	python3 scripts/update_dashboard.py

clean:
	rm -f $(BUILD_DIR)/qwen4_metal4 $(BUILD_DIR)/libqwen4_metal4.dylib

help:
	@echo "Targets:"
	@echo "  make            Build native CLI (build/qwen4_metal4) and shared lib (build/libqwen4_metal4.dylib)"
	@echo "  make dashboard  Regenerate interactive HTML progress dashboard"
	@echo "  make clean      Remove compiled engine binaries"
