# # ============================================================================
# # Name        : MakeFile
# # Created On  : 11 Nov 2025
# # ============================================================================


# # Compiler & Flags
# CXX = g++

# C_FLAGS = -Wall -g -MMD -MP -I/usr/local/cuda-12.8/include/ -I/usr/local/tensorrt-10.8/include/ -I/usr/local/opencv4/include/opencv4/ -I/usr/include/ -I/usr/include/ffmpeg -I/home/tl4/Library/Json/include
# L_FLAGS = -pthread -fpermissive -L/usr/local/cuda-12.8/lib64/ -L/usr/local/tensorrt-10.8/lib/ -L/usr/local/opencv4/lib64/ -L/usr/lib64/

# L_FLAGS += -lnvinfer -lnvonnxparser -lcudart -lcudnn -lnvinfer_plugin 
# L_FLAGS += -lavformat -lavcodec -lswscale -lavutil -lswresample
# L_FLAGS += -lopencv_highgui -lopencv_ml -lopencv_objdetect -lopencv_photo -lopencv_stitching -lopencv_video -lopencv_calib3d -lopencv_features2d -lopencv_dnn -lopencv_flann -lopencv_videoio -lopencv_imgcodecs -lopencv_imgproc -lopencv_core

  
# # Directories & Source Files
# SRC_DIR = ./Src
# INC_DIR = ./Inc
# OBJ_DIR = ./Obj

# # Target Executable
# TARGET = ./Exe-EotsAI

# # Source Files
# SRC_FILES = $(wildcard $(SRC_DIR)/*.cpp)

# # Object Files
# OBJ_FILES = $(patsubst $(SRC_DIR)/%.cpp, $(OBJ_DIR)/%.o, $(SRC_FILES))

# # Dependancies
# DEPS_FILES = $(OBJ_FILES:.o=.d)

# # Default target
# all: $(TARGET)

# # Link all final executable
# $(TARGET): $(OBJ_FILES)
# 		   $(CXX) -o $@ $^ $(L_FLAGS)

# # Compile each source file in object file
# $(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
# 				$(CXX) $(C_FLAGS) -I$(INC_DIR) -c $< -o $@
				
# # Create Object Directory
# $(OBJ_DIR):
# 	@mkdir -p -m 775 $(OBJ_DIR)

# # Include the dependancy files if they exists
# -include $(DEPS_FILES)

# # Target to clean object files
# clean:
# 	rm -rf $(OBJ_DIR)/*.o $(OBJ_DIR)/*.d $(TARGET)

# # Phony targets
# .PHONY: all clean






# ============================================================================
# Name        : makefile_cpu
# Purpose     : EOTS CPU / Classical Development Build
# Platform    : Ubuntu 22.04 x86_64
# ============================================================================

# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------
CXX = g++

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
SRC_DIR = ./Src
INC_DIR = ./Inc
OBJ_DIR = ./Obj_CPU

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET = ./Exe-EotsAI

# ---------------------------------------------------------------------------
# Compiler Flags
#
# CPU_ONLY:
#   Disables TensorRT / CUDA specific code through conditional compilation.
#
# pkg-config:
#   Uses the OpenCV version installed on this system instead of hard-coded
#   /usr/local/opencv4 paths.
# ---------------------------------------------------------------------------
CXXFLAGS = -Wall -g -MMD -MP -fpermissive
CXXFLAGS += -DCPU_ONLY
CXXFLAGS += -I$(INC_DIR)
CXXFLAGS += $(shell pkg-config --cflags opencv4)
CXXFLAGS += $(shell pkg-config --cflags libavformat libavcodec libswscale libavutil libswresample)

# ---------------------------------------------------------------------------
# Linker Flags
# ---------------------------------------------------------------------------
LDFLAGS = -pthread

# FFmpeg
LDLIBS += $(shell pkg-config --libs libavformat libavcodec libswscale libavutil libswresample)

# OpenCV
LDLIBS += $(shell pkg-config --libs opencv4)

# ---------------------------------------------------------------------------
# Source Files
#
# Start with every CPP file, then remove TensorRT/CUDA implementation files.
# ---------------------------------------------------------------------------
SRC_FILES = $(wildcard $(SRC_DIR)/*.cpp)

SRC_FILES := $(filter-out \
	$(SRC_DIR)/EOVideoAI.cpp \
	$(SRC_DIR)/IRVideoAI.cpp, \
	$(SRC_FILES))

# ---------------------------------------------------------------------------
# Object Files
# ---------------------------------------------------------------------------
OBJ_FILES = $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(SRC_FILES))

# Dependency Files
DEPS_FILES = $(OBJ_FILES:.o=.d)

# ---------------------------------------------------------------------------
# Default Target
# ---------------------------------------------------------------------------
all: $(TARGET)

# ---------------------------------------------------------------------------
# Final Link
# ---------------------------------------------------------------------------
$(TARGET): $(OBJ_FILES)
	$(CXX) -o $@ $^ $(LDFLAGS) $(LDLIBS)

# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ---------------------------------------------------------------------------
# Create Object Directory
# ---------------------------------------------------------------------------
$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
-include $(DEPS_FILES)

# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
clean:
	rm -rf $(OBJ_DIR)
	rm -f $(TARGET)

# ---------------------------------------------------------------------------
# Show Configuration
# ---------------------------------------------------------------------------
info:
	@echo "========================================"
	@echo " EOTS CPU Development Build"
	@echo "========================================"
	@echo "Compiler : $(CXX)"
	@echo "Target   : $(TARGET)"
	@echo "OpenCV   : $$(pkg-config --modversion opencv4)"
	@echo "FFmpeg   : $$(pkg-config --modversion libavformat)"
	@echo ""
	@echo "TensorRT : DISABLED"
	@echo "CUDA     : DISABLED"
	@echo "cuDNN    : DISABLED"
	@echo "========================================"

.PHONY: all clean info