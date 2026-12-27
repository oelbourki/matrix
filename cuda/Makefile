# CUDA Compiler
NVCC = nvcc

# Compiler flags - use gencode for multiple architectures
NVCC_FLAGS = -O3 -std=c++17 --use_fast_math \
             -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90,code=sm_90

# Source files
SOURCES = matrix_ops.cu test.cu
OBJECTS = $(SOURCES:.cu=.o)

# Executable name
TARGET = test_cuda

# Default target
all: $(TARGET)

# Build executable
$(TARGET): $(OBJECTS)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET) $(OBJECTS)

# Compile CUDA source files
%.o: %.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# Run tests
test: $(TARGET)
	./$(TARGET)

# Compare the GPU with one CPU core
benchmark: matrix_ops.o benchmark.o
	$(NVCC) $(NVCC_FLAGS) -o benchmark_cuda matrix_ops.o benchmark.o
	./benchmark_cuda

# Clean build artifacts
clean:
	rm -f $(TARGET) $(OBJECTS) benchmark.o benchmark_cuda

# Phony targets
.PHONY: all test benchmark clean
