cmake_minimum_required(VERSION 3.18)
project(MatrixOps CUDA CXX)

# Set CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)

# Enable CUDA separable compilation
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Add executable for tests
add_executable(test_cuda 
    test.cu
    matrix_ops.cu
)

# Set CUDA architecture (adjust based on your GPU)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90" CACHE STRING "CUDA architectures")

# Link CUDA libraries
target_link_libraries(test_cuda 
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
)

# Include directories
target_include_directories(test_cuda PRIVATE
    ${CUDA_INCLUDE_DIRS}
)

# Compiler flags
target_compile_options(test_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

# Add custom target to run tests
add_custom_target(run_tests
    COMMAND test_cuda
    DEPENDS test_cuda
    COMMENT "Running CUDA tests"
)
