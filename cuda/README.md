# CUDA Matrix Operations Library

High-performance GPU-accelerated linear algebra operations implemented in CUDA for military-level AI engineering applications.

## Overview

This CUDA implementation provides GPU-accelerated versions of all vector and matrix operations, designed for maximum performance in computationally intensive AI workloads. All operations leverage NVIDIA GPU parallel processing capabilities.

## Prerequisites

- NVIDIA GPU with CUDA support (Compute Capability 7.5 or higher)
- CUDA Toolkit 11.0 or later
- CMake 3.18+ (optional, for CMake build)
- Make (for Makefile build)

## Building

### Using Makefile

```bash
cd cuda
make
```

### Using CMake

```bash
cd cuda
mkdir build
cd build
cmake ..
make
```

## Running Tests

### Using Makefile

```bash
make test
```

### Using CMake

```bash
cd build
make run_tests
# or directly:
./test_cuda
```

## Architecture Support

The build system supports multiple CUDA architectures:
- sm_75 (Turing)
- sm_80 (Ampere)
- sm_86 (Ampere)
- sm_89 (Ada Lovelace)
- sm_90 (Hopper)

To target a specific architecture, modify the `-arch` flags in the Makefile or `CMAKE_CUDA_ARCHITECTURES` in CMakeLists.txt.

## Performance Considerations

- All operations use optimized CUDA kernels with appropriate block and thread configurations
- Memory transfers between host and device are minimized
- Shared memory is utilized for reduction operations
- Fast math operations are enabled for maximum performance

## API

The CUDA implementation provides the same interface as the Python version:

- **Vector Operations**: add, sub, scl, dot, norm_1, norm, norm_inf, cross, linear_combination, lerp, angle_cos
- **Matrix Operations**: add, sub, scl, mul_vec, mul_mat, transpose, trace, determinant, inverse, rank, row_echelon, lerp

See `matrix_ops.h` for complete function signatures.

## Notes

- Determinant and inverse operations are currently CPU-based for matrices up to 4×4 (suitable for small matrices)
- Row echelon form and rank calculations are CPU-based
- All floating-point operations use single precision (float)
- Error checking is performed via CUDA_CHECK macro

## Integration

To use this library in your own CUDA projects:

1. Include `matrix_ops.h` in your source files
2. Link against the compiled object files or create a shared library
3. Ensure CUDA runtime is properly initialized

## Troubleshooting

- **"CUDA error"**: Ensure your GPU supports CUDA and drivers are installed
- **"Architecture mismatch"**: Adjust the `-arch` flags to match your GPU's compute capability
- **Build errors**: Verify CUDA Toolkit installation and PATH settings
