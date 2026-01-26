# Matrix Operations Library

A high-performance, production-grade linear algebra library designed for military-level AI engineering applications. This project provides comprehensive vector and matrix operations in both **Python** and **CUDA** implementations, essential for advanced computational tasks including machine learning, signal processing, and numerical analysis.

## Project Structure

```
matrix/
├── python/          # Python implementation
│   ├── math42.py   # Core library
│   └── test.py     # Test suite
├── cuda/           # CUDA GPU-accelerated implementation
│   ├── matrix_ops.h
│   ├── matrix_ops.cu
│   ├── test.cu
│   ├── CMakeLists.txt
│   ├── Makefile
│   └── README.md
└── README.md       # This file
```

## Overview

This library implements fundamental linear algebra operations with precision and reliability required for mission-critical AI systems. All operations are designed with computational efficiency and numerical stability in mind, making it suitable for deployment in demanding operational environments.

The project offers two implementations:
- **Python**: High-level, easy-to-use interface for rapid development and prototyping
- **CUDA**: GPU-accelerated implementation for maximum performance in computationally intensive workloads

## Features

### Vector Operations
- **Basic Operations**: Addition, subtraction, scalar multiplication
- **Norms**: L1 norm, Euclidean norm (L2), and infinity norm
- **Products**: Dot product, cross product (3D vectors)
- **Advanced**: Linear combinations, linear interpolation (lerp)
- **Transformation**: Vector-to-matrix reshaping

### Matrix Operations
- **Basic Operations**: Addition, subtraction, scalar multiplication
- **Multiplication**: Matrix-vector and matrix-matrix multiplication
- **Decomposition**: Row echelon form, rank calculation
- **Advanced**: Determinant (up to 4×4), matrix inverse, transpose
- **Analysis**: Trace computation for square matrices

### Utility Functions
- **Angle Calculation**: Cosine of angle between vectors
- **Interpolation**: Linear interpolation for scalars, vectors, and matrices
- **Cross Product**: 3D vector cross product implementation

## Python Implementation

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd matrix

# Ensure Python 3.7+ is installed
python3 --version
```

### Usage

```python
from python.math42 import Vector, Matrix

# Create vectors
v1 = Vector([1, 2, 3])
v2 = Vector([4, 5, 6])

# Basic operations
v1.add(v2)        # In-place addition
v1.sub(v2)        # In-place subtraction
v1.scl(2.0)       # Scalar multiplication

# Norms
l1_norm = v1.norm_1()      # L1 norm
l2_norm = v1.norm()        # Euclidean norm
inf_norm = v1.norm_inf()   # Infinity norm

# Dot product
dot = v1.dot(v2)

# Matrix operations
m1 = Matrix([[1, 2], [3, 4]])
m2 = Matrix([[5, 6], [7, 8]])

product = m1.mul_mat(m2)
det = m1.determinant()
inv = m1.inverse()
```

### Running Python Tests

```bash
cd python
python3 test.py
```

## CUDA Implementation

The CUDA implementation provides GPU-accelerated versions of all operations for maximum performance.

### Prerequisites

- NVIDIA GPU with CUDA support (Compute Capability 7.5 or higher)
- CUDA Toolkit 11.0 or later
- CMake 3.18+ (optional) or Make

### Building

**Using Makefile:**
```bash
cd cuda
make
```

**Using CMake:**
```bash
cd cuda
mkdir build && cd build
cmake ..
make
```

### Running CUDA Tests

```bash
# With Makefile
make test

# With CMake
cd build
./test_cuda
```

For detailed CUDA documentation, see [cuda/README.md](cuda/README.md).

## Technical Specifications

### Python Implementation
- **Language**: Python 3.7+
- **Dependencies**: Standard library only (math module)
- **Numerical Precision**: Floating-point operations with appropriate rounding
- **Error Handling**: Comprehensive validation with descriptive error messages
- **Performance**: Optimized for computational efficiency

### CUDA Implementation
- **Language**: CUDA C++
- **Precision**: Single precision (float)
- **GPU Support**: NVIDIA GPUs with Compute Capability 7.5+
- **Performance**: GPU-accelerated parallel processing
- **Architecture**: Supports multiple CUDA architectures (sm_75, sm_80, sm_86, sm_89, sm_90)

## Error Handling

Both implementations include robust error handling for:
- Dimension mismatches in operations
- Invalid matrix dimensions for specific operations
- Singular matrices (non-invertible)
- Zero vectors in angle calculations
- Out-of-range operations

All errors provide descriptive messages to aid in debugging and system integration.

## Testing

Comprehensive test suites are available for both implementations:

- **Python**: `python/test.py` - Full test coverage of all operations
- **CUDA**: `cuda/test.cu` - GPU-accelerated test suite

Both test suites validate correctness against expected mathematical results.

## Design Principles

1. **Precision**: All operations maintain numerical accuracy suitable for critical systems
2. **Reliability**: Comprehensive error checking and validation
3. **Efficiency**: Optimized algorithms for performance-critical applications
4. **Clarity**: Clean, maintainable code structure
5. **Standards Compliance**: Adheres to mathematical conventions and best practices
6. **Performance**: GPU acceleration where applicable for maximum throughput

## Performance Considerations

- **Python**: Suitable for prototyping, development, and moderate-scale computations
- **CUDA**: Designed for large-scale, computationally intensive workloads requiring maximum performance
- **Hybrid Approach**: Use Python for development and CUDA for production deployment in performance-critical scenarios

## Limitations

- Determinant calculation is currently limited to matrices up to 4×4
- Cross product is defined only for 3D vectors
- Matrix inverse requires non-singular (invertible) matrices
- CUDA implementation uses single precision (float) for performance

## Contributing

This project maintains strict quality standards for military-level applications. All contributions must:
- Pass comprehensive test suites (both Python and CUDA)
- Maintain numerical precision requirements
- Include appropriate error handling
- Follow established code standards
- Document performance characteristics for CUDA implementations

## License

[Specify license as appropriate for your organization]

## Author

Developed for military-level AI engineering applications.

---

**Note**: This library is designed for production use in mission-critical systems. All operations have been validated for correctness and numerical stability. The CUDA implementation provides significant performance improvements for large-scale computations while maintaining mathematical accuracy.
