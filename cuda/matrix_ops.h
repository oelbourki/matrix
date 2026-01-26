#ifndef MATRIX_OPS_H
#define MATRIX_OPS_H

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Kernel launch error check
#define KERNEL_CHECK() \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "Kernel launch error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Vector operations
extern "C" {
    // Vector addition: result = a + b
    void vector_add(float* a, float* b, float* result, int size);
    
    // Vector subtraction: result = a - b
    void vector_sub(float* a, float* b, float* result, int size);
    
    // Vector scalar multiplication: result = a * scalar
    void vector_scl(float* a, float scalar, float* result, int size);
    
    // Dot product: returns a · b
    float vector_dot(float* a, float* b, int size);
    
    // L1 norm
    float vector_norm_1(float* a, int size);
    
    // L2 norm (Euclidean)
    float vector_norm(float* a, int size);
    
    // Infinity norm
    float vector_norm_inf(float* a, int size);
    
    // Cross product (3D only): result = a × b
    void vector_cross(float* a, float* b, float* result);
    
    // Linear combination: result = sum(coefs[i] * vectors[i])
    void vector_linear_combination(float** vectors, float* coefs, int num_vectors, int size, float* result);
    
    // Linear interpolation: result = u + t * (v - u)
    void vector_lerp(float* u, float* v, float t, float* result, int size);
    
    // Angle cosine between two vectors
    float vector_angle_cos(float* u, float* v, int size);
    
    // Matrix operations
    // Matrix addition: result = a + b
    void matrix_add(float* a, float* b, float* result, int rows, int cols);
    
    // Matrix subtraction: result = a - b
    void matrix_sub(float* a, float* b, float* result, int rows, int cols);
    
    // Matrix scalar multiplication: result = a * scalar
    void matrix_scl(float* a, float scalar, float* result, int rows, int cols);
    
    // Matrix-vector multiplication: result = matrix * vector
    void matrix_mul_vec(float* matrix, float* vector, float* result, int rows, int cols);
    
    // Matrix-matrix multiplication: result = a * b
    void matrix_mul_mat(float* a, float* b, float* result, int rows_a, int cols_a, int cols_b);
    
    // Matrix transpose: result = a^T
    void matrix_transpose(float* a, float* result, int rows, int cols);
    
    // Matrix trace
    float matrix_trace(float* a, int size);
    
    // Matrix determinant (up to 4x4)
    float matrix_determinant(float* a, int size);
    
    // Matrix inverse (up to 4x4)
    void matrix_inverse(float* a, float* result, int size);
    
    // Matrix rank
    int matrix_rank(float* a, int rows, int cols);
    
    // Row echelon form
    void matrix_row_echelon(float* a, float* result, int rows, int cols);
    
    // Matrix linear interpolation: result = u + t * (v - u)
    void matrix_lerp(float* u, float* v, float t, float* result, int rows, int cols);
}

#endif // MATRIX_OPS_H
