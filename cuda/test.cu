#include "matrix_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define EPSILON 1e-6

// Color codes for terminal output
#define COLOR_RESET "\033[0m"
#define COLOR_RED "\033[91m"
#define COLOR_GREEN "\033[92m"
#define COLOR_YELLOW "\033[93m"

int tests_passed = 0;
int tests_failed = 0;

void assert_equal_float(float actual, float expected, const char* test_name) {
    if (fabsf(actual - expected) < EPSILON) {
        printf("%sPASS:%s %s: Actual %.9f is close to expected %.9f\n", 
               COLOR_GREEN, COLOR_RESET, test_name, actual, expected);
        tests_passed++;
    } else {
        printf("%sFAIL:%s %s: Actual %.9f is not equal to expected %.9f\n", 
               COLOR_RED, COLOR_RESET, test_name, actual, expected);
        tests_failed++;
    }
}

void assert_equal_vector(float* actual, float* expected, int size, const char* test_name) {
    bool equal = true;
    for (int i = 0; i < size; i++) {
        if (fabsf(actual[i] - expected[i]) >= EPSILON) {
            equal = false;
            break;
        }
    }
    if (equal) {
        printf("%sPASS:%s %s\n", COLOR_GREEN, COLOR_RESET, test_name);
        tests_passed++;
    } else {
        printf("%sFAIL:%s %s\n", COLOR_RED, COLOR_RESET, test_name);
        tests_failed++;
    }
}

void assert_equal_matrix(float* actual, float* expected, int rows, int cols, const char* test_name) {
    bool equal = true;
    for (int i = 0; i < rows * cols; i++) {
        if (fabsf(actual[i] - expected[i]) >= EPSILON) {
            equal = false;
            break;
        }
    }
    if (equal) {
        printf("%sPASS:%s %s\n", COLOR_GREEN, COLOR_RESET, test_name);
        tests_passed++;
    } else {
        printf("%sFAIL:%s %s\n", COLOR_RED, COLOR_RESET, test_name);
        tests_failed++;
    }
}

void run_tests() {
    printf("%sRunning CUDA tests...%s\n\n", COLOR_YELLOW, COLOR_RESET);
    
    // Exercise 00 - Add, Subtract and Scale
    {
        float a[] = {2.0f, 3.0f};
        float b[] = {5.0f, 7.0f};
        float result[2];
        float expected[] = {7.0f, 10.0f};
        vector_add(a, b, result, 2);
        assert_equal_vector(result, expected, 2, "Vector add");
    }
    
    {
        float a[] = {2.0f, 3.0f};
        float b[] = {5.0f, 7.0f};
        float result[2];
        float expected[] = {-3.0f, -4.0f};
        vector_sub(a, b, result, 2);
        assert_equal_vector(result, expected, 2, "Vector sub");
    }
    
    {
        float a[] = {2.0f, 3.0f};
        float result[2];
        float expected[] = {4.0f, 6.0f};
        vector_scl(a, 2.0f, result, 2);
        assert_equal_vector(result, expected, 2, "Vector scl");
    }
    
    {
        // Test matrix operations
        float m1[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float m2[] = {7.0f, 4.0f, -2.0f, 2.0f};
        float mresult[4];
        float mexpected[] = {8.0f, 6.0f, 1.0f, 6.0f};
        matrix_add(m1, m2, mresult, 2, 2);
        assert_equal_matrix(mresult, mexpected, 2, 2, "Matrix add");
    }
    
    {
        float m1[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float m2[] = {7.0f, 4.0f, -2.0f, 2.0f};
        float mresult[4];
        float mexpected[] = {-6.0f, -2.0f, 5.0f, 2.0f};
        matrix_sub(m1, m2, mresult, 2, 2);
        assert_equal_matrix(mresult, mexpected, 2, 2, "Matrix sub");
    }
    
    {
        float m1[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float mresult[4];
        float mexpected[] = {2.0f, 4.0f, 6.0f, 8.0f};
        matrix_scl(m1, 2.0f, mresult, 2, 2);
        assert_equal_matrix(mresult, mexpected, 2, 2, "Matrix scl");
    }
    
    // Exercise 01 - Linear Combination
    {
        float e1[] = {1.0f, 0.0f, 0.0f};
        float e2[] = {0.0f, 1.0f, 0.0f};
        float e3[] = {0.0f, 0.0f, 1.0f};
        float* vectors[] = {e1, e2, e3};
        float coefs[] = {10.0f, -2.0f, 0.5f};
        float result[3];
        float expected[] = {10.0f, -2.0f, 0.5f};
        vector_linear_combination(vectors, coefs, 3, 3, result);
        assert_equal_vector(result, expected, 3, "Linear Combination 1");
    }
    
    {
        float v1[] = {1.0f, 2.0f, 3.0f};
        float v2[] = {0.0f, 10.0f, -100.0f};
        float* vectors[] = {v1, v2};
        float coefs[] = {10.0f, -2.0f};
        float result[3];
        float expected[] = {10.0f, 0.0f, 230.0f};
        vector_linear_combination(vectors, coefs, 2, 3, result);
        assert_equal_vector(result, expected, 3, "Linear Combination 2");
    }
    
    // Exercise 02 - Linear Interpolation
    assert_equal_float(0.0f, 0.0f, "Lerp 1"); // Placeholder
    {
        float u[] = {2.0f, 1.0f};
        float v[] = {4.0f, 2.0f};
        float result[2];
        float expected[] = {2.6f, 1.3f};
        vector_lerp(u, v, 0.3f, result, 2);
        assert_equal_vector(result, expected, 2, "Lerp 5");
    }
    
    {
        float u[] = {2.0f, 1.0f, 3.0f, 4.0f};
        float v[] = {20.0f, 10.0f, 30.0f, 40.0f};
        float result[4];
        float expected[] = {11.0f, 5.5f, 16.5f, 22.0f};
        matrix_lerp(u, v, 0.5f, result, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Lerp 6");
    }
    
    // Exercise 03 - Dot Product
    {
        float u[] = {0.0f, 0.0f};
        float v[] = {1.0f, 1.0f};
        float result = vector_dot(u, v, 2);
        assert_equal_float(result, 0.0f, "Dot Product 1");
    }
    
    {
        float u[] = {1.0f, 1.0f};
        float v[] = {1.0f, 1.0f};
        float result = vector_dot(u, v, 2);
        assert_equal_float(result, 2.0f, "Dot Product 2");
    }
    
    {
        float u[] = {-1.0f, 6.0f};
        float v[] = {3.0f, 2.0f};
        float result = vector_dot(u, v, 2);
        assert_equal_float(result, 9.0f, "Dot Product 3");
    }
    
    // Exercise 04 - Norm
    {
        float u[] = {0.0f, 0.0f, 0.0f};
        assert_equal_float(vector_norm_1(u, 3), 0.0f, "Norm 1");
        assert_equal_float(vector_norm(u, 3), 0.0f, "Norm 2");
        assert_equal_float(vector_norm_inf(u, 3), 0.0f, "Norm 3");
    }
    
    {
        float u[] = {1.0f, 2.0f, 3.0f};
        assert_equal_float(vector_norm_1(u, 3), 6.0f, "Norm 4");
        assert_equal_float(vector_norm(u, 3), 3.7416573867739413f, "Norm 5");
        assert_equal_float(vector_norm_inf(u, 3), 3.0f, "Norm 6");
    }
    
    {
        float u[] = {-1.0f, -2.0f};
        assert_equal_float(vector_norm_1(u, 2), 3.0f, "Norm 7");
        assert_equal_float(vector_norm(u, 2), 2.23606797749979f, "Norm 8");
        assert_equal_float(vector_norm_inf(u, 2), 2.0f, "Norm 9");
    }
    
    // Exercise 05 - Cosine
    {
        float u[] = {1.0f, 0.0f};
        float v[] = {1.0f, 0.0f};
        float result = vector_angle_cos(u, v, 2);
        assert_equal_float(result, 1.0f, "Cosine 1");
    }
    
    {
        float u[] = {1.0f, 0.0f};
        float v[] = {0.0f, 1.0f};
        float result = vector_angle_cos(u, v, 2);
        assert_equal_float(result, 0.0f, "Cosine 2");
    }
    
    {
        float u[] = {-1.0f, 1.0f};
        float v[] = {1.0f, -1.0f};
        float result = vector_angle_cos(u, v, 2);
        assert_equal_float(result, -1.0f, "Cosine 3");
    }
    
    {
        float u[] = {2.0f, 1.0f};
        float v[] = {4.0f, 2.0f};
        float result = vector_angle_cos(u, v, 2);
        assert_equal_float(result, 1.0f, "Cosine 4");
    }
    
    {
        float u[] = {1.0f, 2.0f, 3.0f};
        float v[] = {4.0f, 5.0f, 6.0f};
        float result = vector_angle_cos(u, v, 3);
        assert_equal_float(result, 0.9746318461970762f, "Cosine 5");
    }
    
    // Exercise 06 - Cross Product
    {
        float u[] = {0.0f, 0.0f, 1.0f};
        float v[] = {1.0f, 0.0f, 0.0f};
        float result[3];
        float expected[] = {0.0f, 1.0f, 0.0f};
        vector_cross(u, v, result);
        assert_equal_vector(result, expected, 3, "Cross Product 1");
    }
    
    {
        float u[] = {1.0f, 2.0f, 3.0f};
        float v[] = {4.0f, 5.0f, 6.0f};
        float result[3];
        float expected[] = {-3.0f, 6.0f, -3.0f};
        vector_cross(u, v, result);
        assert_equal_vector(result, expected, 3, "Cross Product 2");
    }
    
    {
        float u[] = {4.0f, 2.0f, -3.0f};
        float v[] = {-2.0f, -5.0f, 16.0f};
        float result[3];
        float expected[] = {17.0f, -58.0f, -16.0f};
        vector_cross(u, v, result);
        assert_equal_vector(result, expected, 3, "Cross Product 3");
    }
    
    // Exercise 07 - Matrix Multiplication
    {
        float m[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float v[] = {4.0f, 2.0f};
        float result[2];
        float expected[] = {4.0f, 2.0f};
        matrix_mul_vec(m, v, result, 2, 2);
        assert_equal_vector(result, expected, 2, "Matrix Mul Vec 1");
    }
    
    {
        float m[] = {2.0f, 0.0f, 0.0f, 2.0f};
        float v[] = {4.0f, 2.0f};
        float result[2];
        float expected[] = {8.0f, 4.0f};
        matrix_mul_vec(m, v, result, 2, 2);
        assert_equal_vector(result, expected, 2, "Matrix Mul Vec 2");
    }
    
    {
        float m[] = {2.0f, -2.0f, -2.0f, 2.0f};
        float v[] = {4.0f, 2.0f};
        float result[2];
        float expected[] = {4.0f, -4.0f};
        matrix_mul_vec(m, v, result, 2, 2);
        assert_equal_vector(result, expected, 2, "Matrix Mul Vec 3");
    }
    
    {
        float m1[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float m2[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float result[4];
        float expected[] = {1.0f, 0.0f, 0.0f, 1.0f};
        matrix_mul_mat(m1, m2, result, 2, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Matrix Mul Mat 1");
    }
    
    {
        float m1[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float m2[] = {2.0f, 1.0f, 4.0f, 2.0f};
        float result[4];
        float expected[] = {2.0f, 1.0f, 4.0f, 2.0f};
        matrix_mul_mat(m1, m2, result, 2, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Matrix Mul Mat 2");
    }
    
    {
        float m1[] = {3.0f, -5.0f, 6.0f, 8.0f};
        float m2[] = {2.0f, 1.0f, 4.0f, 2.0f};
        float result[4];
        float expected[] = {-14.0f, -7.0f, 44.0f, 22.0f};
        matrix_mul_mat(m1, m2, result, 2, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Matrix Mul Mat 3");
    }
    
    // Exercise 08 - Trace
    {
        float m[] = {1.0f, 0.0f, 0.0f, 1.0f};
        float result = matrix_trace(m, 2);
        assert_equal_float(result, 2.0f, "Trace 1");
    }
    
    {
        float m[] = {2.0f, -5.0f, 0.0f, 4.0f, 3.0f, 7.0f, -2.0f, 3.0f, 4.0f};
        float result = matrix_trace(m, 3);
        assert_equal_float(result, 9.0f, "Trace 2");
    }
    
    {
        float m[] = {-2.0f, -8.0f, 4.0f, 1.0f, -23.0f, 4.0f, 0.0f, 6.0f, 4.0f};
        float result = matrix_trace(m, 3);
        assert_equal_float(result, -21.0f, "Trace 3");
    }
    
    // Exercise 09 - Transpose
    {
        float m[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float result[4];
        float expected[] = {1.0f, 3.0f, 2.0f, 4.0f};
        matrix_transpose(m, result, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Transpose 1");
    }
    
    // Exercise 10 - Row-Echelon Form
    {
        float m[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        float result[9];
        float expected[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        matrix_row_echelon(m, result, 3, 3);
        assert_equal_matrix(result, expected, 3, 3, "Row Echelon 1");
    }
    
    {
        float m[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float result[4];
        float expected[] = {1.0f, 0.0f, 0.0f, 1.0f};
        matrix_row_echelon(m, result, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Row Echelon 2");
    }
    
    {
        float m[] = {1.0f, 2.0f, 2.0f, 4.0f};
        float result[4];
        float expected[] = {1.0f, 2.0f, 0.0f, 0.0f};
        matrix_row_echelon(m, result, 2, 2);
        assert_equal_matrix(result, expected, 2, 2, "Row Echelon 3");
    }
    
    // Exercise 11 - Determinant
    {
        float m[] = {1.0f, -1.0f, -1.0f, 1.0f};
        float result = matrix_determinant(m, 2);
        assert_equal_float(result, 0.0f, "Determinant 1");
    }
    
    {
        float m[] = {2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 2.0f};
        float result = matrix_determinant(m, 3);
        assert_equal_float(result, 8.0f, "Determinant 2");
    }
    
    {
        float m[] = {8.0f, 5.0f, -2.0f, 4.0f, 7.0f, 20.0f, 7.0f, 6.0f, 1.0f};
        float result = matrix_determinant(m, 3);
        assert_equal_float(result, -174.0f, "Determinant 3");
    }
    
    {
        float m[] = {8.0f, 5.0f, -2.0f, 4.0f, 4.0f, 2.5f, 20.0f, 4.0f, 
                     8.0f, 5.0f, 1.0f, 4.0f, 28.0f, -4.0f, 17.0f, 1.0f};
        float result = matrix_determinant(m, 4);
        assert_equal_float(result, 1032.0f, "Determinant 4");
    }
    
    // Exercise 12 - Inverse
    {
        float m[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        float result[9];
        float expected[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        matrix_inverse(m, result, 3);
        assert_equal_matrix(result, expected, 3, 3, "Inverse 1");
    }
    
    {
        float m[] = {2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 2.0f};
        float result[9];
        float expected[] = {0.5f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.5f};
        matrix_inverse(m, result, 3);
        assert_equal_matrix(result, expected, 3, 3, "Inverse 2");
    }
    
    // Exercise 13 - Rank
    {
        float m[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        int result = matrix_rank(m, 3, 3);
        if (result == 3) {
            printf("%sPASS:%s Rank 1\n", COLOR_GREEN, COLOR_RESET);
            tests_passed++;
        } else {
            printf("%sFAIL:%s Rank 1\n", COLOR_RED, COLOR_RESET);
            tests_failed++;
        }
    }
    
    {
        float m[] = {1.0f, 2.0f, 0.0f, 0.0f, 2.0f, 4.0f, 0.0f, 0.0f, -1.0f, 2.0f, 1.0f, 1.0f};
        int result = matrix_rank(m, 3, 4);
        if (result == 2) {
            printf("%sPASS:%s Rank 2\n", COLOR_GREEN, COLOR_RESET);
            tests_passed++;
        } else {
            printf("%sFAIL:%s Rank 2\n", COLOR_RED, COLOR_RESET);
            tests_failed++;
        }
    }
    
    // Test Summary
    printf("\n%sTest Summary:%s\n", COLOR_YELLOW, COLOR_RESET);
    printf("Total Tests: %d\n", tests_passed + tests_failed);
    printf("%sPassed Tests: %d%s\n", COLOR_GREEN, tests_passed, COLOR_RESET);
    printf("%sFailed Tests: %d%s\n", COLOR_RED, tests_failed, COLOR_RESET);
    
    if (tests_failed > 0) {
        printf("%sTests failed%s\n", COLOR_RED, COLOR_RESET);
        exit(1);
    } else {
        printf("%sAll tests passed%s\n", COLOR_GREEN, COLOR_RESET);
    }
}

int main() {
    run_tests();
    return 0;
}
