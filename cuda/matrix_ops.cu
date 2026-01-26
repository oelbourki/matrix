#include "matrix_ops.h"

// CUDA kernels

// Vector addition kernel
__global__ void vector_add_kernel(float* a, float* b, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] + b[idx];
    }
}

// Vector subtraction kernel
__global__ void vector_sub_kernel(float* a, float* b, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] - b[idx];
    }
}

// Vector scalar multiplication kernel
__global__ void vector_scl_kernel(float* a, float scalar, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] * scalar;
    }
}

// Vector dot product kernel (reduction)
__global__ void vector_dot_kernel(float* a, float* b, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] * b[idx];
    }
}

// Reduction kernel for sum
__global__ void reduce_sum_kernel(float* input, float* output, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    sdata[tid] = (idx < size) ? input[idx] : 0.0f;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// Reduction kernel for max
__global__ void reduce_max_kernel(float* input, float* output, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    sdata[tid] = (idx < size) ? fabsf(input[idx]) : 0.0f;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// Reduction kernel for abs sum
__global__ void reduce_abs_sum_kernel(float* input, float* output, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    sdata[tid] = (idx < size) ? fabsf(input[idx]) : 0.0f;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// Matrix addition kernel
__global__ void matrix_add_kernel(float* a, float* b, float* result, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = row * cols + col;
    
    if (row < rows && col < cols) {
        result[idx] = a[idx] + b[idx];
    }
}

// Matrix subtraction kernel
__global__ void matrix_sub_kernel(float* a, float* b, float* result, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = row * cols + col;
    
    if (row < rows && col < cols) {
        result[idx] = a[idx] - b[idx];
    }
}

// Matrix scalar multiplication kernel
__global__ void matrix_scl_kernel(float* a, float scalar, float* result, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = row * cols + col;
    
    if (row < rows && col < cols) {
        result[idx] = a[idx] * scalar;
    }
}

// Matrix-vector multiplication kernel
__global__ void matrix_mul_vec_kernel(float* matrix, float* vector, float* result, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows) {
        float sum = 0.0f;
        for (int col = 0; col < cols; col++) {
            sum += matrix[row * cols + col] * vector[col];
        }
        result[row] = sum;
    }
}

// Matrix-matrix multiplication kernel
__global__ void matrix_mul_mat_kernel(float* a, float* b, float* result, int rows_a, int cols_a, int cols_b) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows_a && col < cols_b) {
        float sum = 0.0f;
        for (int k = 0; k < cols_a; k++) {
            sum += a[row * cols_a + k] * b[k * cols_b + col];
        }
        result[row * cols_b + col] = sum;
    }
}

// Matrix transpose kernel
__global__ void matrix_transpose_kernel(float* a, float* result, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows && col < cols) {
        result[col * rows + row] = a[row * cols + col];
    }
}

// Matrix lerp kernel
__global__ void matrix_lerp_kernel(float* u, float* v, float t, float* result, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = row * cols + col;
    
    if (row < rows && col < cols) {
        result[idx] = u[idx] + t * (v[idx] - u[idx]);
    }
}

// Vector lerp kernel
__global__ void vector_lerp_kernel(float* u, float* v, float t, float* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = u[idx] + t * (v[idx] - u[idx]);
    }
}

// Helper function for reduction
float reduce_sum(float* d_data, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, blocks * sizeof(float)));
    
    reduce_sum_kernel<<<blocks, threads, threads * sizeof(float)>>>(d_data, d_output, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    if (blocks > 1) {
        float* h_output = (float*)malloc(blocks * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, blocks * sizeof(float), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (int i = 0; i < blocks; i++) {
            sum += h_output[i];
        }
        free(h_output);
        cudaFree(d_output);
        return sum;
    } else {
        float result;
        CUDA_CHECK(cudaMemcpy(&result, d_output, sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_output);
        return result;
    }
}

float reduce_max(float* d_data, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, blocks * sizeof(float)));
    
    reduce_max_kernel<<<blocks, threads, threads * sizeof(float)>>>(d_data, d_output, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    if (blocks > 1) {
        float* h_output = (float*)malloc(blocks * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, blocks * sizeof(float), cudaMemcpyDeviceToHost));
        float max_val = h_output[0];
        for (int i = 1; i < blocks; i++) {
            if (h_output[i] > max_val) max_val = h_output[i];
        }
        free(h_output);
        cudaFree(d_output);
        return max_val;
    } else {
        float result;
        CUDA_CHECK(cudaMemcpy(&result, d_output, sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_output);
        return result;
    }
}

float reduce_abs_sum(float* d_data, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, blocks * sizeof(float)));
    
    reduce_abs_sum_kernel<<<blocks, threads, threads * sizeof(float)>>>(d_data, d_output, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    if (blocks > 1) {
        float* h_output = (float*)malloc(blocks * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, blocks * sizeof(float), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (int i = 0; i < blocks; i++) {
            sum += h_output[i];
        }
        free(h_output);
        cudaFree(d_output);
        return sum;
    } else {
        float result;
        CUDA_CHECK(cudaMemcpy(&result, d_output, sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_output);
        return result;
    }
}

// Host function implementations

void vector_add(float* a, float* b, float* result, int size) {
    float *d_a, *d_b, *d_result;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, size * sizeof(float), cudaMemcpyHostToDevice));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads>>>(d_a, d_b, d_result, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
}

void vector_sub(float* a, float* b, float* result, int size) {
    float *d_a, *d_b, *d_result;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, size * sizeof(float), cudaMemcpyHostToDevice));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    vector_sub_kernel<<<blocks, threads>>>(d_a, d_b, d_result, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
}

void vector_scl(float* a, float scalar, float* result, int size) {
    float *d_a, *d_result;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    vector_scl_kernel<<<blocks, threads>>>(d_a, scalar, d_result, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_result);
}

float vector_dot(float* a, float* b, int size) {
    float *d_a, *d_b, *d_temp;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_temp, 0, size * sizeof(float)));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    vector_dot_kernel<<<blocks, threads>>>(d_a, d_b, d_temp, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float result = reduce_sum(d_temp, size);
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_temp);
    
    return result;
}

float vector_norm_1(float* a, int size) {
    float *d_a;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    // reduce_abs_sum_kernel computes abs and reduces in one pass
    float result = reduce_abs_sum(d_a, size);
    
    cudaFree(d_a);
    
    return result;
}

// Square kernel for norm calculation
__global__ void square_kernel(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * in[idx];
}

// Absolute value kernel
__global__ void abs_kernel(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = fabsf(in[idx]);
}

float vector_norm(float* a, int size) {
    float *d_a, *d_temp;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    // Square each element
    CUDA_CHECK(cudaMemset(d_temp, 0, size * sizeof(float)));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    square_kernel<<<blocks, threads>>>(d_a, d_temp, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float sum = reduce_sum(d_temp, size);
    float result = sqrtf(sum);
    
    cudaFree(d_a);
    cudaFree(d_temp);
    
    return result;
}

float vector_norm_inf(float* a, int size) {
    float *d_a;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    // reduce_max_kernel computes abs and reduces in one pass
    float result = reduce_max(d_a, size);
    
    cudaFree(d_a);
    
    return result;
}

void vector_cross(float* a, float* b, float* result) {
    result[0] = a[1] * b[2] - a[2] * b[1];
    result[1] = a[2] * b[0] - a[0] * b[2];
    result[2] = a[0] * b[1] - a[1] * b[0];
}

void vector_linear_combination(float** vectors, float* coefs, int num_vectors, int size, float* result) {
    // Initialize result to zero
    memset(result, 0, size * sizeof(float));
    
    float *d_result, *d_vec, *d_temp;
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vec, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp, size * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    for (int i = 0; i < num_vectors; i++) {
        CUDA_CHECK(cudaMemcpy(d_vec, vectors[i], size * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_temp, 0, size * sizeof(float)));
        vector_scl_kernel<<<blocks, threads>>>(d_vec, coefs[i], d_temp, size);
        KERNEL_CHECK();
        vector_add_kernel<<<blocks, threads>>>(d_result, d_temp, d_result, size);
        KERNEL_CHECK();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_result);
    cudaFree(d_vec);
    cudaFree(d_temp);
}

void vector_lerp(float* u, float* v, float t, float* result, int size) {
    float *d_u, *d_v, *d_result;
    CUDA_CHECK(cudaMalloc(&d_u, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_u, u, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    vector_lerp_kernel<<<blocks, threads>>>(d_u, d_v, t, d_result, size);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_result);
}

float vector_angle_cos(float* u, float* v, int size) {
    float dot = vector_dot(u, v, size);
    float norm_u = vector_norm(u, size);
    float norm_v = vector_norm(v, size);
    
    if (norm_u == 0.0f || norm_v == 0.0f) {
        fprintf(stderr, "Error: Zero vector in angle_cos\n");
        return 0.0f;
    }
    
    float cos_angle = dot / (norm_u * norm_v);
    // Round to 9 decimal places
    return roundf(cos_angle * 1e9f) / 1e9f;
}

void matrix_add(float* a, float* b, float* result, int rows, int cols) {
    float *d_a, *d_b, *d_result;
    int size = rows * cols;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    matrix_add_kernel<<<blocks, threads>>>(d_a, d_b, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
}

void matrix_sub(float* a, float* b, float* result, int rows, int cols) {
    float *d_a, *d_b, *d_result;
    int size = rows * cols;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    matrix_sub_kernel<<<blocks, threads>>>(d_a, d_b, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
}

void matrix_scl(float* a, float scalar, float* result, int rows, int cols) {
    float *d_a, *d_result;
    int size = rows * cols;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    matrix_scl_kernel<<<blocks, threads>>>(d_a, scalar, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_result);
}

void matrix_mul_vec(float* matrix, float* vector, float* result, int rows, int cols) {
    float *d_matrix, *d_vector, *d_result;
    CUDA_CHECK(cudaMalloc(&d_matrix, rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vector, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, rows * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_matrix, matrix, rows * cols * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vector, vector, cols * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, rows * sizeof(float)));
    
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    matrix_mul_vec_kernel<<<blocks, threads>>>(d_matrix, d_vector, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, rows * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_matrix);
    cudaFree(d_vector);
    cudaFree(d_result);
}

void matrix_mul_mat(float* a, float* b, float* result, int rows_a, int cols_a, int cols_b) {
    float *d_a, *d_b, *d_result;
    CUDA_CHECK(cudaMalloc(&d_a, rows_a * cols_a * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, cols_a * cols_b * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, rows_a * cols_b * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, rows_a * cols_a * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, cols_a * cols_b * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, rows_a * cols_b * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols_b + 15) / 16, (rows_a + 15) / 16);
    matrix_mul_mat_kernel<<<blocks, threads>>>(d_a, d_b, d_result, rows_a, cols_a, cols_b);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, rows_a * cols_b * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
}

void matrix_transpose(float* a, float* result, int rows, int cols) {
    float *d_a, *d_result;
    int size = rows * cols;
    CUDA_CHECK(cudaMalloc(&d_a, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_a, a, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    matrix_transpose_kernel<<<blocks, threads>>>(d_a, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_a);
    cudaFree(d_result);
}

float matrix_trace(float* a, int size) {
    float trace = 0.0f;
    for (int i = 0; i < size; i++) {
        trace += a[i * size + i];
    }
    return trace;
}

// Determinant calculation (CPU-based for small matrices)
float matrix_determinant(float* a, int size) {
    if (size == 1) {
        return a[0];
    }
    if (size == 2) {
        return a[0] * a[3] - a[1] * a[2];
    }
    if (size == 3) {
        return a[0] * (a[4] * a[8] - a[5] * a[7]) -
               a[1] * (a[3] * a[8] - a[5] * a[6]) +
               a[2] * (a[3] * a[7] - a[4] * a[6]);
    }
    if (size == 4) {
        float det = 0.0f;
        for (int c = 0; c < 4; c++) {
            float submatrix[9];
            int idx = 0;
            for (int i = 1; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    if (j != c) {
                        submatrix[idx++] = a[i * 4 + j];
                    }
                }
            }
            float sign = (c % 2 == 0) ? 1.0f : -1.0f;
            det += sign * a[c] * matrix_determinant(submatrix, 3);
        }
        return det;
    }
    return 0.0f;
}

void matrix_inverse(float* a, float* result, int size) {
    float det = matrix_determinant(a, size);
    if (fabsf(det) < 1e-9f) {
        fprintf(stderr, "Error: Matrix is singular\n");
        return;
    }
    
    if (size == 2) {
        result[0] = a[3] / det;
        result[1] = -a[1] / det;
        result[2] = -a[2] / det;
        result[3] = a[0] / det;
    } else {
        // Calculate adjugate matrix
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                float submatrix[(size-1)*(size-1)];
                int idx = 0;
                for (int k = 0; k < size; k++) {
                    if (k != i) {
                        for (int l = 0; l < size; l++) {
                            if (l != j) {
                                submatrix[idx++] = a[k * size + l];
                            }
                        }
                    }
                }
                float sign = ((i + j) % 2 == 0) ? 1.0f : -1.0f;
                result[j * size + i] = (sign * matrix_determinant(submatrix, size - 1)) / det;
            }
        }
    }
    
    // Round to 9 decimal places
    for (int i = 0; i < size * size; i++) {
        result[i] = roundf(result[i] * 1e9f) / 1e9f;
    }
}

int matrix_rank(float* a, int rows, int cols) {
    // Simplified rank calculation - would need full row echelon implementation
    float* temp = (float*)malloc(rows * cols * sizeof(float));
    memcpy(temp, a, rows * cols * sizeof(float));
    
    matrix_row_echelon(temp, temp, rows, cols);
    
    int rank = 0;
    for (int i = 0; i < rows; i++) {
        bool non_zero = false;
        for (int j = 0; j < cols; j++) {
            if (fabsf(temp[i * cols + j]) > 1e-9f) {
                non_zero = true;
                break;
            }
        }
        if (non_zero) rank++;
    }
    
    free(temp);
    return rank;
}

void matrix_row_echelon(float* a, float* result, int rows, int cols) {
    // Copy input to result
    memcpy(result, a, rows * cols * sizeof(float));
    
    int lead = 0;
    for (int r = 0; r < rows; r++) {
        if (lead >= cols) break;
        
        int i = r;
        while (fabsf(result[i * cols + lead]) < 1e-9f) {
            i++;
            if (i == rows) {
                i = r;
                lead++;
                if (lead == cols) break;
            }
        }
        if (lead == cols) break;
        
        // Swap rows
        for (int k = 0; k < cols; k++) {
            float temp = result[r * cols + k];
            result[r * cols + k] = result[i * cols + k];
            result[i * cols + k] = temp;
        }
        
        float lv = result[r * cols + lead];
        for (int k = 0; k < cols; k++) {
            result[r * cols + k] /= lv;
        }
        
        for (int i = 0; i < rows; i++) {
            if (i != r) {
                lv = result[i * cols + lead];
                for (int j = 0; j < cols; j++) {
                    result[i * cols + j] -= lv * result[r * cols + j];
                }
            }
        }
        lead++;
    }
    
    // Round to 7 decimal places
    for (int i = 0; i < rows * cols; i++) {
        result[i] = roundf(result[i] * 1e7f) / 1e7f;
    }
}

void matrix_lerp(float* u, float* v, float t, float* result, int rows, int cols) {
    float *d_u, *d_v, *d_result;
    int size = rows * cols;
    CUDA_CHECK(cudaMalloc(&d_u, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_result, size * sizeof(float)));
    
    CUDA_CHECK(cudaMemcpy(d_u, u, size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v, size * sizeof(float), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_result, 0, size * sizeof(float)));
    
    dim3 threads(16, 16);
    dim3 blocks((cols + 15) / 16, (rows + 15) / 16);
    matrix_lerp_kernel<<<blocks, threads>>>(d_u, d_v, t, d_result, rows, cols);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(result, d_result, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_result);
}
