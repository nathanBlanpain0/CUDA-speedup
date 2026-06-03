#include "mimo_cuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(err) cuda_check((err), __FILE__, __LINE__)

static inline void cuda_check(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error at %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

#define CUBLAS_CHECK(err) cublas_check((err), __FILE__, __LINE__)

static inline void cublas_check(cublasStatus_t err, const char *file, int line) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS Error at %s:%d: %d\n", file, line, err);
        exit(EXIT_FAILURE);
    }
}

#define BLOCK_SIZE 256

// ============================================================================
// CUDA Kernels
// ============================================================================

// Transpose kernel for complex matrices
__global__ void transpose_kernel(cuDoubleComplex* src, cuDoubleComplex* dest, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        int i = idx / cols;
        int j = idx % cols;
        dest[j * rows + i] = src[i * cols + j];
    }
}

// Scalar multiplication kernel
__global__ void scalar_mult_kernel(cuDoubleComplex* A, cuDoubleComplex scalar, cuDoubleComplex* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        result[idx] = cuCmul(scalar, A[idx]);
    }
}

// Matrix addition kernel
__global__ void mat_add_kernel(cuDoubleComplex* A, cuDoubleComplex* B, cuDoubleComplex* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        result[idx] = cuCadd(A[idx], B[idx]);
    }
}

// Matrix subtraction kernel
__global__ void mat_sub_kernel(cuDoubleComplex* A, cuDoubleComplex* B, cuDoubleComplex* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        result[idx] = cuCsub(A[idx], B[idx]);
    }
}

// Eye matrix (identity) kernel
__global__ void eye_kernel(cuDoubleComplex* matrix, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = size * size;
    
    if (idx < total_elements) {
        int i = idx / size;
        int j = idx % size;
        matrix[i * size + j] = (i == j) ? make_cuDoubleComplex(1.0, 0.0) : make_cuDoubleComplex(0.0, 0.0);
    }
}

// ============================================================================
// Memory Management Functions
// ============================================================================

Complex_matrix_cuda host_to_device(Complex_matrix h_mat) {
    Complex_matrix_cuda d_mat;
    d_mat.rows = h_mat.rows;
    d_mat.cols = h_mat.cols;
    
    int size = h_mat.rows * h_mat.cols;
    
    // Allocate device memory
    CUDA_CHECK(cudaMalloc((void**)&d_mat.d_data, size * sizeof(cuDoubleComplex)));
    
    // Copy complex data from host to device
    CUDA_CHECK(cudaMemcpy(d_mat.d_data, (cuDoubleComplex*)h_mat.data, 
                          size * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
    
    return d_mat;
}

Complex_matrix device_to_host(Complex_matrix_cuda d_mat) {
    Complex_matrix h_mat;
    h_mat.rows = d_mat.rows;
    h_mat.cols = d_mat.cols;
    h_mat.data = (_Complex double*)malloc(d_mat.rows * d_mat.cols * sizeof(_Complex double));
    
    if (h_mat.data == NULL) {
        fprintf(stderr, "Host memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    
    CUDA_CHECK(cudaMemcpy(h_mat.data, d_mat.d_data, 
                          d_mat.rows * d_mat.cols * sizeof(cuDoubleComplex), 
                          cudaMemcpyDeviceToHost));
    
    return h_mat;
}

void free_device_matrix(Complex_matrix_cuda d_mat) {
    if (d_mat.d_data != NULL) {
        CUDA_CHECK(cudaFree(d_mat.d_data));
    }
}

// ============================================================================
// Device Matrix Operation Functions
// ============================================================================

Complex_matrix_cuda device_eye(int size) {
    Complex_matrix_cuda eye_mat;
    eye_mat.rows = size;
    eye_mat.cols = size;
    
    int total_elements = size * size;
    CUDA_CHECK(cudaMalloc((void**)&eye_mat.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    eye_kernel<<<num_blocks, BLOCK_SIZE>>>(eye_mat.d_data, size);
    CUDA_CHECK(cudaGetLastError());
    
    return eye_mat;
}

Complex_matrix_cuda device_transpose(Complex_matrix_cuda A) {
    Complex_matrix_cuda result;
    result.rows = A.cols;
    result.cols = A.rows;
    
    int total_elements = A.rows * A.cols;
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    transpose_kernel<<<num_blocks, BLOCK_SIZE>>>(A.d_data, result.d_data, A.rows, A.cols);
    CUDA_CHECK(cudaGetLastError());
    
    return result;
}

Complex_matrix_cuda device_scalar_mult(Complex_matrix_cuda A, cuDoubleComplex scalar) {
    Complex_matrix_cuda result;
    result.rows = A.rows;
    result.cols = A.cols;
    
    int total_elements = A.rows * A.cols;
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scalar_mult_kernel<<<num_blocks, BLOCK_SIZE>>>(A.d_data, scalar, result.d_data, total_elements);
    CUDA_CHECK(cudaGetLastError());
    
    return result;
}

Complex_matrix_cuda device_mat_add(Complex_matrix_cuda A, Complex_matrix_cuda B) {
    Complex_matrix_cuda result;
    result.rows = A.rows;
    result.cols = A.cols;
    
    int total_elements = A.rows * A.cols;
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mat_add_kernel<<<num_blocks, BLOCK_SIZE>>>(A.d_data, B.d_data, result.d_data, total_elements);
    CUDA_CHECK(cudaGetLastError());
    
    return result;
}

Complex_matrix_cuda device_mat_sub(Complex_matrix_cuda A, Complex_matrix_cuda B) {
    Complex_matrix_cuda result;
    result.rows = A.rows;
    result.cols = A.cols;
    
    int total_elements = A.rows * A.cols;
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mat_sub_kernel<<<num_blocks, BLOCK_SIZE>>>(A.d_data, B.d_data, result.d_data, total_elements);
    CUDA_CHECK(cudaGetLastError());
    
    return result;
}

Complex_matrix_cuda device_mat_mult(cublasHandle_t handle, Complex_matrix_cuda A, Complex_matrix_cuda B) {
    // A: m x n, B: n x p -> result: m x p
    Complex_matrix_cuda result;
    result.rows = A.rows;
    result.cols = B.cols;
    
    int m = A.rows;
    int n = A.cols;
    int p = B.cols;
    
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, m * p * sizeof(cuDoubleComplex)));
    
    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
    
    CUBLAS_CHECK(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
                             m, p, n, 
                             &alpha, A.d_data, m, B.d_data, n, 
                             &beta, result.d_data, m));
    
    return result;
}

cuDoubleComplex device_vec_dot(cublasHandle_t handle, Complex_matrix_cuda A, Complex_matrix_cuda B) {
    // Compute dot product of two vectors (assuming column vectors)
    int n = A.rows * A.cols;
    cuDoubleComplex result;
    
    CUBLAS_CHECK(cublasZdotc(handle, n, A.d_data, 1, B.d_data, 1, &result));
    
    return result;
}

void device_copy(Complex_matrix_cuda dest, Complex_matrix_cuda src) {
    int total_elements = src.rows * src.cols;
    CUDA_CHECK(cudaMemcpy(dest.d_data, src.d_data, 
                          total_elements * sizeof(cuDoubleComplex), 
                          cudaMemcpyDeviceToDevice));
}

// ============================================================================
// CG-based MMSE Detection Algorithm (GPU-accelerated)
// ============================================================================

Complex_matrix_cuda mimo_cuda(Complex_matrix H, Complex_matrix y, int K, int N0, int max_iter, double tol) {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    
    // Transfer inputs to device
    Complex_matrix_cuda d_H = host_to_device(H);
    Complex_matrix_cuda d_y = host_to_device(y);
    
    // Step 1: Compute H_T = H^T
    Complex_matrix_cuda d_H_T = device_transpose(d_H);
    
    // Step 2: Compute eye_K = I(K)
    Complex_matrix_cuda d_eye_K = device_eye(K);
    
    // Step 3: Compute H_T_H = H^T * H
    Complex_matrix_cuda d_H_T_H = device_mat_mult(handle, d_H_T, d_H);
    
    // Step 4: Compute eye_K_N0 = N0 * I(K)
    cuDoubleComplex scalar_N0 = make_cuDoubleComplex((double)N0, 0.0);
    Complex_matrix_cuda d_eye_K_N0 = device_scalar_mult(d_eye_K, scalar_N0);
    
    // Step 5: Compute A = H^T_H + N0*I
    Complex_matrix_cuda d_A = device_mat_add(d_H_T_H, d_eye_K_N0);
    
    // Step 6: Compute b = H^T * y
    Complex_matrix_cuda d_b = device_mat_mult(handle, d_H_T, d_y);
    
    // Free intermediate matrices
    free_device_matrix(d_H_T);
    free_device_matrix(d_eye_K);
    free_device_matrix(d_H_T_H);
    free_device_matrix(d_eye_K_N0);
    
    // Step 7: Initialize x = 0
    Complex_matrix_cuda d_x;
    d_x.rows = K;
    d_x.cols = 1;
    CUDA_CHECK(cudaMalloc((void**)&d_x.d_data, K * sizeof(cuDoubleComplex)));
    CUDA_CHECK(cudaMemset(d_x.d_data, 0, K * sizeof(cuDoubleComplex)));
    
    // Step 8: Compute A*x
    Complex_matrix_cuda d_A_x = device_mat_mult(handle, d_A, d_x);
    
    // Step 9: Compute r = b - A*x
    Complex_matrix_cuda d_r = device_mat_sub(d_b, d_A_x);
    free_device_matrix(d_A_x);
    
    // Step 10: Initialize p = r
    Complex_matrix_cuda d_p;
    d_p.rows = K;
    d_p.cols = 1;
    CUDA_CHECK(cudaMalloc((void**)&d_p.d_data, K * sizeof(cuDoubleComplex)));
    device_copy(d_p, d_r);
    
    // Step 11: Compute rsold = r^T * r
    cuDoubleComplex d_rsold = device_vec_dot(handle, d_r, d_r);
    
    // ========================================================================
    // Conjugate Gradient Iterations
    // ========================================================================
    for (int it = 0; it < max_iter; it++) {
        // Compute Ap = A * p
        Complex_matrix_cuda d_Ap = device_mat_mult(handle, d_A, d_p);
        
        // Compute p_T_Ap = p^T * Ap
        cuDoubleComplex d_p_T_Ap = device_vec_dot(handle, d_p, d_Ap);
        
        // Compute alpha = rsold / p_T_Ap
        cuDoubleComplex alpha = cuCdiv(d_rsold, d_p_T_Ap);
        
        // Compute x_new = x + alpha * p
        Complex_matrix_cuda d_alpha_p = device_scalar_mult(d_p, alpha);
        Complex_matrix_cuda d_x_new = device_mat_add(d_x, d_alpha_p);
        free_device_matrix(d_x);
        free_device_matrix(d_alpha_p);
        d_x = d_x_new;
        
        // Compute r_new = r - alpha * Ap
        Complex_matrix_cuda d_alpha_Ap = device_scalar_mult(d_Ap, alpha);
        Complex_matrix_cuda d_r_new = device_mat_sub(d_r, d_alpha_Ap);
        free_device_matrix(d_r);
        free_device_matrix(d_alpha_Ap);
        free_device_matrix(d_Ap);
        d_r = d_r_new;
        
        // Compute rsnew = r^T * r
        cuDoubleComplex d_rsnew = device_vec_dot(handle, d_r, d_r);
        
        // Check convergence
        double norm_rsnew = sqrt(cuCreal(d_rsnew) * cuCreal(d_rsnew) + 
                                 cuCimag(d_rsnew) * cuCimag(d_rsnew));
        if (norm_rsnew < tol) {
            printf("CG converged at iteration %d\n", it);
            break;
        }
        
        // Compute beta = rsnew / rsold
        cuDoubleComplex beta = cuCdiv(d_rsnew, d_rsold);
        
        // Compute p_new = r + beta * p
        Complex_matrix_cuda d_beta_p = device_scalar_mult(d_p, beta);
        Complex_matrix_cuda d_p_new = device_mat_add(d_r, d_beta_p);
        free_device_matrix(d_p);
        free_device_matrix(d_beta_p);
        d_p = d_p_new;
        
        d_rsold = d_rsnew;
    }
    
    // Clean up device matrices
    free_device_matrix(d_A);
    free_device_matrix(d_b);
    free_device_matrix(d_r);
    free_device_matrix(d_p);
    free_device_matrix(d_H);
    free_device_matrix(d_y);
    
    // Transfer result back to host
    Complex_matrix_cuda result_device = d_x;
    Complex_matrix result_host = device_to_host(result_device);
    free_device_matrix(result_device);
    
    // Destroy cuBLAS handle
    CUBLAS_CHECK(cublasDestroy(handle));
    
    // Create return value in CUDA format (for compatibility)
    Complex_matrix_cuda result_cuda;
    result_cuda.rows = result_host.rows;
    result_cuda.cols = result_host.cols;
    
    return result_cuda;
}
