#ifndef MIMO_CUDA_H
#define MIMO_CUDA_H

#include "complex_mat.h"
#include <cublas_v2.h>

typedef struct {
    int rows;
    int cols;
    cuDoubleComplex* d_data;  // Device pointer
} Complex_matrix_cuda;

typedef struct {
    int rows;
    int cols;
    _Complex double* h_data;  // Host pointer
} Complex_matrix_host;

// Function prototypes
Complex_matrix_cuda mimo_cuda(Complex_matrix H, Complex_matrix y, int K, int N0, int max_iter, double tol);
Complex_matrix_cuda mimo_cuda_with_graphs(Complex_matrix H, Complex_matrix y, int K, int N0, int max_iter, double tol);

// Helper functions
Complex_matrix_cuda host_to_device(Complex_matrix h_mat);
Complex_matrix device_to_host(Complex_matrix_cuda d_mat);
void free_device_matrix(Complex_matrix_cuda d_mat);

// CUDA kernel wrapper functions
Complex_matrix_cuda device_transpose(Complex_matrix_cuda A);
Complex_matrix_cuda device_mat_mult(cublasHandle_t handle, Complex_matrix_cuda A, Complex_matrix_cuda B);
Complex_matrix_cuda device_scalar_mult(Complex_matrix_cuda A, cuDoubleComplex scalar);
Complex_matrix_cuda device_mat_add(Complex_matrix_cuda A, Complex_matrix_cuda B);
Complex_matrix_cuda device_mat_sub(Complex_matrix_cuda A, Complex_matrix_cuda B);
cuDoubleComplex device_vec_dot(cublasHandle_t handle, Complex_matrix_cuda A, Complex_matrix_cuda B);
Complex_matrix_cuda device_eye(int size);
void device_copy(Complex_matrix_cuda dest, Complex_matrix_cuda src);

// Fused operations for pipeline optimization
Complex_matrix_cuda device_scalar_mult_add(Complex_matrix_cuda A, cuDoubleComplex alpha, 
                                            Complex_matrix_cuda B, cudaStream_t stream);
Complex_matrix_cuda device_scalar_mult_sub(Complex_matrix_cuda A, cuDoubleComplex alpha, 
                                            Complex_matrix_cuda B, cudaStream_t stream);
void device_fused_cg_update(Complex_matrix_cuda x, cuDoubleComplex alpha, Complex_matrix_cuda p,
                             Complex_matrix_cuda r, Complex_matrix_cuda Ap,
                             Complex_matrix_cuda* x_new, Complex_matrix_cuda* r_new, 
                             cudaStream_t stream);

#endif // MIMO_CUDA_H
