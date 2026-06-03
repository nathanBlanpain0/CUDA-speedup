# CUDA Implementation - Detailed Code Walkthrough

## Overview of Key CUDA Patterns Used

This document provides a deep dive into the CUDA implementation patterns for the CG-based MMSE detection algorithm.

## 1. Memory Management Pattern

### Host-to-Device Transfer

```cuda
Complex_matrix_cuda host_to_device(Complex_matrix h_mat) {
    Complex_matrix_cuda d_mat;
    d_mat.rows = h_mat.rows;
    d_mat.cols = h_mat.cols;
    
    int size = h_mat.rows * h_mat.cols;
    
    // Allocate device memory (GPU memory)
    CUDA_CHECK(cudaMalloc((void**)&d_mat.d_data, size * sizeof(cuDoubleComplex)));
    
    // Copy from host (CPU) to device (GPU)
    CUDA_CHECK(cudaMemcpy(d_mat.d_data, (cuDoubleComplex*)h_mat.data, 
                          size * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
    
    return d_mat;
}
```

**Key Points:**
- `cudaMalloc()`: Allocates memory on GPU
- `cudaMemcpy()`: Synchronous transfer (blocks until complete)
- Type casting between `_Complex double` (CPU) and `cuDoubleComplex` (GPU)
- Error checking with `CUDA_CHECK()` macro

### Device-to-Host Transfer

```cuda
Complex_matrix device_to_host(Complex_matrix_cuda d_mat) {
    Complex_matrix h_mat;
    h_mat.rows = d_mat.rows;
    h_mat.cols = d_mat.cols;
    h_mat.data = (_Complex double*)malloc(d_mat.rows * d_mat.cols * sizeof(_Complex double));
    
    // Copy from device (GPU) to host (CPU)
    CUDA_CHECK(cudaMemcpy(h_mat.data, d_mat.d_data, 
                          d_mat.rows * d_mat.cols * sizeof(cuDoubleComplex), 
                          cudaMemcpyDeviceToHost));
    
    return h_mat;
}
```

**Best Practice:** Minimize data transfers - keep intermediate results on GPU

## 2. Basic CUDA Kernel Pattern

### Scalar Multiplication Kernel

```cuda
__global__ void scalar_mult_kernel(cuDoubleComplex* A, cuDoubleComplex scalar, 
                                    cuDoubleComplex* result, int size) {
    // Each thread processes one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check if this thread is within bounds
    if (idx < size) {
        // Use GPU's complex multiplication
        result[idx] = cuCmul(scalar, A[idx]);
    }
}
```

**Thread Indexing:**
```
blockIdx.x  = Current block number (0 to gridDim.x-1)
blockDim.x  = Threads per block (typically 256)
threadIdx.x = Thread index within block (0 to blockDim.x-1)

Global thread index = blockIdx.x * blockDim.x + threadIdx.x
```

**Example:**
- Block 0: threads 0-255 (indices 0-255)
- Block 1: threads 0-255 (indices 256-511)
- Block 2: threads 0-255 (indices 512-767)

### Launching the Kernel

```cuda
Complex_matrix_cuda device_scalar_mult(Complex_matrix_cuda A, cuDoubleComplex scalar) {
    Complex_matrix_cuda result;
    result.rows = A.rows;
    result.cols = A.cols;
    
    int total_elements = A.rows * A.cols;
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, total_elements * sizeof(cuDoubleComplex)));
    
    // Calculate grid and block dimensions
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Launch kernel
    scalar_mult_kernel<<<num_blocks, BLOCK_SIZE>>>(A.d_data, scalar, result.d_data, total_elements);
    
    // Wait for kernel completion and check for errors
    CUDA_CHECK(cudaGetLastError());
    
    return result;
}
```

**Grid Configuration:**
```
Total elements = N
Block size = 256
Number of blocks = ceil(N / 256)

Example: N = 1000 elements
blocks = (1000 + 255) / 256 = 4 blocks
- Block 0: elements 0-255
- Block 1: elements 256-511
- Block 2: elements 512-767
- Block 3: elements 768-999
```

## 3. 2D Array Transpose Pattern

### Transpose Kernel

```cuda
__global__ void transpose_kernel(cuDoubleComplex* src, cuDoubleComplex* dest, 
                                  int rows, int cols) {
    // Thread processes one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = rows * cols;
    
    if (idx < total_elements) {
        // Convert linear index to 2D coordinates
        int i = idx / cols;      // Row index
        int j = idx % cols;      // Column index
        
        // Swap indices: (i,j) -> (j,i)
        dest[j * rows + i] = src[i * cols + j];
    }
}
```

**Index Mapping (Row-Major Order):**
```
For a 3×2 matrix (3 rows, 2 cols):

Original (row-major):      Transposed (row-major):
[0,0] [0,1]                [0,0] [1,0] [2,0]
[1,0] [1,1]       ─────→   [0,1] [1,1] [2,1]
[2,0] [2,1]

Linear indices:
Original: idx = i*cols + j = i*2 + j
Transposed: idx = j*rows + i = j*3 + i
```

## 4. cuBLAS Integration Pattern

### Matrix Multiplication (using cuBLAS)

```cuda
Complex_matrix_cuda device_mat_mult(cublasHandle_t handle, 
                                     Complex_matrix_cuda A, 
                                     Complex_matrix_cuda B) {
    // A: m × n, B: n × p -> result: m × p
    Complex_matrix_cuda result;
    result.rows = A.rows;      // m
    result.cols = B.cols;      // p
    
    int m = A.rows;
    int n = A.cols;
    int p = B.cols;
    
    CUDA_CHECK(cudaMalloc((void**)&result.d_data, m * p * sizeof(cuDoubleComplex)));
    
    // cuBLAS scalar factors
    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);  // 1.0
    cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);   // 0.0
    
    // C = alpha*A*B + beta*C  (C is initialized above)
    // CUBLAS_OP_N = no transpose
    CUBLAS_CHECK(cublasZgemm(handle, 
                             CUBLAS_OP_N,      // op(A) = A (no transpose)
                             CUBLAS_OP_N,      // op(B) = B (no transpose)
                             m, p, n,          // dimensions
                             &alpha,           // scaling factor
                             A.d_data, m,      // matrix A with leading dimension m
                             B.d_data, n,      // matrix B with leading dimension n
                             &beta,            // scaling factor for C
                             result.d_data, m)); // result matrix with leading dim m
    
    return result;
}
```

**cuBLAS Function Naming Convention:**
```
cublasZgemm
      ↑
      └─ Z = Double precision complex (Z)
         S = Single precision (float)
         D = Double precision (double)
         C = Single precision complex
         
GEMM = General Matrix Multiply
```

### Dot Product (using cuBLAS)

```cuda
cuDoubleComplex device_vec_dot(cublasHandle_t handle, 
                                Complex_matrix_cuda A, 
                                Complex_matrix_cuda B) {
    // Compute conjugate transpose of A dotted with B: A^H * B
    int n = A.rows * A.cols;  // Total elements (treating as vectors)
    cuDoubleComplex result;
    
    // cublasZdotc computes: result = conj(A)^T * B
    CUBLAS_CHECK(cublasZdotc(handle, 
                             n,           // Number of elements
                             A.d_data, 1, // Vector A with stride 1
                             B.d_data, 1, // Vector B with stride 1
                             &result));   // Output scalar
    
    return result;
}
```

**Dot Product Variants:**
```
cublasZdotc: conjugate A then dot → A^H · B
cublasZdotu: unconjugated dot → A · B
```

## 5. Error Handling Macros

### CUDA Error Checking

```cuda
#define CUDA_CHECK(err) cuda_check((err), __FILE__, __LINE__)

static inline void cuda_check(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error at %s:%d: %s\n", 
                file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
```

**Usage:**
```cuda
CUDA_CHECK(cudaMalloc(...));      // Captures __FILE__ and __LINE__ automatically
CUDA_CHECK(cudaMemcpy(...));
CUDA_CHECK(cudaGetLastError());   // Check kernel launch errors
```

## 6. CG Algorithm on GPU - Step by Step

### Iteration Pattern

```cuda
for (int it = 0; it < max_iter; it++) {
    // Step 1: Ap = A*p (matrix-vector multiplication)
    Complex_matrix_cuda d_Ap = device_mat_mult(handle, d_A, d_p);
    
    // Step 2: p_T_Ap = p^T * Ap (dot product)
    cuDoubleComplex d_p_T_Ap = device_vec_dot(handle, d_p, d_Ap);
    
    // Step 3: alpha = rsold / p_T_Ap (complex scalar division)
    cuDoubleComplex alpha = cuCdiv(d_rsold, d_p_T_Ap);
    
    // Step 4: x_new = x + alpha*p
    Complex_matrix_cuda d_alpha_p = device_scalar_mult(d_p, alpha);
    Complex_matrix_cuda d_x_new = device_mat_add(d_x, d_alpha_p);
    
    // Step 5: Clean up old x and intermediate data
    free_device_matrix(d_x);
    free_device_matrix(d_alpha_p);
    d_x = d_x_new;
    
    // Step 6: r_new = r - alpha*Ap
    Complex_matrix_cuda d_alpha_Ap = device_scalar_mult(d_Ap, alpha);
    Complex_matrix_cuda d_r_new = device_mat_sub(d_r, d_alpha_Ap);
    
    // Step 7: Clean up old r and Ap
    free_device_matrix(d_r);
    free_device_matrix(d_alpha_Ap);
    free_device_matrix(d_Ap);
    d_r = d_r_new;
    
    // Step 8: rsnew = r^T * r (check convergence)
    cuDoubleComplex d_rsnew = device_vec_dot(handle, d_r, d_r);
    
    double norm_rsnew = sqrt(cuCreal(d_rsnew)*cuCreal(d_rsnew) + 
                             cuCimag(d_rsnew)*cuCimag(d_rsnew));
    
    if (norm_rsnew < tol) {
        printf("CG converged at iteration %d\n", it);
        break;
    }
    
    // Step 9: beta = rsnew / rsold
    cuDoubleComplex beta = cuCdiv(d_rsnew, d_rsold);
    
    // Step 10: p_new = r + beta*p
    Complex_matrix_cuda d_beta_p = device_scalar_mult(d_p, beta);
    Complex_matrix_cuda d_p_new = device_mat_add(d_r, d_beta_p);
    
    free_device_matrix(d_p);
    free_device_matrix(d_beta_p);
    d_p = d_p_new;
    
    // Update for next iteration
    d_rsold = d_rsnew;
}
```

## 7. Complex Number Operations

### GPU Complex Operations

```cuda
// Element-wise operations on GPU
cuDoubleComplex z1 = make_cuDoubleComplex(1.0, 2.0);  // 1.0 + 2.0i
cuDoubleComplex z2 = make_cuDoubleComplex(3.0, 4.0);  // 3.0 + 4.0i

// Addition
cuDoubleComplex sum = cuCadd(z1, z2);  // (1+3) + (2+4)i = 4 + 6i

// Subtraction
cuDoubleComplex diff = cuCsub(z1, z2); // (1-3) + (2-4)i = -2 - 2i

// Multiplication
cuDoubleComplex prod = cuCmul(z1, z2); // (1*3 - 2*4) + (1*4 + 2*3)i = -5 + 10i

// Division
cuDoubleComplex quot = cuCdiv(z1, z2); // (1+2i)/(3+4i) = 0.44 - 0.08i

// Conjugate
cuDoubleComplex conj = cuConj(z1);     // 1.0 - 2.0i

// Real and Imaginary parts
double real_part = cuCreal(z1);        // 1.0
double imag_part = cuCimag(z1);        // 2.0
```

## 8. Performance Optimization Tips

### Block Size Selection

```cuda
#define BLOCK_SIZE 256  // Good default for most GPUs

// For your kernel:
int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
kernel<<<num_blocks, BLOCK_SIZE>>>(...);

// GPU efficiency = (total_threads / (blocks * warp_size)) * 100%
// Warp size = 32 threads
// For BLOCK_SIZE=256: threads per block / 32 = 8 warps (perfect alignment)
```

### Memory Coalescing

```cuda
// Good: Sequential memory access (coalesced)
int idx = blockIdx.x * blockDim.x + threadIdx.x;
result[idx] = A[idx];  // All threads in a warp read consecutive memory

// Bad: Strided memory access (not coalesced)
int idx = blockIdx.x * blockDim.x + threadIdx.x;
result[idx] = A[idx * stride];  // Threads access non-consecutive memory
```

## 9. Key Differences from CPU Implementation

| Aspect | CPU | GPU |
|--------|-----|-----|
| **Data Storage** | `_Complex double*` | `cuDoubleComplex*` on device |
| **Memory Management** | `malloc`/`free` | `cudaMalloc`/`cudaFree` |
| **Matrix Multiply** | Nested loops | cuBLAS Zgemm |
| **Dot Product** | Loop accumulation | cuBLAS Zdotc |
| **Parallelism** | None | 1000s of threads |
| **Complex Ops** | C standard library | CUDA intrinsics |

## 10. Debugging Strategies

### Print from CPU Side

```cuda
// Cannot print from GPU kernels in standard CUDA
// Instead, copy results back and print on CPU

// During kernel (for small data):
cuDoubleComplex result_scalar = device_vec_dot(handle, d_A, d_B);
Complex_matrix result_host = device_to_host(result_cuda);
printf("Result: %.6f + %.6fi\n", 
       cuCreal(result_scalar), cuCimag(result_scalar));
```

### Using NVIDIA's Compute Sanitizer

```bash
# Detect memory errors
compute-sanitizer ./mimo_gpu

# Profile execution
nvprof ./mimo_gpu

# Detailed profiling
nv-nsys profile ./mimo_gpu
```

---

This walkthrough covers the main patterns used in the CUDA implementation. Understanding these patterns will help you modify and extend the code for your specific needs.
