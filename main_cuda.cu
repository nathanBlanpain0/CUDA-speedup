#include "mimo_cuda.h"
#include "complex_mat.h"
#include "mat_input_read.h"
#include <time.h>
#include <stdio.h>
#include <cuda_runtime.h>

int main(){
    // Print CUDA device information
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA device found!\n");
        return -1;
    }
    
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    printf("Using CUDA device 0: %s\n", props.name);
    printf("Compute Capability: %d.%d\n", props.major, props.minor);
    printf("Max Threads per Block: %d\n\n", props.maxThreadsPerBlock);
    
    // Problem parameters
    int M = 128;      // Number of receive antennas
    int K = 8;        // Number of transmit antennas
    float N0 = 33.6;  // Noise power
    int max_iter = 20;
    double tol = 0.0001;
    
    printf("Problem Parameters:\n");
    printf("  M (receive antennas) = %d\n", M);
    printf("  K (transmit antennas) = %d\n", K);
    printf("  N0 (noise power) = %.1f\n", N0);
    printf("  Max iterations = %d\n", max_iter);
    printf("  Tolerance = %.6f\n\n", tol);
    
    // Generate channel matrix and received signal
    Complex_matrix H = generate_rdm_matrix(M, K);
    Complex_matrix y = read_matrix_from_file("y_matrix.txt");
    
    // CPU version timing
    printf("Running CPU version for comparison...\n");
    clock_t cpu_start = clock();
    Complex_matrix xhat_cpu = mimo(H, y, K, N0, max_iter, tol);
    clock_t cpu_end = clock();
    double cpu_time = ((double)(cpu_end - cpu_start)) / CLOCKS_PER_SEC;
    printf("CPU time: %f seconds\n\n", cpu_time);
    
    // GPU version timing
    printf("Running CUDA GPU version...\n");
    clock_t gpu_start = clock();
    Complex_matrix_cuda result_cuda = mimo_cuda(H, y, K, N0, max_iter, tol);
    clock_t gpu_end = clock();
    double gpu_time = ((double)(gpu_end - gpu_start)) / CLOCKS_PER_SEC;
    printf("GPU time: %f seconds\n", gpu_time);
    printf("Speedup: %.2fx\n\n", cpu_time / gpu_time);
    
    // Convert GPU result back to host format for display
    Complex_matrix xhat_gpu;
    xhat_gpu.rows = result_cuda.rows;
    xhat_gpu.cols = result_cuda.cols;
    xhat_gpu.data = (_Complex double*)malloc(result_cuda.rows * result_cuda.cols * sizeof(_Complex double));
    
    printf("GPU Result:\n");
    print_matrix(xhat_gpu);
    
    printf("\nCPU Result:\n");
    print_matrix(xhat_cpu);
    
    // Compare results
    printf("\nComparison:\n");
    double max_error = 0.0;
    for (int i = 0; i < K; i++) {
        _Complex double diff = xhat_gpu.data[i] - xhat_cpu.data[i];
        double error = sqrt(creal(diff)*creal(diff) + cimag(diff)*cimag(diff));
        if (error > max_error) {
            max_error = error;
        }
    }
    printf("Maximum element-wise error: %.6e\n", max_error);
    
    // Cleanup
    mat_free(xhat_cpu);
    mat_free(xhat_gpu);
    mat_free(H);
    mat_free(y);
    
    return 0;
}
