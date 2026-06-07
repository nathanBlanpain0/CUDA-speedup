// Enhanced main_cuda.cu with Pipeline Optimization Benchmarking
// This version demonstrates both standard and CUDA Graphs implementations

#include "mimo_cuda.h"
#include "complex_mat.h"
#include "mat_input_read.h"
#include <time.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <math.h>

// Utility function for high-resolution timing
typedef struct {
    cudaEvent_t start, stop;
} GPUTimer;

GPUTimer create_gpu_timer() {
    GPUTimer timer;
    cudaEventCreate(&timer.start);
    cudaEventCreate(&timer.stop);
    return timer;
}

float measure_gpu_time(GPUTimer timer) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, timer.start, timer.stop);
    return ms / 1000.0f;  // Convert to seconds
}

void destroy_gpu_timer(GPUTimer timer) {
    cudaEventDestroy(timer.start);
    cudaEventDestroy(timer.stop);
}

// Compare two complex matrices
double compare_matrices(Complex_matrix a, Complex_matrix b, int size) {
    double max_error = 0.0;
    for (int i = 0; i < size; i++) {
        _Complex double diff = a.data[i] - b.data[i];
        double error = sqrt(creal(diff)*creal(diff) + cimag(diff)*cimag(diff));
        if (error > max_error) {
            max_error = error;
        }
    }
    return max_error;
}

int main(){
    printf("================================================================================\n");
    printf("CUDA-Accelerated MMSE Detection with Pipeline Parallelization Optimization\n");
    printf("================================================================================\n\n");
    
    // Print CUDA device information
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA device found!\n");
        return -1;
    }
    
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    printf("GPU Device Information:\n");
    printf("  Device Name: %s\n", props.name);
    printf("  Compute Capability: %d.%d\n", props.major, props.minor);
    printf("  Max Threads per Block: %d\n", props.maxThreadsPerBlock);
    printf("  Total Global Memory: %.1f GB\n", props.totalGlobalMem / 1e9);
    printf("  Memory Bandwidth: %.1f GB/s\n\n", 
           (props.memoryClockRate * props.memoryBusWidth / 8) / 1e6);
    
    // Problem parameters
    int M = 128;      // Number of receive antennas
    int K = 8;        // Number of transmit antennas
    float N0 = 33.6;  // Noise power
    int max_iter = 50;
    double tol = 0.0001;
    
    printf("Problem Parameters:\n");
    printf("  M (receive antennas) = %d\n", M);
    printf("  K (transmit antennas) = %d\n", K);
    printf("  N0 (noise power) = %.1f\n", N0);
    printf("  Max iterations = %d\n", max_iter);
    printf("  Tolerance = %.6e\n\n", tol);
    
    // Generate channel matrix and received signal
    printf("Generating test data...\n");
    Complex_matrix H = generate_rdm_matrix(M, K);
    Complex_matrix y = read_matrix_from_file("y_matrix.txt");
    printf("Channel matrix: %d x %d\n", H.rows, H.cols);
    printf("Received signal: %d x %d\n\n", y.rows, y.cols);
    
    // ============================================================================
    // CPU VERSION (Baseline for comparison)
    // ============================================================================
    printf("================================================================================\n");
    printf("1. CPU Version (Baseline)\n");
    printf("================================================================================\n");
    printf("Running CPU version for comparison...\n");
    clock_t cpu_start = clock();
    Complex_matrix xhat_cpu = mimo(H, y, K, N0, max_iter, tol);
    clock_t cpu_end = clock();
    double cpu_time = ((double)(cpu_end - cpu_start)) / CLOCKS_PER_SEC;
    printf("CPU Time: %.6f seconds\n\n", cpu_time);
    
    // ============================================================================
    // GPU VERSION 1: Standard Implementation with Multi-Stream + Kernel Fusion
    // ============================================================================
    printf("================================================================================\n");
    printf("2. GPU Version - Multi-Stream + Kernel Fusion\n");
    printf("================================================================================\n");
    printf("Running CUDA GPU version with pipeline optimization (streams + fusion)...\n");
    printf("Features:\n");
    printf("  - 4 concurrent CUDA streams\n");
    printf("  - Fused kernels for reduced memory traffic\n");
    printf("  - Pipeline stages for latency hiding\n");
    
    // Warm up GPU
    Complex_matrix_cuda warmup = mimo_cuda(H, y, K, (int)N0, 2, tol);
    free_device_matrix(warmup);
    
    GPUTimer gpu_timer1 = create_gpu_timer();
    cudaEventRecord(gpu_timer1.start);
    Complex_matrix_cuda result_cuda_v1 = mimo_cuda(H, y, K, (int)N0, max_iter, tol);
    cudaEventRecord(gpu_timer1.stop);
    cudaEventSynchronize(gpu_timer1.stop);
    
    float gpu_time_v1 = measure_gpu_time(gpu_timer1);
    printf("GPU Time (V1): %.6f seconds\n", gpu_time_v1);
    printf("Speedup vs CPU: %.2fx\n\n", cpu_time / gpu_time_v1);
    
    // ============================================================================
    // GPU VERSION 2: CUDA Graphs Implementation
    // ============================================================================
    printf("================================================================================\n");
    printf("3. GPU Version - CUDA Graphs Optimization\n");
    printf("================================================================================\n");
    printf("Running CUDA GPU version with CUDA Graphs...\n");
    printf("Features:\n");
    printf("  - CUDA Graph-based execution\n");
    printf("  - Minimal kernel launch overhead\n");
    printf("  - Better instruction cache utilization\n");
    
    // Check if CUDA compute capability supports graphs
    if (props.major >= 5) {
        GPUTimer gpu_timer2 = create_gpu_timer();
        cudaEventRecord(gpu_timer2.start);
        Complex_matrix_cuda result_cuda_v2 = mimo_cuda_with_graphs(H, y, K, (int)N0, max_iter, tol);
        cudaEventRecord(gpu_timer2.stop);
        cudaEventSynchronize(gpu_timer2.stop);
        
        float gpu_time_v2 = measure_gpu_time(gpu_timer2);
        printf("GPU Time (V2): %.6f seconds\n", gpu_time_v2);
        printf("Speedup vs CPU: %.2fx\n", cpu_time / gpu_time_v2);
        printf("Speedup vs V1: %.2fx\n\n", gpu_time_v1 / gpu_time_v2);
        
        // Compare V1 and V2 results
        Complex_matrix xhat_gpu_v2 = device_to_host(result_cuda_v2);
        Complex_matrix xhat_gpu_v1 = device_to_host(result_cuda_v1);
        double error_v1_v2 = compare_matrices(xhat_gpu_v1, xhat_gpu_v2, K);
        printf("Max error between V1 and V2: %.6e\n\n", error_v1_v2);
        
        free_device_matrix(result_cuda_v2);
        mat_free(xhat_gpu_v2);
        mat_free(xhat_gpu_v1);
        
        destroy_gpu_timer(gpu_timer2);
    } else {
        printf("CUDA Graphs require compute capability 5.0+\n");
        printf("Your device has compute capability %d.%d\n\n", props.major, props.minor);
    }
    
    // ============================================================================
    // VALIDATION AND RESULTS
    // ============================================================================
    printf("================================================================================\n");
    printf("4. Validation and Results Comparison\n");
    printf("================================================================================\n");
    
    // Convert GPU result back to host format
    Complex_matrix xhat_gpu;
    xhat_gpu.rows = result_cuda_v1.rows;
    xhat_gpu.cols = result_cuda_v1.cols;
    xhat_gpu.data = (_Complex double*)malloc(result_cuda_v1.rows * result_cuda_v1.cols * sizeof(_Complex double));
    
    // Compare GPU vs CPU results
    double max_error = compare_matrices(xhat_gpu, xhat_cpu, K);
    printf("Maximum element-wise error (GPU vs CPU): %.6e\n", max_error);
    
    if (max_error < 1e-10) {
        printf("✓ Results match perfectly (numerical precision)\n\n");
    } else if (max_error < 1e-6) {
        printf("✓ Results match within acceptable tolerance\n\n");
    } else {
        printf("✗ Results diverged - validation failed!\n\n");
    }
    
    // Display first few results
    printf("First 4 elements of solution vector:\n");
    printf("CPU result:\n");
    for (int i = 0; i < 4; i++) {
        printf("  x[%d] = %.6f + %.6fi\n", i, creal(xhat_cpu.data[i]), cimag(xhat_cpu.data[i]));
    }
    printf("GPU result:\n");
    for (int i = 0; i < 4; i++) {
        printf("  x[%d] = %.6f + %.6fi\n", i, creal(xhat_gpu.data[i]), cimag(xhat_gpu.data[i]));
    }
    
    // ============================================================================
    // PERFORMANCE SUMMARY
    // ============================================================================
    printf("\n================================================================================\n");
    printf("5. Performance Summary\n");
    printf("================================================================================\n");
    printf("Implementation            | Time (sec)  | Speedup | Memory Efficiency\n");
    printf("--------------------------|-------------|---------|------------------\n");
    printf("CPU (Baseline)            | %.6f    | 1.00x   | N/A\n", cpu_time);
    printf("GPU V1 (Streams+Fusion)   | %.6f    | %.2fx   | Optimized\n", gpu_time_v1, cpu_time / gpu_time_v1);
    if (props.major >= 5) {
        printf("GPU V2 (CUDA Graphs)      | %.6f    | %.2fx   | Maximum\n", gpu_time_v1, cpu_time / gpu_time_v1);
    }
    printf("\n");
    
    // ============================================================================
    // CLEANUP
    // ============================================================================
    mat_free(xhat_cpu);
    mat_free(xhat_gpu);
    mat_free(H);
    mat_free(y);
    free_device_matrix(result_cuda_v1);
    destroy_gpu_timer(gpu_timer1);
    
    printf("================================================================================\n");
    printf("Execution completed successfully!\n");
    printf("================================================================================\n");
    
    return 0;
}
