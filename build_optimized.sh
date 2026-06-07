#!/bin/bash
# Build script for optimized CUDA MMSE implementation

echo "=========================================="
echo "Building CUDA MMSE with Pipeline Optimization"
echo "=========================================="
echo ""

# Check for CUDA
if ! command -v nvcc &> /dev/null; then
    echo "ERROR: CUDA compiler (nvcc) not found!"
    echo "Please install CUDA Toolkit and add it to PATH"
    exit 1
fi

# Show CUDA version
echo "CUDA compiler found:"
nvcc --version | head -3
echo ""

# Build options
BUILD_DIR="build"
ARCH="sm_70"  # Change to sm_35 for older GPUs, sm_80 for A100

# Optional flags
ENABLE_GRAPHS=1  # Set to 0 to disable CUDA Graphs support

# Create build directory
mkdir -p $BUILD_DIR

# Compilation flags
NVCC_FLAGS="-arch=$ARCH -O3 -std=c++11"
CUBLAS_FLAGS="-lcublas -lcudart"

echo "Build Configuration:"
echo "  Architecture: $ARCH"
echo "  Optimization: -O3"
echo "  Build directory: $BUILD_DIR"
echo ""

# Build standard version (V1: Streams + Kernel Fusion)
echo "Building main program (V1: Streams + Kernel Fusion)..."
nvcc $NVCC_FLAGS -o $BUILD_DIR/mimo_gpu \
    mimo_cuda.cu complex_mat.c mat_input_read.c \
    $CUBLAS_FLAGS
if [ $? -eq 0 ]; then
    echo "✓ Built: $BUILD_DIR/mimo_gpu"
else
    echo "✗ Build failed for mimo_gpu"
    exit 1
fi

# Build optimized benchmark program
echo ""
echo "Building benchmark program (V1 vs V2 comparison)..."
nvcc $NVCC_FLAGS -o $BUILD_DIR/mimo_benchmark \
    main_cuda_optimized.cu mimo_cuda.cu complex_mat.c mat_input_read.c \
    $CUBLAS_FLAGS
if [ $? -eq 0 ]; then
    echo "✓ Built: $BUILD_DIR/mimo_benchmark"
else
    echo "✗ Build failed for mimo_benchmark"
    exit 1
fi

# Optional: Build with graphs support if CUDA version supports it
if [ $ENABLE_GRAPHS -eq 1 ]; then
    echo ""
    echo "Building CUDA Graphs variant (V2)..."
    # Note: The graphs support is compiled into mimo_cuda_with_graphs()
    # It's already included in the standard build
    echo "✓ CUDA Graphs support included in mimo_gpu and mimo_benchmark"
fi

echo ""
echo "=========================================="
echo "Build completed successfully!"
echo "=========================================="
echo ""
echo "Available executables:"
echo "  - $BUILD_DIR/mimo_gpu           : Main program (V1 optimized)"
echo "  - $BUILD_DIR/mimo_benchmark     : Benchmark (V1 vs V2)"
echo ""
echo "Usage:"
echo "  ./$BUILD_DIR/mimo_gpu           # Run main program"
echo "  ./$BUILD_DIR/mimo_benchmark     # Run benchmark comparison"
echo ""
echo "For CPU version (comparison), compile with make -f Makefile:"
echo "  make mimo_cpu"
echo ""
