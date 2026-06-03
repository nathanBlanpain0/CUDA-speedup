cmake_minimum_required(VERSION 3.10)
project(MIMO_CUDA_Detection CUDA C)

# Set C and CUDA standards
set(CMAKE_C_STANDARD 99)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA Toolkit
find_package(CUDA REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CUDA_INCLUDE_DIRS})

# Source files for CPU version
set(CPU_SOURCES
    complex_mat.c
    mat_input_read.c
    mimo.c
)

# Source files for GPU version
set(GPU_SOURCES
    complex_mat.c
    mat_input_read.c
    mimo.c
    mimo_cuda.cu
)

# ============================================================================
# CPU Version
# ============================================================================
add_executable(mimo_cpu main.c ${CPU_SOURCES})
target_link_libraries(mimo_cpu m)

# ============================================================================
# GPU Version
# ============================================================================
add_executable(mimo_gpu main_cuda.cu ${GPU_SOURCES})

# Set CUDA architecture (adjust based on your GPU)
# Common architectures:
# sm_35: Kepler (GTX 750, GTX 760, etc.)
# sm_50: Maxwell (GTX 750 Ti, GTX 960, etc.)
# sm_61: Pascal (GTX 1050, GTX 1060, etc.)
# sm_70: Volta (RTX 2070, RTX 2080, etc.)
# sm_75: Turing (RTX 2080 Ti, RTX 3090, etc.)
# sm_80: Ampere (RTX 3090, A100, etc.)
# sm_86: GA106 (RTX 3060, etc.)

set_target_properties(mimo_gpu PROPERTIES
    CUDA_ARCHITECTURES "70;75;80;86"
    CUDA_SEPARABLE_COMPILATION ON
)

# Link CUDA libraries
target_link_libraries(mimo_gpu PRIVATE
    ${CUDA_LIBRARIES}
    ${CUDA_cublas_LIBRARY}
    m
)

# Add include directory for cuBLAS
target_include_directories(mimo_gpu PRIVATE ${CUDA_INCLUDE_DIRS})

# ============================================================================
# Compiler Optimizations
# ============================================================================

# For CPU version
target_compile_options(mimo_cpu PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Debug>:-g>
)

# For GPU version
target_compile_options(mimo_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:$<$<CONFIG:Release>:-O3>>
    $<$<COMPILE_LANGUAGE:CUDA>:$<$<CONFIG:Debug>:-g>>
)

# ============================================================================
# Installation
# ============================================================================

install(TARGETS mimo_cpu mimo_gpu DESTINATION bin)
install(FILES
    mimo.h
    mimo_cuda.h
    complex_mat.h
    mat_input_read.h
    DESTINATION include
)

# ============================================================================
# Testing / Utility Targets
# ============================================================================

# Run CPU version
add_custom_target(run_cpu
    COMMAND ./mimo_cpu
    DEPENDS mimo_cpu
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running CPU version..."
)

# Run GPU version
add_custom_target(run_gpu
    COMMAND ./mimo_gpu
    DEPENDS mimo_gpu
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running GPU version..."
)

# Print CUDA information
message(STATUS "CUDA Toolkit found at: ${CUDA_TOOLKIT_ROOT_DIR}")
message(STATUS "CUDA Libraries: ${CUDA_LIBRARIES}")
message(STATUS "cuBLAS Library: ${CUDA_cublas_LIBRARY}")
message(STATUS "CUDA Version: ${CUDA_VERSION}")
