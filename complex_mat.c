#include "complex_mat.h"
#include <math.h>


Complex_matrix eye(int size) {
    Complex_matrix eye = (Complex_matrix) {.rows = size, .cols = size, .data = malloc(size * size * sizeof(_Complex double))};
    if (eye.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return eye;
    }

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            eye.data[i * size + j] = (i == j) ? 1.0 + 0.0 * I : 0.0 + 0.0 * I;
        }
    }

    return eye;
}

Complex_matrix mat_mult(Complex_matrix A, Complex_matrix B) {
    int m = A.rows;
    int n = A.cols;
    int p = B.cols;

    Complex_matrix C = (Complex_matrix) {.rows = m, .cols = p, .data = malloc(m *p * sizeof(_Complex double))};
    if (C.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return C;
    }

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < p; j++) {
            C.data[i * p + j] = 0.0 + 0.0 * I;
            for (int k = 0; k < n; k++) {
                // printf("Multiplying A(%d, %d) = %.2f + %.2fi with B(%d, %d) = %.2f + %.2fi\n", i, k, creal(A.data[i * n + k]), cimag(A.data[i * n + k]), k, j, creal(B.data[k * p + j]), cimag(B.data[k * p + j]));
                C.data[i * p + j] += A.data[i * n + k] * B.data[k * p + j];
            }
        }
    }

    return C;
}

Complex_matrix scalar_mult(Complex_matrix A, _Complex double scalar) {
    Complex_matrix result = (Complex_matrix) {.rows = A.rows, .cols = A.cols, .data = malloc(A.rows * A.cols * sizeof(_Complex double))};
    if (result.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return result;
    }

    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            result.data[i * A.cols + j] = scalar * A.data[i * A.cols + j];
        }
    }

    return result;
}

Complex_matrix transpose(Complex_matrix matrix) {
    Complex_matrix transposed = (Complex_matrix) {.rows = matrix.cols, .cols = matrix.rows, .data = malloc(matrix.cols * matrix.rows * sizeof(_Complex double))};
    if (transposed.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return transposed;
    }

    for (int i = 0; i < matrix.rows; i++) {
        for (int j = 0; j < matrix.cols; j++) {
            transposed.data[j * matrix.rows + i] = matrix.data[i * matrix.cols + j];
        }
    }

    return transposed;
}

Complex_matrix mat_add (Complex_matrix A, Complex_matrix B) {
    int m = A.rows;
    int n = A.cols;

    Complex_matrix C = (Complex_matrix) {.rows = m, .cols = n, .data = malloc(m * n * sizeof(_Complex double))};
    if (C.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return C;
    }

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            C.data[i * n + j] = A.data[i * n + j] + B.data[i * n + j];
        }
    }

    return C;
}
Complex_matrix mat_sub (Complex_matrix A, Complex_matrix B) {
    int m = A.rows;
    int n = A.cols;

    Complex_matrix C = (Complex_matrix) {.rows = m, .cols = n, .data = malloc(m * n * sizeof(_Complex double))};
    if (C.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return C;
    }

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            C.data[i * n + j] = A.data[i * n + j] - B.data[i * n + j];
        }
    }

    return C;
}

Complex_matrix mat_div (Complex_matrix A, Complex_matrix B) {
    int m = A.rows;
    int n = A.cols;

    Complex_matrix C = (Complex_matrix) {.rows = m, .cols = n, .data = malloc(m * n * sizeof(_Complex double))};
    if (C.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return C;
    }

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (B.data[i * n + j] != 0.0 + 0.0 * I) {
                C.data[i * n + j] = A.data[i * n + j] / B.data[i * n + j];
            } else {
                fprintf(stderr, "Division by zero at element (%d, %d)\n", i, j);
                C.data[i * n + j] = 0.0 + 0.0 * I; // or handle as needed
            }
        }
    }

    return C;
}

Complex_matrix mat_sqrt(Complex_matrix A) {
    int m = A.rows;
    int n = A.cols;

    Complex_matrix C = (Complex_matrix) {.rows = m, .cols = n, .data = malloc(m * n * sizeof(_Complex double))};
    if (C.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return C;
    }

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            C.data[i * n + j] = csqrt(A.data[i * n + j]);
        }
    }

    return C;
}

Complex_matrix mat_copy(Complex_matrix A) {
    Complex_matrix copy = (Complex_matrix) {.rows = A.rows, .cols = A.cols, .data = malloc(A.rows * A.cols * sizeof(_Complex double))};
    if (copy.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return copy;
    }

    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            copy.data[i * A.cols + j] = A.data[i * A.cols + j];
        }
    }

    return copy;
}

Complex_matrix generate_rdm_matrix(int rows, int cols) {
    Complex_matrix matrix = (Complex_matrix) {.rows = rows, .cols = cols, .data = malloc(rows * cols * sizeof(_Complex double))};
    if (matrix.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return matrix;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double real_part = sqrt(0.5)*RANDN;
            double imag_part = sqrt(0.5)*RANDN;
            matrix.data[i * cols + j] = real_part + imag_part * I;
        }
    }

    return matrix;
}

void mat_free(Complex_matrix A){
    free(A.data);
}

void print_matrix(Complex_matrix A) {
    printf("\n");
    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < A.cols; j++) {
            printf("%.2f + %.2fi ", creal(A.data[i * A.cols + j]), cimag(A.data[i * A.cols + j]));
        }
        printf("\n");
    }
}

