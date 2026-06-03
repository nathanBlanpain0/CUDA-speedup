#include <stdio.h>
#include <stdlib.h>
#include "complex_mat.h"

int main(){
    int m = 2, n = 3, p = 2;
    _Complex double A[6] = {1.0 + 1.0 * I, 2.0 + 2.0 * I, 3.0 + 3.0 * I,
                             4.0 + 4.0 * I, 5.0 + 5.0 * I, 6.0 + 6.0 * I};
    _Complex double B[6] = {7.0 + 7.0 * I, 8.0 + 8.0 * I,
                             9.0 + 9.0 * I, 10.0 + 10.0 * I,
                             11.0 + 11.0 * I, 12.0 + 12.0 * I};

    Complex_matrix A_mat = (Complex_matrix) {.rows = m, .cols = n, .data = A};
    Complex_matrix B_mat = (Complex_matrix) {.rows = n, .cols = p, .data = B};
    Complex_matrix C = mat_mult(A_mat, B_mat);
    
    if (C.data == NULL) {
        return EXIT_FAILURE;
    }

    printf("Result of A x B:\n");
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < p; j++) {
            printf("%.2f + %.2fi ", creal(C.data[i * p + j]), cimag(C.data[i * p + j]));
        }
        printf("\n");
    }

    free(C.data);
    return EXIT_SUCCESS;
}