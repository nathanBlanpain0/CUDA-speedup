#include <complex.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef COMPLEX_MAT_H
#define COMPLEX_MAT_H

#define RAND ((double) rand())/((double) RAND_MAX)

#define TWOPI 2.0*3.141592653589793238462643383279502884197169399375

#define RANDN sqrt(-2.0*log(RAND))*cos(TWOPI*RAND)

struct Complex_matrix {
    int rows;
    int cols;
    _Complex double* data;
} typedef Complex_matrix;

Complex_matrix eye(int size);

Complex_matrix transpose(Complex_matrix matrix);

Complex_matrix mat_mult(Complex_matrix A, Complex_matrix B);

Complex_matrix scalar_mult(Complex_matrix A, _Complex double scalar);

Complex_matrix mat_sub(Complex_matrix A, Complex_matrix B);

Complex_matrix mat_add(Complex_matrix A, Complex_matrix B);

Complex_matrix mat_div(Complex_matrix A, Complex_matrix B);

Complex_matrix mat_copy(Complex_matrix A);

Complex_matrix generate_rdm_matrix(int rows, int cols);

Complex_matrix mat_sqrt(Complex_matrix A);

void mat_free(Complex_matrix A);

void print_matrix(Complex_matrix A);

#endif // COMPLEX_MAT_H