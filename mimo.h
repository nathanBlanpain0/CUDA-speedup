#include "complex_mat.h"

#ifndef MIMO_H
#define MIMO_H

Complex_matrix mimo(Complex_matrix H, Complex_matrix y, int K, int N0, int max_iter, double tol);

#endif // MIMO_H
