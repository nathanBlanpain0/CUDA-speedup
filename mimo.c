#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "complex_mat.h"

#include "mimo.h"

Complex_matrix mimo(Complex_matrix H, Complex_matrix y, int K, int N0, int max_iter, double tol) {

    Complex_matrix H_T = transpose(H);
    Complex_matrix eye_K = eye(K);
    Complex_matrix H_T_H = mat_mult(H_T, H);
    Complex_matrix eye_K_N0 = scalar_mult(eye_K, N0);
    Complex_matrix A = mat_add(H_T_H , eye_K_N0);
    Complex_matrix b = mat_mult(H_T, y);

    mat_free(H_T);
    mat_free(eye_K);
    mat_free(H_T_H);
    mat_free(eye_K_N0);

    Complex_matrix x = (Complex_matrix) {.rows = K, .cols = 1, .data = malloc(K * sizeof(_Complex double))};
    if (x.data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        return x;
    }

    for (int i = 0; i < K; i++) {
        x.data[i] = 0.0 + 0.0 * I;
    }

    Complex_matrix A_x = mat_mult(A, x);
    Complex_matrix r = mat_sub(b, A_x);

    mat_free(A_x);

    Complex_matrix p = mat_copy(r);

    Complex_matrix r_T = transpose(r);
    Complex_matrix rsold = mat_mult(r_T, r);

    mat_free(r_T);

    for (int it = 0; it < max_iter; it++) {
        Complex_matrix Ap = mat_mult(A, p);
        Complex_matrix p_T = transpose(p);
        Complex_matrix p_T_Ap = mat_mult(p_T, Ap);
        Complex_matrix alpha_mat = mat_div(rsold, p_T_Ap);
        float alpha = alpha_mat.data[0];
        mat_free(p_T);
        mat_free(p_T_Ap);
        mat_free(alpha_mat);

        Complex_matrix alpha_p = scalar_mult(p, alpha);
        Complex_matrix x_new = mat_add(x, alpha_p);
        mat_free(x);
        mat_free(alpha_p);
        x = x_new;
        Complex_matrix Ap_alpha = scalar_mult(Ap, alpha);
        Complex_matrix r_new = mat_sub(r, Ap_alpha);
        mat_free(r);
        mat_free(Ap_alpha);
        r = r_new;
        Complex_matrix r_T = transpose(r);
        Complex_matrix rsnew = mat_mult(r_T, r);
        mat_free(r_T);
        
        if (sqrt(rsnew.data[0]) < tol) {
            break;
        }

        Complex_matrix new_old = mat_div(rsnew, rsold);
        Complex_matrix p_new_old = mat_mult(p, new_old);
        Complex_matrix p_new = mat_add(r, p_new_old);
        mat_free(p);
        mat_free(new_old);
        mat_free(p_new_old);
        p = p_new;

        mat_free(rsold);
        rsold = mat_copy(rsnew);

        mat_free(Ap);
        mat_free(rsnew);
    
    }

    mat_free(A);
    mat_free(b);
    mat_free(r);
    mat_free(p);
    mat_free(rsold);
    return x;
}