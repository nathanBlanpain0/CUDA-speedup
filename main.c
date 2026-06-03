
#include "mimo.h"
#include "complex_mat.h"
#include "mat_input_read.h"
#include <time.h>

int main(){

    int M = 128;
    int K = 8;
    float N0 = 33.6;
    Complex_matrix H = generate_rdm_matrix(M, K);
    Complex_matrix y = read_matrix_from_file("y_matrix.txt");

    int max_iter = 20;      
    double tol= 0.0001;

    clock_t start = clock();
    Complex_matrix xhat = mimo(H, y, K, N0, max_iter, tol);
    clock_t end = clock();

    double cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("MIMO detection completed in %f seconds.\n", cpu_time_used);

    print_matrix(xhat);

    mat_free(xhat);
    mat_free(H);
    mat_free(y);
}