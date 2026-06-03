#include "mat_input_read.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_complex_line(const char* line, double* real_part, double* imag_part) {
    if (line == NULL || real_part == NULL || imag_part == NULL) {
        return 0;
    }

    char buf[256];
    size_t len = strcspn(line, "\n\r");
    if (len >= sizeof(buf)) {
        return 0;
    }
    memcpy(buf, line, len);
    buf[len] = '\0';

    while (len > 0 && isspace((unsigned char)buf[len - 1])) {
        buf[--len] = '\0';
    }

    size_t start = 0;
    while (buf[start] != '\0' && isspace((unsigned char)buf[start])) {
        start++;
    }
    if (start > 0) {
        memmove(buf, buf + start, len - start + 1);
        len -= start;
    }

    if (len == 0 || (buf[len - 1] != 'i' && buf[len - 1] != 'I')) {
        return 0;
    }
    buf[--len] = '\0';

    int split = -1;
    for (int i = (int)len - 1; i > 0; --i) {
        if ((buf[i] == '+' || buf[i] == '-') && buf[i - 1] != 'e' && buf[i - 1] != 'E') {
            split = i;
            break;
        }
    }
    if (split <= 0) {
        return 0;
    }

    char real_str[256];
    char imag_str[256];
    memcpy(real_str, buf, split);
    real_str[split] = '\0';
    strcpy(imag_str, buf + split);

    if (sscanf(real_str, " %lf", real_part) != 1) {
        return 0;
    }
    if (sscanf(imag_str, " %lf", imag_part) != 1) {
        return 0;
    }

    return 1;
}

static int count_complex_lines(FILE* file) {
    char line[256];
    int count = 0;
    while (fgets(line, sizeof(line), file) != NULL) {
        double real_part, imag_part;
        if (parse_complex_line(line, &real_part, &imag_part)) {
            count++;
        } else {
            char* p = line;
            while (*p != '\0') {
                if (!isspace((unsigned char)*p)) {
                    return -1;
                }
                p++;
            }
        }
    }
    return count;
}

Complex_matrix read_matrix_from_file(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) {
        fprintf(stderr, "Could not open file: %s\n", filename);
        return (Complex_matrix){0, 0, NULL};
    }

    int rows, cols;
    char first_line[256];
    if (fgets(first_line, sizeof(first_line), file) == NULL) {
        fprintf(stderr, "Empty file: %s\n", filename);
        fclose(file);
        return (Complex_matrix){0, 0, NULL};
    }

    if (sscanf(first_line, "%d %d", &rows, &cols) != 2) {
        rewind(file);
        rows = count_complex_lines(file);
        if (rows <= 0) {
            fprintf(stderr, "Invalid complex matrix data in file: %s\n", filename);
            fclose(file);
            return (Complex_matrix){0, 0, NULL};
        }
        cols = 1;
        rewind(file);
    }

    if (rows <= 0 || cols <= 0) {
        fprintf(stderr, "Invalid matrix dimensions in file: %s\n", filename);
        fclose(file);
        return (Complex_matrix){0, 0, NULL};
    }

    _Complex double* data = malloc(rows * cols * sizeof(_Complex double));
    if (data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        fclose(file);
        return (Complex_matrix){0, 0, NULL};
    }

    for (int i = 0; i < rows * cols; i++) {
        double real_part, imag_part;
        if (fscanf(file, " %lf %lfi", &real_part, &imag_part) != 2) {
            fprintf(stderr, "Invalid matrix data in file: %s\n", filename);
            free(data);
            fclose(file);
            return (Complex_matrix){0, 0, NULL};
        }
        data[i] = real_part + imag_part * I;
    }

    fclose(file);
    return (Complex_matrix){rows, cols, data};
}
