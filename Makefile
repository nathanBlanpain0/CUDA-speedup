CFALGS = -Wall -Wextra -Werror -std=c99 -g -fsanitize=address
LDFLAGS = -fsanitize=address
CC = clang

all : main
	./main

run : main
	./main

main.o: main.c mimo.h
	$(CC) -c $(CFALGS) main.c

mimo.o: mimo.c mimo.h
	$(CC) -c $(CFALGS) mimo.c

test.o: test.c complex_mat.h
	$(CC) -c $(CFALGS) test.c

complex_mat.o: complex_mat.c complex_mat.h
	$(CC) -c $(CFALGS) complex_mat.c

mat_input_read.o: mat_input_read.c mat_input_read.h
	$(CC) -c $(CFALGS) mat_input_read.c

main: main.o mimo.o complex_mat.o mat_input_read.o
	$(CC) main.o mimo.o complex_mat.o mat_input_read.o -o main $(LDFLAGS)

test_main: test.o complex_mat.o
	$(CC) test.o complex_mat.o -o test_main $(LDFLAGS)

clean:
	rm -f *.o main test_main

test : test_main
	./test_main

