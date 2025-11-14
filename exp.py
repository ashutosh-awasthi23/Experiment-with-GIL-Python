import threading
import time
import numpy as np





def compute_sum_chunk(start, end, results, index):

    total = 0
    for i in range(start, end):
        total += i * i
    results[index] = total


def run_compute_sum(n_threads):

    N = 100_000_000                     # Total amount of work
    chunk = N // n_threads              # Work per thread
    threads = []
    results = [0] * n_threads           # Shared array for thread results

    start_time = time.time()

    for i in range(n_threads):

        start_i = i * chunk
        end_i = (i + 1) * chunk if i < n_threads - 1 else N

        t = threading.Thread(
            target=compute_sum_chunk,
            args=(start_i, end_i, results, i)
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    total = sum(results)
    end_time = time.time()

    print(f"[compute_sum] Threads: {n_threads} | Time: {end_time - start_time:.3f} sec")



def matmul_chunk(A, B, start_row, end_row, results, index):

    C_part = A[start_row:end_row] @ B
    results[index] = np.sum(C_part)


def run_compute_matmul(size, n_threads):

    A = np.random.rand(size, size)
    B = np.random.rand(size, size)

    chunk = size // n_threads
    threads = []
    results = [0] * n_threads

    start_time = time.time()

    for i in range(n_threads):
        start_r = i * chunk
        end_r = (i + 1) * chunk if i < n_threads - 1 else size

        t = threading.Thread(
            target=matmul_chunk,
            args=(A, B, start_r, end_r, results, i)
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    total = sum(results)
    end_time = time.time()

    print(f"[matmul]      Threads: {n_threads} | Time: {end_time - start_time:.3f} sec")



def fib(n):
    
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)


def fib_worker(n, results, index):

    results[index] = fib(n)


def run_compute_fib(n, n_threads):

    threads = []
    results = [0] * n_threads

    start_time = time.time()

    for i in range(n_threads):
        t = threading.Thread(
            target=fib_worker,
            args=(n, results, i)
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    end_time = time.time()

    print(f"[fibonacci]   Threads: {n_threads} | Time: {end_time - start_time:.3f} sec")




if __name__ == "__main__":
    print("\n=== SUM OF SQUARES ===")
    for threads in range(1,32):
        run_compute_sum(threads)

    print("\n=== MATRIX MULTIPLICATION ===")
    for threads in range(1,32):
        run_compute_matmul(size=200, n_threads=threads)

    print("\n=== FIBONACCI ===")
    for threads in range(1,32):
        run_compute_fib(n=32, n_threads=threads)
