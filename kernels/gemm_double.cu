// Column-major double-precision GEMM for devices with native fp64.
extern "C" __global__ void dgemm(
    int transA, int transB, int M, int N, int K,
    double alpha, const double *A, int lda, const double *B, int ldb,
    double beta, double *C, int ldc)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    double acc = 0.0;
    for (int k = 0; k < K; k++) {
        double a = transA ? A[(size_t)row * lda + k] : A[(size_t)k * lda + row];
        double b = transB ? B[(size_t)k * ldb + col] : B[(size_t)col * ldb + k];
        acc += a * b;
    }
    size_t idx = (size_t)col * ldc + row;
    C[idx] = alpha * acc + (beta == 0.0 ? 0.0 : beta * C[idx]);
}
