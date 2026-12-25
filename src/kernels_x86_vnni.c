/* x86-64 AVX-VNNI int8 GEMM on unsigned activations (gemm_q8u; built with -mavx2 -mfma -mavxvnni). tstt_kernels_vnni
 * (kernels.c) takes everything else from the AVX2 table. */
#include "internal.h"

#if defined(__AVXVNNI__) && !defined(TSTT_SCALAR)
#include "simd.h"
#define XI_DPBUSD "%{vex%} vpdpbusd"
#include "kernels_x86.inc"

void tstt_gemm_q8u_vnni(const mat_t *W, const float *bias, const uint8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    if (M >= 6 && n1 - n0 > Q8U_NB) {
        for (int p = n0; p < n1; p += Q8U_NB) tstt_gemm_q8u_vnni(W, bias, X, xs, M, Y, p, p + Q8U_NB < n1 ? p + Q8U_NB : n1);
        return;
    }
    int m = 0;
    for (; m + 3 <= M; m += 3) Q8U_ROWS(3, 4); /* 12 accumulators + 3 rows of X + 1 of W: all 16 registers */
    if (m + 2 <= M) { Q8U_ROWS(2, 4); m += 2; }
    if (m < M) Q8U_ROWS(1, 8);
}
#else
typedef int tstt_x86_vnni_unused;
#endif
