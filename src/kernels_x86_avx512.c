/* x86-64 AVX-512 (F, DQ, BW, VL, VNNI) kernels: only those that are measurably faster than the AVX2 ones, from the same
 * templates. tstt_kernels_avx512 (kernels.c) takes everything else from the AVX2 table. Nothing here may use the VEX-encoded
 * AVX-VNNI instructions: some CPUs with AVX512-VNNI lack them. */
#include "internal.h"

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && !defined(TSTT_SCALAR)
#include "simd.h"
#define XI_DPBUSD "vpdpbusd"
#include "kernels_x86.inc"

void tstt_gemm_q8u_avx512(const mat_t *W, const float *bias, const uint8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    if (M >= 12 && n1 - n0 > Q8U_NB) {
        for (int p = n0; p < n1; p += Q8U_NB) tstt_gemm_q8u_avx512(W, bias, X, xs, M, Y, p, p + Q8U_NB < n1 ? p + Q8U_NB : n1);
        return;
    }
    int m = 0;
    for (; m + 6 <= M; m += 6) Q8U_ROWS(6, 4); /* 24 accumulators + 6 rows of X + 1 of W: 31 of 32 registers */
    for (; m + 2 <= M; m += 2) Q8U_ROWS(2, 8);
    if (m < M) Q8U_ROWS(1, 8);
}

#ifndef TSTT_NO_F32
extern const tstt_kernels tstt_kernels_avx2;
void tstt_gemm_f32_avx512(const mat_t *W, const float *bias, const float *X, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K, n2 = n0 + (n1 - n0) / 16 * 16, m2 = M / 6 * 6;
    for (int m = 0; m < m2; m += 6)
        for (int n = n0; n < n2; n += 16)
            tile_f32x(X + (size_t)m * K, K, W->f + (size_t)n * K, bias ? bias + n : NULL, Y + (size_t)m * N + n, N, 6, 1);
    /* leftover rows and columns: no faster on 512 bits */
    if (m2 < M) tstt_kernels_avx2.gemm_f32(W, bias, X + (size_t)m2 * K, M - m2, Y + (size_t)m2 * N, n0, n1);
    if (n2 < n1) tstt_kernels_avx2.gemm_f32(W, bias, X, m2, Y, n2, n1);
}
#endif

#ifdef TSTT_WHISPER
#include "kernels_panel.inc"
void tstt_gelu_avx512(float *x, int n) { gelu(x, n); }
void tstt_gemm_packed_avx512(const float *P, int K, int N, const float *X, int ldx, int M, float *Y, int ldy) { gemm_packed(P, K, N, X, ldx, M, Y, ldy); }
void tstt_gemm_ipack_avx512(const tstt_ipack_t *P, int K, int N, const float *x, float *y) { gemm_ipack(P, K, N, x, y); }
#endif
#else
typedef int tstt_x86_avx512_unused;
#endif
