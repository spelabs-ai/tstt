/* Compute kernels: f32 GEMM, int8 GEMM, activation quantization and the elementwise loops of the forward pass.
 * Written once on top of simd.h, so the same code is the scalar / NEON / AVX2 / WASM-SIMD path. The Makefile
 * compiles this file once per instruction set with -DTSTT_KNAME=<table name>; dispatch.c picks a table at load.
 *
 * Bit-exactness notes (see tests/test_kernels.c): the f32 GEMM sums in the same order as the original scalar-
 * epilogue version; the integer part of the int8 GEMM is exact; quantize_rows equals lrintf; exp equals tstt_fexp.
 * Only layernorm and softmax reductions use a different (multi-accumulator) summation order than a scalar loop. */
#include <math.h>
#include <stdlib.h>
#include "internal.h"
#include "simd.h"

#ifndef TSTT_KNAME
#define TSTT_KNAME tstt_kernels_default
#endif

#ifndef TSTT_NO_F32
/* MR x NR register tile (MR rows of X against NR rows of W), NR % 4 == 0, MR * NR <= 24. With constant MR / NR the
 * loops unroll and the accumulators live in registers. */
TSTT_AI void tile_f32(const float *x, int K, const float *w, const float *bias, float *y, int ldy, const int MR,
                      const int NR) {
    vf c[24];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = vf_zero();
    for (int k = 0; k < K; k += 4) {
        vf a[4];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = vf_load(x + (size_t)i * K + k);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const vf b = vf_load(w + (size_t)j * K + k);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = vf_fma(c[i * NR + j], a[i], b);
        }
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int j = 0; j < NR; j += 4) {
            const vf s = vf_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3]);
            vf_store(y + (size_t)i * ldy + j, bias ? vf_add(s, vf_load(bias + j)) : vf_add(s, vf_zero()));
        }
}

/* columns [n0, n1) of MR rows starting at row m: TILE (NR columns wide), then 4-wide, then single outputs */
#define F32_ROWS_T(MR, NR, TILE, W_)                                                                                   \
    do {                                                                                                               \
        const float *x = X + (size_t)m * K;                                                                            \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR)) TILE(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, W_);  \
        for (; n + 4 <= n1; n += 4) tile_f32(x, K, W->f + (size_t)n * K, bias ? bias + n : NULL, y + n, N, MR, 4);    \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = dot_f32(x + (size_t)i * K, W->f + (size_t)n * K, K) + (bias ? bias[n] : 0.f);  \
    } while (0)
#define F32_ROWS(MR, NR) F32_ROWS_T(MR, NR, tile_f32, NR)
#ifdef TSTT_X86_256
#include "kernels_x86.inc"
#define F32X_ROWS(MR, NG) F32_ROWS_T(MR, 8 * (NG), tile_f32x, NG)
#endif

/* Y[:, n0:n1] = X W[n0:n1]^T + bias. NEON: row blocks of 4 use a 4x4 tile; the 1-3 leftover rows (and streaming calls
 * with M < 4) use 3x8, 2x8 and 1x16 tiles, which keep 16-24 independent accumulators (a 1x4 tile is latency-bound).
 * x86 (16 registers): 3x4 blocks, then 2x4 / 1x8. The summation order is the same in all of them. */
static void gemm_f32(const mat_t *W, const float *bias, const float *X, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    int m = 0;
#if defined(TSTT_X86_256) /* 2 x 8 row blocks (8 ymm accumulators), then 1 x 16 */
    for (; m + 2 <= M; m += 2) F32X_ROWS(2, 1);
    if (m < M) F32X_ROWS(1, 2);
#elif defined(__wasm_simd128__) /* 15 allocatable XMM regs on x86-64 V8: 2x4 + 1x8 (spill-free and compact) */
    for (; m + 2 <= M; m += 2) F32_ROWS(2, 4);
    if (m < M) F32_ROWS(1, 8);
#elif defined(__x86_64__) || defined(__i386__) /* 16 vector registers: 3x4 row blocks (12 accumulators), then 2x4 / 1x8 */
    for (; m + 3 <= M; m += 3) F32_ROWS(3, 4);
    if (M - m == 2) F32_ROWS(2, 4);
    else if (M - m == 1) F32_ROWS(1, 8);
#else /* 32 vector registers (NEON): 4x4 row blocks, then 3x8 / 2x8 / 1x16 (16-24 accumulators) */
    for (; m + 4 <= M; m += 4) F32_ROWS(4, 4);
    switch (M - m) {
    case 3: F32_ROWS(3, 8); break;
    case 2: F32_ROWS(2, 8); break;
    case 1: F32_ROWS(1, 16); break;
    default: break;
    }
#endif
}
#define GEMM_F32 gemm_f32
#else
#define GEMM_F32 NULL
#endif

/* ------------------------------------------------------------------ int8 GEMM */
static void flip_sign(int8_t *q, int n) {
    int i = 0;
#ifdef TSTT_X86_256
    for (; i + 32 <= n; i += 32) _mm256_storeu_si256((__m256i *)(q + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(q + i)), _mm256_set1_epi8((char)0x80)));
#endif
    for (; i < n; i++) q[i] = (int8_t)(q[i] ^ -128);
}
/* u8: store x + 128 as unsigned bytes (q ^ 0x80, for gemm_q8u) */
TSTT_AI void quantize_rows_x(const float *X, int M, int K, int8_t *xq, float *xs, const int u8) {
    for (int m = 0; m < M; m++) {
        const float *x = X + (size_t)m * K;
        int8_t *q = xq + (size_t)m * K;
        int k = 0;
        vp a[VP_P];
        vf b[4];
        UNROLL
        for (int i = 0; i < VP_P; i++) a[i] = vp_zero();
        for (; k + 16 <= K; k += 16)
            UNROLL
            for (int i = 0; i < VP_P; i++) a[i] = vp_max(vp_abs(vp_load(x + k + i * VP_N)), a[i]); /* a NaN in x keeps a */
        vp_quads(a, b);
        float amax = vf_hmax(vf_max(vf_max(b[0], b[1]), vf_max(b[2], b[3])));
        for (; k < K; k++) { const float v = fabsf(x[k]); amax = v > amax ? v : amax; }
        const float inv = amax > 0 ? 127.f / amax : 0.f;
        xs[m] = amax / 127.f;
        k = 0;
        for (const vp s = vp_set1(inv); k + 4 * VP_N <= K; k += 4 * VP_N)
            vp_qstore(q + k, vp_mul(vp_load(x + k), s), vp_mul(vp_load(x + k + VP_N), s), vp_mul(vp_load(x + k + 2 * VP_N), s),
                      vp_mul(vp_load(x + k + 3 * VP_N), s));
        for (const vf s = vf_set1(inv); k + 16 <= K; k += 16)
            vf_qstore16(q + k, vf_mul(vf_load(x + k), s), vf_mul(vf_load(x + k + 4), s), vf_mul(vf_load(x + k + 8), s), vf_mul(vf_load(x + k + 12), s));
        for (; k < K; k++) {
            const long v = lrintf(x[k] * inv);
            q[k] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v); /* never -128 (x86 sign trick) */
        }
        if (u8) flip_sign(q, K);
    }
}
static void quantize_rows(const float *X, int M, int K, int8_t *xq, float *xs) { quantize_rows_x(X, M, K, xq, xs, 0); }
static void quantize_rows_u8(const float *X, int M, int K, int8_t *xq, float *xs) { quantize_rows_x(X, M, K, xq, xs, 1); }

/* one output: sum over groups of (int dot of group) * w_scale */
static float dot_q(const int8_t *x, const int8_t *w, const float *ws, int K, int G) {
    float acc = 0.f;
    for (int g = 0; g < K / G; g++) {
        vi a = vi_zero();
        for (int k = g * G; k < (g + 1) * G; k += 16) a = vi_dota(a, va_load(x + k), vb_load(w + k));
        acc += (float)vi_sum(a) * ws[g];
    }
    return acc;
}

#if !(defined(__AVX2__) && !defined(TSTT_SCALAR_PATH))
/* Per-channel int8 MR x NR tile. Output = (int sum * w_scale) * x_scale + bias (FMA), the same expression in every
 * tile and in the single-output tail, so the result is independent of tiling (the integer part is exact anyway). */
TSTT_AI void tile_q8(const int8_t *x, int K, const int8_t *w, const float *ws, const float *xs, const float *bias,
                     float *y, int ldy, const int MR, const int NR) {
    vi c[24];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = vi_zero();
    for (int k = 0; k < K; k += 16) {
        va a[4];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = va_load(x + (size_t)i * K + k);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const vb b = vb_load(w + (size_t)j * K + k);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = vi_dota(c[i * NR + j], a[i], b);
        }
    }
    UNROLL
    for (int j = 0; j < NR; j += 4) {
        const vf wsv = vf_load(ws + j), bv = bias ? vf_load(bias + j) : vf_zero();
        UNROLL
        for (int i = 0; i < MR; i++) {
            const vf t = vf_mul(vi_to_vf(vi_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3])), wsv);
            vf_store(y + (size_t)i * ldy + j, vf_fma_s(bv, t, xs[i]));
        }
    }
}

#endif

#if defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
/* x86 AVX2 int8 tile on 256-bit registers without widening in the inner loop ("sign trick"):
 *   AVX2: vpsignb + vpmaddubsw + vpmaddwd(ones) + vpaddd per 32 MACs (AVX-VNNI lives in kernels_x86_vnni.c).
 * 16 ymm registers: tiles are 2x4 (8 accumulators) and 1x8. K % 32 == 16 tails load 16 bytes into a zeroed ymm. */
#define X86_DOT(c, ua, sb) _mm256_add_epi32((c), _mm256_madd_epi16(_mm256_maddubs_epi16((ua), (sb)), _mm256_set1_epi16(1)))
TSTT_AI __m128i x86_hsum4(__m256i a, __m256i b, __m256i c, __m256i d) { /* lane j = total of j-th argument */
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}
TSTT_AI __m256i x86_load(const int8_t *p, int full) {
    return full ? _mm256_loadu_si256((const __m256i *)p) : _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)p));
}
TSTT_AI void tile_q8(const int8_t *x, int K, const int8_t *w, const float *ws, const float *xs, const float *bias,
                     float *y, int ldy, const int MR, const int NR) {
    __m256i c[8];
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = _mm256_setzero_si256();
    for (int k = 0; k < K; k += 32) {
        const int full = k + 32 <= K;
        __m256i a[2], ua[2];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = x86_load(x + (size_t)i * K + k, full), ua[i] = _mm256_abs_epi8(a[i]);
        UNROLL
        for (int j = 0; j < NR; j++) {
            const __m256i b = x86_load(w + (size_t)j * K + k, full);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NR + j] = X86_DOT(c[i * NR + j], ua[i], _mm256_sign_epi8(b, a[i]));
        }
    }
    UNROLL
    for (int j = 0; j < NR; j += 4) { /* same float epilogue as the generic tile */
        const vf wsv = vf_load(ws + j), bv = bias ? vf_load(bias + j) : vf_zero();
        UNROLL
        for (int i = 0; i < MR; i++) {
            const vf t = vf_mul(vi_to_vf(x86_hsum4(c[i * NR + j], c[i * NR + j + 1], c[i * NR + j + 2], c[i * NR + j + 3])), wsv);
            vf_store(y + (size_t)i * ldy + j, vf_fma_s(bv, t, xs[i]));
        }
    }
}
#define Q8_TILING() /* 2x4 row pairs, 1x8 for an odd last row */                                                   \
    for (; m + 2 <= M; m += 2) Q8_ROWS(2, 4);                                                                          \
    if (m < M) Q8_ROWS(1, 8)
#elif (defined(__wasm_simd128__) || defined(TSTT_X86_SSE2)) && !defined(TSTT_SCALAR_PATH)
/* SSE2, and WASM on x86-64 V8 (15 allocatable XMM registers): 2x4 (14 live registers) + 1x8, spill-free */
#define Q8_TILING()                                                                                                    \
    for (; m + 2 <= M; m += 2) Q8_ROWS(2, 4);                                                                          \
    if (m < M) Q8_ROWS(1, 8)
#else
#define Q8_TILING() /* 4x4 row blocks; 3x8 / 2x8 / 1x16 for the leftover (streaming) rows */                       \
    for (; m + 4 <= M; m += 4) Q8_ROWS(4, 4);                                                                          \
    switch (M - m) {                                                                                                   \
    case 3: Q8_ROWS(3, 8); break;                                                                                      \
    case 2: Q8_ROWS(2, 8); break;                                                                                      \
    case 1: Q8_ROWS(1, 16); break;                                                                                     \
    default: break;                                                                                                    \
    }
#endif

#define Q8_ROWS(MR, NR)                                                                                              \
    do {                                                                                                               \
        const int8_t *x = X + (size_t)m * K;                                                                           \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR))                                                                              \
            tile_q8(x, K, W->q + (size_t)n * K, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, NR);         \
        if ((NR) > 4)                                                                                                  \
            for (; n + 4 <= n1; n += 4)                                                                                \
                tile_q8(x, K, W->q + (size_t)n * K, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, 4);      \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++)                                                                             \
                y[(size_t)i * N + n] = TSTT_FMAF(dot_q(x + (size_t)i * K, W->q + (size_t)n * K, W->s + n, K, K),      \
                                                 xs[m + i], bias ? bias[n] : 0.f);                                     \
    } while (0)

#if defined(__wasm_simd128__) && !defined(TSTT_SCALAR_PATH)
/* L1D-safe N-outer blocking (<=24 KiB weight panel fits 32 KiB Zen, 48 KiB Intel, and 128 KiB Apple M-series L1D)
 * over the spill-free 2x4 + 1x8 tiles. */
static __attribute__((noinline)) void gemm_q8_pc(const mat_t *W, const float *bias, const int8_t *X, const float *xs,
                                                 int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    int nb = (24576 / K) & ~15;
    if (nb < 16) nb = 16;
    if (nb > 64) nb = 64;
    if (M >= 4 && n1 - n0 > nb) {
        for (int p = n0; p < n1; p += nb) gemm_q8_pc(W, bias, X, xs, M, Y, p, p + nb < n1 ? p + nb : n1);
        return;
    }
    int m = 0;
    Q8_TILING();
}
#else
/* Per-channel int8 (G == K). The integer sums are exact, so the tiling (which differs by ISA) never changes results. */
static void gemm_q8_pc(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K;
    int m = 0;
    Q8_TILING();
}
#endif

#ifndef TSTT_NO_Q4_GROUPED
/* Grouped int8 (G < K, e.g. unpacked 4-bit kept grouped; only with --q4-grouped): 4x4 tile; int32 per group folded
 * into f32 accumulators. Leftover rows use dot_q, which folds the groups in a different order (not tuned). */
static void gemm_q8_grouped(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
    const int N = W->N, K = W->K, G = W->G, NG = K / G;
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const int8_t *x0 = X + (size_t)m * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        int n = n0;
        for (; n + 4 <= n1; n += 4) {
            const int8_t *w0 = W->q + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            const float *s0 = W->s + (size_t)n * NG, *s1 = s0 + NG, *s2 = s1 + NG, *s3 = s2 + NG;
            vf f[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) f[i][j] = vf_zero();
            for (int g = 0; g < NG; g++) {
                vi c[4][4];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) c[i][j] = vi_zero();
                for (int k = g * G; k < (g + 1) * G; k += 16) {
                    vb a0 = vb_load(x0 + k), a1 = vb_load(x1 + k), a2 = vb_load(x2 + k), a3 = vb_load(x3 + k);
                    vb b0 = vb_load(w0 + k), b1 = vb_load(w1 + k), b2 = vb_load(w2 + k), b3 = vb_load(w3 + k);
                    c[0][0] = vi_dot(c[0][0], a0, b0); c[0][1] = vi_dot(c[0][1], a0, b1);
                    c[0][2] = vi_dot(c[0][2], a0, b2); c[0][3] = vi_dot(c[0][3], a0, b3);
                    c[1][0] = vi_dot(c[1][0], a1, b0); c[1][1] = vi_dot(c[1][1], a1, b1);
                    c[1][2] = vi_dot(c[1][2], a1, b2); c[1][3] = vi_dot(c[1][3], a1, b3);
                    c[2][0] = vi_dot(c[2][0], a2, b0); c[2][1] = vi_dot(c[2][1], a2, b1);
                    c[2][2] = vi_dot(c[2][2], a2, b2); c[2][3] = vi_dot(c[2][3], a2, b3);
                    c[3][0] = vi_dot(c[3][0], a3, b0); c[3][1] = vi_dot(c[3][1], a3, b1);
                    c[3][2] = vi_dot(c[3][2], a3, b2); c[3][3] = vi_dot(c[3][3], a3, b3);
                }
                const float sc[4] = {s0[g], s1[g], s2[g], s3[g]};
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) f[i][j] = vf_fma_s(f[i][j], vi_to_vf(c[i][j]), sc[j]);
            }
            const vf bv = bias ? vf_load(bias + n) : vf_zero();
            for (int i = 0; i < 4; i++)
                vf_store(Y + (size_t)(m + i) * N + n, vf_fma_s(bv, vf_hsum4(f[i][0], f[i][1], f[i][2], f[i][3]), xs[m + i]));
        }
        for (; n < n1; n++)
            for (int i = 0; i < 4; i++)
                Y[(size_t)(m + i) * N + n] = dot_q(X + (size_t)(m + i) * K, W->q + (size_t)n * K, W->s + (size_t)n * NG, K, G) *
                                                 xs[m + i] + (bias ? bias[n] : 0.f);
    }
    for (; m < M; m++)
        for (int n = n0; n < n1; n++)
            Y[(size_t)m * N + n] =
                dot_q(X + (size_t)m * K, W->q + (size_t)n * K, W->s + (size_t)n * NG, K, G) * xs[m] + (bias ? bias[n] : 0.f);
}
#endif

static void gemm_q8(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1) {
#ifndef TSTT_NO_Q4_GROUPED
    if (W->G != W->K) { gemm_q8_grouped(W, bias, X, xs, M, Y, n0, n1); return; }
#endif
    gemm_q8_pc(W, bias, X, xs, M, Y, n0, n1);
}

/* ------------------------------------------------------------------ elementwise */
static void layernorm(const float *x, int M, int D, const float *g, const float *b, float *out) {
    for (int m = 0; m < M; m++) {
        const float *r = x + (size_t)m * D;
        float *o = out + (size_t)m * D;
        float mean = 0.f, var = 0.f;
        int k = 0;
        if (D % 4 == 0) { /* 16 partial sums: reductions are latency-bound otherwise */
            vp s[VP_P], v[VP_P];
            vf q[4];
            UNROLL
            for (int i = 0; i < VP_P; i++) s[i] = v[i] = vp_zero();
            for (; k + 16 <= D; k += 16)
                UNROLL
                for (int i = 0; i < VP_P; i++) s[i] = vp_add(s[i], vp_load(r + k + i * VP_N));
            vp_quads(s, q);
            for (; k < D; k += 4) q[0] = vf_add(q[0], vf_load(r + k));
            mean = vf_sum(vf_add(vf_add(q[0], q[1]), vf_add(q[2], q[3]))) / D;
            for (k = 0; k + 16 <= D; k += 16)
                UNROLL
                for (int i = 0; i < VP_P; i++) {
                    const vp d = vp_sub(vp_load(r + k + i * VP_N), vp_set1(mean));
                    v[i] = vp_fma(v[i], d, d);
                }
            vp_quads(v, q);
            for (; k < D; k += 4) { const vf d = vf_sub(vf_load(r + k), vf_set1(mean)); q[0] = vf_fma(q[0], d, d); }
            var = vf_sum(vf_add(vf_add(q[0], q[1]), vf_add(q[2], q[3])));
        } else {
            for (k = 0; k < D; k++) mean += r[k];
            mean /= D;
            for (k = 0; k < D; k++) var += (r[k] - mean) * (r[k] - mean);
        }
        const float inv = 1.f / sqrtf(var / D + 1e-5f);
        for (k = 0; k + VP_N <= D; k += VP_N) {
            const vp n = vp_mul(vp_sub(vp_load(r + k), vp_set1(mean)), vp_set1(inv));
            vp_store(o + k, g ? vp_fma(vp_load(b + k), n, vp_load(g + k)) : n);
        }
        for (; k < D; k++) o[k] = g ? TSTT_FMAF((r[k] - mean) * inv, g[k], b[k]) : (r[k] - mean) * inv;
    }
}

static void silu(float *x, int n) {
    int i = 0;
    for (; i + VP_N <= n; i += VP_N) {
        const vp a = vp_load(x + i);
        vp_store(x + i, vp_div(a, vp_add(vp_set1(1.f), vp_exp(vp_sub(vp_zero(), a)))));
    }
    for (; i < n; i++) x[i] = x[i] / (1.f + tstt_fexp(-x[i]));
}

#ifdef TSTT_WHISPER
#include "kernels_panel.inc"
#define WHISPER_K gelu, gemm_packed, gemm_ipack
#else
#define WHISPER_K NULL, NULL, NULL
#endif

static void glu(const float *x, int T, int d, float *out) {
    for (int t = 0; t < T; t++) {
        const float *r = x + (size_t)t * 2 * d;
        float *o = out + (size_t)t * d;
        int c = 0;
        for (; c + VP_N <= d; c += VP_N) vp_store(o + c, vp_div(vp_load(r + c), vp_add(vp_set1(1.f), vp_exp(vp_sub(vp_zero(), vp_load(r + d + c))))));
        for (; c < d; c++) o[c] = r[c] / (1.f + tstt_fexp(-r[d + c]));
    }
}

static void softmax_add(const float *s, const float *b, float *a, int T) {
    int j = 0;
    vp m[4], e[VP_P];
    vf q[4];
    UNROLL
    for (int i = 0; i < 4; i++) m[i] = vp_set1(-INFINITY);
#define ADD_MAX(i) do {                                                                                                \
        const vp v = vp_add(vp_load(s + j + (i) * VP_N), vp_load(b + j + (i) * VP_N));                                 \
        vp_store(a + j + (i) * VP_N, v);                                                                               \
        m[i] = vp_max(v, m[i]);                                                                                        \
    } while (0)
    for (; j + 4 * VP_N <= T; j += 4 * VP_N)
        UNROLL
        for (int i = 0; i < 4; i++) ADD_MAX(i);
    for (; j + VP_N <= T; j += VP_N) ADD_MAX(0);
#undef ADD_MAX
    const vp vm = vp_max(vp_max(m[0], m[1]), vp_max(m[2], m[3]));
    float t[VP_N], mx = -INFINITY;
    vp_store(t, vm);
    for (int i = 0; i < VP_N; i++) mx = t[i] > mx ? t[i] : mx;
    for (; j < T; j++) { a[j] = s[j] + b[j]; mx = a[j] > mx ? a[j] : mx; }
    UNROLL
    for (int i = 0; i < VP_P; i++) e[i] = vp_zero();
    for (j = 0; j + 8 <= T; j += 8) /* 8 partial sums */
        UNROLL
        for (int i = 0; i < 8 / VP_N; i++) {
            const vp v = vp_exp_neg(vp_sub(vp_load(a + j + i * VP_N), vp_set1(mx)));
            vp_store(a + j + i * VP_N, v);
            e[i] = vp_add(e[i], v);
        }
    vp_quads(e, q);
    float sum = vf_sum(vf_add(q[0], q[1]));
    for (; j < T; j++) { a[j] = tstt_fexp(a[j] - mx); sum += a[j]; }
    const float inv = 1.f / sum;
    for (j = 0; j + VP_N <= T; j += VP_N) vp_store(a + j, vp_mul(vp_load(a + j), vp_set1(inv)));
    for (; j < T; j++) a[j] *= inv;
}

static void dwconv(const float *x, int T, int C, int K, const float *w, const float *b, float *out, int t0, int t1) {
    const int pad = (K - 1) / 2;
    for (int t = t0; t < t1; t++) {
        const int j0 = t < pad ? pad - t : 0, j1 = t + K - pad > T ? T - t + pad : K; /* taps inside [0, T) */
        float *o = out + (size_t)t * C;
        int c = 0;
#define DWCONV(V, LANES, NV) /* per channel an FMA chain, b then the taps in order; NV registers across the taps */      \
        for (; c + (NV) * (LANES) <= C; c += (NV) * (LANES)) {                                                         \
            V a[NV];                                                                                                   \
            UNROLL for (int i = 0; i < (NV); i++) a[i] = V##_load(b + c + (LANES) * i);                                \
            for (int j = j0; j < j1; j++) {                                                                            \
                const float *xj = x + (size_t)(t + j - pad) * C + c, *wj = w + (size_t)j * C + c;                      \
                UNROLL for (int i = 0; i < (NV); i++) a[i] = V##_fma(a[i], V##_load(xj + (LANES) * i), V##_load(wj + (LANES) * i)); \
            }                                                                                                          \
            UNROLL for (int i = 0; i < (NV); i++) V##_store(o + c + (LANES) * i, a[i]);                                \
        }
        DWCONV(vp, VP_N, 8)
        DWCONV(vp, VP_N, 1)
#if VP_N > 4
        DWCONV(vf, 4, 1) /* C % 4 == 0 */
#endif
#undef DWCONV
    }
}

/* ------------------------------------------------------------------ subsampling convolutions */
/* o[c] = b[c] + sum of the nt taps w[i][c] * x[i][per_c ? c : 0], in order, with the platform's contraction (vp_mac, SUB_MAC:
 * fused on arm64, multiply then add on x86, where only the AVX2 tables are built with FMA); then ReLU if asked. */
#if defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
static inline float sub_mac(float acc, float w, float x) { const float p = w * x; return acc + p; } /* no compiler contracts across statements */
#define SUB_MAC(a, w, x) sub_mac(a, w, x)
#else
#define SUB_MAC(a, w, x) TSTT_FMAF(w, x, a)
#endif
TSTT_AI void conv_taps(const float *b, int nt, const float *const *w, const float *const *x, int C, float *o, const int per_c, const int relu) {
    int c = 0;
#define TAPS(NV)                                                                                                       \
    for (; c + (NV) * VP_N <= C; c += (NV) * VP_N) {                                                                   \
        vp a[NV];                                                                                                      \
        UNROLL for (int j = 0; j < (NV); j++) a[j] = vp_load(b + c + j * VP_N);                                        \
        for (int i = 0; i < nt; i++)                                                                                   \
            UNROLL for (int j = 0; j < (NV); j++)                                                                      \
                a[j] = vp_mac(a[j], vp_load(w[i] + c + j * VP_N), per_c ? vp_load(x[i] + c + j * VP_N) : vp_set1(*x[i])); \
        UNROLL for (int j = 0; j < (NV); j++) vp_store(o + c + j * VP_N, relu ? vp_max(a[j], vp_zero()) : a[j]);       \
    }
    TAPS(4)
    TAPS(1)
#undef TAPS
    for (; c < C; c++) {
        float a = b[c];
        for (int i = 0; i < nt; i++) a = SUB_MAC(a, w[i][c], x[i][per_c ? c : 0]);
        o[c] = relu && !(a > 0.f) ? 0.f : a;
    }
}
static void conv0(const float *mel, int T, int F0, int t, int C, const float *w, const float *b, int relu, float *o) {
    for (int f = 0; f < (F0 - 1) / 2 + 1; f++) {
        const float *x[9], *wt[9]; /* valid taps in (kh, kw) order */
        int nt = 0;
        for (int i = 0; i < 9; i++) {
            const int ti = 2 * t - 1 + i / 3, fi = 2 * f - 1 + i % 3;
            if (ti < 0 || ti >= T || fi < 0 || fi >= F0) continue;
            x[nt] = mel + (size_t)ti * F0 + fi, wt[nt++] = w + (size_t)i * C;
        }
        if (relu) conv_taps(b, nt, wt, x, C, o + (size_t)f * C, 0, 1);
        else conv_taps(b, nt, wt, x, C, o + (size_t)f * C, 0, 0);
    }
}
static void dw3x3s2(const float *in, int Fi, int Fo, int C, const float *w, const float *b, float *o) {
    for (int f = 0; f < Fo; f++) {
        const float *x[9], *wt[9];
        int nt = 0;
        for (int i = 0; i < 9; i++) {
            const int fi = 2 * f - 1 + i % 3;
            if (fi < 0 || fi >= Fi) continue;
            x[nt] = in + ((size_t)(i / 3) * Fi + fi) * C, wt[nt++] = w + (size_t)i * C;
        }
        conv_taps(b, nt, wt, x, C, o + (size_t)f * C, 1, 0);
    }
}
static void add(float *x, const float *y, int n) { /* n % 4 == 0 */
    int i = 0;
    for (; i + VP_N <= n; i += VP_N) vp_store(x + i, vp_add(vp_load(x + i), vp_load(y + i)));
    for (; i < n; i++) x[i] += y[i];
}

#ifndef TSTT_NO_TDT
/* ------------------------------------------------------------------ TDT prediction network */
/* LSTM cell from the gate pre-activations (PyTorch order i, f, g, o): c = sig(f) c + sig(i) tanh(g), h = sig(o) tanh(c),
 * with sig(x) = 1 / (1 + exp(-x)) and tanh(x) = 2 / (1 + exp(-2x)) - 1 on the table's exp (tstt_fexp / vf_exp, ~1e-7
 * relative error). Not bit-identical to libm expf / tanhf (the default path in model.c). */
static inline float lstm_sig(float x) { return 1.f / (1.f + tstt_fexp(-x)); }
static inline float lstm_tanh(float x) { return 2.f / (1.f + tstt_fexp(-2.f * x)) - 1.f; }
#ifdef __wasm__
static __attribute__((noinline)) vp lstm_exp(vp x) { return vp_exp(x); }
#else
#define lstm_exp(x) vp_exp(x)
#endif
TSTT_AI vp lstm_sigv(vp x) { return vp_div(vp_set1(1.f), vp_add(vp_set1(1.f), lstm_exp(vp_sub(vp_zero(), x)))); }
TSTT_AI vp lstm_tanhv(vp x) { return vp_sub(vp_div(vp_set1(2.f), vp_add(vp_set1(1.f), lstm_exp(vp_mul(x, vp_set1(-2.f))))), vp_set1(1.f)); }
static void lstm_cell(const float *g, float *c, float *h, int H) {
    int j = 0;
    for (; j + VP_N <= H; j += VP_N) {
        const vp ig = lstm_sigv(vp_load(g + j)), fg = lstm_sigv(vp_load(g + H + j));
        const vp gg = lstm_tanhv(vp_load(g + 2 * H + j)), og = lstm_sigv(vp_load(g + 3 * H + j));
        const vp cn = vp_add(vp_mul(fg, vp_load(c + j)), vp_mul(ig, gg));
        vp_store(c + j, cn);
        vp_store(h + j, vp_mul(og, lstm_tanhv(cn)));
    }
    for (; j < H; j++) {
        const float ig = lstm_sig(g[j]), fg = lstm_sig(g[H + j]), gg = lstm_tanh(g[2 * H + j]), og = lstm_sig(g[3 * H + j]);
        const float p = fg * c[j], q = ig * gg; /* separate statements: no contraction, as the vector paths */
        c[j] = p + q;
        h[j] = og * lstm_tanh(c[j]);
    }
}
#define LSTM_CELL lstm_cell
#else
#define LSTM_CELL NULL
#endif

/* ------------------------------------------------------------------ int4 -> int8 (load time) */
/* Per group the 16 possible results round((q * s) * inv) are tabulated and every weight is a table lookup, which equals
 * evaluating (q * s) * inv per weight; max|q * s| over a group = max|q| * |s| exactly (rounding is monotone). */
static int nib4(unsigned v) { return v < 8 ? (int)v : (int)v - 16; } /* signed value of a nibble */
#if defined(__ARM_NEON) && !defined(TSTT_SCALAR_PATH)
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    static const uint8_t absn[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1};
    static const float nv[16] = {0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1};
    const uint8x16_t tabs = vld1q_u8(absn), lo4 = vdupq_n_u8(15);
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        uint8x8_t mx = vdup_n_u8(0);
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const uint8x8_t b = vld1_u8(pr + i);
            mx = vmax_u8(mx, vmax_u8(vqtbl1_u8(tabs, vand_u8(b, vget_low_u8(lo4))), vqtbl1_u8(tabs, vshr_n_u8(b, 4))));
        }
        const float v = fabsf((float)vmaxv_u8(mx) * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    for (int g = 0; g < NG; g++) {
        /* same arithmetic as the scalar table: (q * s) * inv, round to nearest even, clamp to +-127 */
        const float32x4_t sv = vdupq_n_f32(sg[g]), iv = vdupq_n_f32(inv);
        int32x4_t r[4];
        for (int j = 0; j < 4; j++) {
            r[j] = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(nv + 4 * j), sv), iv));
            r[j] = vmaxq_s32(vminq_s32(r[j], vdupq_n_s32(127)), vdupq_n_s32(-127));
        }
        const int8x16_t lut = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(r[0]), vmovn_s32(r[1]))),
                                          vmovn_s16(vcombine_s16(vmovn_s32(r[2]), vmovn_s32(r[3]))));
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const uint8x8_t b = vld1_u8(pr + i);
            int8x8x2_t o;
            o.val[0] = vqtbl1_s8(lut, vand_u8(b, vget_low_u8(lo4)));
            o.val[1] = vqtbl1_s8(lut, vshr_n_u8(b, 4));
            vst2_s8(qr + 2 * i, o); /* interleaved: low nibble first */
        }
    }
    return amax;
}
#elif defined(__AVX2__) && !defined(TSTT_SCALAR_PATH)
/* AVX2 (SSSE3 pshufb on 8 packed bytes = 16 weights at a time). The table is computed with the scalar arithmetic:
 * two separate multiplies (no FMA), cvtps rounds half to even (default MXCSR, as lrintf), clamp to +-127. */
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    const __m128i absn = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1), lo4 = _mm_set1_epi8(15);
    const __m128 nv0 = _mm_setr_ps(0, 1, 2, 3), nv1 = _mm_setr_ps(4, 5, 6, 7), nv2 = _mm_setr_ps(-8, -7, -6, -5),
                 nv3 = _mm_setr_ps(-4, -3, -2, -1);
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        __m128i mx = _mm_setzero_si128();
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const __m128i b = _mm_loadl_epi64((const __m128i *)(pr + i));
            mx = _mm_max_epu8(mx, _mm_max_epu8(_mm_shuffle_epi8(absn, _mm_and_si128(b, lo4)),
                                               _mm_shuffle_epi8(absn, _mm_and_si128(_mm_srli_epi16(b, 4), lo4))));
        }
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 32));
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 16));
        mx = _mm_max_epu8(mx, _mm_srli_epi64(mx, 8));
        const float v = fabsf((float)(_mm_cvtsi128_si32(mx) & 0xff) * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    const __m128 iv = _mm_set1_ps(inv);
    for (int g = 0; g < NG; g++) {
        const __m128 sv = _mm_set1_ps(sg[g]);
        const __m128i r0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv0, sv), iv)), r1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv1, sv), iv));
        const __m128i r2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv2, sv), iv)), r3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(nv3, sv), iv));
        /* saturating packs to int8 then max with -127: the scalar clamp to [-127, 127] */
        const __m128i lut = _mm_max_epi8(_mm_packs_epi16(_mm_packs_epi32(r0, r1), _mm_packs_epi32(r2, r3)), _mm_set1_epi8(-127));
        for (int i = g * G / 2; i < (g + 1) * G / 2; i += 8) {
            const __m128i b = _mm_loadl_epi64((const __m128i *)(pr + i));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(b, lo4));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), lo4));
            _mm_storeu_si128((__m128i *)(qr + 2 * i), _mm_unpacklo_epi8(lo, hi)); /* low nibble first */
        }
    }
    return amax;
}
#else
static float q4_row(const uint8_t *pr, const float *sg, int K, int G, int8_t *qr) {
    const int NG = K / G;
    float amax = 0.f;
    for (int g = 0; g < NG; g++) {
        int qm = 0;
        for (int i = g * G / 2; i < (g + 1) * G / 2; i++) {
            const int lo = abs(nib4(pr[i] & 15u)), hi = abs(nib4(pr[i] >> 4));
            qm = lo > qm ? lo : qm;
            qm = hi > qm ? hi : qm;
        }
        const float v = fabsf((float)qm * sg[g]);
        amax = v > amax ? v : amax;
    }
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    for (int g = 0; g < NG; g++) {
        int8_t lut[16];
        for (unsigned u = 0; u < 16; u++) {
            const long v = lrintf((float)nib4(u) * sg[g] * inv);
            lut[u] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
        for (int i = g * G / 2; i < (g + 1) * G / 2; i++) {
            qr[2 * i] = lut[pr[i] & 15u];
            qr[2 * i + 1] = lut[pr[i] >> 4];
        }
    }
    return amax;
}
#endif

/* ------------------------------------------------------------------ kernel table exports */
/* The tables of one architecture share this file's kernels, compiled once; each adds the GEMMs of its instruction set, which
 * live in files of their own. Last arguments: the Whisper kernels. */
#define TABLE(SYM, NAME, F32, Q8, F16, TO_F16, Q8U, ...)                                                               \
    const tstt_kernels SYM = {NAME, F32, Q8, quantize_rows, layernorm, silu, glu, softmax_add, dwconv, add, F16, TO_F16, \
                              conv0, dw3x3s2, Q8U, q4_row, quantize_rows_u8, LSTM_CELL, __VA_ARGS__}
#if defined(TSTT_EMIT_ARM64_TABLES) /* kernels_arm64_sdot.c, kernels_arm64_fp16.c */
extern void tstt_gemm_q8_sdot(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0, int n1);
extern void tstt_gemm_f16_neon(const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1);
extern void tstt_to_f16_neon(const float *x, int n, uint16_t *out);
TABLE(tstt_kernels_neon, "neon", GEMM_F32, gemm_q8, NULL, NULL, NULL, WHISPER_K);
TABLE(tstt_kernels_dotprod, "neon+dotprod", GEMM_F32, tstt_gemm_q8_sdot, NULL, NULL, NULL, WHISPER_K);
TABLE(tstt_kernels_fp16, "neon+dotprod+fp16", GEMM_F32, tstt_gemm_q8_sdot, tstt_gemm_f16_neon, tstt_to_f16_neon, NULL, WHISPER_K);
#elif defined(TSTT_EMIT_X86_VNNI_TABLE) /* kernels_x86_vnni.c, kernels_x86_avx512.c */
extern void tstt_gemm_q8u_vnni(const mat_t *W, const float *bias, const uint8_t *X, const float *xs, int M, float *Y, int n0, int n1);
extern void tstt_gemm_q8u_avx512(const mat_t *W, const float *bias, const uint8_t *X, const float *xs, int M, float *Y, int n0, int n1);
#ifndef TSTT_NO_F32
extern void tstt_gemm_f32_avx512(const mat_t *W, const float *bias, const float *X, int M, float *Y, int n0, int n1);
#define GEMM_F32_512 tstt_gemm_f32_avx512
#else
#define GEMM_F32_512 NULL
#endif
#ifdef TSTT_WHISPER
extern void tstt_gelu_avx512(float *x, int n);
extern void tstt_gemm_packed_avx512(const float *P, int K, int N, const float *X, int ldx, int M, float *Y, int ldy);
extern void tstt_gemm_ipack_avx512(const tstt_ipack_t *P, int K, int N, const float *x, float *y);
#define WHISPER_K_512 tstt_gelu_avx512, tstt_gemm_packed_avx512, tstt_gemm_ipack_avx512
#else
#define WHISPER_K_512 WHISPER_K
#endif
/* with gemm_q8u in the table, gemm_q8 only runs grouped scales (--q4-grouped): the AVX2 one is enough */
TABLE(tstt_kernels_avx2, "avx2", GEMM_F32, gemm_q8, NULL, NULL, NULL, WHISPER_K);
TABLE(tstt_kernels_vnni, "avx2+vnni", GEMM_F32, gemm_q8, NULL, NULL, tstt_gemm_q8u_vnni, WHISPER_K);
TABLE(tstt_kernels_avx512, "avx512+vnni", GEMM_F32_512, gemm_q8, NULL, NULL, tstt_gemm_q8u_avx512, WHISPER_K_512);
#else
TABLE(TSTT_KNAME, TSTT_SIMD_NAME, GEMM_F32, gemm_q8, NULL, NULL, NULL, WHISPER_K);
#endif
