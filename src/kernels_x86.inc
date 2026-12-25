/* x86 GEMM tiles written once for 256- and 512-bit registers: the f32 GEMM (kernels.c for AVX2, kernels_x86_avx512.c) and the
 * int8 GEMM on unsigned activations (kernels_x86_vnni.c, kernels_x86_avx512.c; they define XI_DPBUSD, the spelling of its
 * instruction). vp: simd.h. */
/* ------------------------------------------------------------------ f32 */
#ifndef TSTT_NO_F32
TSTT_AI __m256 xf_load2(const float *p, size_t s) { return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm_loadu_ps(p + s), 1); }
TSTT_AI __m256 xf_hadd2(const __m256 a, const __m256 b, const __m256 c, const __m256 d) { return _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d)); }
#if VP_N == 16
TSTT_AI vp xf_join(__m256 lo, __m256 hi) { return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1); }
#define xf_dup4(p) _mm512_broadcast_f32x4(_mm_loadu_ps(p))
#define xf_gather4(p, s) xf_join(xf_load2(p, s), xf_load2((p) + 2 * (s), s))
#define XF_HI(a) _mm512_extractf32x8_ps(a, 1)
#define XF_LO _mm512_castps512_ps256
#define xf_hsum(q) xf_join(xf_hadd2(XF_LO((q)[0]), XF_LO((q)[1]), XF_LO((q)[2]), XF_LO((q)[3])), xf_hadd2(XF_HI((q)[0]), XF_HI((q)[1]), XF_HI((q)[2]), XF_HI((q)[3])))
#else
#define xf_dup4(p) _mm256_broadcast_ps((const __m128 *)(p))
#define xf_gather4 xf_load2
#define xf_hsum(q) xf_hadd2((q)[0], (q)[1], (q)[2], (q)[3])
#endif
/* MR rows x VP_N * NG columns with the 4-lane summation order: each 128-bit lane of an accumulator holds one output (column
 * j, j + 4, ... of a group of VP_N) and sums k = 4i .. 4i+3 in its four floats, as tile_f32 does. Two rounds of hadd then give
 * (l0 + l1) + (l2 + l3) per output, in column order. */
TSTT_AI void tile_f32x(const float *x, int K, const float *w, const float *bias, float *y, int ldy, const int MR, const int NG) {
    vp c[24];
    UNROLL
    for (int i = 0; i < MR * NG * 4; i++) c[i] = vp_zero();
    for (int k = 0; k < K; k += 4) {
        vp a[6];
        UNROLL
        for (int i = 0; i < MR; i++) a[i] = xf_dup4(x + (size_t)i * K + k);
        UNROLL
        for (int p = 0; p < NG * 4; p++) {
            const vp b = xf_gather4(w + (size_t)(p / 4 * VP_N + p % 4) * K + k, (size_t)4 * K);
            UNROLL
            for (int i = 0; i < MR; i++) c[i * NG * 4 + p] = vp_fma(c[i * NG * 4 + p], a[i], b);
        }
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int g = 0; g < NG; g++)
            vp_store(y + (size_t)i * ldy + VP_N * g, vp_add(xf_hsum(c + (i * NG + g) * 4), bias ? vp_load(bias + VP_N * g) : vp_zero()));
}
#endif

/* ------------------------------------------------------------------ int8, unsigned activations */
#ifdef XI_DPBUSD
#define XI_B (4 * VP_N) /* bytes per register */
#if XI_B == 64
typedef __m512i xi;
#define xi_zero _mm512_setzero_si512
#define xi_load(p) _mm512_loadu_si512(p)
#define xi_tail(p, n) _mm512_maskz_loadu_epi8(((uint64_t)1 << (n)) - 1, p) /* n < 64 bytes */
#define xi_dpbusd_c _mm512_dpbusd_epi32
#define xi_half(a) _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1))
#else
typedef __m256i xi;
#define xi_zero _mm256_setzero_si256
#define xi_load(p) _mm256_loadu_si256((const __m256i *)(p))
#define xi_tail(p, n) _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)(p))) /* n == 16 (K % 16 == 0) */
#define xi_dpbusd_c _mm256_dpbusd_avx_epi32
#define xi_half(a) (a)
#endif
/* c += a . b on 4-byte groups. One instruction of assembly instead of the intrinsic: it ties c to its register, and with that
 * GCC and clang keep the largest tiles (12 + 3 + 1 of 16, 24 + 6 + 1 of 32 registers) free of spills; with the intrinsic they
 * copy and spill accumulators, and the tiles run at half the speed. */
#if defined(__GNUC__) && !defined(TSTT_NO_ASM)
TSTT_AI xi xi_dpbusd(xi c, xi a, xi b) {
    __asm__(XI_DPBUSD " %2, %1, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
#else
#define xi_dpbusd xi_dpbusd_c
#endif
TSTT_AI __m128i xi_hsum4(xi a, xi b, xi c, xi d) { /* lane j = total of the j-th argument */
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(xi_half(a), xi_half(b)), _mm256_hadd_epi32(xi_half(c), xi_half(d)));
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}
/* 4 outputs of one row from their accumulators: ((sum - 128 wsum) * ws) * xs + bias, as every int8 tile */
TSTT_AI void q8u_out4(xi a, xi b, xi c, xi d, const int32_t *wsum, const float *ws, float xs, const float *bias, float *y) {
    const __m128i s = _mm_sub_epi32(xi_hsum4(a, b, c, d), _mm_slli_epi32(_mm_loadu_si128((const __m128i *)wsum), 7));
    vf_store(y, vf_fma_s(bias ? vf_load(bias) : vf_zero(), vf_mul(vi_to_vf(s), vf_load(ws)), xs));
}
TSTT_AI void q8u_step(xi *c, const uint8_t *x, int K, const int8_t *w, int k, int full, const int MR, const int NR) {
    xi a[6];
    UNROLL
    for (int i = 0; i < MR; i++) a[i] = full ? xi_load(x + (size_t)i * K + k) : xi_tail(x + (size_t)i * K + k, K - k);
    UNROLL
    for (int j = 0; j < NR; j++) {
        const xi b = full ? xi_load(w + (size_t)j * K + k) : xi_tail(w + (size_t)j * K + k, K - k);
        UNROLL
        for (int i = 0; i < MR; i++) c[i * NR + j] = xi_dpbusd(c[i * NR + j], a[i], b);
    }
}
TSTT_AI void q8u_sums(xi *c, const uint8_t *x, int K, const int8_t *w, const int MR, const int NR) {
    UNROLL
    for (int i = 0; i < MR * NR; i++) c[i] = xi_zero();
    int k = 0;
    for (; k + XI_B <= K; k += XI_B) q8u_step(c, x, K, w, k, 1, MR, NR);
    if (k < K) q8u_step(c, x, K, w, k, 0, MR, NR);
}
TSTT_AI void tile_q8u(const uint8_t *x, int K, const int8_t *w, const int32_t *wsum, const float *ws, const float *xs,
                      const float *bias, float *y, int ldy, const int MR, const int NR) {
    xi c[24];
    q8u_sums(c, x, K, w, MR, NR);
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int j = 0; j < NR; j += 4) {
            const xi *q = c + i * NR + j;
            q8u_out4(q[0], q[1], q[2], q[3], wsum + j, ws + j, xs[i], bias ? bias + j : NULL, y + (size_t)i * ldy + j);
        }
}
static int32_t dot_q8u(const uint8_t *x, const int8_t *w, int K) {
    xi c[1];
    q8u_sums(c, x, K, w, 1, 1);
    const __m256i h = xi_half(c[0]);
    return vi_sum(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
}
/* columns [n0, n1) of MR rows starting at row m: NR-wide tiles, then 4-wide, then single outputs */
#define Q8U_ROWS(MR, NR)                                                                                               \
    do {                                                                                                               \
        const uint8_t *x = X + (size_t)m * K;                                                                          \
        float *y = Y + (size_t)m * N;                                                                                  \
        int n = n0;                                                                                                    \
        for (; n + (NR) <= n1; n += (NR))                                                                              \
            tile_q8u(x, K, W->q + (size_t)n * K, W->wsum + n, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, NR); \
        if ((NR) > 4)                                                                                                  \
            for (; n + 4 <= n1; n += 4)                                                                                \
                tile_q8u(x, K, W->q + (size_t)n * K, W->wsum + n, W->s + n, xs + m, bias ? bias + n : NULL, y + n, N, MR, 4); \
        for (; n < n1; n++)                                                                                            \
            for (int i = 0; i < (MR); i++) {                                                                           \
                const int32_t s = dot_q8u(x + (size_t)i * K, W->q + (size_t)n * K, K) - 128 * W->wsum[n];              \
                y[(size_t)i * N + n] = TSTT_FMAF((float)s * W->s[n], xs[m + i], bias ? bias[n] : 0.f);                 \
            }                                                                                                          \
    } while (0)
#define Q8U_NB 64 /* columns per panel for many rows: their weights stay in L1 */
#endif
