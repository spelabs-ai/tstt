/* Kernels of the Whisper engine that keep whole vectors per output (no horizontal sums), so one text serves every register
 * width (vp, simd.h): GELU, the packed f32 GEMM and its integer-packed variant (internal.h). Included by kernels.c and, for 512
 * bits, by kernels_x86_avx512.c. A 16-column panel is VP_P vectors wide.
 *   PK_MR x PK_NP, 1 x PK1_NP  register tiles of gemm_packed (rows x panels)      IP_NP  panels per tile of gemm_ipack */
#if defined(TSTT_X86_512) /* 24 accumulators + 2 panel columns + 1 broadcast of 32 registers */
#define PK_MR 12
#define PK_NP 2
#define PK1_NP 4
#define IP_NP 4
#elif defined(TSTT_X86_256) /* 12 + 2 + 1 of 16 */
#define PK_MR 6
#define PK_NP 1
#define PK1_NP 4
#define IP_NP 4
#elif defined(__ARM_NEON) && !defined(TSTT_SCALAR_PATH) /* 16 + 4 + 1 of 32: on Apple M2 1.2x faster than 6 rows (24 accumulators) */
#define PK_MR 4
#define PK_NP 1
#define PK1_NP 4
#define IP_NP 1
#else /* 8 + 4 + 1 of 16 */
#define PK_MR 2
#define PK_NP 1
#define PK1_NP 2
#define IP_NP 1
#endif

/* Exact GELU: x * Phi(x) = x/2 + x/2 * erf(x / sqrt 2). erf(x / sqrt 2) = x P(x^2) / Q(x^2), a degree 5/5 minimax fit on
 * |x| <= 5.6 (beyond it erf rounds to +-1 in f32), weighted for the absolute error of the product: 3e-8 before rounding. */
#define GELU_X 5.6f
TSTT_AI vp gelu_v(vp x) {
    static const float p[6] = {0.797883927822113f, 0.07154122740030289f, 0.009600553661584854f, 0.00037853067624382675f,
                               1.3147241588740144e-05f, 4.34206839372564e-08f};
    static const float q[6] = {1.0f, 0.2563267648220062f, 0.029758745804429054f, 0.0019985935650765896f,
                               8.066197187872604e-05f, 1.1838395721497363e-06f};
    const vp zero = vp_zero(), h = vp_mul(x, vp_set1(0.5f));
    const vp t = vp_sub(zero, vp_max(vp_sub(zero, vp_max(x, vp_set1(-GELU_X))), vp_set1(-GELU_X))); /* clamped */
    const vp u = vp_mul(t, t);
    vp a = vp_set1(p[5]), b = vp_set1(q[5]);
    UNROLL
    for (int i = 4; i >= 0; i--) a = vp_fma(vp_set1(p[i]), a, u), b = vp_fma(vp_set1(q[i]), b, u);
    return vp_fma(h, h, vp_div(vp_mul(t, a), b));
}
static void gelu(float *x, int n) {
    int i = 0;
    for (; i + VP_N <= n; i += VP_N) vp_store(x + i, gelu_v(vp_load(x + i)));
    if (i < n) {
        float t[VP_N] = {0};
        memcpy(t, x + i, sizeof(float) * (size_t)(n - i));
        vp_store(t, gelu_v(vp_load(t)));
        memcpy(x + i, t, sizeof(float) * (size_t)(n - i));
    }
}

/* packed f32 GEMM: MR rows x NP panels of 16 columns, one accumulator per output, k ascending */
TSTT_AI void tile_packed(const float *P, int K, const float *x, int ldx, float *y, int ldy, const int MR, const int NP) {
    vp c[24];
    UNROLL
    for (int i = 0; i < MR * NP * VP_P; i++) c[i] = vp_zero();
    for (int k = 0; k < K; k++) {
        vp b[16];
        UNROLL
        for (int j = 0; j < NP * VP_P; j++) b[j] = vp_load(P + (size_t)(j / VP_P) * K * 16 + (size_t)k * 16 + j % VP_P * VP_N);
        UNROLL
        for (int i = 0; i < MR; i++) {
            const vp a = vp_dup(x + (size_t)i * ldx + k);
            UNROLL
            for (int j = 0; j < NP * VP_P; j++) c[i * NP * VP_P + j] = vp_fma(c[i * NP * VP_P + j], a, b[j]);
        }
    }
    UNROLL
    for (int i = 0; i < MR; i++)
        UNROLL
        for (int j = 0; j < NP * VP_P; j++) vp_store(y + (size_t)i * ldy + j * VP_N, c[i * NP * VP_P + j]);
}
static void gemm_packed(const float *P, int K, int N, const float *X, int ldx, int M, float *Y, int ldy) {
    const int M0 = M / PK_MR * PK_MR;
#define PACKED(MR, NP) tile_packed(P + (size_t)n * K, K, X + (size_t)m * ldx, ldx, Y + (size_t)m * ldy + n, ldy, MR, NP)
    int n = 0;
    for (; n + 16 * PK_NP <= N; n += 16 * PK_NP) /* the panels of a tile (K x 64 bytes each) stay in cache for all rows */
        for (int m = 0; m < M0; m += PK_MR) PACKED(PK_MR, PK_NP);
#if PK_NP > 1
    for (; n < N; n += 16)
        for (int m = 0; m < M0; m += PK_MR) PACKED(PK_MR, 1);
#endif
    for (int m = M0; m < M; m++) { /* single rows (the decoder): several panels at once, one row is latency-bound */
        for (n = 0; n + 16 * PK1_NP <= N; n += 16 * PK1_NP) PACKED(1, PK1_NP);
        for (; n < N; n += 16) PACKED(1, 1);
    }
#undef PACKED
}

/* 16 integer sums (hi: NULL, or the bits above 16) -> floats */
TSTT_AI void ipack_load(const int16_t *lo, const int8_t *hi, vp *v) {
#if defined(TSTT_X86_512)
    const __m256i l = _mm256_loadu_si256((const __m256i *)lo);
    v[0] = _mm512_cvtepi32_ps(!hi ? _mm512_cvtepi16_epi32(l)
                                  : _mm512_or_si512(_mm512_slli_epi32(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)hi)), 16),
                                                    _mm512_cvtepu16_epi32(l)));
#elif defined(TSTT_X86_256)
    UNROLL
    for (int i = 0; i < 2; i++) {
        const __m128i l = _mm_loadu_si128((const __m128i *)(lo + 8 * i));
        v[i] = _mm256_cvtepi32_ps(!hi ? _mm256_cvtepi16_epi32(l)
                                      : _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(hi + 8 * i))), 16),
                                                        _mm256_cvtepu16_epi32(l)));
    }
#elif defined(TSTT_X86_SSE2)
    const __m128i h = hi ? _mm_loadu_si128((const __m128i *)hi) : _mm_setzero_si128();
    UNROLL
    for (int i = 0; i < 2; i++) { /* pairs (low 16 bits, bits above) */
        const __m128i l = _mm_loadu_si128((const __m128i *)(lo + 8 * i));
        const __m128i u = !hi ? _mm_srai_epi16(l, 15) : _mm_srai_epi16(i ? _mm_unpackhi_epi8(h, h) : _mm_unpacklo_epi8(h, h), 8);
        v[2 * i] = _mm_cvtepi32_ps(_mm_unpacklo_epi16(l, u));
        v[2 * i + 1] = _mm_cvtepi32_ps(_mm_unpackhi_epi16(l, u));
    }
#elif defined(__ARM_NEON) && !defined(TSTT_SCALAR_PATH)
    if (!hi)
        for (int i = 0; i < 4; i++) v[i] = vcvtq_f32_s32(vmovl_s16(vld1_s16(lo + 4 * i)));
    else {
        const int8x16_t h = vld1q_s8(hi);
        const int16x8_t h0 = vmovl_s8(vget_low_s8(h)), h1 = vmovl_high_s8(h);
        const int16x4_t q[4] = {vget_low_s16(h0), vget_high_s16(h0), vget_low_s16(h1), vget_high_s16(h1)};
        for (int i = 0; i < 4; i++)
            v[i] = vcvtq_f32_s32(vorrq_s32(vshll_n_s16(q[i], 16), vreinterpretq_s32_u32(vmovl_u16(vreinterpret_u16_s16(vld1_s16(lo + 4 * i))))));
    }
#else
    float t[16];
    for (int i = 0; i < 16; i++) t[i] = (float)(hi ? hi[i] * 65536 + (uint16_t)lo[i] : lo[i]);
    for (int i = 0; i < 4; i++) v[i] = vf_load(t + 4 * i);
#endif
}
/* panels p0 .. p0 + NP: the floats as the int8 GEMMs' epilogue computes them, the sum as tile_packed */
TSTT_AI void tile_ipack(const tstt_ipack_t *P, int K, int p0, const float *x, float *y, const int NP, const int values) {
    vp c[16], cs[16], b[16];
    const int16_t *lo[4];
    const uint8_t *wide[4];
    const int8_t *hi[4];
    UNROLL
    for (int j = 0; j < NP; j++) {
        const size_t p = (size_t)(p0 + j);
        lo[j] = P->lo + p * K * 16, wide[j] = P->wide + p * ((K + 7) / 8), hi[j] = P->hi + (size_t)P->off[p] * 16;
        UNROLL
        for (int i = 0; i < VP_P; i++) {
            const int q = j * VP_P + i;
            c[q] = P->values == 2 ? vp_load(y + p * 16 + i * VP_N) : vp_zero();
            cs[q] = vp_load(P->cs + p * 16 + i * VP_N);
            b[q] = values && P->b ? vp_load(P->b + p * 16 + i * VP_N) : vp_zero();
        }
    }
#define IPACK_ROW(WIDE) do {                                                                                           \
        const vp a = vp_dup(x + k), r = vp_dup(P->rs + k);                                                             \
        UNROLL                                                                                                         \
        for (int j = 0; j < NP; j++) {                                                                                 \
            vp v[VP_P];                                                                                                \
            if (WIDE) { ipack_load(lo[j] + 16 * (size_t)k, hi[j], v); hi[j] += 16; }                                   \
            else ipack_load(lo[j] + 16 * (size_t)k, NULL, v);                                                          \
            UNROLL                                                                                                     \
            for (int i = 0; i < VP_P; i++) {                                                                           \
                const int q = j * VP_P + i;                                                                            \
                const vp w = values ? vp_fma(b[q], vp_mul(v[i], cs[q]), r) : vp_mul(vp_mul(v[i], r), cs[q]);           \
                c[q] = vp_fma(c[q], a, w);                                                                             \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
    for (int k = 0; k < K;) { /* 8 rows at a time: often none of their vectors is wide, and then one test is enough */
        const int k1 = k + 8 < K ? k + 8 : K;
        unsigned m[4], any = 0;
        UNROLL
        for (int j = 0; j < NP; j++) any |= m[j] = wide[j][k >> 3];
        if (any) for (; k < k1; k++) IPACK_ROW(m[j] >> (k & 7) & 1);
        else for (; k < k1; k++) IPACK_ROW(0);
    }
#undef IPACK_ROW
    UNROLL
    for (int i = 0; i < NP * VP_P; i++) vp_store(y + (size_t)p0 * 16 + i * VP_N, c[i]);
}
static void gemm_ipack(const tstt_ipack_t *P, int K, int N, const float *x, float *y) {
    int p = 0;
#define IPACK(NP) do { if (P->values) tile_ipack(P, K, p, x, y, NP, 1); else tile_ipack(P, K, p, x, y, NP, 0); } while (0)
#if IP_NP > 1
    for (; p + IP_NP <= N / 16; p += IP_NP) IPACK(IP_NP);
#endif
    for (; p < N / 16; p++) IPACK(1);
#undef IPACK
}
