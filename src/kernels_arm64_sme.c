/* ARM SME int8 outer-product GEMM for Apple M4+ (compiled once with -march=armv8.2-a+sme; NEVER -march=armv9-a,
 * which enables non-streaming SVE that Apple Silicon does not implement).
 *
 * X is packed once by dispatch.c (tstt_pack_q8_sme); every GEMM task packs its weight panel on the fly. Both use ZA
 * horizontal-load / vertical-store transposes into 16-row strips of [K/4][16][4] bytes. The multiplication uses 4-tile
 * 32x32 smopa blocks and the exact same fp32 FMA epilogue as kernels_arm64_sdot.c, keeping results bit-identical. */
#include "internal.h"

#if defined(__ARM_FEATURE_SME) && !defined(TSTT_SCALAR)
#include <arm_sme.h>

/* Transpose 1..16 rows x K bytes (K % 16 == 0) from row-major src[rows][K] into dst[K/4][16][4] via ZA0. */
static inline void pack_rows_za(const int8_t *src, int rows, int K, int8_t *dst) __arm_streaming __arm_inout("za") {
    const int K4 = K >> 2;
    const svbool_t pg32 = svptrue_b32();
    int k4 = 0;
    for (; k4 + 16 <= K4; k4 += 16) {
        if (rows < 16) svzero_za();
        for (int r = 0; r < rows; r++)
            svld1_hor_za32(0, (uint32_t)r, pg32, src + (size_t)r * K + (size_t)k4 * 4);
        for (int c = 0; c < 16; c++)
            svst1_ver_za32(0, (uint32_t)c, pg32, dst + (size_t)(k4 + c) * 64);
    }
    if (k4 < K4) {
        const int rem = K4 - k4;
        const svbool_t p = svwhilelt_b32(0, rem);
        if (rows < 16) svzero_za();
        for (int r = 0; r < rows; r++)
            svld1_hor_za32(0, (uint32_t)r, p, src + (size_t)r * K + (size_t)k4 * 4);
        for (int c = 0; c < rem; c++)
            svst1_ver_za32(0, (uint32_t)c, pg32, dst + (size_t)(k4 + c) * 64);
    }
}

__arm_locally_streaming __arm_new("za") void tstt_pack_q8_sme(const int8_t *X, int M, int K, int8_t *xp) {
    for (int r = 0; r < M; r += 16) {
        const int rows = M - r < 16 ? M - r : 16;
        pack_rows_za(X + (size_t)r * K, rows, K, xp + (size_t)r * K);
    }
}

#define EPILOGUE_TILE_ROW(TILE, r_, pc, wsv, bv, xsi, Y_) do {                                                         \
    const svint32_t acc_ = svread_hor_za32_s32_m(svundef_s32(), (pc), (TILE), (uint32_t)(r_));                         \
    const svfloat32_t y_ = svmla_f32_x((pc), (bv), svmul_f32_x((pc), svcvt_f32_s32_x((pc), acc_), (wsv)), (xsi));      \
    svst1_f32((pc), (Y_), y_);                                                                                         \
} while (0)

#define EPILOGUE_1(TILE, rm, pc, wsv, bv, xs_, Y_, N_) do {                                                            \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        EPILOGUE_TILE_ROW(TILE, i_, pc, wsv, bv, xsi_, (Y_) + (size_t)i_ * (N_));                                      \
    }                                                                                                                  \
} while (0)

#define EPILOGUE_2(T0, T1, rm, pc0, pc1, wsv0, wsv1, bv0, bv1, xs_, Y_, N_) do {                                       \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        float *yp_ = (Y_) + (size_t)i_ * (N_);                                                                         \
        EPILOGUE_TILE_ROW(T0, i_, pc0, wsv0, bv0, xsi_, yp_);                                                          \
        EPILOGUE_TILE_ROW(T1, i_, pc1, wsv1, bv1, xsi_, yp_ + 16);                                                     \
    }                                                                                                                  \
} while (0)

/* Sweep 32x32 tiles inside one packed weight panel. xa0/xa1 are reused across both 16-column halves of the tile. */
__arm_locally_streaming __arm_new("za") static void gemm_q8p_sme_core(
    const mat_t *W, const float *bias, const int8_t *Xp, const float *xs, int M, float *Y, int n0, int n1,
    int8_t *wp, int nb_max) {
    const int N = W->N, K = W->K, K4 = K >> 2;
    const float *ws = W->s;
    const svbool_t pg8 = svptrue_b8(), pg32 = svptrue_b32();

    for (int p0 = n0; p0 < n1; p0 += nb_max) {
        const int nb = n1 - p0 < nb_max ? n1 - p0 : nb_max;
        for (int c = 0; c < nb; c += 16) {
            const int cols = nb - c < 16 ? nb - c : 16;
            pack_rows_za(W->q + (size_t)(p0 + c) * K, cols, K, wp + (size_t)c * K);
        }
        for (int r = 0; r < M; r += 32) {
            const int rm = M - r < 32 ? M - r : 32;
            const int rm0 = rm < 16 ? rm : 16;
            const int rm1 = rm > 16 ? rm - 16 : 0;
            const int8_t *xa0 = Xp + (size_t)r * K;
            const int8_t *xa1 = rm1 > 0 ? Xp + (size_t)(r + 16) * K : NULL;
            for (int c = 0; c < nb; c += 32) {
                const int cb = nb - c < 32 ? nb - c : 32;
                const int cb0 = cb < 16 ? cb : 16;
                const int cb1 = cb > 16 ? cb - 16 : 0;
                const int8_t *wb0 = wp + (size_t)c * K;
                const int8_t *wb1 = cb1 > 0 ? wp + (size_t)(c + 16) * K : NULL;
                const svbool_t pc0 = cb0 == 16 ? pg32 : svwhilelt_b32(0, cb0);
                const svbool_t pc1 = cb1 == 16 ? pg32 : svwhilelt_b32(0, cb1);
                const svfloat32_t wsv0 = svld1_f32(pc0, ws + p0 + c);
                const svfloat32_t bv0 = bias ? svld1_f32(pc0, bias + p0 + c) : svdup_f32(0.f);
                const svfloat32_t wsv1 = cb1 > 0 ? svld1_f32(pc1, ws + p0 + c + 16) : svdup_f32(0.f);
                const svfloat32_t bv1 = (cb1 > 0 && bias) ? svld1_f32(pc1, bias + p0 + c + 16) : svdup_f32(0.f);
                float *y0 = Y + (size_t)r * N + p0 + c;
                svzero_za();
                if (rm1 > 0 && cb1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t a1 = svld1_s8(pg8, xa1 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
                        svmopa_za32_s8_m(3, pg8, pg8, a1, b1);
                    }
                    EPILOGUE_2(0, 1, 16, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r, y0, N);
                    EPILOGUE_2(2, 3, rm1, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r + 16, y0 + (size_t)16 * N, N);
                } else if (cb1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                    }
                    EPILOGUE_2(0, 1, rm0, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r, y0, N);
                } else if (rm1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t a1 = svld1_s8(pg8, xa1 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
                    }
                    EPILOGUE_1(0, 16, pc0, wsv0, bv0, xs + r, y0, N);
                    EPILOGUE_1(2, rm1, pc0, wsv0, bv0, xs + r + 16, y0 + (size_t)16 * N, N);
                } else {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                    }
                    EPILOGUE_1(0, rm0, pc0, wsv0, bv0, xs + r, y0, N);
                }
            }
        }
    }
}

/* Pre-packed int8 activations (see tstt_pack_q8_sme). Dispatch caps K at 4096, so the largest panel (32 columns
 * for K > 2048, 64 otherwise) always fits the 128 KiB stack buffer; there is no allocation or partial-failure path. */
void tstt_gemm_q8p_sme(const mat_t *W, const float *bias, const int8_t *Xp, const float *xs, int M, float *Y, int n0,
                       int n1) {
    if (M <= 0 || n0 >= n1) return;
    const int K = W->K;
    int8_t wstack[131072] __attribute__((aligned(64)));
    const int nb_max = K <= 2048 ? 64 : 32;
    gemm_q8p_sme_core(W, bias, Xp, xs, M, Y, n0, n1, wstack, nb_max);
}

#else
typedef int tstt_arm64_sme_unused;
#endif
