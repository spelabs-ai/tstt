/* Kernel unit tests: every kernel table compiled into this binary (scalar reference + each SIMD variant the CPU can
 * run) against a naive double-precision reference, on odd sizes that exercise every tail path (M % 4 leftover rows,
 * N % 4 leftover columns, K remainders, T % 8 softmax tails).
 *
 * Exact checks (these protect fp32 transcript identity and int8 stability):
 *   - int8 GEMM integer part (unit scales -> the float output is an exact integer)
 *   - quantize_rows vs lrintf (round half to even), including exact .5 ties
 *   - SIMD exp vs scalar exp inside the same table (silu / glu: vector body vs scalar tail on the same inputs)
 *   - add
 * Tolerance checks: f32 GEMM, f16 GEMM (tables that have one), grouped int8 with real scales, layernorm, softmax,
 * depthwise conv. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/internal.h"

extern const tstt_kernels tstt_kernels_scalar;

static unsigned long long rs = 88172645463325252ull;
static double urand(void) { /* xorshift64, [0, 1) */
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (double)(rs >> 11) / 9007199254740992.0;
}
static float frand(float a) { return (float)((2 * urand() - 1) * a); }
static int8_t irand(void) { return (int8_t)((int)(urand() * 255) - 127); }

static int fails = 0, checks = 0;
static void check(int ok, const char *tab, const char *what) {
    checks++;
    if (!ok) { fails++; printf("FAIL [%s] %s\n", tab, what); }
}

static void t_gemm_f32(const tstt_kernels *k) {
    static const int Ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 33}, Ns[] = {1, 3, 4, 5, 8, 17, 21, 37}, Ks[] = {4, 8, 12, 44, 176};
    char what[128];
    for (unsigned a = 0; a < 10; a++)
        for (unsigned b = 0; b < 8; b++)
            for (unsigned c = 0; c < 5; c++)
                for (int hb = 0; hb < 2; hb++) {
                    const int M = Ms[a], N = Ns[b], K = Ks[c];
                    float *X = malloc(sizeof(float) * M * K), *W = malloc(sizeof(float) * N * K), *bias = malloc(sizeof(float) * N);
                    float *Y = malloc(sizeof(float) * M * N);
                    for (int i = 0; i < M * K; i++) X[i] = frand(2);
                    for (int i = 0; i < N * K; i++) W[i] = frand(1);
                    for (int i = 0; i < N; i++) bias[i] = frand(1);
                    mat_t w = {N, K, 0, W, NULL, NULL, NULL, NULL};
                    k->gemm_f32(&w, hb ? bias : NULL, X, M, Y, 0, N);
                    double worst = 0;
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++) {
                            double s = hb ? bias[n] : 0, mag = fabs(s);
                            for (int j = 0; j < K; j++) s += (double)X[m * K + j] * W[n * K + j], mag += fabs((double)X[m * K + j] * W[n * K + j]);
                            double e = fabs(Y[m * N + n] - s) / (mag + 1e-30);
                            worst = e > worst ? e : worst;
                        }
                    snprintf(what, sizeof what, "gemm_f32 M=%d N=%d K=%d bias=%d rel err %.2e", M, N, K, hb, worst);
                    check(worst < 2e-6, k->name, what);
                    free(X); free(W); free(bias); free(Y);
                }
}

static void t_quantize(const tstt_kernels *k) {
    static const int Ks[] = {3, 16, 20, 32, 48, 176, 1584};
    char what[128];
    for (unsigned c = 0; c < 7; c++)
        for (int M = 1; M <= 5; M++) {
            const int K = Ks[c];
            float *X = malloc(sizeof(float) * M * K), xs[5];
            int8_t *q = malloc((size_t)M * K);
            for (int i = 0; i < M * K; i++) X[i] = frand(3);
            if (M == 2) for (int i = K; i < 2 * K; i++) X[i] = 0.f;                   /* all-zero row */
            if (M >= 3) { /* row 2: amax 127 -> scale 1, so x*inv lands exactly on .5 ties */
                for (int i = 0; i < K; i++) X[2 * K + i] = (float)((i % 9) - 4) + 0.5f;
                X[2 * K] = 127.f;
            }
            k->quantize_rows(X, M, K, q, xs);
            int ok = 1;
            for (int m = 0; m < M; m++) {
                float amax = 0;
                for (int i = 0; i < K; i++) amax = fmaxf(amax, fabsf(X[m * K + i]));
                const float inv = amax > 0 ? 127.f / amax : 0.f;
                if (xs[m] != amax / 127.f) ok = 0;
                for (int i = 0; i < K; i++)
                    if (q[m * K + i] != (int8_t)lrintf(X[m * K + i] * inv)) ok = 0;
            }
            snprintf(what, sizeof what, "quantize_rows M=%d K=%d exact vs lrintf", M, K);
            check(ok, k->name, what);
            /* the unsigned variant (gemm_q8u input): the same bytes ^ 0x80, the same scales */
            int8_t *qu = malloc((size_t)M * K);
            float xsu[5];
            k->quantize_rows_u8(X, M, K, qu, xsu);
            ok = memcmp(xs, xsu, sizeof(float) * M) == 0;
            for (int i = 0; i < M * K; i++)
                if ((uint8_t)qu[i] != ((uint8_t)q[i] ^ 0x80)) ok = 0;
            snprintf(what, sizeof what, "quantize_rows_u8 M=%d K=%d == quantize_rows ^ 0x80", M, K);
            check(ok, k->name, what);
            free(X); free(q); free(qu);
        }
}

/* gemm_q8u (AVX-VNNI unsigned activations): run on X + 128 with the row sums, compare with gemm_q8's Y bit for bit,
 * whole and in 16-aligned column pieces. W->wsum is filled here (temporarily). */
static int q8u_same(const tstt_kernels *k, mat_t *w, const float *bias, const int8_t *X, const float *xs, int M, const float *Y) {
    const int N = w->N, K = w->K;
    int32_t *sum = malloc(sizeof(int32_t) * N);
    uint8_t *Xu = malloc((size_t)M * K);
    float *Yu = malloc(sizeof(float) * M * N);
    tstt_row_sums(w->q, N, K, sum);
    for (int i = 0; i < M * K; i++) Xu[i] = (uint8_t)(X[i] ^ 0x80);
    w->wsum = sum;
    k->gemm_q8u(w, bias, Xu, xs, M, Yu, 0, N);
    int ok = memcmp(Y, Yu, sizeof(float) * M * N) == 0;
    for (int i = 0; i < M * N; i++) Yu[i] = NAN;
    for (int n0 = 0; n0 < N; n0 += 16) k->gemm_q8u(w, bias, Xu, xs, M, Yu, n0, n0 + 16 < N ? n0 + 16 : N);
    ok &= memcmp(Y, Yu, sizeof(float) * M * N) == 0;
    w->wsum = NULL;
    free(sum); free(Xu); free(Yu);
    return ok;
}

static void t_gemm_q8(const tstt_kernels *k) {
    static const int Ms[] = {1, 2, 3, 4, 5, 6, 7, 9, 33}, Ns[] = {1, 3, 4, 5, 17, 21, 37}, Ks[] = {16, 32, 48, 176, 1024};
    char what[160];
    for (unsigned a = 0; a < 9; a++)
        for (unsigned b = 0; b < 7; b++)
            for (unsigned c = 0; c < 5; c++)
                for (int gsel = 0; gsel < 3; gsel++) {
                    const int M = Ms[a], N = Ns[b], K = Ks[c];
                    const int G = gsel == 0 ? K : gsel == 1 ? 16 : 32;
                    if (K % G) continue;
                    const int NG = K / G;
                    int8_t *X = malloc((size_t)M * K), *W = malloc((size_t)N * K);
                    float *ws = malloc(sizeof(float) * N * NG), *xs = malloc(sizeof(float) * M), *Y = malloc(sizeof(float) * M * N);
                    float *bias = malloc(sizeof(float) * N);
                    for (int i = 0; i < M * K; i++) X[i] = irand();
                    for (int i = 0; i < N * K; i++) W[i] = irand();
                    /* 1) unit scales, no bias: exact integer result */
                    for (int i = 0; i < N * NG; i++) ws[i] = 1.f;
                    for (int i = 0; i < M; i++) xs[i] = 1.f;
                    mat_t w = {N, K, G, NULL, W, ws, NULL, NULL};
                    k->gemm_q8(&w, NULL, X, xs, M, Y, 0, N);
                    int ok = 1;
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++) {
                            long s = 0;
                            for (int j = 0; j < K; j++) s += (long)X[m * K + j] * W[n * K + j];
                            if (Y[m * N + n] != (float)s) ok = 0;
                        }
                    snprintf(what, sizeof what, "gemm_q8 M=%d N=%d K=%d G=%d integer part exact", M, N, K, G);
                    check(ok, k->name, what);
                    if (G == K && k->gemm_q8u) check(q8u_same(k, &w, NULL, X, xs, M, Y), k->name, "gemm_q8u == gemm_q8 (integer)");
                    /* 2) real scales + bias: tolerance */
                    for (int i = 0; i < N * NG; i++) ws[i] = (float)(0.001 + urand() * 0.01);
                    for (int i = 0; i < M; i++) xs[i] = (float)(0.01 + urand());
                    for (int i = 0; i < N; i++) bias[i] = frand(1);
                    k->gemm_q8(&w, bias, X, xs, M, Y, 0, N);
                    double worst = 0;
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++) {
                            double s = 0, mag = 0;
                            for (int j = 0; j < K; j++) {
                                const double p = (double)X[m * K + j] * W[n * K + j] * ws[n * NG + j / G];
                                s += p; mag += fabs(p);
                            }
                            s = s * xs[m] + bias[n];
                            mag = mag * xs[m] + fabs(bias[n]);
                            const double e = fabs(Y[m * N + n] - s) / (mag + 1e-30);
                            worst = e > worst ? e : worst;
                        }
                    snprintf(what, sizeof what, "gemm_q8 M=%d N=%d K=%d G=%d scaled rel err %.2e", M, N, K, G, worst);
                    check(worst < 2e-6, k->name, what);
                    if (G == K && k->gemm_q8u) check(q8u_same(k, &w, bias, X, xs, M, Y), k->name, "gemm_q8u == gemm_q8 (scales, bias)");
                    free(X); free(W); free(ws); free(xs); free(Y); free(bias);
                }
}

/* silu / glu: SIMD exp must equal the table's own scalar exp bit for bit */
static void t_exp_paths(const tstt_kernels *k) {
    const int n = 1 << 18;
    float *a = malloc(sizeof(float) * n), *one = malloc(sizeof(float) * 2), *g = malloc(sizeof(float) * 16), *go = malloc(sizeof(float) * 8);
    for (int i = 0; i < n; i++) a[i] = -100.f + 200.f * i / n; /* dense sweep, crosses the -87/88 clamps */
    a[0] = 0.f; a[1] = -0.f; a[2] = 1e-30f; a[3] = -1e-30f; a[4] = NAN; a[5] = INFINITY; a[6] = -INFINITY; a[7] = 0.5f;
    float *v = malloc(sizeof(float) * n);
    memcpy(v, a, sizeof(float) * n);
    k->silu(v, n); /* vector body (n % 8 == 0) */
    int ok = 1, okg = 1;
    double worst = 0;
    for (int i = 0; i < n; i++) {
        one[0] = a[i];
        k->silu(one, 1); /* scalar tail */
        if (memcmp(&one[0], &v[i], 4) != 0 && !(isnan(one[0]) && isnan(v[i]))) ok = 0;
        if (i >= 8 && fabs(a[i]) < 80) {
            const double r = a[i] / (1 + exp(-(double)a[i]));
            const double e = fabs(v[i] - r) / (fabs(r) + 1e-30);
            if (fabs(r) > 1e-30) worst = e > worst ? e : worst;
        }
        /* glu: d = 8 (vector, 8 or 4 lanes) against d = 1 (scalar) on gate = a[i] */
        if (i % 8 == 0 && i + 8 <= n) {
            for (int j = 0; j < 8; j++) g[j] = 1.f + j, g[8 + j] = a[i + j];
            k->glu(g, 1, 8, go);
            for (int j = 0; j < 8; j++) {
                float g1[2] = {1.f + j, a[i + j]}, o1;
                k->glu(g1, 1, 1, &o1);
                if (memcmp(&o1, &go[j], 4) != 0 && !(isnan(o1) && isnan(go[j]))) okg = 0;
            }
        }
    }
    check(ok, k->name, "silu: SIMD exp bit-identical to scalar exp (dense sweep + specials)");
    check(okg, k->name, "glu: SIMD exp bit-identical to scalar exp");
    char what[96];
    snprintf(what, sizeof what, "silu vs double reference, rel err %.2e", worst);
    check(worst < 1e-6, k->name, what);
    free(a); free(one); free(v); free(g); free(go);
}

static void t_softmax(const tstt_kernels *k) {
    static const int Ts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 40, 100, 1001};
    char what[96];
    for (unsigned c = 0; c < 14; c++) {
        const int T = Ts[c];
        float *s = malloc(sizeof(float) * T), *b = malloc(sizeof(float) * T), *a = malloc(sizeof(float) * T);
        for (int j = 0; j < T; j++) s[j] = frand(10), b[j] = frand(10);
        k->softmax_add(s, b, a, T);
        double mx = -1e300, sum = 0, worst = 0;
        for (int j = 0; j < T; j++) mx = fmax(mx, (double)s[j] + b[j]);
        for (int j = 0; j < T; j++) sum += exp((double)s[j] + b[j] - mx);
        for (int j = 0; j < T; j++) {
            const double r = exp((double)s[j] + b[j] - mx) / sum;
            worst = fmax(worst, fabs(a[j] - r) / (r + 1e-30));
        }
        snprintf(what, sizeof what, "softmax_add T=%d rel err %.2e", T, worst);
        check(worst < 1e-5, k->name, what); /* dominated by rounding s+b to float (|s+b| <= 20) */
        free(s); free(b); free(a);
    }
}

static void t_layernorm(const tstt_kernels *k) {
    static const int Ds[] = {4, 6, 12, 16, 20, 176};
    char what[96];
    for (unsigned c = 0; c < 6; c++)
        for (int hg = 0; hg < 2; hg++) {
            const int D = Ds[c], M = 3;
            float *x = malloc(sizeof(float) * M * D), *o = malloc(sizeof(float) * M * D), *g = malloc(sizeof(float) * D), *b = malloc(sizeof(float) * D);
            for (int i = 0; i < M * D; i++) x[i] = frand(5) + 3;
            for (int i = 0; i < D; i++) g[i] = frand(2), b[i] = frand(1);
            k->layernorm(x, M, D, hg ? g : NULL, hg ? b : NULL, o);
            double worst = 0;
            for (int m = 0; m < M; m++) {
                double mean = 0, var = 0;
                for (int i = 0; i < D; i++) mean += x[m * D + i];
                mean /= D;
                for (int i = 0; i < D; i++) var += (x[m * D + i] - mean) * (x[m * D + i] - mean);
                const double inv = 1 / sqrt(var / D + 1e-5);
                for (int i = 0; i < D; i++) {
                    const double r = hg ? (x[m * D + i] - mean) * inv * g[i] + b[i] : (x[m * D + i] - mean) * inv;
                    worst = fmax(worst, fabs(o[m * D + i] - r));
                }
            }
            snprintf(what, sizeof what, "layernorm D=%d affine=%d abs err %.2e", D, hg, worst);
            check(worst < 1e-5, k->name, what);
            free(x); free(o); free(g); free(b);
        }
}

static void t_dwconv(const tstt_kernels *k) {
    static const int Ts[] = {1, 2, 5, 40}, Ks[] = {1, 3, 31}, Cs[] = {4, 8, 36, 176};
    char what[96];
    for (unsigned a = 0; a < 4; a++)
        for (unsigned bb = 0; bb < 3; bb++)
            for (unsigned c = 0; c < 4; c++) {
                const int T = Ts[a], K = Ks[bb], C = Cs[c], pad = (K - 1) / 2;
                float *x = malloc(sizeof(float) * T * C), *w = malloc(sizeof(float) * K * C), *b = malloc(sizeof(float) * C);
                float *o = malloc(sizeof(float) * T * C);
                for (int i = 0; i < T * C; i++) x[i] = frand(2);
                for (int i = 0; i < K * C; i++) w[i] = frand(1);
                for (int i = 0; i < C; i++) b[i] = frand(1);
                k->dwconv(x, T, C, K, w, b, o, 0, T / 2);
                k->dwconv(x, T, C, K, w, b, o, T / 2, T); /* two row ranges */
                double worst = 0;
                for (int t = 0; t < T; t++)
                    for (int ch = 0; ch < C; ch++) {
                        double s = b[ch], mag = fabs(b[ch]);
                        for (int j = 0; j < K; j++) {
                            const int ti = t + j - pad;
                            if (ti < 0 || ti >= T) continue;
                            s += (double)w[j * C + ch] * x[ti * C + ch];
                            mag += fabs((double)w[j * C + ch] * x[ti * C + ch]);
                        }
                        worst = fmax(worst, fabs(o[t * C + ch] - s) / (mag + 1e-30));
                    }
                snprintf(what, sizeof what, "dwconv T=%d K=%d C=%d rel err %.2e", T, K, C, worst);
                check(worst < 2e-6, k->name, what);
                free(x); free(w); free(b); free(o);
            }
}

/* Subsampling convolutions: bit-exact against the loops model.c used to run (same expressions, so the same
 * contraction: fused on arm64, mul then add on x86), including channel counts that are not a multiple of 8. */
static void t_subconv(const tstt_kernels *k) {
    static const int Cs[] = {4, 12, 40, 256};
    char what[128];
    for (unsigned ci = 0; ci < sizeof Cs / sizeof *Cs; ci++) {
        const int C = Cs[ci], T = 7, F0 = 80, F1 = (F0 - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1;
        float *mel = malloc(sizeof(float) * T * F0), *w = malloc(sizeof(float) * 9 * C), *b = malloc(sizeof(float) * C);
        float *o = malloc(sizeof(float) * F1 * C), *r = malloc(sizeof(float) * F1 * C);
        float *in = malloc(sizeof(float) * 3 * F1 * C), *od = malloc(sizeof(float) * F2 * C), *rd = malloc(sizeof(float) * F2 * C);
        for (int i = 0; i < T * F0; i++) mel[i] = frand(3);
        for (int i = 0; i < 9 * C; i++) w[i] = frand(1);
        for (int i = 0; i < C; i++) b[i] = frand(1);
        for (int i = 0; i < 3 * F1 * C; i++) in[i] = frand(2);
        int ok = 1;
        for (int i = 0; i < 2 * ((T + 1) / 2 + 1); i++) { /* includes the first and last row (padding taps) */
            const int t = i / 2, relu = i % 2;
            k->conv0(mel, T, F0, t, C, w, b, relu, o);
            for (int f = 0; f < F1; f++) {
                float *q = r + (size_t)f * C;
                for (int c = 0; c < C; c++) q[c] = b[c];
                for (int kh = 0; kh < 3; kh++) {
                    const int ti = 2 * t - 1 + kh;
                    if (ti < 0 || ti >= T) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        const int fi = 2 * f - 1 + kw;
                        if (fi < 0 || fi >= F0) continue;
                        const float v = mel[(size_t)ti * F0 + fi];
                        for (int c = 0; c < C; c++) q[c] += w[(kh * 3 + kw) * C + c] * v;
                    }
                }
                for (int c = 0; relu && c < C; c++) q[c] = q[c] > 0.f ? q[c] : 0.f;
            }
            if (memcmp(o, r, sizeof(float) * F1 * C)) ok = 0;
        }
        snprintf(what, sizeof what, "conv0 C=%d bit-exact", C);
        check(ok, k->name, what);
        k->dw3x3s2(in, F1, F2, C, w, b, od);
        for (int f = 0; f < F2; f++) {
            float *q = rd + (size_t)f * C;
            for (int c = 0; c < C; c++) q[c] = b[c];
            for (int kh = 0; kh < 3; kh++)
                for (int kw = 0; kw < 3; kw++) {
                    const int fi = 2 * f - 1 + kw;
                    if (fi < 0 || fi >= F1) continue;
                    for (int c = 0; c < C; c++) q[c] = TSTT_FMAF(w[(kh * 3 + kw) * C + c], in[((size_t)kh * F1 + fi) * C + c], q[c]);
                }
        }
        snprintf(what, sizeof what, "dw3x3s2 C=%d bit-exact", C);
        check(memcmp(od, rd, sizeof(float) * F2 * C) == 0, k->name, what);
        free(mel); free(w); free(b); free(o); free(r); free(in); free(od); free(rd);
    }
}

/* int4 -> per-channel int8 row conversion (load time): bit-exact against the scalar formula, for group sizes 16..K */
static void t_q4_row(const tstt_kernels *k) {
    static const int Gs[] = {16, 32, 64, 176};
    const int K = 176 * 4;
    uint8_t *p = malloc(K / 2);
    int8_t *q = malloc(K), *r = malloc(K);
    float sg[44];
    int ok = 1;
    for (int trial = 0; trial < 40; trial++)
        for (unsigned gi = 0; gi < sizeof Gs / sizeof *Gs; gi++) {
            const int G = Gs[gi], NG = K / G;
            for (int i = 0; i < K / 2; i++) p[i] = (uint8_t)(urand() * 256);
            for (int g = 0; g < NG; g++) sg[g] = (float)((urand() - 0.5) * 0.02);
            if (trial == 0) for (int g = 0; g < NG; g++) sg[g] = 0.f;     /* all-zero row */
            if (trial == 1) for (int g = 0; g < NG; g++) sg[g] = 1.f / 64; /* exact .5 ties */
            float amax = 0.f;
            for (int g = 0; g < NG; g++)
                for (int i = g * G; i < (g + 1) * G; i++) {
                    const int v = (i & 1) ? p[i / 2] >> 4 : p[i / 2] & 15, qv = v < 8 ? v : v - 16;
                    const float a = fabsf((float)qv * sg[g]);
                    amax = a > amax ? a : amax;
                }
            const float inv = amax > 0 ? 127.f / amax : 0.f;
            for (int i = 0; i < K; i++) {
                const int v = (i & 1) ? p[i / 2] >> 4 : p[i / 2] & 15, qv = v < 8 ? v : v - 16;
                const long x = lrintf((float)qv * sg[i / G] * inv);
                r[i] = (int8_t)(x > 127 ? 127 : x < -127 ? -127 : x);
            }
            const float am = k->q4_row(p, sg, K, G, q);
            if (am != amax || memcmp(q, r, K)) ok = 0;
        }
    check(ok, k->name, "q4_row bit-exact (G = 16..176, zero row, ties)");
    free(p); free(q); free(r);
}

/* Batch and split invariance (streaming / threading contract): for the model's matrix shapes, every row of an M = 1..8
 * call and every column range [n0, n1) with n0 a multiple of 16 must equal the same entries of one M = 64 full-width
 * call, bit for bit, for f32 and per-channel int8. */
static void t_invariance(const tstt_kernels *k) {
    static const int shapes[][2] = {{704, 176}, {176, 704}, {176, 1584}, {1025, 176}, {37, 48}};
    const int MB = 64;
    char what[160];
    for (unsigned s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        float *X = malloc(sizeof(float) * MB * K), *W = malloc(sizeof(float) * N * K), *bias = malloc(sizeof(float) * N);
        float *ws = malloc(sizeof(float) * N), *xs = malloc(sizeof(float) * MB);
        float *Yb = malloc(sizeof(float) * MB * N), *Yq = malloc(sizeof(float) * MB * N), *Y = malloc(sizeof(float) * MB * N);
        int8_t *Xq = malloc((size_t)MB * K), *Wq = malloc((size_t)N * K);
        for (int i = 0; i < MB * K; i++) X[i] = frand(2), Xq[i] = irand();
        for (int i = 0; i < N * K; i++) W[i] = frand(1), Wq[i] = irand();
        for (int i = 0; i < N; i++) bias[i] = frand(1), ws[i] = (float)(0.001 + urand() * 0.01);
        for (int i = 0; i < MB; i++) xs[i] = (float)(0.01 + urand());
        mat_t wf = {N, K, 0, W, NULL, NULL, NULL, NULL}, wq = {N, K, K, NULL, Wq, ws, NULL, NULL};
        k->gemm_f32(&wf, bias, X, MB, Yb, 0, N);
        k->gemm_q8(&wq, bias, Xq, xs, MB, Yq, 0, N);
        int okf = 1, okq = 1;
        for (int M = 1; M <= 8; M++)
            for (int r0 = 0; r0 + M <= MB; r0 += 13) { /* rows r0 .. r0+M-1 as their own batch */
                k->gemm_f32(&wf, bias, X + (size_t)r0 * K, M, Y, 0, N);
                if (memcmp(Y, Yb + (size_t)r0 * N, sizeof(float) * M * N)) okf = 0;
                k->gemm_q8(&wq, bias, Xq + (size_t)r0 * K, xs + r0, M, Y, 0, N);
                if (memcmp(Y, Yq + (size_t)r0 * N, sizeof(float) * M * N)) okq = 0;
            }
        for (int M = 1; M <= 9; M += 4) /* column split at multiples of 16, every piece computed alone */
            for (int step = 16; step <= 64; step += 48) {
                for (int i = 0; i < M * N; i++) Y[i] = NAN;
                for (int n0 = 0; n0 < N; n0 += step) k->gemm_f32(&wf, bias, X, M, Y, n0, n0 + step < N ? n0 + step : N);
                if (memcmp(Y, Yb, sizeof(float) * M * N)) okf = 0;
                for (int n0 = 0; n0 < N; n0 += step) k->gemm_q8(&wq, bias, Xq, xs, M, Y, n0, n0 + step < N ? n0 + step : N);
                if (memcmp(Y, Yq, sizeof(float) * M * N)) okq = 0;
            }
        snprintf(what, sizeof what, "gemm_f32 %dx%d: rows of M=1..8 calls and 16-aligned column splits == M=64 call", N, K);
        check(okf, k->name, what);
        snprintf(what, sizeof what, "gemm_q8 %dx%d: rows of M=1..8 calls and 16-aligned column splits == M=64 call", N, K);
        check(okq, k->name, what);
        if (k->gemm_q8u) { /* every row block of the u8 kernel (3x4 / 2x6 / 1x8 tiles) against the M=64 gemm_q8 call */
            int oku = 1;
            for (int M = 1; M <= 8; M++)
                for (int r0 = 0; r0 + M <= MB; r0 += 13) oku &= q8u_same(k, &wq, bias, Xq + (size_t)r0 * K, xs + r0, M, Yq + (size_t)r0 * N);
            oku &= q8u_same(k, &wq, bias, Xq, xs, MB, Yq);
            snprintf(what, sizeof what, "gemm_q8u %dx%d: M=1..8 and M=64, whole and 16-column pieces == gemm_q8", N, K);
            check(oku, k->name, what);
        }
        free(X); free(W); free(bias); free(ws); free(xs); free(Yb); free(Yq); free(Y); free(Xq); free(Wq);
    }
}

/* f16 GEMM (tables with FP16 arithmetic): against a double reference on the f16-rounded operands (relative to
 * sum |x w|: f16 accumulation over 16 products per lane), and the same batch / column-split invariance, bit for bit. */
static void t_gemm_f16(const tstt_kernels *k) {
#if defined(__aarch64__) /* f16 GEMMs exist only in arm64 tables; __fp16 widens the f16 operands for the reference */
    if (!k->gemm_f16) return;
    static const int Ms[] = {1, 2, 3, 4, 5, 7, 9, 33}, Ns[] = {1, 3, 4, 5, 17, 21, 37}, Ks[] = {8, 16, 48, 176, 520};
    char what[160];
    for (unsigned a = 0; a < 8; a++)
        for (unsigned b = 0; b < 7; b++)
            for (unsigned c = 0; c < 5; c++) {
                const int M = Ms[a], N = Ns[b], K = Ks[c];
                float *X = malloc(sizeof(float) * M * K), *W = malloc(sizeof(float) * N * K), *bias = malloc(sizeof(float) * N);
                float *Y = malloc(sizeof(float) * M * N), *Xr = malloc(sizeof(float) * M * K), *Wr = malloc(sizeof(float) * N * K);
                uint16_t *Xh = malloc(2 * (size_t)M * K), *Wh = malloc(2 * (size_t)N * K);
                for (int i = 0; i < M * K; i++) X[i] = frand(2);
                for (int i = 0; i < N * K; i++) W[i] = frand(1);
                for (int i = 0; i < N; i++) bias[i] = frand(1);
                k->to_f16(X, M * K, Xh);
                k->to_f16(W, N * K, Wh);
                for (int i = 0; i < M * K; i++) Xr[i] = (float)((const __fp16 *)Xh)[i];
                for (int i = 0; i < N * K; i++) Wr[i] = (float)((const __fp16 *)Wh)[i];
                mat_t w = {N, K, 0, NULL, NULL, NULL, Wh, NULL};
                k->gemm_f16(&w, bias, Xh, M, Y, 0, N);
                double worst = 0;
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++) {
                        double s = bias[n], mag = fabs(s);
                        for (int j = 0; j < K; j++) s += (double)Xr[m * K + j] * Wr[n * K + j], mag += fabs((double)Xr[m * K + j] * Wr[n * K + j]);
                        double e = fabs(Y[m * N + n] - s) / (mag + 1e-30);
                        worst = e > worst ? e : worst;
                    }
                snprintf(what, sizeof what, "gemm_f16 M=%d N=%d K=%d rel err %.2e", M, N, K, worst);
                check(worst < 4e-3, k->name, what);
                free(X); free(W); free(bias); free(Y); free(Xr); free(Wr); free(Xh); free(Wh);
            }
    static const int shapes[][2] = {{2048, 512}, {512, 2048}, {1030, 640}, {37, 48}};
    const int MB = 64;
    for (unsigned s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        float *X = malloc(sizeof(float) * MB * K), *W = malloc(sizeof(float) * N * K), *bias = malloc(sizeof(float) * N);
        float *Yb = malloc(sizeof(float) * MB * N), *Y = malloc(sizeof(float) * MB * N);
        uint16_t *Xh = malloc(2 * (size_t)MB * K), *Wh = malloc(2 * (size_t)N * K);
        for (int i = 0; i < MB * K; i++) X[i] = frand(2);
        for (int i = 0; i < N * K; i++) W[i] = frand(1);
        for (int i = 0; i < N; i++) bias[i] = frand(1);
        k->to_f16(X, MB * K, Xh);
        k->to_f16(W, N * K, Wh);
        mat_t w = {N, K, 0, NULL, NULL, NULL, Wh, NULL};
        k->gemm_f16(&w, bias, Xh, MB, Yb, 0, N);
        int ok = 1;
        for (int M = 1; M <= 8; M++)
            for (int r0 = 0; r0 + M <= MB; r0 += 13) {
                k->gemm_f16(&w, bias, Xh + (size_t)r0 * K, M, Y, 0, N);
                if (memcmp(Y, Yb + (size_t)r0 * N, sizeof(float) * M * N)) ok = 0;
            }
        for (int M = 1; M <= 9; M += 4)
            for (int step = 16; step <= 64; step += 48) {
                for (int i = 0; i < M * N; i++) Y[i] = NAN;
                for (int n0 = 0; n0 < N; n0 += step) k->gemm_f16(&w, bias, Xh, M, Y, n0, n0 + step < N ? n0 + step : N);
                if (memcmp(Y, Yb, sizeof(float) * M * N)) ok = 0;
            }
        snprintf(what, sizeof what, "gemm_f16 %dx%d: rows of M=1..8 calls and 16-aligned column splits == M=64 call", N, K);
        check(ok, k->name, what);
        free(X); free(W); free(bias); free(Yb); free(Y); free(Xh); free(Wh);
    }
    float big[8] = {1e6f, -1e6f, 65504.f, -65520.f, 0.5f, -0.f, 1e-8f, 70000.f};
    uint16_t hb[8];
    k->to_f16(big, 8, hb);
    int okc = 1;
    for (int i = 0; i < 8; i++) okc &= isfinite((float)((const __fp16 *)hb)[i]);
    check(okc, k->name, "to_f16 clamps to +-65504 (no inf)");
#else
    if (k->gemm_f16) check(0, k->name, "unexpected f16 GEMM outside arm64");
#endif
}

static void t_add(const tstt_kernels *k) {
    float x[44], y[44], r[44];
    for (int i = 0; i < 44; i++) x[i] = frand(3), y[i] = frand(3), r[i] = x[i] + y[i];
    k->add(x, y, 44);
    check(memcmp(x, r, sizeof x) == 0, k->name, "add exact");
}

/* f32 GEMM: tables built with the same FMA availability sum in the same order, so they should agree bit for bit
 * with the scalar reference table; report (not fail) if a table differs, since FMA-less builds round differently. */
/* LSTM cell (TDT --fast-lstm): against double-precision sigmoid / tanh; H = 37 covers the 8-, 4-lane and scalar paths */
static void t_lstm(const tstt_kernels *k) {
    enum { H = 37 };
    float g[4 * H], c[H], h[H], c0[H];
    double worst = 0;
    for (int rep = 0; rep < 50; rep++) {
        for (int i = 0; i < 4 * H; i++) g[i] = frand(rep < 25 ? 6 : 60);
        for (int i = 0; i < H; i++) c[i] = c0[i] = frand(3);
        k->lstm_cell(g, c, h, H);
        for (int j = 0; j < H; j++) {
            const double sg = 1 / (1 + exp(-(double)g[j])), sf = 1 / (1 + exp(-(double)g[H + j])), tg = tanh((double)g[2 * H + j]);
            const double so = 1 / (1 + exp(-(double)g[3 * H + j])), cr = sf * c0[j] + sg * tg, hr = so * tanh(cr);
            const double e = fabs(c[j] - cr) + fabs(h[j] - hr);
            worst = e > worst ? e : worst;
        }
    }
    char what[96];
    snprintf(what, sizeof what, "lstm_cell abs err %.2e", worst);
    check(worst < 2e-6, k->name, what);
}

/* GELU: SIMD lanes bit-identical to the scalar tail, and close to x Phi(x) in double precision */
static void t_gelu(const tstt_kernels *k) {
    if (!k->gelu) return;
    enum { N = 1 << 18 };
    float *a = malloc(sizeof(float) * N), *v = malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) a[i] = -12.f + 24.f * i / N;
    a[0] = 0.f; a[1] = -0.f; a[2] = 1e-30f; a[3] = -1e-30f; a[4] = 1e30f; a[5] = -1e30f; a[6] = NAN; a[7] = 5.6f; a[8] = -5.6f;
    memcpy(v, a, sizeof(float) * N);
    k->gelu(v, N);
    int ok = 1;
    double worst = 0;
    for (int i = 0; i < N; i++) {
        float one = a[i];
        k->gelu(&one, 1);
        if (memcmp(&one, &v[i], 4) != 0 && !(isnan(one) && isnan(v[i]))) ok = 0;
        if (i > 8) {
            const double e = fabs(v[i] - 0.5 * a[i] * erfc(-a[i] / sqrt(2.0)));
            worst = e > worst ? e : worst;
        }
    }
    check(ok, k->name, "gelu: SIMD bit-identical to scalar (dense sweep + specials)");
    check(fabsf(v[4] / 1e30f - 1.f) < 1e-6f && fabsf(v[2] - 5e-31f) < 1e-33f && isnan(v[6]), k->name, "gelu specials");
    char what[96];
    snprintf(what, sizeof what, "gelu vs double x*Phi(x), abs err %.2e", worst);
    check(worst < 1.5e-6, k->name, what);
    free(a); free(v);
}

/* packed f32 GEMM (attention): against double precision, and the same bits whatever the number of rows */
static void t_packed(const tstt_kernels *k) {
    if (!k->gemm_packed) return;
    static const int Ks[] = {1, 7, 64, 300}, Ns[] = {16, 48, 64, 112}, Ms[] = {1, 2, 5, 6, 7, 12, 37};
    int ok = 1, same = 1;
    for (int ik = 0; ik < 4; ik++)
        for (int in = 0; in < 4; in++)
            for (int im = 0; im < 7; im++) {
                const int K = Ks[ik], N = Ns[in], M = Ms[im], ldx = K + 3, ldy = N + 5;
                float *P = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * M * ldx), *Y = malloc(sizeof(float) * M * ldy);
                float *y1 = malloc(sizeof(float) * N);
                for (int i = 0; i < N * K; i++) P[i] = frand(1);
                for (int i = 0; i < M * ldx; i++) X[i] = frand(1);
                for (int i = 0; i < M * ldy; i++) Y[i] = 77.f;
                k->gemm_packed(P, K, N, X, ldx, M, Y, ldy);
                for (int m = 0; m < M; m++) {
                    k->gemm_packed(P, K, N, X + m * ldx, ldx, 1, y1, N);
                    if (memcmp(y1, Y + m * ldy, sizeof(float) * N)) same = 0;
                    for (int n = 0; n < N; n++) {
                        double r = 0;
                        for (int q = 0; q < K; q++) r += (double)X[m * ldx + q] * P[(n / 16 * K + q) * 16 + n % 16];
                        if (fabs(r - Y[m * ldy + n]) > 1e-6 * (K + 4)) ok = 0;
                    }
                    for (int n = N; n < ldy; n++) if (Y[m * ldy + n] != 77.f) ok = 0; /* nothing written past N */
                }
                free(P); free(X); free(Y); free(y1);
            }
    check(ok, k->name, "gemm_packed vs double reference");
    check(same, k->name, "gemm_packed: rows independent of the batch size");
}

/* attention through cblas_sgemm (macOS arm64): on Apple M2 the same bits as gemm_packed + softmax_add for M >= 4 rows. Accelerate does
 * not promise this, and other Macs differ, so a difference is not a failure: tstt_attend_pick must then keep gemm_packed. The check is
 * that Accelerate is used exactly where it matches on Whisper's head size (dk 64). */
static void t_attend_blas(const tstt_kernels *k) {
    if (!k->gemm_packed || !tstt_attend_blas) return;
    static const int Ms[] = {4, 12, 16, 36, 48}, dks[] = {64, 80};
    enum { T = 1500, LD = 1504, D = 512 };
    int same = 1, same64 = 1;
    float *q = malloc(sizeof(float) * 48 * D), *K = malloc(sizeof(float) * 80 * LD), *V = malloc(sizeof(float) * T * D);
    float *pk = calloc(80 * LD, sizeof(float)), *pv = malloc(sizeof(float) * 80 * T), *zero = calloc(T, sizeof(float));
    float *S = malloc(sizeof(float) * 48 * LD), *a = calloc(48 * D, sizeof(float)), *b = calloc(48 * D, sizeof(float));
    for (int i = 0; i < 10; i++) {
        const int M = Ms[i % 5], dk = dks[i / 5];
        for (int j = 0; j < M * D; j++) q[j] = frand(1);
        for (int j = 0; j < dk * LD; j++) K[j] = frand(3);
        for (int j = 0; j < T * D; j++) V[j] = frand(5);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < dk; c++) pk[t / 16 * 16 * dk + 16 * c + t % 16] = K[c * LD + t], pv[c / 16 * 16 * T + 16 * t + c % 16] = V[t * D + c];
        tstt_attend_blas(k, K, LD, V, D, dk, T, q, D, M, a, D, zero, S);
        k->gemm_packed(pk, dk, LD, q, D, M, S, LD);
        for (int m = 0; m < M; m++) k->softmax_add(S + m * LD, zero, S + m * LD, T);
        k->gemm_packed(pv, T, dk, S, LD, M, b, D);
        for (int m = 0; m < M; m++) if (memcmp(a + m * D, b + m * D, sizeof(float) * dk)) same = 0, same64 &= dk != 64;
    }
    const int used = tstt_attend_pick(k) != NULL;
    if (!same) printf("info [%s] attention through Accelerate differs from gemm_packed here (dk 64: %s); Accelerate %s\n", k->name,
                      same64 ? "same" : "differs", used ? "used" : "not used");
    check(used == same64, k->name, "tstt_attend_pick: Accelerate used exactly where it matches gemm_packed");
    free(q); free(K); free(V); free(pk); free(pv); free(zero); free(S); free(a); free(b);
}

/* integer-packed operand (tstt_ipack_t): the same bits as the int8 GEMM's floats through gemm_packed */
static void t_ipack(const tstt_kernels *k) {
    if (!k->gemm_ipack) return;
    static const int Ks[] = {16, 64, 100}, Ns[] = {16, 64, 112}, Js[] = {64, 1280};
    int ok = 1;
    for (int c = 0; c < 36; c++) {
        const int K = Ks[c % 3], N = Ns[c / 3 % 3], J = Js[c / 9 % 2], values = c / 18, M = values ? K : N, R = values ? N : K; /* GEMM: [M][R] */
        int8_t *X = malloc((size_t)M * J), *W = malloc((size_t)R * J);
        float *xs = malloc(sizeof(float) * M), *ws = malloc(sizeof(float) * R), *b = malloc(sizeof(float) * R), *Y = malloc(sizeof(float) * M * R);
        float *P = malloc(sizeof(float) * K * N), *x = malloc(sizeof(float) * K), *y = malloc(sizeof(float) * N), *z = malloc(sizeof(float) * N);
        int16_t *lo = malloc(sizeof(int16_t) * K * N);
        const size_t wb = (size_t)(K + 7) / 8;
        uint8_t *wide = calloc((size_t)(N / 16) * wb, 1);
        int8_t *hi = malloc((size_t)K * N);
        uint32_t off[8], n = 0;
        for (int i = 0; i < M * J; i++) X[i] = irand();
        for (int i = 0; i < R * J; i++) W[i] = irand();
        for (int m = 0; m < M; m += 3) for (int j = 0; j < J; j += 2) X[m * J + j] = 0; /* some narrow, some wide vectors */
        for (int j = 0; j < J; j++) X[j] = 127, W[j] = (int8_t)(c % 2 ? -127 : 127); /* the largest sum */
        for (int i = 0; i < M; i++) xs[i] = 0.02f + frand(0.01f);
        for (int i = 0; i < R; i++) ws[i] = 0.002f + frand(0.001f), b[i] = frand(1);
        for (int i = 0; i < K; i++) x[i] = frand(1);
        const mat_t w = {R, J, J, NULL, W, ws, NULL, NULL};
        k->gemm_q8(&w, values ? b : NULL, X, xs, M, Y, 0, R);
        for (int p = 0; p < N / 16; p++) {
            off[p] = n;
            for (int i = 0; i < K; i++) {
                int32_t a[16];
                int wd = 0;
                for (int q = 0; q < 16; q++) {
                    const int m = values ? i : 16 * p + q, r = values ? 16 * p + q : i;
                    a[q] = 0;
                    for (int j = 0; j < J; j++) a[q] += (int32_t)X[m * J + j] * W[r * J + j];
                    P[(p * K + i) * 16 + q] = Y[m * R + r];
                    wd |= a[q] > 32767 || a[q] < -32768;
                    lo[(p * K + i) * 16 + q] = (int16_t)(uint16_t)((uint32_t)a[q] & 0xffffu);
                }
                if (wd) wide[(size_t)p * wb + (size_t)(i >> 3)] |= (uint8_t)(1u << (i & 7));
                for (int q = 0; q < 16 && wd; q++) {
                    int32_t t = (a[q] - (a[q] & 0xffff)) / 65536;
                    if (t > 127) t = 127; /* 1280 * 127 * 127 needs 25 bits: outside the format */
                    if (t < -128) t = -128;
                    if (t != (a[q] - (a[q] & 0xffff)) / 65536) P[(p * K + i) * 16 + q] = 0, a[q] = 0, lo[(p * K + i) * 16 + q] = 0, t = 0;
                    hi[n * 16 + q] = (int8_t)t;
                }
                n += (uint32_t)wd;
            }
        }
        const tstt_ipack_t ip = {lo, wide, hi, off, values ? xs : ws, values ? ws : xs, values ? b : NULL, values};
        k->gemm_packed(P, K, N, x, K, 1, y, N);
        k->gemm_ipack(&ip, K, N, x, z);
        if (values && J == 1280) { /* the zeroed entry still has its bias in the integer form */
            for (int i = 0; i < K; i++) for (int p = 0; p < N / 16; p++) for (int q = 0; q < 16; q++)
                if (P[(p * K + i) * 16 + q] == 0) P[(p * K + i) * 16 + q] = b[16 * p + q];
            k->gemm_packed(P, K, N, x, K, 1, y, N);
        }
        if (memcmp(y, z, sizeof(float) * N)) ok = 0;
        if (values && K >= 32) { /* values == 2: split K into two chunks (K0 % 8 == 0), accumulate into z */
            const int K0 = 16, K1 = K - K0;
            uint32_t off1[8];
            for (int p = 0; p < N / 16; p++) {
                uint32_t w0 = 0;
                for (int i = 0; i < K0; i++) w0 += (wide[(size_t)p * wb + (size_t)(i >> 3)] >> (i & 7)) & 1u;
                off1[p] = off[p] + w0;
            }
            for (int p = 0; p < N / 16; p++) {
                const uint32_t o0 = off[p], o1 = off1[p];
                const tstt_ipack_t ip0 = {lo + (size_t)p * K * 16, wide + (size_t)p * wb, hi, &o0, xs, ws + p * 16, b + p * 16, 1};
                const tstt_ipack_t ip1 = {lo + ((size_t)p * K + K0) * 16, wide + (size_t)p * wb + (size_t)(K0 / 8), hi, &o1, xs + K0, ws + p * 16, b + p * 16, 2};
                k->gemm_ipack(&ip0, K0, 16, x, z + p * 16);
                k->gemm_ipack(&ip1, K1, 16, x + K0, z + p * 16);
            }
            if (memcmp(y, z, sizeof(float) * N)) ok = 0;
        }
        free(X); free(W); free(xs); free(ws); free(b); free(Y); free(P); free(x); free(y); free(z); free(lo); free(wide); free(hi);
    }
    check(ok, k->name, "gemm_ipack: bit-identical to gemm_q8 + gemm_packed");
}

static void t_cross(const tstt_kernels *k) {
    if (k == &tstt_kernels_scalar) return;
    const int M = 9, N = 13, K = 176;
    float *X = malloc(sizeof(float) * M * K), *W = malloc(sizeof(float) * N * K), *Y0 = malloc(sizeof(float) * M * N), *Y1 = malloc(sizeof(float) * M * N);
    for (int i = 0; i < M * K; i++) X[i] = frand(1);
    for (int i = 0; i < N * K; i++) W[i] = frand(1);
    mat_t w = {N, K, 0, W, NULL, NULL, NULL, NULL};
    tstt_kernels_scalar.gemm_f32(&w, NULL, X, M, Y0, 0, N);
    k->gemm_f32(&w, NULL, X, M, Y1, 0, N);
    printf("info [%s] f32 GEMM %s the scalar table\n", k->name, memcmp(Y0, Y1, sizeof(float) * M * N) ? "differs (rounding) from" : "is bit-identical to");
    free(X); free(W); free(Y0); free(Y1);
}

int main(void) {
    const tstt_kernels *tabs[8];
    int n = 0;
    tabs[n++] = &tstt_kernels_scalar;
    n += tstt_kernel_tables(tabs + n, 7);
    for (int i = 0; i < n; i++) {
        const tstt_kernels *k = tabs[i];
        const int f0 = fails;
        t_gemm_f32(k); t_quantize(k); t_gemm_q8(k); t_exp_paths(k); t_softmax(k); t_layernorm(k); t_dwconv(k); t_add(k); t_invariance(k); t_subconv(k); t_q4_row(k); t_lstm(k); t_gelu(k); t_packed(k); t_attend_blas(k); t_ipack(k);
        t_gemm_f16(k);
        t_cross(k);
        printf("%s [%s]: %s\n", fails == f0 ? "PASS" : "FAIL", k->name, fails == f0 ? "all kernel checks" : "see above");
    }
    printf("%d checks, %d failures, %d kernel tables\n", checks, fails, n);
    return fails != 0;
}
