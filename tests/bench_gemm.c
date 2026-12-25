/* GEMM microbenchmark: throughput (GMAC/s) of tstt_gemm against the number of activation rows M, for the matrix
 * shapes of the model (streaming uses M = 1..8 rows per chunk). Best of 7 timing rounds, each ~20 ms.
 *   build/bench_gemm [-t threads] [-b] [-n] [-l] [-u]   -b: baseline kernels (no dotprod / AVX2), -n: x86 AVX2 even with VNNI,
 *   -a: attention shapes (110M), -u: AVX-VNNI without the weight row sums (the AVX2 sign-trick kernel instead of gemm_q8u),
 *   -l: the shapes of the 110M FastConformer (parakeet-tdt_ctc-110m, d=512) instead of the 13M Conformer
 * Build: make build/bench_gemm (links the library, so it measures exactly what the engine runs). Without
 * -DTSTT_BENCH_THREADS it builds against the older API (tstt_gemm(k, ..., qbuf)), for before/after runs. */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#include <pthread/qos.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../src/internal.h"
#include "../src/tstt.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    int flags = 0, threads = 1, large = 0, nou8 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-b")) flags |= TSTT_FLAG_BASELINE_KERNELS;
#ifdef TSTT_FLAG_NO_VNNI
        else if (!strcmp(argv[i], "-n")) flags |= TSTT_FLAG_NO_VNNI;
#endif
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-l")) large = 1;
        else if (!strcmp(argv[i], "-u")) nou8 = 1;
        else if (!strcmp(argv[i], "-a")) large = 2;
    }
    const tstt_kernels *k = tstt_pick_kernels(flags);
#ifdef TSTT_BENCH_THREADS
    tstt_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.k = k;
    ctx.pool = tstt_pool_new(threads);
    threads = tstt_pool_size(ctx.pool);
#else
    (void)threads;
#endif
    static const int small_shapes[][2] = {{704, 176}, {176, 704}, {176, 1584}, {1025, 176}};
    static const int large_shapes[][2] = {{2048, 512}, {512, 2048}, {512, 512}, {1024, 512}, {256, 256}, {512, 2560}, {1025, 512}};
    static const int small_Ms[] = {1, 2, 3, 4, 5, 6, 8, 16, 64, 160}, large_Ms[] = {1, 4, 16, 64, 160, 400};
    /* -a: the int8 attention GEMMs of the 110M model per (head, block of 32 queries): S = (q+u) K^T [T x 64],
     * B = (q+v) P^T [T+31 x 64], O = A V [64 x Tp], for T = 200 (16 s) and 560 (45 s) */
    static const int att_shapes[][2] = {{200, 64}, {231, 64}, {64, 208}, {560, 64}, {591, 64}, {64, 560}};
    static const int att_Ms[] = {1, 8, 32};
    const int (*shapes)[2] = large == 2 ? att_shapes : large ? large_shapes : small_shapes;
    const unsigned nshapes = large == 2 ? 6 : large ? 7 : 4, nM = large == 2 ? 3 : large ? 6 : 10;
    const int *Ms = large == 2 ? att_Ms : large ? large_Ms : small_Ms;
#ifdef TSTT_BENCH_THREADS
    const int nq = k->gemm_f16 ? 3 : 2; /* f32, int8, and f16 where the table has an f16 GEMM */
#else
    const int nq = 2;
#endif
    printf("kernels=%s threads=%d   GMAC/s (f32 / int8%s) by M\n%-12s", k->name, threads, nq == 3 ? " / f16" : "", "N x K");
    for (unsigned i = 0; i < nM; i++) printf(" %11d", Ms[i]);
    printf("\n");
    srand(1);
    for (unsigned s = 0; s < nshapes; s++) {
        const int N = shapes[s][0], K = shapes[s][1], MX = large ? 400 : 160;
        float *Wf = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * MX * K), *Y = malloc(sizeof(float) * MX * N);
        float *sc = malloc(sizeof(float) * N), *bias = malloc(sizeof(float) * N);
        int8_t *Wq = malloc((size_t)N * K);
        for (int i = 0; i < N * K; i++) { Wf[i] = (rand() % 2001 - 1000) / 1000.f; Wq[i] = (int8_t)(rand() % 255 - 127); }
        for (int i = 0; i < MX * K; i++) X[i] = (rand() % 2001 - 1000) / 1000.f;
        for (int i = 0; i < N; i++) sc[i] = 0.01f, bias[i] = 0.1f;
        mat_t wf, wq, wh; /* field by field: also builds against the older mat_t (no f16 member) */
        memset(&wf, 0, sizeof wf);
        wf.N = N, wf.K = K, wf.f = Wf;
        wq = wf, wq.G = K, wq.f = NULL, wq.q = Wq, wq.s = sc;
        wh = wf;
#ifdef TSTT_BENCH_THREADS
        int32_t *wsum = malloc(sizeof(int32_t) * N); /* row sums as the loader sets them (AVX-VNNI table; -u: without) */
        tstt_row_sums(Wq, N, K, wsum);
        if (k->gemm_q8u && !nou8) wq.wsum = wsum;
        uint16_t *Wh = malloc(sizeof(uint16_t) * N * K);
        if (nq == 3) { k->to_f16(Wf, N * K, Wh); wh.f = NULL; wh.h = Wh; }
#endif
        qbuf_t qb;
        memset(&qb, 0, sizeof qb);
        char label[32];
        snprintf(label, sizeof label, "%dx%d", N, K);
        printf("%-12s", label);
        for (unsigned mi = 0; mi < nM; mi++) {
            const int M = Ms[mi];
            double best[3] = {1e9, 1e9, 1e9}, mac = (double)M * N * K;
            int reps = (int)(2e7 / mac) + 1;
            for (int t = 0; t < 7; t++)
                for (int q = 0; q < nq; q++) {
                    double t0 = now();
                    for (int r = 0; r < reps; r++)
#ifdef TSTT_BENCH_THREADS
                        tstt_gemm(&ctx, q == 2 ? &wh : q ? &wq : &wf, bias, X, M, Y);
#else
                        tstt_gemm(k, q ? &wq : &wf, bias, X, M, Y, &qb);
#endif
                    const double dt = now() - t0;
                    if (dt < best[q]) best[q] = dt;
                }
            printf(" %5.1f/%5.1f", reps * mac / best[0] / 1e9, reps * mac / best[1] / 1e9);
            if (nq == 3) printf("/%5.1f", reps * mac / best[2] / 1e9);
            fflush(stdout);
        }
        printf("\n");
        free(Wf); free(X); free(Y); free(sc); free(bias); free(Wq); free(qb.xq); free(qb.xs);
#ifdef TSTT_BENCH_THREADS
        free(Wh);
        free(wsum);
#endif
    }
#ifdef TSTT_BENCH_THREADS
    tstt_pool_free(ctx.pool);
    tstt_qbuf_free(&ctx.qb);
#endif
    return 0;
}
