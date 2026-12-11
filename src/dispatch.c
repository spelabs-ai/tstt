/* Runtime kernel selection and the GEMM entry point.
 *
 * arm64 (TSTT_DISPATCH_ARM64): tstt_kernels_neon (ARMv8.0: vmull/vpadal int8), tstt_kernels_dotprod (ARMv8.2
 *   sdot), tstt_kernels_fp16 (sdot + FP16 arithmetic: the f16 GEMM) and, when the compiler supports it,
 *   tstt_kernels_sme (Apple M4+ SME int8 GEMM). The rest of the library is built for plain ARMv8.0, so one binary
 *   runs on a Cortex-A53/A72 (Raspberry Pi 3/4) and uses sdot / f16 FMA / smopa where the CPU has them. Without FP16
 *   arithmetic, f16 weights are widened to f32 at load.
 * x86-64 (TSTT_DISPATCH_X86): tstt_kernels_vnni (AVX2+FMA+AVX-VNNI), tstt_kernels_avx2 (AVX2+FMA) and
 *   tstt_kernels_base (baseline x86-64, scalar code that the compiler may auto-vectorize with SSE2).
 * Otherwise: the single table tstt_kernels_default, built with whatever flags the compiler was given.
 *
 * TSTT_ACCELERATE (Apple, optional): f32 GEMMs go through Accelerate's cblas_sgemm (AMX / SME), int8 stays on the
 * kernel table. Off by default so the default build has no dependency at all. */
#include <stdlib.h>
#include <string.h>
#include "internal.h"
#include "tstt.h"

#ifdef TSTT_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#if defined(TSTT_DISPATCH_ARM64)
extern const tstt_kernels tstt_kernels_neon, tstt_kernels_dotprod, tstt_kernels_fp16;
#ifdef TSTT_HAVE_SME
extern const tstt_kernels tstt_kernels_sme;
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
static int cpu_has_dotprod(void) {
#if defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &n, NULL, 0) == 0 && v;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & (1UL << 20)) != 0; /* HWCAP_ASIMDDP */
#else
    return 0;
#endif
}
static int cpu_has_fp16(void) { /* FP16 vector arithmetic (FEAT_FP16) */
#if defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_FP16", &v, &n, NULL, 0) == 0 && v;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & (1UL << 10)) != 0; /* HWCAP_ASIMDHP */
#else
    return 0;
#endif
}
#ifdef TSTT_HAVE_SME
static int cpu_has_sme(void) {
#if defined(__APPLE__)
    int sme = 0, i8 = 0, svl = 0;
    size_t n = sizeof sme;
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &n, NULL, 0) != 0 || !sme) return 0;
    n = sizeof i8;
    if (sysctlbyname("hw.optional.arm.SME_I8I32", &i8, &n, NULL, 0) != 0 || !i8) return 0;
    n = sizeof svl;
    return sysctlbyname("hw.optional.arm.sme_max_svl_b", &svl, &n, NULL, 0) == 0 && svl == 64;
#else
    return 0; /* Apple-only until the SME path can be tested on Linux hardware */
#endif
}
static const tstt_kernels *const all_tables[] = {&tstt_kernels_neon, &tstt_kernels_dotprod, &tstt_kernels_fp16,
                                                 &tstt_kernels_sme};
static int supported(int i) {
    return i == 0 || (cpu_has_dotprod() && (i == 1 || (cpu_has_fp16() && (i == 2 || cpu_has_sme()))));
}
#else
static const tstt_kernels *const all_tables[] = {&tstt_kernels_neon, &tstt_kernels_dotprod, &tstt_kernels_fp16};
static int supported(int i) { return i == 0 || (cpu_has_dotprod() && (i == 1 || cpu_has_fp16())); }
#endif
const tstt_kernels *tstt_pick_kernels(int flags) {
    if ((flags & TSTT_FLAG_BASELINE_KERNELS) || !cpu_has_dotprod()) return &tstt_kernels_neon;
#ifdef TSTT_HAVE_SME
    if (!(flags & (TSTT_FLAG_NO_SME | TSTT_FLAG_NO_FP16)) && cpu_has_fp16() && cpu_has_sme())
        return &tstt_kernels_sme;
#endif
    return (!(flags & TSTT_FLAG_NO_FP16) && cpu_has_fp16()) ? &tstt_kernels_fp16 : &tstt_kernels_dotprod;
}

#elif defined(TSTT_DISPATCH_X86)
extern const tstt_kernels tstt_kernels_base, tstt_kernels_avx2, tstt_kernels_vnni;
#include <cpuid.h>
/* CPUID + XGETBV directly instead of __builtin_cpu_supports, which needs the compiler runtime's CPU model data: in
 * a static zig/musl build (the release binaries) it reports no AVX2 at all and the baseline table (~20x slower) ran. */
static int cpu_has_avx2(void) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!((c >> 27) & 1) || !((c >> 28) & 1) || !((c >> 12) & 1)) return 0; /* OSXSAVE, AVX, FMA */
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    if ((lo & 6) != 6) return 0; /* the OS saves XMM and YMM state */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b >> 5) & 1; /* AVX2 */
}
static int cpu_has_avxvnni(void) { /* AVX-VNNI (VEX-encoded vpdpbusd): CPUID.(EAX=7,ECX=1):EAX bit 4; needs AVX2 + OS YMM */
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!cpu_has_avx2() || !__get_cpuid_count(7, 1, &a, &b, &c, &d)) return 0;
    return (a >> 4) & 1;
}
static const tstt_kernels *const all_tables[] = {&tstt_kernels_base, &tstt_kernels_avx2, &tstt_kernels_vnni};
static int supported(int i) { return i == 0 || (i == 1 && cpu_has_avx2()) || (i == 2 && cpu_has_avxvnni()); }
const tstt_kernels *tstt_pick_kernels(int flags) {
    if (flags & TSTT_FLAG_BASELINE_KERNELS) return &tstt_kernels_base;
    if (!(flags & TSTT_FLAG_NO_VNNI) && cpu_has_avxvnni()) return &tstt_kernels_vnni;
    return cpu_has_avx2() ? &tstt_kernels_avx2 : &tstt_kernels_base;
}

#else
static const tstt_kernels *const all_tables[] = {&tstt_kernels_default};
static int supported(int i) { (void)i; return 1; }
const tstt_kernels *tstt_pick_kernels(int flags) { (void)flags; return &tstt_kernels_default; }
#endif

/* Every kernel table compiled into this binary that the CPU can run (used by the unit tests). */
int tstt_kernel_tables(const tstt_kernels **out, int cap) {
    int n = 0;
    for (int i = 0; i < (int)(sizeof all_tables / sizeof all_tables[0]); i++)
        if (supported(i) && n < cap) out[n++] = all_tables[i];
    return n;
}

const char *tstt_gemm_backend(void) {
#ifdef TSTT_ACCELERATE
    return " f32-gemm=accelerate";
#else
    return "";
#endif
}

int tstt_qbuf_reserve(qbuf_t *qb, int M, int K) {
    const size_t need = (size_t)M * K;
    if (need <= qb->cap && (size_t)M <= qb->cap / 16) return 0; /* xs holds cap/16 + 1 floats */
    free(qb->xq);
    free(qb->xs);
    qb->cap = need + (size_t)M * 16 + 4096;
    qb->xq = (int8_t *)malloc(qb->cap);
    qb->xs = (float *)malloc(sizeof(float) * (qb->cap / 16 + 1));
    if (!qb->xq || !qb->xs) {
        free(qb->xq);
        free(qb->xs);
        qb->xq = NULL, qb->xs = NULL, qb->cap = 0;
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ parallel helpers */
#define PAR_MIN_MACS (1 << 17) /* smallest GEMM task worth handing to another thread (~1 us of int8 work) */
#ifndef PAR_MIN_GEMV
#define PAR_MIN_GEMV (1 << 20) /* M <= 2 (decoder / streaming matvecs): below this many MACs, stay on the calling thread */
#endif

typedef struct { void (*fn)(void *, int, int); void *arg; int n, chunk; } pfor_t;
static void pfor_task(void *a, int t, int th) {
    const pfor_t *p = (const pfor_t *)a;
    const int i0 = t * p->chunk, i1 = i0 + p->chunk < p->n ? i0 + p->chunk : p->n;
    (void)th;
    p->fn(p->arg, i0, i1);
}
void tstt_parallel_for(tstt_pool *pool, int n, int align, int grain, void (*fn)(void *, int, int), void *arg) {
    const int size = tstt_pool_size(pool);
    if (n <= 0) return;
    if (size < 2 || n < 2 * grain) { fn(arg, 0, n); return; }
    int pieces = (n + grain - 1) / grain;
    if (pieces > 4 * size) pieces = 4 * size;
    int chunk = (n + pieces - 1) / pieces;
    chunk = (chunk + align - 1) / align * align;
    pfor_t p = {fn, arg, n, chunk};
    tstt_pool_run(pool, (n + chunk - 1) / chunk, pfor_task, &p);
}

void tstt_qbuf_free(qbuf_t *qb) {
    free(qb->xq);
    free(qb->xs);
    free(qb->xh);
    free(qb->xp);
    memset(qb, 0, sizeof *qb);
}

void tstt_row_sums(const int8_t *q, int N, int K, int32_t *out) {
    for (int n = 0; n < N; n++) {
        const int8_t *r = q + (size_t)n * K;
        int32_t s = 0;
        for (int k = 0; k < K; k++) s += r[k];
        out[n] = s;
    }
}

typedef struct {
    const tstt_kernels *k;
    const mat_t *W;
    const float *bias, *X;
    const qbuf_t *qb; /* int8 or f16 weights: the quantized / converted activations; NULL: f32 weights */
    int M, cols, rows; /* cols: columns per task, rows: rows per task */
    int nct;          /* column tasks per row block */
    float *Y;
    int u8;           /* int8: activations stored as x + 128 for gemm_q8u */
    float *acc;       /* optional: acc += Y over the computed columns (the residual add, while Y is in cache) */
    const int8_t *xp; /* optional: pre-packed activations for k->gemm_q8p */
} gjob_t;

/* rows [m0, m1) x columns [n0, n1) of one job. Every output is computed the same way for any block (the kernels'
 * row / column invariance), so the split never changes results. */
static void gemm_block(const gjob_t *j, int m0, int m1, int n0, int n1) {
    const int K = j->W->K, N = j->W->N, M = m1 - m0;
    float *Y = j->Y + (size_t)m0 * N;
    if (j->qb && j->W->h) j->k->gemm_f16(j->W, j->bias, j->qb->xh + (size_t)m0 * K, M, Y, n0, n1);
    else if (j->u8) j->k->gemm_q8u(j->W, j->bias, (const uint8_t *)j->qb->xq + (size_t)m0 * K, j->qb->xs + m0, M, Y, n0, n1);
    else if (j->xp) j->k->gemm_q8p(j->W, j->bias, j->xp + (size_t)m0 * K, j->qb->xs + m0, M, Y, n0, n1);
    else if (j->qb) j->k->gemm_q8(j->W, j->bias, j->qb->xq + (size_t)m0 * K, j->qb->xs + m0, M, Y, n0, n1);
    else {
#ifdef TSTT_ACCELERATE
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, n1 - n0, K, 1.f, j->X + (size_t)m0 * K, K,
                    j->W->f + (size_t)n0 * K, K, 0.f, Y + n0, N);
        if (j->bias)
            for (int m = 0; m < M; m++)
                for (int n = n0; n < n1; n++) Y[(size_t)m * N + n] += j->bias[n];
#else
        j->k->gemm_f32(j->W, j->bias, j->X + (size_t)m0 * K, M, Y, n0, n1);
#endif
    }
    if (j->acc) /* x + y per element, as the kernel table's add */
        for (int m = m0; m < m1; m++) {
            float *a = j->acc + (size_t)m * N;
            const float *y = j->Y + (size_t)m * N;
            for (int n = n0; n < n1; n++) a[n] = a[n] + y[n];
        }
}

typedef struct { const tstt_kernels *k; const float *X; int K; qbuf_t *qb; int u8; } qjob_t;
static void quant_rows(void *a, int i0, int i1) {
    const qjob_t *q = (const qjob_t *)a;
    int8_t *xq = q->qb->xq + (size_t)i0 * q->K;
    /* u8: x + 128 as an unsigned byte (gemm_q8u), stored by the quantizer itself */
    (q->u8 ? q->k->quantize_rows_u8 : q->k->quantize_rows)(q->X + (size_t)i0 * q->K, i1 - i0, q->K, xq, q->qb->xs + i0);
}
static void f16_rows(void *a, int i0, int i1) {
    const qjob_t *q = (const qjob_t *)a;
    q->k->to_f16(q->X + (size_t)i0 * q->K, (i1 - i0) * q->K, q->qb->xh + (size_t)i0 * q->K);
}

int tstt_gemm_q8(const mat_t *W) { return W->q && !W->f && !W->h; }
int tstt_gemm_u8(const tstt_ctx *c, const mat_t *W) { return tstt_gemm_q8(W) && c->k->gemm_q8u && W->wsum && W->G == W->K; }

int tstt_quantize(tstt_ctx *c, const float *X, int M, int K, int u8, qbuf_t *qb) {
    if (tstt_qbuf_reserve(qb, M, K)) return -1;
    qjob_t q = {c->k, X, K, qb, u8};
    tstt_parallel_for(c->pool, M, 1, (1 << 13) / K + 1, quant_rows, &q);
    return 0;
}

static int qbuf_reserve_xp(qbuf_t *qb, int M, int K) {
    const size_t need = (size_t)((M + 15) & ~15) * (size_t)K;
    if (need <= qb->pcap) return 0;
    int8_t *p = (int8_t *)malloc(need);
    if (!p) return -1;
    free(qb->xp);
    qb->xp = p;
    qb->pcap = need;
    return 0;
}
typedef struct { const tstt_kernels *k; const int8_t *X; int M, K; int8_t *xp; } pjob_t;
static void pack_strips(void *a, int s0, int s1) {
    const pjob_t *p = (const pjob_t *)a;
    const int m0 = s0 * 16, m1 = s1 * 16 < p->M ? s1 * 16 : p->M;
    p->k->pack_q8(p->X + (size_t)m0 * p->K, m1 - m0, p->K, p->xp + (size_t)m0 * p->K);
}
static int pack_x(tstt_ctx *c, const int8_t *Xq, int M, int K) {
    if (qbuf_reserve_xp(&c->qb, M, K)) return -1;
    const int nstrips = (M + 15) / 16;
    const int grain = (size_t)M * K >= (1u << 15) ? 1 : nstrips;
    pjob_t p = {c->k, Xq, M, K, c->qb.xp};
    tstt_parallel_for(c->pool, nstrips, 1, grain, pack_strips, &p);
    return 0;
}
static int use_q8p(const tstt_kernels *k, const mat_t *W, int M) {
    /* One dispatch policy for the single SME entry point: small rows stay on sdot; K > 4096 stays there too
     * (the SME panel is sized for validated model shapes). For 17..32 rows, below ~8M MACs the packed-W overhead is not paid back (measured on attention-shaped GEMMs); past 32 rows it is amortized. */
    if (!k->gemm_q8p || !k->pack_q8 || W->G != W->K || W->K > 4096 || M <= 16 || W->N < 8) return 0;
    return M > 32 || (int64_t)M * W->K * W->N >= (int64_t)1 << 23;
}

/* Activations for W: quantized (int8 weights, into c->qb unless pre-quantized `xq` is given) or converted to f16. */
static int gemm_input(tstt_ctx *c, gjob_t *j, const qbuf_t *xq) {
    const mat_t *W = j->W;
    const int M = j->M, K = W->K;
    if (W->h) { /* f16 weights: activations to f16 */
        const size_t need = (size_t)M * K;
        if (need > c->qb.hcap) {
            uint16_t *p = (uint16_t *)malloc(sizeof(uint16_t) * need);
            if (!p) return -1;
            free(c->qb.xh);
            c->qb.xh = p;
            c->qb.hcap = need;
        }
        qjob_t q = {c->k, j->X, K, &c->qb, 0};
        tstt_parallel_for(c->pool, M, 1, (1 << 15) / K + 1, f16_rows, &q);
        j->qb = &c->qb;
    } else if (!W->f) {
        j->u8 = tstt_gemm_u8(c, W);
        if (xq) j->qb = xq;
        else {
            if (tstt_quantize(c, j->X, M, K, j->u8, &c->qb)) return -1;
            j->qb = &c->qb;
        }
        if (!j->u8 && use_q8p(c->k, W, M)) {
            if (pack_x(c, j->qb->xq, M, K)) return -1;
            j->xp = c->qb.xp;
        }
    }
    return 0;
}

/* Split of one GEMM job into tasks: calign-column blocks, about 4 tasks per thread, none under PAR_MIN_MACS; when that
 * leaves too few column tasks for the threads, the rows are split too (aligned so pre-packed Xp starts on a 16-row
 * strip boundary). Returns the number of tasks (1: run on the calling thread). */
static int gemm_tasks(const tstt_ctx *c, gjob_t *j) {
    const int N = j->W->N, K = j->W->K, M = j->M, size = tstt_pool_size(c->pool);
    const int calign = j->xp ? 32 : 16;
    const int nblk = (N + calign - 1) / calign;
    const int64_t macs = (int64_t)M * N * K;
    j->cols = N, j->rows = M, j->nct = 1;
#ifdef TSTT_ACCELERATE
    if (j->W->f) return 1; /* f32 on AMX: one call is faster than column blocks on several threads (measured) */
#endif
    if (size < 2 || macs < 2 * (int64_t)PAR_MIN_MACS || (M <= 2 && macs < PAR_MIN_GEMV)) return 1;
    int per = (nblk + 4 * size - 1) / (4 * size); /* calign-column blocks per task: ~4 tasks per thread ... */
    const int64_t mk = (int64_t)M * calign * K;
    const int minb = mk > 0 ? (int)(PAR_MIN_MACS / mk) + 1 : 1; /* ... but none too small */
    if (per < minb) per = minb;
    if (per > nblk) per = nblk;
    j->cols = calign * per;
    j->nct = (N + j->cols - 1) / j->cols;
    const int ralign = j->xp ? (M >= 64 ? 32 : 16) : 12;
    if (j->xp ? (j->nct <= 2 * size && M >= 2 * ralign) : (j->nct < 2 * size && M >= 24)) { /* 2-D: row blocks as well */
        const int want = (4 * size + j->nct - 1) / j->nct;            /* row blocks for ~4 tasks per thread */
        int rows = ((M + want - 1) / want + ralign - 1) / ralign * ralign;
        const int64_t per_row = (int64_t)j->cols * K;
        if (per_row > 0 && (int64_t)rows * per_row < PAR_MIN_MACS)
            rows = ((int)(PAR_MIN_MACS / per_row) + ralign) / ralign * ralign;
        if (rows < M) j->rows = rows;
    }
    return j->nct * ((M + j->rows - 1) / j->rows);
}

#define MAXJ 4
typedef struct { gjob_t *j; int n, first[MAXJ + 1]; } mjob_t;
static void gemm_task(void *a, int t, int th) {
    const mjob_t *mj = (const mjob_t *)a;
    int i = 0;
    while (t >= mj->first[i + 1]) i++;
    const gjob_t *j = &mj->j[i];
    t -= mj->first[i];
    const int r = t / j->nct, cb = t % j->nct, N = j->W->N, M = j->M;
    const int m0 = r * j->rows, m1 = m0 + j->rows < M ? m0 + j->rows : M;
    const int n0 = cb * j->cols, n1 = n0 + j->cols < N ? n0 + j->cols : N;
    (void)th;
    gemm_block(j, m0, m1, n0, n1);
}
/* Run several independent GEMM jobs as one parallel job (one barrier). */
static void gemm_run(tstt_ctx *c, gjob_t *j, int n) {
    mjob_t mj = {j, n, {0}};
    for (int i = 0; i < n; i++) mj.first[i + 1] = mj.first[i] + gemm_tasks(c, &j[i]);
    if (mj.first[n] > n) tstt_pool_run(c->pool, mj.first[n], gemm_task, &mj);
    else
        for (int i = 0; i < n; i++) gemm_block(&j[i], 0, j[i].M, 0, j[i].W->N);
}

int tstt_gemm_ex(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, const qbuf_t *xq, int M, float *Y, float *acc) {
    if (M <= 0) return 0;
    gjob_t j = {c->k, W, bias, X, NULL, M, W->N, M, 1, Y, 0, acc, NULL};
    if (gemm_input(c, &j, xq)) return -1;
    gemm_run(c, &j, 1);
    return 0;
}
int tstt_gemm(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, int M, float *Y) {
    return tstt_gemm_ex(c, W, bias, X, NULL, M, Y, NULL);
}

/* n GEMMs of the same X (attention Q, K, V): X is quantized (and packed for SME) once when all weights are int8 of
 * the same kind, and all column blocks run as one parallel job. Otherwise one tstt_gemm each. */
int tstt_gemm_multi(tstt_ctx *c, int n, const mat_t *const *W, const float *const *bias, const float *X, int M, float *const *Y) {
    if (M <= 0) return 0;
    int same = n >= 1 && n <= MAXJ;
    for (int i = 0; i < n && same; i++)
        same = tstt_gemm_q8(W[i]) && W[i]->K == W[0]->K && tstt_gemm_u8(c, W[i]) == tstt_gemm_u8(c, W[0]);
    if (!same) {
        for (int i = 0; i < n; i++)
            if (tstt_gemm(c, W[i], bias[i], X, M, Y[i])) return -1;
        return 0;
    }
    const int u8 = tstt_gemm_u8(c, W[0]);
    if (tstt_quantize(c, X, M, W[0]->K, u8, &c->qb)) return -1;
    int need_pack = 0;
    if (!u8)
        for (int i = 0; i < n; i++)
            if (use_q8p(c->k, W[i], M)) need_pack = 1;
    if (need_pack && pack_x(c, c->qb.xq, M, W[0]->K)) return -1;
    gjob_t j[MAXJ];
    for (int i = 0; i < n; i++) {
        const int8_t *xp = (!u8 && use_q8p(c->k, W[i], M)) ? c->qb.xp : NULL;
        gjob_t t = {c->k, W[i], bias[i], X, &c->qb, M, W[i]->N, M, 1, Y[i], u8, NULL, xp};
        j[i] = t;
    }
    gemm_run(c, j, n);
    return 0;
}

/* silu(X W^T + b), quantized per row into `out` (u8: as x + 128) for the next GEMM, in strips of `rows` rows: each strip
 * is computed, activated and quantized while it is in cache (strip[thread]: rows x N floats), so the T x N hidden
 * activation is never written out. Every element is computed as tstt_gemm + silu + quantize_rows would (outputs do not
 * depend on the row tiling), so the result is the same. W must be int8 (tstt_gemm_q8). */
typedef struct { const tstt_kernels *k; const mat_t *W; const float *bias; const qbuf_t *in; int u8in, M, rows; qbuf_t *out; int u8out; float *const *strip; } fjob_t;
static void ffn_task(void *a, int t, int th) {
    const fjob_t *f = (const fjob_t *)a;
    const int m0 = t * f->rows, n = f->M - m0 < f->rows ? f->M - m0 : f->rows, K = f->W->K, N = f->W->N;
    float *y = f->strip[th];
    if (f->u8in) f->k->gemm_q8u(f->W, f->bias, (const uint8_t *)f->in->xq + (size_t)m0 * K, f->in->xs + m0, n, y, 0, N);
    else f->k->gemm_q8(f->W, f->bias, f->in->xq + (size_t)m0 * K, f->in->xs + m0, n, y, 0, N);
    f->k->silu(y, n * N);
    (f->u8out ? f->k->quantize_rows_u8 : f->k->quantize_rows)(y, n, N, f->out->xq + (size_t)m0 * N, f->out->xs + m0);
}
int tstt_gemm_silu_quant(tstt_ctx *c, const mat_t *W, const float *bias, const float *X, int M, int u8out, qbuf_t *out,
                         float *const *strip, int rows) {
    if (M <= 0) return 0;
    const int u8in = tstt_gemm_u8(c, W), size = tstt_pool_size(c->pool);
    if (tstt_quantize(c, X, M, W->K, u8in, &c->qb) || tstt_qbuf_reserve(out, M, W->N)) return -1;
    while (size > 1 && rows > 4 && (M + rows - 1) / rows < 2 * size) rows /= 2; /* enough strips for the threads */
    fjob_t f = {c->k, W, bias, &c->qb, u8in, M, rows, out, u8out, strip};
    tstt_pool_run(c->pool, (M + rows - 1) / rows, ffn_task, &f);
    return 0;
}
