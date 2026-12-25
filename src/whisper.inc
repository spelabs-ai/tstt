/* OpenAI Whisper (openai/whisper-*, distil-whisper) loader and inference engine, included by src/model.c under
 * -DTSTT_WHISPER; format version 4 (tools/convert_whisper.py). The encoder always runs its full window (30 s: the audio
 * is padded with silence, as the model was trained); longer audio goes through tstt_transcribe_chunked. Decoding is greedy without
 * timestamps and follows openai-whisper's DecodingTask (temperature 0, without_timestamps). */
#ifdef TSTT_WHISPER

#define WHISPER_MAX_L 64
#define WHISPER_MAX_DK 256
#define WHISPER_MAX_LANGS 256
#define WHISPER_MAX_SUPPRESS 4096
#define WHISPER_MAX_T 1500  /* encoder frames of the 30 s window (20 ms each) */
#define WHISPER_CFG_U32 29
#define WHISPER_NPROMPT 4
#define WHISPER_STRIP 24    /* conv stem: output frames per task */
#define WHISPER_BATCH 4     /* long audio: most windows decoded together */
#define WHISPER_ROWS 48     /* encoder: frames per strip (a multiple of 16, the key panels, and of the 12 query rows below) ... */
#define WHISPER_ROWS_BIG 768 /* ... and at most, for wide models (whisper_rows) */
#define WHISPER_QB 12       /* attention: query rows per block (a multiple of gemm_packed's 4, 6 or 12) */
#define WHISPER_QB_BLAS 48  /* ... and through Accelerate (whisper_model_t.attend), which gains from more rows */
#define WHISPER_FROWS 48    /* fused MLP: rows per block */

typedef struct { lin_t q, v, o; mat_t k; } whisper_attn_t; /* 1/sqrt(dk) folded into q; k has no bias */
typedef struct { ln_t s_ln, x_ln, m_ln; whisper_attn_t s, x; lin_t up, down; } whisper_layer_t; /* x: decoder only */

typedef struct whisper_model {
    int L_enc, d, H_enc, dff_enc, n_mel, T_enc;
    int L_dec, H_dec, dff_dec, n_ctx, V, multilingual;
    int sot, eot, transcribe, translate, no_speech, no_ts, ts_begin, max_new;
    int n_langs, n_suppress, n_begin;
    const uint8_t *langs;              /* n_langs x (char[4] code, u32 id) */
    const uint32_t *suppress, *begin;  /* token ids: never emitted / not emitted as the first token */
    lin_t c1, c2;                      /* conv stem as matrices over im2col rows: [d][3 n_mel], [d][3 d] */
    const float *e_pos, *d_pos;
    ln_t e_ln, d_ln;
    mat_t d_emb;                       /* [V][d]: token embedding and LM head */
    whisper_layer_t *enc, *dec;
    int cross_int;                     /* 1: cross-attention K/V kept as packed integers (int8 weights; tstt_ipack_t), 0: as floats */
    int self_int;                      /* 1: decoder self-attention K/V stored as time-blocked packed integers */
    tstt_attend_fn attend;             /* encoder attention through Accelerate (tstt_attend_pick), or NULL: gemm_packed */
} whisper_model_t;

#ifdef TSTT_PROFILE
#define NWPROF 12
static double wprof[NWPROF];
static const char *wprof_name[NWPROF] = {"frontend", "stem", "enc-kv", "enc-rows", "-", "enc-out", "prompt", "dec-self", "dec-cross", "dec-mlp", "dec-head", "dec-search"};
static void wprof_dump(void) {
    double s = 0;
    for (int i = 0; i < NWPROF; i++) s += wprof[i];
    for (int i = 0; i < NWPROF && s > 0; i++)
        fprintf(stderr, "[whisper-prof] %-10s %7.3f s %5.1f%%\n", wprof_name[i], wprof[i], 100.0 * wprof[i] / s);
}
#define WPB(i) const double _wt##i = pnow()
#define WPE(i) (wprof[i] += pnow() - _wt##i)
#else
#define WPB(i) ((void)0)
#define WPE(i) ((void)0)
#endif

/* ------------------------------------------------------------------ validation & load */
static uint32_t whisper_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static int whisper_find_lang(const whisper_model_t *c, const char *lang) {
    for (int i = 0; i < c->n_langs; i++)
        if (strncmp((const char *)c->langs + 8 * i, lang, 4) == 0 && strlen(lang) <= 4) return (int)whisper_u32(c->langs + 8 * i + 4);
    return !c->multilingual && strcmp(lang, "en") == 0 ? 0 : -1; /* .en models: "en" needs no token */
}
static int whisper_can_translate(const whisper_model_t *c) { return c->multilingual; }
static int whisper_window(const whisper_model_t *c) { return c->T_enc * 2 * HOP; } /* samples */

static TSTT_COLD void whisper_load_attn(tstt_model *m, const char *p, char k, int d, whisper_attn_t *a) {
    char b[48];
    char *e = nm_put(b, b + sizeof b, p);
    const char s[2] = {k, 0};
    e = nm_put(e, b + sizeof b, s);
#define P(x) (nm_put(e, b + sizeof b, x), b)
    a->q = LIN(m, P(".q"), d, d);
    a->k = MAT(m, P(".k.w"), d, d);
    a->v = LIN(m, P(".v"), d, d);
    a->o = LIN(m, P(".o"), d, d);
#undef P
}
static TSTT_COLD void whisper_load_layers(tstt_model *m, const char *side, int L, int d, int dff, int cross, whisper_layer_t *ls) {
    for (int i = 0; i < L && !m->err; i++) {
        whisper_layer_t *l = &ls[i];
        char p[48];
        char *e = nm_put(nm_u32(nm_put(p, p + sizeof p, side), p + sizeof p, (unsigned)i), p + sizeof p, ".");
#define P(x) (nm_put(e, p + sizeof p, x), p)
        l->s_ln = LN(m, P("s.ln"), d, 1);
        whisper_load_attn(m, P(""), 's', d, &l->s);
        if (cross) {
            l->x_ln = LN(m, P("x.ln"), d, 1);
            whisper_load_attn(m, P(""), 'x', d, &l->x);
        }
        l->m_ln = LN(m, P("m.ln"), d, 1);
        l->up = LIN(m, P("m.up"), dff, d);
        l->down = LIN(m, P("m.down"), d, dff);
#undef P
    }
}

static TSTT_COLD int whisper_load(tstt_model *m, const uint32_t *hp, int flags) {
    const tdir_t *cfgt = find(m, "whisper.cfg");
    if (!cfgt || cfgt->dtype != DT_BYTES || cfgt->ndim != 1 || cfgt->nbytes < 4 * WHISPER_CFG_U32) {
        fail(m, "missing or truncated whisper.cfg");
        return -1;
    }
    const uint8_t *cb = m->base + cfgt->offset;
    uint32_t u[WHISPER_CFG_U32];
    memcpy(u, cb, sizeof u);
    if (u[0] != 1 || u[1] != 1) { fail(m, "unsupported whisper.cfg version/arch %u/%u", u[0], u[1]); return -1; }
    if (u[25] > WHISPER_MAX_LANGS || u[26] > WHISPER_MAX_SUPPRESS || u[27] > WHISPER_MAX_SUPPRESS ||
        cfgt->nbytes != 4ull * WHISPER_CFG_U32 + 8ull * u[25] + 4ull * u[26] + 4ull * u[27]) {
        fail(m, "bad whisper.cfg tables");
        return -1;
    }
    if (!m->k->gelu || !m->k->gemm_packed) { fail(m, "this build has no Whisper kernels"); return -1; }
    /* every size bounded before any product or int conversion */
    const uint32_t d = u[3], He = u[4], ffe = u[5], T = u[10], Ld = u[11], Hd = u[12], ffd = u[13], nc = u[14], V = u[15];
#define DIM_OK(n, lo, hi) ((n) >= (lo) && (n) <= (hi) && (n) % 16 == 0)
    if (u[2] < 1 || u[2] > WHISPER_MAX_L || Ld < 1 || Ld > WHISPER_MAX_L || !DIM_OK(d, 16, 4096) || He < 1 || He > d || d % He ||
        Hd < 1 || Hd > d || d % Hd || !DIM_OK(d / He, 16, WHISPER_MAX_DK) || !DIM_OK(d / Hd, 16, WHISPER_MAX_DK) ||
        !DIM_OK(ffe, 16, 65536) || !DIM_OK(ffd, 16, 65536) || !DIM_OK(u[6], 16, 256) || u[7] != WIN || u[8] != HOP || u[9] != WIN ||
        T < 100 || T > WHISPER_MAX_T || T % 4 || nc < 16 || nc > 4096 || V < 16 || V > 262144 || u[16] > 1 ||
        u[24] < 1 || u[24] > nc - WHISPER_NPROMPT || (u[16] && !u[25]) ||
        hp[0] != u[2] || hp[1] != d || hp[2] != He || hp[3] != ffe || hp[5] != u[6] || hp[9] != V) {
        fail(m, "unsupported whisper hparams");
        return -1;
    }
#undef DIM_OK
    for (int i = 17; i <= 23; i++) /* sot, eot, transcribe, translate, no_speech, no_timestamps, ts_begin (may be V: none) */
        if (u[i] >= V + (i == 23)) { fail(m, "whisper special token id out of range"); return -1; }
    whisper_model_t *c = (whisper_model_t *)own(m, sizeof *c);
    if (!c) return -1;
    memset(c, 0, sizeof *c);
    c->L_enc = (int)u[2]; c->d = (int)d; c->H_enc = (int)He; c->dff_enc = (int)ffe; c->n_mel = (int)u[6]; c->T_enc = (int)T;
    c->L_dec = (int)Ld; c->H_dec = (int)Hd; c->dff_dec = (int)ffd; c->n_ctx = (int)nc; c->V = (int)V; c->multilingual = (int)u[16];
    c->sot = (int)u[17]; c->eot = (int)u[18]; c->transcribe = (int)u[19]; c->translate = (int)u[20];
    c->no_speech = (int)u[21]; c->no_ts = (int)u[22]; c->ts_begin = (int)u[23]; c->max_new = (int)u[24];
    c->n_langs = (int)u[25]; c->n_suppress = (int)u[26]; c->n_begin = (int)u[27];
    c->langs = cb + 4 * WHISPER_CFG_U32;
    c->suppress = (const uint32_t *)(c->langs + 8 * c->n_langs); /* 4-byte aligned: the tensor offset is a multiple of 64 */
    c->begin = c->suppress + c->n_suppress;
    for (int i = 0; i < c->n_langs; i++)
        if (whisper_u32(c->langs + 8 * i + 4) >= V) { fail(m, "whisper language token id out of range"); return -1; }
    for (int i = 0; i < c->n_suppress + c->n_begin; i++)
        if (c->suppress[i] >= V) { fail(m, "whisper suppressed token id out of range"); return -1; }
    m->n_layers = c->L_enc; m->d = c->d; m->H = c->H_enc; m->dff = c->dff_enc; m->n_vocab = c->V;

    m->window = F32(m, "fe.window", WIN, 0);
    m->fb = F32(m, "fe.fb", (uint64_t)c->n_mel * (WIN / 2 + 1), 0);
    c->c1 = LIN(m, "sub.c1", c->d, 3 * c->n_mel);
    c->c2 = LIN(m, "sub.c2", c->d, 3 * c->d);
    c->e_pos = F32(m, "e.pos", (uint64_t)T * d, 0);
    c->d_pos = F32(m, "d.pos", (uint64_t)nc * d, 0);
    c->e_ln = LN(m, "e.ln", c->d, 1);
    c->d_ln = LN(m, "d.ln", c->d, 1);
    c->d_emb = MAT(m, "d.emb.w", c->V, c->d);
    c->enc = (whisper_layer_t *)own(m, sizeof(whisper_layer_t) * (size_t)c->L_enc);
    c->dec = (whisper_layer_t *)own(m, sizeof(whisper_layer_t) * (size_t)c->L_dec);
    if (!c->enc || !c->dec) return -1;
    whisper_load_layers(m, "e", c->L_enc, c->d, c->dff_enc, 0, c->enc);
    whisper_load_layers(m, "d", c->L_dec, c->d, c->dff_dec, 1, c->dec);

    /* token bytes: V x (u8 length, bytes); m->vocab[i] points at the length byte */
    const tdir_t *vt = find(m, "tok.bytes");
    if (!vt || vt->dtype != DT_BYTES || vt->ndim != 1) { fail(m, "missing tok.bytes"); return -1; }
    if (m->err) return -1;
    m->vocab = (const char **)own(m, sizeof(char *) * (size_t)c->V);
    if (!m->vocab) return -1;
    const uint8_t *s = m->base + vt->offset, *end = s + vt->nbytes;
    for (int i = 0; i < c->V; i++) {
        if (s >= end || (size_t)(end - s) < 1u + s[0]) { fail(m, "tok.bytes has fewer than %d tokens", c->V); return -1; }
        m->vocab[i] = (const char *)s;
        s += 1u + s[0];
    }
    c->cross_int = c->self_int = 1;
    for (int i = 0; i < c->L_dec; i++) {
        const mat_t *k = &c->dec[i].x.k, *v = &c->dec[i].x.v.w;
        if (!tstt_gemm_q8(k) || k->G != k->K || !tstt_gemm_q8(v) || v->G != v->K) c->cross_int = 0;
        const mat_t *sq = &c->dec[i].s.q.w, *sk = &c->dec[i].s.k, *sv = &c->dec[i].s.v.w;
        if (!tstt_gemm_q8(sq) || sq->G != sq->K || !tstt_gemm_q8(sk) || sk->G != sk->K || !tstt_gemm_q8(sv) || sv->G != sv->K)
            c->self_int = 0;
    }
    tstt_frontend_init_whisper();
    c->attend = tstt_attend_pick(m->k);
    m->whisper = c;
    m->def = tstt_state_new(m);
    if (!m->def) return -1;
#ifndef TSTT_NO_STDIO
    char wdesc[160];
    weights_desc(m, flags, wdesc, sizeof wdesc);
    snprintf(m->info, sizeof m->info, "whisper enc=%dx%d(H=%d,ff=%d) dec=%dx%d(H=%d,ff=%d) mel=%d V=%d%s weights=%s attention=%s kernels=%s",
             c->L_enc, c->d, c->H_enc, c->dff_enc, c->L_dec, c->d, c->H_dec, c->dff_dec, c->n_mel, c->V,
             c->multilingual ? " multilingual" : "", wdesc, c->attend ? "f32 (Accelerate)" : "f32", m->k->name);
#else
    (void)flags;
#endif
#ifdef TSTT_PROFILE
    static int reg = 0;
    if (!reg) { atexit(wprof_dump); reg = 1; }
#endif
    return 0;
}

/* ------------------------------------------------------------------ attention (encoder, decoder self and cross) */
/* Keys and values of a head as packed right operands of gemm_packed: keys as [T / 16][dk][16] (column = key), values as
 * [dk / 16][Tv][16] (row = frame). M query rows against T keys; causal0 >= 0: query row i sees the first causal0 + i + 1
 * keys only. */
static inline int al16(int n) { return (n + 15) & ~15; }

static void whisper_pack_k(const float *k, int d, int dk, int hd, int t0, int n, int Tv, float *hk) {
    float *pk = hk + (size_t)hd * al16(Tv) * dk;
    for (int t = 0; t < n; t++) {
        const float *kr = k + (size_t)t * d + hd * dk;
        float *o = pk + (size_t)((t0 + t) / 16) * 16 * dk + (t0 + t) % 16;
        for (int i = 0; i < dk; i++) o[16 * i] = kr[i];
    }
}
static void whisper_pack_v(const float *v, int d, int dk, int hd, int t0, int n, int Tv, float *hv) {
    float *pv = hv + (size_t)hd * Tv * dk;
    for (int t = 0; t < n; t++) {
        const float *vr = v + (size_t)t * d + hd * dk;
        for (int i = 0; i < dk; i += 16) memcpy(pv + (size_t)i * Tv + (size_t)(t0 + t) * 16, vr + i, 16 * sizeof(float));
    }
}
/* keys / values of frames t0.. (n rows of k, v [n][d]) -> the packed operands of head hd */
static void whisper_pack_kv(const float *k, const float *v, int d, int dk, int hd, int t0, int n, int Tv, float *hk, float *hv) {
    whisper_pack_k(k, d, dk, hd, t0, n, Tv, hk);
    whisper_pack_v(v, d, dk, hd, t0, n, Tv, hv);
}
/* keys past the last frame of a full window: zeros (their scores are computed and ignored) */
static void whisper_pad_k(int d, int dk, int T, float *hk) {
    for (int hd = 0; hd < d / dk; hd++)
        for (int t = T; t < al16(T); t++)
            for (int i = 0; i < dk; i++) hk[((size_t)hd * al16(T) + t / 16 * 16) * dk + 16 * i + t % 16] = 0.f;
}

/* one head: q [M][d] (the head's columns are used) -> its columns of att [M][d]; S: scratch [M][al16(T)]; zero: T zeros
 * (softmax_add's bias operand) */
typedef struct { const float *q, *hk, *hv, *zero; float *att; int M, T, Tv, d, dk, causal0; } watt_t;
static void whisper_attend(const tstt_kernels *k, const watt_t *j, int hd, float *S) {
    const int dk = j->dk, d = j->d, T = j->T, ld = al16(T);
    const float *hk = j->hk + (size_t)hd * al16(j->Tv) * dk, *hv = j->hv + (size_t)hd * j->Tv * dk;
    k->gemm_packed(hk, dk, ld, j->q + hd * dk, d, j->M, S, ld);
    for (int i = 0; i < j->M; i++) {
        const int n = j->causal0 < 0 ? T : j->causal0 + i + 1;
        float *r = S + (size_t)i * ld;
        k->softmax_add(r, j->zero, r, n);
        for (int t = n; t < T; t++) r[t] = 0.f;
    }
    /* values: Tv rows are allocated per 16-column panel but only the first T are multiplied */
    if (T == j->Tv) k->gemm_packed(hv, T, dk, S, ld, j->M, j->att + hd * dk, d);
    else
        for (int i = 0; i < dk; i += 16) k->gemm_packed(hv + (size_t)i * j->Tv, T, 16, S, ld, j->M, j->att + hd * dk + i, d);
}

/* ------------------------------------------------------------------ encoder */
/* rows [t0 .. t0 + n) of a [T][w] map, zero outside [0, T), into im2col rows: row r = frames f - 1, f, f + 1 for
 * f = t0 + r * stride. The map holds frames from `off` on. */
static void whisper_im2col(const float *in, int off, int T, int w, int f0, int stride, int n, float *out) {
    for (int r = 0; r < n; r++)
        for (int k = 0; k < 3; k++) {
            const int f = f0 + r * stride + k - 1;
            float *o = out + ((size_t)3 * r + k) * w;
            if (f < 0 || f >= T) memset(o, 0, sizeof(float) * (size_t)w);
            else memcpy(o, in + (size_t)(f - off) * w, sizeof(float) * (size_t)w);
        }
}

/* mel [2T][n_mel] -> x [T][d]: Conv1d(k 3, pad 1) + GELU, Conv1d(k 3, stride 2, pad 1) + GELU, + positions. One task per
 * WHISPER_STRIP output frames; the one conv1 frame two strips share is computed twice. */
typedef struct { const tstt_model *m; tstt_state *st; const float *mel; float *scr, *x; } wstem_t;
static size_t whisper_stem_scratch(const whisper_model_t *c) { /* floats per thread: im2col rows, conv1 output */
    return (size_t)(2 * WHISPER_STRIP + 1) * (3 * (size_t)(c->n_mel > c->d ? c->n_mel : c->d) + c->d);
}
static void whisper_stem(void *a, int task, int th) {
    const wstem_t *s = (const wstem_t *)a;
    const whisper_model_t *c = s->m->whisper;
    tstt_ctx *cx = s->st->tctx ? &s->st->tctx[th] : &s->st->ctx;
    const int T = c->T_enc, d = c->d, t0 = task * WHISPER_STRIP, n = T - t0 < WHISPER_STRIP ? T - t0 : WHISPER_STRIP;
    const int f0 = t0 ? 2 * t0 - 1 : 0, f1 = 2 * (t0 + n); /* conv1 frames [f0, f1) */
    float *c1 = s->scr + (size_t)th * whisper_stem_scratch(c), *col = c1 + (size_t)(2 * WHISPER_STRIP + 1) * d, *y = s->x + (size_t)t0 * d;
    whisper_im2col(s->mel, 0, 2 * T, c->n_mel, f0, 1, f1 - f0, col);
    int err = tstt_gemm(cx, &c->c1.w, c->c1.b, col, f1 - f0, c1);
    cx->k->gelu(c1, (f1 - f0) * d);
    whisper_im2col(c1, f0, 2 * T, d, 2 * t0, 2, n, col);
    err |= tstt_gemm(cx, &c->c2.w, c->c2.b, col, n, y);
    cx->k->gelu(y, n * d);
    cx->k->add(y, c->e_pos + (size_t)t0 * d, n * d);
    if (err) cx->err = 1;
}

/* One encoder layer, x += attn(ln(x)); x += mlp(ln(x)), in two parallel passes over strips of 48 frames or more. Only the
 * keys and values need every frame: pass 1 computes them into hk / hv. In pass 2 a frame no longer depends on any other
 * frame's x, so each strip goes through the whole layer and is updated in place. No other [T][d] map exists, and a strip
 * stays in cache from one operation to the next. */
typedef struct {
    const tstt_model *m;
    tstt_state *st;
    const whisper_layer_t *l;
    float *x, *hk, *hv;
    int8_t *eq_x;
    float *eq_s;
    uint8_t *scr; /* per thread: overlaid [rows][d] buffers, S, big, arena qb/qa */
    const float *zero;
    int rows, enc_q, enc_u8;
} wenc_t;
/* Frames per strip. Every strip reads all weights of the layer. From d = 1024 on, a layer and the maps no longer fit in a 32 MiB
 * L3 cache, so the weights come from memory each time: use the tallest strips that still give every thread one. */
static int whisper_rows(const whisper_model_t *c, int nthreads) {
    if (c->d < 1024) return WHISPER_ROWS;
    int rows = 0;
    for (int k = 1; !rows || rows > WHISPER_ROWS_BIG; k++)
        rows = (c->T_enc + k * nthreads * WHISPER_ROWS - 1) / (k * nthreads * WHISPER_ROWS) * WHISPER_ROWS;
    return rows;
}
static int whisper_qb(const whisper_model_t *c) { return c->attend ? WHISPER_QB_BLAS : WHISPER_QB; }
static int whisper_fused(const whisper_layer_t *l) { return tstt_gemm_q8(&l->up.w) && tstt_gemm_q8(&l->down.w); }
/* bytes of rows of K quantized activations and their scales */
static size_t whisper_qbytes(int rows, int K) { return al64((size_t)rows * K) + al64(sizeof(float) * ((size_t)rows + 1)); }
static size_t whisper_enc_scratch(const whisper_model_t *c, int rows) {
    int fr = WHISPER_FROWS;
    for (int i = 0; i < c->L_enc; i++) if (!whisper_fused(&c->enc[i])) fr = rows > fr ? rows : fr;
    const size_t rd = al64(sizeof(float) * (size_t)rows * c->d);
    const size_t qbsz = whisper_qbytes(rows, c->d), qasz = whisper_qbytes(rows, c->dff_enc);
    const size_t ssz = al64(sizeof(float) * whisper_qb(c) * (size_t)al16(c->T_enc));
    const size_t bsz = al64(sizeof(float) * (size_t)fr * c->dff_enc);
    const size_t p_att = 2 * rd + (ssz > qbsz ? ssz : qbsz);
    const size_t p_mlp = qasz + qbsz + (rd > bsz ? rd : bsz);
    const size_t p_unf = rd + bsz;
    size_t sz = p_att > p_mlp ? p_att : p_mlp;
    return p_unf > sz ? p_unf : sz;
}

/* x [n][K] quantized for W into mem (al64(rows * K) + al64(4 (rows + 1)) bytes) -> qb; NULL if W is not int8 */
static const qbuf_t *whisper_quant(const tstt_ctx *cx, const mat_t *W, const float *x, int n, int rows, uint8_t *mem, qbuf_t *qb) {
    const size_t cap = (size_t)rows * W->K;
    if (!tstt_gemm_q8(W)) return NULL;
    *qb = (qbuf_t){(int8_t *)mem, (float *)(void *)(mem + al64(cap)), cap, NULL, 0};
    (tstt_gemm_u8(cx, W) ? cx->k->quantize_rows_u8 : cx->k->quantize_rows)(x, n, W->K, qb->xq, qb->xs);
    return qb;
}

static void whisper_enc_kv(void *a, int task, int th) {
    const wenc_t *e = (const wenc_t *)a;
    const whisper_model_t *c = e->m->whisper;
    const whisper_attn_t *at = &e->l->s;
    tstt_ctx *cx = e->st->tctx ? &e->st->tctx[th] : &e->st->ctx;
    const int d = c->d, T = c->T_enc, dk = d / c->H_enc, t0 = task * e->rows, n = T - t0 < e->rows ? T - t0 : e->rows;
    uint8_t *base = e->scr + (size_t)th * whisper_enc_scratch(c, e->rows);
    float *h = (float *)(void *)base, *kv = h + (size_t)e->rows * d;
    const qbuf_t qb = {e->eq_x + (size_t)t0 * d, e->eq_s + t0, (size_t)n * d, NULL, 0};
    cx->k->layernorm(e->x + (size_t)t0 * d, n, d, e->l->s_ln.g, e->l->s_ln.b, h);
    if (e->enc_q) (e->enc_u8 ? cx->k->quantize_rows_u8 : cx->k->quantize_rows)(h, n, d, qb.xq, qb.xs);
    if (tstt_gemm_ex(cx, &at->k, NULL, h, e->enc_q ? &qb : NULL, n, kv, NULL)) cx->err = 1;
    if (c->attend) { /* keys as [d][al16(T)], values as they come, [T][d] */
        for (int i = 0; i < d; i++)
            for (int t = 0; t < n; t++) e->hk[(size_t)i * al16(T) + t0 + t] = kv[(size_t)t * d + i];
        kv = e->hv + (size_t)t0 * d;
    } else for (int hd = 0; hd < c->H_enc; hd++) whisper_pack_k(kv, d, dk, hd, t0, n, T, e->hk);
    if (tstt_gemm_ex(cx, &at->v.w, at->v.b, h, e->enc_q ? &qb : NULL, n, kv, NULL)) cx->err = 1;
    for (int hd = 0; hd < c->H_enc && !c->attend; hd++) whisper_pack_v(kv, d, dk, hd, t0, n, T, e->hv);
}

static void whisper_enc_rows(void *a, int task, int th) {
    const wenc_t *e = (const wenc_t *)a;
    const whisper_model_t *c = e->m->whisper;
    const whisper_layer_t *l = e->l;
    tstt_ctx *cx = e->st->tctx ? &e->st->tctx[th] : &e->st->ctx;
    const tstt_kernels *k = cx->k;
    const int d = c->d, T = c->T_enc, t0 = task * e->rows, n = T - t0 < e->rows ? T - t0 : e->rows, dk = d / c->H_enc, qrows = whisper_qb(c);
    const size_t rd = al64(sizeof(float) * (size_t)e->rows * d);
    uint8_t *base = e->scr + (size_t)th * whisper_enc_scratch(c, e->rows);
    float *x = e->x + (size_t)t0 * d;
    float *buf0 = (float *)(void *)base, *buf1 = (float *)(void *)(base + rd), *S = (float *)(void *)(base + 2 * rd);
    qbuf_t qb = {e->eq_x + (size_t)t0 * d, e->eq_s + t0, (size_t)n * d, NULL, 0}; /* ln(x), quantized by whisper_enc_kv */
    if (!e->enc_q) k->layernorm(x, n, d, l->s_ln.g, l->s_ln.b, buf0);
    int err = tstt_gemm_ex(cx, &l->s.q.w, l->s.q.b, buf0, e->enc_q ? &qb : NULL, n, buf1, NULL);
    for (int hd = 0; hd < c->H_enc; hd++)
        for (int i = 0; i < n; i += qrows) { /* a head's keys, values and scores together stay in L2 */
            const int M = n - i < qrows ? n - i : qrows;
            const float *q = buf1 + (size_t)i * d;
            float *att = buf0 + (size_t)i * d;
            if (c->attend)
                c->attend(k, e->hk + (size_t)hd * dk * al16(T), al16(T), e->hv + hd * dk, d, dk, T, q + hd * dk, d, M, att + hd * dk, d, e->zero, S);
            else {
                const watt_t j = {q, e->hk, e->hv, e->zero, att, M, T, T, d, dk, -1};
                whisper_attend(k, &j, hd, S);
            }
        }
    err |= tstt_gemm_ex(cx, &l->s.o.w, l->s.o.b, buf0, whisper_quant(cx, &l->s.o.w, buf0, n, e->rows, base + 2 * rd, &qb), n, buf1, x);
    if (whisper_fused(l)) { /* int8: GELU and the quantization of its output while they are in cache, all inside the arena */
        uint8_t *mb = base + whisper_qbytes(e->rows, c->dff_enc);
        float *hb = (float *)(void *)(mb + whisper_qbytes(e->rows, d));
        qbuf_t qa = {(int8_t *)base, (float *)(void *)(base + al64((size_t)e->rows * c->dff_enc)), (size_t)e->rows * c->dff_enc, NULL, 0};
        const qbuf_t saved = cx->qb;
        cx->qb = (qbuf_t){(int8_t *)mb, (float *)(void *)(mb + al64((size_t)e->rows * d)), (size_t)e->rows * d, NULL, 0};
        k->layernorm(x, n, d, l->m_ln.g, l->m_ln.b, hb);
        err |= tstt_gemm_act_quant(cx, k->gelu, &l->up.w, l->up.b, hb, n, tstt_gemm_u8(cx, &l->down.w), &qa, &hb, WHISPER_FROWS);
        cx->qb = saved;
        if (!err) err = tstt_gemm_ex(cx, &l->down.w, l->down.b, NULL, &qa, n, (float *)(void *)mb, x);
    } else {
        k->layernorm(x, n, d, l->m_ln.g, l->m_ln.b, buf0);
        err |= tstt_gemm(cx, &l->up.w, l->up.b, buf0, n, buf1);
        k->gelu(buf1, n * c->dff_enc);
        err |= tstt_gemm_ex(cx, &l->down.w, l->down.b, buf1, NULL, n, buf0, x);
    }
    if (err) cx->err = 1;
}

/* ------------------------------------------------------------------ decoder */
/* The windows of long audio are decoded together, one token each per step: the GEMMs read the weights from memory once per
 * step for all of them. No output depends on the batch size, so the transcripts are those of one window at a time. */
/* Integer keys or values of several heads (tstt_ipack_t operands): panels of nv vectors of 16. A head's keys are panels of dk
 * vectors, one per 16 frames; its values are dk / 16 panels with a vector per frame. */
typedef struct { int16_t *lo; uint8_t *wide; int8_t *hi; uint32_t *off; } wipack_t;
typedef struct {
    float *cross_k, *cross_v;   /* f32 cross-KV (when !cross_int): packed keys and values (watt_t), one block per layer */
    float *es;                  /* cross_int: scales of the quantized encoder output, */
    wipack_t ik, iv;            /* and the integer keys and values */
    float *self_k, *self_v;     /* f32 self-KV (when !self_int): packed, [L][cap][d] */
    float *self_s;              /* self_int: activation scales [L][cap] */
    int sid;                    /* original slot index in batch [0, nseq) */
    int pos;                    /* tokens so far */
    int *toks, n;               /* transcript */
    int prompt[WHISPER_NPROMPT], maybe_silent, done;
    double sum_lp;
} wseq_t;
typedef struct {
    const tstt_model *m;
    tstt_state *st;
    float *x, *h, *tmp, *q, *k, *v, *att, *big;
    uint8_t *scr;
    const float *zero;
    float *dones;               /* 1.f vector for integer self-K/V projections */
    int cap, nseq;              /* self-attention positions allocated, batch size */
    /* self_int: keys and values in slabs of 16 tokens. The slab being filled, one per (seq, layer), stores the high bytes of every
     * vector; a full one is copied to the archive [slab][seq][layer], where only wide vectors have them, in one common pool. Time
     * comes first, so memory is touched only as far as the transcripts reach. */
    uint8_t *self_act, *self_arc;
    int8_t *self_hi;
    uint32_t self_hi_n;
} wdec_t;
/* memory of `panels` panels of nv vectors at base + n (or none: base NULL), without the high bytes; returns the end offset */
static size_t whisper_ipack_place(uint8_t *base, size_t n, size_t panels, int nv, wipack_t *o) {
#define FIELD(p, type, count) do { if (base) (p) = (type *)(void *)(base + n); n += al64(sizeof(type) * (count)); } while (0)
    FIELD(o->lo, int16_t, panels * nv * 16);
    FIELD(o->wide, uint8_t, panels * ((nv + 7) / 8));
    FIELD(o->off, uint32_t, panels);
#undef FIELD
    return n;
}
/* the operand that starts at panel p */
static tstt_ipack_t whisper_ipack_op(const wipack_t *o, size_t p, int nv, const float *rs, const float *cs, const float *b, int values) {
    return (tstt_ipack_t){o->lo + p * nv * 16, o->wide + p * ((nv + 7) / 8), o->hi, o->off + p, rs, cs, b, values};
}
static inline int32_t whisper_f2i24(float v) { /* no model comes near the limit: 2^23 would take a row of saturated activations
                                                * aligned with a row of saturated weights */
    return (int32_t)(v > 8388607.f ? 8388607.f : v < -8388608.f ? -8388608.f : v);
}
/* 16 integers (as floats) -> one vector; returns 1 if it is wide */
static int whisper_ipack16(const float *x, int16_t *lo, int8_t *hi) {
    int w = 0;
    for (int i = 0; i < 16; i++) {
        const int32_t a = whisper_f2i24(x[i]);
        lo[i] = (int16_t)a, hi[i] = (int8_t)(a >> 16);
        w |= a != lo[i];
    }
    return w;
}

/* self-attention slab of 16 tokens at rec: keys k (one panel per head), values v; full: with the high bytes of every vector */
static size_t whisper_slab(const whisper_model_t *c, uint8_t *rec, int full, wipack_t *k, wipack_t *v) {
    const size_t nh = full ? (size_t)c->d * 16 : 0;
    size_t n = whisper_ipack_place(rec, 0, (size_t)c->H_dec, c->d / c->H_dec, k);
    n = whisper_ipack_place(rec, n, (size_t)c->d / 16, 16, v);
    if (rec && full) k->hi = (int8_t *)(rec + n), v->hi = k->hi + nh;
    return n + 2 * nh;
}
static size_t whisper_slab_get(const wdec_t *w, int b, int sid, int li, int full, wipack_t *k, wipack_t *v) {
    const whisper_model_t *c = w->m->whisper;
    const size_t i = ((size_t)b * w->nseq + sid) * c->L_dec + li;
    k->hi = v->hi = w->self_hi;
    return whisper_slab(c, (full ? w->self_act : w->self_arc) + i * whisper_slab(c, NULL, full, k, v), full, k, v);
}
/* the full slab a (panels of nv vectors) -> o */
static void whisper_compact(wdec_t *w, const wipack_t *a, int nv, wipack_t *o) {
    const int d = w->m->whisper->d;
    memcpy(o->lo, a->lo, sizeof(int16_t) * 16 * (size_t)d);
    memset(o->wide, 0, (size_t)d / 8);
    for (int i = 0; i < d; i++) {
        const int8_t *hi = a->hi + 16 * i;
        int wide = 0;
        if (i % nv == 0) o->off[i / nv] = w->self_hi_n;
        for (int q = 0; q < 16; q++) wide |= hi[q] != (a->lo[16 * i + q] < 0 ? -1 : 0);
        if (!wide) continue;
        o->wide[i / 8] |= (uint8_t)(1u << i % 8);
        memcpy(w->self_hi + 16 * (size_t)w->self_hi_n++, hi, 16);
    }
}
/* append the integer sums kr, vr [d] of token t */
static void whisper_self_push(wdec_t *w, int sid, int li, int t, const float *kr, const float *vr) {
    const whisper_model_t *c = w->m->whisper;
    const int d = c->d, dk = d / c->H_dec, u = t % 16;
    wipack_t k, v, ko, vo;
    const size_t size = whisper_slab_get(w, 0, sid, li, 1, &k, &v);
    if (u == 0) { /* unwritten tokens are zero; every vector has its high bytes */
        memset(k.lo, 0, size);
        memset(k.wide, 0xff, (size_t)d / 8);
        memset(v.wide, 0xff, (size_t)d / 8);
        for (int i = 0; i < c->H_dec; i++) k.off[i] = (uint32_t)(i * dk);
        for (int i = 0; i < d / 16; i++) v.off[i] = (uint32_t)(i * 16);
    }
    for (int i = 0; i < d; i++) {
        const int32_t a = whisper_f2i24(kr[i]);
        k.lo[16 * i + u] = (int16_t)a, k.hi[16 * i + u] = (int8_t)(a >> 16);
    }
    for (int i = 0; i < d; i += 16) whisper_ipack16(vr + i, v.lo + 16 * (i + u), v.hi + 16 * (i + u));
    if (u < 15) return;
    whisper_slab_get(w, t / 16, sid, li, 0, &ko, &vo);
    whisper_compact(w, &k, dk, &ko);
    whisper_compact(w, &v, 16, &vo);
}

/* one window's integer cross-attention keys and values at base; the high bytes of all windows, layers and heads follow each other
 * in one pool */
static size_t whisper_ikv(const whisper_model_t *c, uint8_t *base, int8_t *hi, wipack_t *k, wipack_t *v) {
    const size_t heads = (size_t)c->L_dec * c->H_dec, dk = (size_t)c->d / c->H_dec;
    k->hi = v->hi = hi;
    return whisper_ipack_place(base, whisper_ipack_place(base, 0, heads * (al16(c->T_enc) / 16), (int)dk, k), heads * (dk / 16), c->T_enc, v);
}

static size_t whisper_dec_scratch(const whisper_model_t *c, int cap) { /* per thread */
    return al64(sizeof(float) * WHISPER_NPROMPT * (size_t)al16(c->T_enc > cap ? c->T_enc : cap));
}

typedef struct { const wdec_t *w; const watt_t *j; int H; wseq_t *const *seq; int li, M; } wdatt_t;
static void whisper_dec_head(void *a, int task, int th) { /* one head of one sequence, cached keys and values */
    const wdatt_t *t = (const wdatt_t *)a;
    whisper_attend(t->w->m->k, &t->j[task / t->H], task % t->H, (float *)(t->w->scr + (size_t)th * whisper_dec_scratch(t->w->m->whisper, t->w->cap)));
}
static void whisper_dec_self_ikv(void *a, int task, int th) { /* self-attention of one head of one sequence, integer slabs */
    const wdatt_t *t = (const wdatt_t *)a;
    const wdec_t *w = t->w;
    const whisper_model_t *c = w->m->whisper;
    const tstt_kernels *k = w->m->k;
    const int s = task / t->H, hd = task % t->H, d = c->d, dk = d / t->H, h0 = hd * dk;
    const wseq_t *sq = t->seq[s];
    const whisper_attn_t *at = &c->dec[t->li].s;
    const float *ss = sq->self_s + (size_t)t->li * w->cap;
    float *S = (float *)(w->scr + (size_t)th * whisper_dec_scratch(c, w->cap));
    for (int i = 0; i < t->M; i++) {
        const int n = sq->pos + i + 1, nb = (n + 15) / 16;
        const size_t r = ((size_t)s * t->M + i) * d + h0;
        wipack_t ks, vs;
        for (int b = 0; b < nb; b++) { /* the last slab is the one being filled, unless it is complete */
            whisper_slab_get(w, 16 * b + 16 > n ? 0 : b, sq->sid, t->li, 16 * b + 16 > n, &ks, &vs);
            const tstt_ipack_t K = whisper_ipack_op(&ks, (size_t)hd, dk, at->k.s + h0, ss + 16 * b, NULL, 0);
            k->gemm_ipack(&K, dk, 16, w->q + r, S + 16 * b);
        }
        k->softmax_add(S, w->zero, S, n);
        for (int j = n; j < 16 * nb; j++) S[j] = 0.f;
        for (int b = 0; b < nb; b++) {
            whisper_slab_get(w, 16 * b + 16 > n ? 0 : b, sq->sid, t->li, 16 * b + 16 > n, &ks, &vs);
            const tstt_ipack_t V = whisper_ipack_op(&vs, (size_t)h0 / 16, 16, ss + 16 * b, at->v.w.s + h0, at->v.b ? at->v.b + h0 : NULL, b ? 2 : 1);
            k->gemm_ipack(&V, 16, dk, S + 16 * b, w->att + r);
        }
    }
}
static void whisper_dec_ikv(void *a, int task, int th) { /* cross-attention of one head of one sequence, integer cache */
    const wdatt_t *t = (const wdatt_t *)a;
    const wdec_t *w = t->w;
    const whisper_model_t *c = w->m->whisper;
    const tstt_kernels *k = w->m->k;
    const int s = task / t->H, hd = task % t->H, d = c->d, dk = d / t->H, h0 = hd * dk, T = c->T_enc;
    const wseq_t *sq = t->seq[s];
    const whisper_attn_t *at = &c->dec[t->li].x;
    const size_t h = (size_t)t->li * t->H + hd;
    float *S = (float *)(w->scr + (size_t)th * whisper_dec_scratch(c, w->cap));
    const tstt_ipack_t K = whisper_ipack_op(&sq->ik, h * (al16(T) / 16), dk, at->k.s + h0, sq->es, NULL, 0);
    const tstt_ipack_t V = whisper_ipack_op(&sq->iv, h * (dk / 16), T, sq->es, at->v.w.s + h0, at->v.b ? at->v.b + h0 : NULL, 1);
    for (int r = s * t->M; r < (s + 1) * t->M; r++) {
        k->gemm_ipack(&K, dk, al16(T), w->q + (size_t)r * d + h0, S);
        k->softmax_add(S, w->zero, S, T);
        k->gemm_ipack(&V, T, dk, S, w->att + (size_t)r * d + h0);
    }
}

/* M tokens each for ns sequences, at their positions pos.. (appended to the self-attention caches) -> w->h: ns * M final
 * hidden rows. The rows are computed as single steps would, so the prompt can go in one batch. */
static void whisper_step(wdec_t *w, wseq_t *const *seq, int ns, const int *toks, int M) {
    const tstt_model *m = w->m;
    const whisper_model_t *c = m->whisper;
    tstt_state *st = w->st;
    const int d = c->d, H = c->H_dec, dk = d / H, T = c->T_enc, R = ns * M;
    tstt_pool *pool = st->ctx.pool;
    watt_t j[WHISPER_BATCH];
    int most = 0;
    for (int r = 0; r < R; r++) {
        const int pos = seq[r / M]->pos + r % M;
        embed_row(&c->d_emb, toks[r], w->x + (size_t)r * d);
        m->k->add(w->x + (size_t)r * d, c->d_pos + (size_t)pos * d, d);
        most = pos + 1 > most ? pos + 1 : most;
    }
    for (int li = 0; li < c->L_dec && !st->err; li++) {
        const whisper_layer_t *l = &c->dec[li];
        WPB(7);
        m->k->layernorm(w->x, R, d, l->s_ln.g, l->s_ln.b, w->h);
        wdatt_t t = {w, j, H, seq, li, M};
        if (c->self_int) {
            qbuf_t *qb = &st->ctx.qb;
            const int u8 = tstt_gemm_u8(&st->ctx, &l->s.q.w);
            if (tstt_quantize(&st->ctx, w->h, R, d, u8, qb)) { st->err = 1; break; }
            for (int s = 0; s < ns; s++) {
                float *ss = seq[s]->self_s + (size_t)li * w->cap;
                const int pos = seq[s]->pos;
                for (int ri = 0; ri < M; ri++) {
                    if ((pos + ri) % 16 == 0) memset(ss + pos + ri, 0, sizeof(float) * 16);
                    ss[pos + ri] = qb->xs[s * M + ri];
                }
            }
            mat_t wk = l->s.k, wv = l->s.v.w;
            wk.s = w->dones, wv.s = w->dones;
            qbuf_t qbo = *qb;
            qbo.xs = w->dones;
            const mat_t *W[3] = {&l->s.q.w, &wk, &wv};
            const float *b[3] = {l->s.q.b, NULL, NULL};
            const qbuf_t *qbs[3] = {qb, &qbo, &qbo};
            float *Y[3] = {w->q, w->k, w->v};
            tstt_gemm_multi_q(&st->ctx, 3, W, b, qbs, R, Y);
            for (int r = 0; r < R; r++) whisper_self_push(w, seq[r / M]->sid, li, seq[r / M]->pos + r % M, w->k + (size_t)r * d, w->v + (size_t)r * d);
            tstt_pool_run((int64_t)R * most * d >= 1 << 17 ? pool : NULL, ns * H, whisper_dec_self_ikv, &t);
        } else {
            const mat_t *W[3] = {&l->s.q.w, &l->s.k, &l->s.v.w};
            const float *b[3] = {l->s.q.b, NULL, l->s.v.b};
            float *Y[3] = {w->q, w->k, w->v};
            if (tstt_gemm_multi(&st->ctx, 3, W, b, w->h, R, Y)) st->err = 1;
            for (int s = 0; s < ns; s++) {
                const int pos = seq[s]->pos;
                float *sk = seq[s]->self_k + (size_t)li * w->cap * d, *sv = seq[s]->self_v + (size_t)li * w->cap * d;
                const size_t r0 = (size_t)s * M * d;
                for (int hd = 0; hd < H; hd++) {
                    for (int t0 = pos; t0 < pos + M; t0++) /* whole 16-key panels are multiplied */
                        if (t0 % 16 == 0) memset(sk + ((size_t)hd * w->cap + t0) * dk, 0, sizeof(float) * 16 * (size_t)dk);
                    whisper_pack_kv(w->k + r0, w->v + r0, d, dk, hd, pos, M, w->cap, sk, sv);
                }
                j[s] = (watt_t){w->q + r0, sk, sv, w->zero, w->att + r0, M, pos + M, w->cap, d, dk, pos};
            }
            tstt_pool_run((int64_t)R * most * d >= 1 << 17 ? pool : NULL, ns * H, whisper_dec_head, &t);
        }
        linear_add(st, &l->s.o, w->att, NULL, R, w->tmp, w->x);
        WPE(7);

        WPB(8);
        m->k->layernorm(w->x, R, d, l->x_ln.g, l->x_ln.b, w->h);
        linear(st, &l->x.q, w->h, R, w->q);
        if (c->cross_int) tstt_pool_run(pool, ns * H, whisper_dec_ikv, &t);
        else {
            for (int s = 0; s < ns; s++)
                j[s] = (watt_t){w->q + (size_t)s * M * d, seq[s]->cross_k + (size_t)li * al16(T) * d, seq[s]->cross_v + (size_t)li * T * d,
                                w->zero, w->att + (size_t)s * M * d, M, T, T, d, dk, -1};
            tstt_pool_run(pool, ns * H, whisper_dec_head, &t);
        }
        linear_add(st, &l->x.o, w->att, NULL, R, w->tmp, w->x);
        WPE(8);

        WPB(9);
        m->k->layernorm(w->x, R, d, l->m_ln.g, l->m_ln.b, w->h);
        linear(st, &l->up, w->h, R, w->big);
        m->k->gelu(w->big, R * c->dff_dec);
        linear_add(st, &l->down, w->big, NULL, R, w->tmp, w->x);
        WPE(9);
#ifndef TSTT_NO_STDIO
        if (m->dump_dir[0] && seq[0]->pos == 0) { /* the last window, as in the encoder: the same one whatever the batch size */
            char nm[16];
            snprintf(nm, sizeof nm, "d%02d", li);
            dump(m, nm, w->x + (size_t)(R - M) * d, (size_t)M * d);
        }
#endif
    }
    m->k->layernorm(w->x, R, d, c->d_ln.g, c->d_ln.b, w->h);
    for (int s = 0; s < ns; s++) seq[s]->pos += M;
}

/* log softmax(logits)[id]; -inf entries (suppressed tokens) count as probability 0 */
static float whisper_logprob(const float *logits, int V, int id) {
    float mx = -INFINITY;
    double sum = 0;
    for (int i = 0; i < V; i++) mx = logits[i] > mx ? logits[i] : mx;
    for (int i = 0; i < V; i++) if (logits[i] - mx > -80.f) sum += tstt_fexp(logits[i] - mx);
    return logits[id] - mx - (float)log(sum);
}

/* Tokens -> text: concatenate the token bytes (a character may span tokens), validate UTF-8, strip outer spaces. */
static size_t whisper_decode_tokens(const tstt_model *m, const int *toks, int n_toks, char *out, size_t cap) {
    uint8_t buf[512];
    size_t blen = 0, n = 0;
    for (int i = 0; i < n_toks; i++) {
        const uint8_t *t = (const uint8_t *)m->vocab[toks[i]];
        memcpy(buf + blen, t + 1, t[0]); /* blen <= 3 here, t[0] <= 255 */
        blen += t[0];
        const size_t used = flush_byte_buf(buf, blen, 1, out, cap, &n);
        blen -= used;
        memmove(buf, buf + used, blen);
    }
    if (blen) flush_byte_buf(buf, blen, 0, out, cap, &n);
    if (!cap) return 0;
    n = utf8_safe_trim_end(out, n);
    size_t lead = 0;
#define SPACE(ch) ((ch) == ' ' || ((ch) >= '\t' && (ch) <= '\r'))
    while (lead < n && SPACE(out[lead])) lead++;
    n -= lead;
    memmove(out, out + lead, n);
    while (n > 0 && SPACE(out[n - 1])) n--;
#undef SPACE
    out[n] = 0;
    return n;
}

static int whisper_no_space_join(const tstt_state *st, const char *sample) {
    static const char *const codes[] = {"zh", "ja", "yue", "th", "lo", "my"}; /* written without spaces between words */
    if (st->translate) return 0;
    if (!st->lang[0]) return is_cjk_text(sample);
    for (int i = 0; i < 6; i++) if (strcmp(st->lang, codes[i]) == 0) return 1;
    return 0;
}

/* Runaway loops: the last tokens repeat with a short period (24 equal tokens, or 8 rounds of a 2..16 token phrase).
 * Returns the number of trailing tokens to drop (all rounds but the first), 0 if there is no loop. */
static int whisper_loop_tail(const int *t, int n) {
    for (int p = 1; p <= 16; p++) {
        const int need = p == 1 ? 24 : 8 * p;
        if (n < need) break;
        int k = 0;
        while (k < need - p && t[n - 1 - k] == t[n - 1 - k - p]) k++;
        if (k == need - p) return need - p;
    }
    return 0;
}

/* ------------------------------------------------------------------ arena layout & forward pass
 *   what the decoder reads of each of B windows: [ikv, es] (cross_int) or [cross_k, cross_v], then max of
 *     [x] + max(A: front-end and stem, B: encoder layers, C: cross-KV projections)
 *     D: decoder (overlays x, A, B, C once every window is encoded)
 * with B <= WHISPER_BATCH. An encoder window is always the full one, so the size does
 * not depend on the number of samples. The self-attention caches are allocated for the longest possible text, but only the
 * part a transcript reaches is ever written (or becomes resident). */
typedef struct {
    int NT, cap; /* threads, self-attention positions */
    size_t es, ikv, ikv_hi, cross_k, cross_v, x;
    size_t mel, mscr, stem;
    size_t hk, hv, eq_x, eq_s, escr, ezero;
    size_t ck, cv, ones, cqb_x, cqb_s, chi_tmp;
    size_t dx, dh, dtmp, dq, dk, dv, datt, dbig, dscr, dzero, dones, logits, toks, self_k, self_v, self_s, self_act, self_arc, self_hi;
    size_t total;
} whisper_layout_t;

static int whisper_plan(const tstt_model *m, int B_, int nthreads, whisper_layout_t *lo) {
    const whisper_model_t *c = m->whisper;
    memset(lo, 0, sizeof *lo);
    const int NT = lo->NT = nthreads > 1 ? nthreads : 1, cap = lo->cap = al16(WHISPER_NPROMPT + c->max_new);
    const uint64_t F = sizeof(float), T = (uint64_t)c->T_enc, d = (uint64_t)c->d, W = (uint64_t)B_, R = W * WHISPER_NPROMPT;
    uint64_t P = 0, X = 0, A = 0, B = 0, C = 0, D = 0;
#define ADD(acc, field, bytes) do { const uint64_t n_ = (bytes); if (n_ > SIZE_MAX / 64) return -1; lo->field = (size_t)n_; (acc) += al64(lo->field); } while (0)
    const uint64_t ci = c->cross_int, f32 = !ci;
    ADD(P, es, ci * W * al16(c->T_enc) * F);
    ADD(P, ikv, ci * W * whisper_ikv(c, NULL, NULL, &(wipack_t){0}, &(wipack_t){0}));
    ADD(P, ikv_hi, ci * W * c->L_dec * (al16(c->T_enc) + T) * d);
    ADD(P, cross_k, f32 * W * c->L_dec * al16(c->T_enc) * d * F);
    ADD(P, cross_v, f32 * W * c->L_dec * T * d * F);
    ADD(X, x, T * d * F);
    ADD(A, mel, 2 * T * (uint64_t)c->n_mel * F);
    ADD(A, mscr, (uint64_t)NT * TSTT_WMEL_SCRATCH_FLOATS * F);
    ADD(A, stem, (uint64_t)NT * whisper_stem_scratch(c) * F);
    ADD(B, hk, (uint64_t)al16(c->T_enc) * d * F);
    ADD(B, hv, T * d * F);
    ADD(B, eq_x, T * d);
    ADD(B, eq_s, T * F);
    ADD(B, escr, (uint64_t)NT * whisper_enc_scratch(c, whisper_rows(c, NT)));
    ADD(B, ezero, T * F);
    ADD(C, ck, T * d * F);
    ADD(C, cv, T * d * F);
    ADD(C, ones, d * F);
    ADD(C, cqb_x, ci * T * d);
    ADD(C, cqb_s, ci * T * F);
    ADD(C, chi_tmp, ci * (al16(c->T_enc) + T) * d);
    ADD(D, dx, R * d * F); ADD(D, dh, R * d * F); ADD(D, dtmp, R * d * F); ADD(D, dq, R * d * F);
    ADD(D, dk, R * d * F); ADD(D, dv, R * d * F); ADD(D, datt, R * d * F);
    ADD(D, dbig, R * c->dff_dec * F);
    ADD(D, dscr, (uint64_t)NT * whisper_dec_scratch(c, cap));
    ADD(D, dzero, (uint64_t)(c->T_enc > cap ? c->T_enc : cap) * F);
    ADD(D, dones, (uint64_t)(c->self_int ? (d > R ? d : R) : 0) * F);
    ADD(D, logits, W * (uint64_t)c->V * F);
    ADD(D, toks, W * c->max_new * sizeof(int));
    if (c->self_int) {
        const uint64_t nblk = (uint64_t)(cap / 16);
        ADD(D, self_s, W * c->L_dec * cap * F);
        ADD(D, self_act, W * c->L_dec * whisper_slab(c, NULL, 1, &(wipack_t){0}, &(wipack_t){0}));
        ADD(D, self_arc, nblk * W * c->L_dec * whisper_slab(c, NULL, 0, &(wipack_t){0}, &(wipack_t){0}));
        ADD(D, self_hi, 2 * W * c->L_dec * cap * d);
    } else {
        ADD(D, self_k, W * c->L_dec * cap * d * F);
        ADD(D, self_v, W * c->L_dec * cap * d * F);
    }
#undef ADD
    const uint64_t abc = A > B ? (A > C ? A : C) : (B > C ? B : C), total = P + (X + abc > D ? X + abc : D);
    if (total > (uint64_t)SIZE_MAX / 2) return -1;
    lo->total = (size_t)total;
    return 0;
}
static size_t whisper_arena_bytes(const tstt_model *m, int n_samples, int threads) {
    whisper_layout_t lo;
    return n_samples >= WIN && n_samples <= whisper_window(m->whisper) && whisper_plan(m, 1, threads, &lo) == 0 ? lo.total : 0;
}

typedef struct { const tstt_model *m; const float *audio; int L; float *mel, *scr; } wmel_t;
#define WMEL_CHUNK 50
static void wmel_task(void *a, int task, int th) {
    const wmel_t *j = (const wmel_t *)a;
    const int T = 2 * j->m->whisper->T_enc, Ta = tstt_mel_frames_whisper(j->L, T), t0 = task * WMEL_CHUNK;
    tstt_mel_range_whisper(j->m->window, j->m->fb, j->audio, j->L, j->m->whisper->n_mel, t0,
                           t0 + WMEL_CHUNK < Ta ? t0 + WMEL_CHUNK : Ta, j->mel, j->scr + (size_t)th * TSTT_WMEL_SCRATCH_FLOATS);
}

static void whisper_collect_err(tstt_state *st) { /* errors of the per-thread contexts */
    for (int t = 0; st->tctx && t < st->nthreads; t++) st->err |= st->tctx[t].err, st->tctx[t].err = 0;
    st->err |= st->ctx.err;
    st->ctx.err = 0;
}

/* audio (one window) -> x [T][d], the encoder output; ap: free arena memory */
static void whisper_encode(const tstt_model *m, tstt_state *st, const whisper_layout_t *lo, const float *audio, int n_samples,
                           float *x, uint8_t *const arena) {
    const whisper_model_t *c = m->whisper;
    const int T = c->T_enc, d = c->d;
    uint8_t *ap = arena;
#define CV(field) (float *)carve(&ap, lo->field)
    { /* front-end and conv stem */
        float *mel = CV(mel), *mscr = CV(mscr), *scr = CV(stem);
        const int Ta = tstt_mel_frames_whisper(n_samples, 2 * T);
        WPB(0);
        wmel_t mj = {m, audio, n_samples, mel, mscr};
        tstt_pool_run(st->ctx.pool, (Ta + WMEL_CHUNK - 1) / WMEL_CHUNK, wmel_task, &mj);
        tstt_mel_finish_whisper(mel, Ta, 2 * T, c->n_mel);
        WPE(0);
        dump(m, "mel", mel, (size_t)2 * T * c->n_mel);
        WPB(1);
        wstem_t sj = {m, st, mel, scr, x};
        tstt_pool_run(st->ctx.pool, (T + WHISPER_STRIP - 1) / WHISPER_STRIP, whisper_stem, &sj);
        whisper_collect_err(st);
        WPE(1);
        dump(m, "stem", x, (size_t)T * d);
    }
    ap = arena;
    float *hk = CV(hk), *hv = CV(hv);
    int8_t *eq_x = (int8_t *)carve(&ap, lo->eq_x);
    float *eq_s = CV(eq_s);
    uint8_t *scr = (uint8_t *)carve(&ap, lo->escr);
    float *zero = CV(ezero);
#undef CV
    const int rows = whisper_rows(c, lo->NT), nt = (T + rows - 1) / rows;
    memset(zero, 0, lo->ezero);
    whisper_pad_k(d, d / c->H_enc, T, hk);
    for (int i = 0; i < c->L_enc && !st->err; i++) {
        const whisper_layer_t *l = &c->enc[i];
        const int uq = tstt_gemm_u8(&st->ctx, &l->s.q.w), uk = tstt_gemm_u8(&st->ctx, &l->s.k), uv = tstt_gemm_u8(&st->ctx, &l->s.v.w);
        const int enc_q = tstt_gemm_q8(&l->s.q.w) && tstt_gemm_q8(&l->s.k) && tstt_gemm_q8(&l->s.v.w) && uq == uk && uk == uv;
        wenc_t e = {m, st, l, x, hk, hv, eq_x, eq_s, scr, zero, rows, enc_q, uk};
        WPB(2);
        tstt_pool_run(st->ctx.pool, nt, whisper_enc_kv, &e);
        WPE(2);
        WPB(3);
        tstt_pool_run(st->ctx.pool, nt, whisper_enc_rows, &e);
        whisper_collect_err(st);
        WPE(3);
#ifndef TSTT_NO_STDIO
        if (m->dump_dir[0]) {
            char nm[16];
            snprintf(nm, sizeof nm, "e%02d", i);
            dump(m, nm, x, (size_t)T * d);
        }
#endif
    }
    norm(m, st, &c->e_ln, x, T, d, x);
    dump(m, "enc_out", x, (size_t)T * d);
}

typedef struct { const float *ck, *cv; float *hk, *hv; int d, dk, T; } wpack_f32_t;
static void whisper_pack_kv_head(void *a, int hd, int th) {
    const wpack_f32_t *j = (const wpack_f32_t *)a;
    (void)th;
    whisper_pack_kv(j->ck, j->cv, j->d, j->dk, hd, 0, j->T, j->T, j->hk, j->hv);
}
/* x -> the packed cross-attention keys and values of every decoder layer (models without int8 projections) */
static void whisper_cross_kv(const tstt_model *m, tstt_state *st, const whisper_layout_t *lo, const float *x, wseq_t *s, uint8_t *ap) {
    const whisper_model_t *c = m->whisper;
    const int T = c->T_enc, d = c->d, dk = d / c->H_dec;
    float *ck = (float *)carve(&ap, lo->ck), *cv = (float *)carve(&ap, lo->cv);
    for (int i = 0; i < c->L_dec && !st->err; i++) {
        const whisper_layer_t *l = &c->dec[i];
        const mat_t *W[2] = {&l->x.k, &l->x.v.w};
        const float *b[2] = {NULL, l->x.v.b};
        float *Y[2] = {ck, cv}, *hk = s->cross_k + (size_t)i * al16(T) * d, *hv = s->cross_v + (size_t)i * T * d;
        if (tstt_gemm_multi(&st->ctx, 2, W, b, x, T, Y)) st->err = 1;
        wpack_f32_t pj = {ck, cv, hk, hv, d, dk, T};
        whisper_pad_k(d, dk, T, hk);
        tstt_pool_run(st->ctx.pool, c->H_dec, whisper_pack_kv_head, &pj);
    }
}

typedef struct { const whisper_model_t *c; const wseq_t *s; const float *k, *v; int8_t *hi_tmp; uint32_t *nwide; int li; } wpack_t;
/* integer sums k, v [T][d] of head task / 2 -> its keys (even tasks) or values; the high bytes go to hi_tmp */
static int8_t *whisper_hi_tmp(const wpack_t *j, int task) {
    const size_t T = (size_t)j->c->T_enc, Tp = (size_t)al16((int)T), dk = (size_t)j->c->d / j->c->H_dec, hd = (size_t)task / 2;
    return j->hi_tmp + (task % 2 ? Tp * j->c->d + hd * T * dk : hd * Tp * dk);
}
static void whisper_ipack_head(void *a, int task, int th) {
    const wpack_t *j = (const wpack_t *)a;
    const whisper_model_t *c = j->c;
    const int val = task % 2, hd = task / 2, d = c->d, dk = d / c->H_dec, T = c->T_enc, h0 = hd * dk;
    const int np = val ? dk / 16 : al16(T) / 16, nv = val ? T : dk;
    const wipack_t *o = val ? &j->s->iv : &j->s->ik;
    const size_t p0 = ((size_t)j->li * c->H_dec + hd) * np;
    int8_t *hi = whisper_hi_tmp(j, task);
    uint32_t n = 0;
    (void)th;
    for (int p = 0; p < np; p++) {
        int16_t *lo = o->lo + (p0 + p) * nv * 16;
        uint8_t *wide = o->wide + (p0 + p) * ((nv + 7) / 8);
        memset(wide, 0, (size_t)(nv + 7) / 8);
        o->off[p0 + p] = n;
        for (int i = 0; i < nv; i++, lo += 16) {
            float x[16];
            const float *v = x;
            if (val) v = j->v + (size_t)i * d + h0 + 16 * p;
            else for (int t = 0; t < 16; t++) x[t] = 16 * p + t < T ? j->k[(size_t)(16 * p + t) * d + h0 + i] : 0.f;
            if (whisper_ipack16(v, lo, hi + (size_t)n * 16)) wide[i / 8] |= (uint8_t)(1u << i % 8), n++;
        }
    }
    j->nwide[task] = n;
}
/* x -> the integer keys and values of every decoder layer: the GEMMs run with all scales 1, so they return the bare sums */
static void whisper_cross_ikv(const tstt_model *m, tstt_state *st, const whisper_layout_t *lo, const float *x, wseq_t *s, uint32_t *hi_n, uint8_t *ap) {
    const whisper_model_t *c = m->whisper;
    const int T = c->T_enc, d = c->d;
    float *ck = (float *)carve(&ap, lo->ck), *cv = (float *)carve(&ap, lo->cv), *ones = (float *)carve(&ap, lo->ones);
    int8_t *cqb_x = (int8_t *)carve(&ap, lo->cqb_x);
    float *cqb_s = (float *)carve(&ap, lo->cqb_s);
    int8_t *hi_tmp = (int8_t *)carve(&ap, lo->chi_tmp);
    qbuf_t qb = {cqb_x, cqb_s, (size_t)T * d, NULL, 0};
    int u8 = -1;
    uint32_t nwide[512]; /* H_dec <= 4096 / 16 = 256 */
    for (int i = 0; i < d; i++) ones[i] = 1.f;
    for (int i = 0; i < c->L_dec; i++) {
        mat_t W[2] = {c->dec[i].x.k, c->dec[i].x.v.w};
        for (int j = 0; j < 2; j++) {
            const int u = tstt_gemm_u8(&st->ctx, &W[j]);
            if (u != u8) { /* once: the same activations for every layer */
                if (tstt_quantize(&st->ctx, x, T, d, u8 = u, &qb)) { st->err = 1; return; }
                memset(s->es, 0, sizeof(float) * (size_t)al16(T));
                memcpy(s->es, qb.xs, sizeof(float) * (size_t)T);
                for (int t = 0; t < T; t++) qb.xs[t] = 1.f;
            }
            W[j].s = ones;
            if (tstt_gemm_ex(&st->ctx, &W[j], NULL, x, &qb, T, j ? cv : ck, NULL)) { st->err = 1; return; }
        }
        wpack_t pk = {c, s, ck, cv, hi_tmp, nwide, i};
        tstt_pool_run(st->ctx.pool, 2 * c->H_dec, whisper_ipack_head, &pk);
        for (int t = 0; t < 2 * c->H_dec; t++) { /* append the high bytes to the pool */
            const wipack_t *o = t % 2 ? &s->iv : &s->ik;
            const size_t np = (size_t)(t % 2 ? d / c->H_dec : al16(T)) / 16, p0 = ((size_t)i * c->H_dec + t / 2) * np;
            for (size_t p = 0; p < np; p++) o->off[p0 + p] += *hi_n;
            memcpy(o->hi + (size_t)*hi_n * 16, whisper_hi_tmp(&pk, t), (size_t)nwide[t] * 16);
            *hi_n += nwide[t];
        }
    }
}

/* next token of every active sequence from its row of logits */
typedef struct { const whisper_model_t *c; wseq_t *const *seq; float *logits; int stride; } wpick_t;
static void whisper_pick(void *a, int i, int th) {
    const wpick_t *p = (const wpick_t *)a;
    const whisper_model_t *c = p->c;
    wseq_t *s = p->seq[i];
    float *lg = p->logits + (size_t)i * (size_t)p->stride, bv = -INFINITY;
    const int n_text = c->no_ts < c->ts_begin ? c->no_ts : c->ts_begin; /* <|notimestamps|> and the timestamps are masked */
    int best = c->eot;
    (void)th;
    for (int k = 0; k < c->n_suppress; k++) lg[c->suppress[k]] = -INFINITY;
    for (int k = 0; s->n == 0 && k < c->n_begin; k++) lg[c->begin[k]] = -INFINITY;
    for (int k = 0; k < n_text; k++) if (lg[k] > bv) bv = lg[k], best = k;
    if (s->maybe_silent) s->sum_lp += whisper_logprob(lg, n_text, best);
    if (best == c->eot) { s->done = 1; return; }
    s->toks[s->n++] = best;
    const int drop = whisper_loop_tail(s->toks, s->n);
    s->n -= drop;
    s->done = drop || s->n == c->max_new;
}

/* transcripts (toks, n) of nseq encoded windows; ap: arena memory. Errors go to st->err. */
static void whisper_decode(const tstt_model *m, tstt_state *st, const whisper_layout_t *lo, wseq_t *seqs, int nseq, uint8_t *ap) {
    const whisper_model_t *c = m->whisper;
    const int d = c->d, V = c->V;
    wseq_t *seq[WHISPER_BATCH] = {0}; /* the sequences still running */
    int next[WHISPER_BATCH * WHISPER_NPROMPT] = {0};
#define CV(field) (float *)carve(&ap, lo->field)
    wdec_t w;
    memset(&w, 0, sizeof w);
    w.m = m; w.st = st; w.cap = lo->cap; w.nseq = nseq;
    w.x = CV(dx); w.h = CV(dh); w.tmp = CV(dtmp); w.q = CV(dq); w.k = CV(dk); w.v = CV(dv); w.att = CV(datt); w.big = CV(dbig);
    w.scr = (uint8_t *)carve(&ap, lo->dscr);
    float *zero = CV(dzero);
    w.dones = CV(dones);
    float *logits = CV(logits);
    int *tk = (int *)carve(&ap, lo->toks);
    float *sk = CV(self_k), *sv = CV(self_v), *ss = CV(self_s);
    w.self_act = (uint8_t *)carve(&ap, lo->self_act);
    w.self_arc = (uint8_t *)carve(&ap, lo->self_arc);
    w.self_hi = (int8_t *)carve(&ap, lo->self_hi);
#undef CV
    memset(zero, 0, lo->dzero);
    w.zero = zero;
    for (size_t i = 0; i < lo->dones / sizeof(float); i++) w.dones[i] = 1.f;
    const int prev_gemv_min = st->ctx.gemv_min;
    st->ctx.gemv_min = 1 << 18;

    /* prompt: <|startoftranscript|> [<|lang|> <|task|>] <|notimestamps|>. The SOT row gives the no-speech probability and,
     * for automatic detection, the language. */
    WPB(6);
    const int autod = c->multilingual && !st->lang[0], np = c->multilingual ? WHISPER_NPROMPT : 2, m0 = autod ? 1 : np;
    const int lang = c->multilingual && !autod ? whisper_find_lang(c, st->lang) : 0;
    for (int i = 0; i < nseq; i++) {
        wseq_t *s = seq[i] = &seqs[i];
        s->sid = i;
        s->toks = tk + (size_t)i * c->max_new;
        if (c->self_int) s->self_s = ss + (size_t)i * c->L_dec * lo->cap;
        else s->self_k = sk + (size_t)i * c->L_dec * lo->cap * d, s->self_v = sv + (size_t)i * c->L_dec * lo->cap * d;
        s->prompt[0] = c->sot;
        s->prompt[1] = c->multilingual ? lang : c->no_ts;
        s->prompt[2] = st->translate ? c->translate : c->transcribe;
        s->prompt[3] = c->no_ts;
        memcpy(next + i * m0, s->prompt, sizeof(int) * (size_t)m0);
    }
    whisper_step(&w, seq, nseq, next, m0);
    for (int i = 0; i < nseq; i++) { /* w.x: last rows (without detection); w.h: SOT rows */
        memcpy(w.x + (size_t)i * d, w.h + (size_t)(i * m0 + m0 - 1) * d, sizeof(float) * (size_t)d);
        if (i) memcpy(w.h + (size_t)i * d, w.h + (size_t)(i * m0) * d, sizeof(float) * (size_t)d);
    }
    gemm(st, &c->d_emb, NULL, w.h, nseq, logits);
    for (int i = 0; i < nseq; i++) {
        const float *lg = logits + (size_t)i * V;
        /* The log-probabilities only matter when the window may be silent (an extra pass over V per step otherwise). */
        seqs[i].maybe_silent = whisper_logprob(lg, V, c->no_speech) > logf(0.6f);
        if (!autod) continue;
        int best = (int)whisper_u32(c->langs + 4);
        for (int k = 1; k < c->n_langs; k++) {
            const int id = (int)whisper_u32(c->langs + 8 * k + 4);
            if (lg[id] > lg[best]) best = id;
        }
        seqs[i].prompt[1] = best;
        memcpy(next + i * (np - 1), seqs[i].prompt + 1, sizeof(int) * (size_t)(np - 1));
    }
    if (autod) {
        whisper_step(&w, seq, nseq, next, np - 1);
        for (int i = 0; i < nseq; i++) memcpy(w.x + (size_t)i * d, w.h + (size_t)(i * (np - 1) + np - 2) * d, sizeof(float) * (size_t)d);
    }
    gemm(st, &c->d_emb, NULL, w.x, nseq, logits);
    dump(m, "d_logits0", logits + (size_t)(nseq - 1) * V, (size_t)V);
    WPE(6);

    const int n_text = c->no_ts < c->ts_begin ? c->no_ts : c->ts_begin;
    mat_t head = c->d_emb;
    head.N = n_text; /* rows [n_text, V) are masked timestamp tokens, never read after SOT */
    int lstride = V;
    for (int na = nseq; na && !st->err;) {
        WPB(11);
        wpick_t pk = {c, seq, logits, lstride};
        tstt_pool_run(st->ctx.pool, na, whisper_pick, &pk);
        int k = 0;
        for (int i = 0; i < na; i++) if (!seq[i]->done) next[k] = seq[i]->toks[seq[i]->n - 1], seq[k++] = seq[i];
        WPE(11);
        if (!(na = k)) break;
        whisper_step(&w, seq, na, next, 1);
        WPB(10);
        gemm(st, &head, NULL, w.h, na, logits);
        lstride = n_text;
        WPE(10);
    }
    st->ctx.gemv_min = prev_gemv_min;
}

/* n <= WHISPER_BATCH windows of WIN samples or more -> out[i], NUL-terminated, len[i] bytes. 0, or -1 on an error. */
static int whisper_transcribe_batch(const tstt_model *m, tstt_state *st, const float *audio, const chunk_span_t *sp, int n, char *const *out,
                                    const size_t *cap, int *len) {
    const whisper_model_t *c = m->whisper;
    whisper_layout_t lo;
    if (whisper_plan(m, n, st->nthreads, &lo)) return -1;
    if (lo.total + 64 > st->arena_cap && !(st->arena_ext && lo.total <= st->arena_cap)) { /* external arenas are 64-byte aligned */
        if (st->arena_ext) return -1;
        free(st->arena);
        st->arena_cap = 0;
        if (!(st->arena = (uint8_t *)malloc(lo.total + 64))) return -1;
        st->arena_cap = lo.total + 64;
    }
    uint8_t *ap = (uint8_t *)(((uintptr_t)st->arena + 63) & ~(uintptr_t)63);
#ifdef TSTT_POISON_ARENA
    memset(ap, 0xff, lo.total);
#endif
    const int T = c->T_enc, d = c->d;
    wseq_t seqs[WHISPER_BATCH];
    memset(seqs, 0, sizeof seqs);
    float *es = (float *)carve(&ap, lo.es);
    uint8_t *ikv = (uint8_t *)carve(&ap, lo.ikv);
    int8_t *ikv_hi = (int8_t *)carve(&ap, lo.ikv_hi);
    float *ck = (float *)carve(&ap, lo.cross_k), *cv = (float *)carve(&ap, lo.cross_v);
    uint8_t *const dec = ap; /* the decoder overlays x and the encoder's memory */
    float *x = (float *)carve(&ap, lo.x);
    uint32_t ikv_hi_n = 0;
    st->err = 0;

    for (int i = 0; i < n; i++) { /* one window after the other, each on all threads */
        wseq_t *s = &seqs[i];
        whisper_encode(m, st, &lo, audio + sp[i].start, sp[i].len, x, ap);
        WPB(5);
        if (c->cross_int) {
            s->es = es + (size_t)i * al16(T);
            whisper_ikv(c, ikv + lo.ikv / (size_t)n * (size_t)i, ikv_hi, &s->ik, &s->iv);
            whisper_cross_ikv(m, st, &lo, x, s, &ikv_hi_n, ap);
        } else {
            s->cross_k = ck + (size_t)i * c->L_dec * al16(T) * d, s->cross_v = cv + (size_t)i * c->L_dec * T * d;
            whisper_cross_kv(m, st, &lo, x, s, ap);
        }
        WPE(5);
        if (st->err) return -1;
    }

    whisper_decode(m, st, &lo, seqs, n, dec);
    if (st->err) return -1;
    for (int i = 0; i < n; i++) {
        const wseq_t *s = &seqs[i];
        /* openai-whisper's silence rule: no_speech_threshold 0.6 and logprob_threshold -1 */
        const int silent = s->maybe_silent && s->sum_lp / (s->n + 1) <= -1.0;
        len[i] = silent ? 0 : (int)whisper_decode_tokens(m, s->toks, s->n, out[i], cap[i]);
        if (!len[i] && cap[i]) out[i][0] = 0;
    }
#ifndef TSTT_NO_STDIO
    if (m->dump_dir[0]) { /* token ids as floats (exact): the prompt, and the transcript */
        const wseq_t *s = &seqs[n - 1];
        float pr[WHISPER_NPROMPT];
        const int np = c->multilingual ? WHISPER_NPROMPT : 2;
        for (int i = 0; i < np; i++) pr[i] = (float)s->prompt[i];
        dump(m, "prompt", pr, (size_t)np);
        for (int i = 0; i < s->n; i++) { const float f = (float)s->toks[i]; memcpy(&s->toks[i], &f, sizeof f); }
        dump(m, "tokens", (const float *)s->toks, (size_t)s->n);
    }
#endif
    return 0;
}

static int whisper_transcribe_state(const tstt_model *m, tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap) {
    const chunk_span_t sp = {0, n_samples};
    int len = 0;
    if (n_samples > whisper_window(m->whisper)) return -1;
    if (n_samples < WIN) return 0; /* under 25 ms: nothing to transcribe */
    return whisper_transcribe_batch(m, st, audio, &sp, 1, &out, &out_cap, &len) ? -1 : len;
}

/* Long audio: texts[i] = transcript of span i (malloc). 0, or -1 on an error. */
static int whisper_transcribe_spans(const tstt_model *m, tstt_state *st, const float *audio, const chunk_span_t *spans, int n, char **texts) {
    const whisper_model_t *c = m->whisper;
    const uint64_t kv = (uint64_t)c->L_dec * (al16(c->T_enc) + c->T_enc) * c->d * (c->cross_int ? 9 : 16) / 4; /* about */
    const int wide = !c->cross_int && st->nthreads > 1; /* f32 K/V, several threads: larger batches pay */
    int B = wide ? WHISPER_BATCH : 2;
    whisper_layout_t lo;
    while (B > 1 && B * kv > (wide ? 220u : 200u) << 20) B--;
    if (B > n) B = n;
    while (B > 1 && st->arena_ext && (whisper_plan(m, B, st->nthreads, &lo) || lo.total > st->arena_cap)) B--;
    int *ord = (int *)malloc(sizeof(int) * (size_t)n);
    if (!ord) return -1;
    for (int i = 0; i < n; i++) ord[i] = i;
    int do_sort = B > 1 && n > B;
#ifndef TSTT_NO_STDIO
    if (m->dump_dir[0]) do_sort = 0; /* keep original order so activation dumps always show the last window */
#endif
    if (do_sort) { /* group similar-length windows so batched decoders finish together */
        for (int i = 1; i < n; i++) {
            const int v = ord[i], lv = spans[v].len;
            int j = i - 1;
            while (j >= 0 && spans[ord[j]].len < lv) { ord[j + 1] = ord[j]; j--; }
            ord[j + 1] = v;
        }
    }
    const int ng = (n + B - 1) / B; /* groups of (nearly) equal size */
    for (int g = 0; g < ng; g++) {
        const int i0 = (int)((int64_t)n * g / ng), i1 = (int)((int64_t)n * (g + 1) / ng);
        chunk_span_t sp[WHISPER_BATCH];
        char *out[WHISPER_BATCH];
        size_t cap[WHISPER_BATCH];
        int len[WHISPER_BATCH], k = 0;
        for (int i = i0; i < i1; i++) {
            const int idx = ord[i];
            const size_t tc = (size_t)spans[idx].len / 100 + 1024; /* >= 160 bytes/sec + headroom (multi-byte UTF-8 safe) */
            if (!(texts[idx] = (char *)malloc(tc))) { free(ord); return -1; }
            texts[idx][0] = 0;
            if (spans[idx].len >= WIN) sp[k] = spans[idx], out[k] = texts[idx], cap[k++] = tc;
        }
        if (k && whisper_transcribe_batch(m, st, audio, sp, k, out, cap, len)) { free(ord); return -1; }
    }
    free(ord);
    if (B > 1 && !st->arena_ext) { free(st->arena); st->arena = NULL; st->arena_cap = 0; } /* do not keep the large arena */
    return 0;
}

#endif /* TSTT_WHISPER */
