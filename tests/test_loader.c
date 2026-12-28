/* Loader and input robustness test. Run it under ASan + UBSan (build/asan/test_loader, built with
 * -fno-sanitize-recover=all): any memory error or undefined behaviour aborts the process.
 *
 *   test_loader MODEL.tstt [--random N] [--tmp DIR]
 *
 * 1. The unmodified model loads, and short or edge-case audio transcribes (or is rejected with -1 where it must be).
 * 2. Named malformed-file cases: header and directory mutations aimed at every validation rule
 *    (misalignment, size mismatches, bad hparams, missing NUL, NaN/Inf payloads, ...). Each mutated image is
 *    loaded from an exact-size heap buffer, so ASan sees any read past the end. Cases marked "reject" must fail to
 *    load; the others may load, and then a 1 s transcription must run cleanly.
 * 3. N seeded random mutations of the header and tensor directory (byte flips and boundary values).
 * 4. Truncated files through the mmap path (tstt_load), if --tmp is given. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tstt.h"

static uint8_t *img;
static size_t img_size;
static int failures = 0, loaded = 0, rejected = 0;
static float audio[16000];
static char text[4096];

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

#define HDR 76
#define ENT 128
static long entry(const uint8_t *b, const char *name) {
    const uint32_t n = rd32(b + 8);
    for (uint32_t i = 0; i < n; i++)
        if (strncmp((const char *)b + HDR + (size_t)ENT * i, name, 64) == 0) return HDR + (long)ENT * i;
    return -1;
}

/* load an image from an exact-size 64-byte-aligned heap copy; if it loads, run a short transcription */
static int try_image(const uint8_t *src, size_t n, int flags) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 1) != 0) { fprintf(stderr, "alloc failed\n"); exit(2); }
    memcpy(p, src, n);
    tstt_model *m = tstt_load_from_memory_ex(p, n, flags);
    int ok = m != NULL;
    if (m) {
        loaded++;
        const int r = tstt_transcribe(m, audio, 16000, text, sizeof text);
        if (r < -1) { printf("FAIL: transcribe returned %d\n", r); failures++; }
        tstt_free(m);
    } else rejected++;
    free(p);
    return ok;
}

typedef struct { const char *name; int reject; } outcome_t;

static void run_case(const char *name, int expect_reject, void (*fn)(uint8_t *, size_t *, void *), void *arg) {
    uint8_t *c = malloc(img_size);
    memcpy(c, img, img_size);
    size_t n = img_size;
    fn(c, &n, arg);
    int ok = 1;
    static const int fl[] = {0, TSTT_FLAG_Q4_GROUPED}; /* both int4 load paths */
    for (int i = 0; i < 2; i++) {
        const int l = try_image(c, n, fl[i]);
        if (expect_reject && l) ok = 0;
    }
    printf("%s case %-28s %s\n", ok ? "ok  " : "FAIL", name, expect_reject ? "(must reject)" : "(may load)");
    if (!ok) failures++;
    free(c);
}

/* ---- mutations; arg is a small struct of (entry name, field offset, value) */
typedef struct { const char *tensor; int field; uint64_t value; int width; int mode; } mut_t; /* mode 0 set, 1 mul, 2 add */
static void m_field(uint8_t *c, size_t *n, void *arg) {
    (void)n;
    const mut_t *mu = (const mut_t *)arg;
    long off = mu->tensor ? entry(c, mu->tensor) : 0;
    if (off < 0) return;
    uint8_t *p = c + off + mu->field;
    uint64_t v = mu->width == 8 ? rd64(p) : rd32(p);
    v = mu->mode == 0 ? mu->value : mu->mode == 1 ? v * mu->value : v + mu->value;
    if (mu->width == 8) wr64(p, v); else wr32(p, (uint32_t)v);
}
static void m_trunc(uint8_t *c, size_t *n, void *arg) { (void)c; *n = *(size_t *)arg; }
static void m_name(uint8_t *c, size_t *n, void *arg) { (void)n; (void)arg; memset(c + HDR, 'A', 64); }
static void m_vocab_nul(uint8_t *c, size_t *n, void *arg) {
    (void)n; (void)arg;
    long e = entry(c, "vocab");
    if (e < 0) return;
    uint64_t off = rd64(c + e + 96), nb = rd64(c + e + 104);
    for (uint64_t i = 0; i < nb; i++) if (c[off + i] == 0) c[off + i] = 'x';
}
static void m_payload(uint8_t *c, size_t *n, void *arg) { /* fill a tensor's data (or scales) with a float value */
    (void)n;
    const mut_t *mu = (const mut_t *)arg;
    long e = entry(c, mu->tensor);
    if (e < 0) return;
    const int scales = mu->field;
    uint64_t off = rd64(c + e + (scales ? 112 : 96)), nb = rd64(c + e + (scales ? 120 : 104));
    if (rd32(c + e + 64) != 0 && !scales) return; /* only f32 payloads */
    float v;
    memcpy(&v, &mu->value, 4);
    for (uint64_t i = 0; i + 4 <= nb; i += 4) memcpy(c + off + i, &v, 4);
}
typedef struct { const char *tensor; int index; uint8_t value; } byte_t;
static void m_byte(uint8_t *c, size_t *n, void *arg) { /* set one byte of a tensor's data (if the tensor exists) */
    (void)n;
    const byte_t *b = (const byte_t *)arg;
    long e = entry(c, b->tensor);
    if (e < 0 || (uint64_t)b->index >= rd64(c + e + 104)) return;
    c[rd64(c + e + 96) + (uint64_t)b->index] = b->value;
}
static void m_rename(uint8_t *c, size_t *n, void *arg) {
    (void)n;
    long e = entry(c, (const char *)arg);
    if (e >= 0) c[e] ^= 0x20;
}

static unsigned long long rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.tstt [--random N] [--tmp DIR]\n", argv[0]); return 2; }
    int nrandom = 200;
    const char *tmp = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--random") && i + 1 < argc) nrandom = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tmp") && i + 1 < argc) tmp = argv[++i];
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    img_size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    img = malloc(img_size);
    if (fread(img, 1, img_size, f) != img_size) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    for (int i = 0; i < 16000; i++) audio[i] = 0.3f * sinf(i * 0.07f) * sinf(i * 0.0011f);

    /* ---------------------------------------------------------------- 1. valid model, audio edge cases */
    {
        void *p = NULL;
        if (posix_memalign(&p, 64, img_size)) return 2;
        memcpy(p, img, img_size);
        tstt_model *m = tstt_load_from_memory(p, img_size);
        if (!m) { printf("FAIL: the unmodified model does not load\n"); return 1; }
        printf("model: %s\n", tstt_info(m));
        static const int lens[] = {0, 1, 2, 3, 159, 160, 161, 255, 256, 257, 400, 479, 480, 640, 800, 1600, 16000};
        for (unsigned i = 0; i < sizeof lens / sizeof lens[0]; i++) {
            int r = tstt_transcribe(m, audio, lens[i], text, sizeof text);
            if (r < 0) { printf("FAIL: %d samples -> %d\n", lens[i], r); failures++; }
        }
        float *z = calloc(16000, sizeof(float));
        if (tstt_transcribe(m, z, 16000, text, sizeof text) < 0) { printf("FAIL: silence\n"); failures++; }
        z[100] = NAN;
        if (tstt_transcribe(m, z, 16000, text, sizeof text) != -1) { printf("FAIL: NaN sample not rejected\n"); failures++; }
        z[100] = INFINITY;
        if (tstt_transcribe(m, z, 16000, text, sizeof text) != -1) { printf("FAIL: Inf sample not rejected\n"); failures++; }
        free(z);
        if (tstt_transcribe(m, audio, -1, text, sizeof text) != -1) { printf("FAIL: n < 0 not rejected\n"); failures++; }
        if (tstt_transcribe(m, audio, TSTT_MAX_SAMPLES + 1, text, sizeof text) != -1) { printf("FAIL: n > max not rejected\n"); failures++; }
        if (tstt_transcribe(NULL, audio, 16000, text, sizeof text) != -1) { printf("FAIL: NULL model not rejected\n"); failures++; }
        if (tstt_transcribe(m, NULL, 16000, text, sizeof text) != -1) { printf("FAIL: NULL audio not rejected\n"); failures++; }
        char small[3];
        if (tstt_transcribe(m, audio, 16000, small, sizeof small) < 0 || strlen(small) > 2) { printf("FAIL: small output buffer\n"); failures++; }
        if (tstt_transcribe(m, audio, 16000, NULL, 0) < 0) { printf("FAIL: NULL output with cap 0\n"); failures++; }
        if (tstt_set_beam(NULL, 4) != -1 || tstt_set_beam(m, 0) != -1 ||
            tstt_set_beam(m, TSTT_MAX_BEAM + 1) != -1 || tstt_set_beam(m, 1) != 0 ||
            tstt_set_hotwords(NULL, "a", 1.5f) != -1 || tstt_set_hotwords(m, "a", -0.1f) != -1 ||
            tstt_set_hotwords(m, "a", NAN) != -1 || tstt_set_hotwords(m, "a", INFINITY) != -1) {
            printf("FAIL: beam/hotword API bounds\n");
            failures++;
        }
        if (entry(img, "tdt.cfg") >= 0 || entry(img, "whisper.cfg") >= 0 || entry(img, "cohere.cfg") >= 0) {
            if (tstt_set_beam(m, 4) != -1 || tstt_set_hotwords(m, "a", 1.5f) != -1 ||
                tstt_set_hotwords(m, NULL, 0.0f) != 0) {
                printf("FAIL: beam/hotwords accepted on non-CTC model\n");
                failures++;
            }
        } else {
            char t_g1[sizeof text], t_g2[sizeof text], t_b[sizeof text], t_ar[sizeof text], t_hw[sizeof text];
            if (tstt_transcribe(m, audio, 16000, t_g1, sizeof t_g1) < 0 ||
                tstt_set_beam(m, 4) != 0 ||
                tstt_transcribe(m, audio, 16000, t_b, sizeof t_b) < 0) {
                printf("FAIL: CTC beam transcribe\n");
                failures++;
            }
            const size_t need = tstt_state_arena_bytes(m, 16000, 1);
            void *ar = NULL;
            tstt_state *st = tstt_state_new(m);
            if (!need || !st || posix_memalign(&ar, 64, need) || tstt_state_set_arena(st, ar, need) ||
                tstt_transcribe_state(m, st, audio, 16000, t_ar, sizeof t_ar) < 0 || strcmp(t_b, t_ar)) {
                printf("FAIL: CTC beam fixed arena\n");
                failures++;
            }
            if (tstt_state_set_arena(st, ar, need - 64) ||
                tstt_transcribe_state(m, st, audio, 16000, t_ar, sizeof t_ar) != -1) {
                printf("FAIL: undersized beam arena not rejected\n");
                failures++;
            }
            tstt_state_free(st);
            free(ar);
            /* Hotwords: unrelated/OOV word and zero-bonus leave output unchanged; strong bonus boosts target; clear restores. */
            if (tstt_set_hotwords(m, "zzzzz", 5.0f) != 0 ||
                tstt_transcribe(m, audio, 16000, t_hw, sizeof t_hw) < 0 || strcmp(t_b, t_hw) ||
                tstt_set_hotwords(m, "ab, cde", 0.0f) != 0 ||
                tstt_transcribe(m, audio, 16000, t_hw, sizeof t_hw) < 0 || strcmp(t_b, t_hw)) {
                printf("FAIL: neutral hotwords altered output\n");
                failures++;
            }
            if (entry(img, "vocab") >= 0 && rd32(img + 12 + 9 * 4) == 7) { /* tiny test vocab: ab, cde, as, cs */
                const char *cands[] = {"ab", "cde", "as", "cs"};
                const char *tgt = NULL;
                for (int ci = 0; ci < 4; ci++)
                    if (!strstr(t_b, cands[ci])) { tgt = cands[ci]; break; }
                if (tgt) {
                    if (tstt_set_hotwords(m, tgt, 50.0f) != 0 ||
                        tstt_transcribe(m, audio, 16000, t_hw, sizeof t_hw) < 0 || !strstr(t_hw, tgt)) {
                        printf("FAIL: hotword '%s' not boosted (base='%s' hw='%s')\n", tgt, t_b, t_hw);
                        failures++;
                    }
                }
            }
            if (tstt_set_hotwords(m, NULL, 0.0f) != 0 ||
                tstt_transcribe(m, audio, 16000, t_hw, sizeof t_hw) < 0 || strcmp(t_b, t_hw) ||
                tstt_set_beam(m, 1) != 0 ||
                tstt_transcribe(m, audio, 16000, t_g2, sizeof t_g2) < 0 || strcmp(t_g1, t_g2)) {
                printf("FAIL: clearing hotwords or restoring greedy failed\n");
                failures++;
            }
        }
        if (entry(img, "whisper.cfg") >= 0) { /* languages, tasks, long audio (chunked), caller-provided arena */
            const int bad = tstt_set_language(m, "ja") || tstt_set_language(m, "xx") != -1 || tstt_set_language(m, "english") != -1 ||
                            tstt_set_task(m, "translate") || tstt_set_task(m, "sing") != -1 || tstt_set_task(m, NULL) || tstt_set_language(m, "auto");
            if (bad) { printf("FAIL: whisper language / task API\n"); failures++; }
            const int nl = 5 * 16000;
            float *l = malloc(sizeof(float) * (size_t)nl);
            for (int i = 0; i < nl; i++) l[i] = audio[i % 16000];
            char t1[sizeof text];
            for (int t = 1; t <= 3; t++) {
                tstt_set_threads(m, t);
                if (tstt_transcribe(m, l, nl, t == 1 ? t1 : text, sizeof text) < 0) { printf("FAIL: 5 s of audio, %d threads\n", t); failures++; }
                if (t > 1 && strcmp(t1, text)) { printf("FAIL: 5 s of audio: %d threads give another transcript\n", t); failures++; }
            }
            free(l);
            const size_t need = tstt_state_arena_bytes(m, 16000, 1);
            void *ar = NULL;
            tstt_state *st = tstt_state_new(m);
            char t2[sizeof text];
            tstt_transcribe(m, audio, 16000, text, sizeof text);
            if (!need || posix_memalign(&ar, 64, need) || tstt_state_set_arena(st, ar, need) ||
                tstt_transcribe_state(m, st, audio, 16000, t2, sizeof t2) < 0 || strcmp(text, t2)) { printf("FAIL: external arena\n"); failures++; }
            if (tstt_state_set_arena(st, ar, need - 64) || tstt_transcribe_state(m, st, audio, 16000, t2, sizeof t2) != -1) {
                printf("FAIL: small external arena not refused\n"); failures++;
            }
            tstt_state_free(st);
            free(ar);
        }
        tstt_free(m);
        free(p);
        /* misaligned in-memory image must be refused, not used */
        uint8_t *q = malloc(img_size + 64);
        uint8_t *mis = (uint8_t *)(((uintptr_t)q + 63) & ~(uintptr_t)63) + 4;
        memcpy(mis, img, img_size - 4 > img_size ? 0 : img_size - 4);
        if (tstt_load_from_memory(mis, img_size - 4)) { printf("FAIL: misaligned buffer accepted\n"); failures++; }
        free(q);
        printf("%s audio edge cases\n", failures ? "FAIL" : "ok  ");
    }

    /* ---------------------------------------------------------------- 2. named malformed files */
    const int is_cohere = entry(img, "cohere.cfg") >= 0;
    const int is_whisper = entry(img, "whisper.cfg") >= 0;
    const char *wname = is_cohere ? "e0.ffn1.gate.w" : is_whisper ? "e0.m.up.w" : "l0.ffn1.l1.w";
    const uint32_t dtype_ffn = (uint32_t)(entry(img, wname) >= 0 ? rd32(img + entry(img, wname) + 64) : 0);
    const int quant = dtype_ffn == 1 || dtype_ffn == 2;
    size_t half = img_size / 2, h100 = 100;
    if (is_whisper) {
        static const struct { const char *name; int reject; mut_t mu; } wm[] = {
            {"ntensors_huge", 1, {NULL, 8, 0x7fffffff, 4, 0}},
            {"bad_magic", 1, {NULL, 0, 0x54535455, 4, 0}},
            {"version_99", 1, {NULL, 4, 99, 4, 0}},
            {"version_3", 1, {NULL, 4, 3, 4, 0}},
            {"ntensors_0", 1, {NULL, 8, 0, 4, 0}},
            {"hdr_mismatch", 1, {NULL, 12, 99, 4, 0}},
            {"offset_oob", 1, {"e0.m.up.w", 96, 1ull << 40, 8, 0}},
            {"shape_big", 1, {"e0.m.up.w", 72, 100, 4, 1}},
            {"offset_misaligned", 1, {"e0.m.up.w", 96, 4, 8, 2}},
            {"nbytes_mismatch", 1, {"e0.m.up.w", 104, (uint64_t)-4, 8, 2}},
            {"emb_rows", 1, {"d.emb.w", 72, 1, 4, 2}},
            {"pos_rows", 1, {"e.pos", 72, 1, 4, 2}},
            {"cfg_short", 1, {"whisper.cfg", 104, 100, 8, 0}},
            {"tok_bytes_shape", 1, {"tok.bytes", 72, 1, 4, 2}},
        };
        for (size_t i = 0; i < sizeof wm / sizeof wm[0]; i++) { mut_t a = wm[i].mu; run_case(wm[i].name, wm[i].reject, m_field, &a); }
        mut_t so = {"e0.m.up.w", 112, 1ull << 40, 8, 0}, gz = {"e0.m.up.w", 88, 0, 4, 0};
        run_case("scale_oob", quant, m_field, &so);
        run_case("group_zero", quant, m_field, &gz);
        run_case("truncated_half", 1, m_trunc, &half);
        run_case("truncated_hdr", 1, m_trunc, &h100);
        run_case("name_no_nul", 1, m_name, NULL);
        static const char *const need[] = {"whisper.cfg", "tok.bytes", "d.emb.w", "e.pos", "d1.x.k.w", "e.ln.g", "sub.c1.b"};
        for (size_t i = 0; i < sizeof need / sizeof need[0]; i++) {
            char nm[64];
            snprintf(nm, sizeof nm, "missing %s", need[i]);
            run_case(nm, 1, m_rename, (void *)need[i]);
        }
        /* whisper.cfg: one byte per field (index 4 * field + byte); 29 u32, then languages (8 bytes each), suppressed ids */
        static const struct { const char *name; int reject; byte_t b; } wb[] = {
            {"cfg_version", 1, {"whisper.cfg", 0, 99}}, {"cfg_arch", 1, {"whisper.cfg", 4, 9}},
            {"cfg_layers_0", 1, {"whisper.cfg", 4 * 11, 0}}, {"cfg_layers_huge", 1, {"whisper.cfg", 4 * 11 + 3, 0x7f}},
            {"cfg_heads_0", 1, {"whisper.cfg", 4 * 12, 0}}, {"cfg_heads_3", 1, {"whisper.cfg", 4 * 12, 3}},
            {"cfg_n_fft", 1, {"whisper.cfg", 4 * 7, 0}}, {"cfg_T_enc_huge", 1, {"whisper.cfg", 4 * 10 + 2, 1}},
            {"cfg_V_huge", 1, {"whisper.cfg", 4 * 15 + 3, 0x7f}}, {"cfg_multilingual_2", 1, {"whisper.cfg", 4 * 16, 2}},
            {"cfg_sot_oob", 1, {"whisper.cfg", 4 * 17 + 2, 1}}, {"cfg_eot_oob", 1, {"whisper.cfg", 4 * 18 + 3, 0xff}},
            {"cfg_ts_begin_oob", 1, {"whisper.cfg", 4 * 23, 200}}, {"cfg_ts_begin_0", 0, {"whisper.cfg", 4 * 23, 0}},
            {"cfg_max_new_0", 1, {"whisper.cfg", 4 * 24, 0}}, {"cfg_max_new_big", 1, {"whisper.cfg", 4 * 24, 37}},
            {"cfg_max_new_36", 0, {"whisper.cfg", 4 * 24, 36}}, {"cfg_n_langs", 1, {"whisper.cfg", 4 * 25, 3}},
            {"cfg_n_suppress", 1, {"whisper.cfg", 4 * 26 + 3, 0x40}}, {"cfg_lang_id_oob", 1, {"whisper.cfg", 4 * 29 + 5, 1}},
            {"cfg_suppress_oob", 1, {"whisper.cfg", 4 * 29 + 16 + 1, 1}}, {"cfg_eot_is_text", 0, {"whisper.cfg", 4 * 18, 1}},
            {"tok_len_overrun", 1, {"tok.bytes", 0, 255}}, /* shifts every later length byte: must stay in bounds */
        };
        for (size_t i = 0; i < sizeof wb / sizeof wb[0]; i++) { byte_t a = wb[i].b; run_case(wb[i].name, wb[i].reject, m_byte, &a); }
        const float fnan = NAN, finf = INFINITY;
        mut_t pn = {"fe.window", 0, 0, 4, 0}, ps = {"d.emb.w", 1, 0, 4, 0}, pi = {"e.pos", 0, 0, 4, 0}, pd = {"d.pos", 0, 0, 4, 0};
        memcpy(&pn.value, &fnan, 4); memcpy(&ps.value, &fnan, 4); memcpy(&pi.value, &finf, 4); memcpy(&pd.value, &fnan, 4);
        run_case("window_nan", 0, m_payload, &pn);
        run_case("emb_scales_nan", 0, m_payload, &ps);
        run_case("enc_pos_inf", 0, m_payload, &pi);
        run_case("dec_pos_nan", 0, m_payload, &pd);
    } else if (is_cohere) {
        mut_t cm[] = {
            {NULL, 8, 0x7fffffff, 4, 0},                 /*  0 ntensors_huge */
            {NULL, 0, 0x54535455, 4, 0},                 /*  1 bad magic */
            {NULL, 4, 99, 4, 0},                         /*  2 bad version */
            {NULL, 8, 0, 4, 0},                          /*  3 n_tensors 0 */
            {NULL, 12, 99, 4, 0},                        /*  4 header L_enc mismatch */
            {"e0.ffn1.gate.w", 96, 1ull << 40, 8, 0},    /*  5 offset_oob */
            {"e0.ffn1.gate.w", 112, 1ull << 40, 8, 0},   /*  6 scale_oob */
            {"e0.ffn1.gate.w", 72, 100, 4, 1},           /*  7 shape_big */
            {"e0.ffn1.gate.w", 88, 0, 4, 0},             /*  8 group_zero */
            {"e0.ffn1.gate.w", 96, 4, 8, 2},             /*  9 offset misaligned */
            {"e0.ffn1.gate.w", 104, (uint64_t)-4, 8, 2}, /* 10 nbytes mismatch */
            {"d.emb.w", 72, 1, 4, 2},                    /* 11 emb rows != V */
            {"tok.meta", 104, (uint64_t)-2, 8, 2},       /* 12 tok.meta truncated */
            {"cohere.cfg", 104, 100, 8, 0},              /* 13 cohere.cfg too short */
        };
        run_case("ntensors_huge", 1, m_field, &cm[0]);
        run_case("bad_magic", 1, m_field, &cm[1]);
        run_case("version_99", 1, m_field, &cm[2]);
        run_case("ntensors_0", 1, m_field, &cm[3]);
        run_case("hdr_mismatch", 1, m_field, &cm[4]);
        run_case("offset_oob", 1, m_field, &cm[5]);
        run_case("scale_oob", quant, m_field, &cm[6]);
        run_case("shape_big", 1, m_field, &cm[7]);
        run_case("group_zero", quant, m_field, &cm[8]);
        run_case("offset_misaligned", 1, m_field, &cm[9]);
        run_case("nbytes_mismatch", 1, m_field, &cm[10]);
        run_case("emb_rows", 1, m_field, &cm[11]);
        run_case("tok_meta_short", 1, m_field, &cm[12]);
        run_case("cfg_short", 1, m_field, &cm[13]);
        run_case("truncated_half", 1, m_trunc, &half);
        run_case("truncated_hdr", 1, m_trunc, &h100);
        run_case("name_no_nul", 1, m_name, NULL);
        run_case("vocab_no_nul", 1, m_vocab_nul, NULL);
        run_case("missing_cohere_cfg", 1, m_rename, (void *)"cohere.cfg");
        run_case("missing_tok_meta", 1, m_rename, (void *)"tok.meta");
        run_case("missing_d_emb", 1, m_rename, (void *)"d.emb.w");
        byte_t bver = {"cohere.cfg", 0, 99}, btok = {"cohere.cfg", 21 * 4 + 3, 1};
        byte_t bdk = {"cohere.cfg", 5 * 4 + 1, 2}; /* dk_enc += 512 (> COHERE_MAX_DK=256) */
        run_case("cfg_bad_ver", 1, m_byte, &bver);
        run_case("cfg_eos_oob", 1, m_byte, &btok);
        run_case("cfg_dk_gt_256", 1, m_byte, &bdk);
    } else {
    mut_t mu[] = {
        {NULL, 8, 0x7fffffff, 4, 0},                 /*  0 ntensors_huge */
        {NULL, 12 + 4 * 2, 0, 4, 0},                 /*  1 heads_zero */
        {NULL, 12 + 4 * 3, 16, 4, 0},                /*  2 dff_small */
        {NULL, 12 + 4 * 1, (uint64_t)-4, 4, 2},      /*  3 d_small (d - 4) */
        {NULL, 12 + 4 * 9, 1 << 20, 4, 0},           /*  4 nvocab_huge */
        {"l0.ffn1.l1.w", 96, 1ull << 40, 8, 0},      /*  5 offset_oob */
        {"l0.ffn1.l1.w", 112, 1ull << 40, 8, 0},     /*  6 scale_oob */
        {"l0.ffn1.l1.w", 72, 100, 4, 1},             /*  7 shape_big (N x100) */
        {"l0.att.q.w", 76, 10, 4, 1},                /*  8 K_big (K x10) */
        {NULL, 12 + 4 * 4, 3001, 4, 0},              /*  9 ksz_big */
        {"l0.ffn1.l1.w", 88, 0, 4, 0},               /* 10 group_zero */
        {"l0.ffn1.l1.w", 96, 4, 8, 2},               /* 11 offset misaligned */
        {"l0.ffn1.l1.w", 104, (uint64_t)-4, 8, 2},   /* 12 nbytes mismatch */
        {"l0.ffn1.l1.w", 120, (uint64_t)-4, 8, 2},   /* 13 scale_nbytes mismatch */
        {"l0.ffn1.l1.w", 68, 0, 4, 0},               /* 14 ndim 0 */
        {"l0.ffn1.l1.w", 68, 5, 4, 0},               /* 15 ndim 5 */
        {"l0.ffn1.l1.w", 64, 9, 4, 0},               /* 16 unknown dtype */
        {"l0.ffn1.l1.w", 72, 0, 4, 0},               /* 17 zero dim */
        {NULL, 12 + 4 * 5, 81, 4, 0},                /* 18 n_mels != 80 */
        {NULL, 12 + 4 * 6, 1024, 4, 0},              /* 19 n_fft != 512 */
        {NULL, 12 + 4 * 7, 128, 4, 0},               /* 20 hop != 160 */
        {NULL, 12 + 4 * 8, 512, 4, 0},               /* 21 win != 400 */
        {NULL, 12 + 4 * 11, 4, 4, 2},                /* 22 sub channels != d */
        {NULL, 12 + 4 * 4, 1, 4, 2},                 /* 23 ksz even */
        {NULL, 12 + 4 * 4, 255, 4, 0},               /* 24 ksz 255 (tensor mismatch) */
        {NULL, 4, 3, 4, 0},                          /* 25 version 3 */
        {NULL, 0, 0x54535455, 4, 0},                 /* 26 bad magic */
        {NULL, 8, 0, 4, 0},                          /* 27 n_tensors 0 */
        {NULL, 12, 33, 4, 0},                        /* 28 n_layers 33 */
        {NULL, 12, 0, 4, 0},                         /* 29 n_layers 0 */
        {"vocab", 72, 1, 4, 2},                      /* 30 vocab nbytes/shape +1 */
        {"dec.w", 72, 1, 4, 2},                      /* 31 dec rows != vocab+1 */
        {"sub.conv0.w", 96, 1ull << 40, 8, 0},       /* 32 f32 tensor offset oob */
        {"l0.att.u", 72, 2, 4, 1},                   /* 33 vector length x2 */
        {NULL, 12 + 4 * 1, 0x7ffffffc, 4, 0},        /* 34 d huge */
        {NULL, 12 + 4 * 3, 0xfffffff0u, 4, 0},       /* 35 dff huge */
        {NULL, 4, 1, 4, 0},                          /* 36 version 1 (with a TDT head: hp[14] != 0 -> reject) */
        {NULL, 4, 2, 4, 0},                          /* 37 version 2 (without a TDT head -> reject) */
        {NULL, 12 + 4 * 14, 17, 4, 0},               /* 38 TDT hidden size not a multiple of 16 */
        {NULL, 12 + 4 * 15, 1u << 20, 4, 0},         /* 39 TDT joint size huge */
        {"tdt.out.w", 72, 1, 4, 2},                  /* 40 joint output rows +1 */
    };
    const int has_tdt = entry(img, "tdt.cfg") >= 0;
    const int has_dec = entry(img, "dec.w") >= 0;      /* TDT-only files (parakeet-tdt-0.6b) have no CTC head */
    const int has_lstm2 = entry(img, "tdt.l1.w") >= 0; /* 2-layer prediction LSTM */
    run_case("ntensors_huge", 1, m_field, &mu[0]);
    run_case("heads_zero", 1, m_field, &mu[1]);
    run_case("dff_small", 1, m_field, &mu[2]);
    run_case("d_small", 1, m_field, &mu[3]);
    run_case("nvocab_huge", 1, m_field, &mu[4]);
    run_case("offset_oob", 1, m_field, &mu[5]);
    run_case("scale_oob", quant, m_field, &mu[6]);
    run_case("shape_big", 1, m_field, &mu[7]);
    run_case("K_big", 1, m_field, &mu[8]);
    run_case("ksz_big", 1, m_field, &mu[9]);
    run_case("truncated_half", 1, m_trunc, &half);
    run_case("truncated_hdr", 1, m_trunc, &h100);
    run_case("group_zero", quant, m_field, &mu[10]);
    run_case("offset_misaligned", 1, m_field, &mu[11]);
    run_case("nbytes_mismatch", 1, m_field, &mu[12]);
    run_case("scale_nbytes_mismatch", quant, m_field, &mu[13]);
    run_case("ndim_0", 1, m_field, &mu[14]);
    run_case("ndim_5", 1, m_field, &mu[15]);
    run_case("dtype_9", 1, m_field, &mu[16]);
    run_case("zero_dim", 1, m_field, &mu[17]);
    run_case("hp_nmels", 1, m_field, &mu[18]);
    run_case("hp_nfft", 1, m_field, &mu[19]);
    run_case("hp_hop", 1, m_field, &mu[20]);
    run_case("hp_win", 1, m_field, &mu[21]);
    run_case("hp_subch", 1, m_field, &mu[22]);
    run_case("ksz_even", 1, m_field, &mu[23]);
    run_case("ksz_255", 1, m_field, &mu[24]);
    run_case("version_3", 1, m_field, &mu[25]);
    run_case(has_tdt ? "version_1_with_tdt" : "version_1", !has_tdt ? 0 : 1, m_field, &mu[36]);
    run_case(has_tdt ? "version_2" : "version_2_without_tdt", !has_tdt, m_field, &mu[37]);
    run_case("tdt_hidden_17", 1, m_field, &mu[38]);
    run_case("tdt_joint_huge", 1, m_field, &mu[39]);
    if (has_tdt) {
        byte_t b0 = {"tdt.cfg", 0, 0}, b1 = {"tdt.cfg", 1, 0}, b2 = {"tdt.cfg", 1, 200}, bz[5], bmax = {"tdt.cfg", 2, 255};
        run_case("tdt_max_symbols_0", 1, m_byte, &b0);
        run_case("tdt_n_durations_0", 1, m_byte, &b1);
        run_case("tdt_n_durations_200", 1, m_byte, &b2);
        run_case("tdt_joint_rows", 1, m_field, &mu[40]);
        run_case("missing_tdt_out", 1, m_rename, (void *)"tdt.out.w");
        run_case("missing_tdt_cfg", 1, m_rename, (void *)"tdt.cfg");
        run_case("tdt_duration_255", 0, m_byte, &bmax);
        if (has_lstm2) { /* tdt.cfg ends with the LSTM layer count byte */
            const long ce = entry(img, "tdt.cfg");
            const int li = 2 + img[rd64(img + ce + 96) + 1];
            byte_t l0 = {"tdt.cfg", li, 0}, l5 = {"tdt.cfg", li, 5}, l1 = {"tdt.cfg", li, 1};
            run_case("tdt_lstm_layers_0", 1, m_byte, &l0);
            run_case("tdt_lstm_layers_5", 1, m_byte, &l5);
            run_case("tdt_lstm_layers_1", 0, m_byte, &l1); /* loads: layer 1 weights are then unused */
            run_case("missing_tdt_l1", 1, m_rename, (void *)"tdt.l1.w");
            run_case("missing_tdt_l1_bias", 1, m_rename, (void *)"tdt.l1.b");
        }
        /* every duration 0: the max_symbols guard (and forced blank advance) must still end the decoding */
        uint8_t *c = malloc(img_size);
        memcpy(c, img, img_size);
        size_t n = img_size;
        for (int i = 0; i < 5; i++) { bz[i].tensor = "tdt.cfg"; bz[i].index = 2 + i; bz[i].value = 0; m_byte(c, &n, &bz[i]); }
        if (!try_image(c, n, 0)) { printf("FAIL: all-zero durations rejected\n"); failures++; }
        else printf("ok   case %-28s (loads, decoding terminates)\n", "tdt_durations_all_0");
        free(c);
    }
    run_case("bad_magic", 1, m_field, &mu[26]);
    run_case("ntensors_0", 1, m_field, &mu[27]);
    run_case("nlayers_33", 1, m_field, &mu[28]);
    run_case("nlayers_0", 1, m_field, &mu[29]);
    run_case("vocab_size_mismatch", 1, m_field, &mu[30]);
    if (has_dec) run_case("dec_rows", 1, m_field, &mu[31]);
    run_case("f32_offset_oob", 1, m_field, &mu[32]);
    run_case("vector_len", 1, m_field, &mu[33]);
    run_case("d_huge", 1, m_field, &mu[34]);
    run_case("dff_huge", 1, m_field, &mu[35]);
    run_case("name_no_nul", 1, m_name, NULL);
    run_case("vocab_no_nul", 1, m_vocab_nul, NULL);
    if (has_dec) run_case(has_tdt ? "missing_dec_tdt_only" : "missing_dec", !has_tdt, m_rename, (void *)"dec.w");
    run_case("missing_out_ln", 1, m_rename, (void *)"l0.out.ln.g");
    const float fnan = NAN, finf = INFINITY;
    mut_t pn = {"fe.window", 0, 0, 4, 0}, ps = {"l0.ffn1.l1.w", 1, 0, 4, 0}, pi = {"sub.conv0.w", 0, 0, 4, 0};
    memcpy(&pn.value, &fnan, 4); memcpy(&ps.value, &fnan, 4); memcpy(&pi.value, &finf, 4);
    run_case("window_nan", 0, m_payload, &pn);
    run_case("scales_nan", 0, m_payload, &ps);
    run_case("conv0_inf", 0, m_payload, &pi);
    }

    /* ---------------------------------------------------------------- 3. random header/directory mutations */
    const uint32_t nt = rd32(img + 8);
    const size_t meta = HDR + (size_t)ENT * nt;
    uint8_t *c = malloc(img_size);
    int rl0 = loaded, rr0 = rejected;
    for (int it = 0; it < nrandom; it++) {
        memcpy(c, img, img_size);
        const int kind = (int)(rnd() % 3), nm = 1 + (int)(rnd() % 4);
        for (int j = 0; j < nm; j++) {
            const size_t pos = (size_t)(rnd() % meta);
            if (kind == 0) c[pos] ^= (uint8_t)(1u << (rnd() % 8));                       /* bit flip */
            else if (kind == 1) c[pos] = (uint8_t)rnd();                                  /* random byte */
            else {                                                                        /* boundary u32 */
                static const uint32_t B[] = {0, 1, 2, 3, 15, 16, 17, 63, 64, 65, 0x7fffffff, 0x80000000u, 0xffffffffu, 1u << 20};
                size_t p4 = pos & ~(size_t)3;
                if (p4 + 4 <= meta) wr32(c + p4, B[rnd() % (sizeof B / sizeof B[0])]);
            }
        }
        size_t n = img_size;
        if (rnd() % 16 == 0) n = (size_t)(rnd() % img_size); /* sometimes also truncate */
        try_image(c, n, (int)(rnd() % 2));
    }
    free(c);
    printf("ok   %d random mutations: %d loaded and ran, %d rejected\n", nrandom, loaded - rl0, rejected - rr0);

    /* ---------------------------------------------------------------- 4. truncated files via mmap */
    if (tmp) {
        static const double fr[] = {0.0, 0.001, 0.5, 0.999};
        for (int i = 0; i < 4; i++) {
            char path[1024];
            snprintf(path, sizeof path, "%s/trunc%d.tstt", tmp, i);
            FILE *o = fopen(path, "wb");
            if (!o) { perror(path); return 2; }
            fwrite(img, 1, (size_t)(img_size * fr[i]), o);
            fclose(o);
            tstt_model *m = tstt_load(path);
            if (m) { printf("FAIL: truncated file %s loaded\n", path); failures++; tstt_free(m); }
            remove(path);
        }
        printf("ok   truncated files through tstt_load (mmap)\n");
    }
    printf("%s: %d loads, %d rejections, %d failures\n", failures ? "FAIL" : "PASS", loaded, rejected, failures);
    free(img);
    return failures != 0;
}
