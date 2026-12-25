/* Helpers shared by the encoder-decoder models (cohere.inc, whisper.inc), included by src/model.c before them: tied
 * embedding lookup, strict UTF-8 output of byte tokens, script check for joining chunk transcripts. */
static inline size_t al64(size_t n) { return (n + 63) & ~(size_t)63; }

#ifndef TSTT_NO_STDIO
/* weight storage part of tstt_info() */
static TSTT_COLD void weights_desc(const tstt_model *m, int flags, char *wdesc, size_t cap) {
    if (m->n_q4)
        snprintf(wdesc, cap, "int4 (%d matrices%s)%s", m->n_q4,
                 (flags & TSTT_FLAG_Q4_GROUPED) ? ", grouped" : " -> int8 at load", m->n_i8 ? " + int8" : "");
    else if (m->n_f16)
        snprintf(wdesc, cap, "f16 (%d matrices%s)%s", m->n_f16,
                 m->k->gemm_f16 && !(flags & TSTT_FLAG_DEQUANT) ? ", f16 GEMM" : " -> f32 at load", m->n_i8 ? " + int8" : "");
    else snprintf(wdesc, cap, "%s", m->n_i8 ? "int8 per-channel" : "f32");
    if (m->n_file_wsum) snprintf(wdesc + strlen(wdesc), cap - strlen(wdesc), " (row sums: %d)", m->n_file_wsum);
}
#endif

/* Embed lookup for one row of tied d_emb (supports f32, f16, per-channel int8, grouped int8). */
static void embed_row(const mat_t *E, int id, float *out) {
    const int K = E->K;
    if (E->f) {
        memcpy(out, E->f + (size_t)id * K, sizeof(float) * (size_t)K);
    } else if (E->h) {
        const uint16_t *h = E->h + (size_t)id * K;
        for (int k = 0; k < K; k++) out[k] = f16_to_f32(h[k]);
    } else if (E->G == K) {
        const int8_t *q = E->q + (size_t)id * K;
        const float sc = E->s[id];
        for (int k = 0; k < K; k++) out[k] = (float)q[k] * sc;
    } else {
        const int G = E->G, NG = K / G;
        const int8_t *q = E->q + (size_t)id * K;
        const float *sc = E->s + (size_t)id * NG;
        for (int g = 0; g < NG; g++) {
            const float s = sc[g];
            const int8_t *qg = q + (size_t)g * G;
            float *og = out + (size_t)g * G;
            for (int j = 0; j < G; j++) og[j] = (float)qg[j] * s;
        }
    }
}

/* ------------------------------------------------------------------ UTF-8 safe token decoding */
static void utf8_emit_byte(char *out, size_t cap, size_t *n, unsigned char b) {
    if (*n + 1 < cap) out[(*n)++] = (char)b;
}
static void utf8_emit_replacement(char *out, size_t cap, size_t *n) {
    if (*n + 3 < cap) {
        out[(*n)++] = (char)0xEF;
        out[(*n)++] = (char)0xBF;
        out[(*n)++] = (char)0xBD;
    }
}

/* Flush accumulated byte-fallback bytes with strict UTF-8 validation (invalid runs -> U+FFFD).
 * When keep_tail != 0 (buffer full mid-run), stops before an incomplete trailing UTF-8 sequence and returns the
 * number of bytes consumed so the caller can carry the 1..3 tail bytes into the next flush without splitting a char. */
static size_t flush_byte_buf(const uint8_t *buf, size_t len, int keep_tail, char *out, size_t cap, size_t *n) {
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = buf[i];
        if (b0 < 0x80) {
            utf8_emit_byte(out, cap, n, b0);
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0) {
            if (keep_tail && i + 1 >= len) break;
            if (i + 1 < len && (buf[i + 1] & 0xC0) == 0x80 && b0 >= 0xC2) {
                if (*n + 2 < cap) { out[(*n)++] = (char)b0; out[(*n)++] = (char)buf[i + 1]; }
                i += 2;
            } else { utf8_emit_replacement(out, cap, n); i += 1; }
        } else if ((b0 & 0xF0) == 0xE0) {
            if (keep_tail && i + 2 >= len) break;
            if (i + 2 < len && (buf[i + 1] & 0xC0) == 0x80 && (buf[i + 2] & 0xC0) == 0x80) {
                const uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(buf[i + 1] & 0x3F) << 6) | (buf[i + 2] & 0x3F);
                if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                    if (*n + 3 < cap) { out[(*n)++] = (char)b0; out[(*n)++] = (char)buf[i + 1]; out[(*n)++] = (char)buf[i + 2]; }
                    i += 3;
                } else { utf8_emit_replacement(out, cap, n); i += 1; }
            } else { utf8_emit_replacement(out, cap, n); i += 1; }
        } else if ((b0 & 0xF8) == 0xF0) {
            if (keep_tail && i + 3 >= len) break;
            if (i + 3 < len && (buf[i + 1] & 0xC0) == 0x80 && (buf[i + 2] & 0xC0) == 0x80 && (buf[i + 3] & 0xC0) == 0x80) {
                const uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(buf[i + 1] & 0x3F) << 12) |
                                    ((uint32_t)(buf[i + 2] & 0x3F) << 6) | (buf[i + 3] & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    if (*n + 4 < cap) {
                        out[(*n)++] = (char)b0; out[(*n)++] = (char)buf[i + 1];
                        out[(*n)++] = (char)buf[i + 2]; out[(*n)++] = (char)buf[i + 3];
                    }
                    i += 4;
                } else { utf8_emit_replacement(out, cap, n); i += 1; }
            } else { utf8_emit_replacement(out, cap, n); i += 1; }
        } else {
            utf8_emit_replacement(out, cap, n);
            i += 1;
        }
    }
    return i;
}

/* Back up length n so out[0..n-1] never ends mid-UTF-8 codepoint. */
static size_t utf8_safe_trim_end(const char *out, size_t n) {
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && ((unsigned char)out[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) return 0;
    const unsigned char lead = (unsigned char)out[i - 1];
    size_t need = 1;
    if (lead < 0x80) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    else return i - 1;
    return (n - (i - 1) == need) ? n : (i - 1);
}

/* CJK script check for auto-language chunk joining (matches processing_cohere_asr_v2.py). */
static int is_cjk_text(const char *s) {
    int cjk = 0, total = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; ) {
        uint32_t cp = 0;
        if (*p < 0x80) {
            cp = *p++;
            if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) total++;
            continue;
        } else if ((*p & 0xE0) == 0xC0 && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F); p += 2;
        } else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
            cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3;
        } else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
            cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
                 ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F); p += 4;
        } else { p++; continue; }
        int is_cjk = (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                     (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
                     (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFF66 && cp <= 0xFF9F) ||
                     (cp >= 0x20000 && cp <= 0x2CEAF);
        if (is_cjk) { cjk++; total++; }
        else if (cp >= 0x00C0) total++;
    }
    return total > 0 && 2 * cjk > total;
}
