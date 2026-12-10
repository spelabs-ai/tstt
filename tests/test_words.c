/* Word timestamp test: tstt_transcribe_words / tstt_transcribe_chunked_words against the plain calls.
 *
 *   test_words MODEL.tstt AUDIO.wav
 *   test_words --refused COHERE.tstt AUDIO.wav
 *
 * The transcript must be the same bytes as without words; the words must be exactly the space-separated tokens of the
 * transcript, in order, with start < end and non-decreasing starts inside the audio; the count must survive a
 * too-small array; chunked results must not depend on the thread count, also when out_cap cuts the transcript short
 * (a cut word keeps the bytes that fit and the times of the whole word). Model and audio are real files (the models
 * are not in git); with a CTC-only or a TDT model both heads are run when the file has both. --refused checks a
 * model without word timestamps (Cohere): both calls return -1 and leave an empty transcript and no words. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tstt.h"

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; fprintf(stderr, "FAIL line %d: ", __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

/* Two encoder frames of the coarser model (80 ms): the last frame may reach a little past the last sample. */
#define SLACK 0.16

static void check_words(const char *what, const char *text, const tstt_word *w, int n, double seconds) {
    int k = 0;
    const char *p = text;
    float prev = 0.f;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *e = p;
        while (*e && *e != ' ') e++;
        CHECK(k < n, "%s: transcript has more words than the %d reported", what, n);
        if (k >= n) return;
        CHECK(w[k].off == (int)(p - text) && w[k].len == (int)(e - p), "%s: word %d is [%d,+%d), the text has [%d,+%d)", what, k, w[k].off, w[k].len, (int)(p - text), (int)(e - p));
        CHECK(w[k].start < w[k].end, "%s: word %d ends (%.3f) no later than it starts (%.3f)", what, k, w[k].end, w[k].start);
        CHECK(w[k].start >= prev, "%s: word %d starts (%.3f) before the previous word (%.3f)", what, k, w[k].start, prev);
        CHECK(w[k].start >= 0.f && w[k].end <= seconds + SLACK, "%s: word %d [%.3f, %.3f] outside the %.2f s audio", what, k, w[k].start, w[k].end, seconds);
        prev = w[k].start;
        k++;
        p = e;
    }
    CHECK(k == n, "%s: %d words in the text, %d reported", what, k, n);
}

static int refused(const char *model, const char *wav) {
    float *a = NULL;
    int n = 0;
    if (tstt_read_wav(wav, &a, &n)) { fprintf(stderr, "cannot read %s\n", wav); return 2; }
    tstt_model *m = tstt_load(model);
    if (!m) return 2;
    char out[64];
    tstt_word w[4];
    for (int chunked = 0; chunked < 2; chunked++) {
        int nw = 7;
        strcpy(out, "stale");
        const int r = chunked ? tstt_transcribe_chunked_words(m, a, n, 5.f, out, sizeof out, w, 4, &nw)
                              : tstt_transcribe_words(m, a, n, out, sizeof out, w, 4, &nw);
        CHECK(r == -1 && out[0] == 0 && nw == 0, "%s: returned %d, transcript \"%s\", %d words; expected -1, empty, 0",
              chunked ? "chunked" : "plain", r, out, nw);
    }
    CHECK(tstt_transcribe(m, a, n, out, sizeof out) >= 0, "the plain call still works");
    tstt_free(m);
    free(a);
    printf(failures ? "FAIL: %d\n" : "PASS test_words (refused)\n", failures);
    return failures != 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--refused")) return refused(argv[2], argv[3]);
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.tstt AUDIO.wav | --refused COHERE.tstt AUDIO.wav\n", argv[0]); return 2; }
    float *a = NULL;
    int n = 0;
    if (tstt_read_wav(argv[2], &a, &n)) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    const double seconds = n / 16000.0;
    const size_t cap = (size_t)(n / 400 + 256);
    char *ref = malloc(cap), *txt = malloc(cap);
    tstt_word *w = malloc(sizeof *w * (cap / 2 + 1)), *w3 = malloc(sizeof *w3 * (cap / 2 + 1));
    for (int ctc = 0; ctc < 2; ctc++) {
        tstt_model *m = tstt_load_ex(argv[1], ctc ? TSTT_FLAG_CTC : 0);
        if (!m) return 2;
        int nw = -1;
        const char *h = ctc ? "ctc" : "default";
        CHECK(tstt_transcribe(m, a, n, ref, cap) >= 0, "plain transcribe");
        CHECK(tstt_transcribe_words(m, a, n, txt, cap, w, (int)(cap / 2 + 1), &nw) >= 0, "words");
        CHECK(!strcmp(ref, txt), "%s: transcript changed by the words call", h);
        check_words(h, txt, w, nw, seconds);
        /* a too small array still counts every word and fills the first ones */
        tstt_word few[3];
        int nf = -1;
        CHECK(tstt_transcribe_words(m, a, n, txt, cap, few, 3, &nf) >= 0 && nf == nw, "%s: count with 3 slots: %d, expected %d", h, nf, nw);
        CHECK(nw < 3 || (few[2].off == w[2].off && few[2].start == w[2].start), "%s: first words differ with 3 slots", h);
        CHECK(tstt_transcribe_words(m, a, n, txt, cap, NULL, 0, &nf) >= 0 && nf == nw, "%s: count with no array", h);
        CHECK(tstt_transcribe_words(m, a, n, txt, cap, NULL, 0, NULL) >= 0, "%s: no array, no count", h);
        /* chunked: windows of 5 s, times and offsets in the whole audio, any thread count */
        CHECK(tstt_transcribe_chunked(m, a, n, 5.f, ref, cap) >= 0, "plain chunked");
        int nc = -1, nc3 = -1;
        CHECK(tstt_transcribe_chunked_words(m, a, n, 5.f, txt, cap, w, (int)(cap / 2 + 1), &nc) >= 0, "chunked words");
        CHECK(!strcmp(ref, txt), "%s: chunked transcript changed by the words call", h);
        check_words("chunked", txt, w, nc, seconds);
        tstt_set_threads(m, 3);
        char *txt3 = malloc(cap);
        CHECK(tstt_transcribe_chunked_words(m, a, n, 5.f, txt3, cap, w3, (int)(cap / 2 + 1), &nc3) >= 0, "chunked words, 3 threads");
        CHECK(!strcmp(txt, txt3) && nc == nc3 && !memcmp(w, w3, sizeof *w * (size_t)nc), "%s: chunked words differ between 1 and 3 threads", h);
        /* out_cap cuts the transcript: the serial path writes into what is left of `out`, the pooled path joins
         * whole chunk texts, and both must report the same words, the last one cut to the bytes that fit. Only the
         * words are compared between thread counts, with the bytes each one names: the text itself is not, since
         * the two paths of tstt_transcribe_chunked can differ by a trailing byte when out_cap cuts it. TDT head only. */
        const size_t full = strlen(txt);
        const size_t cuts[] = {2, 9, 33, 64, full / 4, full / 3, full / 2, full - full / 5, full - 7, full - 1, full, full + 1};
        int ncut = 0;
        for (size_t c = 0; !ctc && c < sizeof cuts / sizeof *cuts; c++) {
            const size_t oc = cuts[c];
            if (oc < 2 || oc > cap) continue;
            int n1 = -1, n3 = -1;
            tstt_set_threads(m, 1);
            CHECK(tstt_transcribe_chunked_words(m, a, n, 5.f, txt, oc, w, (int)(cap / 2 + 1), &n1) >= 0, "cut %zu, 1 thread", oc);
            tstt_set_threads(m, 3);
            CHECK(tstt_transcribe_chunked_words(m, a, n, 5.f, txt3, oc, w3, (int)(cap / 2 + 1), &n3) >= 0, "cut %zu, 3 threads", oc);
            CHECK(n1 == n3, "cut %zu: %d words at 1 thread, %d at 3", oc, n1, n3);
            check_words("cut", txt, w, n1, seconds); /* still the text split on spaces, the last word cut with it */
            for (int k = 0; k < n1 && k < n3; k++) {
                CHECK(!memcmp(&w[k], &w3[k], sizeof *w), "cut %zu: word %d is [%d,+%d) %.3f-%.3f at 1 thread, [%d,+%d) %.3f-%.3f at 3", oc, k,
                      w[k].off, w[k].len, w[k].start, w[k].end, w3[k].off, w3[k].len, w3[k].start, w3[k].end);
                CHECK(w[k].off + w[k].len < (int)oc && !memcmp(txt + w[k].off, txt3 + w3[k].off, (size_t)w[k].len), "cut %zu: word %d names different bytes", oc, k);
            }
            if (n1 > 0 && n1 < nc) ncut++;
        }
        CHECK(ctc || ncut >= 4, "%s: only %d of the cut cases lost words; the audio is too short for this test", h, ncut);
        free(txt3);
        printf("%s: %d words (%d chunked)\n", h, nw, nc);
        tstt_free(m);
        if (ctc) break;
    }
    free(a); free(ref); free(txt); free(w); free(w3);
    printf(failures ? "FAIL: %d\n" : "PASS test_words\n", failures);
    return failures != 0;
}
