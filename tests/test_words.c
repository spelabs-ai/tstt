/* Word timestamp test: tstt_transcribe_words / tstt_transcribe_chunked_words against the plain calls.
 *
 *   test_words MODEL.tstt AUDIO.wav
 *
 * The transcript must be the same bytes as without words; the words must be exactly the space-separated tokens of the
 * transcript, in order, with start <= end and non-decreasing starts inside the audio; the count must survive a
 * too-small array; chunked results must not depend on the thread count. Model and audio are real files (the models
 * are not in git); with a CTC-only or a TDT model both heads are run when the file has both. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tstt.h"

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; fprintf(stderr, "FAIL line %d: ", __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

static void check_words(const char *what, const char *text, const tstt_word *w, int n, double seconds, float fs) {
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
        CHECK(w[k].start <= w[k].end, "%s: word %d ends (%.3f) before it starts (%.3f)", what, k, w[k].end, w[k].start);
        CHECK(w[k].start >= prev, "%s: word %d starts (%.3f) before the previous word (%.3f)", what, k, w[k].start, prev);
        CHECK(w[k].start >= 0.f && w[k].end <= seconds + 2 * fs, "%s: word %d [%.3f, %.3f] outside the %.2f s audio", what, k, w[k].start, w[k].end, seconds);
        prev = w[k].start;
        k++;
        p = e;
    }
    CHECK(k == n, "%s: %d words in the text, %d reported", what, k, n);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.tstt AUDIO.wav\n", argv[0]); return 2; }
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
        const float fs = tstt_frame_seconds(m);
        CHECK(fs > 0.f && fs < 0.2f, "frame seconds %f", fs);
        int nw = -1;
        const char *h = ctc ? "ctc" : "default";
        CHECK(tstt_transcribe(m, a, n, ref, cap) >= 0, "plain transcribe");
        CHECK(tstt_transcribe_words(m, a, n, txt, cap, w, (int)(cap / 2 + 1), &nw) >= 0, "words");
        CHECK(!strcmp(ref, txt), "%s: transcript changed by the words call", h);
        check_words(h, txt, w, nw, seconds, fs);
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
        check_words("chunked", txt, w, nc, seconds, fs);
        tstt_set_threads(m, 3);
        char *txt3 = malloc(cap);
        CHECK(tstt_transcribe_chunked_words(m, a, n, 5.f, txt3, cap, w3, (int)(cap / 2 + 1), &nc3) >= 0, "chunked words, 3 threads");
        CHECK(!strcmp(txt, txt3) && nc == nc3 && !memcmp(w, w3, sizeof *w * (size_t)nc), "%s: chunked words differ between 1 and 3 threads", h);
        free(txt3);
        printf("%s: %d words (%d chunked), %.2f s per frame\n", h, nw, nc, fs);
        tstt_free(m);
        if (ctc) break;
    }
    free(a); free(ref); free(txt); free(w); free(w3);
    printf(failures ? "FAIL: %d\n" : "PASS test_words\n", failures);
    return failures != 0;
}
