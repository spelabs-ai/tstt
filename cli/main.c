/* tstt command line.
 *   tstt serve [--port N] [--model FILE] ...           local app for the web app (cli/serve.c; tstt serve --help)
 *   tstt --version
 *   tstt -m model.tstt file.wav [file2.wav ...]      print transcripts
 *   tstt -m model.tstt -l list.tsv                    TSV rows "id<TAB>wav_path[<TAB>...]" -> "id<TAB>hyp" on stdout
 *   tstt -m model.tstt --dump DIR file.wav            also write intermediate activations
 * Load options (for A/B measurements; defaults are the fastest measured configuration):
 *   --q4-grouped   keep int4 weights on the grouped kernel      --attn-f32   fp32 attention products
 *   --baseline     no optional CPU features (no dotprod/AVX2)   --dequant    int8/int4 -> fp32 at load
 *   --no-vnni      x86: AVX2 table even if the CPU has AVX-VNNI  --ctc        CTC head even if the file has a TDT head
 *   --no-fp16      arm64: no f16 GEMM (f16 weights -> f32 at load)
 *   --no-pos-cache recompute the attention position rows per utterance (A/B; same results)
 *   --fast-lstm    TDT: vectorized LSTM sigmoid / tanh (not libm; LSTM state differs in the last bits)
 *   --json         print one JSON object per file: {"file": ..., "text": ..., "words": [{"w": ..., "start": s,
 *                  "end": s}, ...]} with word timestamps in seconds from the model's own alignment (see tstt_word
 *                  in src/tstt.h); with -l each line also has "id", the list's id. Not for Cohere models (they
 *                  have no per-token frame times)
 *   --no-file-rowsums  x86 AVX-VNNI: compute int8 weight row sums at load even if the file has them (A/B; same results)
 *   -t N           N threads (default 1; results are identical for any N)
 * Timing (model load, total audio, total compute, RTF) goes to stderr. Compute time excludes WAV file I/O. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../src/tstt.h"

#ifndef TSTT_VERSION
#define TSTT_VERSION "0.3.0-dev"
#endif
#if defined(__wasi__) || defined(TSTT_NO_SERVE)
static int tstt_serve_main(int argc, char **argv, const char *argv0) {
    (void)argc; (void)argv; (void)argv0;
    fprintf(stderr, "tstt serve is not available in this build\n");
    return 2;
}
#else
int tstt_serve_main(int argc, char **argv, const char *argv0); /* cli/serve.c */
#endif

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double total_audio = 0, total_compute = 0;
static char text[1 << 16];
static int use_chunk = 0, use_json = 0;
static float chunk_s = 0.0f; /* 0 = model default (20 s Conformer, 30 s Cohere) */

static void json_str(const char *s, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

/* --json: the transcript and its words. The buffers are sized from the audio (at most 160 bytes
 * per second, and a word needs a character and a space), so a long file is not cut off at sizeof text. */
static int run_json(tstt_model *m, const char *id, const char *path, const float *a, int n, double *compute) {
    const size_t cap = (size_t)n / 100 + 1024; /* as in the chunk workers: multi-byte UTF-8 safe */
    char *buf = (char *)malloc(cap);
    tstt_word *w = (tstt_word *)malloc(sizeof *w * (cap / 2 + 1));
    int nw = 0, r = -1;
    if (buf && w) {
        double t0 = now();
        r = use_chunk ? tstt_transcribe_chunked_words(m, a, n, chunk_s, buf, cap, w, (int)(cap / 2 + 1), &nw)
                      : tstt_transcribe_words(m, a, n, buf, cap, w, (int)(cap / 2 + 1), &nw);
        *compute = now() - t0;
    }
    if (r < 0) fprintf(stderr, "%s: transcription failed (invalid samples or out of memory)\n", path);
    else {
        if (nw > (int)(cap / 2 + 1)) nw = (int)(cap / 2 + 1);
        putchar('{'); /* the id and the file first, so a line can be matched to its input without parsing the words */
        if (id) { printf("\"id\":"); json_str(id, strlen(id)); putchar(','); }
        printf("\"file\":");
        json_str(path, strlen(path));
        printf(",\"text\":");
        json_str(buf, (size_t)r);
        printf(",\"words\":[");
        for (int i = 0; i < nw; i++) {
            printf("%s{\"w\":", i ? "," : "");
            json_str(buf + w[i].off, (size_t)w[i].len);
            printf(",\"start\":%.3f,\"end\":%.3f}", w[i].start, w[i].end);
        }
        printf("]}\n");
        fflush(stdout);
    }
    free(buf);
    free(w);
    return r < 0;
}

static int run(tstt_model *m, const char *id, const char *path) {
    float *a = NULL;
    int n = 0;
    if (tstt_read_wav(path, &a, &n) != 0) { fprintf(stderr, "cannot read %s\n", path); return 1; }
    if (use_json) {
        double compute = 0;
        const int e = run_json(m, id, path, a, n, &compute);
        total_compute += compute;
        total_audio += n / 16000.0;
        free(a);
        return e;
    }
    double t0 = now();
    int r = use_chunk ? tstt_transcribe_chunked(m, a, n, chunk_s, text, sizeof text)
                      : tstt_transcribe(m, a, n, text, sizeof text);
    total_compute += now() - t0;
    if (r < 0) fprintf(stderr, "%s: transcription failed (invalid samples or out of memory)\n", path);
    total_audio += n / 16000.0;
    free(a);
    if (r < 0) return 1;
    if (id) printf("%s\t%s\n", id, text);
    else printf("%s\n", text);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    const char *model = NULL, *list = NULL, *dumpdir = NULL, *lang = NULL, *mode = NULL;
    int first = argc, flags = 0, threads = 1;
    if (argc > 1 && !strcmp(argv[1], "serve")) return tstt_serve_main(argc - 1, argv + 1, argv[0]);
    if (argc > 1 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "version"))) { printf("tstt %s\n", TSTT_VERSION); return 0; }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-l") && i + 1 < argc) list = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dumpdir = argv[++i];
        else if (!strcmp(argv[i], "--q4-grouped")) flags |= TSTT_FLAG_Q4_GROUPED;
        else if (!strcmp(argv[i], "--attn-f32")) flags |= TSTT_FLAG_F32_ATTENTION;
        else if (!strcmp(argv[i], "--baseline")) flags |= TSTT_FLAG_BASELINE_KERNELS;
        else if (!strcmp(argv[i], "--dequant")) flags |= TSTT_FLAG_DEQUANT;
        else if (!strcmp(argv[i], "--no-vnni")) flags |= TSTT_FLAG_NO_VNNI;
        else if (!strcmp(argv[i], "--ctc")) flags |= TSTT_FLAG_CTC;
        else if (!strcmp(argv[i], "--no-fp16")) flags |= TSTT_FLAG_NO_FP16;
        else if (!strcmp(argv[i], "--no-pos-cache")) flags |= TSTT_FLAG_NO_POS_CACHE;
        else if (!strcmp(argv[i], "--fast-lstm")) flags |= TSTT_FLAG_FAST_LSTM;
        else if (!strcmp(argv[i], "--no-file-rowsums")) flags |= TSTT_FLAG_NO_FILE_ROWSUMS;
        else if (!strcmp(argv[i], "--json")) use_json = 1;
        else if (!strcmp(argv[i], "--chunk")) use_chunk = 1;
        else if (!strcmp(argv[i], "--chunk-s") && i + 1 < argc) { use_chunk = 1; chunk_s = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "--lang") && i + 1 < argc) lang = argv[++i];
        else if (!strcmp(argv[i], "--clean")) mode = "clean";
        else if (!strcmp(argv[i], "--verbatim")) mode = "verbatim";
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else { first = i; break; }
    }
    if (!model || (!list && first >= argc)) {
        fprintf(stderr, "usage: %s -m model.tstt [--dump DIR] [--chunk] [--chunk-s SEC] [--lang CODE] [--verbatim|--clean]\n"
                        "       [--q4-grouped] [--attn-f32] [--baseline] [--dequant] [--no-vnni] [--ctc] [--no-fp16]\n"
                        "       [--no-pos-cache] [--fast-lstm] [--no-file-rowsums] [--json] [-t threads] (-l list.tsv | file.wav ...)\n"
                        "       %s serve [--port N] [--model FILE] ...   local app for the web app (--help for options)\n",
                argv[0], argv[0]);
        return 2;
    }
    double t0 = now();
    tstt_model *m = tstt_load_ex(model, flags);
    if (!m) return 1;
    double tload = now() - t0;
    if (dumpdir) tstt_set_dump_dir(m, dumpdir);
    if (lang && tstt_set_language(m, lang) != 0) { fprintf(stderr, "tstt: unsupported language '%s'\n", lang); tstt_free(m); return 1; }
    if (mode && tstt_set_mode(m, mode) != 0) { fprintf(stderr, "tstt: unsupported mode '%s'\n", mode); tstt_free(m); return 1; }
    if (threads > 1) threads = tstt_set_threads(m, threads);
    if (use_json) { /* the words call refuses a Cohere model whatever the audio: say why once, not per file */
        char none[1];
        if (tstt_transcribe_words(m, NULL, 0, none, sizeof none, NULL, 0, NULL) < 0) {
            fprintf(stderr, "tstt: --json: word timestamps are not supported for Cohere models\n");
            tstt_free(m);
            return 1;
        }
    }
    int err = 0;
    if (list) {
        FILE *f = fopen(list, "r");
        if (!f) { perror(list); return 1; }
        char line[4096];
        while (fgets(line, sizeof line, f)) {
            char *id = strtok(line, "\t\n"), *path = strtok(NULL, "\t\n");
            if (id && path) err |= run(m, id, path);
        }
        fclose(f);
    } else {
        for (int i = first; i < argc; i++) err |= run(m, NULL, argv[i]);
    }
    fprintf(stderr, "[tstt] %s threads=%d\n[tstt] load %.1f ms, audio %.2f s, compute %.3f s, RTF %.5f\n", tstt_info(m), tstt_get_threads(m),
            tload * 1e3, total_audio, total_compute, total_audio > 0 ? total_compute / total_audio : 0);
    size_t arena, pcache;
    int pframes;
    tstt_session_bytes(m, &arena, &pcache, &pframes);
    fprintf(stderr, "[tstt] session heap: work arena %.2f MiB, position cache %.2f MiB (up to %d frames)\n", arena / 1048576.0,
            pcache / 1048576.0, pframes);
    tstt_free(m);
    return err;
}
