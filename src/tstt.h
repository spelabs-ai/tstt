/* tstt: tiny speech-to-text inference engine (C99, no dependencies).
 * Runs NeMo Conformer-CTC and FastConformer hybrid TDT/CTC models converted with tools/convert.py, Cohere Transcribe 2
 * (tools/convert_cohere.py) and OpenAI Whisper (tools/convert_whisper.py). Offline (whole-utterance) mode. Files with a TDT head decode with greedy TDT by default (TSTT_FLAG_CTC: CTC head). */
#ifndef TSTT_H
#define TSTT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct tstt_model tstt_model;
typedef struct tstt_state tstt_state;

/* Load-time options (bitmask for tstt_load_ex / tstt_load_from_memory_ex). The defaults (0) are the fastest
 * measured configuration; the flags exist for A/B measurement and for special targets. */
#define TSTT_FLAG_Q4_GROUPED 1       /* keep int4 weights grouped (one scale per 16/32 weights, slower kernel)
                                        instead of requantizing them to per-channel int8 at load */
#define TSTT_FLAG_F32_ATTENTION 2    /* quantized models: keep QK^T, QP^T and AV in fp32 instead of int8 */
#define TSTT_FLAG_BASELINE_KERNELS 4 /* ignore optional CPU features (arm64 dotprod, x86 AVX2) */
#define TSTT_FLAG_DEQUANT 8          /* dequantize int8/int4/f16 weights to fp32 at load (slower; for
                                        accuracy checks) */
#define TSTT_FLAG_NO_VNNI 16         /* x86: use the AVX2 table even if the CPU has AVX-VNNI or AVX-512 (A/B measurement) */
#define TSTT_FLAG_CTC 32             /* decode with the CTC head even if the file also has a TDT head (TDT is the
                                        default for such files: more accurate, slightly slower) */
#define TSTT_FLAG_NO_FP16 64         /* arm64: no f16 GEMM even if the CPU has FP16 arithmetic (f16 weights are then
                                        widened to f32 at load; A/B measurement) */
#define TSTT_FLAG_NO_POS_CACHE 128  /* int8 attention: recompute the position rows every utterance instead of
                                        caching them per model (A/B measurement; results are the same) */
#define TSTT_FLAG_FAST_LSTM 256      /* TDT: LSTM sigmoid / tanh on the vectorized exp of the kernel table instead of
                                        libm expf / tanhf (faster decoding; the LSTM state differs in the last bits) */
#define TSTT_FLAG_NO_FILE_ROWSUMS 512 /* x86 AVX-VNNI / AVX-512: compute the int8 weight row sums at load even when the file stores
                                        them (tools/add_rowsums.py; A/B measurement; results are the same) */
#define TSTT_FLAG_NO_STYLE_GUARD 1024 /* Cohere v3: turn off the decoder punctuation guard (src/cohere.inc) and keep the
                                        model's plain greedy output, as the reference implementation gives it */

/* Load a .tstt file. Weights are memory-mapped (int4 weights are unpacked onto the heap). The file is fully
 * validated (sizes, offsets, shapes against the hyper-parameters); a malformed file returns NULL, never crashes.
 * Returns NULL on any error (a message goes to stderr). */
tstt_model *tstt_load(const char *path);
tstt_model *tstt_load_ex(const char *path, int flags);
/* Use a model image already in memory (e.g. flash on a microcontroller, or a WASM heap buffer).
 * The buffer must stay alive and be 64-byte aligned (checked). */
tstt_model *tstt_load_from_memory(const void *buf, size_t size);
tstt_model *tstt_load_from_memory_ex(const void *buf, size_t size, int flags);
void tstt_free(tstt_model *m);

/* Maximum input length accepted by tstt_transcribe (1 hour). Attention is O(T^2), so for long recordings prefer
 * tstt_transcribe_chunked() which keeps memory and compute linear in audio length. */
#define TSTT_MAX_SAMPLES (16000 * 3600)

/* Transcribe 16 kHz mono float samples in [-1, 1]. Writes a NUL-terminated UTF-8 transcript (lowercase English for
 * Conformer-CTC models such as Tiny; punctuated text for Parakeet TDT, Cohere Transcribe 2 and Whisper models).
 * Returns the transcript byte length (0 = nothing recognized, including audio too short to produce a frame), or -1 on
 * error: NULL model, n_samples < 0 or > TSTT_MAX_SAMPLES, NaN/Inf samples, or out of memory.
 * tstt_transcribe uses the model's default state (not thread-safe); for concurrent sessions on one shared immutable
 * model (or a caller-provided static arena on embedded targets), use tstt_state below. */
int tstt_transcribe(tstt_model *m, const float *audio, int n_samples, char *out, size_t out_cap);

/* Long-audio chunked transcription: splits audio at low-energy pauses into windows of up to max_chunk_s seconds
 * (if <= 0: 20 s, or 30 s for Cohere and Whisper models), transcribes windows concurrently across the model's thread pool on one shared immutable
 * model, and joins transcripts in exact chronological order (deterministic across any thread count). */
int tstt_transcribe_chunked(tstt_model *m, const float *audio, int n_samples, float max_chunk_s, char *out, size_t out_cap);

/* Per-session mutable state (work arena, quantization scratch, optional position cache, thread pool).
 * An immutable tstt_model loaded once (e.g. from XIP flash or mmap) can be shared concurrently by multiple states. */
tstt_state *tstt_state_new(const tstt_model *m);
void tstt_state_free(tstt_state *st);
/* Attach a caller-provided 64-byte-aligned arena buffer (never freed or reallocated by tstt; pass NULL to return to
 * heap allocation). Returns 0 on success, -1 on bad arguments or alignment. */
int tstt_state_set_arena(tstt_state *st, void *buf, size_t cap);
/* Exact arena bytes needed by tstt_transcribe_state() for n_samples at the given thread count (0 if too short). */
size_t tstt_state_arena_bytes(const tstt_model *m, int n_samples, int threads);
int tstt_state_set_threads(tstt_state *st, int n);
int tstt_state_get_threads(const tstt_state *st);
void tstt_state_bytes(const tstt_state *st, size_t *arena, size_t *pos_cache, int *pos_cache_frames);
int tstt_transcribe_state(const tstt_model *m, tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap);

/* Threads (default 1). n > 1 starts a pool of n-1 worker threads owned by the model; GEMMs are split along output
 * columns, attention along (head, query block), elementwise work along rows. Transcripts are bit-identical for any
 * thread count. Returns the number of threads now in use (1 if threads are unavailable or compiled out with
 * -DTSTT_NO_THREADS). Idle workers sleep after ~0.1 ms. Not thread-safe with a concurrent tstt_transcribe. */
int tstt_set_threads(tstt_model *m, int n);
int tstt_get_threads(const tstt_model *m);

/* Multilingual / transcript-mode options (ignored / return 0 on models without them).
 * lang (Cohere Transcribe 2, Whisper): ISO code ("en", "ar", "zh", ...), or NULL / "" / "auto" for automatic language
 *   detection (default; Whisper detects it per 30 s window).
 * task (Whisper): "transcribe" (default) or "translate" (to English; -1 on English-only models).
 * mode (Cohere): "verbatim" (default, keeps fillers/repetitions) or "clean". Stored per tstt_state so one immutable model can
 * serve concurrent sessions in different languages. Returns 0 on success, -1 on unsupported language/mode. */
int tstt_state_set_language(tstt_state *st, const char *lang);
int tstt_state_set_mode(tstt_state *st, const char *mode);
int tstt_state_set_task(tstt_state *st, const char *task);
int tstt_set_language(tstt_model *m, const char *lang);
int tstt_set_mode(tstt_model *m, const char *mode);
int tstt_set_task(tstt_model *m, const char *task);

/* Maximum CTC prefix beam width accepted by tstt_set_beam. */
#define TSTT_MAX_BEAM 32

/* CTC prefix beam width (default 1 = greedy). Values in 2..TSTT_MAX_BEAM enable arena-backed CTC prefix beam search
 * (zero heap allocations during transcribe; sized by tstt_state_arena_bytes); 1 restores the greedy path.
 * Returns 0 on success, -1 on NULL model, out-of-range width, or width > 1 on a non-CTC decoding path. */
int tstt_set_beam(tstt_model *m, int width);

/* Optional CTC hotword biasing (comma- or newline-separated UTF-8 entries). Compiles a compact flat trie once on
 * the model (read-only during transcribe). Applied when beam width > 1 via potential shaping: non-matching words
 * receive zero bias and exact word matches receive +bonus. Pass NULL or an empty string to clear.
 * Returns 0 on success, -1 on NULL model, negative/non-finite bonus, or non-empty hotwords on a non-CTC path. */
int tstt_set_hotwords(tstt_model *m, const char *words, float bonus);

/* Debug: if set, intermediate activations are written as raw float32 files into this directory
 * (mel.f32 [T][n_mel], sub.f32 [T'][d], l00..lNN.f32 [T'][d], logits.f32 [T'][V+1]). */
void tstt_set_dump_dir(tstt_model *m, const char *dir);
const char *tstt_info(const tstt_model *m); /* human readable summary */
/* Heap the model keeps between utterances: the work arena (grown to the longest utterance so far) and the int8
 * attention position-row cache (TSTT_FLAG_NO_POS_CACHE: none), which serves utterances up to pos_cache_frames
 * encoder frames. Any pointer may be NULL. */
void tstt_session_bytes(const tstt_model *m, size_t *arena, size_t *pos_cache, int *pos_cache_frames);

/* WAV helper: reads 16 kHz PCM16 / float32 WAV (mono, or stereo averaged). Caller frees *samples.
 * Returns 0 on success, -1 on error. */
int tstt_read_wav(const char *path, float **samples, int *n_samples);

#ifdef __cplusplus
}
#endif
#endif
