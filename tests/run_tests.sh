#!/bin/sh
# Robustness tests, run by `make test` after the kernel unit tests. Uses the sanitizer builds in build/asan/.
#  1. tiny random-weight models (tests/mk_tiny_model.py): loader corpus + random header/directory mutations
#  2. the real models, if present (models/ is not in git): the crafted-file corpus on the int8 file, and
#     fewer random mutations on the f32 / int4 files
#  3. WAV edge cases through the CLI (tests/wav_cases.py)
#  4. threads, 5. stored row sums (below)
#  6. `tstt serve`: a live ASan server attacked with malformed HTTP / WebSocket traffic (tests/test_serve_live.py),
#     and the C segmenter vs demo/segmenter.py (tests/test_segmenter_parity.py; skipped without numpy)
#  7. the Cohere punctuation guard on two LibriSpeech clips (real model only)
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
T=build/testdata
rm -rf "$T"; mkdir -p "$T/wav" "$T/tmp"
export ASAN_OPTIONS=exitcode=86:detect_leaks=0:detect_stack_use_after_return=0 # see ASAN_RUN in the Makefile
export UBSAN_OPTIONS=halt_on_error=1:exitcode=87:print_stacktrace=1
fail=0
run() { # run a command; any sanitizer report (exit 86/87) or signal is a failure
    "$@" > "$T/out.txt" 2>&1; rc=$?
    if [ $rc -ge 86 ]; then echo "FAIL (exit $rc): $*"; tail -30 "$T/out.txt"; fail=1; fi
    return $rc
}
$PY tests/mk_tiny_model.py "$T" >/dev/null || exit 1
$PY tests/wav_cases.py "$T/wav" >/dev/null || exit 1
has_cohere=0
if build/asan/tstt -m "$T/tinycohere.q8.tstt" "$T/wav/float32_1s.wav" >/dev/null 2>&1; then has_cohere=1; fi
has_whisper=0
if build/asan/tstt -m "$T/tinywhisper.q8.tstt" "$T/wav/float32_1s.wav" >/dev/null 2>&1; then has_whisper=1; fi
TINY_LIST="tiny.f32 tiny.q8 tiny.q4 tinyfc.f32 tinyfc.q8 tinyfc.q4 tinytdt.f32 tinytdt.q8 tinytdt.q4 tinytdt.f16 tinytdt2.f32 tinytdt2.q8 tinytdt2.q4"
[ "$has_cohere" -eq 1 ] && TINY_LIST="$TINY_LIST tinycohere.f32 tinycohere.q8 tinycohere.q4 tinycohere.f16"
[ "$has_whisper" -eq 1 ] && TINY_LIST="$TINY_LIST tinywhisper.f32 tinywhisper.q8 tinywhisper.q4 tinywhisper.f16"
for tq in $TINY_LIST; do
    if run build/asan/test_loader "$T/$tq.tstt" --random 400 --tmp "$T/tmp"; then grep -E "^(PASS|FAIL)" "$T/out.txt" | sed "s|^|$tq: |"
    else echo "FAIL $tq"; grep -E "FAIL" "$T/out.txt"; fail=1; fi
done
# over an hour of audio: refused by tstt_transcribe, taken by tstt_transcribe_chunked (one CTC model, plus Cohere and
# Whisper, whose tstt_transcribe chunks internally; about 230 MB and some seconds each, so not on every model)
LONG_LIST="tiny.q8"
[ "$has_cohere" -eq 1 ] && LONG_LIST="$LONG_LIST tinycohere.q8"
[ "$has_whisper" -eq 1 ] && LONG_LIST="$LONG_LIST tinywhisper.q8"
for tq in $LONG_LIST; do
    if run build/asan/test_loader "$T/$tq.tstt" --random 0 --long; then echo "long audio $tq: PASS"
    else echo "FAIL long audio $tq"; grep -E "FAIL" "$T/out.txt"; fail=1; fi
done
for q in ctc_small.q8:300 ctc_small.q4gptq:100 ctc_small.f32:60 tiny.q8:300 accurate.q8:100; do
    m=models/${q%%:*}.tstt
    if [ -f "$m" ]; then
        if run build/asan/test_loader "$m" --random "${q##*:}" --tmp "$T/tmp"; then grep -E "^(PASS|FAIL)" "$T/out.txt" | sed "s|^|$(basename $m): |"
        else echo "FAIL $m"; grep -E "FAIL" "$T/out.txt"; fail=1; fi
    else echo "skip $m (not present)"; fi
done
M=models/ctc_small.q8.tstt; [ -f "$M" ] || M=models/tiny.q8.tstt; [ -f "$M" ] || M="$T/tiny.q8.tstt"
nw=0; nrej=0
for w in "$T"/wav/*.wav; do
    nw=$((nw + 1))
    run build/asan/tstt -m "$M" "$w"; rc=$?
    case "$(basename "$w")" in
        rate8k.wav|float_nan.wav|float_inf.wav|data_before_fmt.wav|huge_junk_chunk.wav|fmt_too_big.wav|fmt_short.wav|pcm24.wav|header_only.wav|empty.wav)
            if [ $rc -ne 1 ]; then echo "FAIL: $(basename "$w") should be rejected (exit $rc)"; fail=1; else nrej=$((nrej + 1)); fi ;;
        *)  if [ $rc -ne 0 ]; then echo "FAIL: $(basename "$w") exit $rc"; cat "$T/out.txt"; fail=1; fi ;;
    esac
done
echo "wav: $nw cases through build/asan/tstt ($nrej rejected as expected)"
# 4. threads: every activation dump (mel .. logits) must be bit-identical for -t 1, 2, 3 (ASan build, so the pool and
#    the per-thread scratch are also checked for memory errors). Tiny models always; real models if present.
LS=data/librispeech/test-clean/1089-134686-0000.wav
nth=0
COHERE_TH=""
[ "$has_cohere" -eq 1 ] && COHERE_TH="$T/tinycohere.f32.tstt:$T/wav/float32_1s.wav $T/tinycohere.q8.tstt:$T/wav/float32_1s.wav $T/tinycohere.f16.tstt:$T/wav/float32_1s.wav"
WHISPER_TH=""
[ "$has_whisper" -eq 1 ] && WHISPER_TH="$T/tinywhisper.f32.tstt:$T/wav/float32_1s.wav $T/tinywhisper.q8.tstt:$T/wav/float32_1s.wav $T/tinywhisper.f16.tstt:$LS"
for spec in "$T/tiny.f32.tstt:$T/wav/float32_1s.wav" "$T/tiny.q8.tstt:$T/wav/float32_1s.wav" \
            "$T/tinyfc.f32.tstt:$T/wav/float32_1s.wav" "$T/tinyfc.q8.tstt:$T/wav/float32_1s.wav" "$T/tinyfc.q8.tstt:$LS" \
            "$T/tinytdt.f32.tstt:$LS" "$T/tinytdt.q8.tstt:$LS" "$T/tinytdt.f16.tstt:$LS" \
            "$T/tinytdt2.f32.tstt:$LS" "$T/tinytdt2.q8.tstt:$LS" \
            $COHERE_TH $WHISPER_TH "models/whisper-tiny.q8.tstt:$LS" \
            "models/pk110t.q8.tstt:$LS" \
            "models/pk110t.f16.tstt:$LS" \
            "models/ctc_small.f32.tstt:$LS" "models/ctc_small.q8.tstt:$LS" "models/ctc_small.q4gptq.tstt:$LS" \
            "models/pk110.q8.tstt:$LS" "models/tiny.q8.tstt:$LS" "models/accurate.q8.tstt:$LS" \
            "models/pk06v2.q8.tstt:$LS"; do
    mdl=${spec%%:*}; wav=${spec#*:}; flag=
    case $wav in *:*) flag=${wav#*:}; wav=${wav%%:*};; esac
    [ -f "$mdl" ] && [ -f "$wav" ] || { echo "skip threads $mdl (not present)"; continue; }
    for t in 1 2 3; do
        rm -rf "$T/dump$t"; mkdir -p "$T/dump$t"
        run build/asan/tstt -m "$mdl" $flag -t $t --dump "$T/dump$t" "$wav" || { echo "FAIL: threads -t $t $mdl $flag"; fail=1; }
        grep -v '^\[tstt\]' "$T/out.txt" > "$T/dump$t/transcript.txt"
    done
    for t in 2 3; do
        cmp -s "$T/dump1/transcript.txt" "$T/dump$t/transcript.txt" || { echo "FAIL: $(basename "$mdl") -t $t: transcript differs from -t 1"; fail=1; }
        for f in "$T"/dump1/*.f32; do
            cmp -s "$f" "$T/dump$t/$(basename "$f")" || { echo "FAIL: $(basename "$mdl") -t $t: $(basename "$f") differs from -t 1"; fail=1; }
        done
    done
    nth=$((nth + 1))
done
echo "threads: $nth models, all activations and transcripts bit-identical for -t 1/2/3"
# 5. stored row sums (tools/add_rowsums.py; read only by the x86 AVX-VNNI table, elsewhere ignored): same activations
#    as the plain file; loader mutations; a sum out of range must be rejected (exit 1, no sanitizer report)
nrs=0
RW=$LS; [ -f "$RW" ] || RW="$T/wav/float32_1s.wav"
for b in tiny.q8 tinytdt.q8 $([ "$has_whisper" -eq 1 ] && echo tinywhisper.q8); do
    $PY tools/add_rowsums.py "$T/$b.tstt" "$T/$b.rs.tstt" >/dev/null || { echo "FAIL: add_rowsums $b"; fail=1; continue; }
    for v in "$b" "$b.rs"; do
        rm -rf "$T/dump-$v"; mkdir -p "$T/dump-$v"
        run build/asan/tstt -m "$T/$v.tstt" --dump "$T/dump-$v" "$RW" || { echo "FAIL: row sums $v"; fail=1; }
        grep -v '^\[tstt\]' "$T/out.txt" > "$T/dump-$v/transcript.txt"
        grep -q 'row sums[ :]' "$T/out.txt" && vnni=1 || vnni=0
    done
    for f in "$T/dump-$b"/*; do
        cmp -s "$f" "$T/dump-$b.rs/$(basename "$f")" || { echo "FAIL: $b with row sums: $(basename "$f") differs"; fail=1; }
    done
    run build/asan/test_loader "$T/$b.rs.tstt" --random 200 --tmp "$T/tmp" || { echo "FAIL: loader $b.rs"; grep FAIL "$T/out.txt"; fail=1; }
    $PY - "$T/$b.rs.tstt" "$T/$b.bad.tstt" <<'EOF' || { echo "FAIL: patching $b"; fail=1; }
import struct, sys
b = bytearray(open(sys.argv[1], "rb").read())
n = struct.unpack_from("<I", b, 8)[0]
for i in range(n):
    e = 76 + 128 * i
    if b[e:e + 64].rstrip(b"\0").endswith(b".ws"):
        struct.pack_into("<i", b, struct.unpack_from("<Q", b, e + 96)[0], 0x7fffffff); break
open(sys.argv[2], "wb").write(b)
EOF
    run build/asan/tstt -m "$T/$b.bad.tstt" "$RW"; rc=$?
    if [ $vnni -eq 1 ] && [ $rc -ne 1 ]; then echo "FAIL: $b out-of-range row sum not rejected (exit $rc)"; fail=1; fi
    nrs=$((nrs + 1))
done
echo "row sums: $nrs tiny models, same activations with stored sums, loader mutations clean, bad sum $( [ "${vnni:-0}" -eq 1 ] && echo rejected || echo ignored by this table)"
# 6. tstt serve
SM=models/ctc_small.q8.tstt; [ -f "$SM" ] || SM=models/tiny.q8.tstt; [ -f "$SM" ] || SM="$T/tiny.q8.tstt"
cp "$SM" "$T/serve.tstt"
if $PY tests/test_serve_live.py build/asan/tstt "$T/serve.tstt" --iters 1000 > "$T/serve.txt" 2>&1; then
    tail -1 "$T/serve.txt"
else
    grep -E "^FAIL" "$T/serve.txt"; tail -30 "$T/serve.txt"; echo "FAIL: tstt serve live test"; fail=1
fi
if $PY tests/test_segmenter_parity.py build/asan/test_serve > "$T/segparity.txt" 2>&1; then tail -1 "$T/segparity.txt"
else grep -E "FAIL|Error" "$T/segparity.txt"; echo "FAIL: segmenter parity"; fail=1; fi
# 7. Cohere punctuation guard (real model, if present): on a LibriSpeech clip where Nano drops all punctuation the
#    guard must add marks without changing the words; on a normal clip it must not change anything.
CM=models/cohere_nano.q8.tstt; GW=data/librispeech/test-clean/2300-131720-0025.wav
if [ -f "$CM" ] && [ -f "$GW" ] && [ -f "$LS" ]; then
    letters() { tr -cd '[:alpha:]' | tr '[:upper:]' '[:lower:]'; }
    g_on=$(build/tstt -m "$CM" --lang en "$GW" 2>/dev/null); g_off=$(build/tstt -m "$CM" --lang en --no-style-guard "$GW" 2>/dev/null)
    n_on=$(build/tstt -m "$CM" --lang en "$LS" 2>/dev/null); n_off=$(build/tstt -m "$CM" --lang en --no-style-guard "$LS" 2>/dev/null)
    p_on=$(printf %s "$g_on" | tr -cd '.,?!;:' | wc -c); p_off=$(printf %s "$g_off" | tr -cd '.,?!;:' | wc -c)
    if [ "$p_on" -le "$p_off" ]; then echo "FAIL: style guard added no punctuation ($p_off -> $p_on)"; fail=1
    elif [ "$(printf %s "$g_on" | letters)" != "$(printf %s "$g_off" | letters)" ]; then echo "FAIL: style guard changed words"; fail=1
    elif [ "$n_on" != "$n_off" ]; then echo "FAIL: style guard changed a normal transcript"; fail=1
    else echo "style guard: punctuation $p_off -> $p_on on the drift clip, same words; normal clip unchanged"; fi
else echo "skip style guard ($CM or LibriSpeech clips not present)"; fi
[ $fail -eq 0 ] && echo "ALL ROBUSTNESS TESTS PASSED" || echo "ROBUSTNESS TESTS FAILED"
exit $fail
