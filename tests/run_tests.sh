#!/bin/sh
# Robustness tests, run by `make test` after the kernel unit tests. Uses the sanitizer builds in build/asan/.
#  1. tiny random-weight models (tests/mk_tiny_model.py): loader corpus + random header/directory mutations
#  2. the real models, if present (models/ is not in git): the crafted-file corpus on the int8 file, and
#     fewer random mutations on the f32 / int4 files
#  3. WAV edge cases through the CLI (tests/wav_cases.py)
#  4. threads, 5. stored row sums (below)
#  6. `tstt serve`: a live ASan server attacked with malformed HTTP / WebSocket traffic (tests/test_serve_live.py),
#     and the C segmenter vs demo/segmenter.py (tests/test_segmenter_parity.py; skipped without numpy)
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
T=build/testdata
rm -rf "$T"; mkdir -p "$T/wav" "$T/tmp"
export ASAN_OPTIONS=exitcode=86:detect_leaks=0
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
TINY_LIST="tiny.f32 tiny.q8 tiny.q4 tinyfc.f32 tinyfc.q8 tinyfc.q4 tinytdt.f32 tinytdt.q8 tinytdt.q4 tinytdt.f16"
[ "$has_cohere" -eq 1 ] && TINY_LIST="$TINY_LIST tinycohere.f32 tinycohere.q8 tinycohere.q4 tinycohere.f16"
for tq in $TINY_LIST; do
    if run build/asan/test_loader "$T/$tq.tstt" --random 400 --tmp "$T/tmp"; then grep -E "^(PASS|FAIL)" "$T/out.txt" | sed "s|^|$tq: |"
    else echo "FAIL $tq"; grep -E "FAIL" "$T/out.txt"; fail=1; fi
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
for spec in "$T/tiny.f32.tstt:$T/wav/float32_1s.wav" "$T/tiny.q8.tstt:$T/wav/float32_1s.wav" \
            "$T/tinyfc.f32.tstt:$T/wav/float32_1s.wav" "$T/tinyfc.q8.tstt:$T/wav/float32_1s.wav" "$T/tinyfc.q8.tstt:$LS" \
            "$T/tinytdt.f32.tstt:$LS" "$T/tinytdt.q8.tstt:$LS" "$T/tinytdt.f16.tstt:$LS" \
            $COHERE_TH \
            "models/pk110t.q8.tstt:$LS" \
            "models/pk110t.f16.tstt:$LS" \
            "models/ctc_small.f32.tstt:$LS" "models/ctc_small.q8.tstt:$LS" "models/ctc_small.q4gptq.tstt:$LS" \
            "models/pk110.q8.tstt:$LS" "models/tiny.q8.tstt:$LS" "models/accurate.q8.tstt:$LS"; do
    mdl=${spec%%:*}; wav=${spec#*:}
    [ -f "$mdl" ] && [ -f "$wav" ] || { echo "skip threads $mdl (not present)"; continue; }
    for t in 1 2 3; do
        rm -rf "$T/dump$t"; mkdir -p "$T/dump$t"
        run build/asan/tstt -m "$mdl" -t $t --dump "$T/dump$t" "$wav" || { echo "FAIL: threads -t $t $mdl"; fail=1; }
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
# 4b. long audio decoded in batches: the deterministic batch-chain tiny model transcribes the two spans of this
#     40 s file in different numbers of decoder steps (the 100 ms silence at t = 30 s pins the quiet-point split).
#     B=1 and B=8 must produce the same bytes at every thread count, including as slots drop out of the batch.
if [ "$has_cohere" -eq 1 ]; then
    $PY - "$T/wav/longbatch.wav" "$T/wav/longempty.wav" <<'EOF' || { echo "FAIL: building the long WAV"; fail=1; }
import math, struct, sys, wave
sr = 16000
def tone(n, f, amp):
    return [amp * math.sin(2 * math.pi * f * i / sr) for i in range(n)]
def write(path, samples):
    for i in range(30 * sr, 30 * sr + 1600):
        samples[i] = 0.0
    pcm = b"".join(struct.pack("<h", int(x * 32767)) for x in samples)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm)
write(sys.argv[1], tone(30 * sr, 160, 0.3) + tone(10 * sr, 880, 0.5))
write(sys.argv[2], tone(30 * sr, 160, 0.3) + tone(10 * sr, 110, 0.5))
EOF
    for t in 1 2 3; do
        for B in 1 8; do
            run build/asan/tstt-cohere-b$B -t $t -m "$T/tinycoherebatch.f32.tstt" "$T/wav/longbatch.wav" ||
                { echo "FAIL: long audio batch $B -t $t"; fail=1; }
            grep -v '^\[tstt\]' "$T/out.txt" > "$T/long.$B.$t.txt"
        done
        cmp -s "$T/long.1.$t.txt" "$T/long.8.$t.txt" || { echo "FAIL: long audio batch 8 differs from 1 at -t $t"; fail=1; }
        if [ $t -gt 1 ]; then
            cmp -s "$T/long.1.1.txt" "$T/long.1.$t.txt" || { echo "FAIL: long audio batch 1 differs at -t $t"; fail=1; }
        fi
    done
    if [ ! -s "$T/long.1.1.txt" ]; then echo "FAIL: long audio transcript is empty"; fail=1; fi
    for B in 1 8; do
        run build/asan/tstt-cohere-b$B -m "$T/tinycoherebatch.f32.tstt" "$T/wav/longempty.wav" ||
            { echo "FAIL: long audio trailing-empty batch $B"; fail=1; }
        grep -v '^\[tstt\]' "$T/out.txt" > "$T/longempty.$B.txt"
    done
    cmp -s "$T/longempty.1.txt" "$T/longempty.8.txt" || { echo "FAIL: trailing-empty audio batch 8 differs from 1"; fail=1; }
    $PY -c 'import sys; b = open(sys.argv[1], "rb").read(); sys.exit(1 if not b or b.endswith((b" ", b" \n")) else 0)' \
        "$T/longempty.1.txt" || { echo "FAIL: trailing-empty span leaves a trailing space"; fail=1; }
    echo "long audio: 40 s WAV (2 spans ending at different steps) identical for batch 1/8 and -t 1/2/3"
fi
# 5. stored row sums (tools/add_rowsums.py; read only by the x86 AVX-VNNI table, elsewhere ignored): same activations
#    as the plain file; loader mutations; a sum out of range must be rejected (exit 1, no sanitizer report)
nrs=0
RW=$LS; [ -f "$RW" ] || RW="$T/wav/float32_1s.wav"
for b in tiny.q8 tinytdt.q8; do
    $PY tools/add_rowsums.py "$T/$b.tstt" "$T/$b.rs.tstt" >/dev/null || { echo "FAIL: add_rowsums $b"; fail=1; continue; }
    for v in "$b" "$b.rs"; do
        rm -rf "$T/dump-$v"; mkdir -p "$T/dump-$v"
        run build/asan/tstt -m "$T/$v.tstt" --dump "$T/dump-$v" "$RW" || { echo "FAIL: row sums $v"; fail=1; }
        grep -v '^\[tstt\]' "$T/out.txt" > "$T/dump-$v/transcript.txt"
        grep -q 'row sums from file' "$T/out.txt" && vnni=1 || vnni=0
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
[ $fail -eq 0 ] && echo "ALL ROBUSTNESS TESTS PASSED" || echo "ROBUSTNESS TESTS FAILED"
exit $fail
