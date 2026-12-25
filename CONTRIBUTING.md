# Contributing to tstt

Thanks for helping. Bug reports, results from platforms we have not tested, and pull requests are all welcome.

## Reporting a bug

Please include:

- the `[tstt]` line the CLI prints (it names the model and the kernel table in use);
- your OS, CPU and compiler (`cc --version`);
- the exact command, and if you can, a short WAV that reproduces it.

Running on hardware we have not tested (a Raspberry Pi, an AMD or AVX2-only CPU, Linux on arm64)? A report with the
output of `make test` and the timing line of `build/tstt` on a few files is very useful, even if everything works.

## Pull requests

1. **`make test` must pass**, including the AddressSanitizer + UndefinedBehaviorSanitizer runs. If you have the
   toolchains, also run `make test-wasm`, and on Apple silicon `make test-x86`.
2. **Keep transcripts bit-identical.** Speed-ups to the kernels or the model code should not change the output on the
   same CPU, at any thread count. Check with `--dump DIR`, which writes every intermediate activation, before and
   after your change, and compare the files (and the transcripts of a few hundred LibriSpeech utterances with
   `tools/bench.py acc`). If a change must alter results, say so in the PR and show the WER before and after.
3. **Measure speed claims** with `tools/bench.py speed` on an idle machine, before and after, and include the
   numbers (and the CPU) in the PR.
4. **Keep it dependency-free.** The engine is C99 with libc and libm only. The one exception is Accelerate on macOS
   arm64, a system framework, used for the Whisper encoder attention only after a check at load that it gives the same
   bits (`make ACCELERATE=0` builds without it). Other platform libraries need the same: a build flag and identical output.
5. **New kernels** go in `src/kernels.c` over the `simd.h` abstraction, with a test against the scalar reference in
   `tests/test_kernels.c`.
6. **Model files are untrusted input.** Any new field in the `.tstt` format needs validation at load and a case in
   `tests/test_loader.c`.

Style: C99, 4-space indent, lines up to 120 columns (see `.editorconfig`). Comments explain *why*.

## Correctness against the reference

`ref/conformer_ref.py` is an independent PyTorch implementation of the models. To check the engine layer by layer
against it (needs `numpy`, `pyyaml`, `torch` and `soundfile` in `.venv`; f32 files from `tools/convert.py --quant f32`):

```sh
TSTT_NEMO=models/tiny .venv/bin/python tools/parity.py "build/tstt" models/tiny.f32.tstt hello.wav
TSTT_NEMO=models/accurate .venv/bin/python tools/tdt_parity.py "build/tstt" models/accurate.f32.tstt hello.wav
```

`TSTT_NEMO` points at the extracted `.nemo` directory the file was converted from.

## License of contributions

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE) of this project.
