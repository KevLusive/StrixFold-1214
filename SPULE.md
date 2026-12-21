# Spule · NemoChonk Nano 95B-A7B Preview · one Strix Halo

**1,945.46 input tokens/s to first streamed delta · 1,899.62 to first visible answer · 73.17 code / 69.70 prose server decode tokens/s.** These are medians from separate prefill and long-generation tests. Decode includes internal reasoning. It is not the speed of visible text.

## Cold retrieval and cache

All three synthetic library documents returned their correct labels with zero cached input. The 33,030–33,031-token prompts took 16.92–17.00 s to the first streamed delta and 17.19–17.45 s to the first visible answer. Changing only the last question reused 32,768 of 33,032 tokens. The correct uppercase label arrived starting at 0.896 s (first delta 0.429 s). Streaming, a structured ticket lookup and six synthetic vision checks passed, including an image-derived tool argument.

## Generation and the reasoning budget

With 384 completion tokens, **none of 12 requests reached visible answer text**. The short-run 69.42 code / 60.00 prose medians measure reasoning only. A separate run allowed 4,096 tokens for each prompt once. Five of six returned visible text. Case 4 (HTTP cache) spent the entire budget reasoning, so the code median includes one reasoning-only run. Among the five that answered, median time until visible text was **36.82 seconds**, even with low reasoning effort. Output length and stop reason are measured; generated code and prose were not graded.

| Case | Completion tokens | First answer (s) | Total (s) | Server tok/s | Finish |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 · code | 3201 | 33.47 | 43.73 | 73.40 | stop |
| 1 · prose | 2901 | 34.58 | 41.72 | 69.75 | stop |
| 2 · code | 3528 | 39.03 | 48.33 | 73.17 | stop |
| 3 · prose | 3399 | 41.56 | 48.89 | 69.70 | stop |
| 4 · code | 4096 | No answer | 61.35 | 66.90 | length |
| 5 · prose | 3123 | 36.82 | 45.10 | 69.39 | stop |

[Per-request measurements](spule-nano-results.json) · [Replay script](bench_spule.py)

## Reproduce the single-box trial

This is a separate engine and checkpoint, **not** a StrixFold patch, two-node result or controlled comparison to DeepSeek. One Minisforum MS-S1 Max (Ryzen AI MAX+ 395, Radeon 8060S `gfx1151`, 128 GB unified RAM, 2 TB Gen4 NVMe). No RDMA or tensor parallelism. The HTTP client ran on a different machine on the LAN.

- [Spule source](https://github.com/spule-dev/spule/tree/59c3a5086b3d34e01ddda83c20da91b966d54af4), ROCm 10.1 container, Rust 1.93.1. Use the upstream build prerequisites. The release Rust test suite passed 161 tests. C++ test targets were disabled.
- [NemoChonk Nano 95B-A7B Preview EXL3](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/52e191fb9dc40417c9f9746d6170175b7f4cb3fb), `sc_4.12bpw`. Use the pinned revision, not a moving branch. No checkpoint files are included here.

From the Spule checkout with the ROCm toolchain at `/opt/rocm`:

```bash
git checkout --detach 59c3a5086b3d34e01ddda83c20da91b966d54af4
cmake -S . -B build/custom -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DSPULE_ENABLE_RDMA=OFF \
  -DSPULE_BUILD_TESTS=OFF -DSPULE_BUILD_BENCH=OFF
cmake --build build/custom -j2
SPULE_CORE_BUILD_DIR=$PWD/build/custom cargo build -j3 --manifest-path app/Cargo.toml --locked --release
hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 \
  --revision 52e191fb9dc40417c9f9746d6170175b7f4cb3fb --local-dir ./nano --exclude '*.py'
app/target/release/spule serve --model ./nano --host 127.0.0.1 --port 18080 \
  --served-model-name nemochonk-nano --max-context 1048576 --mtp-drafts 3 --prefix-cache-slots 8
```

The commands use loopback and the HF CLI for portability. The trial used verified ranged downloads and a private LAN address. The context setting is a ceiling, not a tested prompt length. Start on a free GPU and port; stop the previous service and its watchdog safely before reusing either. From this repository on the same host or through a private tunnel, run `python3 bench_spule.py` on a fresh server. For a different address, pass `--base` with an OpenAI base URL ending in `/v1`. Restart before another cold replay. Stop the trial server, restore the previous service and supervision, and check a real completion afterward.

The script uses greedy sampling, low reasoning effort and streaming. It reuses the library-document text from [bench_prefill.py](bench_prefill.py), **not** the DeepSeek tokenizer. Effective input speed divides uncached prompt tokens by time to first nonempty delta, including reasoning. Answer latency separately times first visible nonblank content. Decode uses the server’s `predicted_per_second` (all completion tokens including reasoning, not visible-text speed). Three code and three prose prompts run forward and backward with a 384-token cap. No concurrent throughput or accuracy score is inferred from these rates.

```bash
python3 bench_spule.py
# Restart Spule for the longer decode pass.
python3 bench_spule.py --long-decode
```

The first cold startup exceeded 150 s and was rolled back. Both measured launches sequentially read the seven verified weight shards into the OS file cache first. This is distinct from the model's empty prompt cache. Allow extra time for startup and wait for `/health` to return HTTP 200; `/v1/models` can report the name before loading finishes.
