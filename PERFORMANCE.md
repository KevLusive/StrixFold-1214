# DeepSeek V4.1 Flash 1214: combined GPU trial

Two Minisforum MS-S1 Max PCs running Linux, directly connected by two USB4 cables. Each has a Ryzen AI MAX+ 395, Radeon 8060S (gfx1151), 128 GB unified memory and a 2 TB PCIe Gen4 x4 NVMe SSD. Both PCs use Minisforum **Performance Mode**. This is a system setting, not the Linux power profile. The original comparison below predates K6. Both arms used the same 1214 weights, HIP kit and executable, vision enabled, adaptive DSpark, 8 slots, a shared 1,048,576-position pool, 4 GiB prompt cache, 256-token tail checkpoints and GPU prefetch. This is **1214 vs 1214**, not a 1017 comparison.

| Measurement | Four switches off | Four switches on |
|---|---:|---:|
| Effective cold prefill, tokens/s, in request order | 1473.7 / 1458.0 / 1354.0 | 1703.3 / 1616.5 / 1470.7 |
| Median effective prefill, tokens/s | 1458.0 | 1616.5 |
| Median time to first text, 32,534 tokens | 22.314 s | 20.126 s |
| Changed-question time to first text, 32,256 tokens reused | 0.675 s | 0.648 s |
| Code decode, tokens/s | 88.465 | 88.455 |
| Prose decode, tokens/s | 41.425 | 41.245 |
| Eight-way aggregate, end-to-end tokens/s | 137.0 | 135.5 |
| Mean incoming bytes across both USB4 interfaces per cold request | 31.83 GB | 28.92 GB |

Median cold prefill rose **10.87%**, saving **2.19 seconds**. The first prompt was fastest on both runs. The combined arm was faster on each matched prompt, but these are three synthetic, repetitive prompts per arm, baseline first, not a general speed guarantee. Single-user decode was essentially unchanged. Aggregate throughput was 1.1% lower. Each arm passed two bursts of eight requests with 128 output tokens per request. Decode numbers are medians of two 256-token responses per class, ordered code, prose, prose, code. The tests used greedy decoding with thinking off and prompt-logit hashing on both arms. The setup guide uses a slightly smaller pool to fit its generated position tables.

## Accuracy and profiles

Both runs passed streaming, a structured tool call, changed-question retrieval and six vision checks (PNG, follow-up, changed JPEG, two images, an image-derived tool call and screenshot reading). All 17 paired completion hashes matched. **11 of the 17 prompt-logit hashes differed.** A different floating-point reduction can change future answers even if greedy text matches today. The combined hashes matched those from the earlier K2=5-only trial. No broad quality or long-term stability claim is implied.

Use `make_config.py --profile NAME` as described in [REPRODUCE.md](REPRODUCE.md). Both ranks must use the same freshly built kit, binaries and config. The generator sets flags in both launcher wrappers because workers start with a clean environment.

| Profile | K2=5 | Parallel narrow FP16 | Striped Engram | Peer rows |
|---|---:|---:|---:|---:|
| `baseline` | 0 | 0 | 0 | 0 |
| `conservative` (generator default) | 0 | 1 | 1 | 1 |
| `combined` | 1 | 1 | 1 | 1 |
| `calibrated` (fixed DSpark timings, original pair) | 1 | 1 | 1 | 1 |

- `TF_DS_EXL3_PF_K5`: native 2.5-bit prefill for eligible experts. Leave off for the original grouped arithmetic.
- `TF_DS_ROW_SPLIT`: distribute independent eight-row FP16 passes across workgroups.
- `TF_DS_ENG_STRIPE`: schedule neighboring workgroups over the same weight tile for the large Engram projections.
- `TF_DS_FP16_PEER`: keep 75 MiB of peer weights for each of two layers per machine, plus a 6 MiB staging buffer. During split prefill exchange the smaller inputs instead of large FP32 intermediate results. Check both worker logs for `FP16 peer layer 1:` and `FP16 peer layer 14:`.

## K6 and calibrated DSpark

**K6 is a build change, not a fifth switch.** The 3-bit (`K2=6`) GU64 prefill kernel now reads two 32-bit words per tile per lane instead of three. The window fits in 64 bits. This does not change the 2.5-bit opt-in above. Run `python3 tools/dsv41-hip/test_pf_decode.py` from the patched upstream checkout with Python and g++ to check the packed states against the reference decoder.

We tested four configurations in this order. Each row shows the median of three uncached 32,534-token prompts and one concurrent burst per client count (96 output tokens per request). All four prefill switches were on. The older build is the one published at [a6aa451](https://github.com/KevLusive/StrixFold-1214/tree/a6aa451), not the current `baseline` profile.

| Build and timing | Effective prefill (tokens/s) | First text (s) | 2 clients (tokens/s) | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| K6, calibrated | 1625.3 | 20.017 | 68.05 | 85.97 | 125.75 |
| Earlier, calibrated | 1585.8 | 20.517 | 67.99 | 85.32 | 125.28 |
| Earlier, upstream timing | 1601.7 | 20.312 | 57.51 | 85.42 | 125.25 |
| K6, upstream timing | 1607.7 | 20.236 | 59.79 | 85.60 | 125.32 |

Averaging the two medians per build, K6 improved effective prefill by **1.43%**. All four runs had the same set of 25 prompt-logit hashes and all 56 concurrent requests passed. The larger two-client difference tracks the timing setting, not the kernel alone. Each combination ran once; retest on your own hardware.

`calibrated` fixes the DSpark cost table rather than learning timings during the run. Widths 1–6 were fitted on this pair, with draft time included. It does not force a constant draft width. To return to upstream timing, regenerate both configs with `combined` and restart the trial.

### Follow-up decode comparison

We kept K6 with calibrated timings. A small-window expert and linear kernel prototype reduced isolated GPU times but lost on single chats in both run orders. These are four untraced passes (K6, prototype, prototype, K6), with a restart between the first two after a candidate startup failure. Single-chat rates are pooled medians for six prose and two code prompts, each run forward and backward per pass at 192 output tokens. Concurrent rates are mean end-to-end aggregate throughput over two bursts per build. DSpark bypassed drafting at eight clients.

| Tokens/s | K6 calibrated | Rejected prototype |
|---|---:|---:|
| Prose | 42.07 | 41.51 |
| Code | 82.52 | 82.13 |
| 2 clients | 68.41 | 67.80 |
| 4 clients | 86.63 | 86.72 |
| 8 clients | 124.68 | 125.59 |

The first K6 pass also measured three uncached 32,534-token prompts: **1,722.3 / 1,677.7 / 1,485.3 tokens/s** in order. The median was **1,677.7 tokens/s** (19.3925 s to first text). The changed question reused 32,256 tokens and reached first text in 0.6521 s. These are the README figures, from a separate run from the four-configuration prefill comparison above.

All 32 paired single-chat replies and 42 paired prompt-logit hashes matched. All 56 concurrent requests passed. Both builds passed streaming, tool calling, six vision checks and a 32K retrieval test. Separate profiling runs failed to complete, so the cause of the slowdown remains open. Neither the prototype nor the experimental history-based scheduler ships in this patch.

## Deployment checks

After the comparison, the original pair switched from 1017 to 1214 with all four switches enabled on both workers. The deployment kept native vision, adaptive DSpark, eight slots, a shared 1,048,576-position pool and a 4 GiB prompt cache. Both machines loaded the same configuration. The previous weights were retained for rollback.

The live endpoint passed streaming, structured tool calling and all six image tests. A 32,529-token uncached retrieval returned the correct answer in **19.307 s**. Changing the question produced a 32,534-token request that reused **32,256 tokens** and finished in **0.706 s**. These are individual **end-to-end** checks, not the median times to first text in the table above. Neither check exercises the full context limit.

For a local acceptance test, run the [smoke tests](OPERATIONS.md) and compare the deployment paths and manifest hashes on both workers. Do not infer the checkpoint from the `dsv41` alias alone. This deployment does not establish stability on other hardware or numerical equivalence to the baseline.

## Reproduce the cold and cached probes

Start a fresh private trial per profile and open the [SSH tunnel](OPERATIONS.md). Run from the patch repository on node1, with `A` set to the trusted deployed tools directory from the guide. Do not reuse the same server cache between runs. The script executes the upstream benchmark client from that directory.

```bash
python3 -m unittest -v test_config
python3 bench_prefill.py "$A"
python3 "$A/bench_stream.py" http://127.0.0.1:18089 dsv41 code,prose,prose,code 180 256 45 "$HOME/1214-decode.json"
```

The prefill script uses the same three prompts and changed suffix as the comparison. Effective prefill means prompt tokens divided by time to first nonempty text, not isolated GPU throughput. It rejects cached first passes and incorrect retrieval. For a numerical comparison, set `LOGITS_SHA=1` identically in both copies of the trial config before launch and compare the `prompt_logits` SHA-256 values in node0's rank log in matched request order. Leave this diagnostic disabled for ordinary serving. For a local comparison repeat in reverse order; use the same model, pool, sampling settings and concurrency each time.
