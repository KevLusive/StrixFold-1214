# DeepSeek V4.1 Flash 1214: combined GPU trial

Two 128 GB Ryzen AI MAX+ 395 machines (Radeon 8060S, gfx1151), Linux, two USB4 TCP links. Both arms used the same 1214 weights, HIP kit and executable, vision enabled, adaptive DSpark, 8 slots, a shared 1,048,576-position pool, 4 GiB prompt cache, 256-token tail checkpoints and GPU prefetch. This is **1214 vs 1214**, not a 1017 comparison.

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
| `combined` (deployed on the original pair) | 1 | 1 | 1 | 1 |

- `TF_DS_EXL3_PF_K5`: native 2.5-bit prefill for eligible experts. Leave off for the original grouped arithmetic.
- `TF_DS_ROW_SPLIT`: distribute independent eight-row FP16 passes across workgroups.
- `TF_DS_ENG_STRIPE`: schedule neighboring workgroups over the same weight tile for the large Engram projections.
- `TF_DS_FP16_PEER`: keep 75 MiB of peer weights for each of two layers per machine, plus a 6 MiB staging buffer. During split prefill exchange the smaller inputs instead of large FP32 intermediate results. Check both worker logs for `FP16 peer layer 1:` and `FP16 peer layer 14:`.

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
