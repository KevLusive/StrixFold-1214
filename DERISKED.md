# DERISKED vs original 1214 on two Strix Halo PCs

[Mia-AiLab DERISKED EXL3 v3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) · [Exact snapshot](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw/tree/f5258388af44e7e4bd6f4dbdb39e647887e28b1b) · [Original quant](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/8aa45ea4118eefed38765e226634c1ea4e34279a) · [Setup and rollback](REPRODUCE.md#choose-the-checkpoint)

**Prose was faster; code and concurrent chats were slower on the K6 suite.** The coding result depends heavily on the task. The LRU cache prompt barely changed (91.795 → 91.745 tokens/s median); the bounded queue fell from 73.50 to 62.01. Both prompts count equally. The fastest single DERISKED code response was 92.24 tokens/s, not the suite median.

## Calibrated K6

[Hardware](README.md#tested-hardware): two Minisforum MS-S1 Max PCs, each with a Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified memory and 2 TB Gen4 NVMe, Performance Mode, two USB4 links. Eight slots, shared 1,048,576-position pool, 4 GiB prompt cache, vision and adaptive DSpark enabled. The switch retained the K6 build and runtime settings; the new weights required new rank caches. The old scores are archived measurements, **not** a same-day alternating A/B or evidence of a change in answer quality.

| Workload | Original published | Original best¹ | DERISKED | vs published | vs best |
|---|---:|---:|---:|---:|---:|
| 32,534-token cold prefill, tokens/s | 1,677.7 | 1,677.7 | 1,644.3 | −1.99% | −1.99% |
| Code, tokens/s | 82.52 | 82.60 | 76.725 | −7.02% | −7.11% |
| Prose, tokens/s | 42.07 | 42.15 | 44.55 | +5.89% | +5.69% |
| 2 chats, total tokens/s | 68.41 | 68.63 | 64.97 | −5.02% | −5.33% |
| 4 chats, total tokens/s | 86.63 | 86.75 | 78.77 | −9.07% | −9.20% |
| 8 chats, total tokens/s | 124.68 | 125.75 | 114.27 | −8.35% | −9.13% |

¹ Best per metric, not one run. [Published K6 results](PERFORMANCE.md#follow-up-decode-comparison) pool the two reference passes. Best uses the better per-pass median for code and prose and the faster individual burst at each concurrency, including the [earlier calibrated K6 run](PERFORMANCE.md#k6-and-calibrated-dspark). No rejected prototypes. The new column uses pooled results, not peaks. Percentages use unrounded new rates against the displayed historical references.

- Three zero-cache prompts returned all three labels correctly. First text arrived at 19.3560, 19.7853 and 22.2008 s (original median 19.3925 s). Effective prefill is prompt tokens divided by time to first text, not GPU-only throughput. Best individual cold rates: original 1,722.3 vs DERISKED approximately 1,681 tokens/s. A changed question reused 32,256 tokens and returned the uppercase label in 0.6431 s to first text vs 0.6521 s originally.
- Two passes, each with two code and six prose prompts forward then reversed. All 32 streams reached 192 tokens. Single-chat rates use `(tokens − 1) / (last text time − first text time)`. Median code by pass: 76.725 / 76.695; prose: 44.55 / 44.50.
- Each pass ended with 2, 4 and 8 simultaneous clients. All 28 responses started with the requested identifier and reached 96 tokens. Aggregate includes prompt processing and request overhead. Burst pairs: 65.02 / 64.93, 76.23 / 81.31, 114.04 / 114.51 tokens/s. These are totals, not per-user speeds.

## Earlier workload replay

The [pre-K6 comparison](PERFORMANCE.md) used fewer prompts and longer outputs. We replayed it separately on DERISKED K6. This comparison changes both build and checkpoint. The original trial also enabled prompt-logit hashing; the new live run did not.

| Workload | Best original of two pre-K6 arms | DERISKED K6 | Difference |
|---|---:|---:|---:|
| LRU cache only, 256 tokens | 88.465 | 91.775 | +3.74% |
| Code-review prose only, 256 tokens | 41.425 | 45.49 | +9.81% |
| 8 clients × 128 tokens, aggregate | 137.0 | 138.89 | +1.38% |

The single-chat order was code, prose, prose, code. The two eight-client bursts used the same prose prompt for every client and reached 138.72 and 139.06 tokens/s with no failures. Do not compare 138.89 directly to the 96-token distinct-ID test above.

## Replay

Use the [private trial](REPRODUCE.md#5-configure-and-run-a-private-trial) with `--profile calibrated`, an idle server, a fresh cache and the [local tunnel](OPERATIONS.md). From the patch repository set `A` to the trusted deployed `tools/dsv41-hip` directory. The scripts execute its `bench_stream.py`. The published clients were exercised on the deployed pair using alternate local tunnel ports.

```bash
python3 bench_prefill.py "$A"
python3 bench_decode.py "$A"
python3 "$A/bench_stream.py" http://127.0.0.1:18089 dsv41 code,prose,prose,code 180 256 45 "$HOME/legacy-decode.json"
```

For the legacy bursts only, from [this Engine Lab checkout](https://github.com/hyukudan/strix-halo-engine-lab/tree/28c51222227e837542b8bea8e995a85d1a02fb41), run:

```bash
for n in 1 2; do
  python3 tools/serve_bench.py --url http://127.0.0.1:18089 --chat \
    --prompt-file scripts/bench/prompts/classes/prose.txt --concurrency 8 \
    --max-tokens 128 --body-extra '{"model":"dsv41","enable_thinking":false,"temperature":0}' \
    --timeout 75 --out "$HOME/legacy-burst-$n.json"
done
```

## What was verified

The 41 shard headers matched the original layout. Each converted rank passed a byte check of 143,744 entries against its own checkpoint. The deployment passed streaming, tool calling and six vision checks, including a synthetic dashboard. These are functional tests, not an evaluation of reasoning, refusal behavior, full-context capacity or general quality. The model weights are hosted by Mia-AiLab, not redistributed here.
