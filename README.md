# StrixFold 1214 — DeepSeek V4.1 Flash on two AMD Strix Halo machines

An unofficial patch set for [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold/tree/89dd6b715f69d6d56035bcca03f87a040d91db54). The two PCs run one model together over **two direct USB4 cables**.

## K10 production · DERISKED 1214

**December 23, 2026** · Two Minisforum MS-S1 Max PCs in Performance Mode, each with a Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified memory and 2 TB Gen4 NVMe SSD. Dual USB4, DSpark and vision enabled.

| K10 benchmark | Result |
| :--- | ---: |
| 32K cold prefill (effective) | **1,721.7 tok/s** |
| Coding · single chat | **82.70 tok/s** |
| Prose · single chat | **46.11 tok/s** |
| 2 concurrent clients · total | **67.27 tok/s** |
| 4 concurrent clients · total | **82.71 tok/s** |
| 8 concurrent clients · total | **121.02 tok/s** |
| 32K cold prompt · time to first text | **18.90 s** |
| 32K cached follow-up · time to first text | **501 ms** |

Effective prefill divides 32,533 input tokens by the mean time to first text across two cold requests. Single-chat rates are medians for 128-token replies. Concurrent rates average two bursts of 96 tokens per client.

[Benchmark details](K10.md#december-23-2026-short-benchmark) · [Earlier production replay and K9 comparison](K10.md#production-replay) (different workloads)

Use the full K10 patch with `--profile k10` and DERISKED weights. K9 is the rollback build.

[Full K10 patch](strixfold-1214-k10.patch) · [Benchmarks, replay and limitations](K10.md) · [Step-by-step setup](REPRODUCE.md) · [DERISKED 2.9 bpw weights](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)

## K9 rollback · DERISKED 1214

**1,584.6 tok/s effective cold prefill at 32K · 74.395 tok/s code · 45.63 tok/s prose · 119.51 tok/s aggregate at eight clients.** Fresh K9 replay on two Minisforum MS-S1 Max PCs in Performance Mode, each with Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified memory and 2 TB PCIe Gen4 x4 NVMe. Dual USB4 TCP, DSpark and vision enabled.

In a separate paired K8 comparison, time to first text fell **4.92% on the 32K cold prompt** and **23.09% on its changed follow-up**. Concurrent throughput averaged 0.33–0.63% lower; reported active memory increased by 2.20 GiB. The K9 replay used `--profile k9`.

[Full K9 patch](strixfold-1214-k9.patch) · [Benchmarks, replay and limitations](K9.md) · [Step-by-step setup](REPRODUCE.md) · [DERISKED 2.9 bpw weights](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)

## Historical K8 · DERISKED 1214

**74.715 tok/s code · 45.81 tok/s prose · 119.37 tok/s across eight clients.** In the paired K7 → K8 → K8 → K7 test, single-chat time fell 1.76%. Four-client throughput averaged 1.25% lower, and 32K retrieval was not faster. The K8 run used `--profile calibrated`, not the conservative generator default.

[Full K8 patch](strixfold-1214-k8.patch) · [Matched K7 comparison, limitations and replay](K8.md) · [Setup](REPRODUCE.md)

## Historical K7 · DERISKED 1214

**73.40 tok/s code · 44.84 tok/s prose · 117.51 tok/s aggregate at eight clients.** On two Minisforum MS-S1 Max systems (Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified RAM and 2 TB PCIe Gen4 x4 NVMe each, Performance Mode, dual USB4), the calibrated K7 build cut total single-chat time by 1.41% versus K6 on the same 12 prompts. The 32K prefill numbers below are K6 measurements, not K7.

[Download the full K7 patch](strixfold-1214-k7.patch) · [Paired results and replay](K7.md) · [Installation and rollback](REPRODUCE.md) · [DERISKED model](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)

## Historical K6 performance — two 1214 quantizations

**[Download Mia-AiLab DERISKED EXL3 v3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)** · [Choose a checkpoint and reproduce](REPRODUCE.md#choose-the-checkpoint) · [Full comparison, previous bests and replay commands](DERISKED.md)

| Workload, tokens/s | Original 1214 | DERISKED 1214 |
|---|---:|---:|
| Prefill · 32,534 uncached tokens | **1,677.7** | 1,644.3 |
| Single chat · code | **82.52** | 76.725 |
| Single chat · prose | 42.07 | **44.55** |
| 8 simultaneous chats · aggregate | **124.68** | 114.27 |

Both use **K6 with `--profile calibrated`**, not the conservative default. DERISKED improved median prose speed but trailed the [historical original](PERFORMANCE.md#follow-up-decode-comparison) on code and simultaneous requests. Single-chat figures are medians across 192-token responses. Eight-chat throughput includes prompt processing and averages two 96-token bursts. These were separate runs on the same pair, not a controlled test of the weights alone. The original checkpoint remains the installation default.

## Tested hardware

- **2 × Minisforum MS-S1 Max** mini PCs running Linux
- **Per PC:** AMD Ryzen AI MAX+ 395, Radeon 8060S (gfx1151), 128 GB unified memory and a 2 TB PCIe Gen4 x4 NVMe SSD
- **System mode:** Minisforum Performance Mode on both PCs (separate from the Linux power profile)
- **Interconnect:** two USB4 cables between the PCs, with a separate TCP/IP subnet on each link

## K6 update

The patch now reads two words instead of three per tile in the 3-bit GU64 prefill path. The [K6 measurements](PERFORMANCE.md#k6-and-calibrated-dspark) separate this change from the optional DSpark timing preset. The latest decode experiments did not improve single-chat speed and are not included.

**[Earlier comparison, before K6](PERFORMANCE.md)** — median effective 32K prefill rose from 1,458 to 1,616.5 tokens/s on the same 1214 build. All 17 paired reply hashes matched, but the optimized 2.5-bit path changed internal prediction scores. Eight-way aggregate throughput was 1.1% lower. This is an experimental source patch, not a turnkey installer. No weights, machine configs or binaries are included.

**[Start here: step-by-step two-machine reproduction guide](REPRODUCE.md)** — prerequisites, pinned downloads, build, full cache verification, vision setup, [config generator](make_config.py), launch, smoke test and rollback. Follow the guide **instead of** the manual developer examples below; you only need to build the caches once.

**[Already installed? Connect an app, resume setup, test vision and tools, or troubleshoot](OPERATIONS.md)**

## Which profile should I use?

Start with `conservative` (the default) for the original 2.5-bit arithmetic. Choose `combined` to enable the four prefill switches, or `calibrated` to also use the fixed DSpark timing table running on the original pair. Both opt-ins can change prediction scores. All profiles start on loopback only. See [step 5](REPRODUCE.md#5-configure-and-run-a-private-trial) and the [deployment checks](PERFORMANCE.md#deployment-checks).

## What changed

- The rank planner and loader recognize 13 FP16 projections, widen BF16 Engram values and map the two renamed DSpark Markov weights.
- HIP dense execution supports the FP16 compressor, index-key and Engram paths. Rebuild the HIP kernel kit together with the binaries: the old kit does not understand the new flags.
- For 2.5-bit experts (layers 18–25), choose the grouped fallback or opt into native half-bit prefill with `--profile combined`. No rounding of the quantization width.
- Parallel FP16 row processing, striped Engram projections and peer input exchange are available together as `--profile conservative`. Rebuild the full kit and both workers from a clean pinned checkout when upgrading.
- Optional `LOCAL_SF_TAIL=256` for finer prompt-cache checkpoints on the server rank.

## Historical comparison: first trial before optimization

Greedy decoding, thinking off, adaptive DSpark on, native vision, 8 slots, 1,048,576 **shared** pool positions, 4 GiB prompt cache, GPU prefetch, 1 MiB stripes. The configured context is not a tested million-token retrieval result.

| Metric | Earlier 1017 trial | 1214 trial |
|---|---:|---:|
| Code decode, median of 3 (tokens/s) | 79.42 | 82.86 |
| Prose decode, median of 3 (tokens/s) | 45.21 | 41.04 |
| Eight concurrent requests, aggregate tokens/s, mean of 2 bursts | 141.71 | 136.36 |
| Uncached 32,529-token prompt, end to end | 18.434 s | 22.839 s |
| Changed question with 32,256 cached tokens | 0.711 s | 0.754 s |

The uncached 1214 request worked out to about 1,424 prompt tokens/s including the short reply, **not** a raw GPU rate. These were separate trials, not a controlled A/B. The 1214 prose answers stopped naturally at 338 tokens rather than the expected 400, tripping the fixed-length benchmark assertion. Streaming, tool calling, six image checks and 16 concurrent requests passed. This does not establish numerical equivalence, relative intelligence or long-term stability. Server rank reported 1.3 GiB headroom after its 12.4 GiB reserve.

## Applying the original K6 patch

For K9 with DERISKED, use the [two-machine guide](REPRODUCE.md) instead of the original-checkpoint example below.

Run from this repository, with Git and the [upstream build prerequisites](https://github.com/Shoestring-dev/StrixFold/blob/89dd6b715f69d6d56035bcca03f87a040d91db54/docs/GETTING-STARTED.md). Use a separate checkout, not a running install.

```bash
PATCH_DIR="$PWD"
git clone https://github.com/Shoestring-dev/StrixFold.git strixfold-src
cd strixfold-src
git switch --detach 89dd6b715f69d6d56035bcca03f87a040d91db54
git apply --check "$PATCH_DIR/strixfold-1214.patch"
git apply "$PATCH_DIR/strixfold-1214.patch"
cp "$PATCH_DIR/inputs/source_lock.json" tools/dsv41-hip/
cp "$PATCH_DIR"/inputs/assets/*_1214.json tools/dsv41-hip/assets/
zig build dsv41-cpu
# Set HIP_TRITON_KIT to the upstream gfx1151 AOT kit directory first.
zig build -j2 native-hip test test-dsv41-hip-host -Dhipcc=/opt/rocm/bin/hipcc -Dhip-triton-kit="${HIP_TRITON_KIT:?set the gfx1151 kit path}"
```

## Original checkpoint inputs and cache checks

Obtain the [Mia-AiLab EXL3 checkpoint](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/8aa45ea4118eefed38765e226634c1ea4e34279a) and shards 47 and 48 of the [official 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) separately. The two Engram shards are **not** interchangeable with 1017. Budget about 416 GB for inputs plus 107 GB per rank cache and room for additional copies. The input locks retain upstream recipe provenance; the checkpoint and original snapshot pins are updated to 1214.

With `CORE`, `ENGRAM` and `OUT` set to separate absolute paths for those inputs and a new output directory:

```bash
set -eu
: "${CORE:?}" "${ENGRAM:?}" "${OUT:?}"
mkdir -p "$OUT"
python3 tools/dsv41-hip/inventory_checkpoint.py "$CORE" --verify-content --output "$OUT/inventory.json"
B=zig-out/dsv41-cpu/bin
"$B/tf-dsv41-engram-check" "$ENGRAM" --rows 64 --slots 2
for r in 0 1; do
  dir="$OUT/rank$r/rank-cache"
  mkdir -p "$dir"
  "$B/tf-dsv41-rank-cache" "$CORE" "$dir" "$r" 2
  "$B/tf-dsv41-check" "$CORE" "$dir" "$r" 2 --bytes 1
done
```

Expected: 143,744 entries and 107,253,233,480 payload bytes per rank, no mismatches. Verify the Engram SHA-256 hashes against `inputs/assets/original_1214.json` as well; the row test alone is not authentication.

**Serving still requires site-specific packaging.** See upstream `tools/dsv41-hip/ADAPTER.md` §8.1. Prepare a new matched vision tower and routing biases from the 1214 core, a verified token map, RoPE tables, input manifest and rank verification reports. The trial used StrixFold's bundled chat template, not the official 1214 template. Keep the previous build and caches separate for rollback. Never point a 1017 launcher at these weights without updating and verifying its bundle.

## Attribution

Based on StrixFold and TensorFold. All changes in the patch files are downstream modifications, not an upstream release. See [LICENSE](LICENSE), [NOTICE](NOTICE), [third-party notices](THIRD_PARTY_NOTICES.md) and `LICENSES/`. Model licenses are separate.