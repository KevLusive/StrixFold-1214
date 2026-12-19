# Reproduce the two-box 1214 experiment

This is an experimental **two-machine Linux build**, not a one-click installer. The tested setup used two Minisforum MS-S1 Max PCs (128 GB unified memory and a 2 TB PCIe Gen4 x4 NVMe SSD in each), two direct USB4 cables and a local HTTP server. No RDMA driver or custom firmware is needed for this TCP path. Use dedicated machines or an isolated maintenance window. Keep existing services and their model directories intact.

**Match [K9](K9.md):** Set `PATCH=strixfold-1214-k9.patch`, `QUANT=derisked` and `PROFILE=k9` in the examples below. Keep those settings together: the 4,096-row capacity is compiled in, while guarded checkpoints are enabled by the rank 0 wrapper. Use separate clean checkouts and deployment paths for each build. For [K8 rollback](K8.md), use `PATCH=strixfold-1214-k8.patch`, `QUANT=derisked`, `PROFILE=calibrated`. K7 also uses `calibrated` with its own patch. Never stack patches. Examples default to the original K6 checkpoint and conservative profile.

**What was checked (K6):** the published patch applies to the pinned tree and reproduces all 16 modified files hashed in the K6 deployment manifest. The CPU asset-only step generated matching token IDs and verified 1,048,576-row RoPE tables. The config renderer was checked against the upstream shell loader. The original GPU trial used separately staged files and longer RoPE tables. The entire fresh-install sequence below has not been rerun on two blank systems.

## Choose the checkpoint

The default is the original Mia-AiLab 1214 EXL3. For [DERISKED 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw/tree/f5258388af44e7e4bd6f4dbdb39e647887e28b1b), set `QUANT=derisked` instead of `QUANT=original` below and keep that shell through the download. This selects both the lock and its checkpoint manifest before the build. The original DeepSeek 1214 Engram pin stays the same. Use clean directories on both machines, never an existing installation: **the rank-cache filenames are identical but the bytes differ**. Keep the prior bundle and paired configs for rollback. If switching back, stop the trial and restore both together.

The DERISKED hardware run used separately staged shards and local byte checks, not a clean run of this guide. The alternate pins were checked against the downloaded snapshot metadata. Do not bypass a failed verification. See [results and limitations](DERISKED.md).

## 1. Before downloading anything

- **node1** builds and controls both processes. **node0** serves HTTP. Run the commands below in one Bash session on node1 unless stated otherwise. Within containers, run them inside the serving environment, not on the outer host. Both environments need persistent home directories. Use simple paths without spaces.
- Follow [upstream setup sections 1–4](https://github.com/Shoestring-dev/StrixFold/blob/89dd6b715f69d6d56035bcca03f87a040d91db54/docs/GETTING-STARTED.md) for GPU access, memory, SSH, Linux packages, Python 3.13 input environments on **both** boxes, Zig 0.17.0 and the pinned AMD Triton wheel. Use the checkout below instead of their clone. Stop before their 1017 downloads. Use the upstream ROCm toolchain with `hipcc` in `/opt/rocm/bin`.
- Both test PCs use Minisforum **Performance Mode**. Record the system mode on each PC and keep it fixed across benchmark runs. The Linux power profile is a separate setting.
- Use different subnets for the two cables. `ssh node0` must reach the actual server environment without a password prompt. Do not expose the interconnect or the HTTP port to the internet. Verify both direct routes with `ip route get ADDRESS`. Install Pillow for `python3 -I` on node0 for JPEG support (for example, the distro `python3-pil` package).
- This straightforward recipe keeps original inputs on both hosts for verification. Allow **at least 700 GB free on node1 and 600 GB on node0**, plus any download-cache overhead. Reserve more if retaining another checkpoint. Source inputs alone total about 416 GB; each generated rank cache is another 107 GB. The build, hashing and copies take time.

```bash
set -euo pipefail
git clone https://github.com/KevLusive/StrixFold-1214.git "$HOME/StrixFold-1214"
P=$HOME/StrixFold-1214
S=$HOME/tfp/src/strixfold-1214
D=$HOME/models/sf1214
O=$D/prepared
mkdir -p "$HOME/tfp/src" "$D"
test ! -e "$O"  # use a fresh output; don't merge with a previous attempt
ssh -o BatchMode=yes node0 'hostname; df -h ~; python3 -I -c "from PIL import Image"'
df -h ~
git clone https://github.com/Shoestring-dev/StrixFold.git "$S"
cd "$S"
git switch -c mia-1214 89dd6b715f69d6d56035bcca03f87a040d91db54
PATCH=strixfold-1214.patch  # or strixfold-1214-k7.patch or strixfold-1214-k8.patch or strixfold-1214-k9.patch
git apply --whitespace=nowarn --check "$P/$PATCH"
git apply --whitespace=nowarn "$P/$PATCH"
T=$S/tools/dsv41-hip
QUANT=original  # change to derisked for the alternate checkpoint
case "$QUANT" in
  original) pins=$P/inputs ;;
  derisked) pins=$P/inputs/derisked ;;
  *) exit 1 ;;
esac
cp "$pins/source_lock.json" "$T/"
cp "$pins/assets/checkpoint_1214.json" "$P/inputs/assets/original_1214.json" "$T/assets/"
# deploy_rank0.sh archives the local commit, NOT the working tree.
git add -f tools/dsv41-hip/test_pf_decode.py tools/dsv41-hip/assets/{checkpoint,original}_1214.json zig/src/families/dsv41/tail_step.zig
git add -u
git -c user.name='Local builder' -c user.email=builder@example.invalid commit -m 'Apply 1214 and pin both snapshots'
C=$(git rev-parse HEAD)
```

## 2. Build on node1

Use a new kit directory. If the pinned Triton kit is already built, set `KIT` to that directory and skip the subshell. If a pinned dependency is unavailable, stop rather than silently substituting a new toolchain.

```bash
KIT=$HOME/tfp/tri/kit/1214/gfx1151
mkdir -p "$(dirname "$KIT")"
(
  cd "$T/tri"
  ~/venvs/triton/bin/python aot_build.py ../../../zig/src/families/dsv41/fixtures/launches.json "$KIT" \
    --extra ../../../zig/src/families/dsv41/fixtures/derived_launches.json --jobs 8
)
~/opt/zig/zig build -j2 dsv41-cpu test test-dsv41-hip-host native-hip \
  -Dhipcc=/opt/rocm/bin/hipcc -Dhip-triton-kit="$KIT" --summary all
B=$S/zig-out/dsv41-cpu/bin
PY=$HOME/venvs/tfp-inputs/bin/python
HF=$HOME/venvs/tfp-inputs/bin/hf
test -x "$B/tf-dsv41-check" && test -x "$HF"
```

## 3. Download the pinned inputs and prepare both caches

Use the actual 1214 files, not 1017 Engram tables. Do **not** also run the README's manual cache example. This step creates the manifest, token map, RoPE tables, both caches and full byte checks. The config caps table generation at 1,048,576 rows. Reserve 49 rows for the engine, leaving 1,048,527 shared positions. This is 49 fewer than our trial's pool, which used 1,114,112-row reference tables. Do not bypass the table-size check.

```bash
model_repo=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"]["repository"])' "$T/source_lock.json")
model_rev=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"]["revision"])' "$T/source_lock.json")
"$HF" download "$model_repo" --revision "$model_rev" --local-dir "$D/core"
"$HF" download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir "$D/engram"
"$PY" "$T/prepare_inputs.py" "$D/core" "$O" --rows 1048576 \
  --rank-cache-bin "$B/tf-dsv41-rank-cache" --check-bin "$B/tf-dsv41-check" \
  --engram-dir "$D/engram" --rope-reference "$T/assets/rope_reference_1048576.json"
H=$(sha256sum "$O/inputs_manifest.json" | cut -d' ' -f1)
"$B/tf-dsv41-engram-check" "$D/engram" --rows 64 --slots 2
"$PY" tools/dsv41-zig/kit/make_bias_vl.py "$D/core" "$O/kit/vision/gate_bias_vl.safetensors"
"$PY" tools/dsv41-zig/kit/make_vision_sidecar.py "$D/core" "$O/tower" \
  --expect 83509aecc36dc4adf053ca2721b3a687059f578536885e08f668a7ff6bbef238
(cd "$O/tower" && sha256sum -c SHA256SUMS)
```

Expected: both cache checks compare 143,744 entries with zero mismatches, both Engram layers agree, the tower has 266 tensors and the core yields 40 image-routing biases. The upstream CPU manifest describes the text bundle; the tower and biases are checked separately. Never reuse someone else's manifest digest or verification report.

## 4. Copy, deploy and verify

Use a new destination on **both** boxes. The upstream deploy script synchronizes its own commit subdirectory with deletion enabled, so don't point it at a shared directory. The following uses an isolated deployment root, not your normal `current` symlink. Use the SSH alias `node0` configured above.

```bash
ssh node0 'mkdir -p models/sf1214 tfp/1214-bin; test ! -e models/sf1214/prepared'
rsync -a --partial --exclude='.cache/' "$D/core" "$D/engram" node0:models/sf1214/
rsync -a --partial --exclude='rank1/' "$O" node0:models/sf1214/
scp "$B/tf-dsv41-check" node0:tfp/1214-bin/
for host in local node0; do
  bash "$T/deploy_rank0.sh" --host "$host" --dest '~/tfp/1214-deploy' \
    --native "$S/zig-out/native-hip" --bin-commit "$C" --ds-kit "$O/kit"
done
SHORT=${C:0:12}
A=$HOME/tfp/1214-deploy/$SHORT/tools/dsv41-hip
# Verify on each node against its local original inputs. This re-reads hundreds of GB.
verify_rank() {
  local rank=$1 bin=$2 tools=$HOME/tfp/1214-deploy/$SHORT/tools/dsv41-hip
  local data=$HOME/models/sf1214
  ~/venvs/tfp-inputs/bin/python -B "$tools/verify_inputs.py" "$data/prepared" \
    --rank "$rank" --model "$data/core" --engram-dir "$data/engram" \
    --expect-manifest-sha256 "$H" --check-bin "$bin/tf-dsv41-check" \
    --tools "$tools" --kit-commit "$C" --pool 1048527 \
    --output "$data/prepared.verify-rank$rank-$(hostname).json"
}
verify_rank 1 "$B"
{ declare -f verify_rank; echo 'verify_rank 0 "$HOME/tfp/1214-bin"'; } | ssh node0 "SHORT=$SHORT H=$H C=$C bash -se"
```

Both reports must say `pass`. If a host is using a container, run verification in that same container so `hostname` matches. Do not disable `VERIFY_REPORT` or ignore missing kernels.

## 5. Configure and run a private trial

Use a fresh checkout of the pinned upstream revision for this patch, not a tree with an earlier patch applied. Rebuild **both** binaries and the matching GPU kit. The generator defaults to `conservative`: parallel narrow FP16 projections, striped Engram processing and peer input exchange. To match the four optimization settings deployed on the original pair, change `PROFILE=conservative` to `PROFILE=combined` below. This also uses the native 2.5-bit expert kernels, which can change prediction scores. Set `PROFILE=calibrated` to add the original pair’s fixed DSpark timings. Use `PROFILE=baseline` to disable the four switches. All profiles include the K6 3-bit prefill change. To undo K6, restore the previous matched binaries and kernel kit on both nodes. See [benchmark notes](PERFORMANCE.md). Always regenerate one config and copy it to both nodes. Stop a running trial before changing its configuration.

Type the **two addresses of node0**, not the addresses of node1. The config generator reads your manifest and the tested vision bias hash. It sets eight slots, adaptive DSpark, 4 GiB cache, GPU prefetch, 256-token tail checkpoints and 1 MiB transfers. Use an idle pair. Stop other GPU services and pause their watchdogs using your own runbook first. Do not start two models on these GPUs.

```bash
cd "$S"
read -rp 'node0 USB4 address on cable 1: ' IP1
read -rp 'node0 USB4 address on cable 2: ' IP2
ip route get "$IP1"; ip route get "$IP2"
export TF_SERVE_CONF=$D/trial.conf
# Choose one: conservative (generator default), combined, calibrated (K6–K8), k9 (K9 only), baseline (comparison).
PROFILE=conservative  # set to k9 for K9, calibrated for K8
python3 "$P/make_config.py" "$C" "$IP1" "$IP2" --profile "$PROFILE" > "$TF_SERVE_CONF"
bash -n "$TF_SERVE_CONF"
scp "$TF_SERVE_CONF" node0:models/sf1214/trial.conf
test "$(sha256sum < "$TF_SERVE_CONF")" = "$(ssh node0 'sha256sum < ~/models/sf1214/trial.conf')"
RUN_ID=preflight "$A/serve-rank1.sh" check >/dev/null
ssh node0 "TF_SERVE_CONF=\$HOME/models/sf1214/trial.conf RUN_ID=preflight ~/tfp/1214-deploy/$SHORT/tools/dsv41-hip/serve-rank0.sh check >/dev/null"
"$A/first_light.sh" up
"$A/first_light.sh" status
ssh node0 'curl -fsS http://127.0.0.1:18089/health'
ssh node0 'curl -fsS http://127.0.0.1:18089/v1/chat/completions -H "Content-Type: application/json" -d @-' <<'JSON'
{"model":"dsv41","messages":[{"role":"user","content":"Reply with just the capital of France."}],"temperature":0,"enable_thinking":false,"max_tokens":16}
JSON
```

Look for `Paris`, a healthy server, `drafts: on` and a HIP vision tower in node0's `~/tfp/run/1214-trial/latest/rank0.log`. If memory checks fail, close other applications; do not lower the safety reserve. The API listens only on **node0 loopback**. To use it from node1, open another terminal and run `ssh -N -L 127.0.0.1:18089:127.0.0.1:18089 node0`. Point your client at `http://127.0.0.1:18089/v1`. Do not forward the unauthenticated service to the public internet.

For a client setup walkthrough, a runnable image and tool-call test, a cache check, benchmarking and help with common errors, continue to [Using and troubleshooting the two-box server](OPERATIONS.md).

## 6. Stop and roll back

From the original node1 shell: `"$A/first_light.sh" down`. In a new shell, set `TF_SERVE_CONF` to `$HOME/models/sf1214/trial.conf`, export it and use the same deployment's `first_light.sh`. Confirm both ranks stopped before starting the previous service and its watchdog. Test a real completion after restoring it. This recipe does not install boot services or overwrite an existing model.