# Using and troubleshooting the two-box server

Start with [REPRODUCE.md](REPRODUCE.md). These commands assume its folder names and SSH alias. **node1** controls both processes. **node0** receives HTTP requests. Run these commands in the same host or container environments you used for installation. Nothing below requires publishing a port on the internet.

## I closed my terminal. How do I get back?

In Bash on node1, restore the variables from the guide. This assumes you have not switched the source checkout to another commit. If you did, use the original full build commit for `C`, not a newer HEAD. Do not regenerate a manifest just to make its hash match a config.

```bash
P=$HOME/StrixFold-1214
S=$HOME/tfp/src/strixfold-1214
D=$HOME/models/sf1214
O=$D/prepared
cd "$S" || exit 1
T=$S/tools/dsv41-hip
B=$S/zig-out/dsv41-cpu/bin
PY=$HOME/venvs/tfp-inputs/bin/python
HF=$HOME/venvs/tfp-inputs/bin/hf
KIT=$HOME/tfp/tri/kit/1214/gfx1151
C=$(git rev-parse HEAD)
SHORT=${C:0:12}
A=$HOME/tfp/1214-deploy/$SHORT/tools/dsv41-hip
export TF_SERVE_CONF=$D/trial.conf
if test -f "$O/inputs_manifest.json"; then H=$(sha256sum "$O/inputs_manifest.json" | cut -d' ' -f1); fi
```

If preparation is incomplete, resume at the appropriate section of the installation guide. If both deployments and your trial config already exist, inspect them before starting anything:

```bash
grep -E '^(DEPLOY_DIR|BUNDLE_SHA256|CONTEXT|POOL|STREAMS|SERVE_HOST|SERVE_PORT)=' "$TF_SERVE_CONF"
sha256sum < "$TF_SERVE_CONF"
ssh node0 'sha256sum < ~/models/sf1214/trial.conf'
"$A/first_light.sh" status
```

The config hashes must match and the deployment directory should end in `$SHORT`. If both workers are stopped and the GPUs are free, use `"$A/first_light.sh" up`. Stop them with `"$A/first_light.sh" down` **before** reverting to a previous service. A running process alone does not prove inference works.

## Connect a local app

On node1, leave this running in its own terminal. If the app runs on a laptop instead, run it on the laptop with an SSH alias that reaches node0. In a container setup the SSH endpoint must be able to reach the model server's loopback address.

```bash
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18089:127.0.0.1:18089 node0
```

Choose an OpenAI-compatible provider in the app. Use **base URL** `http://127.0.0.1:18089/v1`, **model** `dsv41`. Leave the API key blank; if a client enforces a value, use `local` (not a secret). Do not enter a real cloud API key. From another terminal on the app machine:

```bash
curl -fsS http://127.0.0.1:18089/health
curl -fsS http://127.0.0.1:18089/v1/models
```

Expect `status: ok`, `warming: false` and model ID `dsv41`. The model ID is an alias, not proof of checkpoint identity: check the 1214 manifest and deployment path too. Closing the SSH tunnel disconnects clients; it does not stop the GPUs.

## Smoke test: tools, image reading and a cached follow-up

Run this in a terminal with the tunnel open on an **idle** server. Requires Python 3 and Pillow on the client. It builds an image locally; no external image or external tool is fetched or executed. It asks for a tool call but only checks the proposed arguments. A model may phrase answers differently; inspect failures before assuming a GPU issue.

```bash
python3 - <<'PY'
import base64, io, json, time, urllib.request
from PIL import Image
url = 'http://127.0.0.1:18089/v1/chat/completions'
def chat(content, **options):
    body = dict(model='dsv41', temperature=0, enable_thinking=False, max_tokens=100,
                messages=[dict(role='user', content=content)], **options)
    request = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type':'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    message = result['choices'][0]['message']
    usage = result['usage']
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens')
    print(round(time.monotonic()-start, 3), 'seconds,', usage['prompt_tokens'], 'prompt tokens,', cached, 'cached:', message)
    return message, cached
schema = dict(type='object', properties={'number':{'type':'integer'}}, required=['number'])
tool = dict(type='function', function=dict(name='lookup_ticket', description='Look up a ticket by number', parameters=schema))
m, _ = chat('Use lookup_ticket to check ticket 481 now.', tools=[tool])
f = m['tool_calls'][0]['function']
assert f['name'] == 'lookup_ticket' and json.loads(f['arguments']) == {'number':481}
buf = io.BytesIO()
Image.new('RGB', (640, 480), 'blue').save(buf, format='PNG')
uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
m, _ = chat([{'type':'image_url','image_url':{'url':uri}}, {'type':'text','text':'Name the single color in this image.'}])
assert 'blue' in m['content'].lower()
prefix = 'Run '+str(time.time_ns())+'\n' + 'A quiet afternoon in the library. ' * 1500 + '\nSecret project name: Iris.\n'
for question in ('Return the project name only.', 'What is the project name? Only the name please.'):
    m, cached = chat(prefix + question)
    assert 'iris' in m['content'].lower()
assert cached is not None and cached > 0, 'No reported prefix reuse'
PY
```

The elapsed times above include generating the reply. **They are not raw prefill throughput.** The last two prompts share a long beginning and change the question. A nonzero `cached_tokens` on the last request confirms text prefix reuse. It does not measure image caching.

## Compare speeds fairly

With the tunnel on node1, variables restored and the queue empty:

```bash
python3 "$A/bench_stream.py" http://127.0.0.1:18089 dsv41 code,prose,prose,code 180 256 90 "$HOME/1214-bench.json"
```

Inspect `cases_full` in the JSON. Compare the same case and output length, with DSpark, slots and sampling fixed. A natural stop before 256 tokens is not a crash. Measure long prompts separately, changing the **first** tokens for cold runs. Check the returned cached count is zero. Use prompt tokens divided by seconds to first text for effective prefill, not seconds to finish. Alternate build order when testing small gains. Never compare aggregate throughput across eight users with single-user decode speed.

## If something goes wrong

| Symptom | First check |
|---|---|
| `ssh node0` prompts for a password | Fix key-based login from the serving environment. `ssh -o BatchMode=yes node0 hostname` must succeed. |
| One USB4 link is unused | Check `ip -br -4 addr` on both hosts and `ip route get` for each node0 cable address on node1. The routes should use different interfaces. |
| No matching Python wheel | Use the pinned Python 3.13 environment and AMD wheel from upstream, not the system Python by accident. |
| Download stopped | Re-run the same pinned `hf download` command, keeping partial data. Do not trust file size alone. |
| Preparation failed | Inspect `FAILED.json` and `rank*-check.log`. Check free space with `df -h ~`. Keep the failed output separate and use a fresh output directory after correcting the cause. |
| Missing verification report | Verify on the actual worker host/container. Its hostname is part of the filename. Never copy the other rank's report or turn verification off. |
| The ranks differ | Compare config, manifest, kit and deployed commit. Build once and deploy to both. |
| Not enough `MemAvailable` | Check `free -h` and stop competing GPU workloads safely. Do not reduce the safety reserve. A 1M pool is shared, not 1M per slot. |
| Vision fails but text works | Check `MODALITIES=text_image`, the tower checksums on node0 and the bias file on both hosts. For JPEG, run `ssh node0 'python3 -I -c "from PIL import Image"'`. |
| HTTP connection refused | Test `ssh node0 'curl -fsS http://127.0.0.1:18089/health'` first. If it works, check the tunnel, not the model. |

Look at `~/tfp/run/1214-trial/latest/rank1.log` on node1 and `~/tfp/run/1214-trial/latest/rank0.log` on node0. If asking for help, share the failing step, GPU model, ROCm and Zig versions, commit IDs and a short **redacted** error. Do not post private addresses, tokens, full environment dumps, user prompts, model files or screenshots with secrets.
