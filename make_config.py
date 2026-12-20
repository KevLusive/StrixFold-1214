#!/usr/bin/env python3
"""Generate a loopback-only 1214 trial configuration on node1, after verification."""
import argparse
import hashlib
import ipaddress
import json
import re
from pathlib import Path


PROFILES = {'baseline': (0, 0, 0, 0), 'conservative': (0, 1, 1, 1), 'combined': (1, 1, 1, 1),
            'calibrated': (1, 1, 1, 1), 'k9': (1, 1, 1, 1), 'k10': (1, 1, 1, 1)}
# Inclusive verification + drafting cost in ms. Only widths 1–6 were refit.
ROUND_MS = ('35.16,42.23,46.84,51.77,56.05,59.03,66.27,71.02,'
            '75.77,80.52,85.27,90.02,94.77,99.52,104.27,109.02')


def render(template, commit, manifest, bias, primary, secondary, profile='conservative'):
    k5, row, stripe, peer = PROFILES[profile]
    flags = (f'TF_DS_EXL3_PF_K5={k5} TF_DS_ROW_SPLIT={row} '
             f'TF_DS_ENG_STRIPE={stripe} TF_DS_FP16_PEER={peer}')
    if not re.fullmatch('[a-f0-9]{40}', commit):
        raise ValueError('Expected full build commit')
    if not all(re.fullmatch('[a-f0-9]{64}', s) for s in (manifest, bias)):
        raise ValueError('Invalid digest')
    if primary == secondary:
        raise ValueError('Specify two distinct node0 USB4 addresses')
    settings = dict(MASTER_IP=str(ipaddress.IPv4Address(primary)),
                    TP_STRIPE=str(ipaddress.IPv4Address(secondary)),
                    DEPLOY_DIR="'$HOME/tfp/1214-deploy/" + commit[:12] + "'",
                    BUNDLE="'$HOME/models/sf1214/prepared'", BUNDLE_SHA256=manifest,
                    ENGRAM_DIR="'$HOME/models/sf1214/engram'", DS_KIT="'$BUNDLE/kit'",
                    RUN_ROOT="'$HOME/tfp/run/1214-trial'", VERIFY_REPORT=1,
                    SERVE_HOST='127.0.0.1', SERVE_PORT=18089, BENCH=0,
                    CONTEXT=1048527, POOL=1048527, STREAMS=8, PARALLEL=8,
                    PROMPT_CACHE_GIB=4, DRAFTS=1, DRAFT_BYPASS_AT=6,
                    FILL_CUT_IN=2048, L2_PREFETCH=1, COLL_STRIPE_MIB=1,
                    MODALITIES='text_image', IMAGE_ROWS_CACHE_MIB=64,
                    VISION_DIR="'$BUNDLE/tower'", VISION_BIAS_SHA256=bias,
                    MAX_IMAGE_TOKENS=4096, PEAK_GIB=107,
                    WRAP0=f"'/usr/bin/env {flags} LOCAL_SF_TAIL=256 TF_COLL_CHUNK_MIB=1 TF_COLL_PIPE_MIB=8'",
                    WRAP1=f"'/usr/bin/env {flags} TF_COLL_CHUNK_MIB=1 TF_COLL_PIPE_MIB=8'")
    if profile == 'k10':
        settings['COLL_SLOT_KIB'] = 40960
    if profile in ('k9', 'k10'):
        settings['CHUNK_ROWS'] = 4096
        settings['WRAP0'] = settings['WRAP0'].replace('LOCAL_SF_TAIL=256', 'LOCAL_GUARD_TAIL=1 LOCAL_SF_TAIL=128')
    if profile in ('calibrated', 'k9', 'k10'):
        settings.update(ROUND_MS=ROUND_MS, DRAFT_MS=0, FROZEN_TIMING=1, HC_INLINE=0)
    for key, value in settings.items():
        template, count = re.subn(rf'^#?{key}=.*$', f'{key}={value}', template, flags=re.M)
        if count != 1:
            raise ValueError(f'Unexpected upstream template: {key}, {count} matches')
    return template


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('commit', help='full local build commit')
    ap.add_argument('primary', help='node0 first USB4 IPv4 address')
    ap.add_argument('secondary', help='node0 second USB4 IPv4 address')
    ap.add_argument('--profile', choices=tuple(PROFILES), default='conservative',
                    help='Default: conservative. Match k9/k10 to the respective full patch. Combined, calibrated, k9 and k10 can change floating-point results.')
    args = ap.parse_args()
    root = Path.home() / 'models/sf1214/prepared'
    manifest = (root / 'inputs_manifest.json').read_bytes()
    doc = json.loads(manifest)
    if doc['status'] != 'pass' or doc['scope'] != 'cpu_rank_inputs' or doc['rows'] != 1048576 or doc['declared_checkpoint']['revision'] != '8aa45ea4118eefed38765e226634c1ea4e34279a':
        raise ValueError('Expected a fully prepared 1214 bundle with 1048576 RoPE rows')
    bias = hashlib.sha256((root / 'kit/vision/gate_bias_vl.safetensors').read_bytes()).hexdigest()
    if bias != '258d2a204b9ab241b0b58f79a4fbcf91d83f0e4dabdc7ed8ac85b4c10e558274':
        raise ValueError('Vision routing bias does not match the tested 1214 core')
    template = Path('tools/dsv41-hip/serve.conf').read_text()
    print(render(template, args.commit, hashlib.sha256(manifest).hexdigest(), bias, args.primary, args.secondary, args.profile), end='')


if __name__ == '__main__':
    main()