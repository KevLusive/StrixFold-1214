"""Reproduce the 32K cold and changed-question probes using StrixFold's streaming client."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


def prompts():
    line = ('The town library keeps a notebook about its garden. Each morning a volunteer records the '
            'weather, checks the water barrels, and counts the new leaves. Visitors may read the notebook '
            'at the wooden table. At closing time the tools return to their shelves, the paths are swept, '
            'and the notebook is placed beside the window for the next morning.\n')
    seed = (line * 500)[:165966]
    if hashlib.sha256(seed.encode()).hexdigest() != '245637245cc7ec2dac22764de80fc7442314d8efc992c2c70c886c451dd17b35':
        raise ValueError('Unexpected benchmark seed')
    for i, word in enumerate(('maple', 'cedar', 'iris')):
        prefix = f'File {i}.\n' + seed[:80000] + f'\nUnique label: {word}.\n' + seed[80000:]
        yield prefix + '\nReturn only the unique label.', word
    yield prefix + '\nGive the unique label in uppercase only.', 'IRIS'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tools', type=Path, help='trusted StrixFold tools/dsv41-hip directory')
    parser.add_argument('--port', type=int, default=18089)
    args = parser.parse_args()
    import runpy
    run = runpy.run_path(str((args.tools / 'bench_stream.py').resolve(strict=True)))['run']
    rates = []
    for i, (prompt, target) in enumerate(prompts()):
        r = run(f'http://127.0.0.1:{args.port}', 'dsv41', prompt, 12, 100)
        cached = r['usage']['prompt_tokens_details']['cached_tokens']
        print(json.dumps(dict(case=i, tokens=r['prompt_tokens'], cached=cached,
                              ttft_s=r['ttft_s'], reply=r['reply'])), flush=True)
        if i < 3:
            if cached != 0 or r['reply'].strip().lower().rstrip('.') != target:
                sys.exit('Invalid cold probe. Check answer and use a fresh server cache.')
            rates.append(r['prefill_tok_per_s'])
        elif cached <= 31000 or r['reply'].strip() != target:
            sys.exit('Changed-question probe failed: check cache and answer.')
    print('Median effective cold tokens/s:', statistics.median(rates))


if __name__ == '__main__':
    main()
