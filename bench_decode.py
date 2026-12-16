"""Replay the two-pass K6 single-client and burst workloads on a private tunnel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import statistics
import threading
import time


def suite(run, url, prompts):
    samples = []
    bursts = {2: [], 4: [], 8: []}
    for trial in range(2):
        for i in list(range(8)) + list(reversed(range(8))):
            row = run(url, 'dsv41', prompts[i], 192, 40)
            if row['completion_tokens'] != 192 or not row['reply'].strip() or not row['decode_tok_per_s']:
                raise ValueError(f'Incomplete single request: {trial}, {i}')
            samples.append((i, row['decode_tok_per_s']))
            print(json.dumps(dict(trial=trial, case=i, rate=samples[-1][1])), flush=True)
        for n in bursts:
            barrier = threading.Barrier(n)

            def one(i):
                key = f'REF{3810+i}'
                prompt = (f'Begin your answer with exactly {key} on its own line. Then explain in 300 words '
                          'how to design a reliable file backup system.')
                barrier.wait(timeout=20)
                row = run(url, 'dsv41', prompt, 96, 40)
                if not row['reply'].strip().startswith(key) or row['completion_tokens'] != 96:
                    raise ValueError(f'Invalid burst response: {key}')
                return row['completion_tokens']

            with ThreadPoolExecutor(n) as pool:
                start = time.monotonic()
                count = sum(pool.map(one, range(n)))
                rate = count / (time.monotonic() - start)
            bursts[n].append(rate)
            print(json.dumps(dict(trial=trial, clients=n, aggregate=rate)), flush=True)
    print(json.dumps(dict(code=statistics.median(v for i, v in samples if i in (0, 7)),
                          prose=statistics.median(v for i, v in samples if i not in (0, 7)),
                          aggregate={n: statistics.mean(v) for n, v in bursts.items()})))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tools', type=Path, help='trusted StrixFold tools/dsv41-hip directory')
    cli.add_argument('--port', type=int, default=18089)
    args = cli.parse_args()
    client = runpy.run_path(str((args.tools / 'bench_stream.py').resolve(strict=True)))
    PROMPTS = client['PROMPTS']
    prompts = [PROMPTS['code'],PROMPTS['prose'],'Write a 400-word story about a musician who hears the future in a piano rehearsal. Begin with the story, not a title.',
               'Explain to a 12-year-old in 400 words why the seasons change and what it means for the two hemispheres.',
               'Write a 400-word internal memo to staff explaining an office move, the timeline, disruptions and how to raise concerns.',
               'Write a 400-word critique of the claim that more data always produces better predictions. Include concrete examples.',
               'Give a 400-word walking tour of a fictional coastal village. Include unusual factual details about three buildings.',
               'Implement a thread-safe Python bounded queue from scratch with two condition variables and unit tests.']
    suite(client['run'], f'http://127.0.0.1:{args.port}', prompts)
