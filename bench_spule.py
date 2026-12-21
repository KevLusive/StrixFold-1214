"""Run against a fresh, idle Spule server with no matching cached prompts."""
import argparse
import json
import statistics
import time
import urllib.request as http

from bench_prefill import prompts


CASES = [
    ('code', 'Implement a Python bounded queue using two conditions. Include unit tests and comments.'),
    ('prose', 'Write a 500-word story about a lighthouse keeper discovering a lost letter.'),
    ('code', 'Write a Rust iterator for merging sorted streams with example usage and tests.'),
    ('prose', 'Write a 500-word guide to choosing a home battery for rooftop solar.'),
    ('code', 'Implement a Python HTTP cache with TTL, ETag support, documentation and tests.'),
    ('prose', 'Give a 500-word walking tour of an imaginary coastal village. Describe the inhabitants.'),
]


def run(args, kind, index, prompt, cap, target=None):
    body = dict(model=args.model, stream=True, stream_options={'include_usage': True},
                temperature=0, reasoning_effort='low', max_tokens=cap,
                messages=[{'role': 'user', 'content': prompt}])
    req = http.Request(args.base.rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                       {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = visible = None
    output = ''
    timing = usage = None
    finish = None
    done = False
    with http.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                break
            chunk = json.loads(data)
            if chunk.get('error'):
                raise RuntimeError(chunk['error'])
            timing = chunk.get('timings') or timing
            usage = chunk.get('usage') or usage
            for choice in chunk.get('choices', []):
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta', {})
                text = delta.get('content') or ''
                elapsed = time.monotonic() - start
                if text or delta.get('reasoning_content'):
                    first = first or elapsed
                if text.strip():
                    visible = visible or elapsed
                output += text
    if not (done and usage and timing and first):
        raise RuntimeError('Incomplete stream, usage or timings')
    n = usage['prompt_tokens']
    cached = usage['prompt_tokens_details']['cached_tokens']
    answer = output.strip().rstrip('.')
    row = dict(case=index, kind=kind, prompt=n, cached=cached,
               completion=usage['completion_tokens'], first_delta_s=round(first, 4),
               answer_s=round(visible, 4) if visible else None,
               total_s=round(time.monotonic() - start, 4), timings=timing)
    if target:
        row.update(answer=answer[:80], correct=answer == target)
        if kind == 'cold' and not cached:
            row['effective_tps'] = round(n / first, 2)
    else:
        row.update(has_text=bool(answer), at_cap=usage['completion_tokens'] == cap,
                   chars=len(output.strip()), finish=finish)
    print(json.dumps(row), flush=True)
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', default='http://127.0.0.1:18080/v1')
    cli.add_argument('--model', default='nemochonk-nano')
    cli.add_argument('--long-decode', action='store_true', help='Run a separate 4096-token completion pass')
    args = cli.parse_args()
    run(args, 'warmup', 0, 'Say hello.', 128)
    if args.long_decode:
        for i, (kind, prompt) in enumerate(CASES):
            run(args, kind, i, prompt, 4096)
        return
    long = [run(args, 'cold' if i < 3 else 'follow', i, prompt, 256, answer)
            for i, (prompt, answer) in enumerate(prompts())]
    rows = [run(args, kind, i, prompt, 384)
            for seq in (list(enumerate(CASES)), list(reversed(list(enumerate(CASES)))))
            for i, (kind, prompt) in seq]
    if not all(x['correct'] for x in long) or long[-1]['cached'] < 0.9 * long[-1]['prompt']:
        raise RuntimeError('Check retrieval and cache before quoting results')
    print('Median cold input / first delta:', statistics.median(x['effective_tps'] for x in long[:3]))
    for label in ('code', 'prose'):
        rates = [r['timings']['predicted_per_second'] for r in rows if r['kind'] == label]
        print(label, 'median server decode:', statistics.median(rates))


if __name__ == '__main__':
    main()
