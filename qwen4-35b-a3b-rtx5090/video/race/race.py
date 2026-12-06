"""Record long-prompt token streams from a running Basalt server for the stock-vs-ours race video.

usage: python3 race.py --url http://127.0.0.1:18790 --arm fork --out streams/ [--reps 3]
Each prompt: one unrelated warm-up request, then --reps recorded runs, greedy, thinking off, no prompt
cache. Writes streams/<arm>-<prompt>-<rep>.json: {prompt_id, prompt_tokens, ttft_s, wall_s, timings,
usage, chunks: [{t, text, tokens}], text}; `t` is seconds since the request was sent (client clock).
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

LIB = Path('/usr/lib/python3.12')
NOTES = Path(__file__).resolve().parents[2] / 'hillclimb'


def prompts(kind='repeat'):
    if kind == 'fresh':
        # three different long documents, each sent once: a prompt neither server has seen before
        ask = ('\n\nWrite a detailed blog post, about 2,500 words, that explains this to a general developer audience. '
               'Plain paragraphs with section headings.')
        return {
            'fresh-notes': 'Here are my engineering notes from tuning an inference engine on one GPU.\n\n' +
                           (NOTES / 'PLAN.md').read_text() + '\n\n' + (NOTES / 'THEORY.md').read_text() + ask,
            'fresh-prior': 'Here is a digest of 31 benchmark receipts from another team.\n\n' + (NOTES / 'PRIOR_ART.md').read_text()[:16000] + ask,
            'fresh-argparse': 'Here is the start of the Python argparse module.\n\n' + (LIB / 'argparse.py').read_text()[:28000] + ask,
        }
    code = '\n\n'.join(f'# file: {n}\n{(LIB / n).read_text()}' for n in ('textwrap.py', 'shlex.py'))
    notes = (NOTES / 'PLAN.md').read_text() + '\n\n' + (NOTES / 'THEORY.md').read_text()
    return {
        'code': 'Here are two Python standard-library modules.\n\n' + code +
                '\n\nRewrite textwrap.py with full type hints on every function and method, keeping the behaviour '
                'identical. Output only the complete rewritten file.',
        'notes': 'Here are my engineering notes from tuning an inference engine on one GPU.\n\n' + notes +
                 '\n\nWrite a detailed blog post, about 2,500 words, that explains this work to a general developer '
                 'audience. Plain paragraphs with section headings.',
    }


def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def run(base, prompt, max_tokens):
    body = {'model': 'bench', 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'top_k': 1,
            'seed': 42, 'max_tokens': max_tokens, 'cache_prompt': False, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    t0 = time.perf_counter()
    chunks, usage, timings, first = [], {}, {}, None
    with post(base + '/v1/chat/completions', body) as f:
        for raw in f:
            if not raw.startswith(b'data: ') or raw.strip() == b'data: [DONE]':
                continue
            part = json.loads(raw[6:])
            now = time.perf_counter() - t0
            usage, timings = part.get('usage') or usage, part.get('timings') or timings
            for ch in part.get('choices', []):
                text = (ch.get('delta') or {}).get('content')
                if text:
                    first = now if first is None else first
                    chunks.append({'t': round(now, 6), 'text': text})
    return {'wall_s': time.perf_counter() - t0, 'ttft_s': first, 'usage': usage, 'timings': timings, 'chunks': chunks,
            'text': ''.join(c['text'] for c in chunks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--max-tokens', type=int, default=4000)
    ap.add_argument('--set', default='repeat', choices=['repeat', 'fresh'])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for pid, prompt in prompts(a.set).items():
        if a.set == 'fresh' and (a.out / f'{a.arm}-{pid}-1.json').exists():
            continue   # a fresh prompt is only fresh once per server: never re-record it
        run(a.url, 'Write one sentence about rivers.', 64)   # warm-up on an unrelated short prompt
        for rep in range(1, a.reps + 1):
            r = run(a.url, prompt, a.max_tokens)
            r.update(arm=a.arm, prompt_id=pid, rep=rep, prompt=prompt)
            (a.out / f'{a.arm}-{pid}-{rep}.json').write_text(json.dumps(r))
            n = r['usage'].get('completion_tokens', 0)
            dec = (n - 1) / (r['wall_s'] - r['ttft_s'])
            print(f'{a.arm} {pid} rep {rep}: prompt {r["usage"].get("prompt_tokens")} tok, {n} out, ttft {r["ttft_s"]:.2f} s, '
                  f'wall {r["wall_s"]:.2f} s, client decode {dec:.1f}, server {r["timings"].get("predicted_per_second")}', flush=True)


if __name__ == '__main__':
    main()
