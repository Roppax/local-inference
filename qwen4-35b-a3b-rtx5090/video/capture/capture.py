"""Record real token streams from a running Basalt server, with a timestamp per streamed chunk and per token.

usage: python3 capture.py --url http://127.0.0.1:18790 --arm fork --out streams/ [--reps 3]
For each prompt: one warm-up, then --reps recorded runs. Every run writes streams/<arm>-<prompt>-<rep>.json:
  {arm, prompt_id, prompt, wall_s, ttft_s, usage, timings, chunks: [{t, text, tokens}], text}
`t` is seconds since the request was sent, measured on the client; `tokens` is the chunk's token count from the
server's /tokenize of the cumulative text (exact under BPE for whole chunks). Greedy, thinking off, no prompt cache.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    # greedy JSON: the drafter's best case (nearly every draft accepted)
    'json': 'Return a JSON array of 24 objects, one per planet and major moon of the solar system. Each object has the '
            'keys "name", "type", "parent", "radius_km", "orbital_period_days" and "notable". Output only the JSON.',
    # greedy prose: a chat-like answer
    'prose': 'Explain how a GPU runs a large language model one token at a time, for a curious engineer. '
             'About 450 words, plain paragraphs.',
    # greedy JSON records, close to basalt-bench's struct fixture (repetitive keys: long accepted drafts)
    'records': 'Generate 40 user records as a JSON array. Each record has "id" (1 to 40), "name", "email", "city", '
               '"active" (true or false) and "score" (0 to 100). Output only the JSON.',
}


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def tokens(base, text):
    with post(base + '/tokenize', {'content': text}) as f:
        return len(json.load(f)['tokens'])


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
    wall = time.perf_counter() - t0
    # token counts per chunk: tokenize the cumulative text after each chunk
    acc, prev = '', 0
    for c in chunks:
        acc += c['text']
        n = tokens(base, acc)
        c['tokens'], prev = n - prev, n
    return {'wall_s': wall, 'ttft_s': first, 'usage': usage, 'timings': timings, 'chunks': chunks, 'text': acc,
            'counted_tokens': prev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--max-tokens', type=int, default=900)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for pid, prompt in PROMPTS.items():
        run(a.url, prompt, 64)   # warm-up
        for rep in range(1, a.reps + 1):
            r = run(a.url, prompt, a.max_tokens)
            r.update(arm=a.arm, prompt_id=pid, prompt=prompt, rep=rep)
            (a.out / f'{a.arm}-{pid}-{rep}.json').write_text(json.dumps(r))
            dec = r['timings'].get('predicted_per_second')
            print(f'{a.arm} {pid} rep {rep}: {r["usage"].get("completion_tokens")} tokens ({r["counted_tokens"]} counted), '
                  f'{len(r["chunks"])} chunks, ttft {r["ttft_s"]:.3f} s, wall {r["wall_s"]:.3f} s, server decode {dec}',
                  flush=True)


if __name__ == '__main__':
    main()
