"""Stream one chat answer from the local Basalt server to the terminal, then print the measured speed.

usage: chat.py PROMPT   (server: $BASALT_URL, default http://127.0.0.1:18790; greedy, thinking off)
"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get('BASALT_URL', 'http://127.0.0.1:18790')
body = {'model': 'bench', 'messages': [{'role': 'user', 'content': sys.argv[1]}], 'temperature': 0, 'top_k': 1,
        'max_tokens': 2400, 'cache_prompt': False, 'stream': True, 'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False}}
req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
t0 = time.perf_counter()
first = None
usage = {}
out = sys.stdout
with urllib.request.urlopen(req) as f:
    for raw in f:
        if not raw.startswith(b'data: ') or raw.strip() == b'data: [DONE]':
            continue
        part = json.loads(raw[6:])
        usage = part.get('usage') or usage
        for ch in part.get('choices', []):
            text = (ch.get('delta') or {}).get('content')
            if text:
                first = first or time.perf_counter()
                out.write(text)
                out.flush()
end = time.perf_counter()
n = usage.get('completion_tokens', 0)
rate = (n - 1) / (end - first) if first and n > 1 else 0
out.write(f'\n\n\033[1;34m{rate:,.0f} tok/s\033[0m  \033[2m{n:,} tokens in {end - t0:.2f} s · Qwen4-35B-A3B NVFP4 · Basalt\033[0m\n\n')
out.flush()
