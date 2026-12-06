"""Turn recorded streams and the benchmark data into the film's data file: video/film/src/app/recorded.json.

python prep.py   (run from anywhere; paths are relative to this file)
Picks the median-wall rep of each fork stream, checks greedy parity against stock, and writes:
  streams.<id>: {prompt, text, ttft_s, wall_s, server_tps, tokens, chunks: [[t_s, cum_chars, cum_tokens], ...]}
  community: {stock: [...decode_tps], fork: [...]}; parity: {rows, equal_rows, tokens}; public_best: 909.8
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # qwen4-35b-a3b-rtx5090/
OUT = HERE.parent / 'film/src/app/recorded.json'


def load(arm, pid):
    return [json.loads((HERE / 'streams' / f'{arm}-{pid}-{r}.json').read_text()) for r in (1, 2, 3)]


streams = {}
for pid in ('prose', 'records'):
    fork, stock = load('fork', pid), load('stock', pid)
    assert all(r['text'] == fork[0]['text'] for r in fork + stock), f'{pid}: greedy output differs between runs/arms'
    run = sorted(fork, key=lambda r: r['wall_s'])[1]           # the median of three by wall time
    cum_c = cum_t = 0
    chunks = []
    for c in run['chunks']:
        cum_c += len(c['text'])
        cum_t += c['tokens']
        chunks.append([round(c['t'], 6), cum_c, cum_t])
    assert cum_c == len(run['text'])
    streams[pid] = {'prompt': run['prompt'], 'text': run['text'], 'ttft_s': run['ttft_s'], 'wall_s': run['wall_s'],
                    'server_tps': run['timings']['predicted_per_second'], 'tokens': run['usage']['completion_tokens'],
                    'counted_tokens': cum_t, 'rep': run['rep'], 'chunks': chunks,
                    'stock_wall_s': statistics.median(r['wall_s'] for r in stock),
                    'stock_server_tps': statistics.median(r['timings']['predicted_per_second'] for r in stock)}
    print(pid, 'rep', run['rep'], 'tokens', cum_t, 'wall', round(run['wall_s'], 3), 'server', run['timings']['predicted_per_second'])

community = {'stock': [], 'defaults': [], 'fork': []}
for f in sorted((ROOT / 'data/community').glob('*.json')):
    arm = 'fork' if '-v2-' in f.stem else 'defaults' if '-def-' in f.stem else 'stock'
    community[arm].append(json.loads(f.read_text())['decode_tps'])
par = json.loads((ROOT / 'data/parity/parity_summary.json').read_text())['pairs']['v2 vs base']
data = {'streams': streams, 'community': community,
        'parity': {'rows': par['rows'], 'equal_rows': par['equal_rows'], 'tokens': par['tokens']},
        'public_best': 909.8}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, separators=(',', ':')))
print('wrote', OUT, OUT.stat().st_size, 'bytes; community medians',
      {k: statistics.median(v) for k, v in community.items()})
