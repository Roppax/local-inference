"""Charts for the Basalt fork results, drawn from data/ and labbench/ (no hand-typed measurements).

uv run --with matplotlib --with fonttools --with brotli python charts/make_charts.py --fonts DIR
  DIR: Satoshi and IBM Plex Mono .woff2 files (optional; without it matplotlib's default sans is used).
Writes charts/png/*.png at 1600 x 900 and prints every number it plots.
"""
import argparse
import json
import statistics
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'png'

# The public reference rows (not measured by us): upstream's community-1 table and aktor-lab's post.
BEST_PUBLIC = 909.8   # jesdga95/basalt docs/community/runs/qwen4-35b-a3b, giveen, RTX 5090 at 475 W, main 89c94034
AKTOR_POST = 901.5    # aktor-lab receipt rtx5090-community1-rc2-vs-main-85d2c860: warm, decode-only harness

BLUE, BLUE_LIGHT = '#2D5BFF', '#9DB3FF'
GREY, GREY_LIGHT = '#5E6573', '#B9BEC8'
INK, MUTED, RULE = '#111318', '#6B7280', '#D5D9E0'
MONO = 'IBM Plex Mono'


def load_fonts(fonts: Path | None):
    if fonts is None:
        return 'DejaVu Sans'
    from fontTools.ttLib import TTFont
    tmp = Path(tempfile.mkdtemp())
    for woff in fonts.glob('*.woff2'):
        family = 'Satoshi' if woff.stem.startswith('Satoshi') else 'IBM Plex Mono'
        weight = int(next(p for p in woff.stem.replace('-', ' ').split() if p.isdigit()))
        style = {300: 'Light', 400: 'Regular', 500: 'Medium'}.get(weight, 'Regular')
        f = TTFont(woff)
        f.flavor = None
        f['OS/2'].usWeightClass = weight
        names = f['name']
        names.names = [n for n in names.names if n.nameID not in (16, 17)]   # Satoshi 400 names its family "false"
        for nid, v in ((1, family), (2, style), (4, f'{family} {style}'), (6, f'{family.replace(" ", "")}-{style}')):
            names.setName(v, nid, 3, 1, 0x409)
            names.setName(v, nid, 1, 0, 0)
        f.save(tmp / f'{woff.stem}.ttf')
        font_manager.fontManager.addfont(str(tmp / f'{woff.stem}.ttf'))
    return 'Satoshi'


def style(family):
    plt.rcParams.update({
        'font.family': family, 'font.size': 10.5, 'axes.titlesize': 12, 'axes.titleweight': 'medium',
        'axes.titlepad': 12, 'axes.labelsize': 10, 'axes.labelcolor': MUTED, 'axes.labelpad': 8,
        'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.major.pad': 6, 'ytick.major.pad': 6,
        'legend.fontsize': 9.5, 'legend.frameon': False, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
        'axes.edgecolor': RULE, 'axes.linewidth': 1.0,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#EDEFF3', 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def figure():
    fig = plt.figure(figsize=(8, 4.5))   # 1600 x 900 at 200 dpi
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.27, wspace=0.26)
    return fig


def save(fig, name, kicker, body):
    fig.text(0.014, 0.125, kicker.upper(), ha='left', va='bottom', fontsize=8, family=MONO, color=BLUE, fontweight='medium')
    fig.text(0.014, 0.024, body, ha='left', va='bottom', fontsize=9, color=MUTED, linespacing=1.35)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def med(xs):
    return statistics.median(xs), min(xs), max(xs)


# ---------------------------------------------------------------- data
def community():
    """community-1 rows by arm: stock d3ddafb4 (b0 hc/pin, base), fork defaults only (def), the fork (v2)."""
    arms = {'stock': [], 'defaults': [], 'fork': []}
    for f in sorted((ROOT / 'data/community').glob('*.json')):
        r = json.loads(f.read_text())
        arm = 'fork' if '-v2-' in f.stem else 'defaults' if '-def-' in f.stem else 'stock'
        arms[arm].append(r)
    return arms


def server():
    """Server-mode legs (speed_receipt.py lines) by arm: stock (base) and the fork (v2); the cap16 legs are a rejected lever."""
    arms = {'stock': [], 'fork': []}
    for f in sorted((ROOT / 'data/server').glob('*.jsonl')):
        arm = 'stock' if '-base-' in f.stem else 'fork' if '-v2-' in f.stem else None
        if arm is None:
            continue
        cells = {}
        for line in f.read_text().splitlines():
            if line.startswith('{"ctx"'):
                c = json.loads(line)
                cells[(c['workload'], c['concurrency'])] = c['median_stream_tok_s']
        arms[arm].append(cells)
    return arms


def labbench():
    rows = [json.loads(l) for l in (ROOT / 'labbench/records.jsonl').read_text().splitlines() if l.strip()]
    def pick(profile, n):
        got = [r['decode_tps'] for r in rows if r['profile'] == profile and r['task'] == 'speed-ledger' and r['prompt_tokens'] == n]
        assert got, (profile, n)
        return got
    return {n: {'stock': pick('stock-nvfp4-dflash2-1m' if n > 524288 else 'stock-nvfp4-dflash2-131k', n),
                'fork': pick('hc-nvfp4-dflash2-1m' if n > 524288 else 'hc-nvfp4-dflash2-131k', n)}
            for n in (16384, 130560, 1046528)}


# ---------------------------------------------------------------- charts
def chart_headline(arms):
    fig = figure()
    ax = fig.add_subplot(1, 1, 1)
    groups = [('Stock Basalt\n(aktor RC2, d3ddafb4)', arms['stock'], GREY_LIGHT, GREY),
              ('Fork: RAM table +\ntuned defaults', arms['defaults'], BLUE_LIGHT, BLUE_LIGHT),
              ('Our fork\n(+ sampled-head fix)', arms['fork'], BLUE, BLUE)]
    for i, (label, rs, fill, edge) in enumerate(groups):
        ys = [r['decode_tps'] for r in rs]
        m, lo, hi = med(ys)
        ax.bar(i, m, width=0.56, color=fill, zorder=2)
        jitter = [(k - (len(ys) - 1) / 2) * 0.05 for k in range(len(ys))]
        ax.scatter([i + j for j in jitter], ys, s=14, color=INK if i == 2 else GREY, zorder=3, linewidths=0)
        ax.annotate(f'{m:.0f}', (i, hi), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=10.5,
                    fontweight='medium')
        print(f'headline {label.splitlines()[0]}: median {m:.1f}, range {lo}-{hi}, n={len(ys)}')
    for y, text, ls in ((BEST_PUBLIC, f'best public RTX 5090 row  {BEST_PUBLIC}', '-'),
                        (AKTOR_POST, f"aktor's post (warm, decode-only)  {AKTOR_POST}", ':')):
        ax.axhline(y, color=INK, lw=0.9, ls=ls, zorder=1)
        ax.text(-0.42, y + (6 if ls == '-' else -6), text, fontsize=8, family=MONO, color=INK,
                va='bottom' if ls == '-' else 'top')
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set_ylim(600, 1000)
    ax.set_ylabel('Decode throughput (tokens/s)')
    ax.set_title('Basalt community-1 on one RTX 5090', loc='left')
    save(fig, 'fig1-community1',
         'Figure 1. Official benchmark, same card, same NVFP4 pack',
         f'basalt-bench --community: cold engine per phase, no flags allowed, token-weighted conv + struct + prose. Bars: medians;\n'
         f'dots: individual runs (n = {len(arms["stock"])}, {len(arms["defaults"])}, {len(arms["fork"])}). Greedy output is token-identical across all three builds.')


def chart_workloads(arms):
    fig = figure()
    ax = fig.add_subplot(1, 1, 1)
    wl = [('conv', 'Conversation\n(sampled, T 0.6)'), ('prose', 'Prose\n(sampled, T 0.6)'), ('struct', 'Structured JSON\n(greedy)')]
    width = 0.36
    for k, (arm, label, color) in enumerate((('stock', 'Stock Basalt', GREY_LIGHT), ('fork', 'Our fork', BLUE))):
        for i, (key, _) in enumerate(wl):
            ys = [r[f'decode_{key}_tps'] for r in arms[arm]]
            m, lo, hi = med(ys)
            x = i + (k - 0.5) * width
            ax.bar(x, m, width=width * 0.92, color=color, label=label if i == 0 else None, zorder=2)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=2.5, zorder=3)
            ax.annotate(f'{m:.0f}', (x, hi), textcoords='offset points', xytext=(0, 4), ha='center', fontsize=8.5)
            print(f'workload {key} {arm}: median {m:.1f} range {lo}-{hi}')
    ax.set_xticks(range(3), [w[1] for w in wl])
    ax.set_ylim(0, 1400)
    ax.set_ylabel('Decode throughput (tokens/s)')
    ax.legend(loc='upper left')
    ax.set_title('Where the gain comes from', loc='left')
    save(fig, 'fig2-workloads',
         'Figure 2. community-1 by workload',
         'Medians; error bars min–max over the same runs as Figure 1. Chat-like sampled output gains the most: keeping the n-gram table in RAM\n'
         'removes cold-start stalls, and sampled rows no longer pay for a 4-bit output-head screen that scores almost every row anyway.')


def chart_server(arms):
    fig = figure()
    a, b = fig.subplots(1, 2)
    wl = [('code', 'Code'), ('prose', 'Prose'), ('conv', 'Chat'), ('structured', 'JSON')]
    width = 0.38
    for ax, c, title in ((a, 1, '(a) One request at a time'), (b, 4, '(b) Four requests at once (per request)')):
        top = 0
        for k, (arm, label, color) in enumerate((('stock', 'Stock Basalt', GREY_LIGHT), ('fork', 'Our fork', BLUE))):
            for i, (key, _) in enumerate(wl):
                ys = [cells[(key, c)] for cells in arms[arm]]
                m, lo, hi = med(ys)
                top = max(top, hi)
                x = i + (k - 0.5) * width
                ax.bar(x, m, width=width * 0.92, color=color, label=label if i == 0 else None, zorder=2)
                ax.annotate(f'{m:.0f}', (x, hi), textcoords='offset points', xytext=(0, 3), ha='center', fontsize=8)
                print(f'server c{c} {key} {arm}: median {m:.1f} range {lo}-{hi}')
        ax.set_xticks(range(4), [w[1] for w in wl])
        ax.set_ylim(0, top * 1.18)
        ax.set_title(title, loc='left')
    a.set_ylabel('Tokens/s per request')
    a.legend(loc='upper left', ncols=2)
    save(fig, 'fig3-server',
         'Figure 3. Serving through the HTTP API',
         'basalt serve, 8,192-token prompts (calibrated, unique per request), greedy, 256 output tokens, 3 reps; medians of '
         f'{len(arms["stock"])} stock and {len(arms["fork"])} fork servers.\n'
         'aktor-lab speed_receipt.py harness. Per-request decode speed; prompt reading is the same in both builds.')


def chart_long(lb):
    fig = figure()
    ax = fig.add_subplot(1, 1, 1)
    labels = {16384: '16K', 130560: '128K', 1046528: '1M'}
    width = 0.36
    for k, (arm, label, color) in enumerate((('stock', 'Stock Basalt', GREY_LIGHT), ('fork', 'Our fork', BLUE))):
        for i, n in enumerate(labels):
            m, lo, hi = med(lb[n][arm])
            x = i + (k - 0.5) * width
            ax.bar(x, m, width=width * 0.92, color=color, label=label if i == 0 else None, zorder=2)
            if hi > lo:
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=2.5, zorder=3)
            ax.annotate(f'{m:.0f}', (x, hi), textcoords='offset points', xytext=(0, 4), ha='center', fontsize=8.5)
            print(f'long {labels[n]} {arm}: median {m:.1f} n={len(lb[n][arm])}')
    ax.set_xticks(range(3), [f'{v} prompt' for v in labels.values()])
    ax.set_ylim(0, 800)
    ax.set_ylabel('Decode throughput after the prompt (tokens/s)')
    ax.legend(loc='upper right')
    ax.set_title('Long prompts, same session', loc='left')
    save(fig, 'fig4-long-prompts',
         'Figure 4. Output speed after reading a long prompt',
         'Synthetic ledger with facts buried at 10/50/90% (all retrieved), greedy, 256 output tokens, no cached prefix. 16K/128K: medians of 3,\n'
         'error bars min–max; 1M: one run each (prompt read in ~92 s by both builds). Window 131,072 tokens, or 1,048,576 for the 1M prompt.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fonts', type=Path)
    a = ap.parse_args()
    style(load_fonts(a.fonts))
    comm = community()
    chart_headline(comm)
    chart_workloads(comm)
    chart_server(server())
    chart_long(labbench())


if __name__ == '__main__':
    main()
