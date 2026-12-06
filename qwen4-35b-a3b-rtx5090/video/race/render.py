"""Render the stock-vs-ours race: two terminal panes replaying recorded streams at 1x, then the community-1 chart.

uv run --with pillow --with fonttools --with brotli python render.py --prompt code --fonts DIR --out race.mp4
Streams: streams/<arm>-<prompt>-<rep>.json from race.py; the median-wall rep of each arm is used. Both
requests start on the same frame (Enter); every chunk appears on the frame its recorded time falls on.
"""
import argparse
import io
import json
import statistics
import subprocess
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H, FPS = 1920, 1080, 60

BG = (13, 17, 23)
PANE = (22, 27, 34)
RULE = (48, 54, 61)
TEXT = (201, 209, 217)
MUTE = (125, 133, 144)
STOCK = (185, 190, 200)
BLUE = (88, 140, 255)
BLUE_DIM = (45, 91, 255)


def load_font(fonts: Path, stem: str, size: int):
    f = TTFont(fonts / f'{stem}.woff2')
    f.flavor = None
    buf = io.BytesIO()
    f.save(buf)
    buf.seek(0)
    return ImageFont.truetype(buf, size)


def pick(arm, pid):
    runs = [json.loads(p.read_text()) for p in sorted((HERE / 'streams').glob(f'{arm}-{pid}-*.json'))]
    runs.sort(key=lambda r: r['wall_s'])
    return runs[len(runs) // 2], runs


def wrap(text, cols):
    """Line start offsets of `text` hard-wrapped at `cols` characters (terminal style), honouring newlines."""
    lines, i = [], 0
    for para in text.split('\n'):
        if not para:
            lines.append((i, i))
        for s in range(0, len(para), cols):
            lines.append((i + s, i + min(len(para), s + cols)))
        i += len(para) + 1
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--fonts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--chart-s', type=float, default=6.5)
    ap.add_argument('--part', choices=['race', 'chart', 'both'], default='both')
    ap.add_argument('--png', type=Path, help='also save the finished chart as a still')
    a = ap.parse_args()

    stock, stock_runs = pick('stock', a.prompt)
    ours, ours_runs = pick('fork', a.prompt)
    assert stock['text'] == ours['text'], 'greedy output differs between stock and ours'
    n_out = ours['usage']['completion_tokens']
    n_in = ours['usage']['prompt_tokens']
    comm = {}
    for f in (ROOT / 'data/community').glob('*.json'):
        arm = 'ours' if '-v2-' in f.stem else None if '-def-' in f.stem else 'stock'
        if arm:
            comm.setdefault(arm, []).append(json.loads(f.read_text())['decode_tps'])
    bench = {k: statistics.median(v) for k, v in comm.items()}
    public_best = 909.8

    mono = {s: load_font(a.fonts, 'ibm-plex-mono-latin-400-normal', s) for s in (17, 22, 26)}
    monoB = {s: load_font(a.fonts, 'ibm-plex-mono-latin-500-normal', s) for s in (26, 30, 64, 72)}
    sans = {s: load_font(a.fonts, 'Satoshi-500', s) for s in (30, 40, 48)}
    sansR = {s: load_font(a.fonts, 'Satoshi-400', s) for s in (24, 28, 30)}

    text = ours['text']
    cell_w = mono[17].getlength('M')
    pane_w = 900
    cols = int((pane_w - 40) // cell_w)
    lines = wrap(text, cols)
    line_h = 24
    rows = 26

    start = int(0.6 * FPS)                       # Enter on both panes
    def chars_at(run, t):                         # characters on screen t seconds after Enter
        n = 0
        for c in run['chunks']:
            if c['t'] > t:
                break
            n += len(c['text'])
        return n
    end_race = start + int(max(stock['wall_s'], ours['wall_s']) * FPS) + int(2.5 * FPS)
    chart_from = end_race
    total = chart_from + int(a.chart_s * FPS)
    frames = {'race': range(0, chart_from), 'chart': range(chart_from, total), 'both': range(0, total)}[a.part]

    def pane(d, x0, run, label, colour, F):
        t = (F - start) / FPS
        ch = run['chunks']
        n = chars_at(run, t) if t >= 0 else 0
        k = sum(1 for c in ch if c['t'] <= t) if t >= 0 else 0
        done = k == len(ch)
        d.rounded_rectangle([x0, 150, x0 + pane_w, 880], 14, fill=PANE, outline=RULE, width=2)
        d.text((x0 + 24, 166), label, font=sans[30], fill=colour)
        d.line([x0, 216, x0 + pane_w, 216], fill=RULE, width=2)
        # visible lines: the tail of what has arrived, like a terminal
        vis = [ln for ln in lines if ln[0] < n or (ln[0] == ln[1] == n and n > 0)]
        if t >= 0 and n == 0:
            d.text((x0 + 24, 236), f'reading the {n_in:,}-token prompt…', font=mono[17], fill=MUTE)
        y = 234
        shown = vis[-rows:]
        for j, (s, e) in enumerate(shown):
            seg = text[s:min(e, n)]
            d.text((x0 + 20, y), seg, font=mono[17], fill=TEXT)
            if j == len(shown) - 1 and not done:
                cx = x0 + 20 + mono[17].getlength(seg) + 2
                d.rectangle([cx, y + 2, cx + cell_w - 1, y + 20], fill=colour)
            y += line_h
        # readouts under the pane
        tok = 0
        if k:
            tok = round(k * n_out / len(ch))      # one chunk per token on this server; scaled to the usage count
        rate = None
        if k > 1 and t - ch[0]['t'] >= 0.15:
            rate = (k - 1) / ((ch[k - 1]['t'] - ch[0]['t'])) * n_out / len(ch)
        el = min(max(0.0, t), run['wall_s'])
        d.text((x0, 904), f'{rate:,.0f}' if rate else '—', font=monoB[64], fill=colour)
        d.text((x0 + monoB[64].getlength('0,000') + 16, 934), 'tok/s', font=sansR[30], fill=MUTE)
        right = f'{tok:,} tokens   {el:5.2f} s'
        d.text((x0 + pane_w - monoB[26].getlength(right), 938), right, font=monoB[26], fill=TEXT if done else MUTE)
        return done, run['wall_s']

    proc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                             '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p',
                             '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(a.out)],
                            stdin=subprocess.PIPE)
    sooner = stock['wall_s'] - ours['wall_s']
    gain = (stock['wall_s'] - stock['ttft_s']) / (ours['wall_s'] - ours['ttft_s']) - 1
    im = None
    for F in frames:
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        if F < chart_from:
            d.text((40, 22), 'Same prompt. Same RTX 5090. Same output.', font=sans[48], fill=TEXT)
            sub = f'Qwen4-35B-A3B NVFP4 · new {n_in:,}-token prompt · greedy · real time'
            d.text((42, 90), sub, font=sansR[28], fill=MUTE)
            done_s, ws = pane(d, 40, stock, 'Stock Basalt', STOCK, F)
            done_o, wo = pane(d, 980, ours, 'Our build', BLUE, F)
            t = (F - start) / FPS
            if done_o and t >= wo:
                msg = 'done' if not done_s else f'done {sooner:.1f} s sooner · {gain * 100:.0f}% faster decode'
                d.text((980, 1000), msg, font=monoB[30], fill=BLUE)
            if done_s:
                d.text((40, 1000), 'done', font=monoB[30], fill=STOCK)
        else:
            u = (F - chart_from) / FPS
            d.text((120, 70), "Basalt's own benchmark, one RTX 5090", font=sans[48], fill=TEXT)
            d.text((120, 136), 'community-1 · cold start · no flags · decode tok/s, median of runs', font=sansR[28], fill=MUTE)
            base, scale = 860, 0.5
            def bar(x, v, col, label, sub, t0):
                p = min(1.0, max(0.0, (u - t0) / 0.9))
                p = 1 - (1 - p) ** 3
                h = v * scale * p
                d.rectangle([x, base - h, x + 300, base], fill=col)
                if h > 110:   # the value rides inside the bar's top, clear of the reference line
                    val = f'{v * p:,.0f}'
                    d.text((x + 150 - monoB[72].getlength(val) / 2, base - h + 14), val, font=monoB[72], fill=BG)
                d.text((x + 150 - sans[40].getlength(label) / 2, base + 22), label, font=sans[40], fill=col)
                d.text((x + 150 - sansR[24].getlength(sub) / 2, base + 76), sub, font=sansR[24], fill=MUTE)
            d.line([380, base, 1640, base], fill=RULE, width=3)
            if u > 0.2:
                y = base - public_best * scale
                p = min(1.0, (u - 0.2) / 0.5)
                d.line([380, y, 380 + 1260 * p, y], fill=TEXT, width=3)
                if p >= 1:
                    lab = f'public best  {public_best}'
                    d.text((1640 - mono[22].getlength(lab), y - 34), lab, font=mono[22], fill=TEXT)
            bar(560, bench['stock'], STOCK, 'Stock Basalt', f'median of {len(comm["stock"])} runs', 0.6)
            bar(1060, bench['ours'], BLUE, 'Our build', f'median of {len(comm["ours"])} runs', 1.4)
            if u > 2.6:
                foot = 'Same model file, same card. Greedy output is token-for-token identical.'
                d.text((W / 2 - sansR[30].getlength(foot) / 2, 1018), foot, font=sansR[30], fill=MUTE)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    if a.png and im is not None and a.part != 'race':
        im.save(a.png)
    print(f'wrote {a.out} ({a.part}): {len(frames) / FPS:.1f} s; race stock {stock["wall_s"]:.2f} s vs ours {ours["wall_s"]:.2f} s '
          f'({sooner:.2f} s sooner, decode +{gain * 100:.0f}%); prompt {n_in} tok, output {n_out} tok; '
          f'reps stock {[round(r["wall_s"], 2) for r in stock_runs]} ours {[round(r["wall_s"], 2) for r in ours_runs]}')


if __name__ == '__main__':
    main()
