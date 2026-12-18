"""Create slide-sized SVG diagrams from the saved NEAT genomes."""
from pathlib import Path
import html
import pickle

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
RUN = ROOT / 'experiments/long-comparison/runs/neat/20261129-182603_22f7/snapshots'


def esc(value):
    return html.escape(str(value), quote=True)


def text(x, y, value, size=18, color='#273b55', extra=''):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" {extra}>{esc(value)}</text>'


def rect(x, y, width, height, fill='#fff', stroke='#dce4ef', radius=16):
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>'


def input_label(key):
    i = -key - 1
    if i < 100:
        return f'Board cell (row {i // 10}, column {i % 10})'
    return ['Food ahead', 'Food right', 'Heading up', 'Heading right', 'Heading down',
            'Heading left', 'Energy', 'Danger straight', 'Danger left', 'Danger right'][i - 100]


def genome(generation):
    with (RUN / f'generations_{generation:012d}' / 'genome.pkl').open('rb') as handle:
        return pickle.load(handle)['genome']


def svg_start():
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
            rect(0, 0, 1600, 900, '#f5f7fb', '#f5f7fb', 0)]


p = svg_start()
p.extend([text(55, 60, 'NEAT: initial network vs. best snapshot', 34, '#12243b', 'font-weight="bold"'),
          text(55, 91, 'Same training run · seed 0 · mean score over 20 evaluation games', 19)])
for index, (generation, score) in enumerate(((0, '0.35'), (555, '23.60'))):
    g = genome(generation)
    x = 40 + index * 790
    active = [(key, c) for key, c in g.connections.items() if c.enabled]
    hidden = [node for node in g.nodes if node not in (0, 1, 2)]
    used = {a for (a, _), _ in active if a < 0}
    p.extend([rect(x, 115, 750, 700),
              text(x + 25, 154, f'Generation {generation}   ·   mean score {score}', 23, '#12243b', 'font-weight="bold"'),
              text(x + 25, 182, f'110 inputs  ·  {len(hidden)} hidden  ·  3 outputs  ·  {len(active)} active connections', 16)])
    ix, hx, ox = x + 235, x + 425, x + 625
    ys = {-(i + 1): 225 + i * 4.3 for i in range(110)}
    ys.update({node: 450 + 35 * i for i, node in enumerate(hidden)})
    ys.update({0: 340, 1: 460, 2: 580})
    for (a, b), connection in active:
        if a not in ys or b not in ys:
            continue
        ax = ix if a < 0 else hx
        bx = ox if b in (0, 1, 2) else hx
        color = '#168a71' if connection.weight >= 0 else '#d25562'
        opacity = '.16' if generation == 0 else '.8'
        width = '.8' if generation == 0 else str(min(4, 1 + abs(connection.weight) / 8))
        source = input_label(a) if a < 0 else f'Hidden neuron {a}'
        target = ['Left', 'Straight', 'Right'][b] if b in (0, 1, 2) else f'Hidden neuron {b}'
        p.append(f'<line x1="{ax}" y1="{ys[a]:.1f}" x2="{bx}" y2="{ys[b]:.1f}" stroke="{color}" stroke-width="{width}" opacity="{opacity}"><title>{esc(source)} → {esc(target)}: {connection.weight:+.3f}</title></line>')
    for i in range(110):
        key = -i - 1
        used_here = key in used
        p.append(f'<circle cx="{ix}" cy="{ys[key]:.1f}" r="{2.4 if used_here else 1.6}" fill="{"#365987" if used_here else "#c3ccd8"}"><title>{esc(input_label(key))}</title></circle>')
    for node in hidden:
        p.append(f'<circle cx="{hx}" cy="{ys[node]}" r="15" fill="#f1ba5c" stroke="#b77b1c"><title>Hidden neuron {node}, bias {g.nodes[node].bias:+.3f}</title></circle>')
    for node, name in enumerate(('Left', 'Straight', 'Right')):
        p.append(f'<circle cx="{ox}" cy="{ys[node]}" r="15" fill="#638ac7" stroke="#3c639c"><title>{name}, bias {g.nodes[node].bias:+.3f}</title></circle>')
        p.append(text(ox + 23, ys[node] + 6, name, 16))
    counts = [sum(-100 <= k <= -1 for k in used), sum(-102 <= k <= -101 for k in used),
              sum(-106 <= k <= -103 for k in used), int(-107 in used), sum(-110 <= k <= -108 for k in used)]
    p.extend([text(x + 24, 232, 'Active inputs', 18, '#12243b', 'font-weight="bold"')])
    for j, (count, name) in enumerate(zip(counts, ('board cells', 'food offsets', 'heading', 'energy', 'danger'))):
        p.append(text(x + 24, 264 + j * 27, f'{count} {name}', 16))
    p.append(text(x + 24, 775, f'{len(used)} of 110 inputs connected', 17, '#365987', 'font-weight="bold"'))
p.extend([text(55, 852, 'Dark dot: active input   ·   Green: positive weight   ·   Red: negative weight', 17), '</svg>'])
(OUT / 'neat-vergleich.svg').write_text('\n'.join(p))

p = svg_start()
p.extend([text(70, 90, 'Policy-gradient actor: network architecture', 37, '#12243b', 'font-weight="bold"'),
          '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#7386a2"/></marker></defs>'])
boxes = [(70, 'Input', '110 features', '0 parameters', '#e8f0fb'),
         (420, 'Hidden layer 1', '64 neurons', '7,104 parameters', '#eef0ff'),
         (770, 'Hidden layer 2', '64 neurons', '4,160 parameters', '#eef0ff'),
         (1120, 'Output · linear', '3 logits', '195 parameters', '#e8f6f1')]
for x, title, subtitle, count, fill in boxes:
    p.extend([rect(x, 300, 290, 220, fill),
              text(x + 145, 355, title, 24, '#12243b', 'text-anchor="middle" font-weight="bold"'),
              text(x + 145, 405, subtitle, 21, '#273b55', 'text-anchor="middle"'),
              text(x + 145, 465, count, 18, '#526783', 'text-anchor="middle"')])
for x in (360, 710, 1060):
    p.append(f'<line x1="{x + 7}" y1="410" x2="{x + 53}" y2="410" stroke="#7386a2" stroke-width="3" marker-end="url(#arrow)"/>')
p.extend([text(800, 620, '11,459 trainable actor parameters', 26, '#12243b', 'text-anchor="middle" font-weight="bold"'),
          text(800, 660, 'Each dense layer includes weights and biases.', 18, '#526783', 'text-anchor="middle"'),
          text(800, 810, 'Output logits correspond to left · straight · right', 20, '#526783', 'text-anchor="middle"'), '</svg>'])
(OUT / 'policy-gradient-actor.svg').write_text('\n'.join(p))
