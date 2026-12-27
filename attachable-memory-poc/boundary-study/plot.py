"""Render the checked study figure. Verify export bindings without Matplotlib."""
import argparse
import json
from pathlib import Path

from collect import ROOT, EV, read, sha


def render(data, output):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'nmem-boundaries-v1', 'text.color': '#182b3a',
                         'axes.labelcolor': '#405566', 'xtick.color': '#405566',
                         'ytick.color': '#182b3a'})
    teal, blue, red, ink, grey = '#007c76', '#305789', '#b44025', '#182b3a', '#526573'
    labels = ['Full replay', 'Boundary checks', 'Nearest one', 'Boundary cap one', 'Random four',
              'One representative', 'Unchecked reuse']
    order = ['full', 'boundary', 'nearest_1', 'boundary_1', 'random_4', 'representative', 'raw']
    rows = [data['scores']['all'][arm] for arm in order]
    fig = plt.figure(figsize=(12.6, 6.35))
    fig.text(.025, .923, 'What changed when the host validated saved procedures?', size=18, weight='bold')
    fig.text(.025, .867, '230 first requests   /   30 procedures   /   Marshmallow, NetworkX and Babel   /   two upgrades per family',
             size=11, color=grey)
    for col, (left, width, title, field, limit, color) in enumerate([
        (.205, .238, 'Old result preserved', 'correct', 220, teal),
        (.488, .175, 'Unsafe reuse', 'unsafe', 53, red),
        (.715, .255, 'Charged library calls', 'calls', 1030, blue)]):
        ax = fig.add_axes([left, .285, width, .46])
        ax.set_title(title, loc='left', pad=12, size=11, weight='bold')
        ax.set_xlim(0, limit)
        ax.set_ylim(6.55, -.55)
        ax.set_yticks(range(7), labels if col == 0 else ['']*7)
        ax.set_xticks([[0,50,100,150,200], [0,10,20,30,40], [0,200,400,600,800]][col])
        ax.tick_params(length=0, pad=7, labelsize=9)
        ax.set_axisbelow(True)
        ax.xaxis.grid(color='#dee6ea', linewidth=.75)
        ax.spines[:].set_visible(False)
        for i, row in enumerate(rows):
            value = row[field] if field == 'calls' else row['first'][field]
            if field == 'calls':
                ax.barh(i, row['preparation'], color='#c5d5e7', height=.52)
                ax.barh(i, row['acquisitions'], left=row['preparation'], color='#7196bf', height=.52)
                ax.barh(i, row['first']['executed'], left=row['preparation'] + row['acquisitions'],
                        color=color, height=.52)
            else:
                ax.barh(i, value, color=color, height=.52)
            ax.text(value + limit*.018, i, str(value), va='center', color=ink, fontsize=9,
                    weight='bold' if i < 2 else 'normal')
        if col == 0:
            for tick in ax.get_yticklabels()[:2]:
                tick.set_weight('bold')
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(['#c5d5e7','#7196bf',blue],
               ['Old reference attempts','New probes','Admitted requests'])],
               loc='lower right', bbox_to_anchor=(.982,.165), ncols=3, frameon=False, fontsize=9)
    for y, line in [(.13, 'Unsafe reuse includes visible failures and accepted changes. A refusal does not count as a preserved result.'),
                    (.09, 'Boundary checks use matching input classes and fall back to the full bank for uncovered cases, even at cap one.'),
                    (.05, 'Source: Native Memory, 27 Dec 2026. Calls are modeled from observed library outcomes. Cache reads and file I/O are separate.')]:
        fig.text(.025, y, line, color=grey, fontsize=9)
    for ext in ('svg', 'png'):
        target = output / ('boundary-outcomes.' + ext)
        fig.savefig(target, dpi=160, metadata={'Date': None} if ext == 'svg' else None)
        if ext == 'svg':
            target.write_text('\n'.join(x.rstrip() for x in target.read_text().splitlines()) + '\n')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    directory = ROOT / 'figures'
    manifest = directory / 'bindings.json'
    if not args.check:
        directory.mkdir(exist_ok=True)
        render(read('analysis.json'), directory)
    files = [Path(__file__), EV / 'analysis.json',
             *(directory / ('boundary-outcomes.' + ext) for ext in ('svg', 'png'))]
    hashes = {p.name: sha(p) for p in files}
    if args.check:
        if hashes != json.loads(manifest.read_text()):
            raise SystemExit('Figure or data changed')
    else:
        manifest.write_text(json.dumps(hashes, sort_keys=True, indent=2) + '\n')
    print('Figure hashes verified' if args.check else 'Rendered')
