"""
generate_architecture_diagram.py
==================================
Renders visuals/architecture_diagram.png with matplotlib only (no
Graphviz/external tools), showing the real two-stage pipeline evaluated
in this paper: Flow record -> Perception Agent (text template) ->
natural-language paragraph -> Reasoning Agent (DistilBERT-MNLI,
zero-shot NLI) -> Label + Confidence.

v8: redesigned as a compact 2x2 "S-shaped" grid (top row left-to-right,
curved connector down to the bottom row, bottom row left-to-right). Two
earlier layouts failed: a 4-across horizontal row made text too small
and overlapping at this figure's print width; a 4-box vertical stack
made text big enough but was so tall it overflowed the page as a
forced-here float. This 2x2 layout keeps the print aspect ratio close
to 1:1, fits on one page, and leaves enough room in each box and each
annotation band for >=8pt text with no overlap -- verified by rendering
and inspecting, not just computed.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).parent.parent
VIS_DIR = REPO_ROOT / 'visuals'

# Print width for this figure: 0.85 * textwidth = 0.85 * 438.17227pt
# = 5.153in (textwidth confirmed via \showthe\textwidth under this
# manuscript's exact geometry settings).
PRINT_WIDTH_IN = 5.153


def box(ax, xy, w, h, title, subtitle=None, facecolor='#E8EEF7', edgecolor='#2B4C7E'):
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h,
                            boxstyle='round,pad=0.05,rounding_size=0.15',
                            linewidth=2.0, edgecolor=edgecolor, facecolor=facecolor)
    ax.add_patch(patch)
    cx, cy = x + w / 2, y + h / 2
    if subtitle:
        ax.text(cx, cy + 0.8, title, ha='center', va='center',
                 fontsize=12.5, fontweight='bold', color='#17304F')
        ax.text(cx, cy - 0.5, subtitle, ha='center', va='center',
                 fontsize=11, color='#3A5A80', style='italic', linespacing=1.5)
    else:
        ax.text(cx, cy, title, ha='center', va='center',
                 fontsize=12.5, fontweight='bold', color='#17304F')


def arrow(ax, start, end, connectionstyle=None, color='#444444'):
    patch = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=18,
                             linewidth=2.0, color=color, shrinkA=2, shrinkB=2,
                             connectionstyle=connectionstyle)
    ax.add_patch(patch)


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    bw, bh = 4.6, 3.6
    gap_h, gap_v = 2.4, 3.2
    col1_x = 0.6
    col2_x = col1_x + bw + gap_h
    row2_y = 0.6
    row1_y = row2_y + bh + gap_v
    xlim = col2_x + bw + 0.6
    title_y = row1_y + bh + 1.2
    ylim = title_y + 0.6

    fig, ax = plt.subplots(figsize=(6.4, 6.4 * ylim / xlim))
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.axis('off')

    ax.text(xlim / 2, title_y, 'Two-Stage LLM Agent Pipeline Under Test',
             ha='center', va='bottom', fontsize=14, fontweight='bold', color='#17304F')

    # Top row: Raw Flow Record -> Perception Agent
    box(ax, (col1_x, row1_y), bw, bh, 'Raw Flow Record',
        'protocol, service, flag,\nbyte counts, connection\nstatistics')
    box(ax, (col2_x, row1_y), bw, bh, 'Perception Agent',
        'deterministic templating\n(row $\\to$ text)',
        facecolor='#FDEFE0', edgecolor='#B5651D')
    arrow(ax, (col1_x + bw, row1_y + bh / 2), (col2_x, row1_y + bh / 2))
    ax.text((col1_x + bw + col2_x) / 2, row1_y + bh / 2 + 0.25, 'natural-language\nparagraph',
             ha='center', va='bottom', fontsize=11.5, color="#555555")

    # Bottom row: Reasoning Agent -> Label + Confidence
    box(ax, (col1_x, row2_y), bw, bh, 'Reasoning Agent',
        'DistilBERT-MNLI,\nzero-shot NLI\nclassifier',
        facecolor='#E6F2E6', edgecolor='#2E7D32')
    box(ax, (col2_x, row2_y), bw, bh, 'Label + Confidence',
        '"malicious" / "normal"\n+ top-label score',
        facecolor='#F6E6F2', edgecolor='#8E2A6B')
    arrow(ax, (col1_x + bw, row2_y + bh / 2), (col2_x, row2_y + bh / 2))
    ax.text((col1_x + bw + col2_x) / 2, row2_y + bh / 2 + 0.25,
             'candidate\nlabels',
             ha='center', va='bottom', fontsize=11.5, color="#2E7D32")

    # Curved connector: Perception Agent (top-right box) down to Reasoning
    # Agent (bottom-left box), bowed left and clear of the Label+Confidence
    # box and both annotation bands.
    arrow(ax, (col2_x + 0.3, row1_y), (col1_x + bw - 0.3, row2_y + bh),
          connectionstyle='arc3,rad=0.35')
    ax.text(col1_x + bw + gap_h / 2, (row1_y + row2_y + bh) / 2 - 0.3,
             '"A TCP connection to service \'telnet\' lasted\n1 seconds with 0 bytes sent and 15 bytes\n'
             'received. Connection flag: RSTO..."',
             ha='center', va='center', fontsize=11, color="#555555", style="italic", linespacing=1.4)

    fig.tight_layout()
    out_path = VIS_DIR / 'architecture_diagram.png'
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    return out_path


if __name__ == '__main__':
    p = main()
    print(f"Saved: {p.resolve()}")
