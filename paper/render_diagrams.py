"""Render Mermaid diagram source files in paper/ to high-res PNG via mermaid.ink.

Requires:
    pip install mermaid-py requests

Usage:
    python paper/render_diagrams.py
"""

from pathlib import Path

import mermaid as md
from mermaid.graph import Graph

PAPER_DIR = Path(__file__).parent

# mermaid-py clamps scale to [1, 3]; width drives base resolution.
WIDTH = 2400
SCALE = 1.0

diagrams = [
    ("machine_er.txt", "figure_1.png"),
]

for src_name, out_name in diagrams:
    src = (PAPER_DIR / src_name).read_text()
    graph = Graph("er", src)
    script = md.Mermaid(graph, width=WIDTH, scale=SCALE)
    script.to_png(str(PAPER_DIR / out_name))
    print(f"  {src_name} -> {out_name}")
