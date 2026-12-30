import os
import sys
from typing import Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from PIL import Image


# Adds the MSI modality, ichorCNA and the sample sizes to the original drawing (made with BioRender).
# The base image was made with: mutool draw -r 423.724 -o illustrative-summary-base.png MODaLiB-Illustrative-Summary.pdf
# All the coordinates are in pixels of this image.

HERE = os.path.dirname(os.path.abspath(__file__))

# Same font as in the original drawing
REGULAR = FontProperties(fname=os.path.join(HERE, 'fonts', 'Roboto-Regular.ttf'))
BOLD = FontProperties(fname=os.path.join(HERE, 'fonts', 'Roboto-Bold.ttf'))

SHIFT = 461  # Distance between two circles
CUTS = [(0, 485, 847), (485, 1700, 967), (1700, None, 905)]  # Top, bottom, x (only horizontal lines are cut)

# Arrows of the original drawing
LINE = '#222222'
LINE_WIDTH = 5

# Background of the boxes
PANEL = '#F2F5FB'

# Colours of the MSI circle
EDGE = '#E0661A'
FILL = '#FDE7D6'
TITLE = '#BF4F0C'
LIGHT = '#F6B283'


# Make room for the new circle, by repeating the pixels located at the cuts
def widen(a: np.ndarray) -> np.ndarray:
    rows = []
    for top, bottom, x in CUTS:
        left = a[top:bottom, :x]
        middle = np.repeat(a[top:bottom, x:x + 1], SHIFT, axis=1)
        right = a[top:bottom, x:]
        rows.append(np.concatenate([left, middle, right], axis=1))
    return np.concatenate(rows)


# Figure in pixels, with the origin at the top left (0.72 converts pixels to points)
class Canvas:

    def __init__(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.imshow(image, extent=(0, w, h, 0), interpolation='nearest')
        self.ax.set(xlim=(0, w), ylim=(h, 0))
        self.ax.axis('off')

    def text(
            self,
            x: float,
            y: float,
            s: str,
            size: float,
            font: FontProperties = REGULAR,
            color: str = '#222222',
            **kw
    ) -> None:
        ha = kw.pop('ha', 'center')
        self.ax.text(x, y, s, fontproperties=font, fontsize=size * 0.72, color=color, ha=ha, va='baseline', **kw)

    def line(self, x: list, y: list, width: float = LINE_WIDTH, color: str = LINE, **kw) -> None:
        cap = kw.pop('cap', 'butt')
        self.ax.plot(x, y, lw=width * 0.72, color=color, solid_capstyle=cap, **kw)

    def box(self, x0: float, y0: float, x1: float, y1: float, color: str, **kw) -> None:
        edge = kw.pop('edge', 'none')
        self.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, edgecolor=edge, **kw))


# Arc of a circle, between two angles in degrees
def quarter(cx: float, cy: float, r: float, a0: float, a1: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.radians(np.linspace(a0, a1, 40))
    return cx + r * np.cos(t), cy + r * np.sin(t)


def helix(c: Canvas, x0: float, x1: float, y: float, amplitude: float = 9, period: float = 44) -> None:
    x = np.linspace(x0, x1, 200)
    s = amplitude * np.sin(2 * np.pi * (x - x0) / period)

    # Base pairs
    for v in np.arange(x0 + period / 8, x1, period / 4):
        d = amplitude * np.sin(2 * np.pi * (v - x0) / period)
        c.line([v, v], [y - d, y + d], width=2.5, color=LIGHT, zorder=4)

    # Strands
    c.line(x, y + s, width=4.5, color=EDGE, zorder=5)
    c.line(x, y - s, width=4.5, color=TITLE, zorder=5)


def msi_circle(c: Canvas, x: float = 1199, y: float = 807, r: float = 203) -> None:

    # Arrow above the circle
    c.line(*quarter(x + 24, 559.5, 24.5, 180, 270))
    c.line([x, x], [558, 588])
    c.ax.add_patch(Polygon([(x - 12, 583), (x + 12, 583), (x, 606)], facecolor=LINE, edgecolor='none'))

    # Line from the circle to the multiple kernel learning
    c.line([x, x], [y + r, 1760])
    c.line(*quarter(x + 24, 1759, 24, 180, 90))

    # Circle and title
    c.ax.add_patch(Circle((x, y), r - 2, facecolor=FILL, edgecolor=EDGE, lw=4.5 * 0.72, zorder=3))
    c.text(x, 689, 'Microsatellite', 38, BOLD, TITLE, zorder=5)
    c.text(x, 737, 'instability', 38, BOLD, TITLE, zorder=5)

    # Same microsatellite in normal and tumour DNA (repeat units are lost in the tumour)
    n = 8
    lost = 3
    w = 25
    h = 34
    left = x - n * w / 2
    for label, yy, kept in [('Normal', 812, n), ('Tumor', 896, n - lost)]:
        c.text(x, yy - h / 2 - 9, label, 20, BOLD, TITLE, zorder=5)
        for i in range(n):
            x0 = left + i * w + 1.5
            x1 = left + (i + 1) * w - 1.5
            y0 = yy - h / 2
            y1 = yy + h / 2
            if i < kept:
                c.box(x0, y0, x1, y1, EDGE, edge=EDGE, lw=1.2, ls='-', zorder=5)
                c.text(left + (i + 0.5) * w, yy + 8, 'A', 22, BOLD, 'white', zorder=6)
            else:
                c.box(x0, y0, x1, y1, 'none', edge=TITLE, lw=1.2, ls=(0, (2, 1.5)), zorder=5)
        helix(c, left - 62, left - 3, yy)
        helix(c, left + n * w + 3, left + n * w + 62, yy)

    # Number of lost units
    a = left + (n - lost) * w + 2
    b = left + n * w - 2
    yy = 936
    c.line([a, b], [yy, yy], width=4, color=TITLE, zorder=5)
    for v in (a, b):
        c.line([v, v], [yy - 11, yy + 11], width=4, color=TITLE, zorder=5)
    c.text((a + b) / 2, yy + 34, f'\N{MINUS SIGN}{lost}', 25, BOLD, TITLE, zorder=5)


# Simulated copy number profile, with the same colours as in ichorCNA
def ichorcna(c: Canvas, x0: float = 92, x1: float = 372, y0: float = 1876, y1: float = 2108) -> None:
    c.box(80, 1862, 382, 2124, 'white')
    c.ax.add_patch(FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle='round,pad=0,rounding_size=14',
        facecolor=PANEL,
        edgecolor='#8FA3D1',
        lw=4 * 0.72
    ))
    rng = np.random.default_rng(0)
    neutral = (y0 + y1) / 2
    step = 62

    # Start, end and state of each segment (0: neutral, 1: gain, -1: loss)
    segments = [
        (0.00, 0.20, 0),
        (0.20, 0.36, 1),
        (0.36, 0.55, 0),
        (0.55, 0.71, -1),
        (0.71, 0.86, 0),
        (0.86, 1.00, 1)
    ]
    colors = {0: '#2F6FB3', 1: '#C0392B', -1: '#3B9150'}
    a = x0 + 20
    b = x1 - 20
    c.line([a - 6, b + 6], [neutral, neutral], width=2, color='#9AA3AF', dashes=(4, 3))
    for s, e, state in segments:
        u = a + s * (b - a)
        v = a + e * (b - a)
        y = neutral - step * state
        xs = np.linspace(u + 2, v - 2, int(1.1 * (v - u)))
        noise = np.clip(rng.normal(0, 12, len(xs)), -28, 28)
        c.ax.scatter(xs, y + noise, s=13, color=colors[state], alpha=0.45, lw=0, zorder=4)
        c.line([u + 1, v - 1], [y, y], width=7, color=colors[state], zorder=5)


# Sample sizes of the in-house cohort
def labels(c: Canvas) -> None:
    for x0, y0, x1, y1 in [(385, 117, 510, 148), (355, 388, 540, 451), (572, 245, 700, 280)]:
        c.box(x0, y0, x1, y1, PANEL)
    c.text(446, 140, '149 controls', 26)
    c.text(447, 413, '149 colorectal', 26)
    c.text(447, 445, 'cancers', 26)
    c.text(580, 270, 'Matched', 26, ha='left')


if __name__ == '__main__':
    base = np.asarray(Image.open(os.path.join(HERE, 'illustrative-summary-base.png')).convert('RGB'))
    canvas = Canvas(widen(base))
    labels(canvas)
    msi_circle(canvas)
    ichorcna(canvas)
    canvas.fig.savefig(sys.argv[1], dpi=100)
    print(sys.argv[1], Image.open(sys.argv[1]).size)
